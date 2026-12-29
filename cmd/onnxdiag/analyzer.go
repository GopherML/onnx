package main

import (
	"context"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/GopherML/onnx"
	"github.com/GopherML/onnx/internal/capability"
	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"github.com/GopherML/onnx/internal/profile"
)

type opKey struct {
	domain string
	opType string
}

type opAggregate struct {
	key            opKey
	nodeCount      int
	inDTypes       map[string]bool
	outDTypes      map[string]bool
	attrs          map[string]bool
	classification string
	nearestSchemas []string
	reasons        map[string]bool
}

// NewAnalyzer constructs an Analyzer backed by the embedded capability manifest.
func NewAnalyzer() (out *Analyzer, err error) {
	records := onnx.Capabilities()
	var registry *operators.Registry
	if registry, err = operators.NewRegistry(records); err != nil {
		return nil, fmt.Errorf("build operator registry: %w", err)
	}

	byOp := make(map[opKey][]capability.Record)
	for _, record := range records {
		key := opKey{domain: record.Domain, opType: record.Operator}
		byOp[key] = append(byOp[key], record)
	}

	var a Analyzer
	a.registry = registry
	a.byOp = byOp
	return &a, nil
}

// Analyzer inspects ONNX wire models against the runtime's profile and capabilities.
type Analyzer struct {
	registry *operators.Registry
	byOp     map[opKey][]capability.Record
}

// AnalyzeOptions configures device, precision, and benchmark iterations for one diagnostic run.
type AnalyzeOptions struct {
	Device              onnx.Device
	WeightPrecision     onnx.WeightPrecision
	ActivationPrecision onnx.ActivationPrecision
	PrecisionLabel      string
	Warmup              int
	Iters               int
}

// AnalyzeFile runs a single-pass diagnostic inspection on modelPath on CPU and optional parity on goldenPath.
func (a *Analyzer) AnalyzeFile(ctx context.Context, modelPath, goldenPath string) (out *Report, err error) {
	return a.AnalyzeFileWithDevice(ctx, modelPath, goldenPath, onnx.DeviceCPU)
}

// AnalyzeFileWithDevice runs a single-pass diagnostic inspection on modelPath using device and optional parity on goldenPath.
func (a *Analyzer) AnalyzeFileWithDevice(ctx context.Context, modelPath, goldenPath string, device onnx.Device) (out *Report, err error) {
	return a.AnalyzeFileWithOptions(ctx, modelPath, goldenPath, AnalyzeOptions{
		Device:         device,
		PrecisionLabel: "fp32",
		Iters:          1,
	})
}

// AnalyzeFileWithOptions runs a single-pass diagnostic inspection with device, precision, and benchmark options.
func (a *Analyzer) AnalyzeFileWithOptions(ctx context.Context, modelPath, goldenPath string, opts AnalyzeOptions) (out *Report, err error) {
	if ctx == nil {
		ctx = context.Background()
	}

	if !opts.Device.Valid() {
		return nil, fmt.Errorf("invalid execution device %d", opts.Device)
	}

	if opts.Iters < 1 {
		opts.Iters = 1
	}

	var info os.FileInfo
	if info, err = os.Stat(modelPath); err != nil {
		return nil, fmt.Errorf("stat model %q: %w", modelPath, err)
	}

	var report Report
	report.ModelPath = modelPath
	report.FileBytes = info.Size()
	report.Device = opts.Device.String()
	report.Precision = opts.PrecisionLabel

	var file *os.File
	if file, err = os.Open(modelPath); err != nil {
		return nil, fmt.Errorf("open model %q: %w", modelPath, err)
	}

	maxWireBytes := max(report.FileBytes+1, int64(64<<20))
	wire, _, readErr := decode.ReadModelWithSize(ctx, file, decode.Limits{MaxBytes: maxWireBytes, MaxRecursion: 64})
	closeErr := file.Close()
	if readErr != nil {
		return nil, fmt.Errorf("decode model %q: %w", modelPath, readErr)
	}

	if closeErr != nil {
		return nil, fmt.Errorf("close model %q: %w", modelPath, closeErr)
	}

	a.inspectEnvelope(wire, &report)
	if wire.Graph == nil {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "ENVELOPE",
			Detail:   "top-level GraphProto is missing",
		})
		a.attemptLoads(ctx, modelPath, goldenPath, opts, &report)
		return &report, nil
	}

	valueTypes := a.inspectInitializers(wire.Graph, &report)
	a.inspectIO(wire.Graph, valueTypes, &report)
	a.seedDeclaredValueInfo(wire.Graph, valueTypes)
	a.inspectOperators(wire.Graph, valueTypes, &report)
	a.collectBlockingGaps(&report)
	a.attemptLoads(ctx, modelPath, goldenPath, opts, &report)
	return &report, nil
}

func (a *Analyzer) inspectEnvelope(wire *onnxpb.ModelProto, report *Report) {
	report.IRVersion = wire.GetIrVersion()
	report.ProducerName = wire.GetProducerName()
	report.ProducerVersion = wire.GetProducerVersion()
	report.ModelDomain = wire.GetDomain()
	report.ModelVersion = wire.GetModelVersion()
	if wire.Graph != nil {
		report.GraphName = wire.Graph.GetName()
	}

	usedDomains := make(map[string]bool)
	if wire.Graph != nil {
		collectGraphEnvelope(wire.Graph, usedDomains, report, 0)
	}

	var (
		hasDefault  bool
		allAccepted = len(wire.OpsetImport) > 0
	)

	for _, imp := range wire.OpsetImport {
		domain := imp.GetDomain()
		version := imp.GetVersion()
		var accepted bool
		if domain == "" {
			accepted = profile.Accepts(report.IRVersion, domain, version)
			if accepted {
				hasDefault = true
			}
		} else {
			accepted = wire.Graph != nil && !usedDomains[domain]
		}

		if !accepted {
			allAccepted = false
		}

		if domain == "" && report.PrimaryOpset == 0 {
			report.PrimaryOpset = version
		}

		report.OpsetImports = append(report.OpsetImports, OpsetImportSummary{
			Domain:          domain,
			Version:         version,
			ProfileAccepted: accepted,
		})
	}

	if report.PrimaryOpset == 0 && len(wire.OpsetImport) > 0 {
		report.PrimaryOpset = wire.OpsetImport[0].GetVersion()
	}

	report.ProfileAccepted = allAccepted && hasDefault

	if len(wire.Functions) > 0 {
		report.UnsupportedModelFeatures = append(report.UnsupportedModelFeatures,
			fmt.Sprintf("local_functions: %d function(s)", len(wire.Functions)))
	}

	if len(wire.TrainingInfo) > 0 {
		report.UnsupportedModelFeatures = append(report.UnsupportedModelFeatures,
			fmt.Sprintf("training_information: %d entry(s)", len(wire.TrainingInfo)))
	}

	if wire.Graph != nil {
		// Top-level and subgraph envelope features are collected in collectGraphEnvelope.
	}
}

const maxSubgraphDepth = 64

func collectGraphEnvelope(g *onnxpb.GraphProto, usedDomains map[string]bool, report *Report, depth int) {
	if g == nil || depth > maxSubgraphDepth {
		return
	}

	if len(g.SparseInitializer) > 0 {
		report.UnsupportedModelFeatures = append(report.UnsupportedModelFeatures,
			fmt.Sprintf("sparse_tensors: %d sparse initializer(s)", len(g.SparseInitializer)))
	}

	if len(g.QuantizationAnnotation) > 0 {
		report.UnsupportedModelFeatures = append(report.UnsupportedModelFeatures,
			fmt.Sprintf("quantization_annotation: %d annotation(s)", len(g.QuantizationAnnotation)))
	}

	for _, lists := range [][]*onnxpb.ValueInfoProto{g.Input, g.Output, g.ValueInfo} {
		for _, vi := range lists {
			if vi != nil && vi.Type != nil && vi.Type.Value != nil {
				if _, dense := vi.Type.Value.(*onnxpb.TypeProto_TensorType); !dense {
					report.UnsupportedModelFeatures = append(report.UnsupportedModelFeatures,
						fmt.Sprintf("non_tensor_value_info: %q", vi.GetName()))
				}
			}
		}
	}

	for _, node := range g.Node {
		if node == nil {
			continue
		}

		usedDomains[node.GetDomain()] = true
		for _, attr := range node.Attribute {
			if attr == nil {
				continue
			}

			if attr.G != nil {
				collectGraphEnvelope(attr.G, usedDomains, report, depth+1)
			}

			for _, sg := range attr.Graphs {
				collectGraphEnvelope(sg, usedDomains, report, depth+1)
			}
		}
	}
}

func (a *Analyzer) inspectInitializers(graph *onnxpb.GraphProto, report *Report) (valueTypes map[string]int32) {
	valueTypes = make(map[string]int32)
	type dtypeBucket struct {
		count int
		bytes int64
	}

	buckets := make(map[int32]*dtypeBucket)
	var collect func(g *onnxpb.GraphProto, top bool, depth int)
	collect = func(g *onnxpb.GraphProto, top bool, depth int) {
		if g == nil || depth > maxSubgraphDepth {
			return
		}

		for _, tensor := range g.Initializer {
			if tensor == nil {
				continue
			}

			if top {
				name := tensor.GetName()
				dt := tensor.GetDataType()
				if name != "" && dt != 0 {
					valueTypes[name] = dt
				}
			}

			dt := tensor.GetDataType()
			bytes := estimateTensorBytes(tensor)
			report.InitializerCount++
			report.InitializerBytes += bytes
			if bytes > report.MaxInitializerTensorBytes {
				report.MaxInitializerTensorBytes = bytes
			}

			if tensor.GetDataLocation() == onnxpb.TensorProto_EXTERNAL {
				report.ExternalInitializerCount++
			}

			bucket, ok := buckets[dt]
			if !ok {
				bucket = &dtypeBucket{}
				buckets[dt] = bucket
			}

			bucket.count++
			bucket.bytes += bytes
		}

		for _, node := range g.Node {
			if node == nil {
				continue
			}

			for _, attr := range node.Attribute {
				if attr == nil {
					continue
				}

				if attr.G != nil {
					collect(attr.G, false, depth+1)
				}

				for _, sg := range attr.Graphs {
					collect(sg, false, depth+1)
				}
			}
		}
	}

	collect(graph, true, 0)

	var dtypes []int32
	for dt := range buckets {
		dtypes = append(dtypes, dt)
	}

	sort.Slice(dtypes, func(i, j int) bool { return dtypes[i] < dtypes[j] })
	for _, dt := range dtypes {
		bucket := buckets[dt]
		report.InitializerByDType = append(report.InitializerByDType, InitializerSummary{
			DataType:  dtypeName(dt),
			Count:     bucket.count,
			Bytes:     bucket.bytes,
			Supported: isSupportedDType(dt),
		})
	}

	return valueTypes
}

func (a *Analyzer) inspectIO(graph *onnxpb.GraphProto, valueTypes map[string]int32, report *Report) {
	initializerSet := make(map[string]bool, len(graph.Initializer))
	for _, init := range graph.Initializer {
		if init != nil && init.GetName() != "" {
			initializerSet[init.GetName()] = true
		}
	}

	for _, vi := range graph.Input {
		contract := extractValueContract(vi, initializerSet[vi.GetName()])
		if dt := valueInfoDType(vi); dt != 0 && vi.GetName() != "" {
			valueTypes[vi.GetName()] = dt
		}

		report.Inputs = append(report.Inputs, contract)
	}

	for _, vi := range graph.Output {
		contract := extractValueContract(vi, false)
		if dt := valueInfoDType(vi); dt != 0 && vi.GetName() != "" {
			valueTypes[vi.GetName()] = dt
		}

		report.Outputs = append(report.Outputs, contract)
	}
}

func (a *Analyzer) seedDeclaredValueInfo(graph *onnxpb.GraphProto, valueTypes map[string]int32) {
	for _, vi := range graph.ValueInfo {
		if vi == nil || vi.GetName() == "" {
			continue
		}

		if dt := valueInfoDType(vi); dt != 0 {
			if _, exists := valueTypes[vi.GetName()]; !exists {
				valueTypes[vi.GetName()] = dt
			}
		}
	}
}

func (a *Analyzer) inspectOperators(graph *onnxpb.GraphProto, valueTypes map[string]int32, report *Report) {
	aggregates := make(map[opKey]*opAggregate)
	var keys []opKey

	a.walkOperators(graph, valueTypes, report, aggregates, &keys, 0)

	sort.Slice(keys, func(i, j int) bool {
		if keys[i].domain != keys[j].domain {
			return keys[i].domain < keys[j].domain
		}

		return keys[i].opType < keys[j].opType
	})

	for _, key := range keys {
		agg := aggregates[key]
		report.Operators = append(report.Operators, OperatorSummary{
			Domain:         agg.key.domain,
			OpType:         agg.key.opType,
			NodeCount:      agg.nodeCount,
			InputDTypes:    sortedKeys(agg.inDTypes),
			OutputDTypes:   sortedKeys(agg.outDTypes),
			Attributes:     sortedKeys(agg.attrs),
			Classification: agg.classification,
			NearestSchemas: agg.nearestSchemas,
			Reasons:        sortedKeys(agg.reasons),
		})
	}
}

func (a *Analyzer) walkOperators(
	graph *onnxpb.GraphProto,
	valueTypes map[string]int32,
	report *Report,
	aggregates map[opKey]*opAggregate,
	keys *[]opKey,
	depth int,
) {
	if graph == nil || depth > maxSubgraphDepth {
		return
	}

	localTypes := valueTypes
	if depth > 0 {
		localTypes = maps.Clone(valueTypes)
		if localTypes == nil {
			localTypes = make(map[string]int32)
		}

		for _, init := range graph.Initializer {
			if init != nil && init.GetName() != "" && init.GetDataType() != 0 {
				localTypes[init.GetName()] = init.GetDataType()
			}
		}

		for _, lists := range [][]*onnxpb.ValueInfoProto{graph.Input, graph.Output, graph.ValueInfo} {
			for _, vi := range lists {
				if vi != nil && vi.GetName() != "" {
					if dt := valueInfoDType(vi); dt != 0 {
						localTypes[vi.GetName()] = dt
					}
				}
			}
		}
	}

	report.NodeCount += len(graph.Node)
	for _, node := range graph.Node {
		if node == nil {
			continue
		}

		key := opKey{domain: node.GetDomain(), opType: node.GetOpType()}
		agg, exists := aggregates[key]
		if !exists {
			agg = &opAggregate{
				key:       key,
				inDTypes:  make(map[string]bool),
				outDTypes: make(map[string]bool),
				attrs:     make(map[string]bool),
				reasons:   make(map[string]bool),
			}
			aggregates[key] = agg
			*keys = append(*keys, key)
		}

		agg.nodeCount++

		inTypes := make([]int32, len(node.Input))
		for slot, name := range node.Input {
			if name == "" {
				continue
			}

			dt := localTypes[name]
			inTypes[slot] = dt
			agg.inDTypes[fmt.Sprintf("in%d:%s", slot, dtypeName(dt))] = true
		}

		inferredOuts := inferNodeOutputDTypes(node, inTypes)
		outTypes := make([]int32, len(node.Output))
		for slot, name := range node.Output {
			if name == "" {
				continue
			}

			dt := localTypes[name]
			if dt == 0 && slot < len(inferredOuts) && inferredOuts[slot] != 0 {
				dt = inferredOuts[slot]
				localTypes[name] = dt
			}

			outTypes[slot] = dt
			agg.outDTypes[fmt.Sprintf("out%d:%s", slot, dtypeName(dt))] = true
		}

		for _, attr := range node.Attribute {
			if attr == nil {
				continue
			}

			agg.attrs[formatAttrSummary(node.GetOpType(), attr)] = true
		}

		nodeClass, schemas, reasons := a.classifyNode(node, report.PrimaryOpset, inTypes, outTypes)
		agg.classification = mergeClassification(agg.classification, nodeClass)
		if len(agg.nearestSchemas) == 0 && len(schemas) > 0 {
			agg.nearestSchemas = schemas
		}

		for _, reason := range reasons {
			agg.reasons[reason] = true
		}

		for _, attr := range node.Attribute {
			if attr == nil {
				continue
			}

			if attr.G != nil {
				a.walkOperators(attr.G, localTypes, report, aggregates, keys, depth+1)
			}

			for _, sg := range attr.Graphs {
				a.walkOperators(sg, localTypes, report, aggregates, keys, depth+1)
			}
		}
	}
}

func (a *Analyzer) classifyNode(node *onnxpb.NodeProto, opset int64, inTypes, outTypes []int32) (class string, schemas, reasons []string) {
	domain := node.GetDomain()
	opType := node.GetOpType()
	key := opKey{domain: domain, opType: opType}

	if domain != "" || node.GetOverload() != "" {
		return ClassUnsupportedOp, nil, []string{fmt.Sprintf("custom domain %q or overload %q unsupported", domain, node.GetOverload())}
	}

	records := a.byOp[key]
	if len(records) == 0 {
		return ClassUnsupportedOp, nil, []string{"operator not present in capabilities.json"}
	}

	schemas = describeRecordVersions(records)

	var (
		record capability.Record
		err    error
	)

	if opset > 0 {
		record, err = a.registry.Resolve(domain, opType, opset)
	} else {
		err = fmt.Errorf("missing primary opset")
	}

	if err != nil {
		nearest := selectNearestRecord(records, opset)
		reasons = append(reasons, fmt.Sprintf("opset %d not supported (available: %s)", opset, strings.Join(schemas, ", ")))
		attrReasons := checkNodeAttrsAndArity(node, nearest)
		reasons = append(reasons, attrReasons...)
		dtypeReasons := checkNodeDTypes(node, nearest, inTypes, outTypes)
		reasons = append(reasons, dtypeReasons...)
		return ClassUnsupportedOpset, schemas, reasons
	}

	if record.Status != "implemented" {
		reasons = append(reasons, fmt.Sprintf("schema %d is %s (%s)", record.SchemaVersion, record.Status, record.Task))
		return ClassUnsupportedOpset, schemas, reasons
	}

	attrReasons := checkNodeAttrsAndArity(node, record)
	dtypeReasons := checkNodeDTypes(node, record, inTypes, outTypes)
	reasons = append(reasons, attrReasons...)
	reasons = append(reasons, dtypeReasons...)

	if len(attrReasons) > 0 {
		return ClassUnsupportedAttr, schemas, reasons
	}

	if len(dtypeReasons) > 0 {
		return ClassUnsupportedDType, schemas, reasons
	}

	return ClassSupported, schemas, nil
}

func (a *Analyzer) collectBlockingGaps(report *Report) {
	if report.IRVersion < 4 || report.IRVersion > 10 {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "ENVELOPE",
			Detail:   fmt.Sprintf("IR version %d unsupported (runtime requires IR 4..10)", report.IRVersion),
		})
	}

	var hasDefault bool
	for _, imp := range report.OpsetImports {
		if imp.Domain == "" && imp.ProfileAccepted {
			hasDefault = true
		}

		if !imp.ProfileAccepted {
			detail := fmt.Sprintf("opset import domain=%q version=%d rejected by profile (requires empty domain opset 11..21)", imp.Domain, imp.Version)
			if imp.Domain != "" {
				detail = fmt.Sprintf("opset import domain=%q version=%d referenced by graph nodes or missing graph", imp.Domain, imp.Version)
			}

			report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
				Category: "ENVELOPE",
				Detail:   detail,
			})
		}
	}

	if !hasDefault {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "ENVELOPE",
			Detail:   "missing default empty-domain opset import (requires opset 11..21)",
		})
	}

	for _, feature := range report.UnsupportedModelFeatures {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "ENVELOPE",
			Detail:   feature,
		})
	}

	if report.FileBytes > 64<<20 {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "LIMITS",
			Detail:   fmt.Sprintf("file size %d bytes exceeds default MaxModelBytes (%d)", report.FileBytes, 64<<20),
		})
	}

	if report.InitializerBytes > 256<<20 {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "LIMITS",
			Detail:   fmt.Sprintf("total initializer bytes %d exceeds default MaxInitializerBytes (%d)", report.InitializerBytes, 256<<20),
		})
	}

	if report.MaxInitializerTensorBytes > 64<<20 {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "LIMITS",
			Detail:   fmt.Sprintf("largest initializer tensor %d bytes exceeds default MaxTensorBytes (%d)", report.MaxInitializerTensorBytes, 64<<20),
		})
	}

	if report.ExternalInitializerCount > 0 {
		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: "EXTERNAL_DATA",
			Detail:   fmt.Sprintf("%d initializer(s) use EXTERNAL data location (requires explicit ExternalDataResolver)", report.ExternalInitializerCount),
		})
	}

	for _, in := range report.Inputs {
		if !in.SupportedDType {
			report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
				Category: "INPUT_CONTRACT",
				Detail:   fmt.Sprintf("input %q has unsupported dtype %s", in.Name, in.DataType),
			})
		}

		if !in.ShapeKnown {
			report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
				Category: "INPUT_CONTRACT",
				Detail:   fmt.Sprintf("input %q has unknown rank", in.Name),
			})
		}
	}

	for _, out := range report.Outputs {
		if !out.SupportedDType {
			report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
				Category: "OUTPUT_CONTRACT",
				Detail:   fmt.Sprintf("output %q has unsupported dtype %s", out.Name, out.DataType),
			})
		}
	}

	for _, init := range report.InitializerByDType {
		if !init.Supported {
			report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
				Category: "INITIALIZER_DTYPE",
				Detail:   fmt.Sprintf("initializers of dtype %s (%d tensors, %d bytes) unsupported", init.DataType, init.Count, init.Bytes),
			})
		}
	}

	for _, op := range report.Operators {
		if op.Classification == ClassSupported {
			continue
		}

		report.BlockingGaps = append(report.BlockingGaps, BlockingGap{
			Category: op.Classification,
			Detail:   fmt.Sprintf("(%q, %s) x%d: %s", op.Domain, op.OpType, op.NodeCount, strings.Join(op.Reasons, "; ")),
		})
	}
}

func (a *Analyzer) attemptLoads(ctx context.Context, modelPath, goldenPath string, opts AnalyzeOptions, report *Report) {
	var resolver onnx.ExternalDataResolver
	if report.ExternalInitializerCount > 0 {
		dirResolver, resErr := onnx.NewDirectoryResolver(filepath.Dir(modelPath))
		if resErr == nil {
			resolver = dirResolver
		}
	}

	execution := onnx.ExecutionOptions{
		Device:              opts.Device,
		WeightPrecision:     opts.WeightPrecision,
		ActivationPrecision: opts.ActivationPrecision,
	}
	model, err := onnx.LoadFile(ctx, modelPath, onnx.Options{
		Execution:    execution,
		ExternalData: resolver,
	})
	loadMode := "default"
	if err != nil {
		report.DefaultLoadError = err.Error()
		model, err = onnx.LoadFile(ctx, modelPath, onnx.Options{
			Limits:       expandedLimitsForReport(report),
			Execution:    execution,
			ExternalData: resolver,
		})
		if err != nil {
			report.ExpandedLoadError = err.Error()
		} else {
			report.ExpandedLoadSucceeded = true
			loadMode = "expanded"
		}
	} else {
		report.LoadSucceeded = true
	}

	if model == nil {
		return
	}
	defer func() {
		if model != nil {
			_ = model.Close()
		}
	}()

	if goldenPath == "" {
		if opts.Warmup > 0 || opts.Iters > 1 {
			report.Benchmark = runSyntheticBenchmark(ctx, model, report.Inputs, loadMode, opts)
			if report.Benchmark != nil && isResourceLimitError(report.Benchmark.Error) && loadMode == "default" {
				if expandedModel, ok := reloadWithExpandedLimits(ctx, modelPath, report, execution, resolver); ok {
					_ = model.Close()
					model, loadMode = expandedModel, "expanded"
					report.Benchmark = runSyntheticBenchmark(ctx, model, report.Inputs, loadMode, opts)
				}
			}
		}
		return
	}

	suite, suiteErr := NewGoldenSuite(goldenPath)
	if suiteErr != nil {
		report.Parity = &ParityReport{
			CasePath:  goldenPath,
			LoadMode:  loadMode,
			Device:    opts.Device.String(),
			Precision: opts.PrecisionLabel,
			Error:     suiteErr.Error(),
		}
		return
	}

	report.Parity = suite.VerifyWithOptions(ctx, model, loadMode, opts, opts.Device.String())
	if report.Parity != nil && isResourceLimitError(report.Parity.Error) && loadMode == "default" {
		if expandedModel, ok := reloadWithExpandedLimits(ctx, modelPath, report, execution, resolver); ok {
			_ = model.Close()
			model, loadMode = expandedModel, "expanded"
			report.Parity = suite.VerifyWithOptions(ctx, model, loadMode, opts, opts.Device.String())
		}
	}
}

func expandedLimitsForReport(report *Report) onnx.Limits {
	return onnx.Limits{
		MaxModelBytes:       max(report.FileBytes+1<<20, 4<<30),
		MaxLoadBytes:        max(report.FileBytes*32+report.InitializerBytes*32, 4<<30),
		MaxInitializerBytes: max(report.InitializerBytes*4+256<<20, 4<<30),
		MaxTensorBytes:      max(report.MaxInitializerTensorBytes*4+64<<20, 4<<30),
		MaxLiveBytes:        max(report.FileBytes*32, 4<<30),
		MaxWorkspaceBytes:   max(report.FileBytes*16, 4<<30),
	}
}

func isResourceLimitError(errMsg string) bool {
	return strings.Contains(errMsg, "resource limit exceeded")
}

func reloadWithExpandedLimits(
	ctx context.Context,
	modelPath string,
	report *Report,
	execution onnx.ExecutionOptions,
	resolver onnx.ExternalDataResolver,
) (*onnx.Model, bool) {
	expandedModel, err := onnx.LoadFile(ctx, modelPath, onnx.Options{
		Limits:       expandedLimitsForReport(report),
		Execution:    execution,
		ExternalData: resolver,
	})
	if err != nil {
		report.ExpandedLoadError = err.Error()
		return nil, false
	}

	report.ExpandedLoadSucceeded = true
	return expandedModel, true
}

func extractValueContract(vi *onnxpb.ValueInfoProto, defaulted bool) (contract ValueContract) {
	if vi == nil {
		return contract
	}

	contract.Name = vi.GetName()
	contract.Defaulted = defaulted
	dt := valueInfoDType(vi)
	contract.DataType = dtypeName(dt)
	contract.SupportedDType = isSupportedDType(dt)

	if vi.Type == nil {
		return contract
	}

	typed, ok := vi.Type.Value.(*onnxpb.TypeProto_TensorType)
	if !ok || typed == nil || typed.TensorType == nil || typed.TensorType.Shape == nil {
		return contract
	}

	contract.ShapeKnown = true
	for axis, dim := range typed.TensorType.Shape.Dim {
		var ds DimensionSummary
		if dim == nil {
			ds.Kind = "unknown"
		} else {
			switch v := dim.Value.(type) {
			case *onnxpb.TensorShapeProto_Dimension_DimValue:
				ds.Kind = "fixed"
				ds.Value = v.DimValue
			case *onnxpb.TensorShapeProto_Dimension_DimParam:
				ds.Kind = "symbolic"
				ds.Symbol = v.DimParam
			default:
				ds.Kind = "unknown"
			}
		}

		if axis > 0 && ds.Kind != "fixed" {
			contract.NonLeadingDynamicAxes = append(contract.NonLeadingDynamicAxes, axis)
		}

		contract.Dimensions = append(contract.Dimensions, ds)
	}

	return contract
}

func valueInfoDType(vi *onnxpb.ValueInfoProto) (dt int32) {
	if vi == nil || vi.Type == nil {
		return 0
	}

	typed, ok := vi.Type.Value.(*onnxpb.TypeProto_TensorType)
	if !ok || typed == nil || typed.TensorType == nil {
		return 0
	}

	return typed.TensorType.GetElemType()
}

func isSupportedDType(dt int32) (supported bool) {
	return dt == int32(onnxpb.TensorProto_FLOAT) ||
		dt == int32(onnxpb.TensorProto_FLOAT16) ||
		dt == int32(onnxpb.TensorProto_INT64) ||
		dt == int32(onnxpb.TensorProto_INT32) ||
		dt == int32(onnxpb.TensorProto_INT8) ||
		dt == int32(onnxpb.TensorProto_UINT8) ||
		dt == int32(onnxpb.TensorProto_BOOL)
}

func dtypeName(dt int32) (name string) {
	switch onnxpb.TensorProto_DataType(dt) {
	case onnxpb.TensorProto_UNDEFINED:
		return "unknown"
	case onnxpb.TensorProto_FLOAT:
		return "float32"
	case onnxpb.TensorProto_INT64:
		return "int64"
	case onnxpb.TensorProto_INT32:
		return "int32"
	case onnxpb.TensorProto_UINT8:
		return "uint8"
	case onnxpb.TensorProto_INT8:
		return "int8"
	case onnxpb.TensorProto_UINT16:
		return "uint16"
	case onnxpb.TensorProto_INT16:
		return "int16"
	case onnxpb.TensorProto_BOOL:
		return "bool"
	case onnxpb.TensorProto_FLOAT16:
		return "float16"
	case onnxpb.TensorProto_DOUBLE:
		return "float64"
	case onnxpb.TensorProto_BFLOAT16:
		return "bfloat16"
	case onnxpb.TensorProto_STRING:
		return "string"
	}

	if raw, ok := onnxpb.TensorProto_DataType_name[dt]; ok {
		return strings.ToLower(raw)
	}

	return fmt.Sprintf("dtype(%d)", dt)
}

func estimateTensorBytes(t *onnxpb.TensorProto) (bytes int64) {
	if t == nil {
		return 0
	}

	if len(t.RawData) > 0 {
		return int64(len(t.RawData))
	}

	if onnxpb.TensorProto_DataType(t.GetDataType()) == onnxpb.TensorProto_STRING {
		for _, entry := range t.StringData {
			bytes += int64(len(entry))
		}
		return bytes
	}

	elems := int64(1)
	for _, d := range t.Dims {
		if d < 0 {
			return 0
		}

		elems *= d
	}

	switch onnxpb.TensorProto_DataType(t.GetDataType()) {
	case onnxpb.TensorProto_FLOAT, onnxpb.TensorProto_INT32, onnxpb.TensorProto_UINT32:
		return elems * 4
	case onnxpb.TensorProto_INT64, onnxpb.TensorProto_UINT64, onnxpb.TensorProto_DOUBLE, onnxpb.TensorProto_COMPLEX64:
		return elems * 8
	case onnxpb.TensorProto_FLOAT16, onnxpb.TensorProto_BFLOAT16, onnxpb.TensorProto_INT16, onnxpb.TensorProto_UINT16:
		return elems * 2
	case onnxpb.TensorProto_BOOL, onnxpb.TensorProto_INT8, onnxpb.TensorProto_UINT8,
		onnxpb.TensorProto_FLOAT8E4M3FN, onnxpb.TensorProto_FLOAT8E4M3FNUZ,
		onnxpb.TensorProto_FLOAT8E5M2, onnxpb.TensorProto_FLOAT8E5M2FNUZ:
		return elems
	case onnxpb.TensorProto_COMPLEX128:
		return elems * 16
	case onnxpb.TensorProto_INT4, onnxpb.TensorProto_UINT4:
		return (elems + 1) / 2
	default:
		return 0
	}
}

func inferNodeOutputDTypes(node *onnxpb.NodeProto, inTypes []int32) (outTypes []int32) {
	outTypes = make([]int32, len(node.Output))
	if len(outTypes) == 0 {
		return outTypes
	}

	op := node.GetOpType()
	switch op {
	case "Constant":
		for _, attr := range node.Attribute {
			switch attr.GetName() {
			case "value":
				if attr.T != nil {
					outTypes[0] = attr.T.GetDataType()
				}
			case "value_float", "value_floats":
				outTypes[0] = int32(onnxpb.TensorProto_FLOAT)
			case "value_int", "value_ints":
				outTypes[0] = int32(onnxpb.TensorProto_INT64)
			case "value_string", "value_strings":
				outTypes[0] = int32(onnxpb.TensorProto_STRING)
			}
		}
	case "Cast":
		for _, attr := range node.Attribute {
			if attr.GetName() == "to" {
				outTypes[0] = int32(attr.GetI())
			}
		}
	case "ConstantOfShape":
		outTypes[0] = int32(onnxpb.TensorProto_FLOAT)
		for _, attr := range node.Attribute {
			if attr.GetName() == "value" && attr.T != nil {
				outTypes[0] = attr.T.GetDataType()
			}
		}
	case "Shape", "Size", "ArgMax", "ArgMin", "NonZero":
		outTypes[0] = int32(onnxpb.TensorProto_INT64)
	case "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "And", "Or", "Xor", "Not", "IsNaN", "IsInf":
		outTypes[0] = int32(onnxpb.TensorProto_BOOL)
	case "Where":
		if len(inTypes) >= 3 {
			if inTypes[1] != 0 {
				outTypes[0] = inTypes[1]
			} else {
				outTypes[0] = inTypes[2]
			}
		}
	case "OneHot":
		if len(inTypes) >= 3 {
			outTypes[0] = inTypes[2]
		}
	case "TopK":
		if len(inTypes) > 0 {
			outTypes[0] = inTypes[0]
		}

		if len(outTypes) > 1 {
			outTypes[1] = int32(onnxpb.TensorProto_INT64)
		}
	case "RandomUniform", "RandomUniformLike", "RandomNormal", "RandomNormalLike", "EyeLike":
		var dtype int32
		for _, attr := range node.Attribute {
			if attr.GetName() == "dtype" {
				dtype = int32(attr.GetI())
			}
		}

		if dtype == 0 && len(inTypes) > 0 && inTypes[0] != 0 {
			dtype = inTypes[0]
		}

		if dtype == 0 {
			dtype = int32(onnxpb.TensorProto_FLOAT)
		}

		outTypes[0] = dtype
	case "QuantizeLinear":
		if len(inTypes) >= 3 && inTypes[2] != 0 {
			outTypes[0] = inTypes[2]
		} else {
			outTypes[0] = int32(onnxpb.TensorProto_UINT8)
			for _, attr := range node.Attribute {
				if attr.GetName() == "output_dtype" && attr.GetI() == int64(onnxpb.TensorProto_INT8) {
					outTypes[0] = int32(onnxpb.TensorProto_INT8)
				}
			}
		}
	case "DequantizeLinear":
		if len(inTypes) >= 2 && inTypes[1] != 0 {
			outTypes[0] = inTypes[1]
		}
	case "DynamicQuantizeLinear":
		outTypes[0] = int32(onnxpb.TensorProto_UINT8)
		if len(outTypes) > 1 {
			outTypes[1] = int32(onnxpb.TensorProto_FLOAT)
		}

		if len(outTypes) > 2 {
			outTypes[2] = int32(onnxpb.TensorProto_UINT8)
		}
	case "MatMulInteger", "ConvInteger":
		outTypes[0] = int32(onnxpb.TensorProto_INT32)
	default:
		if len(inTypes) > 0 && inTypes[0] != 0 {
			for i := range outTypes {
				outTypes[i] = inTypes[0]
			}
		}
	}

	return outTypes
}

func formatAttrSummary(opType string, attr *onnxpb.AttributeProto) (summary string) {
	name := attr.GetName()
	kind := attr.GetType().String()
	switch attr.GetType() {
	case onnxpb.AttributeProto_INT:
		if opType == "Cast" && name == "to" {
			return fmt.Sprintf("%s:%s=%d(%s)", name, kind, attr.GetI(), dtypeName(int32(attr.GetI())))
		}

		return fmt.Sprintf("%s:%s=%d", name, kind, attr.GetI())
	case onnxpb.AttributeProto_FLOAT:
		return fmt.Sprintf("%s:%s=%g", name, kind, attr.GetF())
	case onnxpb.AttributeProto_STRING:
		return fmt.Sprintf("%s:%s=%q", name, kind, string(attr.GetS()))
	case onnxpb.AttributeProto_INTS:
		if len(attr.Ints) <= 6 {
			return fmt.Sprintf("%s:%s=%v", name, kind, attr.Ints)
		}

		return fmt.Sprintf("%s:%s(len=%d)", name, kind, len(attr.Ints))
	case onnxpb.AttributeProto_TENSOR:
		if attr.T != nil {
			return fmt.Sprintf("%s:%s(%s %v)", name, kind, dtypeName(attr.T.GetDataType()), attr.T.Dims)
		}
	}

	return fmt.Sprintf("%s:%s", name, kind)
}

func checkNodeAttrsAndArity(node *onnxpb.NodeProto, record capability.Record) (reasons []string) {
	if len(node.Input) < record.Inputs.Min || len(node.Input) > record.Inputs.Max {
		reasons = append(reasons, fmt.Sprintf("input count %d outside [%d,%d]", len(node.Input), record.Inputs.Min, record.Inputs.Max))
	}

	if len(node.Output) < record.Outputs.Min || len(node.Output) > record.Outputs.Max {
		reasons = append(reasons, fmt.Sprintf("output count %d outside [%d,%d]", len(node.Output), record.Outputs.Min, record.Outputs.Max))
	}

	seen := make(map[string]bool)
	for _, attr := range node.Attribute {
		if attr == nil {
			continue
		}

		name := attr.GetName()
		seen[name] = true
		allowed, exists := record.Attributes[name]
		if !exists {
			reasons = append(reasons, fmt.Sprintf("attribute %q not supported by %s-%d", name, record.Operator, record.SchemaVersion))
			continue
		}

		gotType := attr.GetType().String()
		if gotType != allowed.Type {
			reasons = append(reasons, fmt.Sprintf("attribute %q type %s != %s", name, gotType, allowed.Type))
		}

		if r := checkSpecialAttrValue(record.Operator, attr); r != "" {
			reasons = append(reasons, r)
		}
	}

	for name, spec := range record.Attributes {
		if spec.Required && !seen[name] {
			reasons = append(reasons, fmt.Sprintf("required attribute %q missing", name))
		}
	}

	return reasons
}

func checkSpecialAttrValue(opType string, attr *onnxpb.AttributeProto) (reason string) {
	name := attr.GetName()
	switch opType {
	case "LayerNormalization":
		if name == "stash_type" && attr.GetI() != 1 {
			return fmt.Sprintf("stash_type=%d unsupported (require 1)", attr.GetI())
		}
	case "MaxPool":
		if name == "storage_order" && attr.GetI() != 0 {
			return fmt.Sprintf("storage_order=%d unsupported (require 0)", attr.GetI())
		}
	case "BatchNormalization":
		if name == "training_mode" && attr.GetI() != 0 {
			return fmt.Sprintf("training_mode=%d unsupported (require 0)", attr.GetI())
		}
	case "Pad":
		if name == "mode" && string(attr.GetS()) == "wrap" {
			return "Pad mode=\"wrap\" unsupported"
		}
	case "Gelu":
		if name == "approximate" {
			val := string(attr.GetS())
			if val != "none" && val != "tanh" {
				return fmt.Sprintf("Gelu approximate=%q unsupported", val)
			}
		}
	case "Resize":
		switch name {
		case "mode":
			val := string(attr.GetS())
			if val != "nearest" && val != "linear" && val != "cubic" {
				return fmt.Sprintf("Resize mode=%q invalid", val)
			}
		case "coordinate_transformation_mode":
			val := string(attr.GetS())
			if val == "tf_crop_and_resize" {
				return "Resize coordinate_transformation_mode=\"tf_crop_and_resize\" unsupported"
			}
		case "antialias":
			if attr.GetI() != 0 {
				return fmt.Sprintf("Resize antialias=%d unsupported (require 0)", attr.GetI())
			}
		case "exclude_outside":
			if attr.GetI() != 0 {
				return fmt.Sprintf("Resize exclude_outside=%d unsupported (require 0)", attr.GetI())
			}
		}
	case "QuantizeLinear":
		switch name {
		case "saturate":
			if attr.GetI() != 1 {
				return fmt.Sprintf("QuantizeLinear saturate=%d unsupported (require 1)", attr.GetI())
			}
		case "block_size":
			if attr.GetI() != 0 {
				return fmt.Sprintf("QuantizeLinear block_size=%d unsupported (require 0)", attr.GetI())
			}
		case "output_dtype":
			if v := attr.GetI(); v != 0 && v != int64(onnxpb.TensorProto_UINT8) && v != int64(onnxpb.TensorProto_INT8) {
				return fmt.Sprintf("QuantizeLinear output_dtype=%d unsupported", v)
			}
		}
	case "DequantizeLinear":
		if name == "block_size" && attr.GetI() != 0 {
			return fmt.Sprintf("DequantizeLinear block_size=%d unsupported (require 0)", attr.GetI())
		}
	case "ArgMax":
		if (name == "keepdims" || name == "select_last_index") && attr.GetI() != 0 && attr.GetI() != 1 {
			return fmt.Sprintf("ArgMax %s=%d unsupported (require 0 or 1)", name, attr.GetI())
		}
	}

	return ""
}

func checkNodeDTypes(node *onnxpb.NodeProto, record capability.Record, inTypes, outTypes []int32) (reasons []string) {
	op := record.Operator
	if op == "Constant" {
		for _, attr := range node.Attribute {
			if attr == nil {
				continue
			}

			switch attr.GetName() {
			case "value":
				if attr.T != nil && !isSupportedDType(attr.T.GetDataType()) {
					reasons = append(reasons, fmt.Sprintf("Constant value tensor dtype %s unsupported", dtypeName(attr.T.GetDataType())))
				}
			case "value_string", "value_strings":
				reasons = append(reasons, fmt.Sprintf("Constant attribute %s unsupported", attr.GetName()))
			}
		}

		return reasons
	}

	if op == "Cast" {
		for _, attr := range node.Attribute {
			if attr != nil && attr.GetName() == "to" && !isSupportedDType(int32(attr.GetI())) {
				reasons = append(reasons, fmt.Sprintf("Cast target dtype %s unsupported", dtypeName(int32(attr.GetI()))))
			}
		}
	}

	if op == "ConstantOfShape" {
		for _, attr := range node.Attribute {
			if attr != nil && attr.GetName() == "value" && attr.T != nil && !isSupportedDType(attr.T.GetDataType()) {
				reasons = append(reasons, fmt.Sprintf("ConstantOfShape value dtype %s unsupported", dtypeName(attr.T.GetDataType())))
			}
		}
	}

	for slot, dt := range inTypes {
		if dt == 0 {
			continue
		}

		if !acceptsOperatorInputDType(op, record.SchemaVersion, slot, record.DataTypes, dt) {
			reasons = append(reasons, fmt.Sprintf("input[%d] dtype %s unsupported (allowed: %v)", slot, dtypeName(dt), record.DataTypes))
		}
	}

	for slot, dt := range outTypes {
		if dt == 0 {
			continue
		}

		if !acceptsOperatorOutputDType(op, record.DataTypes, dt) {
			reasons = append(reasons, fmt.Sprintf("output[%d] dtype %s unsupported (allowed: %v)", slot, dtypeName(dt), record.DataTypes))
		}
	}

	return reasons
}

func acceptsOperatorOutputDType(op string, allowed []string, dt int32) (accepted bool) {
	switch op {
	case "Less", "LessOrEqual", "Greater", "GreaterOrEqual":
		return dt == int32(onnxpb.TensorProto_BOOL)
	case "Shape", "Size", "ArgMax":
		return dt == int32(onnxpb.TensorProto_INT64)
	case "QuantizeLinear":
		return dt == int32(onnxpb.TensorProto_UINT8) || dt == int32(onnxpb.TensorProto_INT8)
	case "DequantizeLinear":
		return dt == int32(onnxpb.TensorProto_FLOAT) || dt == int32(onnxpb.TensorProto_FLOAT16)
	case "DynamicQuantizeLinear":
		return dt == int32(onnxpb.TensorProto_UINT8) || dt == int32(onnxpb.TensorProto_FLOAT)
	case "MatMulInteger", "ConvInteger":
		return dt == int32(onnxpb.TensorProto_INT32)
	}

	return acceptsOperatorDTypeList(allowed, dt)
}

func acceptsOperatorInputDType(op string, schemaVersion int64, slot int, allowed []string, dt int32) (accepted bool) {
	if dt == int32(onnxpb.TensorProto_INT64) {
		switch {
		case (op == "ReduceMean" || op == "ReduceMax" || op == "ReduceMin") && schemaVersion >= 18 && slot == 1:
			return true
		case op == "ReduceSum" && schemaVersion >= 13 && slot == 1:
			return true
		case op == "Slice" && slot > 0:
			return true
		case op == "Split" && slot == 1:
			return true
		case op == "ConstantOfShape" && slot == 0:
			return true
		case op == "Pad" && (slot == 1 || slot == 3):
			return true
		case (op == "Expand" || op == "Tile") && slot == 1:
			return true
		case (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze" || op == "Gather" || op == "Trilu") && slot == 1:
			return true
		case op == "Resize" && slot == 3:
			return true
		}
	}

	if op == "Resize" && slot == 3 {
		return dt == int32(onnxpb.TensorProto_INT64)
	}

	if (op == "Reshape" || op == "Squeeze" || op == "Unsqueeze" || op == "Gather" || op == "Trilu" || op == "Tile" || op == "Expand") && slot == 1 {
		return dt == int32(onnxpb.TensorProto_INT64)
	}

	if (op == "ReduceMean" || op == "ReduceMax" || op == "ReduceMin") && schemaVersion >= 18 && slot == 1 {
		return dt == int32(onnxpb.TensorProto_INT64)
	}

	if op == "ReduceSum" && schemaVersion >= 13 && slot == 1 {
		return dt == int32(onnxpb.TensorProto_INT64)
	}

	if op == "Where" && slot == 0 {
		return dt == int32(onnxpb.TensorProto_BOOL)
	}

	if op == "QuantizeLinear" {
		switch slot {
		case 0:
			return dt == int32(onnxpb.TensorProto_FLOAT) || dt == int32(onnxpb.TensorProto_FLOAT16) || dt == int32(onnxpb.TensorProto_INT32)
		case 1:
			return dt == int32(onnxpb.TensorProto_FLOAT) || dt == int32(onnxpb.TensorProto_FLOAT16)
		case 2:
			return dt == int32(onnxpb.TensorProto_UINT8) || dt == int32(onnxpb.TensorProto_INT8)
		}
	}

	if op == "DequantizeLinear" {
		switch slot {
		case 0:
			return dt == int32(onnxpb.TensorProto_UINT8) || dt == int32(onnxpb.TensorProto_INT8) || dt == int32(onnxpb.TensorProto_INT32)
		case 1:
			return dt == int32(onnxpb.TensorProto_FLOAT) || dt == int32(onnxpb.TensorProto_FLOAT16)
		case 2:
			return dt == int32(onnxpb.TensorProto_UINT8) || dt == int32(onnxpb.TensorProto_INT8) || dt == int32(onnxpb.TensorProto_INT32)
		}
	}

	if op == "DynamicQuantizeLinear" {
		return slot == 0 && dt == int32(onnxpb.TensorProto_FLOAT)
	}

	if op == "MatMulInteger" || op == "ConvInteger" {
		return dt == int32(onnxpb.TensorProto_UINT8) || dt == int32(onnxpb.TensorProto_INT8)
	}

	return acceptsOperatorDTypeList(allowed, dt)
}

func acceptsOperatorDTypeList(allowed []string, dt int32) (accepted bool) {
	name := dtypeName(dt)
	for _, entry := range allowed {
		if entry == name {
			return true
		}
	}

	return false
}

func describeRecordVersions(records []capability.Record) (out []string) {
	seen := make(map[string]bool)
	for _, record := range records {
		label := fmt.Sprintf("s%d@opset%d", record.SchemaVersion, record.MinOpset)
		if !seen[label] {
			seen[label] = true
			out = append(out, label)
		}
	}

	return out
}

func selectNearestRecord(records []capability.Record, opset int64) (best capability.Record) {
	best = records[0]
	for _, candidate := range records[1:] {
		if candidate.SchemaVersion <= opset && (best.SchemaVersion > opset || candidate.SchemaVersion > best.SchemaVersion) {
			best = candidate
		} else if best.SchemaVersion > opset && candidate.SchemaVersion < best.SchemaVersion {
			best = candidate
		}
	}

	return best
}

func mergeClassification(current, next string) (out string) {
	if current == "" {
		return next
	}

	rank := map[string]int{
		ClassSupported:        0,
		ClassUnsupportedDType: 1,
		ClassUnsupportedAttr:  2,
		ClassUnsupportedOpset: 3,
		ClassUnsupportedOp:    4,
	}

	if rank[next] > rank[current] {
		return next
	}

	return current
}
