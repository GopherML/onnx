package main

import (
	"fmt"
	"io"
	"sort"
	"strings"
	"time"
)

const (
	// ClassSupported indicates an operator is implemented and matches observed graph usage.
	ClassSupported = "SUPPORTED"
	// ClassUnsupportedOpset indicates an operator exists in the manifest but not for the model opset.
	ClassUnsupportedOpset = "UNSUPPORTED_OPSET"
	// ClassUnsupportedOp indicates an operator has no schema in the manifest or uses a custom domain.
	ClassUnsupportedOp = "UNSUPPORTED_OP"
	// ClassUnsupportedAttr indicates an operator violates attribute, arity, or attribute-value restrictions.
	ClassUnsupportedAttr = "UNSUPPORTED_ATTR"
	// ClassUnsupportedDType indicates an operator receives or produces an unsupported data type.
	ClassUnsupportedDType = "UNSUPPORTED_DTYPE"
)

// OpsetImportSummary records one domain/opset import and profile acceptance.
type OpsetImportSummary struct {
	Domain          string
	Version         int64
	ProfileAccepted bool
}

// DimensionSummary records one tensor dimension from a ValueInfo declaration.
type DimensionSummary struct {
	Kind   string
	Value  int64
	Symbol string
}

// ValueContract describes a graph input or output tensor contract.
type ValueContract struct {
	Name                  string
	DataType              string
	SupportedDType        bool
	ShapeKnown            bool
	Dimensions            []DimensionSummary
	Defaulted             bool
	NonLeadingDynamicAxes []int
}

// InitializerSummary aggregates initializer counts and payload bytes by data type.
type InitializerSummary struct {
	DataType  string
	Count     int
	Bytes     int64
	Supported bool
}

// OperatorSummary describes one unique (domain, op_type) used in the graph.
type OperatorSummary struct {
	Domain         string
	OpType         string
	NodeCount      int
	InputDTypes    []string
	OutputDTypes   []string
	Attributes     []string
	Classification string
	NearestSchemas []string
	Reasons        []string
}

// BlockingGap describes one category-scoped blocker preventing LoadFile or Run.
type BlockingGap struct {
	Category string
	Detail   string
}

// OutputParitySummary reports numeric comparison metrics for one output tensor.
type OutputParitySummary struct {
	Name        string
	DataType    string
	Shape       []int64
	Elements    int64
	MaxAbsDiff  float64
	MeanAbsDiff float64
	MaxRelDiff  float64
	ExactMatch  bool
	Matched     bool
}

// GPUTelemetry captures hardware info and execution counters reported by Model.GPUStats() and Session.GPUStats().
type GPUTelemetry struct {
	Active             bool
	Backend            string
	DeviceDescription  string
	DriverInfo         string
	UMA                bool
	CoopMatFP16Enabled bool
	CoopMatM           uint32
	CoopMatN           uint32
	CoopMatK           uint32
	DeviceOps          int
	HostFallbackOps    int
	ScopeSubmits       int
	HostUploads        int
	HostDownloads      int
}

// ParityReport captures golden-reference or synthetic benchmark execution results when a model loads.
type ParityReport struct {
	CasePath        string
	CaseName        string
	LoadMode        string
	Device          string
	Precision       string
	Warmup          int
	Iters           int
	RunDuration     time.Duration
	P50Duration     time.Duration
	P95Duration     time.Duration
	GPUStats        *GPUTelemetry
	Matched         bool
	OutputSummaries []OutputParitySummary
	Error           string
}

// Report holds the complete single-pass diagnostic manifest for one ONNX model.
type Report struct {
	ModelPath                 string
	Device                    string
	Precision                 string
	FileBytes                 int64
	IRVersion                 int64
	ProducerName              string
	ProducerVersion           string
	ModelDomain               string
	ModelVersion              int64
	GraphName                 string
	OpsetImports              []OpsetImportSummary
	PrimaryOpset              int64
	ProfileAccepted           bool
	UnsupportedModelFeatures  []string
	Inputs                    []ValueContract
	Outputs                   []ValueContract
	InitializerCount          int
	InitializerBytes          int64
	MaxInitializerTensorBytes int64
	ExternalInitializerCount  int
	InitializerByDType        []InitializerSummary
	NodeCount                 int
	Operators                 []OperatorSummary
	BlockingGaps              []BlockingGap
	DefaultLoadError          string
	ExpandedLoadError         string
	LoadSucceeded             bool
	ExpandedLoadSucceeded     bool
	Parity                    *ParityReport
	Benchmark                 *ParityReport
}

// Render writes a human-readable structured diagnostic report to w.
func (r *Report) Render(w io.Writer) (err error) {
	if r == nil {
		return fmt.Errorf("render report: nil report")
	}

	var b strings.Builder
	r.writeHeader(&b)
	r.writeInputsOutputs(&b)
	r.writeInitializers(&b)
	r.writeOperators(&b)
	r.writeBlockers(&b)
	r.writeLoadAndParity(&b)

	_, err = io.WriteString(w, b.String())
	if err != nil {
		return fmt.Errorf("write report: %w", err)
	}

	return nil
}

func (r *Report) writeHeader(b *strings.Builder) {
	fmt.Fprintf(b, "=== ONNX Diagnostic Report ===\n")
	fmt.Fprintf(b, "Model: %s (%d bytes / %.2f MiB)\n", r.ModelPath, r.FileBytes, float64(r.FileBytes)/(1024*1024))
	fmt.Fprintf(b, "Graph: %q | Producer: %q %q | ModelDomain: %q (v%d)\n",
		r.GraphName, r.ProducerName, r.ProducerVersion, r.ModelDomain, r.ModelVersion)
	fmt.Fprintf(b, "IR Version: %d | Primary Opset: %d | Profile Accepted: %t\n",
		r.IRVersion, r.PrimaryOpset, r.ProfileAccepted)

	fmt.Fprintf(b, "Opset Imports:\n")
	for _, imp := range r.OpsetImports {
		fmt.Fprintf(b, "  - domain=%q version=%d profile_accepted=%t\n", imp.Domain, imp.Version, imp.ProfileAccepted)
	}

	if len(r.UnsupportedModelFeatures) > 0 {
		fmt.Fprintf(b, "Unsupported Model Features:\n")
		for _, feature := range r.UnsupportedModelFeatures {
			fmt.Fprintf(b, "  - %s\n", feature)
		}
	}
}

func (r *Report) writeInputsOutputs(b *strings.Builder) {
	fmt.Fprintf(b, "\n--- Graph Inputs (%d) ---\n", len(r.Inputs))
	for _, input := range r.Inputs {
		flags := r.contractFlags(input, true)
		fmt.Fprintf(b, "  - %s: dtype=%s shape=%s%s\n", input.Name, input.DataType, formatShape(input), flags)
	}

	fmt.Fprintf(b, "\n--- Graph Outputs (%d) ---\n", len(r.Outputs))
	for _, output := range r.Outputs {
		flags := r.contractFlags(output, false)
		fmt.Fprintf(b, "  - %s: dtype=%s shape=%s%s\n", output.Name, output.DataType, formatShape(output), flags)
	}
}

func (r *Report) contractFlags(contract ValueContract, isInput bool) (flags string) {
	var parts []string
	if contract.Defaulted {
		parts = append(parts, "defaulted")
	}

	if !contract.SupportedDType {
		parts = append(parts, "UNSUPPORTED_DTYPE")
	}

	if isInput && !contract.ShapeKnown {
		parts = append(parts, "UNKNOWN_RANK")
	}

	if isInput && len(contract.NonLeadingDynamicAxes) > 0 {
		parts = append(parts, fmt.Sprintf("NON_LEADING_DYNAMIC_AXES=%v", contract.NonLeadingDynamicAxes))
	}

	if len(parts) == 0 {
		return ""
	}

	return " [" + strings.Join(parts, ", ") + "]"
}

func (r *Report) writeInitializers(b *strings.Builder) {
	fmt.Fprintf(b, "\n--- Initializers (%d tensors, %d bytes / %.2f MiB, max_tensor=%d bytes, external=%d) ---\n",
		r.InitializerCount, r.InitializerBytes, float64(r.InitializerBytes)/(1024*1024),
		r.MaxInitializerTensorBytes, r.ExternalInitializerCount)
	for _, entry := range r.InitializerByDType {
		status := "supported"
		if !entry.Supported {
			status = "UNSUPPORTED_DTYPE"
		}

		fmt.Fprintf(b, "  - dtype=%s count=%d bytes=%d (%.2f MiB) [%s]\n",
			entry.DataType, entry.Count, entry.Bytes, float64(entry.Bytes)/(1024*1024), status)
	}
}

func (r *Report) writeOperators(b *strings.Builder) {
	counts := make(map[string]int)
	for _, op := range r.Operators {
		counts[op.Classification]++
	}

	fmt.Fprintf(b, "\n--- Operators (%d nodes, %d unique (domain, op_type)) ---\n", r.NodeCount, len(r.Operators))
	fmt.Fprintf(b, "Classification Totals: SUPPORTED=%d UNSUPPORTED_OPSET=%d UNSUPPORTED_OP=%d UNSUPPORTED_ATTR=%d UNSUPPORTED_DTYPE=%d\n",
		counts[ClassSupported], counts[ClassUnsupportedOpset], counts[ClassUnsupportedOp],
		counts[ClassUnsupportedAttr], counts[ClassUnsupportedDType])

	for _, op := range r.Operators {
		fmt.Fprintf(b, "  - (%q, %s) nodes=%d class=%s", op.Domain, op.OpType, op.NodeCount, op.Classification)
		if len(op.NearestSchemas) > 0 {
			fmt.Fprintf(b, " schemas=%s", strings.Join(op.NearestSchemas, ","))
		}

		fmt.Fprintf(b, "\n")
		fmt.Fprintf(b, "      in_dtypes=[%s] out_dtypes=[%s]\n",
			strings.Join(op.InputDTypes, ", "), strings.Join(op.OutputDTypes, ", "))
		if len(op.Attributes) > 0 {
			fmt.Fprintf(b, "      attrs=[%s]\n", strings.Join(op.Attributes, "; "))
		}

		for _, reason := range op.Reasons {
			fmt.Fprintf(b, "      gap: %s\n", reason)
		}
	}
}

func (r *Report) writeBlockers(b *strings.Builder) {
	fmt.Fprintf(b, "\n--- Blocking Gaps Summary (%d) ---\n", len(r.BlockingGaps))
	if len(r.BlockingGaps) == 0 {
		fmt.Fprintf(b, "  (none)\n")
		return
	}

	for _, gap := range r.BlockingGaps {
		fmt.Fprintf(b, "  - [%s] %s\n", gap.Category, gap.Detail)
	}
}

func (r *Report) writeLoadAndParity(b *strings.Builder) {
	if r.Precision != "" {
		fmt.Fprintf(b, "\n--- onnx.LoadFile Attempt (device=%s, precision=%s) ---\n", r.Device, r.Precision)
	} else {
		fmt.Fprintf(b, "\n--- onnx.LoadFile Attempt (device=%s) ---\n", r.Device)
	}

	if r.DefaultLoadError == "" {
		fmt.Fprintf(b, "  default_limits: SUCCESS\n")
	} else {
		fmt.Fprintf(b, "  default_limits: ERROR: %s\n", r.DefaultLoadError)
	}

	if r.ExpandedLoadError != "" {
		fmt.Fprintf(b, "  expanded_limits: ERROR: %s\n", r.ExpandedLoadError)
	} else if r.ExpandedLoadSucceeded {
		fmt.Fprintf(b, "  expanded_limits: SUCCESS\n")
	}

	if r.Parity != nil {
		fmt.Fprintf(b, "\n--- Golden Parity (%s, case=%s, mode=%s, device=%s) ---\n", r.Parity.CasePath, r.Parity.CaseName, r.Parity.LoadMode, r.Parity.Device)
		if r.Parity.Error != "" {
			fmt.Fprintf(b, "  status: ERROR: %s\n", r.Parity.Error)
		} else {
			fmt.Fprintf(b, "  matched: %t | latency: %s\n", r.Parity.Matched, r.Parity.RunDuration)
			writeBenchmarkMetrics(b, r.Parity)
			writeGPUTelemetry(b, r.Parity.GPUStats)
			for _, out := range r.Parity.OutputSummaries {
				fmt.Fprintf(b, "  - %s (%s %v elems=%d): matched=%t exact=%t max_abs=%.6g mean_abs=%.6g max_rel=%.6g\n",
					out.Name, out.DataType, out.Shape, out.Elements, out.Matched, out.ExactMatch,
					out.MaxAbsDiff, out.MeanAbsDiff, out.MaxRelDiff)
			}
		}
	}

	if r.Benchmark != nil {
		fmt.Fprintf(b, "\n--- Synthetic Benchmark (mode=%s, device=%s, precision=%s) ---\n", r.Benchmark.LoadMode, r.Benchmark.Device, r.Benchmark.Precision)
		if r.Benchmark.Error != "" {
			fmt.Fprintf(b, "  status: ERROR: %s\n", r.Benchmark.Error)
			return
		}

		fmt.Fprintf(b, "  latency: %s\n", r.Benchmark.RunDuration)
		writeBenchmarkMetrics(b, r.Benchmark)
		writeGPUTelemetry(b, r.Benchmark.GPUStats)
	}
}

func writeBenchmarkMetrics(b *strings.Builder, p *ParityReport) {
	if p == nil || (p.Warmup == 0 && p.Iters <= 1) {
		return
	}

	fmt.Fprintf(b, "  benchmark: warmup=%d iters=%d p50=%s p95=%s\n", p.Warmup, p.Iters, p.P50Duration, p.P95Duration)
}

func writeGPUTelemetry(b *strings.Builder, stats *GPUTelemetry) {
	if stats == nil || !stats.Active {
		return
	}

	if stats.DeviceDescription != "" {
		fmt.Fprintf(b, "  gpu_device: %s\n", stats.DeviceDescription)
	}

	if stats.DeviceDescription != "" || stats.DriverInfo != "" {
		mode := "VRAM"
		if stats.UMA {
			mode = "UMA"
		}

		coopMat := "inactive"
		if stats.CoopMatFP16Enabled {
			coopMat = fmt.Sprintf("active (%dx%dx%d)", stats.CoopMatM, stats.CoopMatN, stats.CoopMatK)
		}

		driver := stats.DriverInfo
		if driver == "" {
			driver = "unknown"
		}

		fmt.Fprintf(b, "  gpu_driver: %s | memory=%s | coopmat_fp16=%s\n", driver, mode, coopMat)
	}

	if stats.Backend != "" {
		fmt.Fprintf(b, "  gpu_backend: %s (active=%t)\n", stats.Backend, stats.Active)
	}

	fmt.Fprintf(b, "  gpu_stats: scope_submits=%d device_ops=%d host_fallback_ops=%d uploads=%d downloads=%d\n",
		stats.ScopeSubmits, stats.DeviceOps, stats.HostFallbackOps, stats.HostUploads, stats.HostDownloads)
}

func formatShape(contract ValueContract) (out string) {
	if !contract.ShapeKnown {
		return "<unknown-rank>"
	}

	parts := make([]string, len(contract.Dimensions))
	for index, dim := range contract.Dimensions {
		switch dim.Kind {
		case "fixed":
			parts[index] = fmt.Sprintf("%d", dim.Value)
		case "symbolic":
			parts[index] = fmt.Sprintf("%s(sym)", dim.Symbol)
		default:
			parts[index] = "?(unk)"
		}
	}

	return "[" + strings.Join(parts, ", ") + "]"
}

func sortedKeys(values map[string]bool) (out []string) {
	out = make([]string, 0, len(values))
	for key := range values {
		out = append(out, key)
	}

	sort.Strings(out)
	return out
}
