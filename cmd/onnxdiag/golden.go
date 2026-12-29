package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"time"

	"github.com/GopherML/onnx"
)

// GoldenTensor represents one serialized tensor in a golden reference JSON file.
type GoldenTensor struct {
	Name        string    `json:"name"`
	DType       string    `json:"dtype"`
	Shape       []int64   `json:"shape"`
	Float32Data []float32 `json:"float32_data,omitempty"`
	Float16Data []uint16  `json:"float16_data,omitempty"`
	Int64Data   []int64   `json:"int64_data,omitempty"`
	Int32Data   []int32   `json:"int32_data,omitempty"`
	Int8Data    []int8    `json:"int8_data,omitempty"`
	Uint8Data   []uint8   `json:"uint8_data,omitempty"`
	BoolData    []bool    `json:"bool_data,omitempty"`
}

// NewGoldenSuite reads and validates a golden reference JSON file.
func NewGoldenSuite(path string) (out *GoldenSuite, err error) {
	var data []byte
	if data, err = os.ReadFile(path); err != nil {
		return nil, fmt.Errorf("read golden %q: %w", path, err)
	}

	var suite GoldenSuite
	if err = json.Unmarshal(data, &suite); err != nil {
		return nil, fmt.Errorf("decode golden %q: %w", path, err)
	}

	suite.path = path
	if len(suite.Inputs) == 0 || len(suite.Outputs) == 0 {
		return nil, fmt.Errorf("golden %q: inputs and outputs required", path)
	}

	return &suite, nil
}

// GoldenSuite holds deterministic reference inputs and outputs for parity verification.
type GoldenSuite struct {
	path    string
	Model   string         `json:"model"`
	Case    string         `json:"case"`
	Inputs  []GoldenTensor `json:"inputs"`
	Outputs []GoldenTensor `json:"outputs"`
}

// Verify runs model on the golden inputs and compares outputs against expected values.
func (g *GoldenSuite) Verify(ctx context.Context, model *onnx.Model, loadMode, device string) (report *ParityReport) {
	return g.VerifyWithOptions(ctx, model, loadMode, AnalyzeOptions{
		Device:         onnx.DeviceCPU,
		PrecisionLabel: "fp32",
		Iters:          1,
	}, device)
}

// VerifyWithOptions runs model with warmup/benchmark options and compares outputs against expected values.
func (g *GoldenSuite) VerifyWithOptions(ctx context.Context, model *onnx.Model, loadMode string, opts AnalyzeOptions, device string) (report *ParityReport) {
	var out ParityReport
	out.CasePath = g.path
	out.CaseName = g.Case
	out.LoadMode = loadMode
	out.Device = device
	out.Precision = opts.PrecisionLabel
	out.Warmup = opts.Warmup
	out.Iters = max(opts.Iters, 1)
	if model == nil {
		out.Error = "model is nil"
		return &out
	}

	var (
		session *onnx.Session
		err     error
	)

	if session, err = model.NewSession(); err != nil {
		out.Error = fmt.Sprintf("new session: %v", err)
		return &out
	}
	defer func() { _ = session.Close() }()

	feed := make(map[string]*onnx.Tensor, len(g.Inputs))
	for _, entry := range g.Inputs {
		var t *onnx.Tensor
		if t, err = toONNXTensor(entry); err != nil {
			out.Error = fmt.Sprintf("build input %q: %v", entry.Name, err)
			return &out
		}

		feed[entry.Name] = t
	}

	var results []onnx.NamedTensor
	var samples []time.Duration
	if results, samples, err = runTimedIterations(ctx, session, feed, opts.Warmup, out.Iters); err != nil {
		out.Error = err.Error()
		return &out
	}

	out.RunDuration = samples[len(samples)-1]
	out.P50Duration, out.P95Duration = latencyPercentiles(samples)
	out.GPUStats = captureGPUTelemetry(model, session, device)

	byName := make(map[string]*onnx.Tensor, len(results))
	for _, named := range results {
		byName[named.Name] = named.Tensor
	}

	allMatched := true
	for _, expected := range g.Outputs {
		actual, ok := byName[expected.Name]
		if !ok {
			out.Error = fmt.Sprintf("missing output %q", expected.Name)
			return &out
		}

		summary, cmpErr := compareTensor(expected, actual)
		if cmpErr != nil {
			out.Error = fmt.Sprintf("compare output %q: %v", expected.Name, cmpErr)
			return &out
		}

		if !summary.Matched {
			allMatched = false
		}

		out.OutputSummaries = append(out.OutputSummaries, summary)
	}

	out.Matched = allMatched
	return &out
}

func runSyntheticBenchmark(ctx context.Context, model *onnx.Model, inputs []ValueContract, loadMode string, opts AnalyzeOptions) (report *ParityReport) {
	device := opts.Device.String()
	out := &ParityReport{
		CaseName:  "synthetic_zero",
		LoadMode:  loadMode,
		Device:    device,
		Precision: opts.PrecisionLabel,
		Warmup:    opts.Warmup,
		Iters:     max(opts.Iters, 1),
	}
	if model == nil {
		out.Error = "model is nil"
		return out
	}

	feed, err := buildSyntheticInputs(inputs)
	if err != nil {
		out.Error = fmt.Sprintf("build synthetic inputs: %v", err)
		return out
	}

	session, err := model.NewSession()
	if err != nil {
		out.Error = fmt.Sprintf("new session: %v", err)
		return out
	}
	defer func() { _ = session.Close() }()

	var samples []time.Duration
	if _, samples, err = runTimedIterations(ctx, session, feed, opts.Warmup, out.Iters); err != nil {
		out.Error = err.Error()
		return out
	}

	out.RunDuration = samples[len(samples)-1]
	out.P50Duration, out.P95Duration = latencyPercentiles(samples)
	out.GPUStats = captureGPUTelemetry(model, session, device)
	out.Matched = true
	return out
}

func runTimedIterations(ctx context.Context, session *onnx.Session, feed map[string]*onnx.Tensor, warmup, iters int) (last []onnx.NamedTensor, samples []time.Duration, err error) {
	for i := 0; i < warmup; i++ {
		if _, err = session.Run(ctx, feed, onnx.RunOptions{}); err != nil {
			return nil, nil, fmt.Errorf("session.Run: %w", err)
		}
	}

	samples = make([]time.Duration, 0, iters)
	for i := 0; i < iters; i++ {
		start := time.Now()
		last, err = session.Run(ctx, feed, onnx.RunOptions{})
		if err != nil {
			return nil, nil, fmt.Errorf("session.Run: %w", err)
		}

		samples = append(samples, time.Since(start))
	}

	return last, samples, nil
}

func latencyPercentiles(samples []time.Duration) (p50, p95 time.Duration) {
	if len(samples) == 0 {
		return 0, 0
	}

	sorted := slices.Clone(samples)
	slices.Sort(sorted)
	p50Idx := (len(sorted) - 1) * 50 / 100
	p95Idx := (len(sorted) - 1) * 95 / 100
	return sorted[p50Idx], sorted[p95Idx]
}

func captureGPUTelemetry(model *onnx.Model, session *onnx.Session, backend string) (out *GPUTelemetry) {
	stats, err := session.GPUStats()
	if err != nil || !stats.Active {
		return nil
	}

	var modelStats onnx.GPUStats
	if model != nil {
		modelStats = model.GPUStats()
	}

	return buildGPUTelemetry(modelStats, stats, backend)
}

func buildGPUTelemetry(modelStats onnx.GPUStats, stats onnx.SessionGPUStats, fallbackBackend string) (out *GPUTelemetry) {
	if !stats.Active {
		return nil
	}

	backend := modelStats.Backend
	if backend == "" {
		backend = fallbackBackend
	}

	return &GPUTelemetry{
		Active:             stats.Active,
		Backend:            backend,
		DeviceDescription:  modelStats.DeviceDescription(),
		DriverInfo:         modelStats.DriverInfo,
		UMA:                modelStats.UMA,
		CoopMatFP16Enabled: modelStats.CoopMatFP16Enabled,
		CoopMatM:           modelStats.CoopMatM,
		CoopMatN:           modelStats.CoopMatN,
		CoopMatK:           modelStats.CoopMatK,
		DeviceOps:          stats.DeviceOps,
		HostFallbackOps:    stats.HostFallbackOps,
		ScopeSubmits:       stats.ScopeSubmits,
		HostUploads:        stats.HostUploads,
		HostDownloads:      stats.HostDownloads,
	}
}

func buildSyntheticInputs(contracts []ValueContract) (feed map[string]*onnx.Tensor, err error) {
	feed = make(map[string]*onnx.Tensor, len(contracts))
	for _, contract := range contracts {
		if contract.Defaulted {
			continue
		}

		if !contract.ShapeKnown {
			return nil, fmt.Errorf("input %q has unknown rank", contract.Name)
		}

		shape := make([]int64, len(contract.Dimensions))
		for axis, dim := range contract.Dimensions {
			if dim.Kind == "fixed" && dim.Value > 0 {
				shape[axis] = dim.Value
				continue
			}

			if axis == 0 {
				shape[axis] = 1
				continue
			}

			return nil, fmt.Errorf("input %q has dynamic non-leading axis %d", contract.Name, axis)
		}

		dt, ok := onnxDataTypeFromName(contract.DataType)
		if !ok {
			return nil, fmt.Errorf("input %q has unsupported synthetic dtype %q", contract.Name, contract.DataType)
		}

		t, tErr := onnx.NewTensor(dt, shape)
		if tErr != nil {
			return nil, fmt.Errorf("allocate synthetic input %q: %w", contract.Name, tErr)
		}

		feed[contract.Name] = t
	}

	return feed, nil
}

func onnxDataTypeFromName(name string) (dt onnx.DataType, ok bool) {
	switch name {
	case "float32":
		return onnx.Float32, true
	case "float16":
		return onnx.Float16, true
	case "int64":
		return onnx.Int64, true
	case "int32":
		return onnx.Int32, true
	case "int8":
		return onnx.Int8, true
	case "uint8":
		return onnx.Uint8, true
	case "bool":
		return onnx.Bool, true
	default:
		return 0, false
	}
}

func toONNXTensor(entry GoldenTensor) (out *onnx.Tensor, err error) {
	switch entry.DType {
	case "float32":
		return onnx.NewFloat32(entry.Shape, entry.Float32Data)
	case "float16":
		return onnx.NewFloat16(entry.Shape, entry.Float16Data)
	case "int64":
		return onnx.NewInt64(entry.Shape, entry.Int64Data)
	case "int32":
		return onnx.NewInt32(entry.Shape, entry.Int32Data)
	case "int8":
		return onnx.NewInt8(entry.Shape, entry.Int8Data)
	case "uint8":
		return onnx.NewUint8(entry.Shape, entry.Uint8Data)
	case "bool":
		return onnx.NewBool(entry.Shape, entry.BoolData)
	default:
		return nil, fmt.Errorf("unsupported golden dtype %q", entry.DType)
	}
}

func compareTensor(expected GoldenTensor, actual *onnx.Tensor) (summary OutputParitySummary, err error) {
	summary.Name = expected.Name
	summary.DataType = expected.DType
	summary.Shape = actual.Shape()
	summary.Elements = actual.Len()

	if !slices.Equal(expected.Shape, summary.Shape) {
		return summary, fmt.Errorf("shape mismatch: got %v, want %v", summary.Shape, expected.Shape)
	}

	switch expected.DType {
	case "int64":
		if actual.DataType() != onnx.Int64 {
			return summary, fmt.Errorf("dtype mismatch: got %v, want int64", actual.DataType())
		}

		var got []int64
		if got, err = actual.Int64Values(); err != nil {
			return summary, err
		}

		return compareIntSlice(summary, expected.Int64Data, got)
	case "int32":
		if actual.DataType() != onnx.Int32 {
			return summary, fmt.Errorf("dtype mismatch: got %v, want int32", actual.DataType())
		}

		var got []int32
		if got, err = actual.Int32Values(); err != nil {
			return summary, err
		}

		return compareIntSlice(summary, expected.Int32Data, got)
	case "int8":
		if actual.DataType() != onnx.Int8 {
			return summary, fmt.Errorf("dtype mismatch: got %v, want int8", actual.DataType())
		}

		var got []int8
		if got, err = actual.Int8Values(); err != nil {
			return summary, err
		}

		return compareIntSlice(summary, expected.Int8Data, got)
	case "uint8":
		if actual.DataType() != onnx.Uint8 {
			return summary, fmt.Errorf("dtype mismatch: got %v, want uint8", actual.DataType())
		}

		var got []uint8
		if got, err = actual.Uint8Values(); err != nil {
			return summary, err
		}

		return compareIntSlice(summary, expected.Uint8Data, got)
	case "float16":
		if actual.DataType() != onnx.Float16 {
			return summary, fmt.Errorf("dtype mismatch: got %v, want float16", actual.DataType())
		}

		var got []uint16
		if got, err = actual.Float16Values(); err != nil {
			return summary, err
		}

		exact := slices.Equal(got, expected.Float16Data)
		summary.ExactMatch = exact
		summary.Matched = exact
		return summary, nil
	case "float32":
		if actual.DataType() != onnx.Float32 {
			return summary, fmt.Errorf("dtype mismatch: got %v, want float32", actual.DataType())
		}

		var got []float32
		if got, err = actual.Float32Values(); err != nil {
			return summary, err
		}

		return compareFloat32(summary, expected.Float32Data, got)
	case "bool":
		if actual.DataType() != onnx.Bool {
			return summary, fmt.Errorf("dtype mismatch: got %v, want bool", actual.DataType())
		}

		var got []bool
		if got, err = actual.BoolValues(); err != nil {
			return summary, err
		}

		exact := slices.Equal(got, expected.BoolData)
		summary.ExactMatch = exact
		summary.Matched = exact
		return summary, nil
	default:
		return summary, fmt.Errorf("unsupported expected dtype %q", expected.DType)
	}
}

func compareIntSlice[T int64 | int32 | int8 | uint8](summary OutputParitySummary, want, got []T) (out OutputParitySummary, err error) {
	if len(got) != len(want) {
		return summary, fmt.Errorf("element count mismatch: got %d, want %d", len(got), len(want))
	}

	exact := slices.Equal(got, want)
	var maxAbs, sumAbs float64
	for i := range got {
		diff := math.Abs(float64(got[i]) - float64(want[i]))
		sumAbs += diff
		if diff > maxAbs {
			maxAbs = diff
		}
	}

	meanAbs := 0.0
	if len(got) > 0 {
		meanAbs = sumAbs / float64(len(got))
	}

	summary.MaxAbsDiff = maxAbs
	summary.MeanAbsDiff = meanAbs
	summary.ExactMatch = exact
	summary.Matched = exact
	return summary, nil
}

func compareFloat32(summary OutputParitySummary, want, got []float32) (out OutputParitySummary, err error) {
	if len(got) != len(want) {
		return summary, fmt.Errorf("element count mismatch: got %d, want %d", len(got), len(want))
	}

	var (
		maxAbs  float64
		sumAbs  float64
		maxRel  float64
		exact   = true
		matched = true
	)

	for index := range got {
		g := float64(got[index])
		w := float64(want[index])
		if math.IsNaN(g) != math.IsNaN(w) {
			matched = false
			exact = false
			continue
		}

		if math.IsNaN(g) && math.IsNaN(w) {
			continue
		}

		if g != w {
			exact = false
		}

		absDiff := math.Abs(g - w)
		sumAbs += absDiff
		if absDiff > maxAbs {
			maxAbs = absDiff
		}

		denom := math.Max(math.Abs(w), 1e-6)
		relDiff := absDiff / denom
		if relDiff > maxRel {
			maxRel = relDiff
		}

		if absDiff > 1e-4 && relDiff > 1e-3 {
			matched = false
		}
	}

	meanAbs := 0.0
	if len(got) > 0 {
		meanAbs = sumAbs / float64(len(got))
	}

	summary.MaxAbsDiff = maxAbs
	summary.MeanAbsDiff = meanAbs
	summary.MaxRelDiff = maxRel
	summary.ExactMatch = exact
	summary.Matched = matched
	return summary, nil
}
