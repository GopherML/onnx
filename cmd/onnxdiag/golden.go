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
	var out ParityReport
	out.CasePath = g.path
	out.CaseName = g.Case
	out.LoadMode = loadMode
	out.Device = device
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

	start := time.Now()
	var results []onnx.NamedTensor
	if results, err = session.Run(ctx, feed, onnx.RunOptions{}); err != nil {
		out.Error = fmt.Sprintf("session.Run: %v", err)
		return &out
	}

	out.RunDuration = time.Since(start)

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
