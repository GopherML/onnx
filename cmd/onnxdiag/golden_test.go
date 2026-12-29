package main

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/GopherML/onnx"
)

func Test_NewGoldenSuite_Errors(t *testing.T) {
	dir := t.TempDir()

	badJSON := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badJSON, []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}

	emptyIO := filepath.Join(dir, "empty.json")
	if err := os.WriteFile(emptyIO, []byte(`{"model":"m.onnx","case":"c"}`), 0o600); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name string
		path string
		sub  string
	}{
		{name: "missing_file", path: filepath.Join(dir, "nope.json"), sub: "read golden"},
		{name: "invalid_json", path: badJSON, sub: "decode golden"},
		{name: "empty_inputs_outputs", path: emptyIO, sub: "inputs and outputs required"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewGoldenSuite(tt.path)
			if err == nil || !strings.Contains(err.Error(), tt.sub) {
				t.Fatalf("NewGoldenSuite(%q) err = %v, want substring %q", tt.path, err, tt.sub)
			}
		})
	}
}

func Test_GoldenSuite_Verify_And_Compare(t *testing.T) {
	modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")
	model, err := onnx.LoadFile(context.Background(), modelPath, onnx.Options{})
	if err != nil {
		t.Fatalf("onnx.LoadFile() err = %v", err)
	}
	defer func() { _ = model.Close() }()

	t.Run("nil_model", func(t *testing.T) {
		suite := &GoldenSuite{path: "g.json", Case: "nil"}
		rep := suite.Verify(context.Background(), nil, "default", "cpu")
		if rep.Error != "model is nil" {
			t.Fatalf("Error = %q, want %q", rep.Error, "model is nil")
		}
	})

	t.Run("bad_input_dtype", func(t *testing.T) {
		suite := &GoldenSuite{
			path:   "g.json",
			Case:   "bad_in",
			Inputs: []GoldenTensor{{Name: "x", DType: "float64"}},
		}
		rep := suite.Verify(context.Background(), model, "default", "cpu")
		if !strings.Contains(rep.Error, "unsupported golden dtype") {
			t.Fatalf("Error = %q, want unsupported golden dtype", rep.Error)
		}
	})

	t.Run("session_run_error_wrong_input_name", func(t *testing.T) {
		suite := &GoldenSuite{
			path:    "g.json",
			Case:    "bad_run",
			Inputs:  []GoldenTensor{{Name: "wrong", DType: "float32", Shape: []int64{1}, Float32Data: []float32{1}}},
			Outputs: []GoldenTensor{{Name: "y", DType: "float32", Shape: []int64{1}, Float32Data: []float32{1}}},
		}
		rep := suite.Verify(context.Background(), model, "default", "cpu")
		if !strings.Contains(rep.Error, "session.Run:") {
			t.Fatalf("Error = %q, want session.Run error", rep.Error)
		}
	})

	t.Run("missing_expected_output", func(t *testing.T) {
		suite := &GoldenSuite{
			path:    "g.json",
			Case:    "missing_out",
			Inputs:  []GoldenTensor{{Name: "x", DType: "float32", Shape: []int64{1, 2}, Float32Data: []float32{1, 2}}},
			Outputs: []GoldenTensor{{Name: "missing", DType: "float32", Shape: []int64{1, 2}, Float32Data: []float32{1, 2}}},
		}
		rep := suite.Verify(context.Background(), model, "default", "cpu")
		if !strings.Contains(rep.Error, `missing output "missing"`) {
			t.Fatalf("Error = %q, want missing output", rep.Error)
		}
	})

	t.Run("output_mismatch_marks_parity_false", func(t *testing.T) {
		suite := &GoldenSuite{
			path:    "g.json",
			Case:    "mismatch",
			Inputs:  []GoldenTensor{{Name: "x", DType: "float32", Shape: []int64{1, 2}, Float32Data: []float32{1, 2}}},
			Outputs: []GoldenTensor{{Name: "y", DType: "float32", Shape: []int64{1, 2}, Float32Data: []float32{1, 9}}},
		}
		rep := suite.Verify(context.Background(), model, "default", "cpu")
		if rep.Error != "" || rep.Matched {
			t.Fatalf("Verify() = (Matched=%t, Error=%q), want (false, empty)", rep.Matched, rep.Error)
		}
	})

	t.Run("compare_output_shape_error", func(t *testing.T) {
		suite := &GoldenSuite{
			path:    "g.json",
			Case:    "bad_shape",
			Inputs:  []GoldenTensor{{Name: "x", DType: "float32", Shape: []int64{1, 2}, Float32Data: []float32{1, 2}}},
			Outputs: []GoldenTensor{{Name: "y", DType: "float32", Shape: []int64{2, 1}, Float32Data: []float32{1, 2}}},
		}
		rep := suite.Verify(context.Background(), model, "default", "cpu")
		if !strings.Contains(rep.Error, "shape mismatch") {
			t.Fatalf("Error = %q, want shape mismatch", rep.Error)
		}
	})
}

func Test_Golden_AllDTypesAndCompareBranches(t *testing.T) {
	f32, err := toONNXTensor(GoldenTensor{Name: "f32", DType: "float32", Shape: []int64{3}, Float32Data: []float32{float32(math.NaN()), 1.0, 2.0}})
	if err != nil {
		t.Fatal(err)
	}

	i64, err := toONNXTensor(GoldenTensor{Name: "i64", DType: "int64", Shape: []int64{2}, Int64Data: []int64{10, 20}})
	if err != nil {
		t.Fatal(err)
	}

	i32, err := toONNXTensor(GoldenTensor{Name: "i32", DType: "int32", Shape: []int64{2}, Int32Data: []int32{1, 2}})
	if err != nil {
		t.Fatal(err)
	}

	f16, err := toONNXTensor(GoldenTensor{Name: "f16", DType: "float16", Shape: []int64{2}, Float16Data: []uint16{0x3c00, 0x4000}})
	if err != nil {
		t.Fatal(err)
	}

	b, err := toONNXTensor(GoldenTensor{Name: "b", DType: "bool", Shape: []int64{2}, BoolData: []bool{true, false}})
	if err != nil {
		t.Fatal(err)
	}

	i8, err := toONNXTensor(GoldenTensor{Name: "i8", DType: "int8", Shape: []int64{2}, Int8Data: []int8{-5, 12}})
	if err != nil {
		t.Fatal(err)
	}

	u8, err := toONNXTensor(GoldenTensor{Name: "u8", DType: "uint8", Shape: []int64{2}, Uint8Data: []uint8{5, 200}})
	if err != nil {
		t.Fatal(err)
	}

	// Int8 / Uint8 exact match
	s, err := compareTensor(GoldenTensor{Name: "i8", DType: "int8", Shape: []int64{2}, Int8Data: []int8{-5, 12}}, i8)
	if err != nil || !s.Matched || !s.ExactMatch {
		t.Fatalf("int8 match = (%+v, %v)", s, err)
	}

	s, err = compareTensor(GoldenTensor{Name: "u8", DType: "uint8", Shape: []int64{2}, Uint8Data: []uint8{5, 200}}, u8)
	if err != nil || !s.Matched || !s.ExactMatch {
		t.Fatalf("uint8 match = (%+v, %v)", s, err)
	}

	// Int64 exact and mismatch
	s, err = compareTensor(GoldenTensor{Name: "i64", DType: "int64", Shape: []int64{2}, Int64Data: []int64{10, 22}}, i64)
	if err != nil || s.Matched || s.MaxAbsDiff != 2 {
		t.Fatalf("int64 mismatch = (%+v, %v)", s, err)
	}

	// Bool exact and mismatch
	s, err = compareTensor(GoldenTensor{Name: "b", DType: "bool", Shape: []int64{2}, BoolData: []bool{true, false}}, b)
	if err != nil || !s.Matched {
		t.Fatalf("bool match = (%+v, %v)", s, err)
	}

	// Float32 with matching NaN vs non-NaN mismatch
	s, err = compareTensor(GoldenTensor{Name: "f32", DType: "float32", Shape: []int64{3}, Float32Data: []float32{float32(math.NaN()), 1.0, 2.0}}, f32)
	if err != nil || !s.Matched {
		t.Fatalf("float32 NaN match = (%+v, %v)", s, err)
	}

	s, err = compareTensor(GoldenTensor{Name: "f32", DType: "float32", Shape: []int64{3}, Float32Data: []float32{0.0, 1.0, 2.0}}, f32)
	if err != nil || s.Matched {
		t.Fatalf("float32 NaN mismatch = (%+v, %v)", s, err)
	}

	// Dtype mismatches and unsupported expected dtype
	mismatchCases := []struct {
		name     string
		expected GoldenTensor
		actual   *onnx.Tensor
		sub      string
	}{
		{name: "int64_mismatch", expected: GoldenTensor{DType: "int64", Shape: []int64{2}}, actual: i32, sub: "dtype mismatch"},
		{name: "int32_mismatch", expected: GoldenTensor{DType: "int32", Shape: []int64{2}}, actual: i64, sub: "dtype mismatch"},
		{name: "float16_mismatch", expected: GoldenTensor{DType: "float16", Shape: []int64{3}}, actual: f32, sub: "dtype mismatch"},
		{name: "float32_mismatch", expected: GoldenTensor{DType: "float32", Shape: []int64{2}}, actual: f16, sub: "dtype mismatch"},
		{name: "bool_mismatch", expected: GoldenTensor{DType: "bool", Shape: []int64{2}}, actual: i32, sub: "dtype mismatch"},
		{name: "int8_mismatch", expected: GoldenTensor{DType: "int8", Shape: []int64{2}}, actual: u8, sub: "dtype mismatch"},
		{name: "uint8_mismatch", expected: GoldenTensor{DType: "uint8", Shape: []int64{2}}, actual: i8, sub: "dtype mismatch"},
		{name: "unsupported_dtype", expected: GoldenTensor{DType: "uint16", Shape: []int64{2}}, actual: i32, sub: "unsupported expected dtype"},
	}

	for _, tt := range mismatchCases {
		t.Run(tt.name, func(t *testing.T) {
			_, cmpErr := compareTensor(tt.expected, tt.actual)
			if cmpErr == nil || !strings.Contains(cmpErr.Error(), tt.sub) {
				t.Fatalf("compareTensor() err = %v, want %q", cmpErr, tt.sub)
			}
		})
	}

	// Slice length mismatch helpers
	if _, err = compareIntSlice(OutputParitySummary{}, []int64{1}, []int64{1, 2}); err == nil {
		t.Fatalf("expected compareIntSlice length mismatch")
	}

	if _, err = compareFloat32(OutputParitySummary{}, []float32{1}, []float32{1, 2}); err == nil {
		t.Fatalf("expected compareFloat32 length mismatch")
	}

	// GoldenSuite round-trip save/load
	raw, err := json.Marshal(GoldenSuite{
		Model:   "m.onnx",
		Case:    "ok",
		Inputs:  []GoldenTensor{{Name: "x", DType: "int32", Shape: []int64{2}, Int32Data: []int32{1, 2}}},
		Outputs: []GoldenTensor{{Name: "y", DType: "int32", Shape: []int64{2}, Int32Data: []int32{1, 2}}},
	})
	if err != nil {
		t.Fatal(err)
	}

	p := filepath.Join(t.TempDir(), "suite.json")
	if err = os.WriteFile(p, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	loaded, err := NewGoldenSuite(p)
	if err != nil || loaded.Case != "ok" {
		t.Fatalf("NewGoldenSuite() = (%+v, %v)", loaded, err)
	}
}

func Test_SyntheticBenchmark_And_Percentiles(t *testing.T) {
	// Percentiles on empty, single, and multi-element unsorted slices.
	if p50, p95 := latencyPercentiles(nil); p50 != 0 || p95 != 0 {
		t.Fatalf("latencyPercentiles(nil) = (%s, %s)", p50, p95)
	}

	samples := make([]time.Duration, 21)
	for i := range samples {
		samples[i] = time.Duration(21-i) * time.Millisecond
	}

	p50, p95 := latencyPercentiles(samples)
	if p50 != 11*time.Millisecond || p95 != 20*time.Millisecond {
		t.Fatalf("latencyPercentiles(1..21ms) = (%s, %s), want (11ms, 20ms)", p50, p95)
	}

	// All supported synthetic dtype mappings + unsupported.
	for _, dt := range []string{"float32", "float16", "int64", "int32", "int8", "uint8", "bool"} {
		if _, ok := onnxDataTypeFromName(dt); !ok {
			t.Fatalf("onnxDataTypeFromName(%q) returned false", dt)
		}
	}

	if _, ok := onnxDataTypeFromName("float64"); ok {
		t.Fatalf("onnxDataTypeFromName(float64) returned true")
	}

	// buildSyntheticInputs success (dynamic leading axis -> 1, defaulted skipped).
	feed, err := buildSyntheticInputs([]ValueContract{
		{Name: "defaulted_init", Defaulted: true},
		{
			Name:       "x",
			DataType:   "float32",
			ShapeKnown: true,
			Dimensions: []DimensionSummary{{Kind: "symbolic", Symbol: "N"}, {Kind: "fixed", Value: 4}},
		},
	})
	if err != nil {
		t.Fatalf("buildSyntheticInputs() err = %v", err)
	}

	if len(feed) != 1 || feed["x"].Shape()[0] != 1 || feed["x"].Shape()[1] != 4 {
		t.Fatalf("unexpected synthetic feed: %+v", feed)
	}

	// buildSyntheticInputs error cases.
	for _, bad := range []struct {
		name      string
		contracts []ValueContract
		sub       string
	}{
		{name: "unknown_rank", contracts: []ValueContract{{Name: "x", ShapeKnown: false}}, sub: "unknown rank"},
		{name: "dynamic_non_leading", contracts: []ValueContract{{Name: "x", ShapeKnown: true, Dimensions: []DimensionSummary{{Kind: "fixed", Value: 1}, {Kind: "symbolic", Symbol: "H"}}}}, sub: "dynamic non-leading axis"},
		{name: "unsupported_dtype", contracts: []ValueContract{{Name: "x", DataType: "float64", ShapeKnown: true, Dimensions: []DimensionSummary{{Kind: "fixed", Value: 2}}}}, sub: "unsupported synthetic dtype"},
	} {
		if _, err := buildSyntheticInputs(bad.contracts); err == nil || !strings.Contains(err.Error(), bad.sub) {
			t.Fatalf("%s: got err=%v, want substring %q", bad.name, err, bad.sub)
		}
	}

	// runSyntheticBenchmark nil model and input error.
	if rep := runSyntheticBenchmark(context.Background(), nil, nil, "default", AnalyzeOptions{Device: onnx.DeviceCPU}); rep.Error != "model is nil" {
		t.Fatalf("nil model error = %q", rep.Error)
	}

	modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")
	model, err := onnx.LoadFile(context.Background(), modelPath, onnx.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = model.Close() }()

	if rep := runSyntheticBenchmark(context.Background(), model, []ValueContract{{Name: "x", ShapeKnown: false}}, "default", AnalyzeOptions{Device: onnx.DeviceCPU}); !strings.Contains(rep.Error, "build synthetic inputs") {
		t.Fatalf("bad synthetic input error = %q", rep.Error)
	}
}

func Test_BuildGPUTelemetry(t *testing.T) {
	if got := buildGPUTelemetry(onnx.GPUStats{}, onnx.SessionGPUStats{Active: false}, "vulkan"); got != nil {
		t.Fatalf("inactive buildGPUTelemetry() = %+v, want nil", got)
	}

	got := buildGPUTelemetry(
		onnx.GPUStats{
			Active:             true,
			Backend:            "vulkan",
			DeviceName:         "NVIDIA Tesla T4",
			DriverInfo:         "Vulkan 1.3.280 (driver 0x89840000)",
			UMA:                false,
			CoopMatFP16Enabled: true,
			CoopMatM:           16,
			CoopMatN:           16,
			CoopMatK:           16,
		},
		onnx.SessionGPUStats{
			Active:          true,
			DeviceOps:       128,
			HostFallbackOps: 0,
			ScopeSubmits:    1,
			HostUploads:     1,
			HostDownloads:   2,
		},
		"gpu",
	)
	if got == nil {
		t.Fatalf("buildGPUTelemetry() = nil, want non-nil")
	}
	if got.Backend != "vulkan" {
		t.Fatalf("Backend = %q, want vulkan", got.Backend)
	}
	wantDesc := "vulkan: NVIDIA Tesla T4 (CoopMat FP16 16x16x16)"
	if got.DeviceDescription != wantDesc {
		t.Fatalf("DeviceDescription = %q, want %q", got.DeviceDescription, wantDesc)
	}
	if got.DriverInfo != "Vulkan 1.3.280 (driver 0x89840000)" || got.UMA || !got.CoopMatFP16Enabled || got.CoopMatM != 16 || got.CoopMatN != 16 || got.CoopMatK != 16 {
		t.Fatalf("unexpected telemetry hardware fields: %+v", got)
	}

	fallback := buildGPUTelemetry(
		onnx.GPUStats{},
		onnx.SessionGPUStats{Active: true, DeviceOps: 3, ScopeSubmits: 1},
		"metal",
	)
	if fallback == nil || fallback.Backend != "metal" || fallback.DeviceDescription != "" {
		t.Fatalf("fallback buildGPUTelemetry() = %+v, want backend=metal empty description", fallback)
	}
}
