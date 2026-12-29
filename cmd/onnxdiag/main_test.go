package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/GopherML/onnx"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func Test_Analyzer_TestdataFixtures(t *testing.T) {
	type testcase struct {
		name         string
		modelPath    string
		wantAccepted bool
		wantLoadOK   bool
		wantOps      int
		wantBlockers int
		wantContains []string
	}

	tests := []testcase{
		{
			name:         "profile identity",
			modelPath:    filepath.Join("..", "..", "testdata", "profile", "identity.onnx"),
			wantAccepted: true,
			wantLoadOK:   true,
			wantOps:      1,
			wantBlockers: 0,
			wantContains: []string{
				`(""", Identity)`,
				`class=SUPPORTED`,
				`default_limits: SUCCESS`,
			},
		},
		{
			name:         "m1 mlp with initializers",
			modelPath:    filepath.Join("..", "..", "testdata", "m1", "mlp_initializers.onnx"),
			wantAccepted: true,
			wantLoadOK:   true,
			wantOps:      3,
			wantBlockers: 0,
			wantContains: []string{
				`("", Gemm) nodes=1 class=SUPPORTED`,
				`("", Relu) nodes=1 class=SUPPORTED`,
				`("", Softmax) nodes=1 class=SUPPORTED`,
				`default_limits: SUCCESS`,
			},
		},
	}

	// Fix quoted string check in first case to match exact Render output.
	tests[0].wantContains[0] = `("", Identity)`

	var (
		analyzer *Analyzer
		err      error
	)

	if analyzer, err = NewAnalyzer(); err != nil {
		t.Fatalf("NewAnalyzer() error = %v", err)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var report *Report
			if report, err = analyzer.AnalyzeFile(context.Background(), tt.modelPath, ""); err != nil {
				t.Fatalf("AnalyzeFile(%q) error = %v", tt.modelPath, err)
			}

			if report.ProfileAccepted != tt.wantAccepted {
				t.Fatalf("ProfileAccepted = %t, want %t", report.ProfileAccepted, tt.wantAccepted)
			}

			if report.LoadSucceeded != tt.wantLoadOK {
				t.Fatalf("LoadSucceeded = %t, want %t (err=%q)", report.LoadSucceeded, tt.wantLoadOK, report.DefaultLoadError)
			}

			if len(report.Operators) != tt.wantOps {
				t.Fatalf("len(Operators) = %d, want %d", len(report.Operators), tt.wantOps)
			}

			if len(report.BlockingGaps) != tt.wantBlockers {
				t.Fatalf("len(BlockingGaps) = %d, want %d: %+v", len(report.BlockingGaps), tt.wantBlockers, report.BlockingGaps)
			}

			var buf bytes.Buffer
			if err = report.Render(&buf); err != nil {
				t.Fatalf("Render() error = %v", err)
			}

			rendered := buf.String()
			for _, sub := range tt.wantContains {
				if !strings.Contains(rendered, sub) {
					t.Fatalf("rendered report missing %q:\n%s", sub, rendered)
				}
			}
		})
	}
}

func Test_Analyzer_GapClassifications(t *testing.T) {
	type testcase struct {
		name               string
		model              *onnxpb.ModelProto
		wantClassByOp      map[string]string
		wantNonLeadingAxis []int
		wantLoadErrorSub   string
	}

	tests := []testcase{
		{
			name: "unsupported op and opset with non-leading dynamic dim",
			model: &onnxpb.ModelProto{
				IrVersion: proto.Int64(3),
				OpsetImport: []*onnxpb.OperatorSetIdProto{
					{Domain: proto.String(""), Version: proto.Int64(10)},
				},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("gap_probe"),
					Input: []*onnxpb.ValueInfoProto{
						tensorValueInfo("ids", onnxpb.TensorProto_INT64, []string{"batch", "seq"}),
					},
					Output: []*onnxpb.ValueInfoProto{
						tensorValueInfo("out", onnxpb.TensorProto_BOOL, []string{"batch", "seq"}),
					},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("NonZero"),
							Input:  []string{"ids"},
							Output: []string{"out"},
						},
						{
							OpType: proto.String("Identity"),
							Input:  []string{"ids"},
							Output: []string{"ids_copy"},
						},
					},
				},
			},
			wantClassByOp: map[string]string{
				"NonZero":  ClassUnsupportedOp,
				"Identity": ClassUnsupportedOpset,
			},
			wantNonLeadingAxis: []int{1},
			wantLoadErrorSub:   "ir_version 3",
		},
		{
			name: "unsupported attr and unsupported dtype at valid profile",
			model: &onnxpb.ModelProto{
				IrVersion: proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{
					{Domain: proto.String(""), Version: proto.Int64(13)},
				},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("attr_dtype_probe"),
					Input: []*onnxpb.ValueInfoProto{
						tensorValueInfoFixed("x_i16", onnxpb.TensorProto_INT16, []int64{1, 4}),
					},
					Output: []*onnxpb.ValueInfoProto{
						tensorValueInfoFixed("z", onnxpb.TensorProto_INT16, []int64{1, 4}),
					},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("Add"),
							Input:  []string{"x_i16", "x_i16"},
							Output: []string{"sum_i16"},
						},
						{
							OpType: proto.String("Reshape"),
							Input:  []string{"sum_i16", "shape_const"},
							Output: []string{"z"},
							Attribute: []*onnxpb.AttributeProto{
								{
									Name: proto.String("allowzero"),
									Type: onnxpb.AttributeProto_INT.Enum(),
									I:    proto.Int64(1),
								},
							},
						},
					},
					Initializer: []*onnxpb.TensorProto{
						{
							Name:      proto.String("shape_const"),
							DataType:  proto.Int32(int32(onnxpb.TensorProto_INT64)),
							Dims:      []int64{2},
							Int64Data: []int64{1, 4},
						},
					},
				},
			},
			wantClassByOp: map[string]string{
				"Add":     ClassUnsupportedDType,
				"Reshape": ClassUnsupportedAttr,
			},
			wantLoadErrorSub: "unsupported",
		},
		{
			name: "resize unsupported mode and antialias",
			model: &onnxpb.ModelProto{
				IrVersion: proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{
					{Domain: proto.String(""), Version: proto.Int64(19)},
				},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("resize_attr_probe"),
					Input: []*onnxpb.ValueInfoProto{
						tensorValueInfoFixed("x", onnxpb.TensorProto_FLOAT, []int64{1, 1, 2, 2}),
					},
					Output: []*onnxpb.ValueInfoProto{
						tensorValueInfoFixed("y", onnxpb.TensorProto_FLOAT, []int64{1, 1, 4, 4}),
					},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("Resize"),
							Input:  []string{"x", "", "scales"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("cubic")},
								{Name: proto.String("antialias"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
							},
						},
					},
					Initializer: []*onnxpb.TensorProto{
						{
							Name:      proto.String("scales"),
							DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
							Dims:      []int64{4},
							FloatData: []float32{1, 1, 2, 2},
						},
					},
				},
			},
			wantClassByOp: map[string]string{
				"Resize": ClassUnsupportedAttr,
			},
			wantLoadErrorSub: "unsupported",
		},
	}

	var (
		analyzer *Analyzer
		err      error
	)

	if analyzer, err = NewAnalyzer(); err != nil {
		t.Fatalf("NewAnalyzer() error = %v", err)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw, marshalErr := proto.Marshal(tt.model)
			if marshalErr != nil {
				t.Fatalf("proto.Marshal() error = %v", marshalErr)
			}

			modelPath := filepath.Join(t.TempDir(), "model.onnx")
			if err = os.WriteFile(modelPath, raw, 0o600); err != nil {
				t.Fatalf("WriteFile() error = %v", err)
			}

			var report *Report
			if report, err = analyzer.AnalyzeFile(context.Background(), modelPath, ""); err != nil {
				t.Fatalf("AnalyzeFile() error = %v", err)
			}

			if len(tt.wantNonLeadingAxis) > 0 {
				if len(report.Inputs) == 0 || len(report.Inputs[0].NonLeadingDynamicAxes) != len(tt.wantNonLeadingAxis) {
					t.Fatalf("NonLeadingDynamicAxes = %+v, want %v", report.Inputs, tt.wantNonLeadingAxis)
				}
			}

			gotByOp := make(map[string]string, len(report.Operators))
			for _, op := range report.Operators {
				gotByOp[op.OpType] = op.Classification
			}

			for op, wantClass := range tt.wantClassByOp {
				if gotByOp[op] != wantClass {
					t.Fatalf("op %q classification = %q, want %q (ops=%+v)", op, gotByOp[op], wantClass, report.Operators)
				}
			}

			if !strings.Contains(report.DefaultLoadError, tt.wantLoadErrorSub) {
				t.Fatalf("DefaultLoadError = %q, want substring %q", report.DefaultLoadError, tt.wantLoadErrorSub)
			}
		})
	}
}

func Test_Run_GoldenParity(t *testing.T) {
	golden := GoldenSuite{
		Model: "identity.onnx",
		Case:  "batch2",
		Inputs: []GoldenTensor{
			{
				Name:        "x",
				DType:       "float32",
				Shape:       []int64{2, 2},
				Float32Data: []float32{1.25, -2.5, 3.0, 0.5},
			},
		},
		Outputs: []GoldenTensor{
			{
				Name:        "y",
				DType:       "float32",
				Shape:       []int64{2, 2},
				Float32Data: []float32{1.25, -2.5, 3.0, 0.5},
			},
		},
	}

	raw, err := json.Marshal(golden)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}

	goldenPath := filepath.Join(t.TempDir(), "golden.json")
	if err = os.WriteFile(goldenPath, raw, 0o600); err != nil {
		t.Fatalf("WriteFile() error = %v", err)
	}

	modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")
	var (
		stdout bytes.Buffer
		stderr bytes.Buffer
	)

	if err = run([]string{"-device", "cpu", "-model", modelPath, "-golden", goldenPath}, &stdout, &stderr); err != nil {
		t.Fatalf("run() error = %v (stderr=%s)", err, stderr.String())
	}

	output := stdout.String()
	for _, want := range []string{"matched: true", "max_abs=0", "default_limits: SUCCESS", "device=cpu", "latency:"} {
		if !strings.Contains(output, want) {
			t.Fatalf("CLI output missing %q:\n%s", want, output)
		}
	}
}

func Test_Run_InvalidDeviceFlag(t *testing.T) {
	modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")
	var (
		stdout bytes.Buffer
		stderr bytes.Buffer
	)

	err := run([]string{"-device", "tpu", "-model", modelPath}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "-device") {
		t.Fatalf("run(-device tpu) error = %v, want -device error", err)
	}
}

func Test_Run_MissingModelFlag(t *testing.T) {
	var (
		stdout bytes.Buffer
		stderr bytes.Buffer
	)

	err := run(nil, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "-model") {
		t.Fatalf("run(nil) error = %v, want -model error", err)
	}
}

func Test_Run_FlagsAndSyntheticBenchmark(t *testing.T) {
	modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")

	// Device parsing matrix including auto fallback and auto hit.
	for _, tc := range []struct {
		name  string
		probe func() (onnx.Device, bool)
		want  onnx.Device
	}{
		{name: "", want: onnx.DeviceCPU},
		{name: "cpu", want: onnx.DeviceCPU},
		{name: "metal", want: onnx.DeviceMetal},
		{name: "vulkan", want: onnx.DeviceVulkan},
		{name: "gpu", want: onnx.DeviceGPU},
		{name: "auto", probe: func() (onnx.Device, bool) { return onnx.DeviceCPU, false }, want: onnx.DeviceCPU},
		{name: "auto", probe: func() (onnx.Device, bool) { return onnx.DeviceVulkan, true }, want: onnx.DeviceVulkan},
	} {
		got, err := resolveDevice(tc.name, tc.probe)
		if err != nil || got != tc.want {
			t.Fatalf("resolveDevice(%q) = (%v, %v), want %v", tc.name, got, err, tc.want)
		}
	}

	// Precision parsing.
	if wp, ap, label, err := parsePrecision("fp32"); err != nil || wp != onnx.WeightFloat32 || ap != onnx.ActivationFloat32 || label != "fp32" {
		t.Fatalf("parsePrecision(fp32) = (%v, %v, %q, %v)", wp, ap, label, err)
	}

	if wp, ap, label, err := parsePrecision("fp16"); err != nil || wp != onnx.WeightFloat16 || ap != onnx.ActivationFloat16 || label != "fp16" {
		t.Fatalf("parsePrecision(fp16) = (%v, %v, %q, %v)", wp, ap, label, err)
	}

	if _, _, _, err := parsePrecision("bf16"); err == nil || !strings.Contains(err.Error(), "-precision") {
		t.Fatalf("parsePrecision(bf16) err = %v, want -precision error", err)
	}

	// Invalid warmup / iters / precision flags.
	var stdout, stderr bytes.Buffer
	for _, args := range [][]string{
		{"-model", modelPath, "-warmup", "-1"},
		{"-model", modelPath, "-iters", "0"},
		{"-model", modelPath, "-precision", "int8"},
	} {
		stdout.Reset()
		stderr.Reset()
		if err := run(args, &stdout, &stderr); err == nil {
			t.Fatalf("run(%v) expected error", args)
		}
	}

	// Synthetic benchmark mode without -golden.
	stdout.Reset()
	stderr.Reset()
	if err := run([]string{"-model", modelPath, "-device", "auto", "-precision", "fp32", "-warmup", "1", "-iters", "3"}, &stdout, &stderr); err != nil {
		t.Fatalf("run(synthetic) err = %v (stderr=%s)", err, stderr.String())
	}

	out := stdout.String()
	for _, sub := range []string{"--- Synthetic Benchmark", "warmup=1 iters=3", "p50=", "p95="} {
		if !strings.Contains(out, sub) {
			t.Fatalf("synthetic output missing %q:\n%s", sub, out)
		}
	}

	// Verify latencyPercentiles helper is wired through AnalyzeOptions.
	p50, p95 := latencyPercentiles([]time.Duration{5 * time.Millisecond, 1 * time.Millisecond, 3 * time.Millisecond})
	if p50 != 3*time.Millisecond || p95 != 3*time.Millisecond {
		t.Fatalf("latencyPercentiles = (%s, %s), want (3ms, 3ms)", p50, p95)
	}
}

func Test_Golden_Int32AndFloat16(t *testing.T) {
	i32Tensor, err := toONNXTensor(GoldenTensor{
		Name:      "x_i32",
		DType:     "int32",
		Shape:     []int64{2},
		Int32Data: []int32{-5, 17},
	})
	if err != nil {
		t.Fatalf("toONNXTensor(int32) error = %v", err)
	}

	sumI32, err := compareTensor(GoldenTensor{
		Name:      "x_i32",
		DType:     "int32",
		Shape:     []int64{2},
		Int32Data: []int32{-5, 17},
	}, i32Tensor)
	if err != nil || !sumI32.Matched || !sumI32.ExactMatch {
		t.Fatalf("compareTensor(int32) = %+v, err=%v", sumI32, err)
	}

	f16Tensor, err := toONNXTensor(GoldenTensor{
		Name:        "x_f16",
		DType:       "float16",
		Shape:       []int64{2},
		Float16Data: []uint16{0x3C00, 0x8000},
	})
	if err != nil {
		t.Fatalf("toONNXTensor(float16) error = %v", err)
	}

	sumF16, err := compareTensor(GoldenTensor{
		Name:        "x_f16",
		DType:       "float16",
		Shape:       []int64{2},
		Float16Data: []uint16{0x3C00, 0x8000},
	}, f16Tensor)
	if err != nil || !sumF16.Matched || !sumF16.ExactMatch {
		t.Fatalf("compareTensor(float16) = %+v, err=%v", sumF16, err)
	}
}

func tensorValueInfo(name string, elemType onnxpb.TensorProto_DataType, dims []string) (out *onnxpb.ValueInfoProto) {
	shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: d},
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(elemType)),
					Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

func tensorValueInfoFixed(name string, elemType onnxpb.TensorProto_DataType, dims []int64) (out *onnxpb.ValueInfoProto) {
	shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(elemType)),
					Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}
