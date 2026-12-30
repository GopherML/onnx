package onnx

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func buildSyntheticAddMatMulReluModel(t *testing.T) []byte {
	t.Helper()
	wData := []float32{
		1, -2, 0.5,
		-1, 3, -0.5,
	}
	bData := []float32{
		0.25, -0.5, 1.0,
		0.25, -0.5, 1.0,
	}
	model := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(18)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("synthetic_gpu_smoke"),
			Input: []*onnxpb.ValueInfoProto{
				makeFloatValueInfo("x", []int64{2, 2}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFloatValueInfo("y", []int64{2, 3}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatTensorProto("w", []int64{2, 3}, wData),
				makeFloatTensorProto("b", []int64{2, 3}, bData),
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"mm"}},
				{OpType: proto.String("Add"), Input: []string{"mm", "b"}, Output: []string{"add"}},
				{OpType: proto.String("Relu"), Input: []string{"add"}, Output: []string{"y"}},
			},
		},
	}
	raw, err := proto.Marshal(model)
	if err != nil {
		t.Fatalf("marshal synthetic model: %v", err)
	}
	return raw
}

func makeFloatValueInfo(name string, shape []int64) *onnxpb.ValueInfoProto {
	dims := make([]*onnxpb.TensorShapeProto_Dimension, len(shape))
	for i, d := range shape {
		dims[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}
	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
					Shape:    &onnxpb.TensorShapeProto{Dim: dims},
				},
			},
		},
	}
}

func makeFloatTensorProto(name string, shape []int64, vals []float32) *onnxpb.TensorProto {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
		Dims:      shape,
		FloatData: vals,
	}
}

func TestDeviceGPUSyntheticParity(t *testing.T) {
	raw := buildSyntheticAddMatMulReluModel(t)
	ctx := context.Background()
	x, err := NewFloat32([]int64{2, 2}, []float32{1, 2, -3, 4})
	if err != nil {
		t.Fatalf("NewFloat32: %v", err)
	}

	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatalf("load CPU: %v", err)
	}
	defer closeForTest(t, cpuModel)
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatalf("CPU session: %v", err)
	}
	defer closeForTest(t, cpuSess)
	cpuOuts, err := cpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatalf("CPU run: %v", err)
	}
	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("CPU values: %v", err)
	}

	for _, dev := range []Device{DeviceGPU, DeviceVulkan} {
		t.Run(dev.String(), func(t *testing.T) {
			gpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: dev}})
			if errors.Is(err, ErrUnavailable) {
				t.Skipf("%s unavailable: %v", dev, err)
			}
			if err != nil {
				t.Fatalf("load %s: %v", dev, err)
			}
			defer closeForTest(t, gpuModel)
			gpuSess, err := gpuModel.NewSession()
			if err != nil {
				t.Fatalf("%s session: %v", dev, err)
			}
			defer closeForTest(t, gpuSess)
			gpuOuts, err := gpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
			if err != nil {
				t.Fatalf("%s run: %v", dev, err)
			}
			got, err := gpuOuts[0].Tensor.Float32Values()
			if err != nil {
				t.Fatalf("%s values: %v", dev, err)
			}
			if len(got) != len(want) {
				t.Fatalf("len mismatch: got %d want %d", len(got), len(want))
			}
			for i := range want {
				if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
					t.Errorf("idx %d: got %g want %g (diff %g)", i, got[i], want[i], diff)
				}
			}
			stats, err := gpuSess.GPUStats()
			if err != nil || !stats.Active || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
				t.Fatalf("%s stats = (%+v, %v), want Active=true HostFallbackOps=0 ScopeSubmits=1", dev, stats, err)
			}
		})
	}
}
