package onnx

import (
	"context"
	"math"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func metalDynQuantBytesFromInt8(vals []int8) (out []byte) {
	out = make([]byte, len(vals))
	for i, v := range vals {
		out[i] = byte(v)
	}

	return out
}

func metalDynQuantTensorProto(name string, dt int32, dims []int64, raw []byte, floats []float32, ints []int64) (out *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(dt),
		Dims:      dims,
		RawData:   raw,
		FloatData: floats,
		Int64Data: ints,
	}
}

func metalDynQuantValueInfo(name string, dt int32, dims []int64) (out *onnxpb.ValueInfoProto) {
	shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		shape[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(dt),
					Shape:    &onnxpb.TensorShapeProto{Dim: shape},
				},
			},
		},
	}
}

func runCPUAndMetalParity(
	t *testing.T,
	modelProto *onnxpb.ModelProto,
	inputs map[string]*Tensor,
) (cpuOuts []NamedTensor, metalOuts []NamedTensor, stats SessionGPUStats) {
	t.Helper()
	var (
		ctx = context.Background()
		raw []byte
		err error
	)

	if raw, err = proto.Marshal(modelProto); err != nil {
		t.Fatalf("marshal model: %v", err)
	}

	var cpuModel *Model
	if cpuModel, err = LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}}); err != nil {
		t.Fatalf("load CPU model: %v", err)
	}

	defer func() { _ = cpuModel.Close() }()
	var cpuSess *Session
	if cpuSess, err = cpuModel.NewSession(); err != nil {
		t.Fatalf("new CPU session: %v", err)
	}

	defer func() { _ = cpuSess.Close() }()
	if cpuOuts, err = cpuSess.Run(ctx, inputs, RunOptions{}); err != nil {
		t.Fatalf("run CPU session: %v", err)
	}

	var metalModel *Model
	if metalModel, err = LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceMetal}}); err != nil {
		t.Fatalf("load Metal model: %v", err)
	}

	defer func() { _ = metalModel.Close() }()
	var metalSess *Session
	if metalSess, err = metalModel.NewSession(); err != nil {
		t.Fatalf("new Metal session: %v", err)
	}

	defer func() { _ = metalSess.Close() }()
	if metalOuts, err = metalSess.Run(ctx, inputs, RunOptions{}); err != nil {
		t.Fatalf("run Metal session: %v", err)
	}

	if stats, err = metalSess.GPUStats(); err != nil {
		t.Fatalf("read Metal GPUStats: %v", err)
	}

	return cpuOuts, metalOuts, stats
}

func assertMetalDynQuantClose(t *testing.T, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length mismatch: got %d, want %d", len(got), len(want))
	}

	var maxAbs float64
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		if diff > maxAbs {
			maxAbs = diff
		}
	}

	if maxAbs > tol {
		t.Fatalf("max_abs %.6g exceeds tolerance %.6g", maxAbs, tol)
	}
}

func TestMetalDynamicQuantMatMulFanOutSingleScope(t *testing.T) {
	requireMetal(t)

	// One DynamicQuantizeLinear feeding 3 MatMulInteger branches (Q/K/V fan-out=3),
	// followed by Cast(Int32->Float32) -> Mul(scale_x * scale_w) -> Add(bias) -> Add(q+k+v).
	const (
		batch = 1
		seq   = 4
		kDim  = 8
		nDim  = 6
	)

	wQ := make([]int8, kDim*nDim)
	wK := make([]int8, kDim*nDim)
	wV := make([]uint8, kDim*nDim)
	for i := range kDim * nDim {
		wQ[i] = int8((i*7)%19 - 9)
		wK[i] = int8((i*11)%23 - 11)
		wV[i] = uint8(100 + (i*13)%50)
	}

	zpKPerCol := []int8{-2, 0, 3, -1, 2, 1}
	biasQ := []float32{0.1, -0.2, 0.3, -0.4, 0.5, -0.6}
	biasK := []float32{-0.15, 0.25, -0.35, 0.45, -0.55, 0.65}
	biasV := []float32{0.05, 0.1, -0.05, -0.1, 0.2, -0.2}

	modelProto := buildDynamicQuantGraphModel(
		11,
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("x", 1, []int64{batch, seq, kDim})},
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("out", 1, []int64{batch, seq, nDim})},
		[]*onnxpb.TensorProto{
			metalDynQuantTensorProto("w_q", 3, []int64{kDim, nDim}, metalDynQuantBytesFromInt8(wQ), nil, nil),
			metalDynQuantTensorProto("zp_q", 3, nil, metalDynQuantBytesFromInt8([]int8{1}), nil, nil),
			metalDynQuantTensorProto("s_q", 1, nil, nil, []float32{0.025}, nil),
			metalDynQuantTensorProto("b_q", 1, []int64{nDim}, nil, biasQ, nil),

			metalDynQuantTensorProto("w_k", 3, []int64{kDim, nDim}, metalDynQuantBytesFromInt8(wK), nil, nil),
			metalDynQuantTensorProto("zp_k", 3, []int64{nDim}, metalDynQuantBytesFromInt8(zpKPerCol), nil, nil),
			metalDynQuantTensorProto("s_k", 1, nil, nil, []float32{0.03}, nil),
			metalDynQuantTensorProto("b_k", 1, []int64{nDim}, nil, biasK, nil),

			metalDynQuantTensorProto("w_v", 2, []int64{kDim, nDim}, wV, nil, nil),
			metalDynQuantTensorProto("zp_v", 2, nil, []byte{120}, nil, nil),
			metalDynQuantTensorProto("s_v", 1, nil, nil, []float32{0.02}, nil),
			metalDynQuantTensorProto("b_v", 1, []int64{nDim}, nil, biasV, nil),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},

			{Name: proto.String("mm_q"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w_q", "x_zp", "zp_q"}, Output: []string{"q_i32"}},
			{Name: proto.String("cast_q"), OpType: proto.String("Cast"), Input: []string{"q_i32"}, Output: []string{"q_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_sq"), OpType: proto.String("Mul"), Input: []string{"x_s", "s_q"}, Output: []string{"sc_q"}},
			{Name: proto.String("mul_q"), OpType: proto.String("Mul"), Input: []string{"q_f32", "sc_q"}, Output: []string{"q_scaled"}},
			{Name: proto.String("add_q"), OpType: proto.String("Add"), Input: []string{"q_scaled", "b_q"}, Output: []string{"q_out"}},

			{Name: proto.String("mm_k"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w_k", "x_zp", "zp_k"}, Output: []string{"k_i32"}},
			{Name: proto.String("cast_k"), OpType: proto.String("Cast"), Input: []string{"k_i32"}, Output: []string{"k_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_sk"), OpType: proto.String("Mul"), Input: []string{"x_s", "s_k"}, Output: []string{"sc_k"}},
			{Name: proto.String("mul_k"), OpType: proto.String("Mul"), Input: []string{"k_f32", "sc_k"}, Output: []string{"k_scaled"}},
			{Name: proto.String("add_k"), OpType: proto.String("Add"), Input: []string{"k_scaled", "b_k"}, Output: []string{"k_out"}},

			{Name: proto.String("mm_v"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w_v", "x_zp", "zp_v"}, Output: []string{"v_i32"}},
			{Name: proto.String("cast_v"), OpType: proto.String("Cast"), Input: []string{"v_i32"}, Output: []string{"v_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_sv"), OpType: proto.String("Mul"), Input: []string{"x_s", "s_v"}, Output: []string{"sc_v"}},
			{Name: proto.String("mul_v"), OpType: proto.String("Mul"), Input: []string{"v_f32", "sc_v"}, Output: []string{"v_scaled"}},
			{Name: proto.String("add_v"), OpType: proto.String("Add"), Input: []string{"v_scaled", "b_v"}, Output: []string{"v_out"}},

			{Name: proto.String("add_qk"), OpType: proto.String("Add"), Input: []string{"q_out", "k_out"}, Output: []string{"qk"}},
			{Name: proto.String("add_qkv"), OpType: proto.String("Add"), Input: []string{"qk", "v_out"}, Output: []string{"out"}},
		},
	)

	xVals := make([]float32, batch*seq*kDim)
	for i := range xVals {
		xVals[i] = float32(i%11-5) * 0.37
	}

	xTensor, err := NewFloat32([]int64{batch, seq, kDim}, xVals)
	if err != nil {
		t.Fatalf("new input tensor: %v", err)
	}

	cpuOuts, metalOuts, stats := runCPUAndMetalParity(t, modelProto, map[string]*Tensor{"x": xTensor})
	if stats.ScopeSubmits != 1 || stats.HostUploads != 1 || stats.HostDownloads != 1 || stats.HostFallbackOps != 0 {
		t.Fatalf("unexpected Metal stats: %+v", stats)
	}

	got, err := metalOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read Metal output: %v", err)
	}

	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read CPU output: %v", err)
	}

	assertMetalDynQuantClose(t, got, want, 1e-4)
}

func TestMetalDynamicQuantConvIntegerPaddedSingleScope(t *testing.T) {
	requireMetal(t)

	// Asymmetric input guarantees non-zero zp_x; ConvInteger uses pads=[1,1,1,1] and stride=[2,2]
	// so padding correctness (0 == zp_x - zp_x) is exercised directly on GPU.
	const (
		inC  = 3
		outC = 4
		inH  = 6
		inW  = 6
		kH   = 3
		kW   = 3
	)

	wVals := make([]uint8, outC*inC*kH*kW)
	for i := range wVals {
		wVals[i] = uint8(90 + (i*17)%80)
	}

	wZP := []uint8{110, 128, 135, 120}
	wScale := []float32{0.015, 0.02, 0.025, 0.018}
	bias := []float32{0.2, -0.3, 0.4, -0.1}

	modelProto := buildDynamicQuantGraphModel(
		11,
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("x", 1, []int64{1, inC, inH, inW})},
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("out", 1, []int64{1, outC, 3, 3})},
		[]*onnxpb.TensorProto{
			metalDynQuantTensorProto("w", 2, []int64{outC, inC, kH, kW}, wVals, nil, nil),
			metalDynQuantTensorProto("w_zp", 2, []int64{outC}, wZP, nil, nil),
			metalDynQuantTensorProto("w_scale", 1, []int64{outC}, nil, wScale, nil),
			metalDynQuantTensorProto("scale_shape", 7, []int64{4}, nil, nil, []int64{1, outC, 1, 1}),
			metalDynQuantTensorProto("bias", 1, []int64{1, outC, 1, 1}, nil, bias, nil),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
			{
				Name:   proto.String("conv_i"),
				OpType: proto.String("ConvInteger"),
				Input:  []string{"x_q", "w", "x_zp", "w_zp"},
				Output: []string{"conv_i32"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
					{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
				},
			},
			{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"conv_i32"}, Output: []string{"conv_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_s"), OpType: proto.String("Mul"), Input: []string{"x_s", "w_scale"}, Output: []string{"scale_1d"}},
			{Name: proto.String("reshape_s"), OpType: proto.String("Reshape"), Input: []string{"scale_1d", "scale_shape"}, Output: []string{"scale_4d"}},
			{Name: proto.String("mul_out"), OpType: proto.String("Mul"), Input: []string{"conv_f32", "scale_4d"}, Output: []string{"scaled"}},
			{Name: proto.String("add_bias"), OpType: proto.String("Add"), Input: []string{"scaled", "bias"}, Output: []string{"out"}},
		},
	)

	xVals := make([]float32, inC*inH*inW)
	for i := range xVals {
		xVals[i] = float32(i%13-4)*0.42 + float32(i%7)*0.013
	}

	xTensor, err := NewFloat32([]int64{1, inC, inH, inW}, xVals)
	if err != nil {
		t.Fatalf("new input tensor: %v", err)
	}

	cpuOuts, metalOuts, stats := runCPUAndMetalParity(t, modelProto, map[string]*Tensor{"x": xTensor})
	if stats.ScopeSubmits != 1 || stats.HostUploads != 1 || stats.HostDownloads != 1 || stats.HostFallbackOps != 0 {
		t.Fatalf("unexpected Metal stats: %+v", stats)
	}

	got, err := metalOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read Metal output: %v", err)
	}

	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read CPU output: %v", err)
	}

	assertMetalDynQuantClose(t, got, want, 1e-4)
}

func TestMetalFusedGatherDequantizeAndDynamicQuantSingleScope(t *testing.T) {
	requireMetal(t)

	const (
		vocab  = 16
		hidden = 8
		outDim = 4
	)

	table := make([]uint8, vocab*hidden)
	for i := range table {
		table[i] = uint8(50 + (i*9)%150)
	}

	wVals := make([]int8, hidden*outDim)
	for i := range wVals {
		wVals[i] = int8((i*5)%17 - 8)
	}

	modelProto := buildDynamicQuantGraphModel(
		11,
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("ids", 7, []int64{1, 3})},
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("out", 1, []int64{1, 3, outDim})},
		[]*onnxpb.TensorProto{
			metalDynQuantTensorProto("emb_u8", 2, []int64{vocab, hidden}, table, nil, nil),
			metalDynQuantTensorProto("emb_scale", 1, nil, nil, []float32{0.0125}, nil),
			metalDynQuantTensorProto("emb_zp", 2, nil, []byte{120}, nil, nil),
			metalDynQuantTensorProto("w", 3, []int64{hidden, outDim}, metalDynQuantBytesFromInt8(wVals), nil, nil),
			metalDynQuantTensorProto("w_zp", 3, nil, metalDynQuantBytesFromInt8([]int8{0}), nil, nil),
			metalDynQuantTensorProto("w_scale", 1, nil, nil, []float32{0.02}, nil),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("gather"), OpType: proto.String("Gather"), Input: []string{"emb_u8", "ids"}, Output: []string{"g_u8"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
			{Name: proto.String("dq"), OpType: proto.String("DequantizeLinear"), Input: []string{"g_u8", "emb_scale", "emb_zp"}, Output: []string{"emb"}},
			{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"emb"}, Output: []string{"x_q", "x_s", "x_zp"}},
			{Name: proto.String("mm"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w", "x_zp", "w_zp"}, Output: []string{"y_i32"}},
			{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_s"), OpType: proto.String("Mul"), Input: []string{"x_s", "w_scale"}, Output: []string{"sc"}},
			{Name: proto.String("mul_y"), OpType: proto.String("Mul"), Input: []string{"y_f32", "sc"}, Output: []string{"out"}},
		},
	)

	idsTensor, err := NewInt64([]int64{1, 3}, []int64{2, 7, 15})
	if err != nil {
		t.Fatalf("new ids tensor: %v", err)
	}

	cpuOuts, metalOuts, stats := runCPUAndMetalParity(t, modelProto, map[string]*Tensor{"ids": idsTensor})
	if stats.ScopeSubmits != 1 || stats.HostUploads != 0 || stats.HostDownloads != 1 || stats.HostFallbackOps != 0 {
		t.Fatalf("unexpected Metal stats: %+v", stats)
	}

	got, err := metalOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read Metal output: %v", err)
	}

	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read CPU output: %v", err)
	}

	assertMetalDynQuantClose(t, got, want, 1e-4)
}

func TestMetalDynamicQuantFallbackWhenYHasUnsupportedConsumer(t *testing.T) {
	requireMetal(t)

	// y_u8 is exposed as a graph output in addition to feeding MatMulInteger.
	// Metal must keep DynamicQuantizeLinear + MatMulInteger on CPU so y_u8 is exact.
	wVals := []int8{1, -2, 3, -4, 2, -1, 0, 5}
	modelProto := buildDynamicQuantGraphModel(
		11,
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("x", 1, []int64{2, 4})},
		[]*onnxpb.ValueInfoProto{
			metalDynQuantValueInfo("y_u8", 2, []int64{2, 4}),
			metalDynQuantValueInfo("out", 1, []int64{2, 2}),
		},
		[]*onnxpb.TensorProto{
			metalDynQuantTensorProto("w", 3, []int64{4, 2}, metalDynQuantBytesFromInt8(wVals), nil, nil),
			metalDynQuantTensorProto("w_zp", 3, nil, metalDynQuantBytesFromInt8([]int8{0}), nil, nil),
			metalDynQuantTensorProto("w_scale", 1, nil, nil, []float32{0.05}, nil),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"y_u8", "x_s", "x_zp"}},
			{Name: proto.String("mm"), OpType: proto.String("MatMulInteger"), Input: []string{"y_u8", "w", "x_zp", "w_zp"}, Output: []string{"y_i32"}},
			{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_s"), OpType: proto.String("Mul"), Input: []string{"x_s", "w_scale"}, Output: []string{"sc"}},
			{Name: proto.String("mul_y"), OpType: proto.String("Mul"), Input: []string{"y_f32", "sc"}, Output: []string{"out"}},
		},
	)

	xTensor, err := NewFloat32([]int64{2, 4}, []float32{-1.2, 0.4, 2.5, -0.8, 0.0, 1.1, -2.3, 0.7})
	if err != nil {
		t.Fatalf("new input tensor: %v", err)
	}

	cpuOuts, metalOuts, stats := runCPUAndMetalParity(t, modelProto, map[string]*Tensor{"x": xTensor})
	if stats.HostFallbackOps == 0 {
		t.Fatalf("expected CPU fallback when y_u8 is a graph output, got stats: %+v", stats)
	}

	gotU8, err := metalOuts[0].Tensor.Uint8Values()
	if err != nil {
		t.Fatalf("read Metal y_u8: %v", err)
	}

	wantU8, err := cpuOuts[0].Tensor.Uint8Values()
	if err != nil {
		t.Fatalf("read CPU y_u8: %v", err)
	}

	if len(gotU8) != len(wantU8) {
		t.Fatalf("y_u8 length mismatch: %d vs %d", len(gotU8), len(wantU8))
	}

	for i := range wantU8 {
		if gotU8[i] != wantU8[i] {
			t.Fatalf("y_u8[%d] mismatch: got %d, want %d", i, gotU8[i], wantU8[i])
		}
	}

	gotF32, err := metalOuts[1].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read Metal out: %v", err)
	}

	wantF32, err := cpuOuts[1].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("read CPU out: %v", err)
	}

	assertMetalDynQuantClose(t, gotF32, wantF32, 1e-5)
}

func TestMetalDynamicQuantDirectInt32OutputMaterialization(t *testing.T) {
	requireMetal(t)

	// MatMulInteger output is directly a graph output (no Cast) -> Metal must materialize Int32.
	wVals := []int8{2, -3, 1, 4, -2, 5, 3, -1}
	modelProto := buildDynamicQuantGraphModel(
		11,
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("x", 1, []int64{2, 4})},
		[]*onnxpb.ValueInfoProto{metalDynQuantValueInfo("y_i32", 6, []int64{2, 2})},
		[]*onnxpb.TensorProto{
			metalDynQuantTensorProto("w", 3, []int64{4, 2}, metalDynQuantBytesFromInt8(wVals), nil, nil),
			metalDynQuantTensorProto("w_zp", 3, nil, metalDynQuantBytesFromInt8([]int8{1}), nil, nil),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
			{Name: proto.String("mm"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w", "x_zp", "w_zp"}, Output: []string{"y_i32"}},
		},
	)

	xTensor, err := NewFloat32([]int64{2, 4}, []float32{-1.0, 0.5, 2.0, -0.5, 0.25, 1.5, -1.5, 0.75})
	if err != nil {
		t.Fatalf("new input tensor: %v", err)
	}

	cpuOuts, metalOuts, stats := runCPUAndMetalParity(t, modelProto, map[string]*Tensor{"x": xTensor})
	if stats.ScopeSubmits != 1 || stats.HostUploads != 1 || stats.HostDownloads != 1 || stats.HostFallbackOps != 0 {
		t.Fatalf("unexpected Metal stats: %+v", stats)
	}

	gotI32, err := metalOuts[0].Tensor.Int32Values()
	if err != nil {
		t.Fatalf("read Metal y_i32: %v", err)
	}

	wantI32, err := cpuOuts[0].Tensor.Int32Values()
	if err != nil {
		t.Fatalf("read CPU y_i32: %v", err)
	}

	if len(gotI32) != len(wantI32) {
		t.Fatalf("y_i32 length mismatch: %d vs %d", len(gotI32), len(wantI32))
	}

	for i := range wantI32 {
		if gotI32[i] != wantI32[i] {
			t.Fatalf("y_i32[%d] mismatch: got %d, want %d", i, gotI32[i], wantI32[i])
		}
	}
}
