package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func dynamicQuantONNXDType(dt DataType) (out int32) {
	if dt == Uint8 {
		return 2
	}

	return 3
}

func buildDynamicQuantGraphModel(
	opset int64,
	inputs []*onnxpb.ValueInfoProto,
	outputs []*onnxpb.ValueInfoProto,
	initializers []*onnxpb.TensorProto,
	nodes []*onnxpb.NodeProto,
) (out *onnxpb.ModelProto) {
	return &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(opset)}},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("dynamic_quant_test"),
			Input:       inputs,
			Output:      outputs,
			Initializer: initializers,
			Node:        nodes,
		},
	}
}

func Test_DynamicQuantizeLinear(t *testing.T) {
	type testcase struct {
		name      string
		opset     int64
		shape     []int64
		vals      []float32
		wantY     []uint8
		wantScale float32
		wantZP    uint8
	}

	tests := []testcase{
		{
			name:      "mixed_range_onnx_spec",
			opset:     11,
			shape:     []int64{6},
			vals:      []float32{0, 2, -1, -255, 255, 1.5},
			wantY:     []uint8{128, 129, 128, 0, 255, 129},
			wantScale: 2.0,
			wantZP:    128,
		},
		{
			name:      "all_positive_includes_zero",
			opset:     13,
			shape:     []int64{4},
			vals:      []float32{25.5, 51.0, 127.5, 255.0},
			wantY:     []uint8{26, 51, 128, 255},
			wantScale: 1.0,
			wantZP:    0,
		},
		{
			name:      "all_negative_includes_zero",
			opset:     21,
			shape:     []int64{4},
			vals:      []float32{-255.0, -127.5, -51.0, -1.5},
			wantY:     []uint8{0, 127, 204, 253},
			wantScale: 1.0,
			wantZP:    255,
		},
		{
			name:      "all_zeros",
			opset:     11,
			shape:     []int64{2, 2},
			vals:      []float32{0, 0, 0, 0},
			wantY:     []uint8{0, 0, 0, 0},
			wantScale: 0,
			wantZP:    0,
		},
		{
			name:      "round_to_even_ties",
			opset:     11,
			shape:     []int64{5},
			vals:      []float32{0.0, 0.5, 1.5, 2.5, 255.0},
			wantY:     []uint8{0, 0, 2, 2, 255},
			wantScale: 1.0,
			wantZP:    0,
		},
		{
			name:      "rank0_scalar",
			opset:     11,
			shape:     nil,
			vals:      []float32{127.5},
			wantY:     []uint8{255},
			wantScale: 0.5,
			wantZP:    0,
		},
		{
			name:      "empty_tensor",
			opset:     11,
			shape:     []int64{0, 3},
			vals:      nil,
			wantY:     []uint8{},
			wantScale: 0,
			wantZP:    0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := buildDynamicQuantGraphModel(
				tt.opset,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, tt.shape, true)},
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("y", 2, tt.shape, true),
					makeONNX12ValueInfo("y_scale", 1, nil, true),
					makeONNX12ValueInfo("y_zp", 2, nil, true),
				},
				nil,
				[]*onnxpb.NodeProto{{
					Name:   proto.String("dql"),
					OpType: proto.String("DynamicQuantizeLinear"),
					Input:  []string{"x"},
					Output: []string{"y", "y_scale", "y_zp"},
				}},
			)

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outs, err := sess.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, tt.shape, tt.vals),
			}, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			assertUint8s(t, outs[0].Tensor, tt.shape, tt.wantY)
			gotScale, err := outs[1].Tensor.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			if len(outs[1].Tensor.Shape()) != 0 || len(gotScale) != 1 || math.Abs(float64(gotScale[0]-tt.wantScale)) > 1e-6 {
				t.Fatalf("y_scale = (%v, %v), want scalar %v", outs[1].Tensor.Shape(), gotScale, tt.wantScale)
			}

			assertUint8s(t, outs[2].Tensor, nil, []uint8{tt.wantZP})
		})
	}
}

func Test_MatMulInteger(t *testing.T) {
	type testcase struct {
		name      string
		opset     int64
		a         *Tensor
		b         *Tensor
		aZP       *Tensor
		bZP       *Tensor
		emptyAZP  bool
		wantShape []int64
		want      []int32
	}

	tests := []testcase{
		{
			name:      "uint8_x_uint8_scalar_zp",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{2, 3}, []uint8{1, 2, 3, 4, 5, 6}),
			b:         uint8TensorFixture(t, []int64{3, 2}, []uint8{7, 8, 9, 10, 11, 12}),
			aZP:       uint8TensorFixture(t, nil, []uint8{1}),
			bZP:       uint8TensorFixture(t, nil, []uint8{2}),
			wantShape: []int64{2, 2},
			want:      []int32{25, 28, 88, 100},
		},
		{
			name:      "uint8_x_int8_per_row_and_per_col_zp",
			opset:     13,
			a:         uint8TensorFixture(t, []int64{2, 3}, []uint8{10, 11, 12, 20, 21, 22}),
			b:         int8TensorFixture(t, []int64{3, 2}, []int8{1, -1, 2, -2, 3, -3}),
			aZP:       uint8TensorFixture(t, []int64{2}, []uint8{10, 20}),
			bZP:       int8TensorFixture(t, []int64{2}, []int8{1, -1}),
			wantShape: []int64{2, 2},
			want:      []int32{5, -5, 5, -5},
		},
		{
			name:      "int8_x_int8_omitted_azp_with_bzp",
			opset:     21,
			a:         int8TensorFixture(t, []int64{2, 2}, []int8{-2, 3, 4, -5}),
			b:         int8TensorFixture(t, []int64{2, 2}, []int8{1, 2, 3, 4}),
			bZP:       int8TensorFixture(t, []int64{1}, []int8{1}),
			emptyAZP:  true,
			wantShape: []int64{2, 2},
			want:      []int32{6, 7, -10, -11},
		},
		{
			name:      "batched_3d_broadcast",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{2, 2, 2}, []uint8{1, 2, 3, 4, 5, 6, 7, 8}),
			b:         int8TensorFixture(t, []int64{1, 2, 2}, []int8{1, 0, 0, -1}),
			wantShape: []int64{2, 2, 2},
			want:      []int32{1, -2, 3, -4, 5, -6, 7, -8},
		},
		{
			name:      "batched_4d_per_row_per_col",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{1, 2, 2, 2}, []uint8{2, 3, 4, 5, 6, 7, 8, 9}),
			b:         int8TensorFixture(t, []int64{2, 1, 2, 2}, []int8{1, 2, 3, 4, -1, -2, -3, -4}),
			aZP:       uint8TensorFixture(t, []int64{2}, []uint8{1, 2}),
			bZP:       int8TensorFixture(t, []int64{2}, []int8{1, 0}),
			wantShape: []int64{2, 2, 2, 2},
			want:      []int32{4, 10, 6, 16, 12, 34, 14, 40, -10, -10, -16, -16, -34, -34, -40, -40},
		},
		{
			name:      "1d_dot_product_scalar",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{3}, []uint8{3, 4, 5}),
			b:         int8TensorFixture(t, []int64{3}, []int8{1, 2, 3}),
			aZP:       uint8TensorFixture(t, nil, []uint8{1}),
			bZP:       int8TensorFixture(t, nil, []int8{1}),
			wantShape: nil,
			want:      []int32{11},
		},
		{
			name:      "1d_x_2d",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{2}, []uint8{2, 3}),
			b:         uint8TensorFixture(t, []int64{2, 3}, []uint8{1, 2, 3, 4, 5, 6}),
			wantShape: []int64{3},
			want:      []int32{14, 19, 24},
		},
		{
			name:      "2d_x_1d",
			opset:     11,
			a:         int8TensorFixture(t, []int64{2, 2}, []int8{1, 2, 3, 4}),
			b:         int8TensorFixture(t, []int64{2}, []int8{5, 6}),
			wantShape: []int64{2},
			want:      []int32{17, 39},
		},
		{
			name:      "empty_k_zero",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{2, 0}, nil),
			b:         int8TensorFixture(t, []int64{0, 3}, nil),
			wantShape: []int64{2, 3},
			want:      []int32{0, 0, 0, 0, 0, 0},
		},
		{
			name:      "empty_m_zero",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{0, 2}, nil),
			b:         int8TensorFixture(t, []int64{2, 3}, []int8{1, 2, 3, 4, 5, 6}),
			wantShape: []int64{0, 3},
			want:      []int32{},
		},
		{
			name:      "large_parallel_1x_n",
			opset:     11,
			a:         uint8TensorFixture(t, []int64{1, 512}, slices.Repeat([]uint8{2}, 512)),
			b:         int8TensorFixture(t, []int64{512, 200}, slices.Repeat([]int8{3}, 512*200)),
			aZP:       uint8TensorFixture(t, nil, []uint8{1}),
			bZP:       int8TensorFixture(t, nil, []int8{1}),
			wantShape: []int64{1, 200},
			want:      slices.Repeat([]int32{1024}, 200),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inInfos := []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", dynamicQuantONNXDType(tt.a.DataType()), tt.a.Shape(), true),
				makeONNX12ValueInfo("b", dynamicQuantONNXDType(tt.b.DataType()), tt.b.Shape(), true),
			}
			nodeIn := []string{"a", "b"}
			feed := map[string]*Tensor{"a": tt.a, "b": tt.b}

			if tt.aZP != nil {
				inInfos = append(inInfos, makeONNX12ValueInfo("azp", dynamicQuantONNXDType(tt.aZP.DataType()), tt.aZP.Shape(), true))
				nodeIn = append(nodeIn, "azp")
				feed["azp"] = tt.aZP
			} else if tt.emptyAZP {
				nodeIn = append(nodeIn, "")
			}

			if tt.bZP != nil {
				inInfos = append(inInfos, makeONNX12ValueInfo("bzp", dynamicQuantONNXDType(tt.bZP.DataType()), tt.bZP.Shape(), true))
				nodeIn = append(nodeIn, "bzp")
				feed["bzp"] = tt.bZP
			}

			wire := buildDynamicQuantGraphModel(
				tt.opset,
				inInfos,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, tt.wantShape, true)},
				nil,
				[]*onnxpb.NodeProto{{
					Name:   proto.String("mmi"),
					OpType: proto.String("MatMulInteger"),
					Input:  nodeIn,
					Output: []string{"y"},
				}},
			)

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outs, err := sess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			assertInt32s(t, outs[0].Tensor, tt.wantShape, tt.want)
		})
	}
}

func Test_ConvInteger(t *testing.T) {
	type testcase struct {
		name      string
		opset     int64
		x         *Tensor
		w         *Tensor
		xZP       *Tensor
		wZP       *Tensor
		emptyXZP  bool
		attrs     []*onnxpb.AttributeProto
		wantShape []int64
		want      []int32
	}

	tests := []testcase{
		{
			name:  "conv2d_uint8_x_int8_pads_strides",
			opset: 11,
			x: uint8TensorFixture(t, []int64{1, 1, 3, 3}, []uint8{
				2, 3, 4,
				5, 6, 7,
				8, 9, 10,
			}),
			w: int8TensorFixture(t, []int64{1, 1, 2, 2}, []int8{
				1, 2,
				3, 4,
			}),
			xZP: uint8TensorFixture(t, nil, []uint8{1}),
			wZP: int8TensorFixture(t, nil, []int8{1}),
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 0, 0}},
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
			},
			wantShape: []int64{1, 1, 2, 2},
			want:      []int32{3, 13, 25, 49},
		},
		{
			name:  "conv2d_per_channel_wzp_grouped",
			opset: 13,
			x: uint8TensorFixture(t, []int64{1, 2, 2, 2}, []uint8{
				1, 2, 3, 4,
				5, 6, 7, 8,
			}),
			w:        int8TensorFixture(t, []int64{2, 1, 1, 1}, []int8{2, -1}),
			wZP:      int8TensorFixture(t, []int64{2}, []int8{1, -2}),
			emptyXZP: true,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
			},
			wantShape: []int64{1, 2, 2, 2},
			want:      []int32{1, 2, 3, 4, 5, 6, 7, 8},
		},
		{
			name:  "conv2d_dilation_auto_pad_same_upper",
			opset: 21,
			x: int8TensorFixture(t, []int64{1, 1, 3, 3}, []int8{
				1, 2, 3,
				4, 5, 6,
				7, 8, 9,
			}),
			w: int8TensorFixture(t, []int64{1, 1, 2, 2}, []int8{
				1, 1,
				1, 1,
			}),
			xZP: int8TensorFixture(t, []int64{1}, []int8{1}),
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
				{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("SAME_UPPER")},
			},
			wantShape: []int64{1, 1, 3, 3},
			want: []int32{
				4, 8, 4,
				8, 16, 8,
				4, 8, 4,
			},
		},
		{
			name:  "conv1d_uint8_pads_stride",
			opset: 11,
			x:     uint8TensorFixture(t, []int64{1, 1, 4}, []uint8{1, 2, 3, 4}),
			w:     uint8TensorFixture(t, []int64{1, 1, 2}, []uint8{2, 3}),
			xZP:   uint8TensorFixture(t, nil, []uint8{1}),
			wZP:   uint8TensorFixture(t, nil, []uint8{1}),
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2}},
			},
			wantShape: []int64{1, 1, 3},
			want:      []int32{0, 5, 3},
		},
		{
			name:      "conv2d_empty_batch",
			opset:     11,
			x:         uint8TensorFixture(t, []int64{0, 2, 3, 3}, nil),
			w:         int8TensorFixture(t, []int64{4, 2, 1, 1}, slices.Repeat([]int8{1}, 8)),
			wantShape: []int64{0, 4, 3, 3},
			want:      []int32{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inInfos := []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", dynamicQuantONNXDType(tt.x.DataType()), tt.x.Shape(), true),
				makeONNX12ValueInfo("w", dynamicQuantONNXDType(tt.w.DataType()), tt.w.Shape(), true),
			}
			nodeIn := []string{"x", "w"}
			feed := map[string]*Tensor{"x": tt.x, "w": tt.w}

			if tt.xZP != nil {
				inInfos = append(inInfos, makeONNX12ValueInfo("xzp", dynamicQuantONNXDType(tt.xZP.DataType()), tt.xZP.Shape(), true))
				nodeIn = append(nodeIn, "xzp")
				feed["xzp"] = tt.xZP
			} else if tt.emptyXZP {
				nodeIn = append(nodeIn, "")
			}

			if tt.wZP != nil {
				inInfos = append(inInfos, makeONNX12ValueInfo("wzp", dynamicQuantONNXDType(tt.wZP.DataType()), tt.wZP.Shape(), true))
				nodeIn = append(nodeIn, "wzp")
				feed["wzp"] = tt.wZP
			}

			wire := buildDynamicQuantGraphModel(
				tt.opset,
				inInfos,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, tt.wantShape, true)},
				nil,
				[]*onnxpb.NodeProto{{
					Name:      proto.String("ci"),
					OpType:    proto.String("ConvInteger"),
					Input:     nodeIn,
					Output:    []string{"y"},
					Attribute: tt.attrs,
				}},
			)

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outs, err := sess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			assertInt32s(t, outs[0].Tensor, tt.wantShape, tt.want)
		})
	}
}

func Test_DynamicQuantCall_ValidationAndLimits(t *testing.T) {
	limits := defaultTestLimits(t)
	f32 := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	u8 := extValue{uint8s: newOwnedScalarTensor(Uint8, []int64{2, 2}, []uint8{1, 2, 3, 4})}
	i8 := extValue{int8s: newOwnedScalarTensor(Int8, []int64{2, 2}, []int8{1, 2, 3, 4})}
	u8Scalar := extValue{uint8s: newOwnedScalarTensor(Uint8, nil, []uint8{1})}
	u8Vec3 := extValue{uint8s: newOwnedScalarTensor(Uint8, []int64{3}, []uint8{1, 2, 3})}
	u8ConvW := extValue{uint8s: newOwnedScalarTensor(Uint8, []int64{2, 2, 1, 1}, []uint8{1, 2, 3, 4})}

	if _, err := newDynamicQuantCall(operators.Step{Operator: "DynamicQuantizeLinear"}, []*tensor.Tensor{f32, f32}, nil, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("DQL arity err = %v, want ErrInvalidModel", err)
	}

	if _, err := newDynamicQuantCall(operators.Step{Operator: "DynamicQuantizeLinear"}, []*tensor.Tensor{nil}, []extValue{u8}, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("DQL non-float32 err = %v, want ErrInvalidModel", err)
	}

	if _, err := newDynamicQuantCall(operators.Step{Operator: "MatMulInteger"}, []*tensor.Tensor{nil, nil}, []extValue{u8, {uint8s: newOwnedScalarTensor(Uint8, []int64{3, 2}, make([]uint8, 6))}}, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("MatMulInteger k mismatch = %v, want ErrInvalidModel", err)
	}

	if _, err := newDynamicQuantCall(operators.Step{Operator: "MatMulInteger"}, []*tensor.Tensor{nil, nil, nil}, []extValue{u8, i8, u8Vec3}, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("MatMulInteger azp length mismatch = %v, want ErrInvalidModel", err)
	}

	if _, err := newDynamicQuantCall(operators.Step{Operator: "ConvInteger"}, []*tensor.Tensor{nil, nil, nil}, []extValue{u8, u8ConvW, u8Vec3}, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("ConvInteger xzp nonscalar = %v, want ErrInvalidModel", err)
	}

	if _, err := newDynamicQuantCall(operators.Step{Operator: "ConvInteger"}, []*tensor.Tensor{nil, nil, nil, nil}, []extValue{u8, u8ConvW, u8Scalar, u8Vec3}, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("ConvInteger wzp len mismatch = %v, want ErrInvalidModel", err)
	}

	lowRank := limits
	lowRank.MaxRank = 1
	if _, err := newDynamicQuantCall(operators.Step{Operator: "DynamicQuantizeLinear"}, []*tensor.Tensor{f32}, nil, lowRank); !errors.Is(err, ErrLimit) {
		t.Fatalf("DQL rank limit = %v, want ErrLimit", err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	call, err := newDynamicQuantCall(operators.Step{Operator: "DynamicQuantizeLinear"}, []*tensor.Tensor{f32}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, _, err = call.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled run = %v, want context.Canceled", err)
	}
}

func Test_DynamicQuant_EndToEnd_CPUAndMetalParity(t *testing.T) {
	// End-to-end quantized block:
	// x [1, 2, 2, 2] -> DynamicQuantizeLinear -> ConvInteger [2, 2, 1, 1] -> Cast(float32)
	// -> Mul(x_scale * w_scale) -> Relu -> Reshape([1, 8]) -> DynamicQuantizeLinear
	// -> MatMulInteger([8, 3]) -> Cast(float32) -> Mul(y_scale * m_scale) -> Add(bias).
	convW := make([]int8, 4)
	convW[0], convW[1], convW[2], convW[3] = 2, -1, 1, 3
	mmW := make([]int8, 8*3)
	for i := range mmW {
		mmW[i] = int8((i % 5) - 2)
	}

	convWBytes := make([]byte, len(convW))
	for i, v := range convW {
		convWBytes[i] = byte(v)
	}

	mmWBytes := make([]byte, len(mmW))
	for i, v := range mmW {
		mmWBytes[i] = byte(v)
	}

	wire := buildDynamicQuantGraphModel(
		13,
		[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{1, 2, 2, 2}, true)},
		[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", 1, []int64{1, 3}, true)},
		[]*onnxpb.TensorProto{
			{Name: proto.String("conv_w"), DataType: proto.Int32(3), Dims: []int64{2, 2, 1, 1}, RawData: convWBytes},
			{Name: proto.String("conv_w_scale"), DataType: proto.Int32(1), FloatData: []float32{0.5}},
			{Name: proto.String("conv_w_zp"), DataType: proto.Int32(3), Int32Data: []int32{0}},
			{Name: proto.String("flat_shape"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{1, 8}},
			{Name: proto.String("mm_w"), DataType: proto.Int32(3), Dims: []int64{8, 3}, RawData: mmWBytes},
			{Name: proto.String("mm_w_scale"), DataType: proto.Int32(1), FloatData: []float32{0.25}},
			{Name: proto.String("mm_w_zp"), DataType: proto.Int32(3), Int32Data: []int32{0}},
			{Name: proto.String("bias"), DataType: proto.Int32(1), Dims: []int64{1, 3}, FloatData: []float32{0.1, -0.2, 0.3}},
		},
		[]*onnxpb.NodeProto{
			{OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
			{OpType: proto.String("ConvInteger"), Input: []string{"x_q", "conv_w", "x_zp", "conv_w_zp"}, Output: []string{"conv_i32"}},
			{
				OpType:    proto.String("Cast"),
				Input:     []string{"conv_i32"},
				Output:    []string{"conv_f32"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			},
			{OpType: proto.String("Mul"), Input: []string{"x_s", "conv_w_scale"}, Output: []string{"c_scale"}},
			{OpType: proto.String("Mul"), Input: []string{"conv_f32", "c_scale"}, Output: []string{"conv_scaled"}},
			{OpType: proto.String("Relu"), Input: []string{"conv_scaled"}, Output: []string{"act"}},
			{OpType: proto.String("Reshape"), Input: []string{"act", "flat_shape"}, Output: []string{"flat"}},
			{OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"flat"}, Output: []string{"f_q", "f_s", "f_zp"}},
			{OpType: proto.String("MatMulInteger"), Input: []string{"f_q", "mm_w", "f_zp", "mm_w_zp"}, Output: []string{"mm_i32"}},
			{
				OpType:    proto.String("Cast"),
				Input:     []string{"mm_i32"},
				Output:    []string{"mm_f32"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			},
			{OpType: proto.String("Mul"), Input: []string{"f_s", "mm_w_scale"}, Output: []string{"m_scale"}},
			{OpType: proto.String("Mul"), Input: []string{"mm_f32", "m_scale"}, Output: []string{"mm_scaled"}},
			{OpType: proto.String("Add"), Input: []string{"mm_scaled", "bias"}, Output: []string{"out"}},
		},
	)

	raw := modelBytes(t, wire)
	in := floatTensor(t, []int64{1, 2, 2, 2}, []float32{-1.0, 0.5, 2.0, -0.5, 1.5, -2.0, 0.25, 1.0})

	cpuSess := modelSession(t, loadedModel(t, raw, Options{}))
	cpuOut, err := cpuSess.Run(context.Background(), map[string]*Tensor{"x": in}, RunOptions{})
	if err != nil {
		t.Fatalf("CPU Run() err = %v", err)
	}

	cpuVals, err := cpuOut[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	if len(cpuVals) != 3 {
		t.Fatalf("CPU output len = %d, want 3", len(cpuVals))
	}

	if !metalAvailable() {
		return
	}

	gpuSess := modelSession(t, loadedModel(t, raw, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
	gpuOut, err := gpuSess.Run(context.Background(), map[string]*Tensor{"x": in}, RunOptions{})
	if err != nil {
		t.Fatalf("Metal Run() err = %v", err)
	}

	gpuVals, err := gpuOut[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	for i := range cpuVals {
		if math.Abs(float64(cpuVals[i]-gpuVals[i])) > 1e-5 {
			t.Fatalf("CPU vs Metal mismatch at %d: cpu=%v metal=%v", i, cpuVals[i], gpuVals[i])
		}
	}
}
