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

func naiveConvIntegerRef(
	x []int32, xShape []int64, xZP int32,
	w []int32, wShape []int64, wZP []int32,
	groups int, pads [4]int, strides [2]int, dilations [2]int,
) (outShape []int64, out []int32) {
	nBatch := int(xShape[0])
	inC := int(xShape[1])
	inH := int(xShape[2])
	inW := int(xShape[3])
	outC := int(wShape[0])
	cPerGroup := int(wShape[1])
	kH := int(wShape[2])
	kW := int(wShape[3])
	outPerGroup := outC / groups
	effKH := (kH-1)*dilations[0] + 1
	effKW := (kW-1)*dilations[1] + 1
	outH := (inH+pads[0]+pads[2]-effKH)/strides[0] + 1
	outW := (inW+pads[1]+pads[3]-effKW)/strides[1] + 1
	outShape = []int64{int64(nBatch), int64(outC), int64(outH), int64(outW)}
	out = make([]int32, nBatch*outC*outH*outW)
	for n := 0; n < nBatch; n++ {
		for m := 0; m < outC; m++ {
			g := m / outPerGroup
			wz := int32(0)
			if len(wZP) == 1 {
				wz = wZP[0]
			} else if len(wZP) > 1 {
				wz = wZP[m]
			}

			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					var acc int32
					for ic := 0; ic < cPerGroup; ic++ {
						c := g*cPerGroup + ic
						for kh := 0; kh < kH; kh++ {
							ih := oh*strides[0] + kh*dilations[0] - pads[0]
							if ih < 0 || ih >= inH {
								continue
							}

							for kw := 0; kw < kW; kw++ {
								iw := ow*strides[1] + kw*dilations[1] - pads[1]
								if iw < 0 || iw >= inW {
									continue
								}

								xv := x[((n*inC+c)*inH+ih)*inW+iw] - xZP
								wv := w[((m*cPerGroup+ic)*kH+kh)*kW+kw] - wz
								acc += xv * wv
							}
						}
					}

					out[((n*outC+m)*outH+oh)*outW+ow] = acc
				}
			}
		}
	}

	return outShape, out
}

func Test_ConvInteger_FastPathsAndParity(t *testing.T) {
	type testcase struct {
		name      string
		xShape    []int64
		wShape    []int64
		xSigned   bool
		wSigned   bool
		xZP       int32
		wZP       []int32
		groups    int
		pads      [4]int
		strides   [2]int
		dilations [2]int
		constW    bool
	}

	tests := []testcase{
		{
			name:      "1x1_pointwise_uint8_x_int8_const",
			xShape:    []int64{1, 13, 7, 5},
			wShape:    []int64{11, 13, 1, 1},
			wSigned:   true,
			xZP:       121,
			wZP:       []int32{-3, 0, 5, -1, 2, 4, -7, 1, 0, 3, -2},
			groups:    1,
			pads:      [4]int{0, 0, 0, 0},
			strides:   [2]int{1, 1},
			dilations: [2]int{1, 1},
			constW:    true,
		},
		{
			name:      "3x3_asymmetric_pad_nonzero_xzp_int8",
			xShape:    []int64{2, 5, 6, 7},
			wShape:    []int64{9, 5, 3, 3},
			xSigned:   true,
			wSigned:   true,
			xZP:       -37,
			wZP:       []int32{12},
			groups:    1,
			pads:      [4]int{1, 2, 0, 1},
			strides:   [2]int{1, 2},
			dilations: [2]int{1, 1},
			constW:    true,
		},
		{
			name:      "3x3_grouped_per_channel_wzp_dynamic",
			xShape:    []int64{1, 6, 5, 5},
			wShape:    []int64{10, 3, 3, 3},
			xZP:       99,
			wZP:       []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
			groups:    2,
			pads:      [4]int{1, 1, 1, 1},
			strides:   [2]int{1, 1},
			dilations: [2]int{1, 1},
			constW:    false,
		},
		{
			name:      "3x3_dilated_padded_nonzero_xzp",
			xShape:    []int64{1, 3, 8, 9},
			wShape:    []int64{7, 3, 3, 3},
			wSigned:   true,
			xZP:       140,
			wZP:       []int32{-4, 2, 0, 7, -1, 3, 5},
			groups:    1,
			pads:      [4]int{2, 2, 2, 2},
			strides:   [2]int{1, 1},
			dilations: [2]int{2, 2},
			constW:    true,
		},
		{
			name:      "large_parallel_nChunks_gte_8",
			xShape:    []int64{1, 12, 24, 24},
			wShape:    []int64{16, 12, 3, 3},
			xZP:       128,
			wZP:       []int32{120},
			groups:    1,
			pads:      [4]int{1, 1, 1, 1},
			strides:   [2]int{1, 1},
			dilations: [2]int{1, 1},
			constW:    true,
		},
		{
			name:      "large_parallel_mBlocks_nChunks_lt_8",
			xShape:    []int64{1, 32, 7, 7},
			wShape:    []int64{130, 32, 3, 3},
			xZP:       77,
			wZP:       []int32{64},
			groups:    1,
			pads:      [4]int{1, 1, 1, 1},
			strides:   [2]int{1, 1},
			dilations: [2]int{1, 1},
			constW:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			xElems := int(tt.xShape[0] * tt.xShape[1] * tt.xShape[2] * tt.xShape[3])
			wElems := int(tt.wShape[0] * tt.wShape[1] * tt.wShape[2] * tt.wShape[3])
			xRef := make([]int32, xElems)
			wRef := make([]int32, wElems)

			var (
				xTensor *Tensor
				wTensor *Tensor
				xProto  *onnxpb.TensorProto
				wProto  *onnxpb.TensorProto
			)

			if tt.xSigned {
				vals := make([]int8, xElems)
				for i := range vals {
					vals[i] = int8(((i * 37) % 201) - 100)
					xRef[i] = int32(vals[i])
				}

				xTensor = int8TensorFixture(t, tt.xShape, vals)
			} else {
				vals := make([]uint8, xElems)
				for i := range vals {
					vals[i] = uint8((i * 41) % 251)
					xRef[i] = int32(vals[i])
				}

				xTensor = uint8TensorFixture(t, tt.xShape, vals)
			}

			if tt.wSigned {
				vals := make([]int8, wElems)
				raw := make([]byte, wElems)
				for i := range vals {
					vals[i] = int8(((i * 19) % 127) - 63)
					wRef[i] = int32(vals[i])
					raw[i] = byte(vals[i])
				}

				wTensor = int8TensorFixture(t, tt.wShape, vals)
				wProto = &onnxpb.TensorProto{Name: proto.String("w"), DataType: proto.Int32(3), Dims: tt.wShape, RawData: raw}
			} else {
				vals := make([]uint8, wElems)
				for i := range vals {
					vals[i] = uint8((i * 29) % 251)
					wRef[i] = int32(vals[i])
				}

				wTensor = uint8TensorFixture(t, tt.wShape, vals)
				wProto = &onnxpb.TensorProto{Name: proto.String("w"), DataType: proto.Int32(2), Dims: tt.wShape, RawData: vals}
			}

			wantShape, want := naiveConvIntegerRef(
				xRef, tt.xShape, tt.xZP,
				wRef, tt.wShape, tt.wZP,
				tt.groups, tt.pads, tt.strides, tt.dilations,
			)

			xDType := dynamicQuantONNXDType(xTensor.DataType())
			wDType := dynamicQuantONNXDType(wTensor.DataType())
			inInfos := []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", xDType, tt.xShape, true),
				makeONNX12ValueInfo("xzp", xDType, nil, true),
			}
			feed := map[string]*Tensor{"x": xTensor}
			if tt.xSigned {
				feed["xzp"] = int8TensorFixture(t, nil, []int8{int8(tt.xZP)})
			} else {
				feed["xzp"] = uint8TensorFixture(t, nil, []uint8{uint8(tt.xZP)})
			}

			var inits []*onnxpb.TensorProto
			if tt.constW {
				wzpShape := []int64{int64(len(tt.wZP))}
				if len(tt.wZP) == 1 {
					wzpShape = nil
				}

				wzpRaw := make([]byte, len(tt.wZP))
				for i, v := range tt.wZP {
					wzpRaw[i] = byte(v)
				}

				inits = []*onnxpb.TensorProto{
					wProto,
					{Name: proto.String("wzp"), DataType: proto.Int32(wDType), Dims: wzpShape, RawData: wzpRaw},
				}
			} else {
				wzpShape := []int64{int64(len(tt.wZP))}
				inInfos = append(inInfos,
					makeONNX12ValueInfo("w", wDType, tt.wShape, true),
					makeONNX12ValueInfo("wzp", wDType, wzpShape, true),
				)
				feed["w"] = wTensor
				if tt.wSigned {
					vals := make([]int8, len(tt.wZP))
					for i, v := range tt.wZP {
						vals[i] = int8(v)
					}

					feed["wzp"] = int8TensorFixture(t, wzpShape, vals)
				} else {
					vals := make([]uint8, len(tt.wZP))
					for i, v := range tt.wZP {
						vals[i] = uint8(v)
					}

					feed["wzp"] = uint8TensorFixture(t, wzpShape, vals)
				}
			}

			_ = xProto
			wire := buildDynamicQuantGraphModel(
				13,
				inInfos,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, wantShape, true)},
				inits,
				[]*onnxpb.NodeProto{{
					Name:   proto.String("ci"),
					OpType: proto.String("ConvInteger"),
					Input:  []string{"x", "w", "xzp", "wzp"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(tt.groups))},
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{int64(tt.pads[0]), int64(tt.pads[1]), int64(tt.pads[2]), int64(tt.pads[3])}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{int64(tt.strides[0]), int64(tt.strides[1])}},
						{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{int64(tt.dilations[0]), int64(tt.dilations[1])}},
					},
				}},
			)

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outs, err := sess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			assertInt32s(t, outs[0].Tensor, wantShape, want)
		})
	}
}

func Test_MatMulInteger_FastPathsAndBatchedBroadcast(t *testing.T) {
	type testcase struct {
		name    string
		aBatch  []int64
		m       int
		k       int
		n       int
		aSigned bool
		bSigned bool
		aZP     int32
		bZP     []int32
		constB  bool
	}

	tests := []testcase{
		{
			name:    "const_m1_1x259x131_uint8_x_int8",
			m:       1,
			k:       259,
			n:       131,
			bSigned: true,
			aZP:     120,
			bZP:     []int32{-4},
			constB:  true,
		},
		{
			name:    "const_m3_odd_dims_int8_x_uint8",
			m:       3,
			k:       37,
			n:       19,
			aSigned: true,
			aZP:     -11,
			bZP:     []int32{101},
			constB:  true,
		},
		{
			name:    "const_batched_broadcast_a3d_b2d",
			aBatch:  []int64{2},
			m:       5,
			k:       33,
			n:       29,
			bSigned: true,
			aZP:     77,
			bZP:     []int32{3},
			constB:  true,
		},
		{
			name:    "const_large_parallel_m20_k300_n800",
			m:       20,
			k:       300,
			n:       800,
			bSigned: true,
			aZP:     128,
			bZP:     []int32{-2},
			constB:  true,
		},
		{
			name:    "dynamic_large_m9_k65_n45",
			m:       9,
			k:       65,
			n:       45,
			aSigned: true,
			bSigned: true,
			aZP:     -5,
			bZP:     []int32{7},
			constB:  false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			batchCount := 1
			for _, d := range tt.aBatch {
				batchCount *= int(d)
			}

			aShape := append(slices.Clone(tt.aBatch), int64(tt.m), int64(tt.k))
			bShape := []int64{int64(tt.k), int64(tt.n)}
			outShape := append(slices.Clone(tt.aBatch), int64(tt.m), int64(tt.n))

			aRef := make([]int32, batchCount*tt.m*tt.k)
			bRef := make([]int32, tt.k*tt.n)
			var (
				aTensor *Tensor
				bTensor *Tensor
				bProto  *onnxpb.TensorProto
			)

			if tt.aSigned {
				vals := make([]int8, len(aRef))
				for i := range vals {
					vals[i] = int8(((i * 17) % 127) - 63)
					aRef[i] = int32(vals[i])
				}

				aTensor = int8TensorFixture(t, aShape, vals)
			} else {
				vals := make([]uint8, len(aRef))
				for i := range vals {
					vals[i] = uint8((i * 23) % 251)
					aRef[i] = int32(vals[i])
				}

				aTensor = uint8TensorFixture(t, aShape, vals)
			}

			if tt.bSigned {
				vals := make([]int8, len(bRef))
				raw := make([]byte, len(bRef))
				for i := range vals {
					vals[i] = int8(((i * 31) % 127) - 63)
					bRef[i] = int32(vals[i])
					raw[i] = byte(vals[i])
				}

				bTensor = int8TensorFixture(t, bShape, vals)
				bProto = &onnxpb.TensorProto{Name: proto.String("b"), DataType: proto.Int32(3), Dims: bShape, RawData: raw}
			} else {
				vals := make([]uint8, len(bRef))
				for i := range vals {
					vals[i] = uint8((i * 19) % 251)
					bRef[i] = int32(vals[i])
				}

				bTensor = uint8TensorFixture(t, bShape, vals)
				bProto = &onnxpb.TensorProto{Name: proto.String("b"), DataType: proto.Int32(2), Dims: bShape, RawData: vals}
			}

			want := make([]int32, batchCount*tt.m*tt.n)
			bz := tt.bZP[0]
			for b := 0; b < batchCount; b++ {
				for i := 0; i < tt.m; i++ {
					for j := 0; j < tt.n; j++ {
						var acc int32
						for kk := 0; kk < tt.k; kk++ {
							acc += (aRef[(b*tt.m+i)*tt.k+kk] - tt.aZP) * (bRef[kk*tt.n+j] - bz)
						}

						want[(b*tt.m+i)*tt.n+j] = acc
					}
				}
			}

			aDType := dynamicQuantONNXDType(aTensor.DataType())
			bDType := dynamicQuantONNXDType(bTensor.DataType())
			inInfos := []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", aDType, aShape, true),
				makeONNX12ValueInfo("azp", aDType, nil, true),
			}
			feed := map[string]*Tensor{"a": aTensor}
			if tt.aSigned {
				feed["azp"] = int8TensorFixture(t, nil, []int8{int8(tt.aZP)})
			} else {
				feed["azp"] = uint8TensorFixture(t, nil, []uint8{uint8(tt.aZP)})
			}

			var inits []*onnxpb.TensorProto
			if tt.constB {
				bzpRaw := []byte{byte(bz)}
				inits = []*onnxpb.TensorProto{
					bProto,
					{Name: proto.String("bzp"), DataType: proto.Int32(bDType), RawData: bzpRaw},
				}
			} else {
				inInfos = append(inInfos,
					makeONNX12ValueInfo("b", bDType, bShape, true),
					makeONNX12ValueInfo("bzp", bDType, nil, true),
				)
				feed["b"] = bTensor
				if tt.bSigned {
					feed["bzp"] = int8TensorFixture(t, nil, []int8{int8(bz)})
				} else {
					feed["bzp"] = uint8TensorFixture(t, nil, []uint8{uint8(bz)})
				}
			}

			wire := buildDynamicQuantGraphModel(
				13,
				inInfos,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, outShape, true)},
				inits,
				[]*onnxpb.NodeProto{{
					Name:   proto.String("mm"),
					OpType: proto.String("MatMulInteger"),
					Input:  []string{"a", "b", "azp", "bzp"},
					Output: []string{"y"},
				}},
			)

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outs, err := sess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			assertInt32s(t, outs[0].Tensor, outShape, want)
		})
	}
}

func Test_DynamicQuantizeLinear_ParallelAndEdgeCases(t *testing.T) {
	// Test >131072 elements with non-multiple-of-8 tail, constant positive, and NaN/Inf clamping.
	n := 131083
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = float32((i%511)-255) * 0.25
	}

	vals[0] = float32(math.NaN())
	vals[17] = -1000.0
	vals[n-1] = 1000.0

	wire := buildDynamicQuantGraphModel(
		13,
		[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{int64(n)}, true)},
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("y", 2, []int64{int64(n)}, true),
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
		"x": floatTensor(t, []int64{int64(n)}, vals),
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run() err = %v", err)
	}

	minX, maxX := 0.0, 0.0
	for _, v := range vals {
		fv := float64(v)
		if fv < minX {
			minX = fv
		}

		if fv > maxX {
			maxX = fv
		}
	}

	wantScale := float32((maxX - minX) / 255.0)
	wantZP := saturateUint8(math.RoundToEven(-minX / float64(wantScale)))
	wantY := make([]uint8, n)
	for i, v := range vals {
		wantY[i] = saturateUint8(math.RoundToEven(float64(v/wantScale)) + float64(wantZP))
	}

	assertUint8s(t, outs[0].Tensor, []int64{int64(n)}, wantY)
	gotScale, err := outs[1].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	if len(gotScale) != 1 || gotScale[0] != wantScale {
		t.Fatalf("y_scale = %v, want %v", gotScale, wantScale)
	}

	assertUint8s(t, outs[2].Tensor, nil, []uint8{wantZP})
}

func Test_QuantGEMMKernels_DirectParity(t *testing.T) {
	for _, kc := range []int{1, 2, 3, 4, 5, 7, 8, 17} {
		a := make([]int16, kc*4)
		b0 := make([]int16, kc*4)
		b1 := make([]int16, kc*4)
		for i := range a {
			a[i] = int16(((i * 13) % 511) - 255)
			b0[i] = int16(((i * 17) % 511) - 255)
			b1[i] = int16(((i * 23) % 511) - 255)
		}

		for _, addToC := range []bool{false, true} {
			got4 := make([]int32, 4*8)
			want4 := make([]int32, 4*8)
			if addToC {
				for i := range got4 {
					got4[i] = int32(i*3 - 10)
					want4[i] = got4[i]
				}
			}

			for r := 0; r < 4; r++ {
				for c := 0; c < 4; c++ {
					var s0, s1 int32
					for k := 0; k < kc; k++ {
						av := int32(a[k*4+r])
						s0 += av * int32(b0[k*4+c])
						s1 += av * int32(b1[k*4+c])
					}

					want4[r*8+c] += s0
					want4[r*8+c+4] += s1
				}
			}

			gemmMicro4x4Full(a, b0, kc, got4, 8, addToC)
			gemmMicro4x4Full(a, b1, kc, got4[4:], 8, addToC)
			if !slices.Equal(got4, want4) {
				t.Fatalf("gemmMicro4x4Full kc=%d addToC=%v mismatch: got %v want %v", kc, addToC, got4, want4)
			}

			got8 := make([]int32, 4*8)
			if addToC {
				for i := range got8 {
					got8[i] = int32(i*3 - 10)
				}
			}

			gemmMicro4x8Full(a, b0, b1, kc, got8, 8, addToC)
			if !slices.Equal(got8, want4) {
				t.Fatalf("gemmMicro4x8Full kc=%d addToC=%v mismatch: got %v want %v", kc, addToC, got8, want4)
			}
		}

		aRow := make([]int16, kc)
		for i := range aRow {
			aRow[i] = int16(((i * 29) % 511) - 255)
		}

		for nCount := 1; nCount <= 4; nCount++ {
			got1 := make([]int32, 4)
			want1 := make([]int32, 4)
			for c := 0; c < nCount; c++ {
				var s int32
				for k := 0; k < kc; k++ {
					s += int32(aRow[k]) * int32(b0[k*4+c])
				}

				want1[c] = s
			}

			gemmMicro1x4(aRow, b0, kc, got1, nCount)
			if !slices.Equal(got1[:nCount], want1[:nCount]) {
				t.Fatalf("gemmMicro1x4 kc=%d nCount=%d mismatch: got %v want %v", kc, nCount, got1[:nCount], want1[:nCount])
			}
		}
	}
}
