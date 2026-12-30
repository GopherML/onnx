package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func boolTensorFixture(t *testing.T, shape []int64, values []bool) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewBool(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func assertBools(t *testing.T, value *Tensor, shape []int64, want []bool) {
	t.Helper()
	if value.DataType() != Bool {
		t.Fatalf("dtype = %v, want Bool", value.DataType())
	}

	if !slices.Equal(value.Shape(), shape) {
		t.Fatalf("shape = %v, want %v", value.Shape(), shape)
	}

	got, err := value.BoolValues()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(got, want) {
		t.Fatalf("bools = %v, want %v", got, want)
	}
}

func assertInt64s(t *testing.T, value *Tensor, shape []int64, want []int64) {
	t.Helper()
	if value.DataType() != Int64 {
		t.Fatalf("dtype = %v, want Int64", value.DataType())
	}

	if !slices.Equal(value.Shape(), shape) {
		t.Fatalf("shape = %v, want %v", value.Shape(), shape)
	}

	got, err := value.Int64Values()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(got, want) {
		t.Fatalf("int64s = %v, want %v", got, want)
	}
}

func TestEqualOperator(t *testing.T) {
	for _, opset := range []int64{11, 13, 19} {
		t.Run("opset_"+string(rune('0'+opset/10))+string(rune('0'+opset%10)), func(t *testing.T) {
			tests := []struct {
				name      string
				elemType  int32
				a         *Tensor
				b         *Tensor
				wantShape []int64
				wantBools []bool
			}{
				{
					name:      "float32_nan_and_signed_zero",
					elemType:  1,
					a:         floatTensor(t, []int64{4}, []float32{float32(math.NaN()), math.Float32frombits(0x80000000), 1.5, float32(math.Inf(1))}),
					b:         floatTensor(t, []int64{4}, []float32{float32(math.NaN()), +0.0, 2.0, float32(math.Inf(1))}),
					wantShape: []int64{4},
					wantBools: []bool{false, true, false, true},
				},
				{
					name:      "int64_broadcast_matrix_and_scalar",
					elemType:  7,
					a:         intTensor(t, []int64{2, 3}, []int64{1, 2, 3, 2, 5, 2}),
					b:         intTensor(t, nil, []int64{2}),
					wantShape: []int64{2, 3},
					wantBools: []bool{false, true, false, true, false, true},
				},
				{
					name:      "int64_multidirectional_broadcast",
					elemType:  7,
					a:         intTensor(t, []int64{2, 1}, []int64{10, 20}),
					b:         intTensor(t, []int64{1, 3}, []int64{10, 20, 30}),
					wantShape: []int64{2, 3},
					wantBools: []bool{true, false, false, false, true, false},
				},
				{
					name:      "bool_equal",
					elemType:  9,
					a:         boolTensorFixture(t, []int64{2, 2}, []bool{true, false, true, false}),
					b:         boolTensorFixture(t, []int64{1, 2}, []bool{true, true}),
					wantShape: []int64{2, 2},
					wantBools: []bool{true, false, true, false},
				},
				{
					name:      "scalar_equal",
					elemType:  7,
					a:         intTensor(t, nil, []int64{42}),
					b:         intTensor(t, nil, []int64{42}),
					wantShape: []int64{},
					wantBools: []bool{true},
				},
				{
					name:      "empty_broadcast",
					elemType:  1,
					a:         floatTensor(t, []int64{0, 3}, nil),
					b:         floatTensor(t, []int64{1, 3}, []float32{1, 2, 3}),
					wantShape: []int64{0, 3},
					wantBools: []bool{},
				},
			}

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					wire := makeONNX12Model(
						opset,
						[]*onnxpb.ValueInfoProto{
							makeONNX12ValueInfo("a", tt.elemType, nil, false),
							makeONNX12ValueInfo("b", tt.elemType, nil, false),
						},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("c", 9, nil, false)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("eq"), OpType: proto.String("Equal"), Input: []string{"a", "b"}, Output: []string{"c"}}},
					)
					wire.Graph.Input[0].Type.GetTensorType().Shape = &onnxpb.TensorShapeProto{}
					wire.Graph.Input[1].Type.GetTensorType().Shape = &onnxpb.TensorShapeProto{}
					// Use explicit dynamic dimensions matching input ranks so compiler accepts any rank.
					setDynamicRank(wire.Graph.Input[0], len(tt.a.Shape()))
					setDynamicRank(wire.Graph.Input[1], len(tt.b.Shape()))

					sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
					out, err := sess.Run(context.Background(), map[string]*Tensor{"a": tt.a, "b": tt.b}, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					assertBools(t, out[0].Tensor, tt.wantShape, tt.wantBools)
				})
			}
		})
	}

	t.Run("constant_folding", func(t *testing.T) {
		wire := makeONNX12Model(
			14,
			nil,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("c", 9, []int64{3}, true)},
			[]*onnxpb.TensorProto{
				{Name: proto.String("a"), DataType: proto.Int32(7), Dims: []int64{3}, Int64Data: []int64{1, 2, 3}},
				{Name: proto.String("b"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{2}},
			},
			[]*onnxpb.NodeProto{{Name: proto.String("eq"), OpType: proto.String("Equal"), Input: []string{"a", "b"}, Output: []string{"c"}}},
		)
		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 1 || model.plan.steps[0].Operator != "Constant" {
			t.Fatalf("Equal not constant-folded: %+v", model.plan.steps)
		}

		sess := modelSession(t, model)
		out, err := sess.Run(context.Background(), nil, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertBools(t, out[0].Tensor, []int64{3}, []bool{false, true, false})
	})

	t.Run("static_and_runtime_errors", func(t *testing.T) {
		mismatchWire := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 1, []int64{2}, true),
				makeONNX12ValueInfo("b", 7, []int64{2}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("c", 9, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("eq"), OpType: proto.String("Equal"), Input: []string{"a", "b"}, Output: []string{"c"}}},
		)
		if _, err := LoadBytes(context.Background(), modelBytes(t, mismatchWire), Options{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Equal type mismatch = %v, want ErrInvalidModel", err)
		}

		dynWire := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 7, nil, false),
				makeONNX12ValueInfo("b", 7, nil, false),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("c", 9, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("eq"), OpType: proto.String("Equal"), Input: []string{"a", "b"}, Output: []string{"c"}}},
		)
		setDynamicRank(dynWire.Graph.Input[0], 1)
		setDynamicRank(dynWire.Graph.Input[1], 1)
		sess := modelSession(t, loadedModel(t, modelBytes(t, dynWire), Options{}))
		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"a": intTensor(t, []int64{2}, []int64{1, 2}),
			"b": intTensor(t, []int64{3}, []int64{1, 2, 3}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Equal incompatible broadcast = %v, want ErrInvalidModel", err)
		}
	})
}

func setDynamicRank(info *onnxpb.ValueInfoProto, rank int) {
	dims := make([]*onnxpb.TensorShapeProto_Dimension, rank)
	for i := range dims {
		dims[i] = &onnxpb.TensorShapeProto_Dimension{}
	}

	info.Type.GetTensorType().Shape = &onnxpb.TensorShapeProto{Dim: dims}
}

func TestEqualInt32AndFloat16(t *testing.T) {
	runEqual := func(elemType int32, a, b *Tensor, wantShape []int64, wantVals []bool) {
		t.Helper()
		wire := makeONNX12Model(
			19,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", elemType, nil, false),
				makeONNX12ValueInfo("b", elemType, nil, false),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("eq"), OpType: proto.String("Equal"), Input: []string{"a", "b"}, Output: []string{"y"}}},
		)
		setDynamicRank(wire.Graph.Input[0], a.Rank())
		setDynamicRank(wire.Graph.Input[1], b.Rank())
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{"a": a, "b": b}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertBools(t, out[0].Tensor, wantShape, wantVals)
	}

	runEqual(
		6,
		int32TensorFixture(t, []int64{2, 2}, []int32{1, -2, 3, 4}),
		int32TensorFixture(t, []int64{1, 2}, []int32{1, 4}),
		[]int64{2, 2},
		[]bool{true, false, false, true},
	)

	// IEEE-754 float16: -0.0 == +0.0 is true; NaN == NaN is false.
	runEqual(
		10,
		float16TensorFixture(t, []int64{4}, []uint16{0x0000, 0x3C00, 0x7E00, 0x7C00}),
		float16TensorFixture(t, []int64{4}, []uint16{0x8000, 0x3C00, 0x7E00, 0xFC00}),
		[]int64{4},
		[]bool{true, true, false, false},
	)
}
