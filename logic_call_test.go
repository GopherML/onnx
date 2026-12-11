package onnx

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestComparisonOps(t *testing.T) {
	type testcase struct {
		name      string
		op        string
		opset     int64
		a         *Tensor
		b         *Tensor
		wantShape []int64
		wantVals  []bool
	}

	nan32 := float32(math.NaN())
	negZero := float32(math.Copysign(0, -1))
	posZero := float32(0)

	tests := []testcase{
		{
			name:      "less_float32_broadcast_nan_negzero",
			op:        "Less",
			opset:     11,
			a:         floatTensor(t, []int64{2, 3}, []float32{1, nan32, negZero, -5, float32(math.Inf(-1)), 3}),
			b:         floatTensor(t, []int64{1, 3}, []float32{2, 1, posZero}),
			wantShape: []int64{2, 3},
			wantVals:  []bool{true, false, false, true, true, false},
		},
		{
			name:      "less_int64_scalar_and_extreme",
			op:        "Less",
			opset:     21,
			a:         intTensor(t, []int64{3}, []int64{math.MinInt64, 5, math.MaxInt64}),
			b:         intTensor(t, nil, []int64{0}),
			wantShape: []int64{3},
			wantVals:  []bool{true, false, false},
		},
		{
			name:      "less_or_equal_float32_nan",
			op:        "LessOrEqual",
			opset:     12,
			a:         floatTensor(t, []int64{4}, []float32{1, 2, nan32, negZero}),
			b:         floatTensor(t, []int64{4}, []float32{1, 1, nan32, posZero}),
			wantShape: []int64{4},
			wantVals:  []bool{true, false, false, true},
		},
		{
			name:      "less_or_equal_int64_2d_broadcast",
			op:        "LessOrEqual",
			opset:     21,
			a:         intTensor(t, []int64{2, 1}, []int64{10, 20}),
			b:         intTensor(t, []int64{1, 2}, []int64{10, 15}),
			wantShape: []int64{2, 2},
			wantVals:  []bool{true, true, false, false},
		},
		{
			name:      "greater_float32_nan",
			op:        "Greater",
			opset:     13,
			a:         floatTensor(t, []int64{4}, []float32{3, 1, nan32, float32(math.Inf(1))}),
			b:         floatTensor(t, []int64{4}, []float32{2, nan32, 0, 100}),
			wantShape: []int64{4},
			wantVals:  []bool{true, false, false, true},
		},
		{
			name:      "greater_int64_empty",
			op:        "Greater",
			opset:     21,
			a:         intTensor(t, []int64{0, 2}, nil),
			b:         intTensor(t, []int64{1, 2}, []int64{1, 2}),
			wantShape: []int64{0, 2},
			wantVals:  []bool{},
		},
		{
			name:      "greater_or_equal_float32_nan_negzero",
			op:        "GreaterOrEqual",
			opset:     16,
			a:         floatTensor(t, []int64{4}, []float32{2, 2, nan32, negZero}),
			b:         floatTensor(t, []int64{4}, []float32{3, 2, 1, posZero}),
			wantShape: []int64{4},
			wantVals:  []bool{false, true, false, true},
		},
		{
			name:      "greater_or_equal_int64_scalar",
			op:        "GreaterOrEqual",
			opset:     21,
			a:         intTensor(t, nil, []int64{7}),
			b:         intTensor(t, nil, []int64{7}),
			wantShape: []int64{},
			wantVals:  []bool{true},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dt := int32(onnxpb.TensorProto_FLOAT)
			if tt.a.DataType() == Int64 {
				dt = int32(onnxpb.TensorProto_INT64)
			}

			wire := makeONNX12Model(
				tt.opset,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("a", dt, nil, false),
					makeONNX12ValueInfo("b", dt, nil, false),
				},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_BOOL), nil, false)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("cmp"), OpType: proto.String(tt.op), Input: []string{"a", "b"}, Output: []string{"y"}}},
			)
			setDynamicRank(wire.Graph.Input[0], tt.a.Rank())
			setDynamicRank(wire.Graph.Input[1], tt.b.Rank())

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			out, err := sess.Run(context.Background(), map[string]*Tensor{"a": tt.a, "b": tt.b}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			assertBools(t, out[0].Tensor, tt.wantShape, tt.wantVals)
		})
	}

	t.Run("rejections", func(t *testing.T) {
		for _, op := range []string{"LessOrEqual", "GreaterOrEqual"} {
			wire := makeONNX12Model(
				11,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("a", 1, []int64{2}, true),
					makeONNX12ValueInfo("b", 1, []int64{2}, true),
				},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, []int64{2}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("cmp"), OpType: proto.String(op), Input: []string{"a", "b"}, Output: []string{"y"}}},
			)
			if model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
				t.Fatalf("%s opset 11 = %v, %v; want ErrUnsupported", op, model, err)
			}
		}

		for _, op := range []string{"Less", "LessOrEqual", "Greater", "GreaterOrEqual"} {
			wire := makeONNX12Model(
				16,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("a", 9, []int64{2}, true),
					makeONNX12ValueInfo("b", 9, []int64{2}, true),
				},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, []int64{2}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("cmp"), OpType: proto.String(op), Input: []string{"a", "b"}, Output: []string{"y"}}},
			)
			if model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
				t.Fatalf("%s bool input = %v, %v; want ErrUnsupported", op, model, err)
			}
		}

		wireMismatch := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 1, []int64{2}, true),
				makeONNX12ValueInfo("b", 7, []int64{2}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("cmp"), OpType: proto.String("Less"), Input: []string{"a", "b"}, Output: []string{"y"}}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wireMismatch), Options{}); model != nil || !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Less mismatched dtypes = %v, %v; want ErrInvalidModel", model, err)
		}
	})
}

func TestBooleanLogicOps(t *testing.T) {
	t.Run("not", func(t *testing.T) {
		tests := []struct {
			name      string
			opset     int64
			x         *Tensor
			wantShape []int64
			wantVals  []bool
		}{
			{"vector", 11, boolTensorFixture(t, []int64{4}, []bool{true, false, true, false}), []int64{4}, []bool{false, true, false, true}},
			{"scalar", 21, boolTensorFixture(t, nil, []bool{true}), []int64{}, []bool{false}},
			{"empty", 17, boolTensorFixture(t, []int64{0, 3}, nil), []int64{0, 3}, []bool{}},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := makeONNX12Model(
					tt.opset,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 9, nil, false)},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, nil, false)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("not"), OpType: proto.String("Not"), Input: []string{"x"}, Output: []string{"y"}}},
				)
				setDynamicRank(wire.Graph.Input[0], tt.x.Rank())
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{"x": tt.x}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				assertBools(t, out[0].Tensor, tt.wantShape, tt.wantVals)
			})
		}
	})

	t.Run("and_or", func(t *testing.T) {
		tests := []struct {
			name      string
			op        string
			opset     int64
			a         *Tensor
			b         *Tensor
			wantShape []int64
			wantVals  []bool
		}{
			{
				name:      "and_matching",
				op:        "And",
				opset:     11,
				a:         boolTensorFixture(t, []int64{4}, []bool{true, true, false, false}),
				b:         boolTensorFixture(t, []int64{4}, []bool{true, false, true, false}),
				wantShape: []int64{4},
				wantVals:  []bool{true, false, false, false},
			},
			{
				name:      "and_broadcast",
				op:        "And",
				opset:     21,
				a:         boolTensorFixture(t, []int64{2, 1}, []bool{true, false}),
				b:         boolTensorFixture(t, []int64{1, 3}, []bool{true, false, true}),
				wantShape: []int64{2, 3},
				wantVals:  []bool{true, false, true, false, false, false},
			},
			{
				name:      "or_matching",
				op:        "Or",
				opset:     13,
				a:         boolTensorFixture(t, []int64{4}, []bool{true, true, false, false}),
				b:         boolTensorFixture(t, []int64{4}, []bool{true, false, true, false}),
				wantShape: []int64{4},
				wantVals:  []bool{true, true, true, false},
			},
			{
				name:      "or_scalar_empty",
				op:        "Or",
				opset:     21,
				a:         boolTensorFixture(t, nil, []bool{true}),
				b:         boolTensorFixture(t, []int64{2, 0}, nil),
				wantShape: []int64{2, 0},
				wantVals:  []bool{},
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := makeONNX12Model(
					tt.opset,
					[]*onnxpb.ValueInfoProto{
						makeONNX12ValueInfo("a", 9, nil, false),
						makeONNX12ValueInfo("b", 9, nil, false),
					},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, nil, false)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("logic"), OpType: proto.String(tt.op), Input: []string{"a", "b"}, Output: []string{"y"}}},
				)
				setDynamicRank(wire.Graph.Input[0], tt.a.Rank())
				setDynamicRank(wire.Graph.Input[1], tt.b.Rank())
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{"a": tt.a, "b": tt.b}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				assertBools(t, out[0].Tensor, tt.wantShape, tt.wantVals)
			})
		}
	})

	t.Run("reject_non_bool", func(t *testing.T) {
		for _, op := range []string{"Not", "And", "Or"} {
			ins := []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("a", 1, []int64{2}, true)}
			inNames := []string{"a"}
			if op != "Not" {
				ins = append(ins, makeONNX12ValueInfo("b", 1, []int64{2}, true))
				inNames = append(inNames, "b")
			}

			wire := makeONNX12Model(
				14,
				ins,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, []int64{2}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("logic"), OpType: proto.String(op), Input: inNames, Output: []string{"y"}}},
			)
			if model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
				t.Fatalf("%s float32 input = %v, %v; want ErrUnsupported", op, model, err)
			}
		}
	})
}

func TestComparisonInt32(t *testing.T) {
	tests := []struct {
		op   string
		want []bool
	}{
		{"Less", []bool{true, false, false}},
		{"LessOrEqual", []bool{true, true, false}},
		{"Greater", []bool{false, false, true}},
		{"GreaterOrEqual", []bool{false, true, true}},
	}

	a := int32TensorFixture(t, []int64{3}, []int32{-5, 2, 10})
	b := int32TensorFixture(t, nil, []int32{2})
	for _, tt := range tests {
		t.Run(tt.op, func(t *testing.T) {
			wire := makeONNX12Model(
				21,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("a", 6, []int64{3}, true),
					makeONNX12ValueInfo("b", 6, []int64{}, true),
				},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, []int64{3}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("cmp"), OpType: proto.String(tt.op), Input: []string{"a", "b"}, Output: []string{"y"}}},
			)
			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			out, err := sess.Run(context.Background(), map[string]*Tensor{"a": a, "b": b}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			assertBools(t, out[0].Tensor, []int64{3}, tt.want)
		})
	}
}
