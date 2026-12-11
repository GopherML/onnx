package onnx

import (
	"context"
	"errors"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestWhereOperator(t *testing.T) {
	for _, opset := range []int64{11, 16, 20} {
		t.Run("opset_"+string(rune('0'+opset/10))+string(rune('0'+opset%10)), func(t *testing.T) {
			tests := []struct {
				name      string
				elemType  int32
				cond      *Tensor
				x         *Tensor
				y         *Tensor
				wantShape []int64
				wantFloat []float32
				wantInt   []int64
				wantBool  []bool
			}{
				{
					name:      "float32_same_shape",
					elemType:  1,
					cond:      boolTensorFixture(t, []int64{2, 2}, []bool{true, false, false, true}),
					x:         floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
					y:         floatTensor(t, []int64{2, 2}, []float32{10, 20, 30, 40}),
					wantShape: []int64{2, 2},
					wantFloat: []float32{1, 20, 30, 4},
				},
				{
					name:      "int64_three_way_broadcast",
					elemType:  7,
					cond:      boolTensorFixture(t, []int64{2, 1, 1}, []bool{true, false}),
					x:         intTensor(t, []int64{1, 3, 1}, []int64{100, 200, 300}),
					y:         intTensor(t, []int64{1, 1, 2}, []int64{-1, -2}),
					wantShape: []int64{2, 3, 2},
					wantInt:   []int64{100, 100, 200, 200, 300, 300, -1, -2, -1, -2, -1, -2},
				},
				{
					name:      "bool_scalar_cond_and_x",
					elemType:  9,
					cond:      boolTensorFixture(t, nil, []bool{false}),
					x:         boolTensorFixture(t, nil, []bool{true}),
					y:         boolTensorFixture(t, []int64{3}, []bool{false, true, false}),
					wantShape: []int64{3},
					wantBool:  []bool{false, true, false},
				},
				{
					name:      "scalar_all",
					elemType:  7,
					cond:      boolTensorFixture(t, nil, []bool{true}),
					x:         intTensor(t, nil, []int64{7}),
					y:         intTensor(t, nil, []int64{9}),
					wantShape: []int64{},
					wantInt:   []int64{7},
				},
				{
					name:      "empty_broadcast",
					elemType:  1,
					cond:      boolTensorFixture(t, []int64{1, 3}, []bool{true, false, true}),
					x:         floatTensor(t, []int64{0, 1}, nil),
					y:         floatTensor(t, []int64{1, 3}, []float32{4, 5, 6}),
					wantShape: []int64{0, 3},
					wantFloat: []float32{},
				},
			}

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					wire := makeONNX12Model(
						opset,
						[]*onnxpb.ValueInfoProto{
							makeONNX12ValueInfo("cond", 9, nil, false),
							makeONNX12ValueInfo("x", tt.elemType, nil, false),
							makeONNX12ValueInfo("y", tt.elemType, nil, false),
						},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", tt.elemType, nil, false)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("where"), OpType: proto.String("Where"), Input: []string{"cond", "x", "y"}, Output: []string{"out"}}},
					)
					setDynamicRank(wire.Graph.Input[0], len(tt.cond.Shape()))
					setDynamicRank(wire.Graph.Input[1], len(tt.x.Shape()))
					setDynamicRank(wire.Graph.Input[2], len(tt.y.Shape()))

					sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
					out, err := sess.Run(context.Background(), map[string]*Tensor{"cond": tt.cond, "x": tt.x, "y": tt.y}, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					switch tt.elemType {
					case 1:
						assertFloats(t, out[0].Tensor, tt.wantShape, tt.wantFloat)
					case 7:
						assertInt64s(t, out[0].Tensor, tt.wantShape, tt.wantInt)
					case 9:
						assertBools(t, out[0].Tensor, tt.wantShape, tt.wantBool)
					}
				})
			}
		})
	}

	t.Run("constant_folding", func(t *testing.T) {
		wire := makeONNX12Model(
			14,
			nil,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", 7, []int64{2}, true)},
			[]*onnxpb.TensorProto{
				{Name: proto.String("cond"), DataType: proto.Int32(9), Dims: []int64{2}, RawData: []byte{1, 0}},
				{Name: proto.String("x"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{10, 20}},
				{Name: proto.String("y"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{99}},
			},
			[]*onnxpb.NodeProto{{Name: proto.String("where"), OpType: proto.String("Where"), Input: []string{"cond", "x", "y"}, Output: []string{"out"}}},
		)
		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 1 || model.plan.steps[0].Operator != "Constant" {
			t.Fatalf("Where not constant-folded: %+v", model.plan.steps)
		}

		sess := modelSession(t, model)
		out, err := sess.Run(context.Background(), nil, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt64s(t, out[0].Tensor, []int64{2}, []int64{10, 99})
	})

	t.Run("static_and_runtime_errors", func(t *testing.T) {
		nonBoolCond := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("cond", 7, []int64{2}, true),
				makeONNX12ValueInfo("x", 1, []int64{2}, true),
				makeONNX12ValueInfo("y", 1, []int64{2}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", 1, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("where"), OpType: proto.String("Where"), Input: []string{"cond", "x", "y"}, Output: []string{"out"}}},
		)
		if _, err := LoadBytes(context.Background(), modelBytes(t, nonBoolCond), Options{}); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Where non-bool cond = %v, want ErrUnsupported", err)
		}

		xyMismatch := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("cond", 9, []int64{2}, true),
				makeONNX12ValueInfo("x", 1, []int64{2}, true),
				makeONNX12ValueInfo("y", 7, []int64{2}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", 1, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("where"), OpType: proto.String("Where"), Input: []string{"cond", "x", "y"}, Output: []string{"out"}}},
		)
		if _, err := LoadBytes(context.Background(), modelBytes(t, xyMismatch), Options{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Where X/Y mismatch = %v, want ErrInvalidModel", err)
		}

		dynWire := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("cond", 9, nil, false),
				makeONNX12ValueInfo("x", 7, nil, false),
				makeONNX12ValueInfo("y", 7, nil, false),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", 7, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("where"), OpType: proto.String("Where"), Input: []string{"cond", "x", "y"}, Output: []string{"out"}}},
		)
		setDynamicRank(dynWire.Graph.Input[0], 1)
		setDynamicRank(dynWire.Graph.Input[1], 1)
		setDynamicRank(dynWire.Graph.Input[2], 1)
		sess := modelSession(t, loadedModel(t, modelBytes(t, dynWire), Options{}))
		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"cond": boolTensorFixture(t, []int64{2}, []bool{true, false}),
			"x":    intTensor(t, []int64{3}, []int64{1, 2, 3}),
			"y":    intTensor(t, []int64{2}, []int64{4, 5}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Where incompatible 3-way broadcast = %v, want ErrInvalidModel", err)
		}
	})
}

func TestWhereInt32AndFloat16(t *testing.T) {
	runWhere := func(elemType int32, cond, x, y *Tensor) *Tensor {
		t.Helper()
		wire := makeONNX12Model(
			16,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("cond", 9, nil, false),
				makeONNX12ValueInfo("x", elemType, nil, false),
				makeONNX12ValueInfo("y", elemType, nil, false),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("out", elemType, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("where"), OpType: proto.String("Where"), Input: []string{"cond", "x", "y"}, Output: []string{"out"}}},
		)
		setDynamicRank(wire.Graph.Input[0], cond.Rank())
		setDynamicRank(wire.Graph.Input[1], x.Rank())
		setDynamicRank(wire.Graph.Input[2], y.Rank())
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{"cond": cond, "x": x, "y": y}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		return out[0].Tensor
	}

	gotI32 := runWhere(
		6,
		boolTensorFixture(t, []int64{2, 1}, []bool{true, false}),
		int32TensorFixture(t, []int64{1, 2}, []int32{10, 20}),
		int32TensorFixture(t, nil, []int32{-1}),
	)
	assertInt32s(t, gotI32, []int64{2, 2}, []int32{10, 20, -1, -1})

	gotF16 := runWhere(
		10,
		boolTensorFixture(t, []int64{3}, []bool{true, false, true}),
		float16TensorFixture(t, []int64{3}, []uint16{0x3C00, 0x4000, 0x4200}),
		float16TensorFixture(t, nil, []uint16{0x8000}),
	)
	assertFloat16Bits(t, gotF16, []int64{3}, []uint16{0x3C00, 0x8000, 0x4200})

	emptyF16 := runWhere(
		10,
		boolTensorFixture(t, []int64{0, 2}, nil),
		float16TensorFixture(t, []int64{0, 2}, nil),
		float16TensorFixture(t, []int64{1, 2}, []uint16{0x3C00, 0x4000}),
	)
	assertFloat16Bits(t, emptyF16, []int64{0, 2}, []uint16{})
}
