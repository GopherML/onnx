package onnx

import (
	"context"
	"errors"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func TestArgMaxOperator(t *testing.T) {
	for _, opset := range []int64{11, 12, 14, 21} {
		t.Run("opset_"+string(rune('0'+opset/10))+string(rune('0'+opset%10)), func(t *testing.T) {
			type testcase struct {
				name            string
				elemType        int32
				input           *Tensor
				attrs           []*onnxpb.AttributeProto
				wantShape       []int64
				wantOut         []int64
				minOpset        int64
				wantCompileFail bool
			}

			tests := []testcase{
				{
					name:      "1d_float32_keepdims_0_scalar",
					elemType:  1,
					input:     floatTensor(t, []int64{5}, []float32{1.0, 4.5, 2.0, 4.5, -1.0}),
					attrs:     []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
					wantShape: []int64{},
					wantOut:   []int64{1},
				},
				{
					name:      "1d_float32_default_keepdims_1",
					elemType:  1,
					input:     floatTensor(t, []int64{4}, []float32{-3.0, -1.0, -2.0, -5.0}),
					wantShape: []int64{1},
					wantOut:   []int64{1},
				},
				{
					name:     "2d_int32_negative_axis_keepdims_0_clip_style",
					elemType: 6,
					input:    mustNewInt32(t, []int64{2, 5}, []int32{0, 0, 1, 0, 0, 0, 0, 0, 1, 0}),
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
					wantShape: []int64{2},
					wantOut:   []int64{2, 3},
				},
				{
					name:     "2d_int64_axis_0_keepdims_1",
					elemType: 7,
					input:    intTensor(t, []int64{3, 3}, []int64{1, 9, 3, 7, 2, 8, 5, 9, 4}),
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
					wantShape: []int64{1, 3},
					wantOut:   []int64{1, 0, 1},
				},
				{
					name:     "3d_float32_middle_axis",
					elemType: 1,
					input: floatTensor(t, []int64{2, 3, 2}, []float32{
						1, 5, 3, 2, 2, 6,
						9, 1, 4, 8, 9, 3,
					}),
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
					wantShape: []int64{2, 2},
					wantOut:   []int64{1, 2, 0, 1},
				},
				{
					name:      "float16_negative_values",
					elemType:  10,
					input:     mustNewFloat16(t, []int64{1, 3}, []uint16{0xc000, 0xbc00, 0x3c00}),
					attrs:     []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
					wantShape: []int64{1, 1},
					wantOut:   []int64{2},
				},
				{
					name:      "int8_axis_0",
					elemType:  3,
					input:     mustNewInt8(t, []int64{3, 2}, []int8{-10, 5, -2, 5, -1, 1}),
					attrs:     []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
					wantShape: []int64{1, 2},
					wantOut:   []int64{2, 0},
				},
				{
					name:      "uint8_ties_first",
					elemType:  2,
					input:     mustNewUint8(t, []int64{2, 3}, []uint8{1, 9, 9, 255, 10, 255}),
					attrs:     []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
					wantShape: []int64{2, 1},
					wantOut:   []int64{1, 0},
				},
				{
					name:     "select_last_index_1_ties",
					elemType: 1,
					input:    floatTensor(t, []int64{2, 4}, []float32{3, 5, 5, 2, 7, 7, 1, 7}),
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
						{Name: proto.String("select_last_index"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
					wantShape:       []int64{2},
					wantOut:         []int64{2, 3},
					minOpset:        12,
					wantCompileFail: opset < 12,
				},
				{
					name:     "zero_extent_non_reduction_axis",
					elemType: 1,
					input:    floatTensor(t, []int64{0, 4}, nil),
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
					wantShape: []int64{0},
					wantOut:   []int64{},
				},
			}

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					wire := makeONNX12Model(
						opset,
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", tt.elemType, nil, false)},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, nil, false)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("argmax"), OpType: proto.String("ArgMax"), Input: []string{"x"}, Output: []string{"y"}, Attribute: tt.attrs}},
					)
					setDynamicRank(wire.Graph.Input[0], len(tt.input.Shape()))

					_, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{})
					if tt.wantCompileFail {
						if !errors.Is(err, ErrUnsupported) {
							t.Fatalf("LoadBytes() = %v, want ErrUnsupported for opset %d", err, opset)
						}

						return
					}

					if err != nil {
						t.Fatal(err)
					}

					sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
					out, runErr := sess.Run(context.Background(), map[string]*Tensor{"x": tt.input}, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					assertInt64s(t, out[0].Tensor, tt.wantShape, tt.wantOut)
				})
			}
		})
	}

	t.Run("constant_folding", func(t *testing.T) {
		wire := makeONNX12Model(
			14,
			nil,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{2}, true)},
			[]*onnxpb.TensorProto{
				{Name: proto.String("x"), DataType: proto.Int32(6), Dims: []int64{2, 3}, Int32Data: []int32{1, 5, 5, 9, 2, 9}},
			},
			[]*onnxpb.NodeProto{{
				Name:   proto.String("argmax"),
				OpType: proto.String("ArgMax"),
				Input:  []string{"x"},
				Output: []string{"y"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
					{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					{Name: proto.String("select_last_index"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
				},
			}},
		)

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), nil, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt64s(t, out[0].Tensor, []int64{2}, []int64{2, 2})
	})

	t.Run("validation_errors_and_cancel", func(t *testing.T) {
		limits := Limits{MaxRank: 4, MaxDimension: 16, MaxTensorBytes: 1024, MaxLiveBytes: 4096, MaxWorkspaceBytes: 4096}
		f32, _ := tensor.FromFloat32([]int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
		scalar, _ := tensor.FromFloat32(nil, []float32{1})
		emptyAxis, _ := tensor.FromFloat32([]int64{2, 0}, nil)
		boolVal, _ := newBoolTensor([]int64{2}, []bool{true, false})

		if _, err := newArgMaxCall(operators.Step{Operator: "ArgMax"}, []*tensor.Tensor{scalar}, nil, limits); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("scalar ArgMax = %v, want ErrInvalidModel", err)
		}

		if _, err := newArgMaxCall(operators.Step{Operator: "ArgMax", Axis: 1}, []*tensor.Tensor{emptyAxis}, nil, limits); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("empty reduction axis ArgMax = %v, want ErrInvalidModel", err)
		}

		if _, err := newArgMaxCall(operators.Step{Operator: "ArgMax"}, []*tensor.Tensor{nil}, []extValue{{bools: boolVal}}, limits); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("bool ArgMax = %v, want ErrInvalidModel", err)
		}

		call, err := newArgMaxCall(operators.Step{Operator: "ArgMax", Axis: -1, KeepDims: true}, []*tensor.Tensor{f32}, nil, limits)
		if err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err = call.run(ctx); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled run() = %v, want context.Canceled", err)
		}
	})
}
