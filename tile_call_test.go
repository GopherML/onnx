package onnx

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func TestTileOperator(t *testing.T) {
	for _, opset := range []int64{11, 13, 21} {
		t.Run("opset_"+string(rune('0'+opset/10))+string(rune('0'+opset%10)), func(t *testing.T) {
			tests := []struct {
				name      string
				elemType  int32
				input     *Tensor
				repeats   *Tensor
				wantShape []int64
				wantFloat []float32
				wantInt64 []int64
				wantInt32 []int32
				wantF16   []uint16
				wantInt8  []int8
				wantUint8 []uint8
				wantBool  []bool
			}{
				{
					name:      "1d_float32_repeat",
					elemType:  1,
					input:     floatTensor(t, []int64{3}, []float32{1.5, -2.0, 3.25}),
					repeats:   intTensor(t, []int64{1}, []int64{3}),
					wantShape: []int64{9},
					wantFloat: []float32{1.5, -2.0, 3.25, 1.5, -2.0, 3.25, 1.5, -2.0, 3.25},
				},
				{
					name:      "2d_int64_repeats_one",
					elemType:  7,
					input:     intTensor(t, []int64{2, 2}, []int64{10, 20, 30, 40}),
					repeats:   intTensor(t, []int64{2}, []int64{1, 1}),
					wantShape: []int64{2, 2},
					wantInt64: []int64{10, 20, 30, 40},
				},
				{
					name:      "2d_int64_multi_axis",
					elemType:  7,
					input:     intTensor(t, []int64{2, 3}, []int64{1, 2, 3, 4, 5, 6}),
					repeats:   intTensor(t, []int64{2}, []int64{2, 2}),
					wantShape: []int64{4, 6},
					wantInt64: []int64{
						1, 2, 3, 1, 2, 3,
						4, 5, 6, 4, 5, 6,
						1, 2, 3, 1, 2, 3,
						4, 5, 6, 4, 5, 6,
					},
				},
				{
					name:      "4d_float32_whisper_style",
					elemType:  1,
					input:     floatTensor(t, []int64{1, 2, 1, 3}, []float32{1, 2, 3, 4, 5, 6}),
					repeats:   intTensor(t, []int64{4}, []int64{2, 1, 2, 1}),
					wantShape: []int64{2, 2, 2, 3},
					wantFloat: []float32{
						1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6,
						1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6,
					},
				},
				{
					name:      "bool_2d",
					elemType:  9,
					input:     boolTensorFixture(t, []int64{1, 2}, []bool{true, false}),
					repeats:   intTensor(t, []int64{2}, []int64{3, 2}),
					wantShape: []int64{3, 4},
					wantBool: []bool{
						true, false, true, false,
						true, false, true, false,
						true, false, true, false,
					},
				},
				{
					name:      "int32_1d",
					elemType:  6,
					input:     mustNewInt32(t, []int64{2}, []int32{-5, 9}),
					repeats:   intTensor(t, []int64{1}, []int64{2}),
					wantShape: []int64{4},
					wantInt32: []int32{-5, 9, -5, 9},
				},
				{
					name:      "float16_2d",
					elemType:  10,
					input:     mustNewFloat16(t, []int64{2, 1}, []uint16{0x3c00, 0x4000}),
					repeats:   intTensor(t, []int64{2}, []int64{1, 3}),
					wantShape: []int64{2, 3},
					wantF16:   []uint16{0x3c00, 0x3c00, 0x3c00, 0x4000, 0x4000, 0x4000},
				},
				{
					name:      "int8_2d",
					elemType:  3,
					input:     mustNewInt8(t, []int64{1, 2}, []int8{-1, 7}),
					repeats:   intTensor(t, []int64{2}, []int64{2, 1}),
					wantShape: []int64{2, 2},
					wantInt8:  []int8{-1, 7, -1, 7},
				},
				{
					name:      "uint8_2d",
					elemType:  2,
					input:     mustNewUint8(t, []int64{2, 1}, []uint8{4, 8}),
					repeats:   intTensor(t, []int64{2}, []int64{1, 2}),
					wantShape: []int64{2, 2},
					wantUint8: []uint8{4, 4, 8, 8},
				},
				{
					name:      "repeats_zero_produces_empty",
					elemType:  1,
					input:     floatTensor(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
					repeats:   intTensor(t, []int64{2}, []int64{2, 0}),
					wantShape: []int64{4, 0},
					wantFloat: []float32{},
				},
				{
					name:      "zero_extent_input_bool",
					elemType:  9,
					input:     boolTensorFixture(t, []int64{1, 0, 3}, nil),
					repeats:   intTensor(t, []int64{3}, []int64{2, 4, 2}),
					wantShape: []int64{2, 0, 6},
					wantBool:  []bool{},
				},
				{
					name:      "scalar_empty_repeats",
					elemType:  7,
					input:     intTensor(t, nil, []int64{42}),
					repeats:   intTensor(t, []int64{0}, nil),
					wantShape: []int64{},
					wantInt64: []int64{42},
				},
			}

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					wire := makeONNX12Model(
						opset,
						[]*onnxpb.ValueInfoProto{
							makeONNX12ValueInfo("x", tt.elemType, nil, false),
							makeONNX12ValueInfo("repeats", 7, nil, false),
						},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", tt.elemType, nil, false)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("tile"), OpType: proto.String("Tile"), Input: []string{"x", "repeats"}, Output: []string{"y"}}},
					)
					setDynamicRank(wire.Graph.Input[0], len(tt.input.Shape()))
					setDynamicRank(wire.Graph.Input[1], 1)

					sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
					out, err := sess.Run(context.Background(), map[string]*Tensor{"x": tt.input, "repeats": tt.repeats}, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					switch tt.elemType {
					case 1:
						assertFloats(t, out[0].Tensor, tt.wantShape, tt.wantFloat)
					case 7:
						assertInt64s(t, out[0].Tensor, tt.wantShape, tt.wantInt64)
					case 9:
						assertBools(t, out[0].Tensor, tt.wantShape, tt.wantBool)
					case 6:
						got, gErr := out[0].Tensor.Int32Values()
						if gErr != nil || !slices.Equal(out[0].Tensor.Shape(), tt.wantShape) || !slices.Equal(got, tt.wantInt32) {
							t.Fatalf("got (%v, %v, %v), want (%v, %v)", out[0].Tensor.Shape(), got, gErr, tt.wantShape, tt.wantInt32)
						}
					case 10:
						got, gErr := out[0].Tensor.Float16Values()
						if gErr != nil || !slices.Equal(out[0].Tensor.Shape(), tt.wantShape) || !slices.Equal(got, tt.wantF16) {
							t.Fatalf("got (%v, %v, %v), want (%v, %v)", out[0].Tensor.Shape(), got, gErr, tt.wantShape, tt.wantF16)
						}
					case 3:
						got, gErr := out[0].Tensor.Int8Values()
						if gErr != nil || !slices.Equal(out[0].Tensor.Shape(), tt.wantShape) || !slices.Equal(got, tt.wantInt8) {
							t.Fatalf("got (%v, %v, %v), want (%v, %v)", out[0].Tensor.Shape(), got, gErr, tt.wantShape, tt.wantInt8)
						}
					case 2:
						got, gErr := out[0].Tensor.Uint8Values()
						if gErr != nil || !slices.Equal(out[0].Tensor.Shape(), tt.wantShape) || !slices.Equal(got, tt.wantUint8) {
							t.Fatalf("got (%v, %v, %v), want (%v, %v)", out[0].Tensor.Shape(), got, gErr, tt.wantShape, tt.wantUint8)
						}
					}
				})
			}
		})
	}

	t.Run("constant_folding", func(t *testing.T) {
		wire := makeONNX12Model(
			14,
			nil,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{2, 4}, true)},
			[]*onnxpb.TensorProto{
				{Name: proto.String("x"), DataType: proto.Int32(7), Dims: []int64{1, 2}, Int64Data: []int64{5, 9}},
				{Name: proto.String("r"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 2}},
			},
			[]*onnxpb.NodeProto{{Name: proto.String("tile"), OpType: proto.String("Tile"), Input: []string{"x", "r"}, Output: []string{"y"}}},
		)

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), nil, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt64s(t, out[0].Tensor, []int64{2, 4}, []int64{5, 9, 5, 9, 5, 9, 5, 9})
	})

	t.Run("validation_errors_and_cancel", func(t *testing.T) {
		limits := Limits{MaxRank: 4, MaxDimension: 16, MaxTensorBytes: 1024, MaxLiveBytes: 4096, MaxWorkspaceBytes: 4096}
		f32, _ := tensor.FromFloat32([]int64{2, 2}, []float32{1, 2, 3, 4})
		repNeg, _ := tensor.FromInt64([]int64{2}, []int64{1, -1})
		repBadLen, _ := tensor.FromInt64([]int64{1}, []int64{2})
		repBadRank, _ := tensor.FromInt64([]int64{1, 2}, []int64{1, 2})
		repBadType, _ := tensor.FromFloat32([]int64{2}, []float32{1, 2})
		repHuge, _ := tensor.FromInt64([]int64{2}, []int64{10, 1})
		repOk, _ := tensor.FromInt64([]int64{2}, []int64{2, 2})

		for _, tc := range []struct {
			name    string
			in      []*tensor.Tensor
			wantErr error
		}{
			{"missing_input", []*tensor.Tensor{f32}, ErrInvalidModel},
			{"negative_repeat", []*tensor.Tensor{f32, repNeg}, ErrInvalidModel},
			{"wrong_repeats_len", []*tensor.Tensor{f32, repBadLen}, ErrInvalidModel},
			{"wrong_repeats_rank", []*tensor.Tensor{f32, repBadRank}, ErrInvalidModel},
			{"wrong_repeats_dtype", []*tensor.Tensor{f32, repBadType}, ErrInvalidModel},
			{"dim_limit", []*tensor.Tensor{f32, repHuge}, ErrLimit},
		} {
			if _, err := newTileCall(operators.Step{Operator: "Tile"}, tc.in, nil, limits); !errors.Is(err, tc.wantErr) {
				t.Fatalf("%s: newTileCall() = %v, want %v", tc.name, err, tc.wantErr)
			}
		}

		call, err := newTileCall(operators.Step{Operator: "Tile"}, []*tensor.Tensor{f32, repOk}, nil, limits)
		if err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, _, err = call.run(ctx); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled run() = %v, want context.Canceled", err)
		}
	})
}

func mustNewInt32(t *testing.T, shape []int64, values []int32) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewInt32(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func mustNewFloat16(t *testing.T, shape []int64, values []uint16) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewFloat16(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func mustNewInt8(t *testing.T, shape []int64, values []int8) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewInt8(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func mustNewUint8(t *testing.T, shape []int64, values []uint8) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewUint8(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}
