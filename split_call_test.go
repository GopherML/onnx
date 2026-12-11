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

func int64Tensor(tb testing.TB, shape []int64, values []int64) (out *Tensor) {
	tb.Helper()
	var err error
	if out, err = NewInt64(shape, values); err != nil {
		tb.Fatal(err)
	}

	return out
}

func TestSplitExecution(t *testing.T) {
	t.Run("float32_and_int64_across_opsets", func(t *testing.T) {
		nanVal := float32(math.NaN())
		negZero := float32(math.Copysign(0, -1))
		posInf := float32(math.Inf(1))
		negInf := float32(math.Inf(-1))

		type testcase struct {
			name      string
			opset     int64
			dataType  DataType
			inShape   []int64
			inFloats  []float32
			inInts    []int64
			splitInit []int64
			splitDyn  *Tensor
			axis      *int64
			numOut    *int64
			outputs   []string
			wantShape [][]int64
			wantFloat [][]float32
			wantInt   [][]int64
		}

		axisNeg1 := int64(-1)
		axis1 := int64(1)
		num3 := int64(3)

		tests := []testcase{
			{
				name:      "opset13_even_axis0_float32_bit_exact",
				opset:     13,
				dataType:  Float32,
				inShape:   []int64{4, 2},
				inFloats:  []float32{nanVal, negZero, posInf, negInf, 1.5, -2.5, 3.25, 4.5},
				outputs:   []string{"o0", "o1"},
				wantShape: [][]int64{{2, 2}, {2, 2}},
				wantFloat: [][]float32{
					{nanVal, negZero, posInf, negInf},
					{1.5, -2.5, 3.25, 4.5},
				},
			},
			{
				name:      "opset17_explicit_split_axis_neg1_int64",
				opset:     17,
				dataType:  Int64,
				inShape:   []int64{2, 5},
				inInts:    []int64{math.MinInt64, 1, 2, 3, math.MaxInt64, 10, 20, 30, 40, 50},
				splitInit: []int64{2, 0, 3},
				axis:      &axisNeg1,
				outputs:   []string{"o0", "o1", "o2"},
				wantShape: [][]int64{{2, 2}, {2, 0}, {2, 3}},
				wantInt: [][]int64{
					{math.MinInt64, 1, 10, 20},
					nil,
					{2, 3, math.MaxInt64, 30, 40, 50},
				},
			},
			{
				name:      "opset20_num_outputs_dim7_num3",
				opset:     20,
				dataType:  Float32,
				inShape:   []int64{7},
				inFloats:  []float32{0, 1, 2, 3, 4, 5, 6},
				numOut:    &num3,
				outputs:   []string{"o0", "o1", "o2"},
				wantShape: [][]int64{{3}, {3}, {1}},
				wantFloat: [][]float32{{0, 1, 2}, {3, 4, 5}, {6}},
			},
			{
				name:      "opset20_num_outputs_dim5_num3_axis1",
				opset:     20,
				dataType:  Int64,
				inShape:   []int64{2, 5},
				inInts:    []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
				axis:      &axis1,
				numOut:    &num3,
				outputs:   []string{"o0", "o1", "o2"},
				wantShape: [][]int64{{2, 2}, {2, 2}, {2, 1}},
				wantInt:   [][]int64{{1, 2, 6, 7}, {3, 4, 8, 9}, {5, 10}},
			},
			{
				name:      "opset20_num_outputs_dim0_num3",
				opset:     20,
				dataType:  Float32,
				inShape:   []int64{2, 0},
				inFloats:  nil,
				axis:      &axis1,
				numOut:    &num3,
				outputs:   []string{"o0", "o1", "o2"},
				wantShape: [][]int64{{2, 0}, {2, 0}, {2, 0}},
				wantFloat: [][]float32{nil, nil, nil},
			},
			{
				name:      "opset20_num_outputs_dim2_num3",
				opset:     20,
				dataType:  Float32,
				inShape:   []int64{2, 2},
				inFloats:  []float32{1, 2, 3, 4},
				axis:      &axis1,
				numOut:    &num3,
				outputs:   []string{"o0", "o1", "o2"},
				wantShape: [][]int64{{2, 1}, {2, 1}, {2, 0}},
				wantFloat: [][]float32{{1, 3}, {2, 4}, nil},
			},
			{
				name:      "dynamic_split_input",
				opset:     17,
				dataType:  Float32,
				inShape:   []int64{2, 4},
				inFloats:  []float32{1, 2, 3, 4, 5, 6, 7, 8},
				splitDyn:  int64Tensor(t, []int64{2}, []int64{1, 3}),
				axis:      &axis1,
				outputs:   []string{"o0", "o1"},
				wantShape: [][]int64{{2, 1}, {2, 3}},
				wantFloat: [][]float32{{1, 5}, {2, 3, 4, 6, 7, 8}},
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				elemType := int32(1)
				if tt.dataType == Int64 {
					elemType = 7
				}

				graphInputs := []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", tt.inShape),
				}
				if tt.dataType == Int64 {
					graphInputs[0].Type.GetTensorType().ElemType = proto.Int32(7)
				}

				nodeInputs := []string{"x"}
				var inits []*onnxpb.TensorProto
				if tt.splitInit != nil {
					inits = append(inits, &onnxpb.TensorProto{
						Name:      proto.String("sp"),
						DataType:  proto.Int32(7),
						Dims:      []int64{int64(len(tt.splitInit))},
						Int64Data: tt.splitInit,
					})
					nodeInputs = append(nodeInputs, "sp")
				} else if tt.splitDyn != nil {
					graphInputs = append(graphInputs, &onnxpb.ValueInfoProto{
						Name: proto.String("sp"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(7),
							Shape:    &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}},
						}}},
					})
					nodeInputs = append(nodeInputs, "sp")
				}

				var attrs []*onnxpb.AttributeProto
				if tt.axis != nil {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(*tt.axis)})
				}

				if tt.numOut != nil {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(*tt.numOut)})
				}

				var outInfos []*onnxpb.ValueInfoProto
				for _, name := range tt.outputs {
					outInfos = append(outInfos, &onnxpb.ValueInfoProto{
						Name: proto.String(name),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(elemType),
						}}},
					})
				}

				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("split_" + tt.name),
						Input:       graphInputs,
						Output:      outInfos,
						Initializer: inits,
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("split"), OpType: proto.String("Split"), Input: nodeInputs, Output: tt.outputs, Attribute: attrs},
						},
					},
				}

				var xTensor *Tensor
				if tt.dataType == Float32 {
					xTensor = floatTensor(t, tt.inShape, tt.inFloats)
				} else {
					xTensor = int64Tensor(t, tt.inShape, tt.inInts)
				}

				runInputs := map[string]*Tensor{"x": xTensor}
				if tt.splitDyn != nil {
					runInputs["sp"] = tt.splitDyn
				}

				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				got, err := sess.Run(context.Background(), runInputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				if len(got) != len(tt.outputs) {
					t.Fatalf("got %d outputs, want %d", len(got), len(tt.outputs))
				}

				for slot, named := range got {
					if !slices.Equal(named.Tensor.Shape(), tt.wantShape[slot]) {
						t.Fatalf("slot %d shape = %v, want %v", slot, named.Tensor.Shape(), tt.wantShape[slot])
					}

					if tt.dataType == Float32 {
						vals, valErr := named.Tensor.Float32Values()
						if valErr != nil || len(vals) != len(tt.wantFloat[slot]) {
							t.Fatalf("slot %d float32 len = %d (%v), want %d", slot, len(vals), valErr, len(tt.wantFloat[slot]))
						}

						for idx, want := range tt.wantFloat[slot] {
							if math.Float32bits(vals[idx]) != math.Float32bits(want) {
								t.Fatalf("slot %d[%d] bits = %#x (%v), want %#x (%v)", slot, idx, math.Float32bits(vals[idx]), vals[idx], math.Float32bits(want), want)
							}
						}
					} else {
						vals, valErr := named.Tensor.Int64Values()
						if valErr != nil || !slices.Equal(vals, tt.wantInt[slot]) {
							t.Fatalf("slot %d int64 = %v (%v), want %v", slot, vals, valErr, tt.wantInt[slot])
						}
					}
				}
			})
		}
	})

	t.Run("runtime_errors", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			x    *Tensor
			sp   *Tensor
		}{
			{"scalar_x", floatTensor(t, nil, []float32{1}), int64Tensor(t, []int64{2}, []int64{1, 0})},
			{"rank2_sp", floatTensor(t, []int64{4}, []float32{1, 2, 3, 4}), int64Tensor(t, []int64{1, 2}, []int64{2, 2})},
			{"wrong_len_sp", floatTensor(t, []int64{4}, []float32{1, 2, 3, 4}), int64Tensor(t, []int64{1}, []int64{4})},
			{"negative_sp", floatTensor(t, []int64{4}, []float32{1, 2, 3, 4}), int64Tensor(t, []int64{2}, []int64{-1, 5})},
			{"sum_mismatch", floatTensor(t, []int64{4}, []float32{1, 2, 3, 4}), int64Tensor(t, []int64{2}, []int64{1, 2})},
		} {
			t.Run(tc.name, func(t *testing.T) {
				// Use dynamic leading dimension on x and sp so compile succeeds and runtime validates.
				xInfo := makeDynamicFloatValueInfo("x", "N", 0)
				if len(tc.x.Shape()) == 0 {
					xInfo = makeFixedFloatValueInfo("x", nil)
				} else {
					dims := []*onnxpb.TensorShapeProto_Dimension{{}}
					for _, d := range tc.x.Shape()[1:] {
						dims = append(dims, &onnxpb.TensorShapeProto_Dimension{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d}})
					}

					xInfo.Type.GetTensorType().Shape.Dim = dims
				}

				spDims := []*onnxpb.TensorShapeProto_Dimension{{}}
				for _, d := range tc.sp.Shape()[1:] {
					spDims = append(spDims, &onnxpb.TensorShapeProto_Dimension{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d}})
				}

				spInfo := &onnxpb.ValueInfoProto{
					Name: proto.String("sp"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(7),
						Shape:    &onnxpb.TensorShapeProto{Dim: spDims},
					}}},
				}

				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
					Graph: &onnxpb.GraphProto{
						Name:  proto.String("split_err_" + tc.name),
						Input: []*onnxpb.ValueInfoProto{xInfo, spInfo},
						Output: []*onnxpb.ValueInfoProto{
							{Name: proto.String("o0"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}},
							{Name: proto.String("o1"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}},
						},
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("split"), OpType: proto.String("Split"), Input: []string{"x", "sp"}, Output: []string{"o0", "o1"}},
						},
					},
				}

				_, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{})
				if err != nil {
					if !errors.Is(err, ErrInvalidModel) {
						t.Fatalf("LoadBytes error = %v, want ErrInvalidModel", err)
					}

					return
				}

				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				_, err = sess.Run(context.Background(), map[string]*Tensor{"x": tc.x, "sp": tc.sp}, RunOptions{})
				if !errors.Is(err, ErrInvalidModel) {
					t.Fatalf("Run error = %v, want ErrInvalidModel", err)
				}
			})
		}
	})
}

func TestSplitBool(t *testing.T) {
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name:  proto.String("split_bool"),
			Input: []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 9, []int64{2, 4}, true)},
			Output: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("o0", 9, []int64{2, 2}, true),
				makeONNX12ValueInfo("o1", 9, []int64{2, 2}, true),
			},
			Node: []*onnxpb.NodeProto{{
				Name:      proto.String("split"),
				OpType:    proto.String("Split"),
				Input:     []string{"x"},
				Output:    []string{"o0", "o1"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			}},
		},
	}

	sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	outputs, err := sess.Run(context.Background(), map[string]*Tensor{
		"x": boolTensorFixture(t, []int64{2, 4}, []bool{true, false, true, true, false, true, false, false}),
	}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertBools(t, outputs[0].Tensor, []int64{2, 2}, []bool{true, false, false, true})
	assertBools(t, outputs[1].Tensor, []int64{2, 2}, []bool{true, true, false, false})
}

func TestSplitInt32AndFloat16(t *testing.T) {
	runSplit := func(elemType int32, in *Tensor) []*Tensor {
		t.Helper()
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(18)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("split_ext"),
				Input:  []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", elemType, []int64{2, 4}, true)},
				Output: []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("o0", elemType, []int64{2, 2}, true), makeONNX12ValueInfo("o1", elemType, []int64{2, 2}, true)},
				Node: []*onnxpb.NodeProto{{
					Name:      proto.String("split"),
					OpType:    proto.String("Split"),
					Input:     []string{"x"},
					Output:    []string{"o0", "o1"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				}},
			},
		}
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		outputs, err := sess.Run(context.Background(), map[string]*Tensor{"x": in}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		return []*Tensor{outputs[0].Tensor, outputs[1].Tensor}
	}

	outI32 := runSplit(6, int32TensorFixture(t, []int64{2, 4}, []int32{1, 2, 3, 4, 5, 6, 7, 8}))
	assertInt32s(t, outI32[0], []int64{2, 2}, []int32{1, 2, 5, 6})
	assertInt32s(t, outI32[1], []int64{2, 2}, []int32{3, 4, 7, 8})

	outF16 := runSplit(10, float16TensorFixture(t, []int64{2, 4}, []uint16{0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800}))
	assertFloat16Bits(t, outF16[0], []int64{2, 2}, []uint16{0x3C00, 0x4000, 0x4500, 0x4600})
	assertFloat16Bits(t, outF16[1], []int64{2, 2}, []uint16{0x4200, 0x4400, 0x4700, 0x4800})
}
