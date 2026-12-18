package onnx

import (
	"context"
	"errors"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestShapeCallExactWorkspaceAndLiveBounds(t *testing.T) {
	for _, fixture := range readM2Cases(t) {
		t.Run(fixture.Name, func(t *testing.T) {
			data, err := fixture.Model.read()
			if err != nil {
				t.Fatal(err)
			}

			inputs, inputErr := fixture.readInputs()
			if inputErr != nil {
				t.Fatal(inputErr)
			}

			model := loadUnoptimizedModel(t, data, Options{})
			session := modelSession(t, model)
			step := session.plan.steps[0]
			arguments := make([]*tensor.Tensor, len(step.Inputs))
			var inputBytes int64
			for slot, index := range step.Inputs {
				arguments[slot] = inputs[session.plan.values[index].Name].value
				inputBytes += arguments[slot].ByteSize()
			}
			call, callErr := newShapeCall(step, arguments, session.plan.limits)
			if callErr != nil {
				t.Fatal(callErr)
			}

			if err = call.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			expectedScratch := int64(0)
			if step.Operator == "Shape" {
				expectedScratch = int64(arguments[0].Rank()) * 8
			} else if step.Operator == "Reshape" || step.Operator == "Unsqueeze" || step.Operator == "Squeeze" && len(arguments) > 1 {
				expectedScratch = arguments[1].ByteSize()
			}

			if call.workspace != expectedScratch {
				t.Fatalf("scratch %d, want %d", call.workspace, expectedScratch)
			}

			original := session.plan.limits
			peak := max(inputBytes+call.bytes+call.workspace, inputBytes+2*call.bytes)
			session.plan.limits.MaxWorkspaceBytes = call.workspace
			session.plan.limits.MaxLiveBytes = peak
			if _, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
				t.Fatalf("exact budget: %v", err)
			}

			if call.workspace > 0 {
				session.plan.limits.MaxWorkspaceBytes--
				outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
				var diagnostic *Error
				if outputs != nil || !errors.Is(runErr, ErrLimit) || !errors.As(runErr, &diagnostic) || diagnostic.NodeIndex != 0 {
					t.Fatalf("pre-accessor scratch failure: %v, %v", outputs, runErr)
				}
			}

			session.plan.limits.MaxWorkspaceBytes = call.workspace
			if call.bytes+call.workspace > 0 {
				session.plan.limits.MaxLiveBytes = inputBytes + call.bytes + call.workspace - 1
				outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
				var diagnostic *Error
				if outputs != nil || !errors.Is(runErr, ErrLimit) || !errors.As(runErr, &diagnostic) || diagnostic.NodeIndex != 0 {
					t.Fatalf("combined destination/staging pre-allocation failure: %v, %v", outputs, runErr)
				}
			}

			session.plan.limits = original
			if _, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
				t.Fatalf("recovery: %v", err)
			}
		})
	}
}

func TestSliceExecution(t *testing.T) {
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
		starts    []int64
		ends      []int64
		axes      []int64
		steps     []int64
		hasAxes   bool
		hasSteps  bool
		dynamic   bool
		wantShape []int64
		wantFloat []float32
		wantInt   []int64
	}

	tests := []testcase{
		{
			name:      "opset13_2d_default_axes_steps_float32_bit_exact",
			opset:     13,
			dataType:  Float32,
			inShape:   []int64{3, 4},
			inFloats:  []float32{0, 1, 2, 3, nanVal, negZero, posInf, negInf, 8, 9, 10, 11},
			starts:    []int64{1, 1},
			ends:      []int64{3, 3},
			wantShape: []int64{2, 2},
			wantFloat: []float32{negZero, posInf, 9, 10},
		},
		{
			name:      "opset17_negative_step_and_sentinels_int64",
			opset:     17,
			dataType:  Int64,
			inShape:   []int64{5},
			inInts:    []int64{math.MinInt64, 10, 20, 30, math.MaxInt64},
			starts:    []int64{math.MaxInt64},
			ends:      []int64{math.MinInt64},
			axes:      []int64{-1},
			steps:     []int64{-1},
			hasAxes:   true,
			hasSteps:  true,
			wantShape: []int64{5},
			wantInt:   []int64{math.MaxInt64, 30, 20, 10, math.MinInt64},
		},
		{
			name:      "opset20_min_int64_step_selects_single_element",
			opset:     20,
			dataType:  Int64,
			inShape:   []int64{5},
			inInts:    []int64{100, 200, 300, 400, 500},
			starts:    []int64{3},
			ends:      []int64{0},
			axes:      []int64{0},
			steps:     []int64{math.MinInt64},
			hasAxes:   true,
			hasSteps:  true,
			wantShape: []int64{1},
			wantInt:   []int64{400},
		},
		{
			name:      "3d_non_contiguous_strided_negative_axes",
			opset:     17,
			dataType:  Float32,
			inShape:   []int64{2, 3, 4},
			inFloats:  []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23},
			starts:    []int64{3, 2},
			ends:      []int64{0, 0},
			axes:      []int64{-1, -2},
			steps:     []int64{-2, -1},
			hasAxes:   true,
			hasSteps:  true,
			dynamic:   true,
			wantShape: []int64{2, 2, 2},
			wantFloat: []float32{11, 9, 7, 5, 23, 21, 19, 17},
		},
		{
			name:      "empty_result_from_reversed_bounds",
			opset:     13,
			dataType:  Float32,
			inShape:   []int64{4, 3},
			inFloats:  []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
			starts:    []int64{3},
			ends:      []int64{1},
			wantShape: []int64{0, 3},
			wantFloat: nil,
		},
		{
			name:      "empty_input_with_negative_step",
			opset:     20,
			dataType:  Int64,
			inShape:   []int64{0, 3},
			starts:    []int64{math.MaxInt64},
			ends:      []int64{math.MinInt64},
			axes:      []int64{0},
			steps:     []int64{-1},
			hasAxes:   true,
			hasSteps:  true,
			wantShape: []int64{0, 3},
			wantInt:   nil,
		},
		{
			name:      "zero_length_control_tensors_noop_copy",
			opset:     17,
			dataType:  Float32,
			inShape:   []int64{2, 2},
			inFloats:  []float32{1.25, -2.5, 3.75, -4.5},
			starts:    []int64{},
			ends:      []int64{},
			wantShape: []int64{2, 2},
			wantFloat: []float32{1.25, -2.5, 3.75, -4.5},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			elemType := int32(1)
			if tt.dataType == Int64 {
				elemType = 7
			}

			xInfo := makeFixedFloatValueInfo("x", tt.inShape)
			xInfo.Type.GetTensorType().ElemType = proto.Int32(elemType)
			graphInputs := []*onnxpb.ValueInfoProto{xInfo}
			nodeInputs := []string{"x", "starts", "ends"}
			var inits []*onnxpb.TensorProto

			addCtrl := func(name string, vals []int64) {
				if tt.dynamic {
					graphInputs = append(graphInputs, &onnxpb.ValueInfoProto{
						Name: proto.String(name),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(7),
							Shape:    &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}},
						}}},
					})
				} else {
					inits = append(inits, &onnxpb.TensorProto{
						Name:      proto.String(name),
						DataType:  proto.Int32(7),
						Dims:      []int64{int64(len(vals))},
						Int64Data: vals,
					})
				}
			}

			addCtrl("starts", tt.starts)
			addCtrl("ends", tt.ends)
			if tt.hasAxes {
				addCtrl("axes", tt.axes)
				nodeInputs = append(nodeInputs, "axes")
			} else if tt.hasSteps {
				nodeInputs = append(nodeInputs, "")
			}

			if tt.hasSteps {
				addCtrl("steps", tt.steps)
				nodeInputs = append(nodeInputs, "steps")
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:  proto.String("slice_" + tt.name),
					Input: graphInputs,
					Output: []*onnxpb.ValueInfoProto{{
						Name: proto.String("y"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(elemType)}}},
					}},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("slice"), OpType: proto.String("Slice"), Input: nodeInputs, Output: []string{"y"}},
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
			if tt.dynamic {
				runInputs["starts"] = int64Tensor(t, []int64{int64(len(tt.starts))}, tt.starts)
				runInputs["ends"] = int64Tensor(t, []int64{int64(len(tt.ends))}, tt.ends)
				if tt.hasAxes {
					runInputs["axes"] = int64Tensor(t, []int64{int64(len(tt.axes))}, tt.axes)
				}

				if tt.hasSteps {
					runInputs["steps"] = int64Tensor(t, []int64{int64(len(tt.steps))}, tt.steps)
				}
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			got, err := sess.Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			if !slices.Equal(got[0].Tensor.Shape(), tt.wantShape) {
				t.Fatalf("shape = %v, want %v", got[0].Tensor.Shape(), tt.wantShape)
			}

			if tt.dataType == Float32 {
				vals, valErr := got[0].Tensor.Float32Values()
				if valErr != nil || len(vals) != len(tt.wantFloat) {
					t.Fatalf("float32 len = %d (%v), want %d", len(vals), valErr, len(tt.wantFloat))
				}

				for idx, want := range tt.wantFloat {
					if math.Float32bits(vals[idx]) != math.Float32bits(want) {
						t.Fatalf("val[%d] bits = %#x (%v), want %#x (%v)", idx, math.Float32bits(vals[idx]), vals[idx], math.Float32bits(want), want)
					}
				}
			} else {
				vals, valErr := got[0].Tensor.Int64Values()
				if valErr != nil || !slices.Equal(vals, tt.wantInt) {
					t.Fatalf("int64 = %v (%v), want %v", vals, valErr, tt.wantInt)
				}
			}
		})
	}

	t.Run("runtime_errors", func(t *testing.T) {
		intVec := func(name string) *onnxpb.ValueInfoProto {
			return &onnxpb.ValueInfoProto{
				Name: proto.String(name),
				Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(7),
					Shape:    &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}},
				}}},
			}
		}

		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("slice_err"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{3, 4}),
					intVec("s"),
					intVec("e"),
					intVec("a"),
					intVec("st"),
				},
				Output: []*onnxpb.ValueInfoProto{{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}},
				}},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("slice"), OpType: proto.String("Slice"), Input: []string{"x", "s", "e", "a", "st"}, Output: []string{"y"}},
				},
			},
		}

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		x := floatTensor(t, []int64{3, 4}, deterministicFloats(12, 1))
		one := int64Tensor(t, []int64{1}, []int64{1})
		zero := int64Tensor(t, []int64{1}, []int64{0})

		for _, tc := range []struct {
			name string
			s    *Tensor
			e    *Tensor
			a    *Tensor
			st   *Tensor
		}{
			{"zero_step", zero, one, zero, zero},
			{"dup_axes", int64Tensor(t, []int64{2}, []int64{0, 0}), int64Tensor(t, []int64{2}, []int64{1, 1}), int64Tensor(t, []int64{2}, []int64{0, -2}), int64Tensor(t, []int64{2}, []int64{1, 1})},
			{"oob_axis", zero, one, int64Tensor(t, []int64{1}, []int64{2}), one},
			{"len_mismatch", zero, int64Tensor(t, []int64{2}, []int64{1, 1}), zero, one},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := sess.Run(context.Background(), map[string]*Tensor{"x": x, "s": tc.s, "e": tc.e, "a": tc.a, "st": tc.st}, RunOptions{})
				if !errors.Is(err, ErrInvalidModel) {
					t.Fatalf("Run error = %v, want ErrInvalidModel", err)
				}
			})
		}
	})
}

func TestConstantOfShapeExecution(t *testing.T) {
	negZero := float32(math.Copysign(0, -1))

	type testcase struct {
		name      string
		opset     int64
		shapeIn   []int64
		valueAttr *onnxpb.TensorProto
		wantType  DataType
		wantShape []int64
		wantFloat []float32
		wantInt   []int64
	}

	tests := []testcase{
		{
			name:      "opset13_default_float32_zero",
			opset:     13,
			shapeIn:   []int64{2, 3},
			wantType:  Float32,
			wantShape: []int64{2, 3},
			wantFloat: []float32{0, 0, 0, 0, 0, 0},
		},
		{
			name:      "opset17_neg_zero_bit_exact",
			opset:     17,
			shapeIn:   []int64{2, 2},
			valueAttr: &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{1}, FloatData: []float32{negZero}},
			wantType:  Float32,
			wantShape: []int64{2, 2},
			wantFloat: []float32{negZero, negZero, negZero, negZero},
		},
		{
			name:      "opset20_int64_fill",
			opset:     20,
			shapeIn:   []int64{3},
			valueAttr: &onnxpb.TensorProto{DataType: proto.Int32(7), Dims: nil, Int64Data: []int64{math.MinInt64}},
			wantType:  Int64,
			wantShape: []int64{3},
			wantInt:   []int64{math.MinInt64, math.MinInt64, math.MinInt64},
		},
		{
			name:      "empty_1d_input_produces_rank0_scalar",
			opset:     13,
			shapeIn:   []int64{},
			valueAttr: &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{1}, FloatData: []float32{7.5}},
			wantType:  Float32,
			wantShape: []int64{},
			wantFloat: []float32{7.5},
		},
		{
			name:      "empty_output_shape",
			opset:     17,
			shapeIn:   []int64{2, 0, 4},
			valueAttr: &onnxpb.TensorProto{DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{9}},
			wantType:  Int64,
			wantShape: []int64{2, 0, 4},
			wantInt:   nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var attrs []*onnxpb.AttributeProto
			if tt.valueAttr != nil {
				attrs = []*onnxpb.AttributeProto{{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: tt.valueAttr}}
			}

			outElem := int32(1)
			if tt.wantType == Int64 {
				outElem = 7
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("cos_" + tt.name),
					Input: []*onnxpb.ValueInfoProto{
						{
							Name: proto.String("s"),
							Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
								ElemType: proto.Int32(7),
								Shape:    &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}},
							}}},
						},
					},
					Output: []*onnxpb.ValueInfoProto{{
						Name: proto.String("y"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(outElem)}}},
					}},
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("cos"), OpType: proto.String("ConstantOfShape"), Input: []string{"s"}, Output: []string{"y"}, Attribute: attrs},
					},
				},
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			got, err := sess.Run(context.Background(), map[string]*Tensor{
				"s": int64Tensor(t, []int64{int64(len(tt.shapeIn))}, tt.shapeIn),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			if got[0].Tensor.DataType() != tt.wantType || !slices.Equal(got[0].Tensor.Shape(), tt.wantShape) {
				t.Fatalf("got (%v, %v), want (%v, %v)", got[0].Tensor.DataType(), got[0].Tensor.Shape(), tt.wantType, tt.wantShape)
			}

			if tt.wantType == Float32 {
				vals, valErr := got[0].Tensor.Float32Values()
				if valErr != nil || len(vals) != len(tt.wantFloat) {
					t.Fatalf("float32 len = %d (%v), want %d", len(vals), valErr, len(tt.wantFloat))
				}

				for idx, want := range tt.wantFloat {
					if math.Float32bits(vals[idx]) != math.Float32bits(want) {
						t.Fatalf("val[%d] bits = %#x (%v), want %#x (%v)", idx, math.Float32bits(vals[idx]), vals[idx], math.Float32bits(want), want)
					}
				}
			} else {
				vals, valErr := got[0].Tensor.Int64Values()
				if valErr != nil || !slices.Equal(vals, tt.wantInt) {
					t.Fatalf("int64 = %v (%v), want %v", vals, valErr, tt.wantInt)
				}
			}
		})
	}

	t.Run("runtime_errors_and_limits", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("cos_err"),
				Input: []*onnxpb.ValueInfoProto{
					{
						Name: proto.String("s"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(7),
							Shape:    &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}},
						}}},
					},
				},
				Output: []*onnxpb.ValueInfoProto{{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}},
				}},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("cos"), OpType: proto.String("ConstantOfShape"), Input: []string{"s"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		sess := modelSession(t, loadedModel(t, data, Options{
			Limits: Limits{MaxRank: 4, MaxDimension: 16, MaxTensorBytes: 128, MaxLiveBytes: 256},
		}))

		for _, tc := range []struct {
			name     string
			shapeIn  *Tensor
			wantKind error
		}{
			{"negative_dim", int64Tensor(t, []int64{2}, []int64{2, -1}), ErrInvalidModel},
			{"rank2_input_rejected_by_binding", int64Tensor(t, []int64{1, 2}, []int64{2, 2}), ErrInvalidArgument},
			{"exceed_max_rank", int64Tensor(t, []int64{5}, []int64{1, 1, 1, 1, 1}), ErrLimit},
			{"exceed_max_dim", int64Tensor(t, []int64{1}, []int64{17}), ErrLimit},
			{"exceed_max_tensor_bytes", int64Tensor(t, []int64{2}, []int64{8, 8}), ErrLimit},
			{"exceed_run_budget_live_bytes", int64Tensor(t, []int64{2}, []int64{4, 8}), ErrLimit},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := sess.Run(context.Background(), map[string]*Tensor{"s": tc.shapeIn}, RunOptions{})
				if !errors.Is(err, tc.wantKind) {
					t.Fatalf("Run error = %v, want %v", err, tc.wantKind)
				}
			})
		}
	})
}

func TestCastExecution(t *testing.T) {
	nanVal := float32(math.NaN())
	negZero := float32(math.Copysign(0, -1))
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))

	type testcase struct {
		name      string
		opset     int64
		inType    DataType
		toAttr    int64
		saturate  *int64
		shape     []int64
		inFloats  []float32
		inInts    []int64
		wantType  DataType
		wantFloat []float32
		wantInt   []int64
	}

	satZero := int64(0)
	satOne := int64(1)
	tests := []testcase{
		{
			name:      "opset13_float32_to_float32_bit_exact",
			opset:     13,
			inType:    Float32,
			toAttr:    1,
			shape:     []int64{2, 3},
			inFloats:  []float32{nanVal, negZero, posInf, negInf, 1.25, -3.5},
			wantType:  Float32,
			wantFloat: []float32{nanVal, negZero, posInf, negInf, 1.25, -3.5},
		},
		{
			name:     "opset17_int64_to_int64_exact",
			opset:    17,
			inType:   Int64,
			toAttr:   7,
			shape:    []int64{3},
			inInts:   []int64{math.MinInt64, 0, math.MaxInt64},
			wantType: Int64,
			wantInt:  []int64{math.MinInt64, 0, math.MaxInt64},
		},
		{
			name:      "opset13_int64_to_float32_scalar",
			opset:     13,
			inType:    Int64,
			toAttr:    1,
			shape:     []int64{},
			inInts:    []int64{-42},
			wantType:  Float32,
			wantFloat: []float32{-42},
		},
		{
			name:     "opset17_float32_to_int64_truncate_toward_zero",
			opset:    17,
			inType:   Float32,
			toAttr:   7,
			shape:    []int64{2, 3},
			inFloats: []float32{3.9, -3.9, 0.99, -0.99, negZero, 1024.5},
			wantType: Int64,
			wantInt:  []int64{3, -3, 0, 0, 0, 1024},
		},
		{
			name:     "opset20_saturate_0_float32_to_int64",
			opset:    20,
			inType:   Float32,
			toAttr:   7,
			saturate: &satZero,
			shape:    []int64{2},
			inFloats: []float32{7.75, -8.25},
			wantType: Int64,
			wantInt:  []int64{7, -8},
		},
		{
			name:      "opset20_saturate_1_empty_tensor",
			opset:     20,
			inType:    Int64,
			toAttr:    1,
			saturate:  &satOne,
			shape:     []int64{2, 0, 3},
			wantType:  Float32,
			wantFloat: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inElem := int32(1)
			if tt.inType == Int64 {
				inElem = 7
			}

			outElem := int32(1)
			if tt.wantType == Int64 {
				outElem = 7
			}

			attrs := []*onnxpb.AttributeProto{
				{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.toAttr)},
			}
			if tt.saturate != nil {
				attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(*tt.saturate)})
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("cast_" + tt.name),
					Input: []*onnxpb.ValueInfoProto{{
						Name: proto.String("x"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(inElem), Shape: fixedShapeProto(tt.shape)}}},
					}},
					Output: []*onnxpb.ValueInfoProto{{
						Name: proto.String("y"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(outElem)}}},
					}},
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"y"}, Attribute: attrs},
					},
				},
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			var xTensor *Tensor
			if tt.inType == Float32 {
				xTensor = floatTensor(t, tt.shape, tt.inFloats)
			} else {
				xTensor = int64Tensor(t, tt.shape, tt.inInts)
			}

			got, err := sess.Run(context.Background(), map[string]*Tensor{"x": xTensor}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			if got[0].Tensor.DataType() != tt.wantType || !slices.Equal(got[0].Tensor.Shape(), tt.shape) {
				t.Fatalf("got (%v, %v), want (%v, %v)", got[0].Tensor.DataType(), got[0].Tensor.Shape(), tt.wantType, tt.shape)
			}

			if tt.wantType == Float32 {
				vals, valErr := got[0].Tensor.Float32Values()
				if valErr != nil || len(vals) != len(tt.wantFloat) {
					t.Fatalf("float32 len = %d (%v), want %d", len(vals), valErr, len(tt.wantFloat))
				}

				for idx, want := range tt.wantFloat {
					if math.Float32bits(vals[idx]) != math.Float32bits(want) {
						t.Fatalf("val[%d] bits = %#x (%v), want %#x (%v)", idx, math.Float32bits(vals[idx]), vals[idx], math.Float32bits(want), want)
					}
				}
			} else {
				vals, valErr := got[0].Tensor.Int64Values()
				if valErr != nil || !slices.Equal(vals, tt.wantInt) {
					t.Fatalf("int64 = %v (%v), want %v", vals, valErr, tt.wantInt)
				}
			}
		})
	}

	t.Run("runtime_limits", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("cast_limits"),
				Input: []*onnxpb.ValueInfoProto{{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape:    &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}, {Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}}}},
					}}},
				}},
				Output: []*onnxpb.ValueInfoProto{{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7)}}},
				}},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}}},
				},
			},
		}

		data := modelBytes(t, wire)
		// Input float32 [4,4] = 64B, output int64 [4,4] = 128B.
		sess := modelSession(t, loadedModel(t, data, Options{
			Limits: Limits{MaxTensorBytes: 100, MaxLiveBytes: 256},
		}))
		if _, err := sess.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, []int64{4, 4}, deterministicFloats(16, 1))}, RunOptions{}); !errors.Is(err, ErrLimit) {
			t.Fatalf("expected MaxTensorBytes ErrLimit, got %v", err)
		}

		sessLive := modelSession(t, loadedModel(t, data, Options{
			Limits: Limits{MaxTensorBytes: 256, MaxLiveBytes: 200},
		}))
		if _, err := sessLive.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, []int64{4, 4}, deterministicFloats(16, 1))}, RunOptions{}); !errors.Is(err, ErrLimit) {
			t.Fatalf("expected MaxLiveBytes ErrLimit, got %v", err)
		}
	})
}

func TestPadExecution(t *testing.T) {
	nanVal := float32(math.NaN())
	negZero := float32(math.Copysign(0, -1))
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))

	type testcase struct {
		name       string
		opset      int64
		dataType   DataType
		mode       string
		inShape    []int64
		inFloats   []float32
		inInts     []int64
		pads       []int64
		hasConst   bool
		constFloat float32
		constInt   int64
		hasAxes    bool
		axes       []int64
		wantShape  []int64
		wantFloat  []float32
		wantInt    []int64
	}

	tests := []testcase{
		{
			name:      "opset13_constant_default_zero_2d_float32_bit_exact",
			opset:     13,
			dataType:  Float32,
			mode:      "constant",
			inShape:   []int64{2, 2},
			inFloats:  []float32{nanVal, negZero, posInf, negInf},
			pads:      []int64{1, 0, 0, 1},
			wantShape: []int64{3, 3},
			wantFloat: []float32{
				0, 0, 0,
				nanVal, negZero, 0,
				posInf, negInf, 0,
			},
		},
		{
			name:       "opset17_constant_custom_val_and_negative_pad",
			opset:      17,
			dataType:   Float32,
			mode:       "constant",
			inShape:    []int64{2, 4},
			inFloats:   []float32{1, 2, 3, 4, 5, 6, 7, 8},
			pads:       []int64{0, -1, 1, 1},
			hasConst:   true,
			constFloat: -2.5,
			wantShape:  []int64{3, 4},
			wantFloat: []float32{
				2, 3, 4, -2.5,
				6, 7, 8, -2.5,
				-2.5, -2.5, -2.5, -2.5,
			},
		},
		{
			name:      "opset13_edge_2d_int64",
			opset:     13,
			dataType:  Int64,
			mode:      "edge",
			inShape:   []int64{2, 2},
			inInts:    []int64{10, 20, 30, 40},
			pads:      []int64{1, 1, 1, 1},
			wantShape: []int64{4, 4},
			wantInt: []int64{
				10, 10, 20, 20,
				10, 10, 20, 20,
				30, 30, 40, 40,
				30, 30, 40, 40,
			},
		},
		{
			name:      "opset17_reflect_multiperiod_1d_int64",
			opset:     17,
			dataType:  Int64,
			mode:      "reflect",
			inShape:   []int64{3},
			inInts:    []int64{1, 2, 3},
			pads:      []int64{5, 4},
			wantShape: []int64{12},
			wantInt:   []int64{2, 1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3},
		},
		{
			name:      "opset20_schema18_axes_negative_and_crop_exceeds_indim",
			opset:     20,
			dataType:  Int64,
			mode:      "edge",
			inShape:   []int64{2, 4},
			inInts:    []int64{1, 2, 3, 4, 5, 6, 7, 8},
			pads:      []int64{-5, 2},
			hasAxes:   true,
			axes:      []int64{-1},
			wantShape: []int64{2, 1},
			wantInt:   []int64{4, 8},
		},
		{
			name:      "opset20_schema18_reflect_axes_2d",
			opset:     20,
			dataType:  Float32,
			mode:      "reflect",
			inShape:   []int64{1, 3},
			inFloats:  []float32{10, 20, 30},
			pads:      []int64{1, 2},
			hasAxes:   true,
			axes:      []int64{1},
			wantShape: []int64{1, 6},
			wantFloat: []float32{20, 10, 20, 30, 20, 10},
		},
		{
			name:      "rank0_scalar_empty_pads",
			opset:     20,
			dataType:  Float32,
			mode:      "reflect",
			inShape:   []int64{},
			inFloats:  []float32{negZero},
			pads:      []int64{},
			wantShape: []int64{},
			wantFloat: []float32{negZero},
		},
		{
			name:      "empty_dim_padded_constant",
			opset:     13,
			dataType:  Int64,
			mode:      "constant",
			inShape:   []int64{2, 0},
			pads:      []int64{0, 1, 0, 2},
			hasConst:  true,
			constInt:  math.MinInt64,
			wantShape: []int64{2, 3},
			wantInt:   []int64{math.MinInt64, math.MinInt64, math.MinInt64, math.MinInt64, math.MinInt64, math.MinInt64},
		},
		{
			name:      "cropped_to_empty",
			opset:     17,
			dataType:  Float32,
			mode:      "reflect",
			inShape:   []int64{1, 3},
			inFloats:  []float32{1, 2, 3},
			pads:      []int64{0, 0, -1, 0},
			wantShape: []int64{0, 3},
			wantFloat: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			elem := int32(1)
			if tt.dataType == Int64 {
				elem = 7
			}

			nodeIn := []string{"x", "pads"}
			inputs := map[string]*Tensor{}
			if tt.dataType == Float32 {
				inputs["x"] = floatTensor(t, tt.inShape, tt.inFloats)
			} else {
				inputs["x"] = int64Tensor(t, tt.inShape, tt.inInts)
			}
			inputs["pads"] = int64Tensor(t, []int64{int64(len(tt.pads))}, tt.pads)

			graphIn := []*onnxpb.ValueInfoProto{
				{Name: proto.String("x"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(elem), Shape: fixedShapeProto(tt.inShape)}}}},
				{Name: proto.String("pads"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}},
			}

			if tt.hasConst {
				nodeIn = append(nodeIn, "cv")
				graphIn = append(graphIn, &onnxpb.ValueInfoProto{Name: proto.String("cv"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(elem), Shape: &onnxpb.TensorShapeProto{}}}}})
				if tt.dataType == Float32 {
					inputs["cv"] = floatTensor(t, []int64{}, []float32{tt.constFloat})
				} else {
					inputs["cv"] = int64Tensor(t, []int64{}, []int64{tt.constInt})
				}
			} else if tt.hasAxes {
				nodeIn = append(nodeIn, "")
			}

			if tt.hasAxes {
				nodeIn = append(nodeIn, "axes")
				graphIn = append(graphIn, &onnxpb.ValueInfoProto{Name: proto.String("axes"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}})
				inputs["axes"] = int64Tensor(t, []int64{int64(len(tt.axes))}, tt.axes)
			}

			var attrs []*onnxpb.AttributeProto
			if tt.mode != "" {
				attrs = []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tt.mode)}}
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("pad_" + tt.name),
					Input:  graphIn,
					Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(elem)}}}}},
					Node:   []*onnxpb.NodeProto{{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: nodeIn, Output: []string{"y"}, Attribute: attrs}},
				},
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			got, err := sess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			if got[0].Tensor.DataType() != tt.dataType || !slices.Equal(got[0].Tensor.Shape(), tt.wantShape) {
				t.Fatalf("got (%v, %v), want (%v, %v)", got[0].Tensor.DataType(), got[0].Tensor.Shape(), tt.dataType, tt.wantShape)
			}

			if tt.dataType == Float32 {
				vals, valErr := got[0].Tensor.Float32Values()
				if valErr != nil || len(vals) != len(tt.wantFloat) {
					t.Fatalf("float32 len = %d (%v), want %d", len(vals), valErr, len(tt.wantFloat))
				}

				for idx, want := range tt.wantFloat {
					if math.Float32bits(vals[idx]) != math.Float32bits(want) {
						t.Fatalf("val[%d] bits = %#x (%v), want %#x (%v)", idx, math.Float32bits(vals[idx]), vals[idx], math.Float32bits(want), want)
					}
				}
			} else {
				vals, valErr := got[0].Tensor.Int64Values()
				if valErr != nil || !slices.Equal(vals, tt.wantInt) {
					t.Fatalf("int64 = %v (%v), want %v", vals, valErr, tt.wantInt)
				}
			}
		})
	}

	t.Run("runtime_errors_and_limits", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("pad_err"),
				Input: []*onnxpb.ValueInfoProto{
					{Name: proto.String("x"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1), Shape: fixedShapeProto([]int64{2, 4})}}}},
					{Name: proto.String("pads"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}},
					{Name: proto.String("axes"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}},
				},
				Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads", "", "axes"}, Output: []string{"y"}},
				},
			},
		}

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{
			Limits: Limits{MaxRank: 4, MaxDimension: 16, MaxTensorBytes: 128, MaxLiveBytes: 256},
		}))
		x := floatTensor(t, []int64{2, 4}, deterministicFloats(8, 1))
		for _, tc := range []struct {
			name     string
			pads     *Tensor
			axes     *Tensor
			wantKind error
		}{
			{"negative_out_dim", int64Tensor(t, []int64{2}, []int64{-3, 0}), int64Tensor(t, []int64{1}, []int64{0}), ErrInvalidModel},
			{"dup_axes", int64Tensor(t, []int64{4}, []int64{1, 1, 1, 1}), int64Tensor(t, []int64{2}, []int64{0, -2}), ErrInvalidModel},
			{"pads_axes_mismatch", int64Tensor(t, []int64{4}, []int64{1, 1, 1, 1}), int64Tensor(t, []int64{1}, []int64{0}), ErrInvalidModel},
			{"exceed_max_dim", int64Tensor(t, []int64{2}, []int64{10, 10}), int64Tensor(t, []int64{1}, []int64{1}), ErrLimit},
			{"exceed_max_tensor_bytes", int64Tensor(t, []int64{4}, []int64{4, 4, 2, 2}), int64Tensor(t, []int64{2}, []int64{0, 1}), ErrLimit},
			{"exceed_live_bytes", int64Tensor(t, []int64{4}, []int64{2, 2, 2, 2}), int64Tensor(t, []int64{2}, []int64{0, 1}), ErrLimit},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := sess.Run(context.Background(), map[string]*Tensor{"x": x, "pads": tc.pads, "axes": tc.axes}, RunOptions{})
				if !errors.Is(err, tc.wantKind) {
					t.Fatalf("Run error = %v, want %v", err, tc.wantKind)
				}
			})
		}

		// Runtime edge/reflect empty/unit dim checks with dynamic leading dimension.
		for _, tc := range []struct {
			name string
			mode string
			x    *Tensor
			pads *Tensor
		}{
			{"edge_dim0_pad", "edge", floatTensor(t, []int64{0, 4}, nil), int64Tensor(t, []int64{4}, []int64{0, 0, 1, 0})},
			{"reflect_dim1_pad", "reflect", floatTensor(t, []int64{1, 4}, []float32{1, 2, 3, 4}), int64Tensor(t, []int64{4}, []int64{1, 0, 1, 0})},
		} {
			t.Run(tc.name, func(t *testing.T) {
				dynWire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
					Graph: &onnxpb.GraphProto{
						Name: proto.String("pad_" + tc.name),
						Input: []*onnxpb.ValueInfoProto{
							{Name: proto.String("x"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}, {Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}}}}}}}},
							{Name: proto.String("pads"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}},
						},
						Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tc.mode)}}},
						},
					},
				}

				dynSess := modelSession(t, loadedModel(t, modelBytes(t, dynWire), Options{}))
				if _, err := dynSess.Run(context.Background(), map[string]*Tensor{"x": tc.x, "pads": tc.pads}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
					t.Fatalf("Run error = %v, want ErrInvalidModel", err)
				}
			})
		}
	})
}

func TestExpandExecution(t *testing.T) {
	nanVal := float32(math.NaN())
	negZero := float32(math.Copysign(0, -1))
	posInf := float32(math.Inf(1))

	type testcase struct {
		name      string
		opset     int64
		dataType  DataType
		inShape   []int64
		inFloats  []float32
		inInts    []int64
		target    []int64
		wantShape []int64
		wantFloat []float32
		wantInt   []int64
	}

	tests := []testcase{
		{
			name:      "opset13_multidirectional_3_1_to_2_3_6",
			opset:     13,
			dataType:  Float32,
			inShape:   []int64{3, 1},
			inFloats:  []float32{nanVal, negZero, posInf},
			target:    []int64{2, 1, 2},
			wantShape: []int64{2, 3, 2},
			wantFloat: []float32{
				nanVal, nanVal, negZero, negZero, posInf, posInf,
				nanVal, nanVal, negZero, negZero, posInf, posInf,
			},
		},
		{
			name:      "opset17_same_rank_broadcast_int64",
			opset:     17,
			dataType:  Int64,
			inShape:   []int64{1, 3},
			inInts:    []int64{10, 20, math.MinInt64},
			target:    []int64{2, 1},
			wantShape: []int64{2, 3},
			wantInt:   []int64{10, 20, math.MinInt64, 10, 20, math.MinInt64},
		},
		{
			name:      "opset20_scalar_to_2d",
			opset:     20,
			dataType:  Float32,
			inShape:   []int64{},
			inFloats:  []float32{negZero},
			target:    []int64{2, 2},
			wantShape: []int64{2, 2},
			wantFloat: []float32{negZero, negZero, negZero, negZero},
		},
		{
			name:      "scalar_to_empty_target_shape",
			opset:     13,
			dataType:  Int64,
			inShape:   []int64{},
			inInts:    []int64{77},
			target:    []int64{},
			wantShape: []int64{},
			wantInt:   []int64{77},
		},
		{
			name:      "empty_dim_zero_and_one",
			opset:     17,
			dataType:  Float32,
			inShape:   []int64{0, 1},
			target:    []int64{2, 1, 4},
			wantShape: []int64{2, 0, 4},
			wantFloat: nil,
		},
		{
			name:      "target_zero_broadcasts_unit_dim",
			opset:     20,
			dataType:  Int64,
			inShape:   []int64{2, 1},
			inInts:    []int64{1, 2},
			target:    []int64{1, 0},
			wantShape: []int64{2, 0},
			wantInt:   nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			elem := int32(1)
			if tt.dataType == Int64 {
				elem = 7
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("expand_" + tt.name),
					Input: []*onnxpb.ValueInfoProto{
						{Name: proto.String("x"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(elem), Shape: fixedShapeProto(tt.inShape)}}}},
						{Name: proto.String("s"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}},
					},
					Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(elem)}}}}},
					Node:   []*onnxpb.NodeProto{{Name: proto.String("expand"), OpType: proto.String("Expand"), Input: []string{"x", "s"}, Output: []string{"y"}}},
				},
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			var xTensor *Tensor
			if tt.dataType == Float32 {
				xTensor = floatTensor(t, tt.inShape, tt.inFloats)
			} else {
				xTensor = int64Tensor(t, tt.inShape, tt.inInts)
			}

			got, err := sess.Run(context.Background(), map[string]*Tensor{
				"x": xTensor,
				"s": int64Tensor(t, []int64{int64(len(tt.target))}, tt.target),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			if got[0].Tensor.DataType() != tt.dataType || !slices.Equal(got[0].Tensor.Shape(), tt.wantShape) {
				t.Fatalf("got (%v, %v), want (%v, %v)", got[0].Tensor.DataType(), got[0].Tensor.Shape(), tt.dataType, tt.wantShape)
			}

			if tt.dataType == Float32 {
				vals, valErr := got[0].Tensor.Float32Values()
				if valErr != nil || len(vals) != len(tt.wantFloat) {
					t.Fatalf("float32 len = %d (%v), want %d", len(vals), valErr, len(tt.wantFloat))
				}

				for idx, want := range tt.wantFloat {
					if math.Float32bits(vals[idx]) != math.Float32bits(want) {
						t.Fatalf("val[%d] bits = %#x (%v), want %#x (%v)", idx, math.Float32bits(vals[idx]), vals[idx], math.Float32bits(want), want)
					}
				}
			} else {
				vals, valErr := got[0].Tensor.Int64Values()
				if valErr != nil || !slices.Equal(vals, tt.wantInt) {
					t.Fatalf("int64 = %v (%v), want %v", vals, valErr, tt.wantInt)
				}
			}
		})
	}

	t.Run("runtime_errors_and_limits", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("expand_err"),
				Input: []*onnxpb.ValueInfoProto{
					{Name: proto.String("x"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}, {Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 3}}}}}}}},
					{Name: proto.String("s"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(7), Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{}}}}}}},
				},
				Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
				Node:   []*onnxpb.NodeProto{{Name: proto.String("expand"), OpType: proto.String("Expand"), Input: []string{"x", "s"}, Output: []string{"y"}}},
			},
		}

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{
			Limits: Limits{MaxRank: 4, MaxDimension: 16, MaxTensorBytes: 128, MaxLiveBytes: 256},
		}))
		x := floatTensor(t, []int64{1, 3}, []float32{1, 2, 3})
		for _, tc := range []struct {
			name     string
			x        *Tensor
			shape    *Tensor
			wantKind error
		}{
			{"negative_dim", x, int64Tensor(t, []int64{2}, []int64{2, -1}), ErrInvalidModel},
			{"incompatible_2_and_3", x, int64Tensor(t, []int64{2}, []int64{1, 2}), ErrInvalidModel},
			{"incompatible_0_and_3", floatTensor(t, []int64{0, 3}, nil), int64Tensor(t, []int64{1}, []int64{2}), ErrInvalidModel},
			{"exceed_max_rank", x, int64Tensor(t, []int64{5}, []int64{1, 1, 1, 1, 1}), ErrLimit},
			{"exceed_max_dim", x, int64Tensor(t, []int64{2}, []int64{17, 1}), ErrLimit},
			{"exceed_max_tensor_bytes", x, int64Tensor(t, []int64{2}, []int64{16, 3}), ErrLimit},
			{"exceed_live_bytes", x, int64Tensor(t, []int64{2}, []int64{10, 3}), ErrLimit},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := sess.Run(context.Background(), map[string]*Tensor{"x": tc.x, "s": tc.shape}, RunOptions{})
				if !errors.Is(err, tc.wantKind) {
					t.Fatalf("Run error = %v, want %v", err, tc.wantKind)
				}
			})
		}
	})
}

func fixedShapeProto(shape []int64) (out *onnxpb.TensorShapeProto) {
	dims := make([]*onnxpb.TensorShapeProto_Dimension, len(shape))
	for index, size := range shape {
		dims[index] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: size},
		}
	}

	return &onnxpb.TensorShapeProto{Dim: dims}
}

func TestBoolCastAndShapeOperators(t *testing.T) {
	t.Run("cast_bool_conversions", func(t *testing.T) {
		runCast := func(inElem, outElem int32, in *Tensor) (out *Tensor) {
			t.Helper()
			wire := makeONNX12Model(
				19,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", inElem, in.Shape(), true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", outElem, in.Shape(), true)},
				nil,
				[]*onnxpb.NodeProto{{
					Name:   proto.String("cast"),
					OpType: proto.String("Cast"),
					Input:  []string{"x"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(outElem))},
					},
				}},
			)
			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outputs, err := sess.Run(context.Background(), map[string]*Tensor{"x": in}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			return outputs[0].Tensor
		}

		// float32 -> bool: +0.0 and -0.0 -> false; nonzero, NaN, +Inf, -Inf -> true.
		fIn := floatTensor(t, []int64{6}, []float32{0.0, float32(math.Copysign(0, -1)), 1.5, float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))})
		assertBools(t, runCast(1, 9, fIn), []int64{6}, []bool{false, false, true, true, true, true})

		// int64 -> bool: 0 -> false; nonzero -> true.
		iIn := intTensor(t, []int64{4}, []int64{0, 1, -5, math.MaxInt64})
		assertBools(t, runCast(7, 9, iIn), []int64{4}, []bool{false, true, true, true})

		// bool -> float32: false -> 0.0, true -> 1.0.
		bIn := boolTensorFixture(t, []int64{3}, []bool{false, true, false})
		assertFloats(t, runCast(9, 1, bIn), []int64{3}, []float32{0, 1, 0})

		// bool -> int64: false -> 0, true -> 1.
		assertInt64s(t, runCast(9, 7, bIn), []int64{3}, []int64{0, 1, 0})

		// bool -> bool: identity copy.
		assertBools(t, runCast(9, 9, bIn), []int64{3}, []bool{false, true, false})

		// empty bool cast.
		assertFloats(t, runCast(9, 1, boolTensorFixture(t, []int64{0, 2}, nil)), []int64{0, 2}, []float32{})
	})

	t.Run("bool_shape_and_constant_ops", func(t *testing.T) {
		// Graph exercises Constant(bool), Identity(bool), ConstantOfShape(bool), Shape(bool),
		// Reshape(bool), Unsqueeze(bool), Squeeze(bool), Expand(bool), Transpose(bool),
		// Concat(bool), Gather(bool), Slice(bool).
		wire := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 9, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("out_shape", 7, []int64{2}, true),
				makeONNX12ValueInfo("out_cos", 9, []int64{2, 2}, true),
				makeONNX12ValueInfo("out_expand", 9, []int64{2, 2}, true),
				makeONNX12ValueInfo("out_gather", 9, []int64{1, 2}, true),
				makeONNX12ValueInfo("out_slice", 9, []int64{1, 2}, true),
			},
			[]*onnxpb.TensorProto{
				{Name: proto.String("shape22"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 2}},
				{Name: proto.String("axes0"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("idx0"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
				{Name: proto.String("starts"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("ends"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
			},
			[]*onnxpb.NodeProto{
				{
					Name:   proto.String("c_bool"),
					OpType: proto.String("Constant"),
					Output: []string{"c_val"},
					Attribute: []*onnxpb.AttributeProto{{
						Name: proto.String("value"),
						Type: onnxpb.AttributeProto_TENSOR.Enum(),
						T:    &onnxpb.TensorProto{DataType: proto.Int32(9), Dims: []int64{2}, RawData: []byte{1, 0}},
					}},
				},
				{Name: proto.String("id"), OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"x_id"}},
				{Name: proto.String("sh"), OpType: proto.String("Shape"), Input: []string{"x_id"}, Output: []string{"out_shape"}},
				{
					Name:   proto.String("cos"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"shape22"},
					Output: []string{"out_cos"},
					Attribute: []*onnxpb.AttributeProto{{
						Name: proto.String("value"),
						Type: onnxpb.AttributeProto_TENSOR.Enum(),
						T:    &onnxpb.TensorProto{DataType: proto.Int32(9), Dims: []int64{1}, RawData: []byte{1}},
					}},
				},
				{Name: proto.String("unsq"), OpType: proto.String("Unsqueeze"), Input: []string{"c_val", "axes0"}, Output: []string{"c_2d"}},
				{Name: proto.String("exp"), OpType: proto.String("Expand"), Input: []string{"c_2d", "shape22"}, Output: []string{"out_expand"}},
				{
					Name:      proto.String("tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"x_id"},
					Output:    []string{"x_tr"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}}},
				},
				{Name: proto.String("gath"), OpType: proto.String("Gather"), Input: []string{"x_tr", "idx0"}, Output: []string{"out_gather"}},
				{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: []string{"x_tr", "starts", "ends"}, Output: []string{"out_slice"}},
			},
		)

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		outputs, err := sess.Run(context.Background(), map[string]*Tensor{
			"x": boolTensorFixture(t, []int64{2, 2}, []bool{true, false, false, true}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt64s(t, outputs[0].Tensor, []int64{2}, []int64{2, 2})
		assertBools(t, outputs[1].Tensor, []int64{2, 2}, []bool{true, true, true, true})
		assertBools(t, outputs[2].Tensor, []int64{2, 2}, []bool{true, false, true, false})
		assertBools(t, outputs[3].Tensor, []int64{1, 2}, []bool{false, true})
		assertBools(t, outputs[4].Tensor, []int64{1, 2}, []bool{true, false})
	})

	t.Run("bool_reshape_squeeze_concat", func(t *testing.T) {
		wire := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 9, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 9, []int64{4, 2}, true)},
			[]*onnxpb.TensorProto{
				{Name: proto.String("shape1221"), DataType: proto.Int32(7), Dims: []int64{4}, Int64Data: []int64{1, 2, 2, 1}},
				{Name: proto.String("axes03"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{0, 3}},
			},
			[]*onnxpb.NodeProto{
				{Name: proto.String("r"), OpType: proto.String("Reshape"), Input: []string{"x", "shape1221"}, Output: []string{"r_1221"}},
				{Name: proto.String("sq"), OpType: proto.String("Squeeze"), Input: []string{"r_1221", "axes03"}, Output: []string{"sq_out"}},
				{
					Name:      proto.String("cat"),
					OpType:    proto.String("Concat"),
					Input:     []string{"sq_out", "sq_out"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
			},
		)

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		outputs, err := sess.Run(context.Background(), map[string]*Tensor{
			"x": boolTensorFixture(t, []int64{2, 2}, []bool{true, false, false, true}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertBools(t, outputs[0].Tensor, []int64{4, 2}, []bool{true, false, false, true, true, false, false, true})
	})
}

func TestSizeAndTriluOps(t *testing.T) {
	t.Run("size", func(t *testing.T) {
		tests := []struct {
			name  string
			opset int64
			dt    int32
			input *Tensor
			want  int64
		}{
			{"float32_2d", 11, 1, floatTensor(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6}), 6},
			{"int64_scalar", 21, 7, intTensor(t, nil, []int64{42}), 1},
			{"bool_empty", 13, 9, boolTensorFixture(t, []int64{2, 0, 4}, nil), 0},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := makeONNX12Model(
					tt.opset,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", tt.dt, nil, false)},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{}, true)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("sz"), OpType: proto.String("Size"), Input: []string{"x"}, Output: []string{"y"}}},
				)
				setDynamicRank(wire.Graph.Input[0], tt.input.Rank())
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{"x": tt.input}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				assertInt64s(t, out[0].Tensor, []int64{}, []int64{tt.want})
			})
		}
	})

	t.Run("trilu_float32_int64_bool", func(t *testing.T) {
		type testcase struct {
			name      string
			opset     int64
			upper     *int64
			k         *int64
			input     *Tensor
			wantShape []int64
			wantF32   []float32
			wantI64   []int64
			wantBool  []bool
		}

		zero := int64(0)
		one := int64(1)
		negOne := int64(-1)
		bigPos := int64(math.MaxInt64)
		bigNeg := int64(math.MinInt64)

		tests := []testcase{
			{
				name:      "float32_default_upper_no_k",
				opset:     14,
				input:     floatTensor(t, []int64{3, 3}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}),
				wantShape: []int64{3, 3},
				wantF32:   []float32{1, 2, 3, 0, 5, 6, 0, 0, 9},
			},
			{
				name:      "float32_upper_k1",
				opset:     21,
				upper:     &one,
				k:         &one,
				input:     floatTensor(t, []int64{3, 3}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}),
				wantShape: []int64{3, 3},
				wantF32:   []float32{0, 2, 3, 0, 0, 6, 0, 0, 0},
			},
			{
				name:      "float32_lower_k_neg1",
				opset:     21,
				upper:     &zero,
				k:         &negOne,
				input:     floatTensor(t, []int64{3, 3}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}),
				wantShape: []int64{3, 3},
				wantF32:   []float32{0, 0, 0, 4, 0, 0, 7, 8, 0},
			},
			{
				name:      "int64_batched_lower_k1",
				opset:     17,
				upper:     &zero,
				k:         &one,
				input:     intTensor(t, []int64{2, 2, 3}, []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
				wantShape: []int64{2, 2, 3},
				wantI64:   []int64{1, 2, 0, 4, 5, 6, 7, 8, 0, 10, 11, 12},
			},
			{
				name:      "bool_upper_k_neg1",
				opset:     21,
				upper:     &one,
				k:         &negOne,
				input:     boolTensorFixture(t, []int64{2, 2}, []bool{true, true, true, true}),
				wantShape: []int64{2, 2},
				wantBool:  []bool{true, true, true, true},
			},
			{
				name:      "int64_extreme_k_min_max",
				opset:     21,
				upper:     &one,
				k:         &bigPos,
				input:     intTensor(t, []int64{2, 2}, []int64{1, 2, 3, 4}),
				wantShape: []int64{2, 2},
				wantI64:   []int64{0, 0, 0, 0},
			},
			{
				name:      "int64_extreme_k_min_lower",
				opset:     21,
				upper:     &zero,
				k:         &bigNeg,
				input:     intTensor(t, []int64{2, 2}, []int64{1, 2, 3, 4}),
				wantShape: []int64{2, 2},
				wantI64:   []int64{0, 0, 0, 0},
			},
			{
				name:      "empty_batched",
				opset:     21,
				upper:     &one,
				input:     floatTensor(t, []int64{2, 0, 3}, nil),
				wantShape: []int64{2, 0, 3},
				wantF32:   []float32{},
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				dt := int32(onnxpb.TensorProto_FLOAT)
				switch tt.input.DataType() {
				case Int64:
					dt = int32(onnxpb.TensorProto_INT64)
				case Bool:
					dt = int32(onnxpb.TensorProto_BOOL)
				}

				inInfos := []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", dt, nil, false)}
				setDynamicRank(inInfos[0], tt.input.Rank())
				inNames := []string{"x"}
				feed := map[string]*Tensor{"x": tt.input}
				if tt.k != nil {
					inInfos = append(inInfos, makeONNX12ValueInfo("k", 7, []int64{}, true))
					inNames = append(inNames, "k")
					feed["k"] = intTensor(t, nil, []int64{*tt.k})
				}

				var attrs []*onnxpb.AttributeProto
				if tt.upper != nil {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("upper"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(*tt.upper)})
				}

				outInfo := makeONNX12ValueInfo("y", dt, nil, false)
				setDynamicRank(outInfo, tt.input.Rank())
				wire := makeONNX12Model(
					tt.opset,
					inInfos,
					[]*onnxpb.ValueInfoProto{outInfo},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("trilu"), OpType: proto.String("Trilu"), Input: inNames, Output: []string{"y"}, Attribute: attrs}},
				)

				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), feed, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				switch tt.input.DataType() {
				case Float32:
					assertFloats(t, out[0].Tensor, tt.wantShape, tt.wantF32)
				case Int64:
					assertInt64s(t, out[0].Tensor, tt.wantShape, tt.wantI64)
				case Bool:
					assertBools(t, out[0].Tensor, tt.wantShape, tt.wantBool)
				}
			})
		}
	})

	t.Run("trilu_rejections", func(t *testing.T) {
		wire13 := makeONNX12Model(
			13,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("trilu"), OpType: proto.String("Trilu"), Input: []string{"x"}, Output: []string{"y"}}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wire13), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Trilu opset 13 = %v, %v; want ErrUnsupported", model, err)
		}

		wireRank1 := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{4}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{4}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("trilu"), OpType: proto.String("Trilu"), Input: []string{"x"}, Output: []string{"y"}}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wireRank1), Options{}); model != nil || !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Trilu rank 1 = %v, %v; want ErrInvalidModel", model, err)
		}

		wireUpper2 := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 2}, true)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:      proto.String("trilu"),
				OpType:    proto.String("Trilu"),
				Input:     []string{"x"},
				Output:    []string{"y"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("upper"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wireUpper2), Options{}); model != nil || !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Trilu upper=2 = %v, %v; want ErrInvalidModel", model, err)
		}

		wireBadK := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", 1, []int64{2, 2}, true),
				makeONNX12ValueInfo("k", 7, []int64{1}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("trilu"), OpType: proto.String("Trilu"), Input: []string{"x", "k"}, Output: []string{"y"}}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wireBadK), Options{}); model != nil || !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Trilu non-scalar k = %v, %v; want ErrInvalidModel", model, err)
		}
	})
}

func int32TensorFixture(t *testing.T, shape []int64, values []int32) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewInt32(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func float16TensorFixture(t *testing.T, shape []int64, bits []uint16) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewFloat16(shape, bits); err != nil {
		t.Fatal(err)
	}

	return out
}

func assertFloat32Bits(t *testing.T, tensor *Tensor, wantShape []int64, wantBits []uint32) {
	t.Helper()
	if tensor.DataType() != Float32 {
		t.Fatalf("dtype = %v, want Float32", tensor.DataType())
	}

	if !slices.Equal(tensor.Shape(), wantShape) {
		t.Fatalf("shape = %v, want %v", tensor.Shape(), wantShape)
	}

	got, err := tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	if len(got) != len(wantBits) {
		t.Fatalf("len = %d, want %d", len(got), len(wantBits))
	}

	for i, v := range got {
		if math.Float32bits(v) != wantBits[i] {
			t.Fatalf("float32[%d] bits = 0x%08x, want 0x%08x", i, math.Float32bits(v), wantBits[i])
		}
	}
}

func assertInt32s(t *testing.T, tensor *Tensor, wantShape []int64, wantValues []int32) {
	t.Helper()
	if tensor.DataType() != Int32 {
		t.Fatalf("dtype = %v, want Int32", tensor.DataType())
	}

	if !slices.Equal(tensor.Shape(), wantShape) {
		t.Fatalf("shape = %v, want %v", tensor.Shape(), wantShape)
	}

	got, err := tensor.Int32Values()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(got, wantValues) {
		t.Fatalf("int32 values = %v, want %v", got, wantValues)
	}
}

func assertFloat16Bits(t *testing.T, tensor *Tensor, wantShape []int64, wantBits []uint16) {
	t.Helper()
	if tensor.DataType() != Float16 {
		t.Fatalf("dtype = %v, want Float16", tensor.DataType())
	}

	if !slices.Equal(tensor.Shape(), wantShape) {
		t.Fatalf("shape = %v, want %v", tensor.Shape(), wantShape)
	}

	got, err := tensor.Float16Values()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(got, wantBits) {
		t.Fatalf("float16 bits = %#x, want %#x", got, wantBits)
	}
}

func TestCast5x5MatrixAndSaturateAndCorpus(t *testing.T) {
	onnxType := func(dt DataType) int32 {
		switch dt {
		case Float32:
			return 1
		case Int32:
			return 6
		case Int64:
			return 7
		case Bool:
			return 9
		case Float16:
			return 10
		default:
			t.Fatalf("unexpected dt %v", dt)
			return 0
		}
	}

	runCastCase := func(opset int64, src *Tensor, dstType DataType, attrs ...*onnxpb.AttributeProto) *Tensor {
		t.Helper()
		allAttrs := []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxType(dstType)))}}
		allAttrs = append(allAttrs, attrs...)
		wire := makeONNX12Model(
			opset,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", onnxType(src.DataType()), nil, false)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", onnxType(dstType), nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"y"}, Attribute: allAttrs}},
		)
		setDynamicRank(wire.Graph.Input[0], src.Rank())
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{"x": src}, RunOptions{})
		if err != nil {
			t.Fatalf("Cast(%v -> %v) err = %v", src.DataType(), dstType, err)
		}

		return out[0].Tensor
	}

	// Full 5x5 matrix across {Float32, Float16, Int64, Int32, Bool}.
	f32In := floatTensor(t, []int64{4}, []float32{0, -1.75, 2.5, 65520})
	f16In := float16TensorFixture(t, []int64{4}, []uint16{0x8000, 0xBF00, 0x4100, 0x7E00}) // -0.0, -1.75, 2.5, NaN
	i64In := intTensor(t, []int64{4}, []int64{0, -3, 7, 1<<32 + 5})
	i32In := int32TensorFixture(t, []int64{4}, []int32{0, -3, 7, 65520})
	bIn := boolTensorFixture(t, []int64{4}, []bool{false, true, true, false})

	t.Run("from_float32", func(t *testing.T) {
		assertFloat32Bits(t, runCastCase(21, floatTensor(t, []int64{2}, []float32{math.Float32frombits(0x80000000), math.Float32frombits(0x7fc00001)}), Float32), []int64{2}, []uint32{0x80000000, 0x7fc00001})
		assertFloat16Bits(t, runCastCase(21, f32In, Float16), []int64{4}, []uint16{0x0000, 0xBF00, 0x4100, 0x7C00})
		assertInt64s(t, runCastCase(21, floatTensor(t, []int64{4}, []float32{0, -1.75, 2.5, 10}), Int64), []int64{4}, []int64{0, -1, 2, 10})
		assertInt32s(t, runCastCase(21, floatTensor(t, []int64{4}, []float32{0, -1.75, 2.5, -42.9}), Int32), []int64{4}, []int32{0, -1, 2, -42})
		assertBools(t, runCastCase(21, floatTensor(t, []int64{4}, []float32{0, math.Float32frombits(0x80000000), -0.5, float32(math.NaN())}), Bool), []int64{4}, []bool{false, false, true, true})
	})

	t.Run("from_float16", func(t *testing.T) {
		assertFloat32Bits(t, runCastCase(21, float16TensorFixture(t, []int64{3}, []uint16{0x8000, 0xBF00, 0x7C00}), Float32), []int64{3}, []uint32{0x80000000, math.Float32bits(-1.75), 0x7F800000})
		assertFloat16Bits(t, runCastCase(21, f16In, Float16), []int64{4}, []uint16{0x8000, 0xBF00, 0x4100, 0x7E00})
		assertInt64s(t, runCastCase(21, float16TensorFixture(t, []int64{3}, []uint16{0x8000, 0xBF00, 0x4100}), Int64), []int64{3}, []int64{0, -1, 2})
		assertInt32s(t, runCastCase(21, float16TensorFixture(t, []int64{3}, []uint16{0x8000, 0xBF00, 0x4100}), Int32), []int64{3}, []int32{0, -1, 2})
		assertBools(t, runCastCase(21, float16TensorFixture(t, []int64{4}, []uint16{0x0000, 0x8000, 0x0001, 0x7E00}), Bool), []int64{4}, []bool{false, false, true, true})
	})

	t.Run("from_int64", func(t *testing.T) {
		assertFloats(t, runCastCase(21, intTensor(t, []int64{3}, []int64{0, -3, 7}), Float32), []int64{3}, []float32{0, -3, 7})
		assertFloat16Bits(t, runCastCase(21, i64In, Float16), []int64{4}, []uint16{0x0000, 0xC200, 0x4700, 0x7C00})
		assertInt64s(t, runCastCase(21, i64In, Int64), []int64{4}, []int64{0, -3, 7, 1<<32 + 5})
		assertInt32s(t, runCastCase(21, i64In, Int32), []int64{4}, []int32{0, -3, 7, 5})
		assertBools(t, runCastCase(21, i64In, Bool), []int64{4}, []bool{false, true, true, true})
	})

	t.Run("from_int32", func(t *testing.T) {
		assertFloats(t, runCastCase(21, i32In, Float32), []int64{4}, []float32{0, -3, 7, 65520})
		assertFloat16Bits(t, runCastCase(21, i32In, Float16), []int64{4}, []uint16{0x0000, 0xC200, 0x4700, 0x7C00})
		assertInt64s(t, runCastCase(21, i32In, Int64), []int64{4}, []int64{0, -3, 7, 65520})
		assertInt32s(t, runCastCase(21, i32In, Int32), []int64{4}, []int32{0, -3, 7, 65520})
		assertBools(t, runCastCase(21, i32In, Bool), []int64{4}, []bool{false, true, true, true})
	})

	t.Run("from_bool", func(t *testing.T) {
		assertFloats(t, runCastCase(21, bIn, Float32), []int64{4}, []float32{0, 1, 1, 0})
		assertFloat16Bits(t, runCastCase(21, bIn, Float16), []int64{4}, []uint16{0x0000, 0x3C00, 0x3C00, 0x0000})
		assertInt64s(t, runCastCase(21, bIn, Int64), []int64{4}, []int64{0, 1, 1, 0})
		assertInt32s(t, runCastCase(21, bIn, Int32), []int64{4}, []int32{0, 1, 1, 0})
		assertBools(t, runCastCase(21, bIn, Bool), []int64{4}, []bool{false, true, true, false})
	})

	t.Run("saturate_opset21_and_empty", func(t *testing.T) {
		sat1 := &onnxpb.AttributeProto{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}
		sat0 := &onnxpb.AttributeProto{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}
		overflow := floatTensor(t, []int64{2}, []float32{70000, -70000})
		assertFloat16Bits(t, runCastCase(21, overflow, Float16, sat1), []int64{2}, []uint16{0x7C00, 0xFC00})
		assertFloat16Bits(t, runCastCase(21, overflow, Float16, sat0), []int64{2}, []uint16{0x7C00, 0xFC00})

		assertFloat16Bits(t, runCastCase(21, floatTensor(t, []int64{0, 3}, nil), Float16), []int64{0, 3}, []uint16{})
		assertInt32s(t, runCastCase(21, intTensor(t, []int64{2, 0}, nil), Int32), []int64{2, 0}, []int32{})
		assertInt32s(t, runCastCase(21, float16TensorFixture(t, nil, []uint16{0xC000}), Int32), []int64{}, []int32{-2})
	})

	t.Run("corpus_test_cast_FLOAT_to_FLOAT16", func(t *testing.T) {
		data, err := os.ReadFile("testdata/corpus/models/test_cast_FLOAT_to_FLOAT16.onnx")
		if err != nil {
			t.Fatal(err)
		}

		sess := modelSession(t, loadedModel(t, data, Options{}))
		inVals := []float32{0, -0.0, 1, -2.5, 0.0001, 65504, 65520, -65520, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 3.25}
		inVals[1] = math.Float32frombits(0x80000000)
		wantBits := make([]uint16, len(inVals))
		for i, v := range inVals {
			wantBits[i] = float32ToFloat16(v)
		}

		out, err := sess.Run(context.Background(), map[string]*Tensor{
			"input": floatTensor(t, []int64{3, 4}, inVals),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloat16Bits(t, out[0].Tensor, []int64{3, 4}, wantBits)
	})
}

func TestShapeAndMovementInt32AndFloat16(t *testing.T) {
	t.Run("constant_of_shape_int32_and_float16", func(t *testing.T) {
		wire := makeONNX12Model(
			17,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("shape", 7, []int64{1}, true)},
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("y_i32", 6, []int64{2, 2}, false),
				makeONNX12ValueInfo("y_f16", 10, []int64{2, 2}, false),
			},
			nil,
			[]*onnxpb.NodeProto{
				{
					Name:   proto.String("cos_i32"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"shape"},
					Output: []string{"y_i32"},
					Attribute: []*onnxpb.AttributeProto{{
						Name: proto.String("value"),
						Type: onnxpb.AttributeProto_TENSOR.Enum(),
						T:    &onnxpb.TensorProto{DataType: proto.Int32(6), Dims: []int64{1}, Int32Data: []int32{-9}},
					}},
				},
				{
					Name:   proto.String("cos_f16"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"shape"},
					Output: []string{"y_f16"},
					Attribute: []*onnxpb.AttributeProto{{
						Name: proto.String("value"),
						Type: onnxpb.AttributeProto_TENSOR.Enum(),
						T:    &onnxpb.TensorProto{DataType: proto.Int32(10), Dims: []int64{1}, Int32Data: []int32{0x3C00}},
					}},
				},
			},
		)
		wire.Graph.Input[0].Type.GetTensorType().Shape = &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}}}}
		wire.Graph.Output[0].Type.GetTensorType().Shape = nil
		wire.Graph.Output[1].Type.GetTensorType().Shape = nil

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{
			"shape": intTensor(t, []int64{2}, []int64{2, 2}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt32s(t, out[0].Tensor, []int64{2, 2}, []int32{-9, -9, -9, -9})
		assertFloat16Bits(t, out[1].Tensor, []int64{2, 2}, []uint16{0x3C00, 0x3C00, 0x3C00, 0x3C00})
	})

	t.Run("identity_shape_size_reshape_flatten_transpose_squeeze_unsqueeze_gather_concat_slice_expand_pad_trilu", func(t *testing.T) {
		// Exercises the full shape/data-movement pipeline on Int32 and Float16 with dynamic inputs
		// so both runtime execution and static planning are covered.
		runPipeline := func(elemType int32, inTensor, padVal *Tensor, checkReshape func(*Tensor), checkExpand func(*Tensor), checkPad func(*Tensor), checkTrilu func(*Tensor)) {
			wire := makeONNX12Model(
				21,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("x", elemType, []int64{2, 2}, true),
					makeONNX12ValueInfo("pad_val", elemType, []int64{}, true),
				},
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("id_out", elemType, []int64{2, 2}, true),
					makeONNX12ValueInfo("shape_out", 7, []int64{2}, true),
					makeONNX12ValueInfo("size_out", 7, []int64{}, true),
					makeONNX12ValueInfo("reshaped_out", elemType, []int64{8}, true),
					makeONNX12ValueInfo("expand_out", elemType, []int64{2, 2, 2}, true),
					makeONNX12ValueInfo("pad_out", elemType, []int64{3, 3}, true),
					makeONNX12ValueInfo("trilu_out", elemType, []int64{2, 2}, true),
				},
				[]*onnxpb.TensorProto{
					int64Init("target_8", []int64{1}, []int64{8}),
					int64Init("axes_0", []int64{1}, []int64{0}),
					int64Init("idx_1", []int64{1}, []int64{1}),
					int64Init("starts", []int64{1}, []int64{0}),
					int64Init("ends", []int64{1}, []int64{2}),
					int64Init("expand_shape", []int64{3}, []int64{2, 2, 2}),
					int64Init("pads", []int64{4}, []int64{0, 1, 1, 0}),
				},
				[]*onnxpb.NodeProto{
					{Name: proto.String("id"), OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"id_out"}},
					{Name: proto.String("shp"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"shape_out"}},
					{Name: proto.String("sz"), OpType: proto.String("Size"), Input: []string{"x"}, Output: []string{"size_out"}},
					{Name: proto.String("tr"), OpType: proto.String("Transpose"), Input: []string{"x"}, Output: []string{"xt"}},
					{Name: proto.String("unsq"), OpType: proto.String("Unsqueeze"), Input: []string{"xt", "axes_0"}, Output: []string{"xu"}},
					{Name: proto.String("sq"), OpType: proto.String("Squeeze"), Input: []string{"xu", "axes_0"}, Output: []string{"xs"}},
					{Name: proto.String("fl"), OpType: proto.String("Flatten"), Input: []string{"xs"}, Output: []string{"xf"}},
					{Name: proto.String("cat"), OpType: proto.String("Concat"), Input: []string{"xf", "xf"}, Output: []string{"xc"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{Name: proto.String("gat"), OpType: proto.String("Gather"), Input: []string{"xc", "idx_1"}, Output: []string{"xg"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: []string{"xg", "starts", "ends"}, Output: []string{"xsl"}},
					{Name: proto.String("rsh"), OpType: proto.String("Reshape"), Input: []string{"xc", "target_8"}, Output: []string{"reshaped_out"}},
					{Name: proto.String("exp"), OpType: proto.String("Expand"), Input: []string{"xsl", "expand_shape"}, Output: []string{"expand_out"}},
					{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads", "pad_val"}, Output: []string{"pad_out"}},
					{Name: proto.String("trilu"), OpType: proto.String("Trilu"), Input: []string{"x"}, Output: []string{"trilu_out"}},
				},
			)
			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			out, err := sess.Run(context.Background(), map[string]*Tensor{
				"x":       inTensor,
				"pad_val": padVal,
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			assertInt64s(t, out[1].Tensor, []int64{2}, []int64{2, 2})
			assertInt64s(t, out[2].Tensor, []int64{}, []int64{4})
			checkReshape(out[3].Tensor)
			checkExpand(out[4].Tensor)
			checkPad(out[5].Tensor)
			checkTrilu(out[6].Tensor)
		}

		runPipeline(
			6,
			int32TensorFixture(t, []int64{2, 2}, []int32{1, 2, 3, 4}),
			int32TensorFixture(t, nil, []int32{9}),
			func(got *Tensor) { assertInt32s(t, got, []int64{8}, []int32{1, 3, 2, 4, 1, 3, 2, 4}) },
			func(got *Tensor) { assertInt32s(t, got, []int64{2, 2, 2}, []int32{2, 4, 2, 4, 2, 4, 2, 4}) },
			func(got *Tensor) { assertInt32s(t, got, []int64{3, 3}, []int32{9, 1, 2, 9, 3, 4, 9, 9, 9}) },
			func(got *Tensor) { assertInt32s(t, got, []int64{2, 2}, []int32{1, 2, 0, 4}) },
		)

		runPipeline(
			10,
			float16TensorFixture(t, []int64{2, 2}, []uint16{0x3C00, 0x4000, 0x4200, 0x4400}),
			float16TensorFixture(t, nil, []uint16{0x4880}), // 9.0
			func(got *Tensor) {
				assertFloat16Bits(t, got, []int64{8}, []uint16{0x3C00, 0x4200, 0x4000, 0x4400, 0x3C00, 0x4200, 0x4000, 0x4400})
			},
			func(got *Tensor) {
				assertFloat16Bits(t, got, []int64{2, 2, 2}, []uint16{0x4000, 0x4400, 0x4000, 0x4400, 0x4000, 0x4400, 0x4000, 0x4400})
			},
			func(got *Tensor) {
				assertFloat16Bits(t, got, []int64{3, 3}, []uint16{0x4880, 0x3C00, 0x4000, 0x4880, 0x4200, 0x4400, 0x4880, 0x4880, 0x4880})
			},
			func(got *Tensor) { assertFloat16Bits(t, got, []int64{2, 2}, []uint16{0x3C00, 0x4000, 0x0000, 0x4400}) },
		)
	})
}

func TestZeroExtentKVCacheShapeOperatorsCPU(t *testing.T) {
	wire := makeONNX12Model(
		15,
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("past", 1, []int64{1, 6, 0, 64}, true),
			makeONNX12ValueInfo("cur", 1, []int64{1, 6, 2, 64}, true),
		},
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("cat_empty", 1, nil, false),
			makeONNX12ValueInfo("cat_mixed", 1, nil, false),
			makeONNX12ValueInfo("tr_empty", 1, nil, false),
			makeONNX12ValueInfo("shp_empty", 7, nil, false),
			makeONNX12ValueInfo("sl_from_empty", 1, nil, false),
			makeONNX12ValueInfo("sl_to_empty", 1, nil, false),
			makeONNX12ValueInfo("rsh_empty", 1, nil, false),
			makeONNX12ValueInfo("rsh_inferred_empty", 1, nil, false),
			makeONNX12ValueInfo("exp_empty", 1, nil, false),
		},
		[]*onnxpb.TensorProto{
			int64Init("sl_starts", []int64{1}, []int64{0}),
			int64Init("sl_ends_0", []int64{1}, []int64{0}),
			int64Init("sl_ends_2", []int64{1}, []int64{2}),
			int64Init("sl_axes_2", []int64{1}, []int64{2}),
			int64Init("rsh_target", []int64{3}, []int64{6, 0, 64}),
			int64Init("rsh_inferred_target", []int64{3}, []int64{6, -1, 64}),
			int64Init("exp_target", []int64{4}, []int64{2, 6, 0, 64}),
		},
		[]*onnxpb.NodeProto{
			{
				Name:      proto.String("cat_empty_node"),
				OpType:    proto.String("Concat"),
				Input:     []string{"past", "past"},
				Output:    []string{"cat_empty"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			},
			{
				Name:      proto.String("cat_mixed_node"),
				OpType:    proto.String("Concat"),
				Input:     []string{"past", "cur"},
				Output:    []string{"cat_mixed"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			},
			{
				Name:      proto.String("tr_empty_node"),
				OpType:    proto.String("Transpose"),
				Input:     []string{"past"},
				Output:    []string{"tr_empty"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
			},
			{
				Name:   proto.String("shp_empty_node"),
				OpType: proto.String("Shape"),
				Input:  []string{"past"},
				Output: []string{"shp_empty"},
			},
			{
				Name:   proto.String("sl_from_empty_node"),
				OpType: proto.String("Slice"),
				Input:  []string{"past", "sl_starts", "sl_ends_2", "sl_axes_2"},
				Output: []string{"sl_from_empty"},
			},
			{
				Name:   proto.String("sl_to_empty_node"),
				OpType: proto.String("Slice"),
				Input:  []string{"cur", "sl_starts", "sl_ends_0", "sl_axes_2"},
				Output: []string{"sl_to_empty"},
			},
			{
				Name:      proto.String("rsh_empty_node"),
				OpType:    proto.String("Reshape"),
				Input:     []string{"past", "rsh_target"},
				Output:    []string{"rsh_empty"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("allowzero"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			},
			{
				Name:   proto.String("rsh_inferred_empty_node"),
				OpType: proto.String("Reshape"),
				Input:  []string{"past", "rsh_inferred_target"},
				Output: []string{"rsh_inferred_empty"},
			},
			{
				Name:   proto.String("exp_empty_node"),
				OpType: proto.String("Expand"),
				Input:  []string{"past", "exp_target"},
				Output: []string{"exp_empty"},
			},
		},
	)

	curVals := make([]float32, 1*6*2*64)
	for i := range curVals {
		curVals[i] = float32(i%17) * 0.25
	}

	sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	out, err := sess.Run(context.Background(), map[string]*Tensor{
		"past": floatTensor(t, []int64{1, 6, 0, 64}, nil),
		"cur":  floatTensor(t, []int64{1, 6, 2, 64}, curVals),
	}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertFloats(t, out[0].Tensor, []int64{1, 6, 0, 64}, []float32{})
	assertFloats(t, out[1].Tensor, []int64{1, 6, 2, 64}, curVals)
	assertFloats(t, out[2].Tensor, []int64{1, 0, 6, 64}, []float32{})
	assertInt64s(t, out[3].Tensor, []int64{4}, []int64{1, 6, 0, 64})
	assertFloats(t, out[4].Tensor, []int64{1, 6, 0, 64}, []float32{})
	assertFloats(t, out[5].Tensor, []int64{1, 6, 0, 64}, []float32{})
	assertFloats(t, out[6].Tensor, []int64{6, 0, 64}, []float32{})
	assertFloats(t, out[7].Tensor, []int64{6, 0, 64}, []float32{})
	assertFloats(t, out[8].Tensor, []int64{2, 6, 0, 64}, []float32{})
}
