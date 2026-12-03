package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/itsmontoya/neuralnetwork/tensor"
	"github.com/itsmontoya/onnx/internal/onnxpb"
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
