package operators

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/itsmontoya/neuralnetwork/tensor"
	"github.com/itsmontoya/onnx/internal/graph"
	"github.com/itsmontoya/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func int64Initializer(name string, shape []int64, values []int64) (out *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(7),
		Dims:      shape,
		Int64Data: values,
	}
}

func floatInitializer(name string, shape []int64, values []float32) (out *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(1),
		Dims:      shape,
		FloatData: values,
	}
}

func dynamicPlanInfo(name string, dataType int32, dims ...*onnxpb.TensorShapeProto_Dimension) (out *onnxpb.ValueInfoProto) {
	var info onnxpb.ValueInfoProto
	info.Name = proto.String(name)
	info.Type = &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
		ElemType: proto.Int32(dataType),
		Shape:    &onnxpb.TensorShapeProto{Dim: dims},
	}}}
	return &info
}

func fixedDim(v int64) (out *onnxpb.TensorShapeProto_Dimension) {
	return &onnxpb.TensorShapeProto_Dimension{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: v}}
}

func symDim(s string) (out *onnxpb.TensorShapeProto_Dimension) {
	return &onnxpb.TensorShapeProto_Dimension{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: s}}
}

func unknownDim() (out *onnxpb.TensorShapeProto_Dimension) {
	return &onnxpb.TensorShapeProto_Dimension{}
}

func untypedOutputInfo(name string, elemType int32) (out *onnxpb.ValueInfoProto) {
	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
			ElemType: proto.Int32(elemType),
		}}},
	}
}

func TestONNX15StaticInferenceAndValidation(t *testing.T) {
	registry := planRegistry(t)

	t.Run("slice_inference", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			inits    []*onnxpb.TensorProto
			nodeIn   []string
			wantType tensor.DataType
			wantDims []graph.Dimension
			wantKind error
		}

		tests := []testcase{
			{
				name:     "opset13_fixed_default_axes_steps",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 8)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{1}), int64Initializer("e", []int64{1}, []int64{3})},
				nodeIn:   []string{"x", "s", "e"},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(2), fixed(8)},
			},
			{
				name:   "opset17_symbolic_batch_slice_axis1",
				opset:  17,
				inputs: []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 7, symDim("N"), fixedDim(8))},
				inits: []*onnxpb.TensorProto{
					int64Initializer("s", []int64{1}, []int64{1}),
					int64Initializer("e", []int64{1}, []int64{7}),
					int64Initializer("a", []int64{1}, []int64{-1}),
					int64Initializer("st", []int64{1}, []int64{2}),
				},
				nodeIn:   []string{"x", "s", "e", "a", "st"},
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "N"}, fixed(3)},
			},
			{
				name:   "opset20_min_max_int64_reverse",
				opset:  20,
				inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 5, 3)},
				inits: []*onnxpb.TensorProto{
					int64Initializer("s", []int64{1}, []int64{math.MaxInt64}),
					int64Initializer("e", []int64{1}, []int64{math.MinInt64}),
					int64Initializer("a", []int64{1}, []int64{0}),
					int64Initializer("st", []int64{1}, []int64{-1}),
				},
				nodeIn:   []string{"x", "s", "e", "a", "st"},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(5), fixed(3)},
			},
			{
				name:   "dynamic_axes_keeps_rank_only",
				opset:  13,
				inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 8), planInfo("a", 7, 1)},
				inits: []*onnxpb.TensorProto{
					int64Initializer("s", []int64{1}, []int64{0}),
					int64Initializer("e", []int64{1}, []int64{2}),
				},
				nodeIn:   []string{"x", "s", "e", "a"},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{{}, {}},
			},
			{
				name:   "empty_slot_axes_with_steps",
				opset:  17,
				inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 6, 4)},
				inits: []*onnxpb.TensorProto{
					int64Initializer("s", []int64{1}, []int64{0}),
					int64Initializer("e", []int64{1}, []int64{6}),
					int64Initializer("st", []int64{1}, []int64{2}),
				},
				nodeIn:   []string{"x", "s", "e", "", "st"},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(3), fixed(4)},
			},
			{
				name:     "reject_scalar_data",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{0}, nil), int64Initializer("e", []int64{0}, nil)},
				nodeIn:   []string{"x", "s", "e"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "reject_zero_step",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{0}), int64Initializer("e", []int64{1}, []int64{2}), int64Initializer("a", []int64{1}, []int64{0}), int64Initializer("st", []int64{1}, []int64{0})},
				nodeIn:   []string{"x", "s", "e", "a", "st"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "reject_duplicate_normalized_axes",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{0, 0}), int64Initializer("e", []int64{2}, []int64{2, 2}), int64Initializer("a", []int64{2}, []int64{1, -1})},
				nodeIn:   []string{"x", "s", "e", "a"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "reject_out_of_range_axis",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{0}), int64Initializer("e", []int64{1}, []int64{2}), int64Initializer("a", []int64{1}, []int64{1})},
				nodeIn:   []string{"x", "s", "e", "a"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "reject_float_starts",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{floatInitializer("s", []int64{1}, []float32{0}), int64Initializer("e", []int64{1}, []int64{2})},
				nodeIn:   []string{"x", "s", "e"},
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "reject_rank2_starts",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{1, 1}, []int64{0}), int64Initializer("e", []int64{1}, []int64{2})},
				nodeIn:   []string{"x", "s", "e"},
				wantKind: graph.ErrInvalidModel,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				outElemType := int32(1)
				if tt.wantType == tensor.Int64 {
					outElemType = 7
				}

				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("slice_" + tt.name),
						Input:       tt.inputs,
						Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", outElemType)},
						Initializer: tt.inits,
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("slice"), OpType: proto.String("Slice"), Input: tt.nodeIn, Output: []string{"y"}},
						},
					},
				}

				plan, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
				if tt.wantKind != nil {
					if !errors.Is(err, tt.wantKind) {
						t.Fatalf("Compile error = %v, want %v", err, tt.wantKind)
					}

					return
				}

				if err != nil {
					t.Fatal(err)
				}

				val, ok := plan.Value("y")
				if !ok || val.Info.DataType != tt.wantType || !val.Info.ShapeKnown || len(val.Info.Dimensions) != len(tt.wantDims) {
					t.Fatalf("unexpected inferred value: %+v", val.Info)
				}

				for axis, dim := range tt.wantDims {
					if val.Info.Dimensions[axis] != dim {
						t.Fatalf("axis %d = %+v, want %+v", axis, val.Info.Dimensions[axis], dim)
					}
				}
			})
		}
	})

	t.Run("split_inference", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			inits    []*onnxpb.TensorProto
			nodeIn   []string
			outputs  []string
			attrs    []*onnxpb.AttributeProto
			wantDims [][]graph.Dimension
			wantKind error
		}

		tests := []testcase{
			{
				name:     "opset13_even_split",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 6)},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", "y1", "y2"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
				wantDims: [][]graph.Dimension{{fixed(2), fixed(2)}, {fixed(2), fixed(2)}, {fixed(2), fixed(2)}},
			},
			{
				name:     "opset17_explicit_split",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 7, 7, 3)},
				inits:    []*onnxpb.TensorProto{int64Initializer("sp", []int64{3}, []int64{2, 0, 5})},
				nodeIn:   []string{"x", "sp"},
				outputs:  []string{"y0", "y1", "y2"},
				wantDims: [][]graph.Dimension{{fixed(2), fixed(3)}, {fixed(0), fixed(3)}, {fixed(5), fixed(3)}},
			},
			{
				name:     "opset20_num_outputs_uneven",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 7, 4)},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", "y1", "y2"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}},
				wantDims: [][]graph.Dimension{{fixed(3), fixed(4)}, {fixed(3), fixed(4)}, {fixed(1), fixed(4)}},
			},
			{
				name:     "opset20_dynamic_axis_unknown_split_dims",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, unknownDim(), fixedDim(4))},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", "y1"},
				wantDims: [][]graph.Dimension{{{}, fixed(4)}, {{}, fixed(4)}},
			},
			{
				name:     "opset13_uneven_rejected",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 5)},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", "y1"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "opset13_num_outputs_attr_unsupported",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", "y1"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "opset20_split_and_num_outputs_rejected",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("sp", []int64{2}, []int64{2, 2})},
				nodeIn:   []string{"x", "sp"},
				outputs:  []string{"y0", "y1"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "opset20_num_outputs_mismatch_rejected",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", "y1"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "split_negative_entry_rejected",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("sp", []int64{2}, []int64{-1, 5})},
				nodeIn:   []string{"x", "sp"},
				outputs:  []string{"y0", "y1"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "split_sum_mismatch_rejected",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("sp", []int64{2}, []int64{2, 3})},
				nodeIn:   []string{"x", "sp"},
				outputs:  []string{"y0", "y1"},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "split_empty_output_slot_rejected",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				nodeIn:   []string{"x"},
				outputs:  []string{"y0", ""},
				wantKind: graph.ErrInvalidModel,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				outElem := int32(1)
				if len(tt.inputs) > 0 && tt.inputs[0].GetType().GetTensorType().GetElemType() == 7 {
					outElem = 7
				}

				var outInfos []*onnxpb.ValueInfoProto
				for _, name := range tt.outputs {
					if name != "" {
						outInfos = append(outInfos, untypedOutputInfo(name, outElem))
					}
				}

				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("split_" + tt.name),
						Input:       tt.inputs,
						Output:      outInfos,
						Initializer: tt.inits,
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("split"), OpType: proto.String("Split"), Input: tt.nodeIn, Output: tt.outputs, Attribute: tt.attrs},
						},
					},
				}

				plan, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
				if tt.wantKind != nil {
					if !errors.Is(err, tt.wantKind) {
						t.Fatalf("Compile error = %v, want %v", err, tt.wantKind)
					}

					return
				}

				if err != nil {
					t.Fatal(err)
				}

				for slot, name := range tt.outputs {
					val, ok := plan.Value(name)
					if !ok || !val.Info.ShapeKnown || len(val.Info.Dimensions) != len(tt.wantDims[slot]) {
						t.Fatalf("slot %d value = %+v", slot, val.Info)
					}

					for axis, dim := range tt.wantDims[slot] {
						if val.Info.Dimensions[axis] != dim {
							t.Fatalf("slot %d axis %d = %+v, want %+v", slot, axis, val.Info.Dimensions[axis], dim)
						}
					}
				}
			})
		}
	})

	t.Run("constant_of_shape_inference", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			inits    []*onnxpb.TensorProto
			attrs    []*onnxpb.AttributeProto
			limits   Limits
			wantType tensor.DataType
			wantDims []graph.Dimension
			wantKind error
		}

		tests := []testcase{
			{
				name:     "default_float32_from_constant_shape",
				opset:    13,
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, 3})},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(2), fixed(3)},
			},
			{
				name:     "int64_value_scalar_output_from_empty_shape",
				opset:    17,
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{0}, nil)},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: int64Initializer("v", nil, []int64{42})}},
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{},
			},
			{
				name:     "dynamic_shape_known_rank",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("s", 7, 3)},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: floatInitializer("v", []int64{1}, []float32{3.5})}},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{{}, {}, {}},
			},
			{
				name:     "reject_negative_shape_dim",
				opset:    13,
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, -1})},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "reject_value_len_2",
				opset:    13,
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{2})},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: floatInitializer("v", []int64{2}, []float32{1, 2})}},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "reject_float32_shape_input",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("s", 1, 2)},
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "reject_rank2_shape_input",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("s", 7, 1, 2)},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "enforce_max_tensor_bytes",
				opset:    20,
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{1024, 1024})},
				limits:   Limits{MaxTensorBytes: 1024},
				wantKind: graph.ErrLimit,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				outElem := int32(1)
				if tt.wantType == tensor.Int64 {
					outElem = 7
				}

				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("cos_" + tt.name),
						Input:       tt.inputs,
						Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", outElem)},
						Initializer: tt.inits,
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("cos"), OpType: proto.String("ConstantOfShape"), Input: []string{"s"}, Output: []string{"y"}, Attribute: tt.attrs},
						},
					},
				}

				plan, err := Compile(context.Background(), builtGraph(t, wire), registry, tt.limits)
				if tt.wantKind != nil {
					if !errors.Is(err, tt.wantKind) {
						t.Fatalf("Compile error = %v, want %v", err, tt.wantKind)
					}

					return
				}

				if err != nil {
					t.Fatal(err)
				}

				val, ok := plan.Value("y")
				if !ok || val.Info.DataType != tt.wantType || !val.Info.ShapeKnown || len(val.Info.Dimensions) != len(tt.wantDims) {
					t.Fatalf("unexpected inferred value: %+v", val.Info)
				}

				for axis, dim := range tt.wantDims {
					if val.Info.Dimensions[axis] != dim {
						t.Fatalf("axis %d = %+v, want %+v", axis, val.Info.Dimensions[axis], dim)
					}
				}
			})
		}
	})
}
