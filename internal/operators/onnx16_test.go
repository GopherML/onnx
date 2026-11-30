package operators

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/itsmontoya/neuralnetwork/tensor"
	"github.com/itsmontoya/onnx/internal/graph"
	"github.com/itsmontoya/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestONNX16StaticInferenceAndValidation(t *testing.T) {
	registry := planRegistry(t)

	t.Run("cast_inference", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			input    *onnxpb.ValueInfoProto
			outInfo  *onnxpb.ValueInfoProto
			attrs    []*onnxpb.AttributeProto
			wantType tensor.DataType
			wantDims []graph.Dimension
			wantKind error
		}

		tests := []testcase{
			{
				name:     "opset13_float32_to_int64",
				opset:    13,
				input:    planInfo("x", 1, 2, 3),
				outInfo:  untypedOutputInfo("y", 7),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}},
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{fixed(2), fixed(3)},
			},
			{
				name:     "opset17_int64_to_float32_symbolic",
				opset:    17,
				input:    dynamicPlanInfo("x", 7, symDim("B"), fixedDim(4)),
				outInfo:  untypedOutputInfo("y", 1),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, fixed(4)},
			},
			{
				name:    "opset20_saturate_zero_and_scalar",
				opset:   20,
				input:   planInfo("x", 1),
				outInfo: untypedOutputInfo("y", 7),
				attrs: []*onnxpb.AttributeProto{
					{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)},
					{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
				},
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{},
			},
			{
				name:     "opset13_rejects_saturate_attribute",
				opset:    13,
				input:    planInfo("x", 1, 2),
				outInfo:  untypedOutputInfo("y", 7),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}, {Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "opset20_rejects_invalid_saturate",
				opset:    20,
				input:    planInfo("x", 1, 2),
				outInfo:  untypedOutputInfo("y", 7),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}, {Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_missing_to",
				opset:    13,
				input:    planInfo("x", 1, 2),
				outInfo:  untypedOutputInfo("y", 1),
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_nonpositive_to",
				opset:    17,
				input:    planInfo("x", 1, 2),
				outInfo:  untypedOutputInfo("y", 1),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_unsupported_to_float16",
				opset:    20,
				input:    planInfo("x", 1, 2),
				outInfo:  untypedOutputInfo("y", 1),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(10)}},
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "rejects_declared_output_type_mismatch",
				opset:    17,
				input:    planInfo("x", 1, 2),
				outInfo:  untypedOutputInfo("y", 1),
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}},
				wantKind: graph.ErrInvalidModel,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:   proto.String("cast_" + tt.name),
						Input:  []*onnxpb.ValueInfoProto{tt.input},
						Output: []*onnxpb.ValueInfoProto{tt.outInfo},
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"y"}, Attribute: tt.attrs},
						},
					},
				}

				built, err := graph.Build(context.Background(), wire, 1024, graph.Limits{})
				if err != nil {
					if tt.wantKind != nil && errors.Is(err, tt.wantKind) {
						return
					}

					t.Fatalf("graph.Build: %v", err)
				}

				plan, err := Compile(context.Background(), built, registry, Limits{})
				if tt.wantKind != nil {
					if !errors.Is(err, tt.wantKind) {
						t.Fatalf("Compile error = %v, want %v", err, tt.wantKind)
					}

					return
				}

				if err != nil {
					t.Fatalf("Compile: %v", err)
				}

				out := plan.Values()[plan.Steps()[0].Outputs[0]].Info
				if out.DataType != tt.wantType || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
					t.Fatalf("inferred = (%v, %v, %+v), want (%v, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantType, tt.wantDims)
				}
			})
		}
	})

	t.Run("pad_inference", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			inits    []*onnxpb.TensorProto
			nodeIn   []string
			attrs    []*onnxpb.AttributeProto
			outElem  int32
			wantType tensor.DataType
			wantDims []graph.Dimension
			wantKind error
		}

		tests := []testcase{
			{
				name:     "opset13_constant_fixed_negative_pad",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 5)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{1, -1, 2, 0})},
				nodeIn:   []string{"x", "pads"},
				outElem:  1,
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(6), fixed(4)},
			},
			{
				name:   "opset17_reflect_with_empty_const_slot",
				opset:  17,
				inputs: []*onnxpb.ValueInfoProto{planInfo("x", 7, 4, 6)},
				inits:  []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{1, 2, 1, 0})},
				nodeIn: []string{"x", "pads", ""},
				attrs: []*onnxpb.AttributeProto{
					{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("reflect")},
				},
				outElem:  7,
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{fixed(6), fixed(8)},
			},
			{
				name:   "opset20_schema18_axes_symbolic_unlisted",
				opset:  20,
				inputs: []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("B"), fixedDim(4), fixedDim(8))},
				inits: []*onnxpb.TensorProto{
					int64Initializer("pads", []int64{2}, []int64{1, 2}),
					int64Initializer("axes", []int64{1}, []int64{-1}),
				},
				nodeIn:   []string{"x", "pads", "", "axes"},
				outElem:  1,
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, fixed(4), fixed(11)},
			},
			{
				name:     "opset13_rejects_axes_input",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{2}, []int64{1, 1}), int64Initializer("axes", []int64{1}, []int64{0})},
				nodeIn:   []string{"x", "pads", "", "axes"},
				outElem:  1,
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "rejects_wrap_mode_unsupported",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{2}, []int64{1, 1})},
				nodeIn:   []string{"x", "pads"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("wrap")}},
				outElem:  1,
				wantKind: graph.ErrUnsupported,
			},
			{
				name:     "rejects_unknown_mode_invalid",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{2}, []int64{1, 1})},
				nodeIn:   []string{"x", "pads"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("circular")}},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_const_dtype_mismatch",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{2}, []int64{1, 1}), int64Initializer("cv", nil, []int64{2})},
				nodeIn:   []string{"x", "pads", "cv"},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_const_non_scalar",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{2}, []int64{1, 1}), floatInitializer("cv", []int64{1}, []float32{2})},
				nodeIn:   []string{"x", "pads", "cv"},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_duplicate_axes",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{1, 1, 1, 1}), int64Initializer("axes", []int64{2}, []int64{0, -2})},
				nodeIn:   []string{"x", "pads", "", "axes"},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_negative_out_dim",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{2}, []int64{-2, -2})},
				nodeIn:   []string{"x", "pads"},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_reflect_dim_lt_2",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{1, 0, 1, 0})},
				nodeIn:   []string{"x", "pads"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("reflect")}},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_edge_dim_0",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 0, 4)},
				inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{0, 0, 1, 0})},
				nodeIn:   []string{"x", "pads"},
				attrs:    []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("edge")}},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("pad_" + tt.name),
						Input:       tt.inputs,
						Initializer: tt.inits,
						Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", tt.outElem)},
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: tt.nodeIn, Output: []string{"y"}, Attribute: tt.attrs},
						},
					},
				}

				built, err := graph.Build(context.Background(), wire, 1024, graph.Limits{})
				if err != nil {
					t.Fatalf("graph.Build: %v", err)
				}

				plan, err := Compile(context.Background(), built, registry, Limits{})
				if tt.wantKind != nil {
					if !errors.Is(err, tt.wantKind) {
						t.Fatalf("Compile error = %v, want %v", err, tt.wantKind)
					}

					return
				}

				if err != nil {
					t.Fatalf("Compile: %v", err)
				}

				out := plan.Values()[plan.Steps()[0].Outputs[0]].Info
				if out.DataType != tt.wantType || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
					t.Fatalf("inferred = (%v, %v, %+v), want (%v, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantType, tt.wantDims)
				}
			})
		}
	})

	t.Run("expand_inference", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			inits    []*onnxpb.TensorProto
			outElem  int32
			wantType tensor.DataType
			wantDims []graph.Dimension
			wantKind error
		}

		tests := []testcase{
			{
				name:     "opset13_multidirectional_broadcast",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 1)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{3}, []int64{2, 1, 6})},
				outElem:  1,
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(2), fixed(3), fixed(6)},
			},
			{
				name:     "opset17_empty_broadcast_zero_and_one",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 7, 0, 1)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{3}, []int64{4, 1, 5})},
				outElem:  7,
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{fixed(4), fixed(0), fixed(5)},
			},
			{
				name:     "opset20_scalar_to_2d",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, 3})},
				outElem:  1,
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(2), fixed(3)},
			},
			{
				name:     "dynamic_shape_known_len_infers_rank",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 1), planInfo("s", 7, 4)},
				outElem:  1,
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{{}, {}, {}, {}},
			},
			{
				name:     "rejects_negative_shape",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, -1})},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_incompatible_zero_and_three",
				opset:    17,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 0)},
				inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{3})},
				outElem:  1,
				wantKind: graph.ErrInvalidModel,
			},
			{
				name:     "rejects_non_int64_shape",
				opset:    20,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3)},
				inits:    []*onnxpb.TensorProto{floatInitializer("s", []int64{1}, []float32{3})},
				outElem:  1,
				wantKind: graph.ErrUnsupported,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("expand_" + tt.name),
						Input:       tt.inputs,
						Initializer: tt.inits,
						Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", tt.outElem)},
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("expand"), OpType: proto.String("Expand"), Input: []string{"x", "s"}, Output: []string{"y"}},
						},
					},
				}

				built, err := graph.Build(context.Background(), wire, 1024, graph.Limits{})
				if err != nil {
					t.Fatalf("graph.Build: %v", err)
				}

				plan, err := Compile(context.Background(), built, registry, Limits{})
				if tt.wantKind != nil {
					if !errors.Is(err, tt.wantKind) {
						t.Fatalf("Compile error = %v, want %v", err, tt.wantKind)
					}

					return
				}

				if err != nil {
					t.Fatalf("Compile: %v", err)
				}

				out := plan.Values()[plan.Steps()[0].Outputs[0]].Info
				if out.DataType != tt.wantType || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
					t.Fatalf("inferred = (%v, %v, %+v), want (%v, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantType, tt.wantDims)
				}
			})
		}
	})
}

func TestResolvePadAndExpandRules(t *testing.T) {
	if _, err := ResolvePadAxis(5, math.MaxInt64, 1, "constant"); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected overflow ErrInvalidModel, got %v", err)
	}

	if _, err := ResolvePadAxis(5, math.MinInt64, -1, "constant"); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected negative underflow ErrInvalidModel, got %v", err)
	}

	outDim, err := ResolvePadAxis(5, math.MaxInt64, -math.MaxInt64, "constant")
	if err != nil || outDim != 5 {
		t.Fatalf("opposite-sign cancel = (%d, %v), want (5, nil)", outDim, err)
	}

	outShape, err := ResolveExpandShape([]int64{0, 1}, []int64{2, 0, 4})
	if err != nil || !slices.Equal(outShape, []int64{2, 0, 4}) {
		t.Fatalf("ResolveExpandShape = (%v, %v), want ([2 0 4], nil)", outShape, err)
	}
}
