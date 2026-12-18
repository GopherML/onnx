package operators

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func Test_ShapePlanner_CompilePaths(t *testing.T) {
	registry := planRegistry(t)

	type testcase struct {
		name     string
		opset    int64
		op       string
		inputs   []*onnxpb.ValueInfoProto
		inits    []*onnxpb.TensorProto
		nodeIn   []string
		outElem  int32
		attrs    []*onnxpb.AttributeProto
		limits   Limits
		wantType tensor.DataType
		wantDims []graph.Dimension
		wantErr  error
	}

	tests := []testcase{
		{
			name:     "size_scalar",
			opset:    13,
			op:       "Size",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4)},
			nodeIn:   []string{"x"},
			outElem:  7,
			wantType: tensor.Int64,
			wantDims: []graph.Dimension{},
		},
		{
			name:     "shape_opset15_start_end",
			opset:    15,
			op:       "Shape",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4, 5)},
			nodeIn:   []string{"x"},
			outElem:  7,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}, {Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
			wantType: tensor.Int64,
			wantDims: []graph.Dimension{fixed(2)},
		},
		{
			name:     "flatten_default_axis",
			opset:    13,
			op:       "Flatten",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4)},
			nodeIn:   []string{"x"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(12)},
		},
		{
			name:     "flatten_negative_axis",
			opset:    13,
			op:       "Flatten",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4)},
			nodeIn:   []string{"x"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(6), fixed(4)},
		},
		{
			name:    "flatten_invalid_axis",
			opset:   13,
			op:      "Flatten",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(5)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "flatten_unknown_shape",
			opset:    13,
			op:       "Flatten",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			nodeIn:   []string{"x"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{{}, {}},
		},
		{
			name:     "transpose_default_reverse_and_unknown_with_perm",
			opset:    13,
			op:       "Transpose",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4)},
			nodeIn:   []string{"x"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(4), fixed(3), fixed(2)},
		},
		{
			name:     "transpose_unknown_input_with_perm",
			opset:    13,
			op:       "Transpose",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			nodeIn:   []string{"x"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{{}, {}},
		},
		{
			name:    "transpose_perm_invalid_rank",
			opset:   13,
			op:      "Transpose",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 2}}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "reshape_allowzero_1",
			opset:    14,
			op:       "Reshape",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 0, 3)},
			inits:    []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{0, 5})},
			nodeIn:   []string{"x", "s"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("allowzero"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(0), fixed(5)},
		},
		{
			name:    "reshape_allowzero_1_with_inferred",
			opset:   14,
			op:      "Reshape",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 0, 3)},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{0, -1})},
			nodeIn:  []string{"x", "s"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("allowzero"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "reshape_invalid_allowzero",
			opset:   14,
			op:      "Reshape",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{3, 2})},
			nodeIn:  []string{"x", "s"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("allowzero"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "reshape_dynamic_shape_known_rank",
			opset:    14,
			op:       "Reshape",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("s", 7, 3)},
			nodeIn:   []string{"x", "s"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{{}, {}, {}},
		},
		{
			name:     "squeeze_opset11_attr",
			opset:    11,
			op:       "Squeeze",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 1)},
			nodeIn:   []string{"x"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, -1}}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(3)},
		},
		{
			name:     "squeeze_opset13_omitted_axes",
			opset:    13,
			op:       "Squeeze",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4, 1)},
			nodeIn:   []string{"x"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(4)},
		},
		{
			name:    "squeeze_nonunit_error",
			opset:   13,
			op:      "Squeeze",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 1)},
			inits:   []*onnxpb.TensorProto{int64Initializer("axes", []int64{1}, []int64{0})},
			nodeIn:  []string{"x", "axes"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "unsqueeze_opset13_axes_input",
			opset:    13,
			op:       "Unsqueeze",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:    []*onnxpb.TensorProto{int64Initializer("axes", []int64{2}, []int64{0, 3})},
			nodeIn:   []string{"x", "axes"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(1), fixed(2), fixed(3), fixed(1)},
		},
		{
			name:    "unsqueeze_unknown_input_duplicate_axes",
			opset:   13,
			op:      "Unsqueeze",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			inits:   []*onnxpb.TensorProto{int64Initializer("axes", []int64{2}, []int64{1, 1})},
			nodeIn:  []string{"x", "axes"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "gather_valid",
			opset:    13,
			op:       "Gather",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 5)},
			inits:    []*onnxpb.TensorProto{int64Initializer("idx", []int64{2, 2}, []int64{0, 1, 2, -1})},
			nodeIn:   []string{"x", "idx"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(4), fixed(2), fixed(2)},
		},
		{
			name:    "gather_index_out_of_bounds",
			opset:   13,
			op:      "Gather",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 5)},
			inits:   []*onnxpb.TensorProto{int64Initializer("idx", []int64{1}, []int64{3})},
			nodeIn:  []string{"x", "idx"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "gather_invalid_axis",
			opset:   13,
			op:      "Gather",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 5), planInfo("idx", 7, 1)},
			nodeIn:  []string{"x", "idx"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(5)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "concat_valid_and_symbolic",
			opset:    13,
			op:       "Concat",
			inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("a", 1, symDim("N"), fixedDim(2)), planInfo("b", 1, 4, 3)},
			nodeIn:   []string{"a", "b"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(4), fixed(5)},
		},
		{
			name:     "concat_all_unknown_shapes",
			opset:    13,
			op:       "Concat",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a_raw", 1, 2, 2), planInfo("b_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			nodeIn:   []string{"a", "b"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantType: tensor.Float32,
		},
		{
			name:     "concat_second_unknown_shape",
			opset:    13,
			op:       "Concat",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("b_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("a", 1, 2, 2)},
			nodeIn:   []string{"a", "b"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), {}},
		},
		{
			name:    "concat_ranks_differ",
			opset:   13,
			op:      "Concat",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 3), planInfo("b", 1, 2)},
			nodeIn:  []string{"a", "b"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "concat_non_axis_dims_differ",
			opset:   13,
			op:      "Concat",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 3), planInfo("b", 1, 2, 4)},
			nodeIn:  []string{"a", "b"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "concat_invalid_axis",
			opset:   13,
			op:      "Concat",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 3), planInfo("b", 1, 2, 3)},
			nodeIn:  []string{"a", "b"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(5)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "trilu_lower_with_scalar_k",
			opset:    14,
			op:       "Trilu",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 3)},
			inits:    []*onnxpb.TensorProto{int64Initializer("k", []int64{}, []int64{-1})},
			nodeIn:   []string{"x", "k"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("upper"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3), fixed(3)},
		},
		{
			name:    "trilu_invalid_upper",
			opset:   14,
			op:      "Trilu",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("upper"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "trilu_rank_1_error",
			opset:   14,
			op:      "Trilu",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "trilu_non_scalar_k_error",
			opset:   14,
			op:      "Trilu",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 3), planInfo("k", 7, 1)},
			nodeIn:  []string{"x", "k"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "constant_of_shape_bool_and_int32_and_float16",
			opset:   13,
			op:      "ConstantOfShape",
			inputs:  []*onnxpb.ValueInfoProto{},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, 3})},
			nodeIn:  []string{"s"},
			outElem: 9,
			attrs: []*onnxpb.AttributeProto{{
				Name: proto.String("value"),
				Type: onnxpb.AttributeProto_TENSOR.Enum(),
				T:    boolInitializer("v", []int64{1}, []bool{true}),
			}},
			wantType: Bool,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "constant_of_shape_int32",
			opset:   13,
			op:      "ConstantOfShape",
			inputs:  []*onnxpb.ValueInfoProto{},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, 3})},
			nodeIn:  []string{"s"},
			outElem: 6,
			attrs: []*onnxpb.AttributeProto{{
				Name: proto.String("value"),
				Type: onnxpb.AttributeProto_TENSOR.Enum(),
				T:    &onnxpb.TensorProto{DataType: proto.Int32(6), Dims: []int64{1}, Int32Data: []int32{7}},
			}},
			wantType: Int32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "constant_of_shape_float16",
			opset:   13,
			op:      "ConstantOfShape",
			inputs:  []*onnxpb.ValueInfoProto{},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{2}, []int64{2, 3})},
			nodeIn:  []string{"s"},
			outElem: 10,
			attrs: []*onnxpb.AttributeProto{{
				Name: proto.String("value"),
				Type: onnxpb.AttributeProto_TENSOR.Enum(),
				T:    &onnxpb.TensorProto{DataType: proto.Int32(10), Dims: []int64{1}, Int32Data: []int32{0x3c00}},
			}},
			wantType: Float16,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "constant_of_shape_bad_value_length",
			opset:   13,
			op:      "ConstantOfShape",
			inputs:  []*onnxpb.ValueInfoProto{},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{2})},
			nodeIn:  []string{"s"},
			outElem: 1,
			attrs: []*onnxpb.AttributeProto{{
				Name: proto.String("value"),
				Type: onnxpb.AttributeProto_TENSOR.Enum(),
				T:    floatInitializer("v", []int64{2}, []float32{1, 2}),
			}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "constant_of_shape_rank_exceeds_limit",
			opset:   13,
			op:      "ConstantOfShape",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("s", 7, 5)},
			nodeIn:  []string{"s"},
			outElem: 1,
			limits:  Limits{MaxRank: 2},
			wantErr: graph.ErrLimit,
		},
		{
			name:    "pad_wrap_unsupported",
			opset:   18,
			op:      "Pad",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:   []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{1, 1, 1, 1})},
			nodeIn:  []string{"x", "pads"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("wrap")}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "pad_invalid_mode",
			opset:   18,
			op:      "Pad",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:   []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{1, 1, 1, 1})},
			nodeIn:  []string{"x", "pads"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bogus")}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "pad_dynamic_pads_with_axes",
			opset:    18,
			op:       "Pad",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("pads", 7, 2)},
			inits:    []*onnxpb.TensorProto{int64Initializer("axes", []int64{1}, []int64{1})},
			nodeIn:   []string{"x", "pads", "", "axes"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), {}},
		},
		{
			name:     "pad_symbolic_unpadded_axis_preserved",
			opset:    18,
			op:       "Pad",
			inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("N"), fixedDim(3))},
			inits:    []*onnxpb.TensorProto{int64Initializer("pads", []int64{4}, []int64{0, 1, 0, 2})},
			nodeIn:   []string{"x", "pads"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "N"}, fixed(6)},
		},
		{
			name:    "pad_constant_value_mismatch",
			opset:   18,
			op:      "Pad",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("pads", 7, 4), planInfo("cv", 7)},
			nodeIn:  []string{"x", "pads", "cv"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "slice_zero_step_error",
			opset:   13,
			op:      "Slice",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 4)},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{0}), int64Initializer("e", []int64{1}, []int64{2}), int64Initializer("a", []int64{1}, []int64{0}), int64Initializer("st", []int64{1}, []int64{0})},
			nodeIn:  []string{"x", "s", "e", "a", "st"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "slice_control_length_mismatch",
			opset:   13,
			op:      "Slice",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4, 4)},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{0}), int64Initializer("e", []int64{2}, []int64{2, 2})},
			nodeIn:  []string{"x", "s", "e"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "slice_scalar_data_error",
			opset:   13,
			op:      "Slice",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1)},
			inits:   []*onnxpb.TensorProto{int64Initializer("s", []int64{1}, []int64{0}), int64Initializer("e", []int64{1}, []int64{1})},
			nodeIn:  []string{"x", "s", "e"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "cast_to_int32_and_float16",
			opset:   19,
			op:      "Cast",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 6,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(6)},
			},
			wantType: Int32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "cast_to_float16",
			opset:   19,
			op:      "Cast",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 10,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(10)},
			},
			wantType: Float16,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var nodes []*onnxpb.NodeProto
			for _, in := range tt.inputs {
				name := in.GetName()
				if len(name) > 4 && name[len(name)-4:] == "_raw" {
					outName := name[:len(name)-4]
					nodes = append(nodes, &onnxpb.NodeProto{
						Name:   proto.String("mk_" + outName),
						OpType: proto.String("Reshape"),
						Input:  []string{name, "dyn"},
						Output: []string{outName},
					})
				}
			}

			nodes = append(nodes, &onnxpb.NodeProto{
				Name:      proto.String("shape"),
				OpType:    proto.String(tt.op),
				Input:     tt.nodeIn,
				Output:    []string{"y"},
				Attribute: tt.attrs,
			})

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("shape_" + tt.name),
					Input:       tt.inputs,
					Initializer: tt.inits,
					Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", tt.outElem)},
					Node:        nodes,
				},
			}

			plan, err := Compile(context.Background(), builtGraph(t, wire), registry, tt.limits)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Compile() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("Compile() err = %v", err)
			}

			out := plan.Values()[plan.Steps()[len(plan.Steps())-1].Outputs[0]].Info
			if out.DataType != tt.wantType {
				t.Fatalf("DataType = %v, want %v", out.DataType, tt.wantType)
			}

			if tt.wantDims != nil && (!out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims)) {
				t.Fatalf("out = (%v, %+v), want (true, %+v)", out.ShapeKnown, out.Dimensions, tt.wantDims)
			}
		})
	}
}

func TestTilePlanning(t *testing.T) {
	registry := planRegistry(t)
	tests := []struct {
		name     string
		opset    int64
		inputs   []*onnxpb.ValueInfoProto
		inits    []*onnxpb.TensorProto
		nodeIn   []string
		wantDims []graph.Dimension
		wantErr  error
	}{
		{
			name:     "const_repeats_4d",
			opset:    14,
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 2, 1, 4)},
			inits:    []*onnxpb.TensorProto{int64Initializer("r", []int64{4}, []int64{3, 1, 5, 2})},
			nodeIn:   []string{"x", "r"},
			wantDims: []graph.Dimension{fixed(3), fixed(2), fixed(5), fixed(8)},
		},
		{
			name:     "zero_repeats",
			opset:    11,
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:    []*onnxpb.TensorProto{int64Initializer("r", []int64{2}, []int64{2, 0})},
			nodeIn:   []string{"x", "r"},
			wantDims: []graph.Dimension{fixed(4), fixed(0)},
		},
		{
			name:     "zero_extent_input",
			opset:    21,
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 6, 0, 64)},
			inits:    []*onnxpb.TensorProto{int64Initializer("r", []int64{4}, []int64{2, 1, 3, 1})},
			nodeIn:   []string{"x", "r"},
			wantDims: []graph.Dimension{fixed(2), fixed(6), fixed(0), fixed(64)},
		},
		{
			name:     "dynamic_repeats_with_symbolic_dim",
			opset:    14,
			inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, fixedDim(1), symDim("seq"), fixedDim(64)), planInfo("r", 7, 3)},
			nodeIn:   []string{"x", "r"},
			wantDims: []graph.Dimension{{}, {}, {}},
		},
		{
			name:    "negative_repeats",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:   []*onnxpb.TensorProto{int64Initializer("r", []int64{2}, []int64{1, -2})},
			nodeIn:  []string{"x", "r"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "repeats_length_mismatch",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			inits:   []*onnxpb.TensorProto{int64Initializer("r", []int64{3}, []int64{1, 1, 1})},
			nodeIn:  []string{"x", "r"},
			wantErr: graph.ErrInvalidModel,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("tile_" + tt.name),
					Input:       tt.inputs,
					Initializer: tt.inits,
					Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
					Node: []*onnxpb.NodeProto{{
						Name:   proto.String("tile"),
						OpType: proto.String("Tile"),
						Input:  tt.nodeIn,
						Output: []string{"y"},
					}},
				},
			}

			plan, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Compile() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("Compile() err = %v", err)
			}

			out := plan.Values()[plan.Steps()[0].Outputs[0]].Info
			if !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
				t.Fatalf("out = (%v, %+v), want (true, %+v)", out.ShapeKnown, out.Dimensions, tt.wantDims)
			}
		})
	}
}
