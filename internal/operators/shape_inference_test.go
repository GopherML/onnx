package operators

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func boolInitializer(name string, shape []int64, values []bool) (out *onnxpb.TensorProto) {
	raw := make([]byte, len(values))
	for index, value := range values {
		if value {
			raw[index] = 1
		}
	}

	return &onnxpb.TensorProto{
		Name:     proto.String(name),
		DataType: proto.Int32(9),
		Dims:     shape,
		RawData:  raw,
	}
}

func Test_InferNumerical_CompilePaths(t *testing.T) {
	registry := planRegistry(t)

	type testcase struct {
		name     string
		opset    int64
		op       string
		inputs   []*onnxpb.ValueInfoProto
		outputs  []*onnxpb.ValueInfoProto
		nodeIn   []string
		attrs    []*onnxpb.AttributeProto
		wantType tensor.DataType
		wantDims []graph.Dimension
		wantErr  error
	}

	tests := []testcase{
		{
			name:     "softmax_opset11_default_axis",
			opset:    11,
			op:       "Softmax",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(4)},
		},
		{
			name:    "softmax_invalid_axis",
			opset:   13,
			op:      "Softmax",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(4)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "gelu_tanh",
			opset:    20,
			op:       "Gelu",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("tanh")}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "gelu_invalid_approximate",
			opset:   20,
			op:      "Gelu",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("fast")}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "leaky_relu",
			opset:    16,
			op:       "LeakyRelu",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.2)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(3)},
		},
		{
			name:     "hard_sigmoid",
			opset:    13,
			op:       "HardSigmoid",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.1)}, {Name: proto.String("beta"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.4)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(3)},
		},
		{
			name:     "hard_swish",
			opset:    14,
			op:       "HardSwish",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 2)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(2)},
		},
		{
			name:     "neg_int64",
			opset:    13,
			op:       "Neg",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 7, 2)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 7)},
			nodeIn:   []string{"x"},
			wantType: tensor.Int64,
			wantDims: []graph.Dimension{fixed(2)},
		},
		{
			name:     "abs_int32",
			opset:    13,
			op:       "Abs",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 6, 2)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 6)},
			nodeIn:   []string{"x"},
			wantType: Int32,
			wantDims: []graph.Dimension{fixed(2)},
		},
		{
			name:     "sin_cos_exp_log_floor_reciprocal",
			opset:    13,
			op:       "Sin",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2)},
		},
		{
			name:     "clip_scalar_bounds",
			opset:    13,
			op:       "Clip",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("lo", 1), planInfo("hi", 1)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x", "lo", "hi"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "clip_nonscalar_bound",
			opset:   13,
			op:      "Clip",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("lo", 1, 1)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "lo"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "add_unknown_shape",
			opset:    14,
			op:       "Add",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a_raw", 1, 3), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("b", 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b"},
			wantType: tensor.Float32,
		},
		{
			name:    "add_mismatched_types",
			opset:   14,
			op:      "Add",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 3), planInfo("b", 7, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "min_variadic_broadcast",
			opset:    13,
			op:       "Min",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 1, 1, 3), planInfo("b", 1, 2, 1), planInfo("c", 1, 2, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b", "c"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:     "max_variadic_unknown_shape",
			opset:    13,
			op:       "Max",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 3), planInfo("b_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b"},
			wantType: tensor.Float32,
		},
		{
			name:    "min_type_mismatch",
			opset:   13,
			op:      "Min",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2), planInfo("b", 7, 2)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "min_incompatible_broadcast",
			opset:   13,
			op:      "Min",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2), planInfo("b", 1, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "pow_broadcast",
			opset:    15,
			op:       "Pow",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 1), planInfo("b", 1, 1, 4)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(4)},
		},
		{
			name:     "pow_unknown",
			opset:    15,
			op:       "Pow",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a_raw", 1, 4), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("b", 1, 4)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b"},
			wantType: tensor.Float32,
		},
		{
			name:     "equal_bool_inputs",
			opset:    19,
			op:       "Equal",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 9, 2, 1), planInfo("b", 9, 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:   []string{"a", "b"},
			wantType: Bool,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "less_rejects_bool",
			opset:   13,
			op:      "Less",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 9, 2), planInfo("b", 9, 2)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:  []string{"a", "b"},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "greater_type_mismatch",
			opset:   13,
			op:      "Greater",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2), planInfo("b", 7, 2)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:  []string{"a", "b"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "less_or_equal_unknown_shape",
			opset:    16,
			op:       "LessOrEqual",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a_raw", 1, 2), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("b", 1, 2)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:   []string{"a", "b"},
			wantType: Bool,
		},
		{
			name:     "not_valid",
			opset:    13,
			op:       "Not",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 9, 2, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:   []string{"a"},
			wantType: Bool,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:     "and_valid_broadcast",
			opset:    13,
			op:       "And",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 9, 2, 1), planInfo("b", 9, 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:   []string{"a", "b"},
			wantType: Bool,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:     "or_unknown_shape",
			opset:    13,
			op:       "Or",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a_raw", 9, 3), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("b", 9, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 9)},
			nodeIn:   []string{"a", "b"},
			wantType: Bool,
		},
		{
			name:     "where_broadcast",
			opset:    16,
			op:       "Where",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("c", 9, 2, 1), planInfo("x", 1, 1, 3), planInfo("y", 1, 1, 1)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("out", 1)},
			nodeIn:   []string{"c", "x", "y"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "where_type_mismatch",
			opset:   16,
			op:      "Where",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("c", 9, 2), planInfo("x", 1, 2), planInfo("y", 7, 2)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("out", 1)},
			nodeIn:  []string{"c", "x", "y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "where_partial_unknown_conflict_cx",
			opset:   16,
			op:      "Where",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("c", 9, 2), planInfo("x", 1, 3), planInfo("y_raw", 1, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("out", 1)},
			nodeIn:  []string{"c", "x", "y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "where_partial_unknown_conflict_cy",
			opset:   16,
			op:      "Where",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("c", 9, 2), planInfo("x_raw", 1, 3), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("y", 1, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("out", 1)},
			nodeIn:  []string{"c", "x", "y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "where_partial_unknown_conflict_xy",
			opset:   16,
			op:      "Where",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("c_raw", 9, 2), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("x", 1, 2), planInfo("y", 1, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("out", 1)},
			nodeIn:  []string{"c", "x", "y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "gemm_transA_transB_with_bias",
			opset:    13,
			op:       "Gemm",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 1, 4, 2), planInfo("b", 1, 3, 4), planInfo("c", 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b", "c"},
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("transA"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}, {Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}, {Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(2)}, {Name: proto.String("beta"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.5)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:    "gemm_invalid_transA",
			opset:   13,
			op:      "Gemm",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 4), planInfo("b", 1, 4, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("transA"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "gemm_invalid_bias_dim",
			opset:   13,
			op:      "Gemm",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 4), planInfo("b", 1, 4, 3), planInfo("c", 1, 5)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b", "c"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "gemm_invalid_bias_rank",
			opset:   13,
			op:      "Gemm",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 4), planInfo("b", 1, 4, 3), planInfo("c", 1, 1, 2, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b", "c"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "matmul_contraction_mismatch",
			opset:   13,
			op:      "MatMul",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 1, 2, 4), planInfo("b", 1, 5, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"a", "b"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "matmul_vectors",
			opset:    13,
			op:       "MatMul",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 1, 4), planInfo("b", 1, 4)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"a", "b"},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{},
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
				Name:      proto.String("op"),
				OpType:    proto.String(tt.op),
				Input:     tt.nodeIn,
				Output:    []string{tt.outputs[0].GetName()},
				Attribute: tt.attrs,
			})

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("num_" + tt.name),
					Input:  tt.inputs,
					Output: tt.outputs,
					Node:   nodes,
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

func Test_InferNumerical_DirectEdgeBranches(t *testing.T) {
	if _, err := inferVariadicMinMax("Min", nil); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected ErrInvalidModel for empty Min, got %v", err)
	}

	if _, err := inferNot([]graph.ValueInfo{{DataType: tensor.Float32}}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected ErrInvalidModel for non-bool Not, got %v", err)
	}

	if _, err := inferBinaryBool("And", []graph.ValueInfo{{DataType: Bool}, {DataType: tensor.Float32}}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected ErrInvalidModel for non-bool And, got %v", err)
	}

	if _, err := inferWhere([]graph.ValueInfo{{DataType: tensor.Float32}, {DataType: tensor.Float32}, {DataType: tensor.Float32}}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected ErrInvalidModel for non-bool Where cond, got %v", err)
	}

	if _, err := inferNumerical(graph.Node{Operator: "UnknownOp"}, &Step{}, []graph.ValueInfo{{}}); !errors.Is(err, graph.ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for unknown numerical op, got %v", err)
	}

	if err := validateBiasDimensions([]graph.Dimension{fixed(2), fixed(3)}, []graph.Dimension{fixed(4)}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected ErrInvalidModel for bias rank, got %v", err)
	}

	dims, err := broadcastDimensions(
		[]graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, {Kind: graph.SymbolicDimension, Symbol: "C"}, {Kind: graph.FixedDimension, Value: 4}},
		[]graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, {Kind: graph.FixedDimension, Value: 5}, {Kind: graph.SymbolicDimension, Symbol: "D"}},
	)
	if err != nil {
		t.Fatalf("broadcastDimensions() err = %v", err)
	}

	want := []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, {Kind: graph.FixedDimension, Value: 5}, {Kind: graph.FixedDimension, Value: 4}}
	if !slices.Equal(dims, want) {
		t.Fatalf("broadcastDimensions() = %+v, want %+v", dims, want)
	}
}

func Test_InferReduce_CompilePaths(t *testing.T) {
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
			name:     "reducemean_opset13_axes_attr_keepdims0",
			opset:    13,
			op:       "ReduceMean",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4)},
			nodeIn:   []string{"x"},
			outElem:  1,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}, {Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:     "reducemean_opset18_axes_input",
			opset:    18,
			op:       "ReduceMean",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4)},
			inits:    []*onnxpb.TensorProto{int64Initializer("axes", []int64{1}, []int64{1})},
			nodeIn:   []string{"x", "axes"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(2), fixed(1), fixed(4)},
		},
		{
			name:     "reducesum_opset13_omitted_axes_noop_empty",
			opset:    13,
			op:       "ReduceSum",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 7, 2, 3)},
			nodeIn:   []string{"x"},
			outElem:  7,
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantType: tensor.Int64,
			wantDims: []graph.Dimension{fixed(2), fixed(3)},
		},
		{
			name:     "reducemax_opset20_all_axes",
			opset:    20,
			op:       "ReduceMax",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:   []string{"x"},
			outElem:  1,
			wantType: tensor.Float32,
			wantDims: []graph.Dimension{fixed(1), fixed(1)},
		},
		{
			name:     "reducemin_opset20_dynamic_axes",
			opset:    20,
			op:       "ReduceMin",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 7, 2, 3), planInfo("axes", 7, 1)},
			nodeIn:   []string{"x", "axes"},
			outElem:  7,
			wantType: tensor.Int64,
		},
		{
			name:    "invalid_keepdims",
			opset:   18,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "invalid_noop_with_empty_axes",
			opset:   18,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "axes_rank_mismatch",
			opset:   18,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("axes", 7, 1, 1)},
			nodeIn:  []string{"x", "axes"},
			outElem: 1,
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "axes_duplicate",
			opset:   13,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, -2}}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "axes_out_of_range",
			opset:   13,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{5}}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "axes_exceeds_max_rank",
			opset:   13,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			nodeIn:  []string{"x"},
			outElem: 1,
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 2}}},
			limits:  Limits{MaxRank: 2},
			wantErr: graph.ErrLimit,
		},
		{
			name:    "axes_input_exceeds_max_rank",
			opset:   18,
			op:      "ReduceMean",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3), planInfo("axes", 7, 3)},
			nodeIn:  []string{"x", "axes"},
			outElem: 1,
			limits:  Limits{MaxRank: 2},
			wantErr: graph.ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("reduce_" + tt.name),
					Input:       tt.inputs,
					Initializer: tt.inits,
					Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", tt.outElem)},
					Node: []*onnxpb.NodeProto{{
						Name:      proto.String("reduce"),
						OpType:    proto.String(tt.op),
						Input:     tt.nodeIn,
						Output:    []string{"y"},
						Attribute: tt.attrs,
					}},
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

			out := plan.Values()[plan.Steps()[0].Outputs[0]].Info
			if out.DataType != tt.wantType {
				t.Fatalf("DataType = %v, want %v", out.DataType, tt.wantType)
			}

			if tt.wantDims != nil && (!out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims)) {
				t.Fatalf("out = (%v, %+v), want (true, %+v)", out.ShapeKnown, out.Dimensions, tt.wantDims)
			}
		})
	}
}

func Test_InferSplit_EdgeCases(t *testing.T) {
	registry := planRegistry(t)

	tests := []struct {
		name    string
		opset   int64
		inputs  []*onnxpb.ValueInfoProto
		inits   []*onnxpb.TensorProto
		nodeIn  []string
		nodeOut []string
		attrs   []*onnxpb.AttributeProto
		wantErr error
	}{
		{
			name:    "opset18_split_and_num_outputs_conflict",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
			inits:   []*onnxpb.TensorProto{int64Initializer("sp", []int64{2}, []int64{2, 2})},
			nodeIn:  []string{"x", "sp"},
			nodeOut: []string{"y0", "y1"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "opset18_bad_num_outputs",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y0", "y1"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "split_input_rank_not_1",
			opset:   13,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4), planInfo("sp", 7, 1, 2)},
			nodeIn:  []string{"x", "sp"},
			nodeOut: []string{"y0", "y1"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "split_negative_size",
			opset:   13,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
			inits:   []*onnxpb.TensorProto{int64Initializer("sp", []int64{2}, []int64{-1, 5})},
			nodeIn:  []string{"x", "sp"},
			nodeOut: []string{"y0", "y1"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "split_overflow",
			opset:   13,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
			inits:   []*onnxpb.TensorProto{int64Initializer("sp", []int64{2}, []int64{math.MaxInt64, 1})},
			nodeIn:  []string{"x", "sp"},
			nodeOut: []string{"y0", "y1"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "split_scalar_input",
			opset:   13,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1)},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y0", "y1"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "split_invalid_axis",
			opset:   13,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 4)},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y0", "y1"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(5)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "split_unknown_input_shape",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x_raw", 1, 4), dynamicPlanInfo("dyn", 7, unknownDim())},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y0", "y1"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			outputs := make([]*onnxpb.ValueInfoProto, len(tt.nodeOut))
			for i, name := range tt.nodeOut {
				outputs[i] = untypedOutputInfo(name, 1)
			}

			var nodes []*onnxpb.NodeProto
			if len(tt.inputs) > 0 && tt.inputs[0].GetName() == "x_raw" {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name:   proto.String("mk_x"),
					OpType: proto.String("Reshape"),
					Input:  []string{"x_raw", "dyn"},
					Output: []string{"x"},
				})
			}

			nodes = append(nodes, &onnxpb.NodeProto{
				Name:      proto.String("split"),
				OpType:    proto.String("Split"),
				Input:     tt.nodeIn,
				Output:    tt.nodeOut,
				Attribute: tt.attrs,
			})

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("split_" + tt.name),
					Input:       tt.inputs,
					Initializer: tt.inits,
					Output:      outputs,
					Node:        nodes,
				},
			}

			_, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Compile() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("Compile() err = %v", err)
			}
		})
	}
}

func Test_InferResize_CompilePaths(t *testing.T) {
	registry := planRegistry(t)

	type testcase struct {
		name     string
		opset    int64
		inputs   []*onnxpb.ValueInfoProto
		inits    []*onnxpb.TensorProto
		nodeIn   []string
		attrs    []*onnxpb.AttributeProto
		limits   Limits
		wantDims []graph.Dimension
		wantErr  error
	}

	tests := []testcase{
		{
			name:   "scales_linear_half_pixel",
			opset:  18,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 5)},
			inits:  []*onnxpb.TensorProto{floatInitializer("sc", []int64{4}, []float32{1, 1, 2, 2})},
			nodeIn: []string{"x", "", "sc"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("linear")},
				{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("half_pixel")},
				{Name: proto.String("nearest_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("round_prefer_ceil")},
				{Name: proto.String("antialias"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
				{Name: proto.String("exclude_outside"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
				{Name: proto.String("cubic_coeff_a"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(-0.5)},
				{Name: proto.String("extrapolation_value"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0)},
			},
			wantDims: []graph.Dimension{fixed(1), fixed(3), fixed(8), fixed(10)},
		},
		{
			name:   "sizes_axes_not_larger",
			opset:  18,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 6)},
			inits:  []*onnxpb.TensorProto{int64Initializer("sz", []int64{2}, []int64{8, 9})},
			nodeIn: []string{"x", "", "", "sz"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 3}},
				{Name: proto.String("keep_aspect_ratio_policy"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("not_larger")},
			},
			wantDims: []graph.Dimension{fixed(1), fixed(3), fixed(6), fixed(9)},
		},
		{
			name:     "sizes_stretch_with_empty_roi",
			opset:    18,
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 6)},
			inits:    []*onnxpb.TensorProto{floatInitializer("roi", []int64{0}, nil), int64Initializer("sz", []int64{4}, []int64{1, 3, 8, 12})},
			nodeIn:   []string{"x", "roi", "", "sz"},
			wantDims: []graph.Dimension{fixed(1), fixed(3), fixed(8), fixed(12)},
		},
		{
			name:     "scales_symbolic_dim_scale_1",
			opset:    18,
			inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("N"), fixedDim(4))},
			inits:    []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:   []string{"x", "", "sc"},
			wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "N"}, fixed(8)},
		},
		{
			name:    "non_empty_roi_error",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 6)},
			inits:   []*onnxpb.TensorProto{floatInitializer("roi", []int64{8}, make([]float32, 8)), floatInitializer("sc", []int64{4}, []float32{1, 1, 2, 2})},
			nodeIn:  []string{"x", "roi", "sc"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "both_scales_and_sizes_error",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2}), int64Initializer("sz", []int64{2}, []int64{1, 8})},
			nodeIn:  []string{"x", "", "sc", "sz"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "missing_both_scales_and_sizes",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			nodeIn:  []string{"x"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "supported_mode_cubic",
			opset:    18,
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:    []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:   []string{"x", "", "sc"},
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("cubic")}},
			wantDims: []graph.Dimension{fixed(1), fixed(8)},
		},
		{
			name:    "invalid_mode",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bogus")}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "unsupported_tf_crop_and_resize",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("tf_crop_and_resize")}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "invalid_nearest_mode",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("nearest_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bogus")}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "unsupported_antialias",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("antialias"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "unsupported_exclude_outside",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("exclude_outside"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "invalid_keep_aspect_ratio_policy",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 2})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("keep_aspect_ratio_policy"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bad")}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "nonpositive_scale",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{2}, []float32{1, 0})},
			nodeIn:  []string{"x", "", "sc"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "size_exceeds_max_dimension",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{int64Initializer("sz", []int64{2}, []int64{1, 100})},
			nodeIn:  []string{"x", "", "", "sz"},
			limits:  Limits{MaxDimension: 50},
			wantErr: graph.ErrLimit,
		},
		{
			name:    "axes_len_exceeds_max_rank",
			opset:   18,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4)},
			inits:   []*onnxpb.TensorProto{floatInitializer("sc", []int64{3}, []float32{1, 1, 1})},
			nodeIn:  []string{"x", "", "sc"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 2}}},
			limits:  Limits{MaxRank: 2},
			wantErr: graph.ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("resize_" + tt.name),
					Input:       tt.inputs,
					Initializer: tt.inits,
					Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
					Node: []*onnxpb.NodeProto{{
						Name:      proto.String("resize"),
						OpType:    proto.String("Resize"),
						Input:     tt.nodeIn,
						Output:    []string{"y"},
						Attribute: tt.attrs,
					}},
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

			out := plan.Values()[plan.Steps()[0].Outputs[0]].Info
			if tt.wantDims != nil && (!out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims)) {
				t.Fatalf("out = (%v, %+v), want (true, %+v)", out.ShapeKnown, out.Dimensions, tt.wantDims)
			}
		})
	}
}

func Test_InferConvTranspose_CompilePaths(t *testing.T) {
	registry := planRegistry(t)

	type testcase struct {
		name     string
		opset    int64
		inputs   []*onnxpb.ValueInfoProto
		nodeIn   []string
		attrs    []*onnxpb.AttributeProto
		wantDims []graph.Dimension
		wantErr  error
	}

	tests := []testcase{
		{
			name:   "stride2_pad1_output_padding1",
			opset:  14,
			inputs: []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("N"), fixedDim(3), fixedDim(4), fixedDim(5)), planInfo("w", 1, 3, 2, 3, 3), planInfo("b", 1, 2)},
			nodeIn: []string{"x", "w", "b"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
				{Name: proto.String("output_padding"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
			},
			wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "N"}, fixed(2), fixed(8), fixed(10)},
		},
		{
			name:   "output_shape_and_group2",
			opset:  11,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4, 3, 3), planInfo("w", 1, 4, 3, 3, 3)},
			nodeIn: []string{"x", "w"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
				{Name: proto.String("output_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{6, 7}},
			},
			wantDims: []graph.Dimension{fixed(1), fixed(6), fixed(6), fixed(7)},
		},
		{
			name:   "same_upper_stride2",
			opset:  17,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 2, 5, 6), planInfo("w", 1, 2, 4, 3, 3)},
			nodeIn: []string{"x", "w"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
				{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("SAME_UPPER")},
			},
			wantDims: []graph.Dimension{fixed(1), fixed(4), fixed(10), fixed(12)},
		},
		{
			name:    "channel_mismatch",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w", 1, 2, 2, 3, 3)},
			nodeIn:  []string{"x", "w"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "bias_mismatch",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 2, 4, 4), planInfo("w", 1, 2, 3, 3, 3), planInfo("b", 1, 5)},
			nodeIn:  []string{"x", "w", "b"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "kernel_shape_mismatch",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 2, 4, 4), planInfo("w", 1, 2, 3, 3, 3)},
			nodeIn:  []string{"x", "w"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}}},
			wantErr: graph.ErrInvalidModel,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("conv_transpose_" + tt.name),
					Input:  tt.inputs,
					Output: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
					Node: []*onnxpb.NodeProto{{
						Name:      proto.String("ct"),
						OpType:    proto.String("ConvTranspose"),
						Input:     tt.nodeIn,
						Output:    []string{"y"},
						Attribute: tt.attrs,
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

func Test_InferDynamicQuantOps_CompilePaths(t *testing.T) {
	registry := planRegistry(t)

	t.Run("dynamic_quantize_linear", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(11)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("dql"),
				Input:  []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("N"), fixedDim(4))},
				Output: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 2), untypedOutputInfo("y_scale", 1), untypedOutputInfo("y_zp", 2)},
				Node: []*onnxpb.NodeProto{{
					Name:   proto.String("dql"),
					OpType: proto.String("DynamicQuantizeLinear"),
					Input:  []string{"x"},
					Output: []string{"y", "y_scale", "y_zp"},
				}},
			},
		}

		plan, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
		if err != nil {
			t.Fatalf("Compile() err = %v", err)
		}

		step := plan.Steps()[0]
		yInfo := plan.Values()[step.Outputs[0]].Info
		sInfo := plan.Values()[step.Outputs[1]].Info
		zpInfo := plan.Values()[step.Outputs[2]].Info
		if yInfo.DataType != Uint8 || !yInfo.ShapeKnown || !slices.Equal(yInfo.Dimensions, []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "N"}, fixed(4)}) {
			t.Fatalf("yInfo = %+v", yInfo)
		}

		if sInfo.DataType != tensor.Float32 || !sInfo.ShapeKnown || len(sInfo.Dimensions) != 0 {
			t.Fatalf("sInfo = %+v", sInfo)
		}

		if zpInfo.DataType != Uint8 || !zpInfo.ShapeKnown || len(zpInfo.Dimensions) != 0 {
			t.Fatalf("zpInfo = %+v", zpInfo)
		}
	})

	t.Run("matmul_integer", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			nodeIn   []string
			wantDims []graph.Dimension
			wantErr  error
		}

		tests := []testcase{
			{
				name:     "batched_u8_i8_with_per_row_col_zp",
				opset:    11,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 2, 2, 3, 4), planInfo("b", 3, 1, 4, 5), planInfo("azp", 2, 3), planInfo("bzp", 3, 5)},
				nodeIn:   []string{"a", "b", "azp", "bzp"},
				wantDims: []graph.Dimension{fixed(2), fixed(3), fixed(5)},
			},
			{
				name:     "omitted_azp_empty_slot",
				opset:    13,
				inputs:   []*onnxpb.ValueInfoProto{planInfo("a", 2, 3, 4), planInfo("b", 2, 4, 5), planInfo("bzp", 2)},
				nodeIn:   []string{"a", "b", "", "bzp"},
				wantDims: []graph.Dimension{fixed(3), fixed(5)},
			},
			{
				name:    "zp_dtype_mismatch",
				opset:   11,
				inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 2, 3, 4), planInfo("b", 3, 4, 5), planInfo("azp", 3, 3)},
				nodeIn:  []string{"a", "b", "azp"},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "zp_length_mismatch",
				opset:   11,
				inputs:  []*onnxpb.ValueInfoProto{planInfo("a", 2, 3, 4), planInfo("b", 3, 4, 5), planInfo("azp", 2, 2)},
				nodeIn:  []string{"a", "b", "azp"},
				wantErr: graph.ErrInvalidModel,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:   proto.String("mmi_" + tt.name),
						Input:  tt.inputs,
						Output: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 6)},
						Node: []*onnxpb.NodeProto{{
							Name:   proto.String("mmi"),
							OpType: proto.String("MatMulInteger"),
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
				if out.DataType != Int32 || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
					t.Fatalf("out = (%v, %v, %+v), want (Int32, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantDims)
				}
			})
		}
	})

	t.Run("conv_integer", func(t *testing.T) {
		type testcase struct {
			name     string
			opset    int64
			inputs   []*onnxpb.ValueInfoProto
			nodeIn   []string
			attrs    []*onnxpb.AttributeProto
			wantDims []graph.Dimension
			wantErr  error
		}

		tests := []testcase{
			{
				name:   "conv2d_same_upper_per_channel_wzp",
				opset:  11,
				inputs: []*onnxpb.ValueInfoProto{planInfo("x", 2, 1, 4, 5, 5), planInfo("w", 3, 6, 2, 3, 3), planInfo("xzp", 2), planInfo("wzp", 3, 6)},
				nodeIn: []string{"x", "w", "xzp", "wzp"},
				attrs: []*onnxpb.AttributeProto{
					{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
					{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("SAME_UPPER")},
				},
				wantDims: []graph.Dimension{fixed(1), fixed(6), fixed(3), fixed(3)},
			},
			{
				name:   "conv1d_empty_xzp_slot",
				opset:  13,
				inputs: []*onnxpb.ValueInfoProto{planInfo("x", 2, 1, 2, 6), planInfo("w", 2, 3, 2, 3), planInfo("wzp", 2)},
				nodeIn: []string{"x", "w", "", "wzp"},
				attrs: []*onnxpb.AttributeProto{
					{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
				},
				wantDims: []graph.Dimension{fixed(1), fixed(3), fixed(6)},
			},
			{
				name:    "xzp_nonscalar",
				opset:   11,
				inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 2, 1, 2, 4, 4), planInfo("w", 2, 3, 2, 3, 3), planInfo("xzp", 2, 2)},
				nodeIn:  []string{"x", "w", "xzp"},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "wzp_channel_mismatch",
				opset:   11,
				inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 2, 1, 2, 4, 4), planInfo("w", 3, 3, 2, 3, 3), planInfo("wzp", 3, 5)},
				nodeIn:  []string{"x", "w", "", "wzp"},
				wantErr: graph.ErrInvalidModel,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
					Graph: &onnxpb.GraphProto{
						Name:   proto.String("ci_" + tt.name),
						Input:  tt.inputs,
						Output: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 6)},
						Node: []*onnxpb.NodeProto{{
							Name:      proto.String("ci"),
							OpType:    proto.String("ConvInteger"),
							Input:     tt.nodeIn,
							Output:    []string{"y"},
							Attribute: tt.attrs,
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
				if out.DataType != Int32 || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
					t.Fatalf("out = (%v, %v, %+v), want (Int32, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantDims)
				}
			})
		}
	})
}

func TestArgMaxInference(t *testing.T) {
	registry := planRegistry(t)
	tests := []struct {
		name     string
		opset    int64
		inputs   []*onnxpb.ValueInfoProto
		attrs    []*onnxpb.AttributeProto
		wantDims []graph.Dimension
		wantErr  error
	}{
		{
			name:     "default_axis0_keepdims1",
			opset:    14,
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 3, 4)},
			wantDims: []graph.Dimension{fixed(1), fixed(4)},
		},
		{
			name:   "negative_axis_keepdims0",
			opset:  14,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 6, 2, 77)},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
				{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
				{Name: proto.String("select_last_index"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
			},
			wantDims: []graph.Dimension{fixed(2)},
		},
		{
			name:   "1d_keepdims0_scalar",
			opset:  11,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 5)},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
			},
			wantDims: []graph.Dimension{},
		},
		{
			name:   "opset11_rejects_select_last_index",
			opset:  11,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("select_last_index"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
			},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:   "zero_length_reduction_axis",
			opset:  14,
			inputs: []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 0)},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
			},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "scalar_input_rejected",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1)},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "bool_input_rejected",
			opset:   14,
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 9, 2, 3)},
			wantErr: graph.ErrUnsupported,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("argmax_" + tt.name),
					Input:  tt.inputs,
					Output: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 7)},
					Node: []*onnxpb.NodeProto{{
						Name:      proto.String("argmax"),
						OpType:    proto.String("ArgMax"),
						Input:     []string{"x"},
						Output:    []string{"y"},
						Attribute: tt.attrs,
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
			if out.DataType != tensor.Int64 || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
				t.Fatalf("out = (%v, %v, %+v), want (Int64, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantDims)
			}
		})
	}
}
