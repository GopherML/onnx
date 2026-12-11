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

func Test_LayerNormalization_Compile(t *testing.T) {
	registry := planRegistry(t)

	type testcase struct {
		name      string
		inputs    []*onnxpb.ValueInfoProto
		outputs   []*onnxpb.ValueInfoProto
		nodeIn    []string
		nodeOut   []string
		attrs     []*onnxpb.AttributeProto
		wantDims0 []graph.Dimension
		wantDims1 []graph.Dimension
		wantErr   error
		limits    Limits
	}

	tests := []testcase{
		{
			name:    "valid_default_with_stats",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3, 4), planInfo("s", 1, 4), planInfo("b", 1, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1), untypedOutputInfo("mean", 1), untypedOutputInfo("inv", 1)},
			nodeIn:  []string{"x", "s", "b"},
			nodeOut: []string{"y", "mean", "inv"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
				{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-4)},
				{Name: proto.String("stash_type"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
			},
			wantDims0: []graph.Dimension{fixed(2), fixed(3), fixed(4)},
			wantDims1: []graph.Dimension{fixed(2), fixed(3), fixed(1)},
		},
		{
			name:      "valid_optional_bias_and_mean_omitted",
			inputs:    []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 6), planInfo("s", 1, 6)},
			outputs:   []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1), untypedOutputInfo("inv", 1)},
			nodeIn:    []string{"x", "s", ""},
			nodeOut:   []string{"y", "", "inv"},
			wantDims0: []graph.Dimension{fixed(2), fixed(6)},
		},
		{
			name:    "dynamic_input_shape_unknown",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x_raw", 1, 2, 4), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("s", 1, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1), untypedOutputInfo("mean", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y", "mean"},
		},
		{
			name:    "invalid_stash_type",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4), planInfo("s", 1, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("stash_type"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "invalid_negative_epsilon",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4), planInfo("s", 1, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(-0.1)}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "invalid_nan_epsilon",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4), planInfo("s", 1, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(float32(math.NaN()))}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "invalid_axis_out_of_range",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4), planInfo("s", 1, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(5)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "empty_normalized_dimension",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 0), planInfo("s", 1, 0)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y"},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "incompatible_scale_dimension",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 4), planInfo("s", 1, 5)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s"},
			nodeOut: []string{"y"},
			wantErr: graph.ErrInvalidModel,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var nodes []*onnxpb.NodeProto
			if slices.Contains(tt.nodeIn, "x") && tt.inputs[0].GetName() == "x_raw" {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name:   proto.String("mk_unknown"),
					OpType: proto.String("Reshape"),
					Input:  []string{"x_raw", "dyn"},
					Output: []string{"x"},
				})
			}

			nodes = append(nodes, &onnxpb.NodeProto{
				Name:      proto.String("ln"),
				OpType:    proto.String("LayerNormalization"),
				Input:     tt.nodeIn,
				Output:    tt.nodeOut,
				Attribute: tt.attrs,
			})

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("layernorm_" + tt.name),
					Input:  tt.inputs,
					Output: tt.outputs,
					Node:   nodes,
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

			step := plan.Steps()[len(plan.Steps())-1]
			out0 := plan.Values()[step.Outputs[0]].Info
			if out0.DataType != tensor.Float32 {
				t.Fatalf("out0 DataType = %v, want Float32", out0.DataType)
			}

			if tt.wantDims0 != nil && (!out0.ShapeKnown || !slices.Equal(out0.Dimensions, tt.wantDims0)) {
				t.Fatalf("out0 = (%v, %+v), want (true, %+v)", out0.ShapeKnown, out0.Dimensions, tt.wantDims0)
			}

			if tt.wantDims1 != nil {
				out1 := plan.Values()[step.Outputs[1]].Info
				if !out1.ShapeKnown || !slices.Equal(out1.Dimensions, tt.wantDims1) {
					t.Fatalf("out1 = (%v, %+v), want (true, %+v)", out1.ShapeKnown, out1.Dimensions, tt.wantDims1)
				}
			}
		})
	}
}
