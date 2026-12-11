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
	"github.com/GopherML/onnx/internal/runtimeerror"
	"google.golang.org/protobuf/proto"
)

func Test_Compiler_RangeAndMetadataAndValidation(t *testing.T) {
	registry := planRegistry(t)

	t.Run("range_compile_paths", func(t *testing.T) {
		tests := []struct {
			name     string
			inputs   []*onnxpb.ValueInfoProto
			inits    []*onnxpb.TensorProto
			outElem  int32
			limits   Limits
			wantType tensor.DataType
			wantDims []graph.Dimension
			wantErr  error
		}{
			{
				name: "int64_constants",
				inits: []*onnxpb.TensorProto{
					int64Initializer("s", []int64{}, []int64{1}),
					int64Initializer("l", []int64{}, []int64{10}),
					int64Initializer("d", []int64{}, []int64{3}),
				},
				outElem:  7,
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{fixed(3)},
			},
			{
				name: "float32_constants",
				inits: []*onnxpb.TensorProto{
					floatInitializer("s", []int64{}, []float32{0}),
					floatInitializer("l", []int64{}, []float32{2.5}),
					floatInitializer("d", []int64{}, []float32{0.5}),
				},
				outElem:  1,
				wantType: tensor.Float32,
				wantDims: []graph.Dimension{fixed(5)},
			},
			{
				name:     "dynamic_inputs",
				inputs:   []*onnxpb.ValueInfoProto{planInfo("s", 7), planInfo("l", 7), planInfo("d", 7)},
				outElem:  7,
				wantType: tensor.Int64,
				wantDims: []graph.Dimension{{}},
			},
			{
				name:    "mismatched_input_types",
				inputs:  []*onnxpb.ValueInfoProto{planInfo("s", 7), planInfo("l", 1), planInfo("d", 7)},
				outElem: 7,
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "non_scalar_input",
				inputs:  []*onnxpb.ValueInfoProto{planInfo("s", 7, 1), planInfo("l", 7), planInfo("d", 7)},
				outElem: 7,
				wantErr: graph.ErrInvalidModel,
			},
			{
				name: "float32_exceeds_max_dimension",
				inits: []*onnxpb.TensorProto{
					floatInitializer("s", []int64{}, []float32{0}),
					floatInitializer("l", []int64{}, []float32{100}),
					floatInitializer("d", []int64{}, []float32{1}),
				},
				outElem: 1,
				limits:  Limits{MaxDimension: 50},
				wantErr: graph.ErrLimit,
			},
			{
				name: "int64_exceeds_max_dimension",
				inits: []*onnxpb.TensorProto{
					int64Initializer("s", []int64{}, []int64{0}),
					int64Initializer("l", []int64{}, []int64{100}),
					int64Initializer("d", []int64{}, []int64{1}),
				},
				outElem: 7,
				limits:  Limits{MaxDimension: 50},
				wantErr: graph.ErrLimit,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("range_" + tt.name),
						Input:       tt.inputs,
						Initializer: tt.inits,
						Output:      []*onnxpb.ValueInfoProto{untypedOutputInfo("y", tt.outElem)},
						Node: []*onnxpb.NodeProto{{
							Name:   proto.String("range"),
							OpType: proto.String("Range"),
							Input:  []string{"s", "l", "d"},
							Output: []string{"y"},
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
				if out.DataType != tt.wantType || !out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims) {
					t.Fatalf("out = (%v, %v, %+v), want (%v, true, %+v)", out.DataType, out.ShapeKnown, out.Dimensions, tt.wantType, tt.wantDims)
				}
			})
		}
	})

	t.Run("validation_attribute_types", func(t *testing.T) {
		tests := []struct {
			kind graph.AttributeKind
			want string
		}{
			{kind: graph.FloatAttribute, want: "FLOAT"},
			{kind: graph.IntAttribute, want: "INT"},
			{kind: graph.StringAttribute, want: "STRING"},
			{kind: graph.TensorAttribute, want: "TENSOR"},
			{kind: graph.FloatsAttribute, want: "FLOATS"},
			{kind: graph.IntsAttribute, want: "INTS"},
			{kind: graph.StringsAttribute, want: "STRINGS"},
			{kind: graph.TensorsAttribute, want: "TENSORS"},
			{kind: graph.AttributeKind(255), want: "UNDEFINED"},
		}

		for _, tt := range tests {
			if got := attributeType(tt.kind); got != tt.want {
				t.Fatalf("attributeType(%v) = %q, want %q", tt.kind, got, tt.want)
			}
		}
	})

	t.Run("accepts_type_helpers", func(t *testing.T) {
		if !acceptsType([]string{"int32"}, Int32) {
			t.Fatalf("expected int32 accepted")
		}

		if !acceptsType([]string{"float16"}, Float16) {
			t.Fatalf("expected float16 accepted")
		}

		if acceptsType([]string{"float32"}, tensor.DataType(255)) {
			t.Fatalf("expected unknown dtype rejected")
		}

		if !acceptsInputType("Resize", 18, 3, []string{"float32"}, tensor.Int64) {
			t.Fatalf("expected Resize sizes int64 accepted")
		}

		if !acceptsOutputType("LessOrEqual", []string{"float32"}, Bool) {
			t.Fatalf("expected LessOrEqual bool output accepted")
		}
	})

	t.Run("plan_metadata_and_snapshot_guards", func(t *testing.T) {
		p := Plan{
			metadata: graph.Metadata{
				Properties:      []graph.Property{{Key: "k", Value: "v"}},
				GraphProperties: []graph.Property{{Key: "gk", Value: "gv"}},
				Annotations: []graph.Annotation{{
					Tensor:     "ak",
					Parameters: []graph.Property{{Key: "pk", Value: "pv"}},
				}},
			},
			inputs:  []graph.ValueInfo{{Name: "x", Dimensions: []graph.Dimension{fixed(2)}}},
			outputs: []graph.ValueInfo{{Name: "y", Dimensions: []graph.Dimension{fixed(2)}}},
			steps:   []Step{{Inputs: []int{0}, Outputs: []int{1}, Permutation: []int64{0}}},
		}

		meta := p.Metadata()
		meta.Annotations[0].Parameters[0].Value = "mutated"
		if p.metadata.Annotations[0].Parameters[0].Value != "pv" {
			t.Fatalf("Metadata() did not clone annotation parameters")
		}

		var nilPlan *Plan
		if _, err := nilPlan.SnapshotBytes(context.Background()); !errors.Is(err, graph.ErrInvalidArgument) {
			t.Fatalf("expected nil plan ErrInvalidArgument, got %v", err)
		}

		if bytes, err := p.SnapshotBytes(context.Background()); err != nil || bytes <= 0 {
			t.Fatalf("SnapshotBytes() = (%d, %v), want (>0, nil)", bytes, err)
		}

		cancelled, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := p.SnapshotBytes(cancelled); !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}

		huge := int64(math.MaxInt64)
		if err := addSnapshotInfo(&huge, graph.ValueInfo{}); !errors.Is(err, graph.ErrLimit) {
			t.Fatalf("expected ErrLimit on snapshot overflow, got %v", err)
		}
	})

	t.Run("compiler_reserve_and_node_error_guards", func(t *testing.T) {
		wire := planFixture()
		wire.Graph.Input = []*onnxpb.ValueInfoProto{planInfo("x", 1, 2, 3)}
		wire.Graph.Output = []*onnxpb.ValueInfoProto{planInfo("y", 1, 2, 4)}
		_, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
		var diag *runtimeerror.Error
		if !errors.As(err, &diag) || diag.NodeIndex != 0 || len(diag.Shapes) != 1 || !slices.Equal(diag.Shapes[0], []int64{2, 3}) {
			t.Fatalf("unexpected diagnostic error: %#v (%v)", diag, err)
		}
	})
}
