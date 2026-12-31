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

func TestResolveQDQTileArgMaxAndConvTransposeShape(t *testing.T) {
	t.Run("ResolveQDQAxis", func(t *testing.T) {
		perAxis, axis, err := ResolveQDQAxis([]int64{2, 4, 8}, nil, Step{Operator: "QuantizeLinear", SchemaVersion: 10})
		if err != nil || perAxis || axis != 0 {
			t.Fatalf("scalar scale: got (%v, %d, %v)", perAxis, axis, err)
		}
		perAxis, axis, err = ResolveQDQAxis([]int64{2, 4, 8}, []int64{4}, Step{Operator: "QuantizeLinear", SchemaVersion: 13, Axis: 1})
		if err != nil || !perAxis || axis != 1 {
			t.Fatalf("per-axis scale: got (%v, %d, %v)", perAxis, axis, err)
		}
		if _, _, err := ResolveQDQAxis([]int64{2, 4}, []int64{2, 4}, Step{Operator: "QuantizeLinear", SchemaVersion: 13}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("rank>1 scale err = %v", err)
		}
		if _, _, err := ResolveQDQAxis([]int64{2, 4}, []int64{4}, Step{Operator: "QuantizeLinear", SchemaVersion: 10, Axis: 1}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("opset<13 per-axis err = %v", err)
		}
		if _, _, err := ResolveQDQAxis([]int64{}, []int64{4}, Step{Operator: "QuantizeLinear", SchemaVersion: 13, Axis: 0}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("scalar x per-axis err = %v", err)
		}
		if _, _, err := ResolveQDQAxis([]int64{2, 4}, []int64{4}, Step{Operator: "QuantizeLinear", SchemaVersion: 13, Axis: 5}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("bad axis err = %v", err)
		}
		if _, _, err := ResolveQDQAxis([]int64{2, 4}, []int64{3}, Step{Operator: "QuantizeLinear", SchemaVersion: 13, Axis: 1}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("len mismatch err = %v", err)
		}
	})

	t.Run("ResolveTileShape", func(t *testing.T) {
		got, err := ResolveTileShape([]int64{2, 3, 0}, []int64{4, 0, 5})
		if err != nil || !slices.Equal(got, []int64{8, 0, 0}) {
			t.Fatalf("valid tile = (%v, %v)", got, err)
		}
		if _, err := ResolveTileShape([]int64{2, 3}, []int64{1}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("rank mismatch err = %v", err)
		}
		if _, err := ResolveTileShape([]int64{2, 3}, []int64{1, -1}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("negative repeat err = %v", err)
		}
		if _, err := ResolveTileShape([]int64{math.MaxInt64 / 2}, []int64{3}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("overflow err = %v", err)
		}
	})

	t.Run("ResolveArgMaxShape", func(t *testing.T) {
		got, ax, err := ResolveArgMaxShape([]int64{2, 3, 4}, -1, true)
		if err != nil || ax != 2 || !slices.Equal(got, []int64{2, 3, 1}) {
			t.Fatalf("keepDims=true: got (%v, %d, %v)", got, ax, err)
		}
		got, ax, err = ResolveArgMaxShape([]int64{2, 3, 4}, 1, false)
		if err != nil || ax != 1 || !slices.Equal(got, []int64{2, 4}) {
			t.Fatalf("keepDims=false: got (%v, %d, %v)", got, ax, err)
		}
		if _, _, err := ResolveArgMaxShape(nil, 0, false); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("rank 0 err = %v", err)
		}
		if _, _, err := ResolveArgMaxShape([]int64{2, 3}, 5, false); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("bad axis err = %v", err)
		}
		if _, _, err := ResolveArgMaxShape([]int64{2, 0}, 1, false); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("zero-len axis err = %v", err)
		}
	})

	t.Run("ConvTransposeConfig_Shape", func(t *testing.T) {
		cfg := ConvTransposeConfig{
			Groups:    1,
			AutoPad:   "NOTSET",
			Strides:   [2]int64{2, 2},
			Dilations: [2]int64{1, 1},
			Pads:      [4]int64{1, 1, 1, 1},
			PadsSet:   true,
		}
		out, pads, err := cfg.Shape([][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}, {6}}, 1024)
		if err != nil || !slices.Equal(out, []int64{1, 6, 15, 15}) || pads != [4]int64{1, 1, 1, 1} {
			t.Fatalf("valid ConvTranspose.Shape = (%v, %v, %v)", out, pads, err)
		}
		// SAME_UPPER auto_pad & explicit output_shape
		cfgSame := cfg
		cfgSame.AutoPad = "SAME_UPPER"
		if outS, _, err := cfgSame.Shape([][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}}, 1024); err != nil || !slices.Equal(outS, []int64{1, 6, 16, 16}) {
			t.Fatalf("SAME_UPPER = (%v, %v)", outS, err)
		}
		cfgOut := cfg
		cfgOut.OutputShapeSet = true
		cfgOut.OutputShape = [2]int64{16, 16}
		if outO, _, err := cfgOut.Shape([][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}}, 1024); err != nil || !slices.Equal(outO, []int64{1, 6, 16, 16}) {
			t.Fatalf("OutputShape = (%v, %v)", outO, err)
		}
		// Error guards
		for _, tc := range []struct {
			name   string
			c      ConvTransposeConfig
			shapes [][]int64
			maxDim int64
			want   error
		}{
			{"too_few_shapes", cfg, [][]int64{{1, 4, 8, 8}}, 1024, graph.ErrInvalidModel},
			{"bad_x_rank", cfg, [][]int64{{1, 4, 8}, {4, 6, 3, 3}}, 1024, graph.ErrUnsupported},
			{"bad_w_rank", cfg, [][]int64{{1, 4, 8, 8}, {4, 6, 3}}, 1024, graph.ErrInvalidModel},
			{"bad_x_dim", cfg, [][]int64{{1, 0, 8, 8}, {4, 6, 3, 3}}, 1024, graph.ErrInvalidModel},
			{"bad_w_dim", cfg, [][]int64{{1, 4, 8, 8}, {4, 0, 3, 3}}, 1024, graph.ErrInvalidModel},
			{"ch_mismatch", cfg, [][]int64{{1, 4, 8, 8}, {3, 6, 3, 3}}, 1024, graph.ErrInvalidModel},
			{"group_div", ConvTransposeConfig{Groups: 3, Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}}, [][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}}, 1024, graph.ErrInvalidModel},
			{"max_dim_limit", cfg, [][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}}, 4, graph.ErrLimit},
			{"kernel_mismatch", ConvTransposeConfig{Groups: 1, Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, KernelSet: true, Kernel: [2]int64{5, 5}}, [][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}}, 1024, graph.ErrInvalidModel},
			{"bias_mismatch", cfg, [][]int64{{1, 4, 8, 8}, {4, 6, 3, 3}, {5}}, 1024, graph.ErrInvalidModel},
		} {
			if _, _, err := tc.c.Shape(tc.shapes, tc.maxDim); !errors.Is(err, tc.want) {
				t.Fatalf("%s: got %v, want %v", tc.name, err, tc.want)
			}
		}
	})
}

func TestCompilerQDQAndIfSubgraphs(t *testing.T) {
	reg := planRegistry(t)

	t.Run("QDQ_compile_valid_and_errors", func(t *testing.T) {
		// Valid QuantizeLinear (per-axis, uint8) -> DequantizeLinear (per-axis -> float32)
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(21)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("qdq_valid"),
				Input: []*onnxpb.ValueInfoProto{
					planInfo("x", int32(onnxpb.TensorProto_FLOAT), 2, 4),
				},
				Output: []*onnxpb.ValueInfoProto{
					planInfo("y", int32(onnxpb.TensorProto_FLOAT), 2, 4),
				},
				Initializer: []*onnxpb.TensorProto{
					floatInitializer("scale", []int64{4}, []float32{0.1, 0.2, 0.3, 0.4}),
					{
						Name:     proto.String("zp"),
						DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)),
						Dims:     []int64{4},
						RawData:  []byte{0, 1, 2, 3},
					},
				},
				Node: []*onnxpb.NodeProto{
					{
						OpType: proto.String("QuantizeLinear"),
						Input:  []string{"x", "scale", "zp"},
						Output: []string{"q"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
							{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
							{Name: proto.String("block_size"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
							{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
						},
					},
					{
						OpType: proto.String("DequantizeLinear"),
						Input:  []string{"q", "scale", "zp"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						},
					},
				},
			},
		}
		plan, err := Compile(context.Background(), builtGraph(t, wire), reg, Limits{})
		if err != nil {
			t.Fatalf("Compile QDQ: %v", err)
		}
		steps := plan.Steps()
		if len(steps) != 2 {
			t.Fatalf("expected 2 steps, got %d", len(steps))
		}

		// QDQ attribute & dtype error guards
		badAttrCases := []struct {
			name string
			attr *onnxpb.AttributeProto
			want error
		}{
			{"saturate_0", &onnxpb.AttributeProto{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}, graph.ErrUnsupported},
			{"saturate_2", &onnxpb.AttributeProto{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}, graph.ErrInvalidModel},
			{"block_size_neg", &onnxpb.AttributeProto{Name: proto.String("block_size"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}, graph.ErrInvalidModel},
			{"block_size_pos", &onnxpb.AttributeProto{Name: proto.String("block_size"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(16)}, graph.ErrUnsupported},
			{"output_dtype_neg", &onnxpb.AttributeProto{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}, graph.ErrInvalidModel},
			{"output_dtype_bad", &onnxpb.AttributeProto{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(99)}, graph.ErrUnsupported},
			{"output_dtype_conflict", &onnxpb.AttributeProto{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}, graph.ErrInvalidModel},
		}
		for _, tc := range badAttrCases {
			t.Run(tc.name, func(t *testing.T) {
				bad := proto.Clone(wire).(*onnxpb.ModelProto)
				bad.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{tc.attr}
				if _, err := Compile(context.Background(), builtGraph(t, bad), reg, Limits{}); !errors.Is(err, tc.want) {
					t.Fatalf("%s: got %v, want %v", tc.name, err, tc.want)
				}
			})
		}
	})

	t.Run("If_compile_and_merge_branch_info", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("if_compile"),
				Input: []*onnxpb.ValueInfoProto{
					planInfo("cond", int32(onnxpb.TensorProto_BOOL)),
					planInfo("x", int32(onnxpb.TensorProto_FLOAT), 2, 4),
				},
				Output: []*onnxpb.ValueInfoProto{
					dynamicPlanInfo("y", int32(onnxpb.TensorProto_FLOAT), unknownDim(), fixedDim(4)),
				},
				Initializer: []*onnxpb.TensorProto{
					floatInitializer("bias", []int64{4}, []float32{1, 2, 3, 4}),
				},
				Node: []*onnxpb.NodeProto{
					{
						OpType: proto.String("If"),
						Input:  []string{"cond"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{
								Name: proto.String("then_branch"),
								Type: onnxpb.AttributeProto_GRAPH.Enum(),
								G: &onnxpb.GraphProto{
									Name:   proto.String("then_g"),
									Output: []*onnxpb.ValueInfoProto{planInfo("ty", int32(onnxpb.TensorProto_FLOAT), 2, 4)},
									Node:   []*onnxpb.NodeProto{{OpType: proto.String("Add"), Input: []string{"x", "bias"}, Output: []string{"ty"}}},
								},
							},
							{
								Name: proto.String("else_branch"),
								Type: onnxpb.AttributeProto_GRAPH.Enum(),
								G: &onnxpb.GraphProto{
									Name:   proto.String("else_g"),
									Output: []*onnxpb.ValueInfoProto{planInfo("ey", int32(onnxpb.TensorProto_FLOAT), 2, 4)},
									Node:   []*onnxpb.NodeProto{{OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"ey"}}},
								},
							},
						},
					},
				},
			},
		}
		plan, err := Compile(context.Background(), builtGraph(t, wire), reg, Limits{})
		if err != nil {
			t.Fatalf("Compile If: %v", err)
		}
		steps := plan.Steps()
		if len(steps) != 1 || steps[0].ThenBranch == nil || steps[0].ElseBranch == nil {
			t.Fatalf("expected compiled ThenBranch and ElseBranch, got %+v", steps)
		}
		// Directly test mergeBranchOutputInfo edge cases
		m1, err := mergeBranchOutputInfo(
			graph.ValueInfo{DataType: tensor.Float32, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(2), fixed(4)}},
			graph.ValueInfo{DataType: tensor.Float32, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(3), fixed(4)}},
		)
		if err != nil || !m1.ShapeKnown || m1.Dimensions[0].Kind != graph.UnknownDimension || m1.Dimensions[1].Value != 4 {
			t.Fatalf("unexpected merged info: %+v err=%v", m1, err)
		}
		if _, err := mergeBranchOutputInfo(
			graph.ValueInfo{DataType: tensor.Float32},
			graph.ValueInfo{DataType: tensor.Int64},
		); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected dtype mismatch error, got %v", err)
		}
		mRankDiff, err := mergeBranchOutputInfo(
			graph.ValueInfo{DataType: tensor.Float32, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(2)}},
			graph.ValueInfo{DataType: tensor.Float32, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(2), fixed(4)}},
		)
		if err != nil || mRankDiff.ShapeKnown {
			t.Fatalf("expected ShapeKnown=false on rank diff, got %+v err=%v", mRankDiff, err)
		}
	})
}
