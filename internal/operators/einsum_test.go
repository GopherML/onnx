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

func TestParseEinsumEquation(t *testing.T) {
	t.Run("explicit_with_whitespace", func(t *testing.T) {
		spec, err := ParseEinsumEquation(" b c h w ,\t b n c \n->\r b n h w ")
		if err != nil {
			t.Fatal(err)
		}

		if !spec.Explicit || len(spec.Inputs) != 2 {
			t.Fatalf("unexpected spec: %+v", spec)
		}

		if string(spec.Inputs[0].Prefix) != "bchw" || string(spec.Inputs[1].Prefix) != "bnc" || string(spec.Output.Prefix) != "bnhw" {
			t.Fatalf("unexpected subscripts: %+v", spec)
		}
	})

	t.Run("implicit_sorted_and_ellipsis", func(t *testing.T) {
		spec, err := ParseEinsumEquation("...ji, ...ik")
		if err != nil {
			t.Fatal(err)
		}

		if spec.Explicit || !spec.Output.Ellipsis || string(spec.Output.Suffix) != "jk" {
			t.Fatalf("unexpected implicit spec: %+v", spec)
		}

		if !spec.Inputs[0].Ellipsis || string(spec.Inputs[0].Suffix) != "ji" {
			t.Fatalf("unexpected input[0]: %+v", spec.Inputs[0])
		}
	})

	t.Run("errors", func(t *testing.T) {
		invalid := []string{
			"",
			"   \t\n\r\f\v ",
			"ij->ji->ij",
			"i..j->ij",
			"i.->i",
			"...i...->i",
			"i1->i",
			"ij->ii",
			"i$->i",
		}
		for _, eq := range invalid {
			if _, err := ParseEinsumEquation(eq); !errors.Is(err, graph.ErrInvalidModel) {
				t.Errorf("ParseEinsumEquation(%q) = %v, want ErrInvalidModel", eq, err)
			}
		}
	})
}

func TestResolveEinsum(t *testing.T) {
	t.Run("basic_and_ellipsis_broadcast", func(t *testing.T) {
		res, err := ResolveEinsum("...ij,...jk->...ik", [][]int64{{2, 1, 3, 4}, {5, 4, 6}})
		if err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(res.OutShape, []int64{2, 5, 3, 6}) {
			t.Fatalf("OutShape = %v, want [2 5 3 6]", res.OutShape)
		}

		// Ellipsis before suffix and prefix output labels.
		res2, err := ResolveEinsum("a...b->b...a", [][]int64{{2, 3, 4, 5}})
		if err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(res2.OutShape, []int64{5, 3, 4, 2}) {
			t.Fatalf("OutShape = %v, want [5 3 4 2]", res2.OutShape)
		}

		// Non-ellipsis input mixed with ellipsis input.
		res3, err := ResolveEinsum("...ij,jk->...ik", [][]int64{{2, 3, 4}, {4, 5}})
		if err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(res3.OutShape, []int64{2, 3, 5}) {
			t.Fatalf("OutShape = %v, want [2 3 5]", res3.OutShape)
		}
	})

	t.Run("errors", func(t *testing.T) {
		cases := []struct {
			name   string
			eq     string
			shapes [][]int64
		}{
			{"bad_equation", "", [][]int64{{2}}},
			{"input_count_mismatch", "ij,jk->ik", [][]int64{{2, 2}}},
			{"label_size_mismatch", "ij,jk->ik", [][]int64{{2, 3}, {4, 5}}},
			{"suffix_label_size_mismatch", "...i,...i->...i", [][]int64{{2, 3}, {2, 4}}},
			{"ellipsis_rank_too_small", "...ij->...ij", [][]int64{{2}}},
			{"non_ellipsis_rank_mismatch", "ij->ij", [][]int64{{2, 3, 4}}},
			{"ellipsis_broadcast_mismatch", "...i,...i->...i", [][]int64{{2, 4}, {3, 4}}},
			{"unknown_output_prefix", "ij->iz", [][]int64{{2, 3}}},
			{"unknown_output_suffix", "...i->...z", [][]int64{{2, 3}}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := ResolveEinsum(tc.eq, tc.shapes); !errors.Is(err, graph.ErrInvalidModel) {
					t.Errorf("ResolveEinsum(%q, %v) = %v, want ErrInvalidModel", tc.eq, tc.shapes, err)
				}
			})
		}
	})
}

func TestRFDTROperatorShapeRulesAndInference(t *testing.T) {
	dim := func(v int64) graph.Dimension { return graph.Dimension{Kind: graph.FixedDimension, Value: v} }
	unk := graph.Dimension{Kind: graph.UnknownDimension}
	infoFixed := func(dt tensor.DataType, dims ...int64) graph.ValueInfo {
		ds := make([]graph.Dimension, len(dims))
		for i, d := range dims {
			ds[i] = dim(d)
		}

		return graph.ValueInfo{DataType: dt, ShapeKnown: true, Dimensions: ds}
	}

	t.Run("ResolveTopKShape", func(t *testing.T) {
		sh, ax, err := ResolveTopKShape([]int64{2, 5}, -1, 3)
		if err != nil || ax != 1 || !slices.Equal(sh, []int64{2, 3}) {
			t.Fatalf("ResolveTopKShape = (%v, %d, %v)", sh, ax, err)
		}

		for _, tc := range []struct {
			in []int64
			ax int64
			k  int64
		}{
			{nil, 0, 1},
			{[]int64{2, 3}, 5, 1},
			{[]int64{2, 3}, 1, -1},
			{[]int64{2, 3}, 1, 9},
		} {
			if _, _, err := ResolveTopKShape(tc.in, tc.ax, tc.k); !errors.Is(err, graph.ErrInvalidModel) {
				t.Errorf("ResolveTopKShape(%v, %d, %d) = %v", tc.in, tc.ax, tc.k, err)
			}
		}
	})

	t.Run("ResolveGatherElementsShape", func(t *testing.T) {
		sh, ax, err := ResolveGatherElementsShape([]int64{2, 3}, []int64{2, 4}, -1)
		if err != nil || ax != 1 || !slices.Equal(sh, []int64{2, 4}) {
			t.Fatalf("ResolveGatherElementsShape = (%v, %d, %v)", sh, ax, err)
		}

		for _, tc := range []struct {
			d, idx []int64
			ax     int64
		}{
			{nil, nil, 0},
			{[]int64{2, 3}, []int64{2}, 0},
			{[]int64{2, 3}, []int64{2, 2}, 4},
		} {
			if _, _, err := ResolveGatherElementsShape(tc.d, tc.idx, tc.ax); !errors.Is(err, graph.ErrInvalidModel) {
				t.Errorf("ResolveGatherElementsShape(%v, %v, %d) = %v", tc.d, tc.idx, tc.ax, err)
			}
		}
	})

	t.Run("ResolveGridSampleShape", func(t *testing.T) {
		sh, err := ResolveGridSampleShape([]int64{1, 3, 4, 4}, []int64{1, 2, 5, 2})
		if err != nil || !slices.Equal(sh, []int64{1, 3, 2, 5}) {
			t.Fatalf("ResolveGridSampleShape = (%v, %v)", sh, err)
		}

		for _, tc := range []struct {
			x, g []int64
		}{
			{[]int64{1, 3, 4}, []int64{1, 2, 2, 2}},
			{[]int64{1, 3, 4, 4}, []int64{1, 2, 2, 3}},
			{[]int64{2, 3, 4, 4}, []int64{1, 2, 2, 2}},
		} {
			if _, err := ResolveGridSampleShape(tc.x, tc.g); !errors.Is(err, graph.ErrInvalidModel) {
				t.Errorf("ResolveGridSampleShape(%v, %v) = %v", tc.x, tc.g, err)
			}
		}
	})

	t.Run("inferTopK", func(t *testing.T) {
		node := graph.Node{Attributes: []graph.Attribute{
			{Name: "axis", Int: -1},
			{Name: "largest", Int: 0},
			{Name: "sorted", Int: 0},
		}}
		step := &Step{Outputs: []int{0, 1}}
		outs, err := inferTopK(node, step, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 5), infoFixed(tensor.Int64, 1)}, []int64{3}, true)
		if err != nil || outs[0].Dimensions[1].Value != 3 || outs[1].DataType != tensor.Int64 {
			t.Fatalf("inferTopK = (%+v, %v)", outs, err)
		}

		// k unknown -> unknown dim.
		outsUnk, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 5), infoFixed(tensor.Int64, 1)}, nil, false)
		if err != nil || outsUnk[0].Dimensions[1].Kind != graph.UnknownDimension {
			t.Fatalf("inferTopK unknown k = (%+v, %v)", outsUnk, err)
		}

		// Input shape unknown.
		outsNoShape, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{{DataType: tensor.Float32}, infoFixed(tensor.Int64, 1)}, nil, false)
		if err != nil || outsNoShape[0].ShapeKnown {
			t.Fatalf("inferTopK unknown shape = (%+v, %v)", outsNoShape, err)
		}

		// Error cases.
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2)}, nil, false); err == nil {
			t.Error("expected error for wrong outputs")
		}
		if _, err := inferTopK(graph.Node{Attributes: []graph.Attribute{{Name: "largest", Int: 2}}}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1)}, nil, false); err == nil {
			t.Error("expected error for invalid largest")
		}
		if _, err := inferTopK(graph.Node{Attributes: []graph.Attribute{{Name: "sorted", Int: 2}}}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1)}, nil, false); err == nil {
			t.Error("expected error for invalid sorted")
		}
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1, 1)}, nil, false); err == nil {
			t.Error("expected error for 2D k")
		}
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 2)}, nil, false); err == nil {
			t.Error("expected error for k len != 1")
		}
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32), infoFixed(tensor.Int64, 1)}, nil, false); err == nil {
			t.Error("expected error for scalar x")
		}
		if _, err := inferTopK(graph.Node{Attributes: []graph.Attribute{{Name: "axis", Int: 5}}}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1)}, nil, false); err == nil {
			t.Error("expected error for bad axis")
		}
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1)}, []int64{1, 2}, true); err == nil {
			t.Error("expected error for multiple kValues")
		}
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1)}, []int64{-1}, true); err == nil {
			t.Error("expected error for negative k")
		}
		if _, err := inferTopK(graph.Node{}, &Step{Outputs: []int{0, 1}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 1)}, []int64{5}, true); err == nil {
			t.Error("expected error for k > dim")
		}
	})

	t.Run("inferGatherElements", func(t *testing.T) {
		node := graph.Node{Attributes: []graph.Attribute{{Name: "axis", Int: 1}}}
		info, err := inferGatherElements(node, &Step{}, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3), infoFixed(tensor.Int64, 2, 2)})
		if err != nil || !info.ShapeKnown || info.Dimensions[1].Value != 2 {
			t.Fatalf("inferGatherElements = (%+v, %v)", info, err)
		}

		for _, tc := range []struct {
			name string
			node graph.Node
			in   []graph.ValueInfo
		}{
			{"arity", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 2)}},
			{"scalar_data", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32), infoFixed(tensor.Int64)}},
			{"bad_axis", graph.Node{Attributes: []graph.Attribute{{Name: "axis", Int: 9}}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2), infoFixed(tensor.Int64, 2)}},
			{"rank_mismatch", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3), infoFixed(tensor.Int64, 2)}},
		} {
			if _, err := inferGatherElements(tc.node, &Step{}, tc.in); err == nil {
				t.Errorf("inferGatherElements(%s) expected error", tc.name)
			}
		}
	})

	t.Run("inferGridSample", func(t *testing.T) {
		step20 := &Step{SchemaVersion: 20}
		info, err := inferGridSample(graph.Node{Attributes: []graph.Attribute{
			{Name: "align_corners", Int: 1},
			{Name: "padding_mode", String: []byte("border")},
		}}, step20, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 3, 4, 4), infoFixed(tensor.Float32, 1, 2, 5, 2)})
		if err != nil || step20.GridSampleMode != "linear" || !info.ShapeKnown || info.Dimensions[3].Value != 5 {
			t.Fatalf("inferGridSample opset20 = (%+v, %+v, %v)", step20, info, err)
		}

		for _, tc := range []struct {
			name string
			node graph.Node
			in   []graph.ValueInfo
		}{
			{"arity", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 1, 2, 2)}},
			{"bad_align", graph.Node{Attributes: []graph.Attribute{{Name: "align_corners", Int: 2}}}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 1, 2, 2), infoFixed(tensor.Float32, 1, 2, 2, 2)}},
			{"bad_mode", graph.Node{Attributes: []graph.Attribute{{Name: "mode", String: []byte("cubic2")}}}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 1, 2, 2), infoFixed(tensor.Float32, 1, 2, 2, 2)}},
			{"bad_pad", graph.Node{Attributes: []graph.Attribute{{Name: "padding_mode", String: []byte("wrap")}}}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 1, 2, 2), infoFixed(tensor.Float32, 1, 2, 2, 2)}},
			{"bad_x_rank", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 2, 2), infoFixed(tensor.Float32, 1, 2, 2, 2)}},
			{"bad_grid_rank", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 1, 2, 2), infoFixed(tensor.Float32, 1, 2, 2)}},
			{"bad_grid_last", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 1, 1, 2, 2), infoFixed(tensor.Float32, 1, 2, 2, 3)}},
		} {
			if _, err := inferGridSample(tc.node, &Step{SchemaVersion: 16}, tc.in); err == nil {
				t.Errorf("inferGridSample(%s) expected error", tc.name)
			}
		}
	})

	t.Run("inferEinsum", func(t *testing.T) {
		node := graph.Node{Attributes: []graph.Attribute{{Name: "equation", String: []byte("ij,jk->ik")}}}
		info, err := inferEinsum(node, &Step{}, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3), infoFixed(tensor.Float32, 3, 4)})
		if err != nil || !info.ShapeKnown || info.Dimensions[0].Value != 2 || info.Dimensions[1].Value != 4 {
			t.Fatalf("inferEinsum = (%+v, %v)", info, err)
		}

		// Unknown / symbolic dimension keeps ShapeKnown=false without error.
		unkInfo := graph.ValueInfo{DataType: tensor.Float32, ShapeKnown: true, Dimensions: []graph.Dimension{unk, dim(3)}}
		info2, err := inferEinsum(node, &Step{}, []graph.ValueInfo{unkInfo, infoFixed(tensor.Float32, 3, 4)})
		if err != nil || info2.ShapeKnown {
			t.Fatalf("inferEinsum unknown dim = (%+v, %v)", info2, err)
		}

		info3, err := inferEinsum(node, &Step{}, []graph.ValueInfo{{DataType: tensor.Float32}, infoFixed(tensor.Float32, 3, 4)})
		if err != nil || info3.ShapeKnown {
			t.Fatalf("inferEinsum unknown shape = (%+v, %v)", info3, err)
		}

		for _, tc := range []struct {
			name string
			node graph.Node
			in   []graph.ValueInfo
		}{
			{"no_inputs", node, nil},
			{"missing_eq", graph.Node{}, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3)}},
			{"bad_eq", graph.Node{Attributes: []graph.Attribute{{Name: "equation", String: []byte("")}}}, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3)}},
			{"input_count", node, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3)}},
			{"dtype_mismatch", node, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3), infoFixed(tensor.Int64, 3, 4)}},
			{"resolve_err", node, []graph.ValueInfo{infoFixed(tensor.Float32, 2, 3), infoFixed(tensor.Float32, 9, 4)}},
		} {
			if _, err := inferEinsum(tc.node, &Step{}, tc.in); err == nil {
				t.Errorf("inferEinsum(%s) expected error", tc.name)
			}
		}
	})
}

func Test_Compiler_RFDTROperators(t *testing.T) {
	registry := planRegistry(t)
	strType := onnxpb.AttributeProto_STRING
	makeInfo := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
		d := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, v := range dims {
			d[i] = &onnxpb.TensorShapeProto_Dimension{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: v}}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
				ElemType: proto.Int32(elem),
				Shape:    &onnxpb.TensorShapeProto{Dim: d},
			}}},
		}
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("rfdetr_ops"),
			Input: []*onnxpb.ValueInfoProto{
				makeInfo("x", 1, 2, 4),
				makeInfo("idx", 7, 2, 2),
				makeInfo("img", 1, 1, 1, 2, 2),
				makeInfo("grid", 1, 1, 1, 1, 2),
				makeInfo("a", 1, 2, 2),
				makeInfo("b", 1, 2, 2),
			},
			Initializer: []*onnxpb.TensorProto{
				int64Initializer("k", []int64{1}, []int64{2}),
			},
			Output: []*onnxpb.ValueInfoProto{
				untypedOutputInfo("vals", 1),
				untypedOutputInfo("idxs", 7),
				untypedOutputInfo("ge", 1),
				untypedOutputInfo("gs", 1),
				untypedOutputInfo("ei", 1),
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("TopK"), Input: []string{"x", "k"}, Output: []string{"vals", "idxs"}},
				{OpType: proto.String("GatherElements"), Input: []string{"x", "idx"}, Output: []string{"ge"}},
				{OpType: proto.String("GridSample"), Input: []string{"img", "grid"}, Output: []string{"gs"}},
				{OpType: proto.String("Einsum"), Input: []string{"a", "b"}, Output: []string{"ei"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("equation"), Type: &strType, S: []byte("ij,jk->ik")}}},
			},
		},
	}

	if _, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{}); err != nil {
		t.Fatalf("Compile() err = %v", err)
	}
}
