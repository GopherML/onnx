package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func loadUnoptimizedModel(t *testing.T, data []byte, options Options) (out *Model) {
	t.Helper()
	var err error
	if out, err = loadBytesUnoptimized(context.Background(), data, options); err != nil {
		t.Fatal(err)
	}

	return out
}

func loadBytesUnoptimized(ctx context.Context, data []byte, options Options) (out *Model, err error) {
	if options, err = validateLoad(ctx, options); err != nil {
		return nil, operationError("load", err, "")
	}

	var (
		wire     *onnxpb.ModelProto
		source   *graph.Graph
		compiled *operators.Plan
		plan     *executionPlan
	)

	if wire, err = decode.ParseModel(ctx, data, options.Limits.wire()); err != nil {
		return nil, operationError("load", err, "")
	}

	if source, err = graph.BuildWithResolver(ctx, wire, int64(len(data)), options.Limits.graph(), options.ExternalData); err != nil {
		return nil, operationError("load", err, "")
	}

	if compiled, err = compileGraph(ctx, source, options.Limits.compilation()); err != nil {
		return nil, operationError("load", err, "")
	}

	if plan, err = newExecutionPlanWithOptimize(ctx, compiled, options.Limits, options.Execution, false); err != nil {
		return nil, operationError("load", err, "")
	}

	return newModel(plan), nil
}

// buildPyTorchStyleBlockGraph constructs a realistic PyTorch-exported opset-20
// Transformer encoder block containing:
//   - static shape-calculation subgraphs (Shape -> Gather -> Unsqueeze -> Concat -> Reshape)
//   - constant weight Transpose nodes (nn.Linear [out, in] -> [in, out])
//   - redundant Identity, identity-permutation Transpose, and no-op Reshape nodes.
func buildPyTorchStyleBlockGraph(tb testing.TB, batch, seqLen, heads, headDim, ffn int64) (data []byte) {
	tb.Helper()
	hidden := heads * headDim
	scaleVal := float32(1.0 / math.Sqrt(float64(headDim)))

	ones := func(n int64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = 1
		}

		return out
	}

	zeros := func(n int64) []float32 {
		return make([]float32, n)
	}

	floatInit := func(name string, dims []int64, values []float32) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{
			Name:      proto.String(name),
			DataType:  proto.Int32(1),
			Dims:      dims,
			FloatData: values,
		}
	}

	int64Const := func(name string, dims []int64, values []int64) *onnxpb.NodeProto {
		return &onnxpb.NodeProto{
			Name:   proto.String("const_" + name),
			OpType: proto.String("Constant"),
			Output: []string{name},
			Attribute: []*onnxpb.AttributeProto{
				{
					Name: proto.String("value"),
					Type: onnxpb.AttributeProto_TENSOR.Enum(),
					T: &onnxpb.TensorProto{
						DataType:  proto.Int32(7),
						Dims:      dims,
						Int64Data: values,
					},
				},
			},
		}
	}

	permAttr := func(perm ...int64) []*onnxpb.AttributeProto {
		return []*onnxpb.AttributeProto{
			{
				Name: proto.String("perm"),
				Type: onnxpb.AttributeProto_INTS.Enum(),
				Ints: perm,
			},
		}
	}

	axisAttr := func(axis int64) []*onnxpb.AttributeProto {
		return []*onnxpb.AttributeProto{
			{
				Name: proto.String("axis"),
				Type: onnxpb.AttributeProto_INT.Enum(),
				I:    proto.Int64(axis),
			},
		}
	}

	initializers := []*onnxpb.TensorProto{
		floatInit("ln1_scale", []int64{hidden}, ones(hidden)),
		floatInit("ln1_bias", []int64{hidden}, zeros(hidden)),
		floatInit("wq_raw", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 2101)),
		floatInit("bq", []int64{hidden}, deterministicFloats(int(hidden), 2102)),
		floatInit("wk_raw", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 2103)),
		floatInit("bk", []int64{hidden}, deterministicFloats(int(hidden), 2104)),
		floatInit("wv_raw", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 2105)),
		floatInit("bv", []int64{hidden}, deterministicFloats(int(hidden), 2106)),
		floatInit("wo_raw", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 2107)),
		floatInit("bo", []int64{hidden}, deterministicFloats(int(hidden), 2108)),
		floatInit("attn_scale", []int64{1}, []float32{scaleVal}),
		floatInit("ln2_scale", []int64{hidden}, ones(hidden)),
		floatInit("ln2_bias", []int64{hidden}, zeros(hidden)),
		floatInit("w1_raw", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 2109)),
		floatInit("b1", []int64{ffn}, deterministicFloats(int(ffn), 2110)),
		floatInit("w2_raw", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 2111)),
		floatInit("b2", []int64{hidden}, deterministicFloats(int(hidden), 2112)),
	}

	nodes := []*onnxpb.NodeProto{
		// Pre-LN 1
		{Name: proto.String("ln1"), OpType: proto.String("LayerNormalization"), Input: []string{"x", "ln1_scale", "ln1_bias"}, Output: []string{"ln1_out"}},
		{Name: proto.String("ln1_id"), OpType: proto.String("Identity"), Input: []string{"ln1_out"}, Output: []string{"ln1_alias"}},

		// PyTorch-style shape math from ln1_alias: Shape -> Gather -> Unsqueeze -> Concat
		int64Const("idx_0", nil, []int64{0}),
		int64Const("idx_1", nil, []int64{1}),
		int64Const("axes_0", []int64{1}, []int64{0}),
		int64Const("const_heads", []int64{1}, []int64{heads}),
		int64Const("const_head_dim", []int64{1}, []int64{headDim}),
		int64Const("const_hidden", []int64{1}, []int64{hidden}),
		{Name: proto.String("shape_ln1"), OpType: proto.String("Shape"), Input: []string{"ln1_alias"}, Output: []string{"ln1_shape"}},
		{Name: proto.String("gather_b"), OpType: proto.String("Gather"), Input: []string{"ln1_shape", "idx_0"}, Output: []string{"dim_b"}, Attribute: axisAttr(0)},
		{Name: proto.String("unsq_b"), OpType: proto.String("Unsqueeze"), Input: []string{"dim_b", "axes_0"}, Output: []string{"b_1d"}},
		{Name: proto.String("gather_s"), OpType: proto.String("Gather"), Input: []string{"ln1_shape", "idx_1"}, Output: []string{"dim_s"}, Attribute: axisAttr(0)},
		{Name: proto.String("unsq_s"), OpType: proto.String("Unsqueeze"), Input: []string{"dim_s", "axes_0"}, Output: []string{"s_1d"}},
		{Name: proto.String("concat_qkv_shape"), OpType: proto.String("Concat"), Input: []string{"b_1d", "s_1d", "const_heads", "const_head_dim"}, Output: []string{"qkv_shape"}, Attribute: axisAttr(0)},
		{Name: proto.String("concat_merge_shape"), OpType: proto.String("Concat"), Input: []string{"b_1d", "s_1d", "const_hidden"}, Output: []string{"merge_shape"}, Attribute: axisAttr(0)},

		// Constant weight Transpose (PyTorch nn.Linear pattern) + Identity
		{Name: proto.String("wq_id"), OpType: proto.String("Identity"), Input: []string{"wq_raw"}, Output: []string{"wq_alias"}},
		{Name: proto.String("wq_t"), OpType: proto.String("Transpose"), Input: []string{"wq_alias"}, Output: []string{"wq"}, Attribute: permAttr(1, 0)},
		{Name: proto.String("wk_t"), OpType: proto.String("Transpose"), Input: []string{"wk_raw"}, Output: []string{"wk"}, Attribute: permAttr(1, 0)},
		{Name: proto.String("wv_t"), OpType: proto.String("Transpose"), Input: []string{"wv_raw"}, Output: []string{"wv"}, Attribute: permAttr(1, 0)},
		{Name: proto.String("wo_t"), OpType: proto.String("Transpose"), Input: []string{"wo_raw"}, Output: []string{"wo"}, Attribute: permAttr(1, 0)},
		{Name: proto.String("w1_t"), OpType: proto.String("Transpose"), Input: []string{"w1_raw"}, Output: []string{"w1"}, Attribute: permAttr(1, 0)},
		{Name: proto.String("w2_t"), OpType: proto.String("Transpose"), Input: []string{"w2_raw"}, Output: []string{"w2"}, Attribute: permAttr(1, 0)},

		// Q, K, V projections
		{Name: proto.String("q_mm"), OpType: proto.String("MatMul"), Input: []string{"ln1_alias", "wq"}, Output: []string{"q_lin"}},
		{Name: proto.String("q_add"), OpType: proto.String("Add"), Input: []string{"q_lin", "bq"}, Output: []string{"q_proj"}},
		{Name: proto.String("q_reshape"), OpType: proto.String("Reshape"), Input: []string{"q_proj", "qkv_shape"}, Output: []string{"q_4d"}},
		{Name: proto.String("q_noop_t"), OpType: proto.String("Transpose"), Input: []string{"q_4d"}, Output: []string{"q_4d_noop"}, Attribute: permAttr(0, 1, 2, 3)},
		{Name: proto.String("q_perm"), OpType: proto.String("Transpose"), Input: []string{"q_4d_noop"}, Output: []string{"q"}, Attribute: permAttr(0, 2, 1, 3)},

		{Name: proto.String("k_mm"), OpType: proto.String("MatMul"), Input: []string{"ln1_alias", "wk"}, Output: []string{"k_lin"}},
		{Name: proto.String("k_add"), OpType: proto.String("Add"), Input: []string{"k_lin", "bk"}, Output: []string{"k_proj"}},
		{Name: proto.String("k_reshape"), OpType: proto.String("Reshape"), Input: []string{"k_proj", "qkv_shape"}, Output: []string{"k_4d"}},
		{Name: proto.String("k_perm"), OpType: proto.String("Transpose"), Input: []string{"k_4d"}, Output: []string{"k_t"}, Attribute: permAttr(0, 2, 3, 1)},

		{Name: proto.String("v_mm"), OpType: proto.String("MatMul"), Input: []string{"ln1_alias", "wv"}, Output: []string{"v_lin"}},
		{Name: proto.String("v_add"), OpType: proto.String("Add"), Input: []string{"v_lin", "bv"}, Output: []string{"v_proj"}},
		{Name: proto.String("v_reshape"), OpType: proto.String("Reshape"), Input: []string{"v_proj", "qkv_shape"}, Output: []string{"v_4d"}},
		{Name: proto.String("v_perm"), OpType: proto.String("Transpose"), Input: []string{"v_4d"}, Output: []string{"v"}, Attribute: permAttr(0, 2, 1, 3)},

		// Attention
		{Name: proto.String("attn_scores"), OpType: proto.String("MatMul"), Input: []string{"q", "k_t"}, Output: []string{"scores"}},
		{Name: proto.String("attn_scale_mul"), OpType: proto.String("Mul"), Input: []string{"scores", "attn_scale"}, Output: []string{"scaled_scores"}},
		{Name: proto.String("attn_softmax"), OpType: proto.String("Softmax"), Input: []string{"scaled_scores"}, Output: []string{"attn_probs"}, Attribute: axisAttr(-1)},
		{Name: proto.String("attn_ctx"), OpType: proto.String("MatMul"), Input: []string{"attn_probs", "v"}, Output: []string{"ctx_4d"}},
		{Name: proto.String("ctx_perm"), OpType: proto.String("Transpose"), Input: []string{"ctx_4d"}, Output: []string{"ctx_perm_out"}, Attribute: permAttr(0, 2, 1, 3)},
		{Name: proto.String("ctx_merge"), OpType: proto.String("Reshape"), Input: []string{"ctx_perm_out", "merge_shape"}, Output: []string{"ctx_merged"}},

		// Output projection + residual 1
		{Name: proto.String("o_mm"), OpType: proto.String("MatMul"), Input: []string{"ctx_merged", "wo"}, Output: []string{"o_lin"}},
		{Name: proto.String("o_add"), OpType: proto.String("Add"), Input: []string{"o_lin", "bo"}, Output: []string{"o_proj"}},
		{Name: proto.String("res1"), OpType: proto.String("Add"), Input: []string{"x", "o_proj"}, Output: []string{"res1_out"}},

		// Pre-LN 2 + GELU FFN + residual 2 + no-op Reshape
		{Name: proto.String("ln2"), OpType: proto.String("LayerNormalization"), Input: []string{"res1_out", "ln2_scale", "ln2_bias"}, Output: []string{"ln2_out"}},
		{Name: proto.String("ffn_mm1"), OpType: proto.String("MatMul"), Input: []string{"ln2_out", "w1"}, Output: []string{"ffn_lin1"}},
		{Name: proto.String("ffn_add1"), OpType: proto.String("Add"), Input: []string{"ffn_lin1", "b1"}, Output: []string{"ffn_pre"}},
		{Name: proto.String("ffn_gelu"), OpType: proto.String("Gelu"), Input: []string{"ffn_pre"}, Output: []string{"ffn_act"}},
		{Name: proto.String("ffn_mm2"), OpType: proto.String("MatMul"), Input: []string{"ffn_act", "w2"}, Output: []string{"ffn_lin2"}},
		{Name: proto.String("ffn_add2"), OpType: proto.String("Add"), Input: []string{"ffn_lin2", "b2"}, Output: []string{"ffn_out"}},
		{Name: proto.String("res2"), OpType: proto.String("Add"), Input: []string{"res1_out", "ffn_out"}, Output: []string{"res2_out"}},
		{Name: proto.String("res2_noop_reshape"), OpType: proto.String("Reshape"), Input: []string{"res2_out", "merge_shape"}, Output: []string{"y"}},
	}

	makeTensorInfo := func(name string, dims []int64) *onnxpb.ValueInfoProto {
		shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}

		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
					},
				},
			},
		}
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("pytorch_style_block"),
			Input:       []*onnxpb.ValueInfoProto{makeTensorInfo("x", []int64{batch, seqLen, hidden})},
			Output:      []*onnxpb.ValueInfoProto{makeTensorInfo("y", []int64{batch, seqLen, hidden})},
			Initializer: initializers,
			Node:        nodes,
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func TestGraphOptimizerStaticShapeMathSubgraph(t *testing.T) {
	const (
		batch   int64 = 2
		seqLen  int64 = 8
		heads   int64 = 4
		headDim int64 = 16
		ffn     int64 = 128
	)

	data := buildPyTorchStyleBlockGraph(t, batch, seqLen, heads, headDim, ffn)
	hidden := heads * headDim
	x := floatTensor(t, []int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 1301))
	inputs := map[string]*Tensor{"x": x}

	optModel := loadedModel(t, data, Options{Limits: largeModelLimits()})
	unoptModel := loadUnoptimizedModel(t, data, Options{Limits: largeModelLimits()})

	if len(optModel.plan.steps) >= len(unoptModel.plan.steps) {
		t.Fatalf("expected step count reduction, got opt=%d unopt=%d", len(optModel.plan.steps), len(unoptModel.plan.steps))
	}

	// Verify all static Shape/Gather/Unsqueeze/Concat int64 shape-math ops were folded away.
	for _, step := range optModel.plan.steps {
		switch step.Operator {
		case "Shape", "Gather", "Unsqueeze", "Concat":
			t.Fatalf("expected %s (%s) to be folded away at load time", step.Operator, step.Name)
		}
	}

	// Verify bit-for-bit IEEE-754 float32 parity on CPU against unoptimized plan.
	optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertExactFloat32Bits(t, optOut[0].Tensor, unoptOut[0].Tensor)

	if !metalAvailable() {
		return
	}

	// Verify Metal 100% residency (HostFallbackOps==0, ScopeSubmits==1) and parity across FP32/FP16/BF16.
	precisions := []struct {
		prec WeightPrecision
		atol float64
		rtol float64
	}{
		{WeightFloat32, 5e-6, 5e-6},
		{WeightFloat16, 3e-3, 3e-3},
		{WeightBFloat16, 2e-2, 2e-2},
	}

	for _, tc := range precisions {
		t.Run("Metal_"+tc.prec.String(), func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits: largeModelLimits(),
				Execution: ExecutionOptions{
					Device:          DeviceMetal,
					WeightPrecision: tc.prec,
				},
			})
			sess := modelSession(t, gpuModel)
			gpuOut, gpuErr := sess.Run(context.Background(), inputs, RunOptions{})
			if gpuErr != nil {
				t.Fatal(gpuErr)
			}

			ms := gpuModel.GPUStats()
			ss, statsErr := sess.GPUStats()
			if statsErr != nil {
				t.Fatal(statsErr)
			}

			if ss.HostFallbackOps != 0 || ss.ScopeSubmits != 1 || ss.HostDownloads != 1 {
				t.Fatalf("expected 100%% GPU-resident 1-Scope execution, got %+v", ss)
			}

			if tc.prec != WeightFloat32 && ms.ReducedPrecisionTensors != 10 {
				t.Fatalf("expected all 10 eligible weights (4 LN + 6 folded transposed MatMul weights) in %s, got %d", tc.prec, ms.ReducedPrecisionTensors)
			}

			compareOutputsAgainstCPU(t, unoptOut, gpuOut, tc.atol, tc.rtol)
		})
	}
}

func TestGraphOptimizerShapeStartEndAndDynamic(t *testing.T) {
	makeShapeWire := func(dims []*onnxpb.TensorShapeProto_Dimension, start, end *int64) *onnxpb.ModelProto {
		attrs := []*onnxpb.AttributeProto{}
		if start != nil {
			attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: start})
		}

		if end != nil {
			attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: end})
		}

		return &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("shape_slice"),
				Input: []*onnxpb.ValueInfoProto{
					{
						Name: proto.String("x"),
						Type: &onnxpb.TypeProto{
							Value: &onnxpb.TypeProto_TensorType{
								TensorType: &onnxpb.TypeProto_Tensor{
									ElemType: proto.Int32(1),
									Shape:    &onnxpb.TensorShapeProto{Dim: dims},
								},
							},
						},
					},
				},
				Output: []*onnxpb.ValueInfoProto{
					{
						Name: proto.String("y"),
						Type: &onnxpb.TypeProto{
							Value: &onnxpb.TypeProto_TensorType{
								TensorType: &onnxpb.TypeProto_Tensor{
									ElemType: proto.Int32(7),
								},
							},
						},
					},
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("shape"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"y"}, Attribute: attrs},
				},
			},
		}
	}

	fixedDims := []*onnxpb.TensorShapeProto_Dimension{
		{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
		{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 3}},
		{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}},
		{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 5}},
	}

	t.Run("static_start_end_folded", func(t *testing.T) {
		wire := makeShapeWire(fixedDims, proto.Int64(1), proto.Int64(-1))
		data := modelBytes(t, wire)
		model := loadedModel(t, data, Options{})
		if len(model.plan.steps) != 1 || model.plan.steps[0].Operator != "Constant" {
			t.Fatalf("expected Shape(start=1, end=-1) to fold to Constant, got %+v", model.plan.steps)
		}

		x := floatTensor(t, []int64{2, 3, 4, 5}, make([]float32, 120))
		out, err := modelSession(t, model).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		got, err := out[0].Tensor.Int64Values()
		if err != nil || !slices.Equal(got, []int64{3, 4}) {
			t.Fatalf("got %v, %v; want [3 4]", got, err)
		}
	})

	t.Run("symbolic_shape_stays_dynamic", func(t *testing.T) {
		symDims := []*onnxpb.TensorShapeProto_Dimension{
			{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "B"}},
			{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 3}},
		}
		wire := makeShapeWire(symDims, nil, nil)
		data := modelBytes(t, wire)
		model := loadedModel(t, data, Options{})
		if len(model.plan.steps) != 1 || model.plan.steps[0].Operator != "Shape" {
			t.Fatalf("expected symbolic Shape to stay unfolded, got %+v", model.plan.steps)
		}

		sess := modelSession(t, model)
		for _, batch := range []int64{2, 5} {
			x := floatTensor(t, []int64{batch, 3}, make([]float32, batch*3))
			out, err := sess.Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			got, err := out[0].Tensor.Int64Values()
			if err != nil || !slices.Equal(got, []int64{batch, 3}) {
				t.Fatalf("got %v, %v; want [%d 3]", got, err, batch)
			}
		}
	})
}

func TestGraphOptimizerConstantWeightTransposePrecision(t *testing.T) {
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("const_weight_transpose"),
			Input: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{
						Value: &onnxpb.TypeProto_TensorType{
							TensorType: &onnxpb.TypeProto_Tensor{
								ElemType: proto.Int32(1),
								Shape: &onnxpb.TensorShapeProto{
									Dim: []*onnxpb.TensorShapeProto_Dimension{
										{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
										{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}},
									},
								},
							},
						},
					},
				},
			},
			Output: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{
						Value: &onnxpb.TypeProto_TensorType{
							TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)},
						},
					},
				},
			},
			Initializer: []*onnxpb.TensorProto{
				{
					Name:      proto.String("w_raw"),
					DataType:  proto.Int32(1),
					Dims:      []int64{6, 4},
					FloatData: deterministicFloats(24, 99),
				},
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("t_w"),
					OpType: proto.String("Transpose"),
					Input:  []string{"w_raw"},
					Output: []string{"w_t"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}},
					},
				},
				{
					Name:   proto.String("mm"),
					OpType: proto.String("MatMul"),
					Input:  []string{"x", "w_t"},
					Output: []string{"y"},
				},
			},
		},
	}

	data := modelBytes(t, wire)
	x := floatTensor(t, []int64{2, 4}, deterministicFloats(8, 77))
	inputs := map[string]*Tensor{"x": x}

	optModel := loadedModel(t, data, Options{})
	unoptModel := loadUnoptimizedModel(t, data, Options{})

	if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "Constant" || optModel.plan.steps[1].Operator != "MatMul" {
		t.Fatalf("expected [Constant, MatMul], got %+v", optModel.plan.steps)
	}

	if optModel.plan.values[optModel.plan.indices["w_raw"]].Default != nil {
		t.Fatal("dead untransposed initializer was not released")
	}

	optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertExactFloat32Bits(t, optOut[0].Tensor, unoptOut[0].Tensor)

	if !metalAvailable() {
		return
	}

	for _, prec := range []WeightPrecision{WeightFloat16, WeightBFloat16} {
		t.Run(prec.String(), func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec},
			})
			sess := modelSession(t, gpuModel)
			gpuOut, runErr := sess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			ms := gpuModel.GPUStats()
			ss, statsErr := sess.GPUStats()
			if statsErr != nil {
				t.Fatal(statsErr)
			}

			if ms.WeightTensors != 1 || ms.ReducedPrecisionTensors != 1 {
				t.Fatalf("expected 1 folded reduced-precision weight, got %+v", ms)
			}

			if ss.DeviceOps != 1 || ss.HostFallbackOps != 0 || ss.ScopeSubmits != 1 {
				t.Fatalf("expected single GPU MatMul dispatch, got %+v", ss)
			}

			compareOutputsAgainstCPU(t, unoptOut, gpuOut, 2e-2, 2e-2)
		})
	}
}

func TestGraphOptimizerNoopEliminationAndContracts(t *testing.T) {
	t.Run("aliased_outputs_remain_independent", func(t *testing.T) {
		wire := modelWire(t, "profile/identity")
		wire.Graph.Input[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}
		wire.Graph.Output[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}
		wire.Graph.Node = []*onnxpb.NodeProto{
			{Name: proto.String("id_mid"), OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"mid"}},
			{Name: proto.String("t_noop"), OpType: proto.String("Transpose"), Input: []string{"mid"}, Output: []string{"t_out"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1}}}},
			{Name: proto.String("r_noop"), OpType: proto.String("Reshape"), Input: []string{"t_out", "same_shape"}, Output: []string{"r_out"}},
			{Name: proto.String("out1"), OpType: proto.String("Identity"), Input: []string{"r_out"}, Output: []string{"y"}},
			{Name: proto.String("out2"), OpType: proto.String("Identity"), Input: []string{"r_out"}, Output: []string{"y2"}},
		}
		wire.Graph.Initializer = []*onnxpb.TensorProto{
			{Name: proto.String("same_shape"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{1, 2}},
		}
		out2 := proto.Clone(wire.Graph.Output[0]).(*onnxpb.ValueInfoProto)
		out2.Name = proto.String("y2")
		wire.Graph.Output = append(wire.Graph.Output, out2)

		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 2 {
			t.Fatalf("expected only the 2 graph-output Identity steps, got %d: %+v", len(model.plan.steps), model.plan.steps)
		}

		x := floatTensor(t, []int64{1, 2}, []float32{3.5, -2.25})
		outputs, err := modelSession(t, model).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil || len(outputs) != 2 {
			t.Fatalf("outputs: %v, %v", outputs, err)
		}

		if outputs[0].Tensor.value == outputs[1].Tensor.value || outputs[0].Tensor.value == x.value || outputs[1].Tensor.value == x.value {
			t.Fatal("aliased graph outputs must own independent tensor copies")
		}

		assertFloats(t, outputs[0].Tensor, []int64{1, 2}, []float32{3.5, -2.25})
		assertFloats(t, outputs[1].Tensor, []int64{1, 2}, []float32{3.5, -2.25})
	})

	t.Run("unconsumed_invalid_node_preserves_runtime_error", func(t *testing.T) {
		wire := modelWire(t, "m2/models/reshape_zero_infer_float32")
		// Add a second valid output while keeping the Reshape unconsumed and fed an invalid runtime shape.
		wire.Graph.Node = append(wire.Graph.Node, &onnxpb.NodeProto{
			Name: proto.String("id_out"), OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"out_x"},
		})
		wire.Graph.Output = []*onnxpb.ValueInfoProto{
			{
				Name: proto.String("out_x"),
				Type: &onnxpb.TypeProto{
					Value: &onnxpb.TypeProto_TensorType{
						TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)},
					},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		sess := modelSession(t, model)
		inputs := map[string]*Tensor{
			"x":     floatTensor(t, []int64{2, 3, 4}, make([]float32, 24)),
			"shape": intTensor(t, []int64{2}, []int64{-1, -1}),
		}
		if outputs, err := sess.Run(context.Background(), inputs, RunOptions{}); outputs != nil || !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("expected runtime error from unconsumed invalid Reshape, got %v, %v", outputs, err)
		}
	})
}

func TestGraphOptimizerLoadBudgetGuardAndCancellation(t *testing.T) {
	// Build a constant MatMul [32, 32] x [32, 32] -> [32, 32] (4096 bytes).
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("budget_fold"),
			Output: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{
						Value: &onnxpb.TypeProto_TensorType{
							TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)},
						},
					},
				},
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("a"), DataType: proto.Int32(1), Dims: []int64{32, 32}, FloatData: deterministicFloats(1024, 1)},
				{Name: proto.String("b"), DataType: proto.Int32(1), Dims: []int64{32, 32}, FloatData: deterministicFloats(1024, 2)},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	unopt := loadUnoptimizedModel(t, data, Options{})
	folded := loadedModel(t, data, Options{})
	if len(folded.plan.steps) != 1 || folded.plan.steps[0].Operator != "Constant" {
		t.Fatalf("expected constant MatMul to fold under default budget, got %+v", folded.plan.steps)
	}

	// Set MaxLoadBytes to allow loading the unoptimized plan, but NOT the extra 4096B folded constant.
	tightLimit := unopt.plan.loadBytes - unopt.plan.callBytes + 512
	skipped := loadedModel(t, data, Options{Limits: Limits{MaxLoadBytes: tightLimit}})
	if len(skipped.plan.steps) != 1 || skipped.plan.steps[0].Operator != "MatMul" {
		t.Fatalf("expected oversized fold to be skipped gracefully under MaxLoadBytes=%d, got %+v", tightLimit, skipped.plan.steps)
	}

	foldedOut, err := modelSession(t, folded).Run(context.Background(), nil, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	skippedOut, err := modelSession(t, skipped).Run(context.Background(), nil, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertExactFloat32Bits(t, foldedOut[0].Tensor, skippedOut[0].Tensor)

	// Cancelled context fails Load cleanly.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if model, loadErr := LoadBytes(ctx, data, Options{}); model != nil || !errors.Is(loadErr, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v, %v", model, loadErr)
	}
}

func TestGraphOptimizerPureOpsBitExact(t *testing.T) {
	// Exercise a chain of pure ops: Add -> Relu -> Sigmoid -> Tanh -> Gelu -> Softmax -> Flatten -> Unsqueeze -> Squeeze -> Concat.
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("pure_ops_fold"),
			Output: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{
						Value: &onnxpb.TypeProto_TensorType{
							TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)},
						},
					},
				},
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("a"), DataType: proto.Int32(1), Dims: []int64{2, 4}, FloatData: []float32{-1.5, -0.25, 0, 0.5, 1.0, 2.0, -3.0, 0.75}},
				{Name: proto.String("b"), DataType: proto.Int32(1), Dims: []int64{2, 4}, FloatData: []float32{0.5, 0.5, 0.5, 0.5, -0.5, 0.25, 4.0, -0.25}},
				{Name: proto.String("axes0"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("n0"), OpType: proto.String("Add"), Input: []string{"a", "b"}, Output: []string{"v0"}},
				{Name: proto.String("n1"), OpType: proto.String("Sub"), Input: []string{"v0", "b"}, Output: []string{"v1"}},
				{Name: proto.String("n2"), OpType: proto.String("Mul"), Input: []string{"v1", "a"}, Output: []string{"v2"}},
				{Name: proto.String("n3"), OpType: proto.String("Div"), Input: []string{"v2", "b"}, Output: []string{"v3"}},
				{Name: proto.String("n4"), OpType: proto.String("Relu"), Input: []string{"v3"}, Output: []string{"v4"}},
				{Name: proto.String("n5"), OpType: proto.String("Sigmoid"), Input: []string{"v4"}, Output: []string{"v5"}},
				{Name: proto.String("n6"), OpType: proto.String("Tanh"), Input: []string{"v5"}, Output: []string{"v6"}},
				{Name: proto.String("n7"), OpType: proto.String("Gelu"), Input: []string{"v6"}, Output: []string{"v7"}},
				{Name: proto.String("n8"), OpType: proto.String("Softmax"), Input: []string{"v7"}, Output: []string{"v8"}},
				{Name: proto.String("n9"), OpType: proto.String("Flatten"), Input: []string{"v8"}, Output: []string{"v9"}},
				{Name: proto.String("n10"), OpType: proto.String("Unsqueeze"), Input: []string{"v9", "axes0"}, Output: []string{"v10"}},
				{Name: proto.String("n11"), OpType: proto.String("Squeeze"), Input: []string{"v10", "axes0"}, Output: []string{"v11"}},
				{Name: proto.String("n12"), OpType: proto.String("Concat"), Input: []string{"v11", "v9"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
			},
		},
	}

	data := modelBytes(t, wire)
	opt := loadedModel(t, data, Options{})
	unopt := loadUnoptimizedModel(t, data, Options{})

	if len(opt.plan.steps) != 1 || opt.plan.steps[0].Operator != "Constant" {
		t.Fatalf("expected entire pure chain to fold into 1 Constant, got %d steps: %+v", len(opt.plan.steps), opt.plan.steps)
	}

	optOut, err := modelSession(t, opt).Run(context.Background(), nil, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	unoptOut, err := modelSession(t, unopt).Run(context.Background(), nil, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertExactFloat32Bits(t, optOut[0].Tensor, unoptOut[0].Tensor)
}

func assertExactFloat32Bits(t *testing.T, got, want *Tensor) {
	t.Helper()
	if !slices.Equal(got.Shape(), want.Shape()) {
		t.Fatalf("shape mismatch: got %v, want %v", got.Shape(), want.Shape())
	}

	gv, err := got.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	wv, err := want.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	for i := range wv {
		if math.Float32bits(gv[i]) != math.Float32bits(wv[i]) {
			t.Fatalf("index %d bit mismatch: got %g (0x%08x), want %g (0x%08x)", i, gv[i], math.Float32bits(gv[i]), wv[i], math.Float32bits(wv[i]))
		}
	}
}

func TestPyTorchStyleBlockResidencyLog(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable")
	}

	const (
		batch   int64 = 1
		seqLen  int64 = 16
		heads   int64 = 8
		headDim int64 = 64
		ffn     int64 = 2048
	)

	graphBytes := buildPyTorchStyleBlockGraph(t, batch, seqLen, heads, headDim, ffn)
	hidden := heads * headDim
	x, err := NewFloat32([]int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 1301))
	if err != nil {
		t.Fatal(err)
	}

	inputs := map[string]*Tensor{"x": x}
	for _, prec := range []WeightPrecision{WeightFloat32, WeightFloat16, WeightBFloat16} {
		model := loadedModel(t, graphBytes, Options{
			Limits: largeModelLimits(),
			Execution: ExecutionOptions{
				Device:          DeviceMetal,
				WeightPrecision: prec,
			},
		})
		sess := modelSession(t, model)
		if _, err = sess.Run(context.Background(), inputs, RunOptions{}); err != nil {
			t.Fatal(err)
		}

		ms := model.GPUStats()
		ss, err := sess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		t.Logf("PyTorchStyleBlock (%s): steps=%d DeviceOps=%d HostFallbackOps=%d ScopeSubmits=%d HostDownloads=%d ActivationBuffers=%d ActivationBytes=%d WeightTensors=%d WeightBytes=%d ReducedPrec=%d",
			prec, len(model.plan.steps), ss.DeviceOps, ss.HostFallbackOps, ss.ScopeSubmits, ss.HostDownloads,
			ss.ActivationBuffers, ss.ActivationBytes, ms.WeightTensors, ms.WeightBytes, ms.ReducedPrecisionTensors)
	}
}

func TestGraphOptimizerMatMulAddToGemmFusion(t *testing.T) {
	type testcase struct {
		name      string
		aInfo     *onnxpb.ValueInfoProto
		cShape    []int64
		cFirst    bool
		runBatch  int64
		seedShift int
	}

	tests := []testcase{
		{name: "bias_1d_right", aInfo: makeFixedFloatValueInfo("a", []int64{4, 8}), cShape: []int64{6}, runBatch: 4, seedShift: 1},
		{name: "bias_1d_left_commutative", aInfo: makeFixedFloatValueInfo("a", []int64{4, 8}), cShape: []int64{6}, cFirst: true, runBatch: 4, seedShift: 2},
		{name: "bias_scalar", aInfo: makeFixedFloatValueInfo("a", []int64{4, 8}), cShape: nil, runBatch: 4, seedShift: 3},
		{name: "bias_1_n", aInfo: makeFixedFloatValueInfo("a", []int64{4, 8}), cShape: []int64{1, 6}, runBatch: 4, seedShift: 4},
		{name: "bias_m_1", aInfo: makeFixedFloatValueInfo("a", []int64{4, 8}), cShape: []int64{4, 1}, runBatch: 4, seedShift: 5},
		{name: "bias_m_n", aInfo: makeFixedFloatValueInfo("a", []int64{4, 8}), cShape: []int64{4, 6}, runBatch: 4, seedShift: 6},
		{name: "dynamic_batch_bias_1d", aInfo: makeDynamicFloatValueInfo("a", "batch", 8), cShape: []int64{6}, runBatch: 5, seedShift: 7},
		{name: "dynamic_batch_bias_1_n", aInfo: makeDynamicFloatValueInfo("a", "batch", 8), cShape: []int64{1, 6}, cFirst: true, runBatch: 5, seedShift: 8},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cCount := int64(1)
			for _, d := range tt.cShape {
				cCount *= d
			}

			addInputs := []string{"prod", "c"}
			if tt.cFirst {
				addInputs = []string{"c", "prod"}
			}

			outInfo := makeFixedFloatValueInfo("y", []int64{4, 6})
			if tt.runBatch != 4 {
				outInfo = makeDynamicFloatValueInfo("y", "batch", 6)
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("matmul_add_gemm_" + tt.name),
					Input:  []*onnxpb.ValueInfoProto{tt.aInfo},
					Output: []*onnxpb.ValueInfoProto{outInfo},
					Initializer: []*onnxpb.TensorProto{
						makeFloatInitializer("b", []int64{8, 6}, deterministicFloats(48, 6100+tt.seedShift)),
						makeFloatInitializer("c", tt.cShape, deterministicFloats(int(cCount), 6200+tt.seedShift)),
					},
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"prod"}},
						{Name: proto.String("add"), OpType: proto.String("Add"), Input: addInputs, Output: []string{"y"}},
					},
				},
			}

			graphBytes := modelBytes(t, wire)
			optModel := loadedModel(t, graphBytes, Options{})
			if len(optModel.plan.steps) != 1 || optModel.plan.steps[0].Operator != "Gemm" {
				t.Fatalf("expected 1 fused Gemm step, got %d steps (%v)", len(optModel.plan.steps), optModel.plan.steps)
			}

			step := optModel.plan.steps[0]
			if step.Gemm.Alpha != 1 || step.Gemm.Beta != 1 || step.Gemm.TransposeA || step.Gemm.TransposeB {
				t.Fatalf("unexpected fused Gemm config: %+v", step.Gemm)
			}

			inputs := map[string]*Tensor{
				"a": floatTensor(t, []int64{tt.runBatch, 8}, deterministicFloats(int(tt.runBatch*8), 6300+tt.seedShift)),
			}

			unoptModel := loadUnoptimizedModel(t, graphBytes, Options{})
			unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, unoptOut, optOut, 1e-6, 1e-6)

			if metalAvailable() {
				for _, prec := range []struct {
					precision WeightPrecision
					atol      float64
				}{
					{WeightFloat32, 1e-5},
					{WeightFloat16, 1e-2},
					{WeightBFloat16, 5e-2},
				} {
					gpuModel := loadedModel(t, graphBytes, Options{
						Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
					})
					mStats := gpuModel.GPUStats()
					if prec.precision != WeightFloat32 && mStats.ReducedPrecisionTensors != 1 {
						t.Fatalf("%s: expected 1 reduced-precision weight (B only, C stays FP32), got %+v", prec.precision, mStats)
					}

					gpuSess := modelSession(t, gpuModel)
					gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					sStats, statsErr := gpuSess.GPUStats()
					if statsErr != nil || sStats.DeviceOps != 1 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
						t.Fatalf("%s: expected 1 Metal DeviceOp, got %+v err=%v", prec.precision, sStats, statsErr)
					}

					compareOutputsAgainstCPU(t, unoptOut, gpuOut, prec.atol, prec.atol)
				}
			}
		})
	}
}

func TestGraphOptimizerMatMulAddToGemmSafety(t *testing.T) {
	t.Run("multi_consumer_matmul_not_fused", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("multi_consumer_mm"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("a", []int64{3, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{3, 5}), makeFixedFloatValueInfo("r", []int64{3, 5})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b", []int64{4, 5}, deterministicFloats(20, 6401)),
					makeFloatInitializer("c", []int64{5}, deterministicFloats(5, 6402)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"prod"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"prod", "c"}, Output: []string{"y"}},
					{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"prod"}, Output: []string{"r"}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 3 || model.plan.steps[0].Operator != "MatMul" || model.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected multi-consumer MatMul+Add to remain unfused, got %d steps", len(model.plan.steps))
		}
	})

	t.Run("graph_output_matmul_not_fused", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("graph_output_mm"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("a", []int64{3, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{3, 5}), makeFixedFloatValueInfo("prod", []int64{3, 5})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b", []int64{4, 5}, deterministicFloats(20, 6411)),
					makeFloatInitializer("c", []int64{5}, deterministicFloats(5, 6412)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"prod"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"prod", "c"}, Output: []string{"y"}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 2 || model.plan.steps[0].Operator != "MatMul" || model.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected graph-output MatMul+Add to remain unfused, got %d steps", len(model.plan.steps))
		}
	})

	t.Run("rank3_matmul_add_not_fused", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("rank3_mm_add"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("a", []int64{2, 3, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 3, 5})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b", []int64{4, 5}, deterministicFloats(20, 6421)),
					makeFloatInitializer("c", []int64{5}, deterministicFloats(5, 6422)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"prod"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"prod", "c"}, Output: []string{"y"}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 2 || model.plan.steps[0].Operator != "MatMul" || model.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected rank-3 MatMul+Add to remain unfused, got %d steps", len(model.plan.steps))
		}
	})

	t.Run("dynamic_rank_matmul_add_not_fused", func(t *testing.T) {
		// Reshape with a dynamic-length target shape produces an intermediate with unknown rank.
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("dynamic_rank_mm_add"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{8}),
					makeDynamicInt64VectorValueInfo("target_shape", "rank"),
				},
				Output: []*onnxpb.ValueInfoProto{makeDynamicFloatValueInfo("y", "m", 5)},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b", []int64{4, 5}, deterministicFloats(20, 6431)),
					makeFloatInitializer("c", []int64{5}, deterministicFloats(5, 6432)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("resh"), OpType: proto.String("Reshape"), Input: []string{"x", "target_shape"}, Output: []string{"a"}},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"prod"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"prod", "c"}, Output: []string{"y"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		model := loadedModel(t, graphBytes, Options{})
		if len(model.plan.steps) != 3 || model.plan.steps[1].Operator != "MatMul" || model.plan.steps[2].Operator != "Add" {
			t.Fatalf("expected dynamic-rank MatMul+Add to remain unfused, got %d steps", len(model.plan.steps))
		}

		targetShape, err := NewInt64([]int64{2}, []int64{2, 4})
		if err != nil {
			t.Fatal(err)
		}

		inputs := map[string]*Tensor{
			"x":            floatTensor(t, []int64{8}, deterministicFloats(8, 6433)),
			"target_shape": targetShape,
		}
		if _, err = modelSession(t, model).Run(context.Background(), inputs, RunOptions{}); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("bidirectional_broadcast_not_fused", func(t *testing.T) {
		// MatMul([1, 3], [3, 4]) -> [1, 4]; Add([1, 4], [2, 4]) -> [2, 4].
		// Gemm only allows unidirectional broadcast of C to [1, 4], so fusing would fail at runtime.
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("bidirectional_broadcast_mm_add"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("a", []int64{1, 3})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b", []int64{3, 4}, deterministicFloats(12, 6441)),
					makeFloatInitializer("c", []int64{2, 4}, deterministicFloats(8, 6442)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b"}, Output: []string{"prod"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"prod", "c"}, Output: []string{"y"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		optModel := loadedModel(t, graphBytes, Options{})
		if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "MatMul" || optModel.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected bidirectional-broadcast MatMul+Add to remain unfused, got %d steps", len(optModel.plan.steps))
		}

		inputs := map[string]*Tensor{
			"a": floatTensor(t, []int64{1, 3}, deterministicFloats(3, 6443)),
		}
		unoptOut, err := modelSession(t, loadUnoptimizedModel(t, graphBytes, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})
}

func TestGraphOptimizerONNX12ConstantFolding(t *testing.T) {
	t.Run("opset13_all_six_ops_fold_bit_exact", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx12_fold_opset13"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 1})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 1})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("c0", []int64{2, 4}, []float32{-3, -1, 0.5, 4, -2, 0.25, 1.5, 9}),
					makeFloatInitializer("cmin", nil, []float32{-2}),
					makeFloatInitializer("cmax", nil, []float32{4}),
					makeFloatInitializer("cexp", nil, []float32{2}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("n0"), OpType: proto.String("Clip"), Input: []string{"c0", "cmin", "cmax"}, Output: []string{"v0"}},
					{
						Name:      proto.String("n1"),
						OpType:    proto.String("LeakyRelu"),
						Input:     []string{"v0"},
						Output:    []string{"v1"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.1)}},
					},
					{Name: proto.String("n2"), OpType: proto.String("Erf"), Input: []string{"v1"}, Output: []string{"v2"}},
					{Name: proto.String("n3"), OpType: proto.String("Pow"), Input: []string{"v2", "cexp"}, Output: []string{"v3"}},
					{Name: proto.String("n4"), OpType: proto.String("Sqrt"), Input: []string{"v3"}, Output: []string{"v4"}},
					{
						Name:      proto.String("n5"),
						OpType:    proto.String("ReduceMean"),
						Input:     []string{"v4"},
						Output:    []string{"v5"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}},
					},
					{Name: proto.String("n6"), OpType: proto.String("Add"), Input: []string{"x", "v5"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "Constant" || optModel.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected 6 pure ONNX-12 ops to fold into [Constant, Add], got %d steps: %+v", len(optModel.plan.steps), optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 1}, []float32{1, -1})}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("opset20_reducemean_and_clip_empty_slot_fold", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx12_fold_opset20"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 1})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 1})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("c0", []int64{2, 3}, []float32{1, 5, 10, -2, 3, 6}),
					makeFloatInitializer("cmax", nil, []float32{4}),
					{Name: proto.String("axes"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"c0", "", "cmax"}, Output: []string{"v0"}},
					{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: []string{"v0", "axes"}, Output: []string{"v1"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x", "v1"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "Constant" || optModel.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected opset-20 Clip+ReduceMean to fold into [Constant, Add], got %d steps", len(optModel.plan.steps))
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 1}, []float32{0.5, -0.5})}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})
}

func TestGraphOptimizerGeluFusion(t *testing.T) {
	type testcase struct {
		name      string
		opset     int64
		constDims []int64
		nodes     []*onnxpb.NodeProto
	}

	tests := []testcase{
		{
			name:  "opset13_patternA_standard",
			opset: 13,
			nodes: []*onnxpb.NodeProto{
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"x", "sqrt2"}, Output: []string{"d"}},
				{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"d"}, Output: []string{"e"}},
				{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"e", "one"}, Output: []string{"a"}},
				{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"x", "a"}, Output: []string{"m1"}},
				{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"m1", "half"}, Output: []string{"y"}},
			},
		},
		{
			name:  "opset17_patternA_swapped_commutative",
			opset: 17,
			nodes: []*onnxpb.NodeProto{
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"x", "sqrt2"}, Output: []string{"d"}},
				{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"d"}, Output: []string{"e"}},
				{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"one", "e"}, Output: []string{"a"}},
				{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"a", "x"}, Output: []string{"m1"}},
				{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"half", "m1"}, Output: []string{"y"}},
			},
		},
		{
			name:  "opset13_patternB_pytorch_halfx_first",
			opset: 13,
			nodes: []*onnxpb.NodeProto{
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"x", "sqrt2"}, Output: []string{"d"}},
				{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"d"}, Output: []string{"e"}},
				{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"e", "one"}, Output: []string{"a"}},
				{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"x", "half"}, Output: []string{"hx"}},
				{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"hx", "a"}, Output: []string{"y"}},
			},
		},
		{
			name:      "opset17_patternB_swapped_rank1_consts",
			opset:     17,
			constDims: []int64{1},
			nodes: []*onnxpb.NodeProto{
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"x", "sqrt2"}, Output: []string{"d"}},
				{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"d"}, Output: []string{"e"}},
				{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"one", "e"}, Output: []string{"a"}},
				{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"half", "x"}, Output: []string{"hx"}},
				{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"a", "hx"}, Output: []string{"y"}},
			},
		},
		{
			name:  "opset13_patternC_half_add_first",
			opset: 13,
			nodes: []*onnxpb.NodeProto{
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"x", "sqrt2"}, Output: []string{"d"}},
				{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"d"}, Output: []string{"e"}},
				{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"e", "one"}, Output: []string{"a"}},
				{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"half", "a"}, Output: []string{"ha"}},
				{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"x", "ha"}, Output: []string{"y"}},
			},
		},
	}

	xData := deterministicFloats(2*8*16, 9101)
	xTensor := floatTensor(t, []int64{2, 8, 16}, xData)
	inputs := map[string]*Tensor{"x": xTensor}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("gelu_fusion_" + tt.name),
					Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 8, 16})},
					Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 8, 16})},
					Initializer: []*onnxpb.TensorProto{
						makeFloatInitializer("sqrt2", tt.constDims, []float32{float32(math.Sqrt2)}),
						makeFloatInitializer("one", tt.constDims, []float32{1}),
						makeFloatInitializer("half", tt.constDims, []float32{0.5}),
					},
					Node: tt.nodes,
				},
			}

			data := modelBytes(t, wire)
			unoptModel := loadUnoptimizedModel(t, data, Options{})
			optModel := loadedModel(t, data, Options{})
			if len(optModel.plan.steps) != 1 || optModel.plan.steps[0].Operator != "Gelu" || optModel.plan.steps[0].Approximate != "none" {
				t.Fatalf("expected single fused Gelu(none) step, got %+v", optModel.plan.steps)
			}

			unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, unoptOut, optOut, 1e-6, 1e-6)

			if metalAvailable() {
				gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32}})
				gpuSess := modelSession(t, gpuModel)
				gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				stats, statsErr := gpuSess.GPUStats()
				if statsErr != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("unexpected Metal GELU stats: %+v err=%v", stats, statsErr)
				}

				compareOutputsAgainstCPU(t, unoptOut, gpuOut, 1e-5, 1e-5)
			}
		})
	}
}

func TestGraphOptimizerGeluFusionSafety(t *testing.T) {
	type testcase struct {
		name  string
		wire  *onnxpb.ModelProto
		steps int
	}

	makeBase := func(sqrt2, one, half float32) *onnxpb.ModelProto {
		return &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("gelu_safety"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("sqrt2", nil, []float32{sqrt2}),
					makeFloatInitializer("one", nil, []float32{one}),
					makeFloatInitializer("half", nil, []float32{half}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"x", "sqrt2"}, Output: []string{"d"}},
					{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"d"}, Output: []string{"e"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"e", "one"}, Output: []string{"a"}},
					{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"x", "a"}, Output: []string{"m1"}},
					{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"m1", "half"}, Output: []string{"y"}},
				},
			},
		}
	}

	multiConsumer := makeBase(float32(math.Sqrt2), 1, 0.5)
	multiConsumer.Graph.Output = append(multiConsumer.Graph.Output, makeFixedFloatValueInfo("z", []int64{2, 4}))
	multiConsumer.Graph.Node = append(multiConsumer.Graph.Node, &onnxpb.NodeProto{
		Name: proto.String("extra"), OpType: proto.String("Add"), Input: []string{"e", "x"}, Output: []string{"z"},
	})

	graphOutputIntermediate := makeBase(float32(math.Sqrt2), 1, 0.5)
	graphOutputIntermediate.Graph.Output = append(graphOutputIntermediate.Graph.Output, makeFixedFloatValueInfo("d", []int64{2, 4}))

	tests := []testcase{
		{name: "multi_consumer_erf_not_fused", wire: multiConsumer, steps: 6},
		{name: "graph_output_div_not_fused", wire: graphOutputIntermediate, steps: 5},
		{name: "bad_sqrt2_not_fused", wire: makeBase(1.4143, 1, 0.5), steps: 5},
		{name: "bad_one_not_fused", wire: makeBase(float32(math.Sqrt2), 1.001, 0.5), steps: 5},
		{name: "bad_half_not_fused", wire: makeBase(float32(math.Sqrt2), 1, 0.501), steps: 5},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := loadedModel(t, modelBytes(t, tt.wire), Options{})
			if len(model.plan.steps) != tt.steps {
				t.Fatalf("expected %d unfused steps, got %d", tt.steps, len(model.plan.steps))
			}

			for _, step := range model.plan.steps {
				if step.Operator == "Gelu" {
					t.Fatalf("unexpected Gelu fusion in safety case %s", tt.name)
				}
			}
		})
	}
}

func TestGraphOptimizerLayerNormFusion(t *testing.T) {
	type testcase struct {
		name          string
		opset         int64
		useMulSquare  bool
		withBias      bool
		withResidual  bool
		swapComm      bool
		positiveAxis  bool
		expectedSteps int
	}

	tests := []testcase{
		{name: "opset13_pow_with_bias", opset: 13, useMulSquare: false, withBias: true, expectedSteps: 1},
		{name: "opset13_mul_no_bias_with_residual", opset: 13, useMulSquare: true, withBias: false, withResidual: true, expectedSteps: 2},
		{name: "opset17_pow_comm_positive_axis", opset: 17, useMulSquare: false, withBias: true, swapComm: true, positiveAxis: true, expectedSteps: 1},
		{name: "opset20_schema18_axes_with_bias", opset: 20, useMulSquare: false, withBias: true, expectedSteps: 1},
		{name: "opset20_schema18_mul_no_bias", opset: 20, useMulSquare: true, withBias: false, expectedSteps: 1},
	}

	const (
		batch  int64 = 2
		seqLen int64 = 6
		hidden int64 = 16
	)

	xTensor := floatTensor(t, []int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 9201))
	inputs := map[string]*Tensor{"x": xTensor}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			axisVal := int64(-1)
			if tt.positiveAxis {
				axisVal = 2
			}

			initializers := []*onnxpb.TensorProto{
				makeFloatInitializer("two", nil, []float32{2}),
				makeFloatInitializer("eps", nil, []float32{1e-5}),
				makeFloatInitializer("gamma", []int64{hidden}, deterministicFloats(int(hidden), 9202)),
			}
			if tt.withBias {
				initializers = append(initializers, makeFloatInitializer("beta", []int64{hidden}, deterministicFloats(int(hidden), 9203)))
			}

			if tt.opset == 20 {
				initializers = append(initializers, &onnxpb.TensorProto{
					Name: proto.String("axes"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{axisVal},
				})
			}

			makeReduceMean := func(name, in, out string) *onnxpb.NodeProto {
				if tt.opset == 20 {
					return &onnxpb.NodeProto{Name: proto.String(name), OpType: proto.String("ReduceMean"), Input: []string{in, "axes"}, Output: []string{out}}
				}

				return &onnxpb.NodeProto{
					Name:   proto.String(name),
					OpType: proto.String("ReduceMean"),
					Input:  []string{in},
					Output: []string{out},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{axisVal}},
					},
				}
			}

			var sqNode *onnxpb.NodeProto
			if tt.useMulSquare {
				sqNode = &onnxpb.NodeProto{Name: proto.String("sq"), OpType: proto.String("Mul"), Input: []string{"diff", "diff"}, Output: []string{"sq"}}
			} else {
				sqNode = &onnxpb.NodeProto{Name: proto.String("sq"), OpType: proto.String("Pow"), Input: []string{"diff", "two"}, Output: []string{"sq"}}
			}

			varEpsInputs := []string{"variance", "eps"}
			mulInputs := []string{"norm", "gamma"}
			if tt.swapComm {
				varEpsInputs = []string{"eps", "variance"}
				mulInputs = []string{"gamma", "norm"}
			}

			nodes := []*onnxpb.NodeProto{
				makeReduceMean("mean", "x", "mean"),
				{Name: proto.String("diff"), OpType: proto.String("Sub"), Input: []string{"x", "mean"}, Output: []string{"diff"}},
				sqNode,
				makeReduceMean("var", "sq", "variance"),
				{Name: proto.String("var_eps"), OpType: proto.String("Add"), Input: varEpsInputs, Output: []string{"var_eps"}},
				{Name: proto.String("std"), OpType: proto.String("Sqrt"), Input: []string{"var_eps"}, Output: []string{"std"}},
				{Name: proto.String("norm"), OpType: proto.String("Div"), Input: []string{"diff", "std"}, Output: []string{"norm"}},
			}

			switch {
			case tt.withBias:
				biasInputs := []string{"scaled", "beta"}
				if tt.swapComm {
					biasInputs = []string{"beta", "scaled"}
				}

				nodes = append(nodes,
					&onnxpb.NodeProto{Name: proto.String("scale"), OpType: proto.String("Mul"), Input: mulInputs, Output: []string{"scaled"}},
					&onnxpb.NodeProto{Name: proto.String("bias"), OpType: proto.String("Add"), Input: biasInputs, Output: []string{"y"}},
				)
			case tt.withResidual:
				nodes = append(nodes,
					&onnxpb.NodeProto{Name: proto.String("scale"), OpType: proto.String("Mul"), Input: mulInputs, Output: []string{"scaled"}},
					&onnxpb.NodeProto{Name: proto.String("resid"), OpType: proto.String("Add"), Input: []string{"scaled", "x"}, Output: []string{"y"}},
				)
			default:
				nodes = append(nodes,
					&onnxpb.NodeProto{Name: proto.String("scale"), OpType: proto.String("Mul"), Input: mulInputs, Output: []string{"y"}},
				)
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("ln_fusion_" + tt.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seqLen, hidden})},
					Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, seqLen, hidden})},
					Initializer: initializers,
					Node:        nodes,
				},
			}

			data := modelBytes(t, wire)
			unoptModel := loadUnoptimizedModel(t, data, Options{})
			optModel := loadedModel(t, data, Options{})
			if len(optModel.plan.steps) != tt.expectedSteps || optModel.plan.steps[0].Operator != "LayerNormalization" || optModel.plan.steps[0].Axis != -1 {
				t.Fatalf("expected %d steps starting with LayerNormalization(axis=-1), got %+v", tt.expectedSteps, optModel.plan.steps)
			}

			expectedInputs := 2
			if tt.withBias {
				expectedInputs = 3
			}

			if len(optModel.plan.steps[0].Inputs) != expectedInputs {
				t.Fatalf("expected %d LayerNormalization inputs, got %d", expectedInputs, len(optModel.plan.steps[0].Inputs))
			}

			unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, unoptOut, optOut, 1e-5, 1e-5)

			if metalAvailable() {
				for _, prec := range []struct {
					name string
					wp   WeightPrecision
					tol  float64
				}{
					{"FP32", WeightFloat32, 1e-5},
					{"FP16", WeightFloat16, 1e-2},
					{"BF16", WeightBFloat16, 5e-2},
				} {
					gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp}})
					gpuSess := modelSession(t, gpuModel)
					gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					stats, statsErr := gpuSess.GPUStats()
					if statsErr != nil || stats.DeviceOps != tt.expectedSteps || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
						t.Fatalf("unexpected Metal LN stats (%s): %+v err=%v", prec.name, stats, statsErr)
					}

					compareOutputsAgainstCPU(t, unoptOut, gpuOut, prec.tol, prec.tol)
				}
			}
		})
	}
}

func TestGraphOptimizerLayerNormFusionSafety(t *testing.T) {
	makeBase := func(axis int64, keepDims int64, eps float32, scaleShape []int64) *onnxpb.ModelProto {
		scaleElems := int64(1)
		for _, d := range scaleShape {
			scaleElems *= d
		}

		return &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ln_safety"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4, 8})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4, 8})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("two", nil, []float32{2}),
					makeFloatInitializer("eps", nil, []float32{eps}),
					makeFloatInitializer("gamma", scaleShape, deterministicFloats(int(scaleElems), 9301)),
					makeFloatInitializer("beta", []int64{8}, deterministicFloats(8, 9302)),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name: proto.String("mean"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"mean"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{axis}},
							{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(keepDims)},
						},
					},
					{Name: proto.String("diff"), OpType: proto.String("Sub"), Input: []string{"x", "mean"}, Output: []string{"diff"}},
					{Name: proto.String("sq"), OpType: proto.String("Pow"), Input: []string{"diff", "two"}, Output: []string{"sq"}},
					{
						Name: proto.String("var"), OpType: proto.String("ReduceMean"), Input: []string{"sq"}, Output: []string{"variance"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{axis}},
							{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(keepDims)},
						},
					},
					{Name: proto.String("var_eps"), OpType: proto.String("Add"), Input: []string{"variance", "eps"}, Output: []string{"var_eps"}},
					{Name: proto.String("std"), OpType: proto.String("Sqrt"), Input: []string{"var_eps"}, Output: []string{"std"}},
					{Name: proto.String("norm"), OpType: proto.String("Div"), Input: []string{"diff", "std"}, Output: []string{"norm"}},
					{Name: proto.String("scale"), OpType: proto.String("Mul"), Input: []string{"norm", "gamma"}, Output: []string{"scaled"}},
					{Name: proto.String("bias"), OpType: proto.String("Add"), Input: []string{"scaled", "beta"}, Output: []string{"y"}},
				},
			},
		}
	}

	multiConsumerDiff := makeBase(-1, 1, 1e-5, []int64{8})
	multiConsumerDiff.Graph.Output = append(multiConsumerDiff.Graph.Output, makeFixedFloatValueInfo("z", []int64{2, 4, 8}))
	multiConsumerDiff.Graph.Node = append(multiConsumerDiff.Graph.Node, &onnxpb.NodeProto{
		Name: proto.String("extra"), OpType: proto.String("Add"), Input: []string{"diff", "x"}, Output: []string{"z"},
	})

	graphOutputNorm := makeBase(-1, 1, 1e-5, []int64{8})
	graphOutputNorm.Graph.Output = append(graphOutputNorm.Graph.Output, makeFixedFloatValueInfo("norm", []int64{2, 4, 8}))

	tests := []struct {
		name string
		wire *onnxpb.ModelProto
	}{
		{name: "multi_consumer_diff", wire: multiConsumerDiff},
		{name: "graph_output_norm", wire: graphOutputNorm},
		{name: "eps_zero", wire: makeBase(-1, 1, 0, []int64{8})},
		{name: "eps_negative", wire: makeBase(-1, 1, -1e-5, []int64{8})},
		{name: "non_last_axis", wire: makeBase(1, 1, 1e-5, []int64{8})},
		{name: "non_rank1_scale", wire: makeBase(-1, 1, 1e-5, []int64{1, 8})},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := loadedModel(t, modelBytes(t, tt.wire), Options{})
			for _, step := range model.plan.steps {
				if step.Operator == "LayerNormalization" {
					t.Fatalf("unexpected LayerNormalization fusion in safety case %s", tt.name)
				}
			}
		})
	}

	keepDimsZero := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("ln_keepdims0"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{8})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{8})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("two", nil, []float32{2}),
				makeFloatInitializer("eps", nil, []float32{1e-5}),
				makeFloatInitializer("gamma", []int64{8}, deterministicFloats(8, 9303)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name: proto.String("mean"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"mean"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
				{Name: proto.String("diff"), OpType: proto.String("Sub"), Input: []string{"x", "mean"}, Output: []string{"diff"}},
				{Name: proto.String("sq"), OpType: proto.String("Pow"), Input: []string{"diff", "two"}, Output: []string{"sq"}},
				{
					Name: proto.String("var"), OpType: proto.String("ReduceMean"), Input: []string{"sq"}, Output: []string{"variance"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
				{Name: proto.String("var_eps"), OpType: proto.String("Add"), Input: []string{"variance", "eps"}, Output: []string{"var_eps"}},
				{Name: proto.String("std"), OpType: proto.String("Sqrt"), Input: []string{"var_eps"}, Output: []string{"std"}},
				{Name: proto.String("norm"), OpType: proto.String("Div"), Input: []string{"diff", "std"}, Output: []string{"norm"}},
				{Name: proto.String("scale"), OpType: proto.String("Mul"), Input: []string{"norm", "gamma"}, Output: []string{"y"}},
			},
		},
	}

	t.Run("keepdims_zero", func(t *testing.T) {
		model := loadedModel(t, modelBytes(t, keepDimsZero), Options{})
		for _, step := range model.plan.steps {
			if step.Operator == "LayerNormalization" {
				t.Fatal("unexpected LayerNormalization fusion when keepdims=0")
			}
		}
	})
}

func TestGraphOptimizerONNX15ConstantFoldingAndSplitSafety(t *testing.T) {
	t.Run("shape_slice_constantofshape_pipeline_folds", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx15_fold_pipeline"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4, 8})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{4, 8})},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("starts"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
					{Name: proto.String("ends"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{3}},
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("shape"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"s"}},
					{Name: proto.String("slice"), OpType: proto.String("Slice"), Input: []string{"s", "starts", "ends"}, Output: []string{"sub_s"}},
					{
						Name:   proto.String("cos"),
						OpType: proto.String("ConstantOfShape"),
						Input:  []string{"sub_s"},
						Output: []string{"ones"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("one", []int64{1}, []float32{1.5})},
						},
					},
					{Name: proto.String("slice_x"), OpType: proto.String("Slice"), Input: []string{"x", "starts", "ends"}, Output: []string{"x_sub"}},
					{
						Name:   proto.String("sq"),
						OpType: proto.String("Squeeze"),
						Input:  []string{"x_sub", "axes0"},
						Output: []string{"x_2d"},
					},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x_2d", "ones"}, Output: []string{"y"}},
				},
			},
		}

		// Fix slice_x so it selects [1, 4, 8] -> Squeeze axis 0 -> [4, 8].
		wire.Graph.Initializer = append(wire.Graph.Initializer,
			&onnxpb.TensorProto{Name: proto.String("x_starts"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
			&onnxpb.TensorProto{Name: proto.String("x_ends"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
			&onnxpb.TensorProto{Name: proto.String("axes0"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
		)
		wire.Graph.Node[3].Input = []string{"x", "x_starts", "x_ends"}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 4 || optModel.plan.steps[0].Operator != "Constant" {
			t.Fatalf("expected Shape->Slice->ConstantOfShape to fold to leading Constant + 3 remaining steps, got %+v", optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 4, 8}, deterministicFloats(2*4*8, 9501))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("slice_and_constantofshape_fold_standalone", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx15_fold_standalone"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 3})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 3})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("c_data", []int64{2, 6}, deterministicFloats(12, 9502)),
					{Name: proto.String("starts"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{4}},
					{Name: proto.String("ends"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{-100}},
					{Name: proto.String("axes"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
					{Name: proto.String("steps"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{-2}},
					{Name: proto.String("cos_shape"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 3}},
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("slice"), OpType: proto.String("Slice"), Input: []string{"c_data", "starts", "ends", "axes", "steps"}, Output: []string{"v0"}},
					{
						Name:   proto.String("cos"),
						OpType: proto.String("ConstantOfShape"),
						Input:  []string{"cos_shape"},
						Output: []string{"v1"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("fill", []int64{1}, []float32{2})},
						},
					},
					{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"v0", "v1"}, Output: []string{"v2"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x", "v2"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "Constant" || optModel.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected Slice+ConstantOfShape+Mul to fold into [Constant, Add], got %+v", optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 3}, deterministicFloats(6, 9503))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("split_with_foldable_constants_and_unused_output_safe", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx15_split_opt_safety"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 5})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 2})},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("cos_shape"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 2}},
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("cos"),
						OpType: proto.String("ConstantOfShape"),
						Input:  []string{"cos_shape"},
						Output: []string{"bias"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("fill", []int64{1}, []float32{0.5})},
						},
					},
					{
						Name:      proto.String("split"),
						OpType:    proto.String("Split"),
						Input:     []string{"x"},
						Output:    []string{"s0", "s1", "s2"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}, {Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}},
					},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"s0", "bias"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 5}, deterministicFloats(10, 9504))}

		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})
}

func TestGraphOptimizerONNX16ConstantFolding(t *testing.T) {
	t.Run("pad_cast_expand_pipeline_folds_opset20", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx16_fold_pipeline"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("seed"), DataType: proto.Int32(7), Dims: []int64{1, 2}, Int64Data: []int64{1, 2}},
					{Name: proto.String("pads"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{1, 1}},
					{Name: proto.String("axes"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
					{Name: proto.String("exp_shape"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 4}},
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("pad"),
						OpType:    proto.String("Pad"),
						Input:     []string{"seed", "pads", "", "axes"},
						Output:    []string{"padded"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("reflect")}},
					},
					{
						Name:      proto.String("cast"),
						OpType:    proto.String("Cast"),
						Input:     []string{"padded"},
						Output:    []string{"casted"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
					},
					{Name: proto.String("expand"), OpType: proto.String("Expand"), Input: []string{"casted", "exp_shape"}, Output: []string{"bias"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x", "bias"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "Constant" || optModel.plan.steps[1].Operator != "Add" {
			t.Fatalf("expected Pad->Cast->Expand to fold to Constant + Add, got %+v", optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 4}, deterministicFloats(8, 9601))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("fold_cast_float32_to_int64_and_budget_guard", func(t *testing.T) {
		int64Info := func(name string, dims []int64) *onnxpb.ValueInfoProto {
			info := makeFixedFloatValueInfo(name, dims)
			info.Type.GetTensorType().ElemType = proto.Int32(7)
			return info
		}

		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("onnx16_fold_cast_budget"),
				Input:  []*onnxpb.ValueInfoProto{int64Info("x", []int64{2, 3})},
				Output: []*onnxpb.ValueInfoProto{int64Info("y", []int64{2, 3})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("c", []int64{1, 3}, []float32{1.9, -2.7, 3.1}),
					{Name: proto.String("exp_shape"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 3}},
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("cast"),
						OpType:    proto.String("Cast"),
						Input:     []string{"c"},
						Output:    []string{"c_i64"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}},
					},
					{Name: proto.String("expand"), OpType: proto.String("Expand"), Input: []string{"c_i64", "exp_shape"}, Output: []string{"exp"}},
					{Name: proto.String("cast_back"), OpType: proto.String("Cast"), Input: []string{"exp"}, Output: []string{"exp_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
					{Name: proto.String("cast_x"), OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"x_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x_f32", "exp_f32"}, Output: []string{"sum"}},
					{Name: proto.String("cast_out"), OpType: proto.String("Cast"), Input: []string{"sum"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 4 || optModel.plan.steps[0].Operator != "Constant" {
			t.Fatalf("expected constant Cast->Expand->Cast to fold + 3 dynamic steps, got %+v", optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": int64Tensor(t, []int64{2, 3}, []int64{10, 20, 30, 40, 50, 60})}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gotUnopt, err := unoptOut[0].Tensor.Int64Values()
		if err != nil {
			t.Fatal(err)
		}

		gotOpt, err := optOut[0].Tensor.Int64Values()
		if err != nil || !slices.Equal(gotOpt, gotUnopt) {
			t.Fatalf("folded output = %v (%v), want %v", gotOpt, err, gotUnopt)
		}

		// Tight MaxWorkspaceBytes gracefully skips folding without failing Load.
		tightModel := loadedModel(t, data, Options{Limits: Limits{MaxWorkspaceBytes: 8}})
		if len(tightModel.plan.steps) != 6 {
			t.Fatalf("expected tight workspace to skip folding, got %d steps", len(tightModel.plan.steps))
		}
	})
}

func TestGraphOptimizerPadConvFusion(t *testing.T) {
	t.Run("pad_zero_into_conv_no_pads", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("pad_conv_zero"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{1, 2, 5, 6})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 3, 5, 6})},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
					makeFloatInitializer("zero", nil, []float32{0}),
					makeFloatInitializer("w", []int64{3, 2, 3, 3}, deterministicFloats(3*2*3*3, 9701)),
					makeFloatInitializer("b", []int64{3}, deterministicFloats(3, 9702)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads", "zero"}, Output: []string{"padded"}},
					{Name: proto.String("conv"), OpType: proto.String("Conv"), Input: []string{"padded", "w", "b"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 1 || optModel.plan.steps[0].Operator != "Conv" {
			t.Fatalf("expected Pad+Conv to fuse to [Conv], got %+v", optModel.plan.steps)
		}

		wantPads := [4]int64{1, 1, 1, 1}
		if optModel.plan.steps[0].CNN.Conv.Pads != wantPads {
			t.Fatalf("fused Conv pads = %v, want %v", optModel.plan.steps[0].CNN.Conv.Pads, wantPads)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{1, 2, 5, 6}, deterministicFloats(1*2*5*6, 9703))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("pad_omitted_constant_additive_conv_pads", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("pad_conv_additive"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4, 6, 7})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4, 4, 6})},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 2, 0, 0, 3, 4}),
					makeFloatInitializer("w", []int64{4, 2, 3, 3}, deterministicFloats(4*2*3*3, 9711)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads"}, Output: []string{"padded"}},
					{
						Name:   proto.String("conv"),
						OpType: proto.String("Conv"),
						Input:  []string{"padded", "w"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
							{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
							{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
							{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
						},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 1 || optModel.plan.steps[0].Operator != "Conv" {
			t.Fatalf("expected Pad+Conv to fuse to [Conv], got %+v", optModel.plan.steps)
		}

		wantPads := [4]int64{2, 3, 4, 5}
		if optModel.plan.steps[0].CNN.Conv.Pads != wantPads {
			t.Fatalf("fused Conv pads = %v, want %v", optModel.plan.steps[0].CNN.Conv.Pads, wantPads)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 4, 6, 7}, deterministicFloats(2*4*6*7, 9712))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("opset20_pad_with_axes_2_3", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("pad_conv_opset20_axes"),
				Input:  []*onnxpb.ValueInfoProto{makeDynamic4DFloatValueInfo("x", "batch", 3, 8, 9)},
				Output: []*onnxpb.ValueInfoProto{makeDynamic4DFloatValueInfo("y", "batch", 5, 9, 10)},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("pads", []int64{4}, []int64{1, 2, 2, 1}),
					makeInt64Initializer("axes", []int64{2}, []int64{2, 3}),
					makeFloatInitializer("zero", nil, []float32{0}),
					makeFloatInitializer("w", []int64{5, 3, 3, 3}, deterministicFloats(5*3*3*3, 9721)),
					makeFloatInitializer("b", []int64{5}, deterministicFloats(5, 9722)),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("pad"),
						OpType:    proto.String("Pad"),
						Input:     []string{"x", "pads", "zero", "axes"},
						Output:    []string{"padded"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("constant")}},
					},
					{Name: proto.String("conv"), OpType: proto.String("Conv"), Input: []string{"padded", "w", "b"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 1 || optModel.plan.steps[0].Operator != "Conv" {
			t.Fatalf("expected opset20 Pad(axes=[2,3])+Conv to fuse to [Conv], got %+v", optModel.plan.steps)
		}

		wantPads := [4]int64{1, 2, 2, 1}
		if optModel.plan.steps[0].CNN.Conv.Pads != wantPads {
			t.Fatalf("fused Conv pads = %v, want %v", optModel.plan.steps[0].CNN.Conv.Pads, wantPads)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 3, 8, 9}, deterministicFloats(2*3*8*9, 9723))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})

	t.Run("pad_conv_batchnorm_end_to_end", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("pad_conv_bn"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4, 6, 6})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 6, 6, 6})},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
					makeFloatInitializer("zero", nil, []float32{0}),
					makeFloatInitializer("w", []int64{6, 2, 3, 3}, deterministicFloats(6*2*3*3, 9731)),
					makeFloatInitializer("b", []int64{6}, deterministicFloats(6, 9732)),
					makeFloatInitializer("bn_scale", []int64{6}, positiveFloats(6, 9733)),
					makeFloatInitializer("bn_bias", []int64{6}, deterministicFloats(6, 9734)),
					makeFloatInitializer("bn_mean", []int64{6}, deterministicFloats(6, 9735)),
					makeFloatInitializer("bn_var", []int64{6}, positiveFloats(6, 9736)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads", "zero"}, Output: []string{"padded"}},
					{
						Name:      proto.String("conv"),
						OpType:    proto.String("Conv"),
						Input:     []string{"padded", "w", "b"},
						Output:    []string{"conv_out"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
					},
					{
						Name:      proto.String("bn"),
						OpType:    proto.String("BatchNormalization"),
						Input:     []string{"conv_out", "bn_scale", "bn_bias", "bn_mean", "bn_var"},
						Output:    []string{"y"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)}},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})
		if len(optModel.plan.steps) != 2 || optModel.plan.steps[0].Operator != "Conv" || optModel.plan.steps[1].Operator != "BatchNormalization" {
			t.Fatalf("expected Pad+Conv+BN to fuse to [Conv, BatchNormalization], got %+v", optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 4, 6, 6}, deterministicFloats(2*4*6*6, 9737))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
	})
}

func TestGraphOptimizerPadConvSafety(t *testing.T) {
	makeCase := func(
		name string,
		opset int64,
		padAttrs []*onnxpb.AttributeProto,
		convAttrs []*onnxpb.AttributeProto,
		padInputs []string,
		extraInputs []*onnxpb.ValueInfoProto,
		extraInits []*onnxpb.TensorProto,
		extraNodes []*onnxpb.NodeProto,
		outputs []*onnxpb.ValueInfoProto,
		runInputs map[string]*Tensor,
	) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			hasW := false
			for _, init := range extraInits {
				if init.GetName() == "w" {
					hasW = true
					break
				}
			}

			var inits []*onnxpb.TensorProto
			if !hasW {
				inits = append(inits, makeFloatInitializer("w", []int64{2, 2, 3, 3}, deterministicFloats(2*2*3*3, 9801)))
			}

			inits = append(inits, extraInits...)

			nodes := []*onnxpb.NodeProto{
				{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: padInputs, Output: []string{"padded"}, Attribute: padAttrs},
				{Name: proto.String("conv"), OpType: proto.String("Conv"), Input: []string{"padded", "w"}, Output: []string{"y"}, Attribute: convAttrs},
			}
			nodes = append(nodes, extraNodes...)

			graphInputs := []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{1, 2, 4, 4})}
			graphInputs = append(graphInputs, extraInputs...)

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("pad_conv_safety_" + name),
					Input:       graphInputs,
					Output:      outputs,
					Initializer: inits,
					Node:        nodes,
				},
			}

			data := modelBytes(t, wire)
			unoptModel := loadUnoptimizedModel(t, data, Options{})
			optModel := loadedModel(t, data, Options{})
			if len(optModel.plan.steps) != len(unoptModel.plan.steps) || optModel.plan.steps[0].Operator != "Pad" {
				t.Fatalf("expected Pad+Conv NOT to fuse for %s, got %+v", name, optModel.plan.steps)
			}

			unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			optOut, err := modelSession(t, optModel).Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, unoptOut, optOut, 0, 0)
		})
	}

	xInput := floatTensor(t, []int64{1, 2, 4, 4}, deterministicFloats(1*2*4*4, 9802))

	makeCase(
		"nonzero_constant_value",
		17,
		nil,
		nil,
		[]string{"x", "pads", "cv"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
			makeFloatInitializer("cv", nil, []float32{1.5}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 2, 4, 4})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"reflect_mode",
		17,
		[]*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("reflect")}},
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 2, 4, 4})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"edge_mode",
		17,
		[]*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("edge")}},
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 2, 4, 4})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"negative_spatial_crop",
		17,
		nil,
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, -1, 0, 0, 0, 0, 0}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 2, 1, 2})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"nonzero_batch_pad",
		17,
		nil,
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{1, 0, 1, 1, 0, 0, 1, 1}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 2, 4, 4})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"nonzero_channel_pad",
		17,
		nil,
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 1, 1, 1, 0, 0, 1, 1}),
			makeFloatInitializer("w", []int64{2, 3, 3, 3}, deterministicFloats(2*3*3*3, 9803)),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 2, 4, 4})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"conv_auto_pad_same_upper",
		17,
		nil,
		[]*onnxpb.AttributeProto{{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("SAME_UPPER")}},
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 2, 6, 6})},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"multi_consumer_pad_output",
		17,
		nil,
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"padded"}, Output: []string{"z"}},
		},
		[]*onnxpb.ValueInfoProto{
			makeFixedFloatValueInfo("y", []int64{1, 2, 4, 4}),
			makeFixedFloatValueInfo("z", []int64{1, 2, 6, 6}),
		},
		map[string]*Tensor{"x": xInput},
	)

	makeCase(
		"pad_output_is_graph_output",
		17,
		nil,
		nil,
		[]string{"x", "pads"},
		nil,
		[]*onnxpb.TensorProto{
			makeInt64Initializer("pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
		},
		nil,
		[]*onnxpb.ValueInfoProto{
			makeFixedFloatValueInfo("y", []int64{1, 2, 4, 4}),
			makeFixedFloatValueInfo("padded", []int64{1, 2, 6, 6}),
		},
		map[string]*Tensor{"x": xInput},
	)

	padsInfo := &onnxpb.ValueInfoProto{
		Name: proto.String("pads_dyn"),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(onnxpb.TensorProto_INT64)),
					Shape: &onnxpb.TensorShapeProto{
						Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 8}},
						},
					},
				},
			},
		},
	}

	makeCase(
		"dynamic_pads",
		17,
		nil,
		nil,
		[]string{"x", "pads_dyn"},
		[]*onnxpb.ValueInfoProto{padsInfo},
		nil,
		nil,
		[]*onnxpb.ValueInfoProto{makeDynamic4DFloatValueInfo("y", "b", 2, 4, 4)},
		map[string]*Tensor{
			"x":        xInput,
			"pads_dyn": int64Tensor(t, []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
		},
	)
}

func TestGraphOptimizerPartialShapeFolding(t *testing.T) {
	makeSym4D := func(name string, sym0, sym2 string, dim1, dim3 int64) *onnxpb.ValueInfoProto {
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
				ElemType: proto.Int32(1),
				Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
					{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: sym0}},
					{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim1}},
					{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: sym2}},
					{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim3}},
				}},
			}}},
		}
	}

	makeDynInt64Out := func(name string, dims []*onnxpb.TensorShapeProto_Dimension) *onnxpb.ValueInfoProto {
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
				ElemType: proto.Int32(int32(onnxpb.TensorProto_INT64)),
				Shape:    &onnxpb.TensorShapeProto{Dim: dims},
			}}},
		}
	}

	t.Run("gather_fixed_axes_fold_symbolic_stays_dynamic", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:  proto.String("partial_shape_gather"),
				Input: []*onnxpb.ValueInfoProto{makeSym4D("x", "B", "S", 12, 32)},
				Output: []*onnxpb.ValueInfoProto{
					makeDynInt64Out("g_fixed_scalar", nil),
					makeDynInt64Out("g_fixed_neg1d", []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}}}),
					makeDynInt64Out("g_sym", nil),
				},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("idx1", nil, []int64{1}),
					makeInt64Initializer("idx_neg1", []int64{1}, []int64{-1}),
					makeInt64Initializer("idx0", nil, []int64{0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("shape"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"s"}},
					{Name: proto.String("gather_1"), OpType: proto.String("Gather"), Input: []string{"s", "idx1"}, Output: []string{"g_fixed_scalar"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{Name: proto.String("gather_neg1"), OpType: proto.String("Gather"), Input: []string{"s", "idx_neg1"}, Output: []string{"g_fixed_neg1d"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{Name: proto.String("gather_0"), OpType: proto.String("Gather"), Input: []string{"s", "idx0"}, Output: []string{"g_sym"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		var gatherCount, constCount int
		for _, step := range model.plan.steps {
			switch step.Operator {
			case "Gather":
				gatherCount++
			case "Constant":
				constCount++
			}
		}

		if gatherCount != 1 || constCount != 2 {
			t.Fatalf("expected 1 unfolded Gather (symbolic) and 2 folded Constants, got gather=%d const=%d", gatherCount, constCount)
		}

		x := floatTensor(t, []int64{2, 12, 5, 32}, make([]float32, 2*12*5*32))
		outs, err := modelSession(t, model).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		g1, _ := outs[0].Tensor.Int64Values()
		gNeg1, _ := outs[1].Tensor.Int64Values()
		g0, _ := outs[2].Tensor.Int64Values()
		if !slices.Equal(g1, []int64{12}) || !slices.Equal(gNeg1, []int64{32}) || !slices.Equal(g0, []int64{2}) {
			t.Fatalf("unexpected outputs: g1=%v gNeg1=%v g0=%v", g1, gNeg1, g0)
		}
	})

	t.Run("shape15_start_end_partial_and_slice", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:  proto.String("partial_shape15_slice"),
				Input: []*onnxpb.ValueInfoProto{makeSym4D("x", "B", "S", 12, 32)},
				Output: []*onnxpb.ValueInfoProto{
					makeDynInt64Out("s_tail_fixed", []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}}}),
					makeDynInt64Out("g_off0", nil),
					makeDynInt64Out("g_off_sym", nil),
					makeDynInt64Out("slice_sym", []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "k"}}}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("idx0", nil, []int64{0}),
					makeInt64Initializer("idx1", nil, []int64{1}),
					makeInt64Initializer("s3", []int64{1}, []int64{3}),
					makeInt64Initializer("e4", []int64{1}, []int64{4}),
					makeInt64Initializer("s0", []int64{1}, []int64{0}),
					makeInt64Initializer("e2", []int64{1}, []int64{2}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name: proto.String("shape_tail"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"s_tail_fixed"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)},
							{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(4)},
						},
					},
					{
						Name: proto.String("shape_mid"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"s_mid"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
							{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(4)},
						},
					},
					{Name: proto.String("gather_off0"), OpType: proto.String("Gather"), Input: []string{"s_mid", "idx0"}, Output: []string{"g_off0"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{Name: proto.String("gather_off1"), OpType: proto.String("Gather"), Input: []string{"s_mid", "idx1"}, Output: []string{"g_off_sym"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{Name: proto.String("shape_full"), OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"s_full"}},
					{Name: proto.String("slice_fixed"), OpType: proto.String("Slice"), Input: []string{"s_full", "s3", "e4"}, Output: []string{"s_slice_fixed"}},
					{Name: proto.String("slice_sym_node"), OpType: proto.String("Slice"), Input: []string{"s_full", "s0", "e2"}, Output: []string{"slice_sym"}},
				},
			},
		}

		// Also verify s_slice_fixed is dead-pruned or folded if made an output; let's attach it to output by adding it.
		wire.Graph.Output = append(wire.Graph.Output, makeDynInt64Out("s_slice_fixed", []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}}}))

		model := loadedModel(t, modelBytes(t, wire), Options{})
		var gatherCount, sliceCount, constCount int
		for _, step := range model.plan.steps {
			switch step.Operator {
			case "Gather":
				gatherCount++
			case "Slice":
				sliceCount++
			case "Constant":
				constCount++
			}
		}

		if gatherCount != 1 || sliceCount != 1 || constCount != 3 {
			t.Fatalf("expected 1 symbolic Gather, 1 symbolic Slice, and 3 folded Constants, got gather=%d slice=%d const=%d", gatherCount, sliceCount, constCount)
		}

		x := floatTensor(t, []int64{3, 12, 7, 32}, make([]float32, 3*12*7*32))
		outs, err := modelSession(t, model).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		v0, _ := outs[0].Tensor.Int64Values()
		v1, _ := outs[1].Tensor.Int64Values()
		v2, _ := outs[2].Tensor.Int64Values()
		v3, _ := outs[3].Tensor.Int64Values()
		v4, _ := outs[4].Tensor.Int64Values()
		if !slices.Equal(v0, []int64{32}) || !slices.Equal(v1, []int64{12}) || !slices.Equal(v2, []int64{7}) || !slices.Equal(v3, []int64{3, 12}) || !slices.Equal(v4, []int64{32}) {
			t.Fatalf("unexpected outputs: %v %v %v %v %v", v0, v1, v2, v3, v4)
		}
	})

	t.Run("minilm_attention_scaling_chain_folds_completely", func(t *testing.T) {
		wire, _ := buildSyntheticMiniLM()
		model := loadedModel(t, modelBytes(t, wire), Options{})
		for _, step := range model.plan.steps {
			if step.Operator == "Sqrt" || step.Operator == "Slice" {
				// Note: embeddings/Slice_output_0 slices pos_table by dynamic seq_len, so only Sqrt must be completely eliminated!
				if step.Operator == "Sqrt" {
					t.Fatalf("expected all attention-scaling Sqrt steps to fold at load time, found %s (%s)", step.Operator, step.Name)
				}
			}
		}
	})
}

func TestGraphOptimizerFuseSilu(t *testing.T) {
	t.Run("fuses_both_mul_input_orders", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("silu_both_orders"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 6}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{2, 6}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("sig1"), OpType: proto.String("Sigmoid"), Input: []string{"x"}, Output: []string{"s1"}},
					{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"x", "s1"}, Output: []string{"h"}},
					{Name: proto.String("sig2"), OpType: proto.String("Sigmoid"), Input: []string{"h"}, Output: []string{"s2"}},
					{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"s2", "h"}, Output: []string{"y"}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 2 || model.plan.steps[0].Operator != "Silu" || model.plan.steps[1].Operator != "Silu" {
			t.Fatalf("expected 2 fused Silu steps, got %+v", model.plan.steps)
		}

		vals := deterministicFloats(12, 9601)
		outs, err := modelSession(t, model).Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 6}, vals),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		got, err := outs[0].Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range vals {
			h := float64(v) / (1.0 + math.Exp(-float64(v)))
			want := float32(h / (1.0 + math.Exp(-h)))
			if math.Abs(float64(got[i]-want)) > 1e-6 {
				t.Fatalf("idx %d: got %v, want %v", i, got[i], want)
			}
		}
	})

	t.Run("does_not_fuse_when_sigmoid_output_is_graph_output", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("silu_shared_output"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 4}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("s1", []int64{2, 4}),
					makeFixedFloatValueInfo("y", []int64{2, 4}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("sig1"), OpType: proto.String("Sigmoid"), Input: []string{"x"}, Output: []string{"s1"}},
					{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"x", "s1"}, Output: []string{"y"}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 2 || model.plan.steps[0].Operator != "Sigmoid" || model.plan.steps[1].Operator != "Mul" {
			t.Fatalf("expected unfused Sigmoid+Mul when Sigmoid output is graph output, got %+v", model.plan.steps)
		}
	})
}

func TestGraphOptimizerMultiConsumerLayerNormFusion(t *testing.T) {
	buildGraph := func(secondConsumerRelu bool) *onnxpb.ModelProto {
		nodes := []*onnxpb.NodeProto{
			{
				Name:      proto.String("mean"),
				OpType:    proto.String("ReduceMean"),
				Input:     []string{"x"},
				Output:    []string{"mu"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}, {Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			},
			{Name: proto.String("sub"), OpType: proto.String("Sub"), Input: []string{"x", "mu"}, Output: []string{"diff"}},
			{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"diff", "two"}, Output: []string{"sq"}},
			{
				Name:      proto.String("var"),
				OpType:    proto.String("ReduceMean"),
				Input:     []string{"sq"},
				Output:    []string{"v"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}, {Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
			},
			{Name: proto.String("add_eps"), OpType: proto.String("Add"), Input: []string{"v", "eps"}, Output: []string{"ve"}},
			{Name: proto.String("sqrt"), OpType: proto.String("Sqrt"), Input: []string{"ve"}, Output: []string{"std"}},
			{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"diff", "std"}, Output: []string{"norm"}},
			{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"norm", "gamma1"}, Output: []string{"s1"}},
			{Name: proto.String("add1"), OpType: proto.String("Add"), Input: []string{"s1", "beta1"}, Output: []string{"y1"}},
		}

		if secondConsumerRelu {
			nodes = append(nodes, &onnxpb.NodeProto{
				Name:   proto.String("relu2"),
				OpType: proto.String("Relu"),
				Input:  []string{"norm"},
				Output: []string{"y2"},
			})
		} else {
			nodes = append(nodes,
				&onnxpb.NodeProto{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"gamma2", "norm"}, Output: []string{"s2"}},
				&onnxpb.NodeProto{Name: proto.String("add2"), OpType: proto.String("Add"), Input: []string{"s2", "beta2"}, Output: []string{"y2"}},
			)
		}

		return &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:  proto.String("multi_consumer_ln"),
				Input: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y1", []int64{2, 4}),
					makeFixedFloatValueInfo("y2", []int64{2, 4}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("two", []int64{}, []float32{2.0}),
					makeFloatInitializer("eps", []int64{}, []float32{1e-5}),
					makeFloatInitializer("gamma1", []int64{4}, []float32{1.2, 0.8, 1.5, 0.5}),
					makeFloatInitializer("beta1", []int64{4}, []float32{0.1, -0.2, 0.3, -0.4}),
					makeFloatInitializer("gamma2", []int64{4}, []float32{0.5, 1.1, 0.9, 1.4}),
					makeFloatInitializer("beta2", []int64{4}, []float32{-0.3, 0.2, -0.1, 0.5}),
				},
				Node: nodes,
			},
		}
	}

	t.Run("fuses_two_mul_add_consumers_with_exact_outputs", func(t *testing.T) {
		data := modelBytes(t, buildGraph(false))
		unoptModel := loadUnoptimizedModel(t, data, Options{})
		optModel := loadedModel(t, data, Options{})

		if len(optModel.plan.steps) != 2 ||
			optModel.plan.steps[0].Operator != "LayerNormalization" ||
			optModel.plan.steps[1].Operator != "LayerNormalization" {
			t.Fatalf("expected 2 fused LayerNormalization steps, got %+v", optModel.plan.steps)
		}

		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 4}, deterministicFloats(8, 9701))}
		unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		optOut, err := modelSession(t, optModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, unoptOut, optOut, 1e-5, 1e-5)
	})

	t.Run("does_not_fuse_when_one_consumer_is_not_mul", func(t *testing.T) {
		data := modelBytes(t, buildGraph(true))
		optModel := loadedModel(t, data, Options{})

		for _, step := range optModel.plan.steps {
			if step.Operator == "LayerNormalization" {
				t.Fatalf("expected no LayerNormalization fusion with non-Mul consumer, got %+v", optModel.plan.steps)
			}
		}
	})
}
