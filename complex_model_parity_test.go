package onnx

import (
	"context"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestMiniLMEncoderBlockParity(t *testing.T) {
	wire, params := buildSyntheticMiniLM()
	data := modelBytes(t, wire)

	cases := []struct {
		name      string
		batch     int64
		seqLen    int64
		inputIDs  []int64
		attnMask  []int64
		tokenType []int64
	}{
		{
			name:      "batch1_seq4",
			batch:     1,
			seqLen:    4,
			inputIDs:  []int64{1, 5, 9, 0},
			attnMask:  []int64{1, 1, 1, 0},
			tokenType: []int64{0, 0, 0, 0},
		},
		{
			name:      "batch2_seq6",
			batch:     2,
			seqLen:    6,
			inputIDs:  []int64{2, 7, 11, 4, 0, 0, 3, 8, 12, 15, 6, 1},
			attnMask:  []int64{1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1},
			tokenType: []int64{0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1},
		},
	}

	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	cpuOutputsByCase := make([][]NamedTensor, len(cases))

	for i, tc := range cases {
		feed := map[string]*Tensor{
			"input_ids":      intTensor(t, []int64{tc.batch, tc.seqLen}, tc.inputIDs),
			"attention_mask": intTensor(t, []int64{tc.batch, tc.seqLen}, tc.attnMask),
			"token_type_ids": intTensor(t, []int64{tc.batch, tc.seqLen}, tc.tokenType),
		}

		got, err := cpuSess.Run(context.Background(), feed, RunOptions{})
		if err != nil {
			t.Fatalf("CPU %s Run() error = %v", tc.name, err)
		}

		if len(got) != 1 || got[0].Name != "last_hidden_state" {
			t.Fatalf("CPU %s unexpected outputs: %+v", tc.name, got)
		}

		wantShape := []int64{tc.batch, tc.seqLen, 8}
		if !slices.Equal(got[0].Tensor.Shape(), wantShape) {
			t.Fatalf("CPU %s shape = %v, want %v", tc.name, got[0].Tensor.Shape(), wantShape)
		}

		want := referenceMiniLM(params, int(tc.batch), int(tc.seqLen), tc.inputIDs, tc.attnMask, tc.tokenType)
		assertFloat32Close(t, "cpu_"+tc.name, got[0].Tensor, want, 1e-4)
		cpuOutputsByCase[i] = got
	}

	t.Run("metal", func(t *testing.T) {
		requireMetal(t)
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		for i, tc := range cases {
			feed := map[string]*Tensor{
				"input_ids":      intTensor(t, []int64{tc.batch, tc.seqLen}, tc.inputIDs),
				"attention_mask": intTensor(t, []int64{tc.batch, tc.seqLen}, tc.attnMask),
				"token_type_ids": intTensor(t, []int64{tc.batch, tc.seqLen}, tc.tokenType),
			}

			got, err := gpuSess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Metal %s Run() error = %v", tc.name, err)
			}

			compareOutputsAgainstCPU(t, cpuOutputsByCase[i], got, 1e-4, 1e-4)
		}
	})
}

func TestViTOpset11BlockParity(t *testing.T) {
	wire, params := buildSyntheticViTOpset11()
	data := modelBytes(t, wire)

	cases := []struct {
		name  string
		batch int64
		seed  int
	}{
		{name: "batch1", batch: 1, seed: 101},
		{name: "batch2", batch: 2, seed: 202},
	}

	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	cpuOutputsByCase := make([][]NamedTensor, len(cases))

	for i, tc := range cases {
		pixels := deterministicFloats(int(tc.batch)*3*8*8, tc.seed)
		feed := map[string]*Tensor{
			"pixel_values": floatTensor(t, []int64{tc.batch, 3, 8, 8}, pixels),
		}

		got, err := cpuSess.Run(context.Background(), feed, RunOptions{})
		if err != nil {
			t.Fatalf("CPU %s Run() error = %v", tc.name, err)
		}

		if len(got) != 1 || got[0].Name != "logits" {
			t.Fatalf("CPU %s unexpected outputs: %+v", tc.name, got)
		}

		wantShape := []int64{tc.batch, 4}
		if !slices.Equal(got[0].Tensor.Shape(), wantShape) {
			t.Fatalf("CPU %s shape = %v, want %v", tc.name, got[0].Tensor.Shape(), wantShape)
		}

		want := referenceViTOpset11(params, int(tc.batch), pixels)
		assertFloat32Close(t, "cpu_"+tc.name, got[0].Tensor, want, 1e-4)
		cpuOutputsByCase[i] = got
	}

	t.Run("metal", func(t *testing.T) {
		requireMetal(t)
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		for i, tc := range cases {
			pixels := deterministicFloats(int(tc.batch)*3*8*8, tc.seed)
			feed := map[string]*Tensor{
				"pixel_values": floatTensor(t, []int64{tc.batch, 3, 8, 8}, pixels),
			}

			got, err := gpuSess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Metal %s Run() error = %v", tc.name, err)
			}

			compareOutputsAgainstCPU(t, cpuOutputsByCase[i], got, 1e-4, 1e-4)
		}
	})
}

type miniLMParams struct {
	wordEmb  []float32
	posEmb   []float32
	tokEmb   []float32
	ln1Gamma []float32
	ln1Beta  []float32
	wq       []float32
	bq       []float32
	wk       []float32
	bk       []float32
	wv       []float32
	bv       []float32
	wo       []float32
	bo       []float32
	ln2Gamma []float32
	ln2Beta  []float32
	w1       []float32
	b1       []float32
	w2       []float32
	b2       []float32
	ln3Gamma []float32
	ln3Beta  []float32
}

func buildSyntheticMiniLM() (model *onnxpb.ModelProto, params miniLMParams) {
	const (
		vocab   = 16
		maxPos  = 16
		tokType = 2
		hidden  = 8
		ffn     = 16
	)

	params = miniLMParams{
		wordEmb:  deterministicFloats(vocab*hidden, 1),
		posEmb:   deterministicFloats(maxPos*hidden, 2),
		tokEmb:   deterministicFloats(tokType*hidden, 3),
		ln1Gamma: unitBiasFloats(hidden, 1.0, 0.05, 4),
		ln1Beta:  deterministicFloats(hidden, 5),
		wq:       deterministicFloats(hidden*hidden, 6),
		bq:       deterministicFloats(hidden, 7),
		wk:       deterministicFloats(hidden*hidden, 8),
		bk:       deterministicFloats(hidden, 9),
		wv:       deterministicFloats(hidden*hidden, 10),
		bv:       deterministicFloats(hidden, 11),
		wo:       deterministicFloats(hidden*hidden, 12),
		bo:       deterministicFloats(hidden, 13),
		ln2Gamma: unitBiasFloats(hidden, 1.0, 0.05, 14),
		ln2Beta:  deterministicFloats(hidden, 15),
		w1:       deterministicFloats(hidden*ffn, 16),
		b1:       deterministicFloats(ffn, 17),
		w2:       deterministicFloats(ffn*hidden, 18),
		b2:       deterministicFloats(hidden, 19),
		ln3Gamma: unitBiasFloats(hidden, 1.0, 0.05, 20),
		ln3Beta:  deterministicFloats(hidden, 21),
	}

	posIDs := make([]int64, maxPos)
	for i := range posIDs {
		posIDs[i] = int64(i)
	}

	inits := []*onnxpb.TensorProto{
		float32Init("word_emb", []int64{vocab, hidden}, params.wordEmb),
		float32Init("pos_emb", []int64{maxPos, hidden}, params.posEmb),
		float32Init("tok_emb", []int64{tokType, hidden}, params.tokEmb),
		float32Init("ln1_gamma", []int64{hidden}, params.ln1Gamma),
		float32Init("ln1_beta", []int64{hidden}, params.ln1Beta),
		float32Init("wq", []int64{hidden, hidden}, params.wq),
		float32Init("bq", []int64{hidden}, params.bq),
		float32Init("wk", []int64{hidden, hidden}, params.wk),
		float32Init("bk", []int64{hidden}, params.bk),
		float32Init("wv", []int64{hidden, hidden}, params.wv),
		float32Init("bv", []int64{hidden}, params.bv),
		float32Init("wo", []int64{hidden, hidden}, params.wo),
		float32Init("bo", []int64{hidden}, params.bo),
		float32Init("ln2_gamma", []int64{hidden}, params.ln2Gamma),
		float32Init("ln2_beta", []int64{hidden}, params.ln2Beta),
		float32Init("w1", []int64{hidden, ffn}, params.w1),
		float32Init("b1", []int64{ffn}, params.b1),
		float32Init("w2", []int64{ffn, hidden}, params.w2),
		float32Init("b2", []int64{hidden}, params.b2),
		float32Init("ln3_gamma", []int64{hidden}, params.ln3Gamma),
		float32Init("ln3_beta", []int64{hidden}, params.ln3Beta),
		int64Init("pos_table", []int64{1, maxPos}, posIDs),
		int64Init("idx0", nil, []int64{0}),
		int64Init("idx1", nil, []int64{1}),
		int64Init("slice_starts", []int64{1}, []int64{0}),
		int64Init("slice_axes", []int64{1}, []int64{1}),
		int64Init("axes0", []int64{1}, []int64{0}),
		int64Init("axes12", []int64{2}, []int64{1, 2}),
		int64Init("const_one_i", []int64{1}, []int64{1}),
		int64Init("const_heads_i", []int64{1}, []int64{2}),
		int64Init("const_hdim_i", []int64{1}, []int64{4}),
		int64Init("const_hid_i", []int64{1}, []int64{hidden}),
		boolInit("false_b", []int64{1}, []bool{false}),
		float32Init("mask_neg", nil, []float32{-10000.0}),
		float32Init("mask_zero", nil, []float32{0.0}),
		float32Init("ln_eps", nil, []float32{1e-12}),
		float32Init("two_f", nil, []float32{2.0}),
		float32Init("half_f", nil, []float32{0.5}),
		float32Init("one_f", nil, []float32{1.0}),
		float32Init("sqrt2_f", nil, []float32{float32(math.Sqrt2)}),
		float32Init("scale_dk", nil, []float32{2.0}),
	}

	nodes := []*onnxpb.NodeProto{
		// Dynamic batch and seq_len extraction via Shape + Gather + Unsqueeze + int64 Mul.
		{OpType: proto.String("Shape"), Input: []string{"input_ids"}, Output: []string{"ids_shape"}},
		gatherNode("ids_shape", "idx0", "b_scalar", 0),
		gatherNode("ids_shape", "idx1", "s_scalar", 0),
		{OpType: proto.String("Unsqueeze"), Input: []string{"b_scalar", "axes0"}, Output: []string{"b_1d"}},
		{OpType: proto.String("Unsqueeze"), Input: []string{"s_scalar", "axes0"}, Output: []string{"s_1d"}},
		{OpType: proto.String("Mul"), Input: []string{"s_1d", "const_one_i"}, Output: []string{"s_scaled"}},
		{OpType: proto.String("Slice"), Input: []string{"pos_table", "slice_starts", "s_scaled", "slice_axes"}, Output: []string{"pos_ids"}},

		// Embeddings.
		gatherNode("word_emb", "input_ids", "w_emb", 0),
		gatherNode("tok_emb", "token_type_ids", "t_emb", 0),
		gatherNode("pos_emb", "pos_ids", "p_emb", 0),
		{OpType: proto.String("Add"), Input: []string{"w_emb", "t_emb"}, Output: []string{"wt_emb"}},
		{OpType: proto.String("Add"), Input: []string{"wt_emb", "p_emb"}, Output: []string{"emb_sum"}},
	}

	nodes = append(nodes, layerNormNodes("emb_sum", "ln1_gamma", "ln1_beta", "ln_eps", "two_f", "emb_norm", "ln1")...)

	// Attention mask via Cast(bool) + Equal + Where + Unsqueeze(axes=[1,2]).
	nodes = append(nodes,
		&onnxpb.NodeProto{
			OpType: proto.String("Cast"),
			Input:  []string{"attention_mask"},
			Output: []string{"mask_bool"},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxpb.TensorProto_BOOL))},
			},
		},
		&onnxpb.NodeProto{OpType: proto.String("Equal"), Input: []string{"mask_bool", "false_b"}, Output: []string{"is_pad"}},
		&onnxpb.NodeProto{OpType: proto.String("Where"), Input: []string{"is_pad", "mask_neg", "mask_zero"}, Output: []string{"mask_2d"}},
		&onnxpb.NodeProto{OpType: proto.String("Unsqueeze"), Input: []string{"mask_2d", "axes12"}, Output: []string{"mask_4d"}},
		// Dynamic shapes for 4D QKV and 3D merged heads.
		concatNode([]string{"b_1d", "s_scaled", "const_heads_i", "const_hdim_i"}, "qkv_shape", 0),
		concatNode([]string{"b_1d", "s_scaled", "const_hid_i"}, "flat_shape", 0),
		// Q, K, V projections.
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"emb_norm", "wq"}, Output: []string{"q_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"q_mm", "bq"}, Output: []string{"q_lin"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"emb_norm", "wk"}, Output: []string{"k_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"k_mm", "bk"}, Output: []string{"k_lin"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"emb_norm", "wv"}, Output: []string{"v_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"v_mm", "bv"}, Output: []string{"v_lin"}},
		// Reshape & Transpose heads.
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"q_lin", "qkv_shape"}, Output: []string{"q_4d"}},
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"k_lin", "qkv_shape"}, Output: []string{"k_4d"}},
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"v_lin", "qkv_shape"}, Output: []string{"v_4d"}},
		transposeNode("q_4d", "q_t", []int64{0, 2, 1, 3}),
		transposeNode("k_4d", "k_t", []int64{0, 2, 3, 1}),
		transposeNode("v_4d", "v_t", []int64{0, 2, 1, 3}),
		// Scaled dot-product attention + mask + Softmax.
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"q_t", "k_t"}, Output: []string{"scores"}},
		&onnxpb.NodeProto{OpType: proto.String("Div"), Input: []string{"scores", "scale_dk"}, Output: []string{"scaled"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"scaled", "mask_4d"}, Output: []string{"masked"}},
		softmaxNode("masked", "probs", -1),
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"probs", "v_t"}, Output: []string{"ctx_4d"}},
		transposeNode("ctx_4d", "ctx_perm", []int64{0, 2, 1, 3}),
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"ctx_perm", "flat_shape"}, Output: []string{"ctx_flat"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ctx_flat", "wo"}, Output: []string{"attn_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"attn_mm", "bo"}, Output: []string{"attn_proj"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"emb_norm", "attn_proj"}, Output: []string{"attn_res"}},
	)

	nodes = append(nodes, layerNormNodes("attn_res", "ln2_gamma", "ln2_beta", "ln_eps", "two_f", "attn_ln", "ln2")...)

	// FFN with Erf GELU + residual + LayerNorm.
	nodes = append(nodes,
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"attn_ln", "w1"}, Output: []string{"ff1_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"ff1_mm", "b1"}, Output: []string{"ff1"}},
		&onnxpb.NodeProto{OpType: proto.String("Div"), Input: []string{"ff1", "sqrt2_f"}, Output: []string{"ff1_scaled"}},
		&onnxpb.NodeProto{OpType: proto.String("Erf"), Input: []string{"ff1_scaled"}, Output: []string{"ff1_erf"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"ff1_erf", "one_f"}, Output: []string{"ff1_plus1"}},
		&onnxpb.NodeProto{OpType: proto.String("Mul"), Input: []string{"ff1", "ff1_plus1"}, Output: []string{"ff1_gate"}},
		&onnxpb.NodeProto{OpType: proto.String("Mul"), Input: []string{"ff1_gate", "half_f"}, Output: []string{"ff1_gelu"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ff1_gelu", "w2"}, Output: []string{"ff2_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"ff2_mm", "b2"}, Output: []string{"ff2"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"attn_ln", "ff2"}, Output: []string{"ffn_res"}},
	)

	nodes = append(nodes, layerNormNodes("ffn_res", "ln3_gamma", "ln3_beta", "ln_eps", "two_f", "last_hidden_state", "ln3")...)

	model = &onnxpb.ModelProto{
		IrVersion: proto.Int64(7),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(14)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("synthetic_minilm"),
			Input: []*onnxpb.ValueInfoProto{
				symbolicValueInfo("input_ids", onnxpb.TensorProto_INT64, []string{"batch_size", "sequence_length"}, nil),
				symbolicValueInfo("attention_mask", onnxpb.TensorProto_INT64, []string{"batch_size", "sequence_length"}, nil),
				symbolicValueInfo("token_type_ids", onnxpb.TensorProto_INT64, []string{"batch_size", "sequence_length"}, nil),
			},
			Output: []*onnxpb.ValueInfoProto{
				symbolicValueInfo("last_hidden_state", onnxpb.TensorProto_FLOAT, []string{"batch_size", "sequence_length", ""}, []int64{0, 0, hidden}),
			},
			Initializer: inits,
			Node:        nodes,
		},
	}

	return model, params
}

type vitParams struct {
	wPatch   []float32
	bPatch   []float32
	clsToken []float32
	posEmbed []float32
	ln1Gamma []float32
	ln1Beta  []float32
	wq       []float32
	bq       []float32
	wk       []float32
	bk       []float32
	wv       []float32
	bv       []float32
	wo       []float32
	bo       []float32
	ln2Gamma []float32
	ln2Beta  []float32
	w1       []float32
	b1       []float32
	w2       []float32
	b2       []float32
	wHead    []float32
	bHead    []float32
}

func buildSyntheticViTOpset11() (model *onnxpb.ModelProto, params vitParams) {
	const (
		channels   = 3
		patch      = 4
		hidden     = 8
		numPatches = 4
		tokens     = 5
		ffn        = 16
		classes    = 4
	)

	params = vitParams{
		wPatch:   deterministicFloats(hidden*channels*patch*patch, 31),
		bPatch:   deterministicFloats(hidden, 32),
		clsToken: deterministicFloats(hidden, 33),
		posEmbed: deterministicFloats(tokens*hidden, 34),
		ln1Gamma: unitBiasFloats(hidden, 1.0, 0.05, 35),
		ln1Beta:  deterministicFloats(hidden, 36),
		wq:       deterministicFloats(hidden*hidden, 37),
		bq:       deterministicFloats(hidden, 38),
		wk:       deterministicFloats(hidden*hidden, 39),
		bk:       deterministicFloats(hidden, 40),
		wv:       deterministicFloats(hidden*hidden, 41),
		bv:       deterministicFloats(hidden, 42),
		wo:       deterministicFloats(hidden*hidden, 43),
		bo:       deterministicFloats(hidden, 44),
		ln2Gamma: unitBiasFloats(hidden, 1.0, 0.05, 45),
		ln2Beta:  deterministicFloats(hidden, 46),
		w1:       deterministicFloats(hidden*ffn, 47),
		b1:       deterministicFloats(ffn, 48),
		w2:       deterministicFloats(ffn*hidden, 49),
		b2:       deterministicFloats(hidden, 50),
		wHead:    deterministicFloats(classes*hidden, 51),
		bHead:    deterministicFloats(classes, 52),
	}

	inits := []*onnxpb.TensorProto{
		float32Init("w_patch", []int64{hidden, channels, patch, patch}, params.wPatch),
		float32Init("b_patch", []int64{hidden}, params.bPatch),
		float32Init("cls_token", []int64{1, 1, hidden}, params.clsToken),
		float32Init("pos_embed", []int64{1, tokens, hidden}, params.posEmbed),
		float32Init("ln1_gamma", []int64{hidden}, params.ln1Gamma),
		float32Init("ln1_beta", []int64{hidden}, params.ln1Beta),
		float32Init("wq", []int64{hidden, hidden}, params.wq),
		float32Init("bq", []int64{hidden}, params.bq),
		float32Init("wk", []int64{hidden, hidden}, params.wk),
		float32Init("bk", []int64{hidden}, params.bk),
		float32Init("wv", []int64{hidden, hidden}, params.wv),
		float32Init("bv", []int64{hidden}, params.bv),
		float32Init("wo", []int64{hidden, hidden}, params.wo),
		float32Init("bo", []int64{hidden}, params.bo),
		float32Init("ln2_gamma", []int64{hidden}, params.ln2Gamma),
		float32Init("ln2_beta", []int64{hidden}, params.ln2Beta),
		float32Init("w1", []int64{hidden, ffn}, params.w1),
		float32Init("b1", []int64{ffn}, params.b1),
		float32Init("w2", []int64{ffn, hidden}, params.w2),
		float32Init("b2", []int64{hidden}, params.b2),
		float32Init("w_head", []int64{classes, hidden}, params.wHead),
		float32Init("b_head", []int64{classes}, params.bHead),
		int64Init("idx0", nil, []int64{0}),
		int64Init("idx2", nil, []int64{2}),
		int64Init("idx3", nil, []int64{3}),
		int64Init("const_4_s", nil, []int64{numPatches}),
		int64Init("const_1_1d", []int64{1}, []int64{1}),
		int64Init("const_tok_1d", []int64{1}, []int64{tokens}),
		int64Init("const_heads_1d", []int64{1}, []int64{2}),
		int64Init("const_hdim_1d", []int64{1}, []int64{4}),
		int64Init("const_hid_1d", []int64{1}, []int64{hidden}),
		float32Init("ln_eps", nil, []float32{1e-12}),
		float32Init("two_f", nil, []float32{2.0}),
		float32Init("half_f", nil, []float32{0.5}),
		float32Init("one_f", nil, []float32{1.0}),
		float32Init("sqrt2_f", nil, []float32{float32(math.Sqrt2)}),
		float32Init("scale_dk", nil, []float32{2.0}),
	}

	nodes := []*onnxpb.NodeProto{
		// Conv patch embed: [B, 3, 8, 8] -> [B, 8, 2, 2].
		{
			OpType: proto.String("Conv"),
			Input:  []string{"pixel_values", "w_patch", "b_patch"},
			Output: []string{"patch_conv"},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
				{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{patch, patch}},
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 0, 0, 0}},
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{patch, patch}},
			},
		},
		// Opset-11 Unsqueeze (axes attribute), int64 Mul, Equal, and Where for dynamic shape.
		{OpType: proto.String("Shape"), Input: []string{"patch_conv"}, Output: []string{"conv_shape"}},
		gatherNode("conv_shape", "idx0", "b_s", 0),
		gatherNode("conv_shape", "idx2", "h_s", 0),
		gatherNode("conv_shape", "idx3", "w_s", 0),
		unsqueeze11Node("b_s", "b_1d", []int64{0}),
		{OpType: proto.String("Mul"), Input: []string{"h_s", "w_s"}, Output: []string{"hw_s"}},
		{OpType: proto.String("Equal"), Input: []string{"hw_s", "const_4_s"}, Output: []string{"hw_ok"}},
		{OpType: proto.String("Where"), Input: []string{"hw_ok", "hw_s", "const_4_s"}, Output: []string{"np_s"}},
		unsqueeze11Node("np_s", "np_1d", []int64{0}),
		concatNode([]string{"b_1d", "const_hid_1d", "np_1d"}, "patch_flat_shape", 0),
		{OpType: proto.String("Reshape"), Input: []string{"patch_conv", "patch_flat_shape"}, Output: []string{"patch_flat"}},
		transposeNode("patch_flat", "patch_seq", []int64{0, 2, 1}),
		concatNode([]string{"b_1d", "const_1_1d", "const_hid_1d"}, "cls_shape", 0),
		{OpType: proto.String("Expand"), Input: []string{"cls_token", "cls_shape"}, Output: []string{"cls_exp"}},
		concatNode([]string{"cls_exp", "patch_seq"}, "tokens_raw", 1),
		{OpType: proto.String("Add"), Input: []string{"tokens_raw", "pos_embed"}, Output: []string{"tokens"}},
	}

	nodes = append(nodes, layerNormNodes("tokens", "ln1_gamma", "ln1_beta", "ln_eps", "two_f", "ln1_out", "ln1")...)

	nodes = append(nodes,
		concatNode([]string{"b_1d", "const_tok_1d", "const_heads_1d", "const_hdim_1d"}, "qkv_shape", 0),
		concatNode([]string{"b_1d", "const_tok_1d", "const_hid_1d"}, "tok_shape", 0),
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ln1_out", "wq"}, Output: []string{"q_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"q_mm", "bq"}, Output: []string{"q_lin"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ln1_out", "wk"}, Output: []string{"k_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"k_mm", "bk"}, Output: []string{"k_lin"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ln1_out", "wv"}, Output: []string{"v_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"v_mm", "bv"}, Output: []string{"v_lin"}},
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"q_lin", "qkv_shape"}, Output: []string{"q_4d"}},
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"k_lin", "qkv_shape"}, Output: []string{"k_4d"}},
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"v_lin", "qkv_shape"}, Output: []string{"v_4d"}},
		transposeNode("q_4d", "q_t", []int64{0, 2, 1, 3}),
		transposeNode("k_4d", "k_t", []int64{0, 2, 3, 1}),
		transposeNode("v_4d", "v_t", []int64{0, 2, 1, 3}),
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"q_t", "k_t"}, Output: []string{"scores"}},
		&onnxpb.NodeProto{OpType: proto.String("Div"), Input: []string{"scores", "scale_dk"}, Output: []string{"scaled"}},
		softmaxNode("scaled", "probs", 3),
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"probs", "v_t"}, Output: []string{"ctx_4d"}},
		transposeNode("ctx_4d", "ctx_perm", []int64{0, 2, 1, 3}),
		&onnxpb.NodeProto{OpType: proto.String("Reshape"), Input: []string{"ctx_perm", "tok_shape"}, Output: []string{"ctx_flat"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ctx_flat", "wo"}, Output: []string{"attn_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"attn_mm", "bo"}, Output: []string{"attn_proj"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"tokens", "attn_proj"}, Output: []string{"attn_res"}},
	)

	nodes = append(nodes, layerNormNodes("attn_res", "ln2_gamma", "ln2_beta", "ln_eps", "two_f", "ln2_out", "ln2")...)

	nodes = append(nodes,
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ln2_out", "w1"}, Output: []string{"ff1_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"ff1_mm", "b1"}, Output: []string{"ff1"}},
		&onnxpb.NodeProto{OpType: proto.String("Div"), Input: []string{"ff1", "sqrt2_f"}, Output: []string{"ff1_scaled"}},
		&onnxpb.NodeProto{OpType: proto.String("Erf"), Input: []string{"ff1_scaled"}, Output: []string{"ff1_erf"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"ff1_erf", "one_f"}, Output: []string{"ff1_plus1"}},
		&onnxpb.NodeProto{OpType: proto.String("Mul"), Input: []string{"ff1", "ff1_plus1"}, Output: []string{"ff1_gate"}},
		&onnxpb.NodeProto{OpType: proto.String("Mul"), Input: []string{"ff1_gate", "half_f"}, Output: []string{"ff1_gelu"}},
		&onnxpb.NodeProto{OpType: proto.String("MatMul"), Input: []string{"ff1_gelu", "w2"}, Output: []string{"ff2_mm"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"ff2_mm", "b2"}, Output: []string{"ff2"}},
		&onnxpb.NodeProto{OpType: proto.String("Add"), Input: []string{"attn_res", "ff2"}, Output: []string{"enc_out"}},
		gatherNode("enc_out", "idx0", "cls_hidden", 1),
		&onnxpb.NodeProto{
			OpType: proto.String("Gemm"),
			Input:  []string{"cls_hidden", "w_head", "b_head"},
			Output: []string{"logits"},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1.0)},
				{Name: proto.String("beta"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1.0)},
				{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
			},
		},
	)

	model = &onnxpb.ModelProto{
		IrVersion: proto.Int64(6),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(11)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("synthetic_vit_opset11"),
			Input: []*onnxpb.ValueInfoProto{
				symbolicValueInfo("pixel_values", onnxpb.TensorProto_FLOAT, []string{"batch_size", "num_channels", "height", "width"}, nil),
			},
			Output: []*onnxpb.ValueInfoProto{
				symbolicValueInfo("logits", onnxpb.TensorProto_FLOAT, []string{"batch_size", ""}, []int64{0, classes}),
			},
			Initializer: inits,
			Node:        nodes,
		},
	}

	return model, params
}

func layerNormNodes(in, gamma, beta, eps, two, out, prefix string) (nodes []*onnxpb.NodeProto) {
	return []*onnxpb.NodeProto{
		reduceMeanNode(in, prefix+"_mean", []int64{-1}, 1),
		{OpType: proto.String("Sub"), Input: []string{in, prefix + "_mean"}, Output: []string{prefix + "_diff"}},
		{OpType: proto.String("Pow"), Input: []string{prefix + "_diff", two}, Output: []string{prefix + "_sq"}},
		reduceMeanNode(prefix+"_sq", prefix+"_var", []int64{-1}, 1),
		{OpType: proto.String("Add"), Input: []string{prefix + "_var", eps}, Output: []string{prefix + "_var_eps"}},
		{OpType: proto.String("Sqrt"), Input: []string{prefix + "_var_eps"}, Output: []string{prefix + "_std"}},
		{OpType: proto.String("Div"), Input: []string{prefix + "_diff", prefix + "_std"}, Output: []string{prefix + "_norm"}},
		{OpType: proto.String("Mul"), Input: []string{prefix + "_norm", gamma}, Output: []string{prefix + "_scaled"}},
		{OpType: proto.String("Add"), Input: []string{prefix + "_scaled", beta}, Output: []string{out}},
	}
}

func gatherNode(data, indices, out string, axis int64) (node *onnxpb.NodeProto) {
	return &onnxpb.NodeProto{
		OpType: proto.String("Gather"),
		Input:  []string{data, indices},
		Output: []string{out},
		Attribute: []*onnxpb.AttributeProto{
			{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(axis)},
		},
	}
}

func unsqueeze11Node(in, out string, axes []int64) (node *onnxpb.NodeProto) {
	return &onnxpb.NodeProto{
		OpType: proto.String("Unsqueeze"),
		Input:  []string{in},
		Output: []string{out},
		Attribute: []*onnxpb.AttributeProto{
			{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: axes},
		},
	}
}

func concatNode(inputs []string, out string, axis int64) (node *onnxpb.NodeProto) {
	return &onnxpb.NodeProto{
		OpType: proto.String("Concat"),
		Input:  inputs,
		Output: []string{out},
		Attribute: []*onnxpb.AttributeProto{
			{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(axis)},
		},
	}
}

func transposeNode(in, out string, perm []int64) (node *onnxpb.NodeProto) {
	return &onnxpb.NodeProto{
		OpType: proto.String("Transpose"),
		Input:  []string{in},
		Output: []string{out},
		Attribute: []*onnxpb.AttributeProto{
			{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: perm},
		},
	}
}

func softmaxNode(in, out string, axis int64) (node *onnxpb.NodeProto) {
	return &onnxpb.NodeProto{
		OpType: proto.String("Softmax"),
		Input:  []string{in},
		Output: []string{out},
		Attribute: []*onnxpb.AttributeProto{
			{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(axis)},
		},
	}
}

func reduceMeanNode(in, out string, axes []int64, keepdims int64) (node *onnxpb.NodeProto) {
	return &onnxpb.NodeProto{
		OpType: proto.String("ReduceMean"),
		Input:  []string{in},
		Output: []string{out},
		Attribute: []*onnxpb.AttributeProto{
			{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: axes},
			{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(keepdims)},
		},
	}
}

func float32Init(name string, dims []int64, values []float32) (tensor *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
		Dims:      dims,
		FloatData: values,
	}
}

func int64Init(name string, dims []int64, values []int64) (tensor *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(int32(onnxpb.TensorProto_INT64)),
		Dims:      dims,
		Int64Data: values,
	}
}

func boolInit(name string, dims []int64, values []bool) (tensor *onnxpb.TensorProto) {
	raw := make([]byte, len(values))
	for i, v := range values {
		if v {
			raw[i] = 1
		}
	}

	return &onnxpb.TensorProto{
		Name:     proto.String(name),
		DataType: proto.Int32(int32(onnxpb.TensorProto_BOOL)),
		Dims:     dims,
		RawData:  raw,
	}
}

func symbolicValueInfo(name string, elem onnxpb.TensorProto_DataType, sym []string, fixed []int64) (vi *onnxpb.ValueInfoProto) {
	dims := make([]*onnxpb.TensorShapeProto_Dimension, len(sym))
	for i, s := range sym {
		if s != "" {
			dims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: s},
			}
		} else {
			dims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: fixed[i]},
			}
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(elem)),
					Shape:    &onnxpb.TensorShapeProto{Dim: dims},
				},
			},
		},
	}
}

func unitBiasFloats(count int, base, scale float64, seed int) (out []float32) {
	delta := deterministicFloats(count, seed)
	out = make([]float32, count)
	for i := range out {
		out[i] = float32(base + scale*float64(delta[i]))
	}

	return out
}

func assertFloat32Close(t *testing.T, label string, gotTensor *Tensor, want []float32, maxAbs float64) {
	t.Helper()
	got, err := gotTensor.Float32Values()
	if err != nil {
		t.Fatalf("%s Float32Values() error = %v", label, err)
	}

	if len(got) != len(want) {
		t.Fatalf("%s len = %d, want %d", label, len(got), len(want))
	}

	var worst float64
	var worstIdx int
	for i := range got {
		diff := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(diff) || diff > worst {
			worst = diff
			worstIdx = i
		}
	}

	if math.IsNaN(worst) || worst > maxAbs {
		t.Fatalf("%s max_abs=%g at [%d] (got=%g, want=%g) > %g", label, worst, worstIdx, got[worstIdx], want[worstIdx], maxAbs)
	}
}

func referenceMiniLM(p miniLMParams, batch, seq int, inputIDs, attnMask, tokenTypes []int64) (out []float32) {
	const (
		hidden  = 8
		heads   = 2
		headDim = 4
		ffn     = 16
	)

	emb := make([]float64, batch*seq*hidden)
	for b := 0; b < batch; b++ {
		for s := 0; s < seq; s++ {
			wid := int(inputIDs[b*seq+s])
			tid := int(tokenTypes[b*seq+s])
			for d := 0; d < hidden; d++ {
				emb[(b*seq+s)*hidden+d] = float64(p.wordEmb[wid*hidden+d]) +
					float64(p.tokEmb[tid*hidden+d]) +
					float64(p.posEmb[s*hidden+d])
			}
		}
	}

	embNorm := refLayerNorm(emb, batch*seq, hidden, p.ln1Gamma, p.ln1Beta)
	maskBias := make([]float64, batch*seq)
	for i, m := range attnMask {
		if m == 0 {
			maskBias[i] = -10000.0
		}
	}

	attnOut := refMHA(embNorm, batch, seq, hidden, heads, headDim, p.wq, p.bq, p.wk, p.bk, p.wv, p.bv, p.wo, p.bo, maskBias)
	attnRes := addVec(embNorm, attnOut)
	attnLN := refLayerNorm(attnRes, batch*seq, hidden, p.ln2Gamma, p.ln2Beta)

	ff1 := refLinear(attnLN, batch*seq, hidden, ffn, p.w1, p.b1)
	for i, v := range ff1 {
		ff1[i] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
	}

	ff2 := refLinear(ff1, batch*seq, ffn, hidden, p.w2, p.b2)
	ffnRes := addVec(attnLN, ff2)
	finalLN := refLayerNorm(ffnRes, batch*seq, hidden, p.ln3Gamma, p.ln3Beta)

	out = make([]float32, len(finalLN))
	for i, v := range finalLN {
		out[i] = float32(v)
	}

	return out
}

func referenceViTOpset11(p vitParams, batch int, pixels []float32) (out []float32) {
	const (
		channels = 3
		inH      = 8
		inW      = 8
		patch    = 4
		outH     = 2
		outW     = 2
		hidden   = 8
		tokens   = 5
		heads    = 2
		headDim  = 4
		ffn      = 16
		classes  = 4
	)

	seq := make([]float64, batch*tokens*hidden)
	for b := 0; b < batch; b++ {
		for d := 0; d < hidden; d++ {
			seq[(b*tokens+0)*hidden+d] = float64(p.clsToken[d]) + float64(p.posEmbed[0*hidden+d])
		}

		for oh := 0; oh < outH; oh++ {
			for ow := 0; ow < outW; ow++ {
				tokIdx := 1 + oh*outW + ow
				for d := 0; d < hidden; d++ {
					sum := float64(p.bPatch[d])
					for c := 0; c < channels; c++ {
						for kh := 0; kh < patch; kh++ {
							for kw := 0; kw < patch; kw++ {
								ih := oh*patch + kh
								iw := ow*patch + kw
								pixIdx := ((b*channels+c)*inH+ih)*inW + iw
								wIdx := ((d*channels+c)*patch+kh)*patch + kw
								sum += float64(pixels[pixIdx]) * float64(p.wPatch[wIdx])
							}
						}
					}

					seq[(b*tokens+tokIdx)*hidden+d] = sum + float64(p.posEmbed[tokIdx*hidden+d])
				}
			}
		}
	}

	ln1 := refLayerNorm(seq, batch*tokens, hidden, p.ln1Gamma, p.ln1Beta)
	attnOut := refMHA(ln1, batch, tokens, hidden, heads, headDim, p.wq, p.bq, p.wk, p.bk, p.wv, p.bv, p.wo, p.bo, nil)
	attnRes := addVec(seq, attnOut)
	ln2 := refLayerNorm(attnRes, batch*tokens, hidden, p.ln2Gamma, p.ln2Beta)

	ff1 := refLinear(ln2, batch*tokens, hidden, ffn, p.w1, p.b1)
	for i, v := range ff1 {
		ff1[i] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
	}

	ff2 := refLinear(ff1, batch*tokens, ffn, hidden, p.w2, p.b2)
	encOut := addVec(attnRes, ff2)

	out = make([]float32, batch*classes)
	for b := 0; b < batch; b++ {
		clsBase := (b * tokens) * hidden
		for c := 0; c < classes; c++ {
			sum := float64(p.bHead[c])
			for d := 0; d < hidden; d++ {
				sum += encOut[clsBase+d] * float64(p.wHead[c*hidden+d])
			}

			out[b*classes+c] = float32(sum)
		}
	}

	return out
}

func refLayerNorm(x []float64, rows, dim int, gamma, beta []float32) (out []float64) {
	out = make([]float64, len(x))
	for r := 0; r < rows; r++ {
		base := r * dim
		var mean float64
		for d := 0; d < dim; d++ {
			mean += x[base+d]
		}

		mean /= float64(dim)
		var variance float64
		for d := 0; d < dim; d++ {
			diff := x[base+d] - mean
			variance += diff * diff
		}

		invStd := 1.0 / math.Sqrt(variance/float64(dim)+1e-12)
		for d := 0; d < dim; d++ {
			out[base+d] = (x[base+d]-mean)*invStd*float64(gamma[d]) + float64(beta[d])
		}
	}

	return out
}

func refLinear(x []float64, rows, inDim, outDim int, w, b []float32) (out []float64) {
	out = make([]float64, rows*outDim)
	for r := 0; r < rows; r++ {
		for o := 0; o < outDim; o++ {
			sum := float64(b[o])
			for k := 0; k < inDim; k++ {
				sum += x[r*inDim+k] * float64(w[k*outDim+o])
			}

			out[r*outDim+o] = sum
		}
	}

	return out
}

func refMHA(x []float64, batch, seq, hidden, heads, headDim int, wq, bq, wk, bk, wv, bv, wo, bo []float32, maskBias []float64) (out []float64) {
	q := refLinear(x, batch*seq, hidden, hidden, wq, bq)
	k := refLinear(x, batch*seq, hidden, hidden, wk, bk)
	v := refLinear(x, batch*seq, hidden, hidden, wv, bv)

	ctx := make([]float64, batch*seq*hidden)
	scale := 1.0 / math.Sqrt(float64(headDim))
	scores := make([]float64, seq)

	for b := 0; b < batch; b++ {
		for h := 0; h < heads; h++ {
			hOff := h * headDim
			for i := 0; i < seq; i++ {
				maxScore := math.Inf(-1)
				for j := 0; j < seq; j++ {
					var dot float64
					for d := 0; d < headDim; d++ {
						dot += q[(b*seq+i)*hidden+hOff+d] * k[(b*seq+j)*hidden+hOff+d]
					}

					score := dot * scale
					if maskBias != nil {
						score += maskBias[b*seq+j]
					}

					scores[j] = score
					if score > maxScore {
						maxScore = score
					}
				}

				var sumExp float64
				for j := 0; j < seq; j++ {
					scores[j] = math.Exp(scores[j] - maxScore)
					sumExp += scores[j]
				}

				for j := 0; j < seq; j++ {
					prob := scores[j] / sumExp
					for d := 0; d < headDim; d++ {
						ctx[(b*seq+i)*hidden+hOff+d] += prob * v[(b*seq+j)*hidden+hOff+d]
					}
				}
			}
		}
	}

	return refLinear(ctx, batch*seq, hidden, hidden, wo, bo)
}

func addVec(a, b []float64) (out []float64) {
	if len(a) != len(b) {
		panic(fmt.Sprintf("addVec length mismatch: %d != %d", len(a), len(b)))
	}

	out = make([]float64, len(a))
	for i := range a {
		out[i] = a[i] + b[i]
	}

	return out
}
