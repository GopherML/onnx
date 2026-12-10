package onnx

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestProductionMobileNetV2StageCPU(t *testing.T) {
	data := buildMobileNetV2StageGraph(t)
	model := loadedModel(t, data, Options{Limits: largeModelLimits()})
	session := modelSession(t, model)

	for _, batch := range []int64{1, 4} {
		t.Run(fmt.Sprintf("B%d", batch), func(t *testing.T) {
			inputs := makeMobileNetV2StageInputs(t, batch)
			first, err := session.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			second, err := session.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			out := namedOutputTensor(t, first, "logits")
			assertTensorShape(t, out, []int64{batch, 1000})
			assertFiniteNonTrivial(t, out)
			compareOutputsAgainstCPU(t, first, second, 0, 0)
		})
	}
}

func TestProductionMobileNetV2StageMetal(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}

	data := buildMobileNetV2StageGraph(t)
	cpuModel := loadedModel(t, data, Options{Limits: largeModelLimits()})
	cpuSession := modelSession(t, cpuModel)

	precisions := []struct {
		name string
		wp   WeightPrecision
		ap   ActivationPrecision
		atol float64
		rtol float64
	}{
		{"FP32", WeightFloat32, ActivationFloat32, 1e-4, 1e-4},
		{"FP16", WeightFloat16, ActivationFloat32, 2e-2, 2e-2},
		{"FP16_ActFP16", WeightFloat16, ActivationFloat16, 4e-2, 4e-2},
		{"BF16", WeightBFloat16, ActivationFloat32, 1e-1, 1e-1},
	}

	var fp32ActBytes uint64
	for _, prec := range precisions {
		t.Run(prec.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp, ActivationPrecision: prec.ap},
			})
			gpuSession := modelSession(t, gpuModel)

			for _, batch := range []int64{1, 4} {
				inputs := makeMobileNetV2StageInputs(t, batch)
				cpuOut, err := cpuSession.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				for repeat := 0; repeat < 2; repeat++ {
					gpuOut, runErr := gpuSession.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.atol, prec.rtol)
				}
			}

			stats, statsErr := gpuSession.GPUStats()
			if statsErr != nil {
				t.Fatalf("GPUStats failed: %v", statsErr)
			}

			// After Pad+Conv fusion (ONNX-19: dw_pad folded into dw_conv) and
			// Conv+BN folding (ONNX-05: 3 BN nodes), remaining nodes are:
			// expand_conv, expand_relu6, dw_conv, dw_relu6, proj_conv, res_add, gap, flat, classifier.
			// Total: 9 DeviceOps, 0 HostFallbackOps, 1 ScopeSubmits (100% GPU-resident).
			if stats.DeviceOps != 9 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostUploads != 1 || stats.HostDownloads != 1 || stats.ActivationBuffers == 0 {
				t.Fatalf("unexpected MobileNetV2Stage Metal stats (%s): %+v", prec.name, stats)
			}

			if prec.name == "FP32" {
				fp32ActBytes = stats.ActivationBytes
			} else if prec.ap == ActivationFloat16 && stats.ActivationBytes > fp32ActBytes*75/100 {
				t.Fatalf("expected significantly reduced ActivationBytes in ActivationFloat16 (%d) vs FP32 (%d)", stats.ActivationBytes, fp32ActBytes)
			}
		})
	}
}

func TestProductionMiniLMEncoderCPU(t *testing.T) {
	data := buildMiniLMEncoderGraph(t, 32)
	model := loadedModel(t, data, Options{Limits: largeModelLimits()})
	session := modelSession(t, model)

	for _, batch := range []int64{1, 4} {
		t.Run(fmt.Sprintf("B%d_S32", batch), func(t *testing.T) {
			inputs := makeMiniLMEncoderInputs(t, batch, 32)
			first, err := session.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			second, err := session.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			out := namedOutputTensor(t, first, "embedding")
			assertTensorShape(t, out, []int64{batch, 384})
			assertFiniteNonTrivial(t, out)
			compareOutputsAgainstCPU(t, first, second, 0, 0)
		})
	}

	// Verify attention_mask changes the output embedding.
	maskedInputs := makeMiniLMEncoderInputs(t, 1, 32)
	fullMaskVals := make([]int64, 32)
	for i := range fullMaskVals {
		fullMaskVals[i] = 1
	}

	fullMask, err := NewInt64([]int64{1, 32}, fullMaskVals)
	if err != nil {
		t.Fatal(err)
	}

	unmaskedInputs := map[string]*Tensor{
		"input_ids":      maskedInputs["input_ids"],
		"attention_mask": fullMask,
	}

	maskedOut, err := session.Run(context.Background(), maskedInputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	unmaskedOut, err := session.Run(context.Background(), unmaskedInputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	maskedVals, err := namedOutputTensor(t, maskedOut, "embedding").Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	unmaskedVals, err := namedOutputTensor(t, unmaskedOut, "embedding").Float32Values()
	if err != nil {
		t.Fatal(err)
	}
	var maxDiff float64
	for i := range maskedVals {
		diff := math.Abs(float64(maskedVals[i] - unmaskedVals[i]))
		if diff > maxDiff {
			maxDiff = diff
		}
	}

	if maxDiff < 1e-4 {
		t.Fatalf("expected attention_mask to affect embedding output, maxDiff=%g", maxDiff)
	}
}

func TestProductionMiniLMEncoderMetal(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}

	data := buildMiniLMEncoderGraph(t, 32)
	cpuModel := loadedModel(t, data, Options{Limits: largeModelLimits()})
	cpuSession := modelSession(t, cpuModel)

	precisions := []struct {
		name string
		wp   WeightPrecision
		atol float64
		rtol float64
	}{
		{"FP32", WeightFloat32, 2e-4, 2e-4},
		{"FP16", WeightFloat16, 3e-2, 3e-2},
		{"BF16", WeightBFloat16, 1.5e-1, 1.5e-1},
	}

	for _, prec := range precisions {
		t.Run(prec.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp},
			})
			gpuSession := modelSession(t, gpuModel)

			for _, batch := range []int64{1, 4} {
				inputs := makeMiniLMEncoderInputs(t, batch, 32)
				cpuOut, err := cpuSession.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				for repeat := 0; repeat < 2; repeat++ {
					gpuOut, runErr := gpuSession.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.atol, prec.rtol)
				}
			}

			stats, statsErr := gpuSession.GPUStats()
			if statsErr != nil {
				t.Fatalf("GPUStats failed: %v", statsErr)
			}

			// After ONNX-08 constant folding (3 nodes), partial Shape-15 folding
			// (seq_shape + pos_slice -> 2 nodes), and ONNX-09 Transpose+MatMul fusion
			// (1 node), the 51-node graph compiles to 45 runtime ops:
			// 40 DeviceOps (tok_gather on Metal + Expand, Split, both ReduceMean ops)
			// and 5 HostFallbackOps (pure-integer/cast/metadata ops), executing in
			// a single Metal ScopeSubmit.
			if stats.DeviceOps != 40 || stats.HostFallbackOps != 5 || stats.ScopeSubmits != 1 || stats.ActivationBuffers == 0 {
				t.Fatalf("unexpected MiniLMEncoder Metal stats (%s): %+v", prec.name, stats)
			}
		})
	}
}

func namedOutputTensor(t *testing.T, outputs []NamedTensor, name string) (out *Tensor) {
	t.Helper()
	for _, item := range outputs {
		if item.Name == name {
			return item.Tensor
		}
	}

	t.Fatalf("missing output %q", name)
	return nil
}

func assertTensorShape(t *testing.T, tensor *Tensor, want []int64) {
	t.Helper()
	got := tensor.Shape()
	if len(got) != len(want) {
		t.Fatalf("shape rank mismatch: got %v, want %v", got, want)
	}

	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("shape mismatch: got %v, want %v", got, want)
		}
	}
}

func assertFiniteNonTrivial(t *testing.T, tensor *Tensor) {
	t.Helper()
	vals, err := tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}
	var (
		hasNonZero bool
		minVal     = math.Inf(1)
		maxVal     = math.Inf(-1)
	)

	for i, v := range vals {
		fv := float64(v)
		if math.IsNaN(fv) || math.IsInf(fv, 0) {
			t.Fatalf("non-finite output at index %d: %v", i, v)
		}

		if v != 0 {
			hasNonZero = true
		}

		if fv < minVal {
			minVal = fv
		}

		if fv > maxVal {
			maxVal = fv
		}
	}

	if !hasNonZero || maxVal-minVal < 1e-5 {
		t.Fatalf("output appears trivial: min=%g max=%g", minVal, maxVal)
	}
}

func scaledDeterministicFloats(count, seed int, scale float32) (out []float32) {
	out = deterministicFloats(count, seed)
	for i := range out {
		out[i] *= scale
	}

	return out
}

func makeMobileNetV2StageInputs(tb testing.TB, batch int64) (inputs map[string]*Tensor) {
	tb.Helper()
	x, err := NewFloat32([]int64{batch, 32, 28, 28}, deterministicFloats(int(batch*32*28*28), 2101))
	if err != nil {
		tb.Fatal(err)
	}

	return map[string]*Tensor{"x": x}
}

func buildMobileNetV2StageGraph(tb testing.TB) (data []byte) {
	tb.Helper()
	const (
		inChannels  int64 = 32
		midChannels int64 = 96
		numClasses  int64 = 1000
	)

	wire := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-production-models"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("mobilenetv2_inverted_residual_stage"),
			Input: []*onnxpb.ValueInfoProto{
				makeDynamic4DFloatValueInfo("x", "batch", inChannels, 28, 28),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("logits", "batch", numClasses),
			},
			Initializer: []*onnxpb.TensorProto{
				// Expand 1x1 conv (32 -> 96) + BN
				makeFloatInitializer("expand_w", []int64{midChannels, inChannels, 1, 1}, scaledDeterministicFloats(int(midChannels*inChannels), 2111, 0.2)),
				makeFloatInitializer("expand_b", []int64{midChannels}, scaledDeterministicFloats(int(midChannels), 2112, 0.1)),
				makeFloatInitializer("expand_bn_scale", []int64{midChannels}, positiveFloats(int(midChannels), 2113)),
				makeFloatInitializer("expand_bn_bias", []int64{midChannels}, scaledDeterministicFloats(int(midChannels), 2114, 0.1)),
				makeFloatInitializer("expand_bn_mean", []int64{midChannels}, scaledDeterministicFloats(int(midChannels), 2115, 0.05)),
				makeFloatInitializer("expand_bn_var", []int64{midChannels}, positiveFloats(int(midChannels), 2116)),

				// Pad(constant=0, spatial [1,1,1,1]) + Depthwise 3x3 conv (group=96) + BN
				makeInt64Initializer("dw_pads", []int64{8}, []int64{0, 0, 1, 1, 0, 0, 1, 1}),
				makeFloatInitializer("pad_zero", nil, []float32{0}),
				makeFloatInitializer("dw_w", []int64{midChannels, 1, 3, 3}, scaledDeterministicFloats(int(midChannels*9), 2121, 0.3)),
				makeFloatInitializer("dw_b", []int64{midChannels}, scaledDeterministicFloats(int(midChannels), 2122, 0.1)),
				makeFloatInitializer("dw_bn_scale", []int64{midChannels}, positiveFloats(int(midChannels), 2123)),
				makeFloatInitializer("dw_bn_bias", []int64{midChannels}, scaledDeterministicFloats(int(midChannels), 2124, 0.1)),
				makeFloatInitializer("dw_bn_mean", []int64{midChannels}, scaledDeterministicFloats(int(midChannels), 2125, 0.05)),
				makeFloatInitializer("dw_bn_var", []int64{midChannels}, positiveFloats(int(midChannels), 2126)),

				// Project 1x1 conv (96 -> 32) + BN
				makeFloatInitializer("proj_w", []int64{inChannels, midChannels, 1, 1}, scaledDeterministicFloats(int(inChannels*midChannels), 2131, 0.15)),
				makeFloatInitializer("proj_b", []int64{inChannels}, scaledDeterministicFloats(int(inChannels), 2132, 0.05)),
				makeFloatInitializer("proj_bn_scale", []int64{inChannels}, positiveFloats(int(inChannels), 2133)),
				makeFloatInitializer("proj_bn_bias", []int64{inChannels}, scaledDeterministicFloats(int(inChannels), 2134, 0.05)),
				makeFloatInitializer("proj_bn_mean", []int64{inChannels}, scaledDeterministicFloats(int(inChannels), 2135, 0.05)),
				makeFloatInitializer("proj_bn_var", []int64{inChannels}, positiveFloats(int(inChannels), 2136)),

				// ReLU6 bounds
				makeFloatInitializer("clip_min", nil, []float32{0}),
				makeFloatInitializer("clip_max", nil, []float32{6}),

				// Classifier Gemm (32 -> 1000)
				makeFloatInitializer("cls_w", []int64{inChannels, numClasses}, scaledDeterministicFloats(int(inChannels*numClasses), 2141, 0.2)),
				makeFloatInitializer("cls_b", []int64{numClasses}, scaledDeterministicFloats(int(numClasses), 2142, 0.05)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("expand_conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"x", "expand_w", "expand_b"},
					Output: []string{"expand_c"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 0, 0, 0}},
					},
				},
				{
					Name:      proto.String("expand_bn"),
					OpType:    proto.String("BatchNormalization"),
					Input:     []string{"expand_c", "expand_bn_scale", "expand_bn_bias", "expand_bn_mean", "expand_bn_var"},
					Output:    []string{"expand_b_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)}},
				},
				{
					Name:   proto.String("expand_relu6"),
					OpType: proto.String("Clip"),
					Input:  []string{"expand_b_out", "clip_min", "clip_max"},
					Output: []string{"expand_act"},
				},
				{
					Name:      proto.String("dw_pad"),
					OpType:    proto.String("Pad"),
					Input:     []string{"expand_act", "dw_pads", "pad_zero"},
					Output:    []string{"dw_in"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("constant")}},
				},
				{
					Name:   proto.String("dw_conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"dw_in", "dw_w", "dw_b"},
					Output: []string{"dw_c"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{3, 3}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 0, 0, 0}},
						{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(midChannels)},
					},
				},
				{
					Name:      proto.String("dw_bn"),
					OpType:    proto.String("BatchNormalization"),
					Input:     []string{"dw_c", "dw_bn_scale", "dw_bn_bias", "dw_bn_mean", "dw_bn_var"},
					Output:    []string{"dw_b_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)}},
				},
				{
					Name:   proto.String("dw_relu6"),
					OpType: proto.String("Clip"),
					Input:  []string{"dw_b_out", "clip_min", "clip_max"},
					Output: []string{"dw_act"},
				},
				{
					Name:   proto.String("proj_conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"dw_act", "proj_w", "proj_b"},
					Output: []string{"proj_c"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 0, 0, 0}},
					},
				},
				{
					Name:      proto.String("proj_bn"),
					OpType:    proto.String("BatchNormalization"),
					Input:     []string{"proj_c", "proj_bn_scale", "proj_bn_bias", "proj_bn_mean", "proj_bn_var"},
					Output:    []string{"proj_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)}},
				},
				{
					Name:   proto.String("res_add"),
					OpType: proto.String("Add"),
					Input:  []string{"x", "proj_out"},
					Output: []string{"block_out"},
				},
				{
					Name:   proto.String("gap"),
					OpType: proto.String("GlobalAveragePool"),
					Input:  []string{"block_out"},
					Output: []string{"pooled"},
				},
				{
					Name:      proto.String("flat"),
					OpType:    proto.String("Flatten"),
					Input:     []string{"pooled"},
					Output:    []string{"flat_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
				{
					Name:   proto.String("classifier"),
					OpType: proto.String("Gemm"),
					Input:  []string{"flat_out", "cls_w", "cls_b"},
					Output: []string{"logits"},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func makeMiniLMEncoderInputs(tb testing.TB, batch, seqLen int64) (inputs map[string]*Tensor) {
	tb.Helper()
	const vocab int64 = 256
	total := int(batch * seqLen)
	tokenIDs := make([]int64, total)
	maskVals := make([]int64, total)
	for b := int64(0); b < batch; b++ {
		validLen := seqLen - (b%3 + 1)
		if validLen < 1 {
			validLen = 1
		}

		for s := int64(0); s < seqLen; s++ {
			idx := int(b*seqLen + s)
			if s < validLen {
				tokenIDs[idx] = (b*37 + s*13 + 5) % vocab
				maskVals[idx] = 1
			} else {
				tokenIDs[idx] = 0
				maskVals[idx] = 0
			}
		}
	}

	idsTensor, err := NewInt64([]int64{batch, seqLen}, tokenIDs)
	if err != nil {
		tb.Fatal(err)
	}

	maskTensor, err := NewInt64([]int64{batch, seqLen}, maskVals)
	if err != nil {
		tb.Fatal(err)
	}

	return map[string]*Tensor{
		"input_ids":      idsTensor,
		"attention_mask": maskTensor,
	}
}

func buildMiniLMEncoderGraph(tb testing.TB, seqLen int64) (data []byte) {
	tb.Helper()
	const (
		vocab     int64 = 256
		maxSeqLen int64 = 64
		hidden    int64 = 384
		heads     int64 = 6
		headDim   int64 = 64
		ffn       int64 = 1536
	)

	wire := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-production-models"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("minilm_l6_v2_encoder"),
			Input: []*onnxpb.ValueInfoProto{
				makeDynamic2DInt64ValueInfo("input_ids", "batch", seqLen),
				makeDynamic2DInt64ValueInfo("attention_mask", "batch", seqLen),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("embedding", "batch", hidden),
			},
			Initializer: []*onnxpb.TensorProto{
				// Embedding tables and LayerNorm
				makeFloatInitializer("tok_emb_table", []int64{vocab, hidden}, scaledDeterministicFloats(int(vocab*hidden), 2201, 0.5)),
				makeFloatInitializer("pos_emb_table", []int64{1, maxSeqLen, hidden}, scaledDeterministicFloats(int(maxSeqLen*hidden), 2202, 0.2)),
				makeFloatInitializer("emb_ln_scale", []int64{hidden}, positiveFloats(int(hidden), 2203)),
				makeFloatInitializer("emb_ln_bias", []int64{hidden}, scaledDeterministicFloats(int(hidden), 2204, 0.05)),

				// Constant-foldable scalars for attention scaling and additive mask
				makeFloatInitializer("const_one", nil, []float32{1}),
				makeFloatInitializer("const_head_dim", nil, []float32{float32(headDim)}),
				makeFloatInitializer("const_neg_one", nil, []float32{-1}),
				makeFloatInitializer("const_mask_scale", nil, []float32{1e4}),
				makeFloatInitializer("pool_eps", nil, []float32{1e-6}),

				// Shape / Slice / Unsqueeze / Expand constants
				makeInt64Initializer("slice_start_0", []int64{1}, []int64{0}),
				makeInt64Initializer("axis_1", []int64{1}, []int64{1}),
				makeInt64Initializer("axes_1_2", []int64{2}, []int64{1, 2}),
				makeInt64Initializer("axis_2", []int64{1}, []int64{2}),
				makeInt64Initializer("dim_one", []int64{1}, []int64{1}),
				makeInt64Initializer("qkv_head_shape", []int64{4}, []int64{0, 0, heads, headDim}),
				makeInt64Initializer("ctx_merge_shape", []int64{3}, []int64{0, 0, hidden}),

				// Multi-head attention weights (fused QKV + output projection + LN)
				makeFloatInitializer("w_qkv", []int64{hidden, 3 * hidden}, scaledDeterministicFloats(int(hidden*3*hidden), 2211, 0.08)),
				makeFloatInitializer("b_qkv", []int64{3 * hidden}, scaledDeterministicFloats(int(3*hidden), 2212, 0.02)),
				makeFloatInitializer("w_o", []int64{hidden, hidden}, scaledDeterministicFloats(int(hidden*hidden), 2213, 0.08)),
				makeFloatInitializer("b_o", []int64{hidden}, scaledDeterministicFloats(int(hidden), 2214, 0.02)),
				makeFloatInitializer("attn_ln_scale", []int64{hidden}, positiveFloats(int(hidden), 2215)),
				makeFloatInitializer("attn_ln_bias", []int64{hidden}, scaledDeterministicFloats(int(hidden), 2216, 0.05)),

				// FFN weights + LN
				makeFloatInitializer("w_ffn1", []int64{hidden, ffn}, scaledDeterministicFloats(int(hidden*ffn), 2221, 0.06)),
				makeFloatInitializer("b_ffn1", []int64{ffn}, scaledDeterministicFloats(int(ffn), 2222, 0.02)),
				makeFloatInitializer("w_ffn2", []int64{ffn, hidden}, scaledDeterministicFloats(int(ffn*hidden), 2223, 0.05)),
				makeFloatInitializer("b_ffn2", []int64{hidden}, scaledDeterministicFloats(int(hidden), 2224, 0.02)),
				makeFloatInitializer("ffn_ln_scale", []int64{hidden}, positiveFloats(int(hidden), 2225)),
				makeFloatInitializer("ffn_ln_bias", []int64{hidden}, scaledDeterministicFloats(int(hidden), 2226, 0.05)),
			},
			Node: []*onnxpb.NodeProto{
				// Constant-foldable attention constants (ONNX-08)
				{Name: proto.String("sqrt_hd"), OpType: proto.String("Sqrt"), Input: []string{"const_head_dim"}, Output: []string{"sqrt_head_dim"}},
				{Name: proto.String("inv_sqrt_hd"), OpType: proto.String("Div"), Input: []string{"const_one", "sqrt_head_dim"}, Output: []string{"attn_scale"}},
				{Name: proto.String("neg_mask_factor"), OpType: proto.String("Mul"), Input: []string{"const_neg_one", "const_mask_scale"}, Output: []string{"neg_large"}},

				// Token + position embeddings + LayerNorm
				{
					Name:      proto.String("tok_gather"),
					OpType:    proto.String("Gather"),
					Input:     []string{"tok_emb_table", "input_ids"},
					Output:    []string{"tok_emb"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
				{
					Name:   proto.String("seq_shape"),
					OpType: proto.String("Shape"),
					Input:  []string{"input_ids"},
					Output: []string{"seq_dim"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
					},
				},
				{
					Name:   proto.String("batch_shape"),
					OpType: proto.String("Shape"),
					Input:  []string{"input_ids"},
					Output: []string{"batch_dim"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
						{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("pos_slice"),
					OpType: proto.String("Slice"),
					Input:  []string{"pos_emb_table", "slice_start_0", "seq_dim", "axis_1"},
					Output: []string{"pos_emb"},
				},
				{Name: proto.String("emb_add"), OpType: proto.String("Add"), Input: []string{"tok_emb", "pos_emb"}, Output: []string{"emb_sum"}},
				{
					Name:   proto.String("emb_ln"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"emb_sum", "emb_ln_scale", "emb_ln_bias"},
					Output: []string{"h0"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},

				// Attention mask broadcast path: Cast + ConstantOfShape + Sub + Mul + Unsqueeze + Expand
				{
					Name:      proto.String("mask_cast"),
					OpType:    proto.String("Cast"),
					Input:     []string{"attention_mask"},
					Output:    []string{"mask_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
				{Name: proto.String("mask_shape"), OpType: proto.String("Shape"), Input: []string{"attention_mask"}, Output: []string{"bs_shape"}},
				{
					Name:   proto.String("ones_like_mask"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"bs_shape"},
					Output: []string{"ones_bs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("one_fill", []int64{1}, []float32{1})},
					},
				},
				{Name: proto.String("mask_inv"), OpType: proto.String("Sub"), Input: []string{"ones_bs", "mask_f32"}, Output: []string{"inv_mask"}},
				{Name: proto.String("mask_neg"), OpType: proto.String("Mul"), Input: []string{"inv_mask", "neg_large"}, Output: []string{"add_mask_2d"}},
				{Name: proto.String("mask_unsq"), OpType: proto.String("Unsqueeze"), Input: []string{"add_mask_2d", "axes_1_2"}, Output: []string{"add_mask_4d"}},
				{
					Name:      proto.String("mask_target_shape"),
					OpType:    proto.String("Concat"),
					Input:     []string{"batch_dim", "dim_one", "seq_dim", "seq_dim"},
					Output:    []string{"mask_4d_shape"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
				{Name: proto.String("mask_expand"), OpType: proto.String("Expand"), Input: []string{"add_mask_4d", "mask_4d_shape"}, Output: []string{"attn_bias"}},

				// Fused QKV projection -> Split -> Reshape -> Transpose
				{Name: proto.String("qkv_mm"), OpType: proto.String("MatMul"), Input: []string{"h0", "w_qkv"}, Output: []string{"qkv_proj"}},
				{Name: proto.String("qkv_add"), OpType: proto.String("Add"), Input: []string{"qkv_proj", "b_qkv"}, Output: []string{"qkv"}},
				{
					Name:   proto.String("qkv_split"),
					OpType: proto.String("Split"),
					Input:  []string{"qkv"},
					Output: []string{"q_raw", "k_raw", "v_raw"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)},
					},
				},
				{Name: proto.String("q_reshape"), OpType: proto.String("Reshape"), Input: []string{"q_raw", "qkv_head_shape"}, Output: []string{"q_4d"}},
				{Name: proto.String("k_reshape"), OpType: proto.String("Reshape"), Input: []string{"k_raw", "qkv_head_shape"}, Output: []string{"k_4d"}},
				{Name: proto.String("v_reshape"), OpType: proto.String("Reshape"), Input: []string{"v_raw", "qkv_head_shape"}, Output: []string{"v_4d"}},
				{
					Name:      proto.String("q_tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"q_4d"},
					Output:    []string{"q"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{
					Name:      proto.String("k_tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"k_4d"},
					Output:    []string{"k"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{
					Name:      proto.String("v_tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"v_4d"},
					Output:    []string{"v"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{
					Name:      proto.String("k_last_tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"k"},
					Output:    []string{"k_t"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 3, 2}}},
				},
				{Name: proto.String("scores_mm"), OpType: proto.String("MatMul"), Input: []string{"q", "k_t"}, Output: []string{"scores"}},
				{Name: proto.String("scores_scale"), OpType: proto.String("Mul"), Input: []string{"scores", "attn_scale"}, Output: []string{"scaled_scores"}},
				{Name: proto.String("scores_mask"), OpType: proto.String("Add"), Input: []string{"scaled_scores", "attn_bias"}, Output: []string{"masked_scores"}},
				{
					Name:      proto.String("scores_sm"),
					OpType:    proto.String("Softmax"),
					Input:     []string{"masked_scores"},
					Output:    []string{"probs"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
				},
				{Name: proto.String("ctx_mm"), OpType: proto.String("MatMul"), Input: []string{"probs", "v"}, Output: []string{"ctx"}},
				{
					Name:      proto.String("ctx_tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"ctx"},
					Output:    []string{"ctx_t"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{Name: proto.String("ctx_reshape"), OpType: proto.String("Reshape"), Input: []string{"ctx_t", "ctx_merge_shape"}, Output: []string{"ctx_3d"}},
				{Name: proto.String("out_mm"), OpType: proto.String("MatMul"), Input: []string{"ctx_3d", "w_o"}, Output: []string{"out_proj"}},
				{Name: proto.String("out_add"), OpType: proto.String("Add"), Input: []string{"out_proj", "b_o"}, Output: []string{"attn_out"}},
				{Name: proto.String("attn_res"), OpType: proto.String("Add"), Input: []string{"h0", "attn_out"}, Output: []string{"attn_sum"}},
				{
					Name:   proto.String("attn_ln"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"attn_sum", "attn_ln_scale", "attn_ln_bias"},
					Output: []string{"h1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},

				// FFN with exact Gelu + residual + LayerNorm
				{Name: proto.String("ffn1_mm"), OpType: proto.String("MatMul"), Input: []string{"h1", "w_ffn1"}, Output: []string{"ffn1_proj"}},
				{Name: proto.String("ffn1_add"), OpType: proto.String("Add"), Input: []string{"ffn1_proj", "b_ffn1"}, Output: []string{"ffn1_pre"}},
				{
					Name:      proto.String("ffn_gelu"),
					OpType:    proto.String("Gelu"),
					Input:     []string{"ffn1_pre"},
					Output:    []string{"ffn1_act"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("none")}},
				},
				{Name: proto.String("ffn2_mm"), OpType: proto.String("MatMul"), Input: []string{"ffn1_act", "w_ffn2"}, Output: []string{"ffn2_proj"}},
				{Name: proto.String("ffn2_add"), OpType: proto.String("Add"), Input: []string{"ffn2_proj", "b_ffn2"}, Output: []string{"ffn_out"}},
				{Name: proto.String("ffn_res"), OpType: proto.String("Add"), Input: []string{"h1", "ffn_out"}, Output: []string{"ffn_sum"}},
				{
					Name:   proto.String("ffn_ln"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"ffn_sum", "ffn_ln_scale", "ffn_ln_bias"},
					Output: []string{"h2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},

				// Masked mean pooling over sequence axis -> [B, 384]
				{Name: proto.String("mask_unsq_pool"), OpType: proto.String("Unsqueeze"), Input: []string{"mask_f32", "axis_2"}, Output: []string{"mask_3d"}},
				{Name: proto.String("pool_mul"), OpType: proto.String("Mul"), Input: []string{"h2", "mask_3d"}, Output: []string{"masked_h2"}},
				{
					Name:      proto.String("pool_mean_num"),
					OpType:    proto.String("ReduceMean"),
					Input:     []string{"masked_h2", "axis_1"},
					Output:    []string{"mean_num"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
				{
					Name:      proto.String("pool_mean_den"),
					OpType:    proto.String("ReduceMean"),
					Input:     []string{"mask_3d", "axis_1"},
					Output:    []string{"mean_den_raw"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
				{Name: proto.String("pool_den_clip"), OpType: proto.String("Clip"), Input: []string{"mean_den_raw", "pool_eps"}, Output: []string{"mean_den"}},
				{Name: proto.String("pool_div"), OpType: proto.String("Div"), Input: []string{"mean_num", "mean_den"}, Output: []string{"embedding"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func makeDynamic4DFloatValueInfo(name, batchParam string, c, h, w int64) (out *onnxpb.ValueInfoProto) {
	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(1),
					Shape: &onnxpb.TensorShapeProto{
						Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: batchParam}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: c}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: h}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: w}},
						},
					},
				},
			},
		},
	}
}

func makeDynamic2DInt64ValueInfo(name, batchParam string, dim1 int64) (out *onnxpb.ValueInfoProto) {
	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(7),
					Shape: &onnxpb.TensorShapeProto{
						Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: batchParam}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim1}},
						},
					},
				},
			},
		},
	}
}
