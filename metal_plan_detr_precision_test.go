package onnx

import (
	"archive/zip"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"sort"
	"testing"
	"time"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

func TestMetalPlanDETRPrecisionHelpers(t *testing.T) {
	t.Run("isDETRMarkerOp", func(t *testing.T) {
		for _, op := range []string{"GridSample", "TopK", "GatherElements", "Log"} {
			if !isDETRMarkerOp(op) {
				t.Fatalf("expected isDETRMarkerOp(%q) == true", op)
			}
		}

		for _, op := range []string{"MatMul", "Gemm", "Conv", "Add", "Softmax", "Relu"} {
			if isDETRMarkerOp(op) {
				t.Fatalf("expected isDETRMarkerOp(%q) == false", op)
			}
		}
	})

	t.Run("isDETRCoordAndDecodeTailOp", func(t *testing.T) {
		coordOps := []string{
			"Add", "Sub", "Mul", "Div", "Neg",
			"Sigmoid", "Log", "Exp", "Clip",
			"Concat", "Slice", "Split", "Reshape", "Transpose",
			"Unsqueeze", "Squeeze", "Identity", "Flatten",
			"Gather", "GatherElements", "Expand", "Tile", "Where",
		}
		for _, op := range coordOps {
			step := operators.Step{Operator: op}
			if !isDETRCoordOp(step) {
				t.Fatalf("expected isDETRCoordOp(%q) == true", op)
			}
			if !isDETRDecodeTailOp(step) {
				t.Fatalf("expected isDETRDecodeTailOp(%q) == true", op)
			}
		}

		if !isDETRCoordOp(operators.Step{Operator: "Cast", CastTo: Float32}) {
			t.Fatal("expected Cast(Float32) to be coord op")
		}
		if isDETRCoordOp(operators.Step{Operator: "Cast", CastTo: Int64}) {
			t.Fatal("expected Cast(Int64) not to be coord op")
		}

		for _, op := range []string{"ReduceMax", "ReduceMin", "ReduceMean", "Softmax"} {
			step := operators.Step{Operator: op}
			if isDETRCoordOp(step) {
				t.Fatalf("expected isDETRCoordOp(%q) == false", op)
			}
			if !isDETRDecodeTailOp(step) {
				t.Fatalf("expected isDETRDecodeTailOp(%q) == true", op)
			}
		}

		for _, op := range []string{"Conv", "MatMul", "Gemm", "Relu", "Gelu", "LayerNormalization"} {
			step := operators.Step{Operator: op}
			if isDETRCoordOp(step) || isDETRDecodeTailOp(step) {
				t.Fatalf("expected %q not to be coord or decode tail op", op)
			}
		}

		// Verify bridge eligibility for newly added precision ops.
		for _, op := range []string{"Log", "ReduceMax", "ReduceMin"} {
			if !isFloat32BridgeStep(operators.Step{Operator: op}, nil) {
				t.Fatalf("expected isFloat32BridgeStep(%q) == true", op)
			}
		}
	})

	t.Run("isDETRDecoderOp", func(t *testing.T) {
		decoderOps := []string{
			"MatMul", "Gemm",
			"Add", "Sub", "Mul", "Div", "Neg",
			"LayerNormalization", "Softmax",
			"Relu", "Gelu", "Silu", "Sigmoid", "Tanh", "LeakyRelu",
			"Sin", "Cos", "Exp", "Log", "Pow", "Sqrt", "Abs", "Erf", "Clip",
			"ReduceMax", "ReduceMin", "ReduceMean", "ReduceSum",
			"Concat", "Split", "Slice", "Reshape", "Transpose",
			"Unsqueeze", "Squeeze", "Identity", "Flatten",
			"Gather", "GatherElements", "Expand", "Tile", "Where",
			"GridSample", "TopK",
		}
		for _, op := range decoderOps {
			if !isDETRDecoderOp(operators.Step{Operator: op}) {
				t.Fatalf("expected isDETRDecoderOp(%q) == true", op)
			}
		}
		if !isDETRDecoderOp(operators.Step{Operator: "Cast", CastTo: Float32}) {
			t.Fatal("expected isDETRDecoderOp(Cast->Float32) == true")
		}
		if isDETRDecoderOp(operators.Step{Operator: "Cast", CastTo: Int64}) {
			t.Fatal("expected isDETRDecoderOp(Cast->Int64) == false")
		}
		for _, op := range []string{"Conv", "ConvTranspose", "BatchNormalization", "Shape", "Size", "Constant"} {
			if isDETRDecoderOp(operators.Step{Operator: op}) {
				t.Fatalf("expected isDETRDecoderOp(%q) == false", op)
			}
		}
	})

	t.Run("isSmallLinearHeadStep", func(t *testing.T) {
		smallW := graph.NewConstant("small_w", mustTensorF32(t, []int64{64, 16}, make([]float32, 64*16)))
		largeW := graph.NewConstant("large_w", mustTensorF32(t, []int64{512, 513}, make([]float32, 512*513)))
		emptyW := graph.NewConstant("empty_w", mustTensorF32(t, []int64{0, 4}, nil))

		constants := []*graph.Constant{nil, smallW, largeW, emptyW}
		p := &metalPlan{
			fusedMatMulStep: map[int]int{10: 9},
			fusedTransposeStep: map[int]fusedTransposeInfo{
				9: {matMulStepIndex: 10, inputIndex: 1, outputIndex: 0},
			},
		}

		if !p.isSmallLinearHeadStep(operators.Step{Index: 1, Operator: "MatMul", Inputs: []int{0, 1}}, constants) {
			t.Fatal("expected small MatMul head true")
		}
		if !p.isSmallLinearHeadStep(operators.Step{Index: 2, Operator: "Gemm", Inputs: []int{0, 1}}, constants) {
			t.Fatal("expected small Gemm head true")
		}
		if !p.isSmallLinearHeadStep(operators.Step{Index: 10, Operator: "MatMul", Inputs: []int{0, 0}}, constants) {
			t.Fatal("expected fused Transpose+MatMul small head true")
		}
		if p.isSmallLinearHeadStep(operators.Step{Index: 3, Operator: "MatMul", Inputs: []int{0, 2}}, constants) {
			t.Fatal("expected large MatMul weight false")
		}
		if p.isSmallLinearHeadStep(operators.Step{Index: 4, Operator: "MatMul", Inputs: []int{0, 0}}, constants) {
			t.Fatal("expected dynamic MatMul false")
		}
		if p.isSmallLinearHeadStep(operators.Step{Index: 5, Operator: "MatMul", Inputs: []int{0, 3}}, constants) {
			t.Fatal("expected empty constant weight false")
		}
		if p.isSmallLinearHeadStep(operators.Step{Index: 6, Operator: "Conv", Inputs: []int{0, 1}}, constants) {
			t.Fatal("expected Conv false")
		}
		if p.isSmallLinearHeadStep(operators.Step{Index: 7, Operator: "MatMul", Inputs: []int{0}}, constants) {
			t.Fatal("expected MatMul with <2 inputs false")
		}
	})

	t.Run("detrDataInputSlots", func(t *testing.T) {
		if got := detrDataInputSlots(operators.Step{Operator: "Slice", Inputs: []int{10, 11, 12}}); len(got) != 1 || got[0] != 10 {
			t.Fatalf("Slice data slots = %v, want [10]", got)
		}
		if got := detrDataInputSlots(operators.Step{Operator: "GatherElements", Inputs: nil}); got != nil {
			t.Fatalf("empty GatherElements slots = %v, want nil", got)
		}
		if got := detrDataInputSlots(operators.Step{Operator: "Where", Inputs: []int{1, 2, 3}}); len(got) != 2 || got[0] != 2 || got[1] != 3 {
			t.Fatalf("Where data slots = %v, want [2 3]", got)
		}
		if got := detrDataInputSlots(operators.Step{Operator: "Where", Inputs: []int{1, 2}}); got != nil {
			t.Fatalf("short Where slots = %v, want nil", got)
		}
		if got := detrDataInputSlots(operators.Step{Operator: "Add", Inputs: []int{4, 5}}); len(got) != 2 || got[0] != 4 || got[1] != 5 {
			t.Fatalf("Add data slots = %v, want [4 5]", got)
		}
	})
}

func TestMetalPlanDETRPrecisionBridgesFP16(t *testing.T) {
	// Synthetic fine-grained DETR graph:
	// - Backbone Conv (step 0) + Relu (step 1) + large trunk MatMul (step 2) -> stays FP16
	// - Proposal score head: small MatMul (step 3) -> Add (step 4) -> ReduceMax (step 5) -> TopK (step 6) -> FP32
	// - GatherElements (step 7) -> Slice (step 8) -> ref box coord chain -> FP32
	// - Inverse-sigmoid Log: Clip (step 9) -> Sub (step 10) -> Div (step 11) -> Log (step 12) -> FP32
	// - GridSample grid chain: fused Transpose (step 13) + sampling_offsets MatMul (step 14) -> Add (step 15)
	//   -> Mul (step 16) -> Add with ref (step 17) -> Where (step 18) -> Reshape (step 19) -> GridSample (step 20)
	//   Note: GridSample.in[0] is backbone Conv output (v2), which MUST keep step 0 in FP16!
	// - Terminal pred_logits head: small MatMul (step 21) -> Add (step 22) -> output pred_logits -> FP32
	// - Terminal pred_boxes head: small Gemm (step 23) -> Add with Log output (step 24) -> Sigmoid (step 25) -> output pred_boxes -> FP32
	convW := graph.NewConstant("conv_w", mustTensorF32(t, []int64{16, 16, 1, 1}, make([]float32, 256)))
	trunkW := graph.NewConstant("trunk_w", mustTensorF32(t, []int64{512, 513}, make([]float32, 512*513)))
	scoreW := graph.NewConstant("score_w", mustTensorF32(t, []int64{64, 16}, make([]float32, 64*16)))
	scoreB := graph.NewConstant("score_b", mustTensorF32(t, []int64{16}, make([]float32, 16)))
	offsetW := graph.NewConstant("offset_w", mustTensorF32(t, []int64{32, 64}, make([]float32, 32*64)))
	offsetB := graph.NewConstant("offset_b", mustTensorF32(t, []int64{32}, make([]float32, 32)))
	oneConst := graph.NewConstant("one", mustTensorF32(t, nil, []float32{1.0}))
	scaleConst := graph.NewConstant("scale", mustTensorF32(t, nil, []float32{0.5}))
	logitsW := graph.NewConstant("logits_w", mustTensorF32(t, []int64{64, 20}, make([]float32, 64*20)))
	logitsB := graph.NewConstant("logits_b", mustTensorF32(t, []int64{20}, make([]float32, 20)))
	boxesW := graph.NewConstant("boxes_w", mustTensorF32(t, []int64{64, 4}, make([]float32, 64*4)))
	boxesB := graph.NewConstant("boxes_b", mustTensorF32(t, []int64{4}, make([]float32, 4)))

	values := make([]operators.Value, 42)
	constants := make([]*graph.Constant, 42)
	constants[1] = convW
	constants[4] = trunkW
	constants[6] = scoreW
	constants[8] = scoreB
	constants[15] = oneConst
	constants[20] = offsetW
	constants[23] = offsetB
	constants[25] = scaleConst
	constants[32] = logitsW
	constants[34] = logitsB
	constants[36] = boxesW
	constants[37] = boxesB

	constFP16Eligible := make([]bool, 42)
	for _, cIdx := range []int{1, 4, 6, 8, 15, 20, 23, 25, 32, 34, 36, 37} {
		constFP16Eligible[cIdx] = true
	}

	steps := []operators.Step{
		{Index: 0, Operator: "Conv", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Index: 1, Operator: "Relu", Inputs: []int{2}, Outputs: []int{3}},
		{Index: 2, Operator: "MatMul", Inputs: []int{3, 4}, Outputs: []int{5}},
		{Index: 3, Operator: "MatMul", Inputs: []int{5, 6}, Outputs: []int{7}},
		{Index: 4, Operator: "Add", Inputs: []int{7, 8}, Outputs: []int{9}},
		{Index: 5, Operator: "ReduceMax", Inputs: []int{9}, Outputs: []int{10}},
		{Index: 6, Operator: "TopK", Inputs: []int{10, 11}, Outputs: []int{12, 13}},
		{Index: 7, Operator: "GatherElements", Inputs: []int{5, 13}, Outputs: []int{14}},
		{Index: 8, Operator: "Slice", Inputs: []int{14, 40}, Outputs: []int{16}},
		{Index: 9, Operator: "Clip", Inputs: []int{16}, Outputs: []int{17}},
		{Index: 10, Operator: "Sub", Inputs: []int{15, 17}, Outputs: []int{18}},
		{Index: 11, Operator: "Div", Inputs: []int{17, 18}, Outputs: []int{19}},
		{Index: 12, Operator: "Log", Inputs: []int{19}, Outputs: []int{29}},
		{Index: 13, Operator: "Transpose", Inputs: []int{20}, Outputs: []int{21}},
		{Index: 14, Operator: "MatMul", Inputs: []int{5, 21}, Outputs: []int{22}},
		{Index: 15, Operator: "Add", Inputs: []int{22, 23}, Outputs: []int{24}},
		{Index: 16, Operator: "Mul", Inputs: []int{24, 25}, Outputs: []int{26}},
		{Index: 17, Operator: "Add", Inputs: []int{26, 16}, Outputs: []int{27}},
		{Index: 18, Operator: "Where", Inputs: []int{41, 27, 16}, Outputs: []int{28}},
		{Index: 19, Operator: "Reshape", Inputs: []int{28, 40}, Outputs: []int{30}},
		{Index: 20, Operator: "GridSample", Inputs: []int{2, 30}, Outputs: []int{31}},
		{Index: 21, Operator: "MatMul", Inputs: []int{5, 32}, Outputs: []int{33}},
		{Index: 22, Operator: "Add", Inputs: []int{33, 34}, Outputs: []int{35}},
		{Index: 23, Operator: "Gemm", Inputs: []int{5, 36, 37}, Outputs: []int{38}},
		{Index: 24, Operator: "Add", Inputs: []int{38, 29}, Outputs: []int{39}},
		{Index: 25, Operator: "Sigmoid", Inputs: []int{39}, Outputs: []int{40}},
	}

	p := &metalPlan{
		options:         ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
		fusedMatMulStep: map[int]int{14: 13},
		fusedTransposeStep: map[int]fusedTransposeInfo{
			13: {matMulStepIndex: 14, inputIndex: 20, outputIndex: 21},
		},
	}
	outputNames := map[string]int{"pred_logits": 35, "pred_boxes": 40}

	needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, outputNames, constFP16Eligible)

	// Heavy backbone Conv, Relu, large trunk MatMul, and skipped fused Transpose MUST stay FP16.
	for _, fp16Step := range []int{0, 1, 2, 13} {
		if stepNeeds[fp16Step] {
			t.Fatalf("expected backbone/fused step %d to stay FP16, got stepNeeds[%d]=true", fp16Step, fp16Step)
		}
	}

	// Precision-critical ops, grid chain, TopK score head, inverse-sigmoid Log chain,
	// and terminal pred_logits / pred_boxes decode heads MUST be FP32.
	for _, f32Step := range []int{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25} {
		if !stepNeeds[f32Step] {
			t.Fatalf("expected DETR precision step %d (%s) in FP32, got stepNeeds[%d]=false",
				f32Step, steps[f32Step].Operator, f32Step)
		}
	}

	// Critical head & sampling-offset weights MUST be protected from FP16 quantization,
	// while backbone Conv and large trunk weights stay FP16-eligible.
	for _, wIdx := range []int{6, 8, 20, 23, 32, 34, 36, 37} {
		if !needs[wIdx] {
			t.Fatalf("expected critical head/coord weight v%d to require Float32", wIdx)
		}
	}
	if needs[1] || needs[4] {
		t.Fatalf("expected backbone weights v1=%v v4=%v to stay FP16-eligible", needs[1], needs[4])
	}

	usedGeneral := make([]bool, len(constants))
	for _, cIdx := range []int{1, 4, 6, 20, 32, 36} {
		usedGeneral[cIdx] = true
	}
	afterEligible := computeConstFP16Eligible(constants, usedGeneral, needs)
	if !afterEligible[1] || !afterEligible[4] {
		t.Fatalf("expected backbone weights FP16-eligible, got v1=%v v4=%v", afterEligible[1], afterEligible[4])
	}
	for _, wIdx := range []int{6, 20, 32, 36} {
		if afterEligible[wIdx] {
			t.Fatalf("expected protected head weight v%d NOT FP16-eligible", wIdx)
		}
	}

	// Verify runtime stepActivationDType honors stepNeedsFloat32.
	p.stepNeedsFloat32 = stepNeeds
	m := newMetalEvaluation(context.Background(), p, newMetalCache(nil), len(values))
	for _, f32Step := range []int{6, 7, 12, 20, 21, 23} {
		if got := m.stepActivationDType(f32Step); got != gpu.Float32 {
			t.Fatalf("stepActivationDType(%d) = %v, want Float32", f32Step, got)
		}
	}
	for _, fp16Step := range []int{0, 2} {
		if got := m.stepActivationDType(fp16Step); got != gpu.Float16 {
			t.Fatalf("stepActivationDType(%d) = %v, want Float16", fp16Step, got)
		}
	}

	// Verify W16A32 weight-protection path marks the exact same head/offset weights.
	w16Needs := make([]bool, len(values))
	p.markDETRWeightNeedsFloat32(values, steps, constants, outputNames, w16Needs)
	for _, wIdx := range []int{6, 8, 20, 23, 32, 34, 36, 37} {
		if !w16Needs[wIdx] {
			t.Fatalf("W16A32: expected critical head/coord weight v%d to require Float32", wIdx)
		}
	}
	if w16Needs[1] || w16Needs[4] {
		t.Fatalf("W16A32: expected backbone weights v1=%v v4=%v to stay FP16", w16Needs[1], w16Needs[4])
	}
}

func TestMetalPlanDETRNonDETRAndEdgeCases(t *testing.T) {
	t.Run("NonDETRClassifierAndWhisperMaskUntouched", func(t *testing.T) {
		// Standard ViT/ConvNeXt/Whisper-like graph with extreme -MaxFloat32 attention mask
		// and a terminal linear head, but NO GridSample/TopK/GatherElements/Log.
		headW := graph.NewConstant("head_w", mustTensorF32(t, []int64{64, 16}, make([]float32, 64*16)))
		headB := graph.NewConstant("head_b", mustTensorF32(t, []int64{16}, make([]float32, 16)))
		extremeConst := graph.NewConstant("mask", mustTensorF32(t, []int64{1}, []float32{-math.MaxFloat32}))

		values := make([]operators.Value, 10)
		constants := make([]*graph.Constant, 10)
		constants[1] = extremeConst
		constants[6] = headW
		constants[8] = headB
		constFP16Eligible := make([]bool, 10)
		constFP16Eligible[6] = true
		constFP16Eligible[8] = true

		steps := []operators.Step{
			{Index: 0, Operator: "ConstantOfShape", FillType: Float32, FillFloat32: -math.MaxFloat32, Inputs: []int{0}, Outputs: []int{2}},
			{Index: 1, Operator: "Mul", Inputs: []int{2, 3}, Outputs: []int{4}},
			{Index: 2, Operator: "Add", Inputs: []int{4, 1}, Outputs: []int{5}},
			{Index: 3, Operator: "MatMul", Inputs: []int{3, 6}, Outputs: []int{7}},
			{Index: 4, Operator: "Add", Inputs: []int{7, 8}, Outputs: []int{9}},
		}

		p := &metalPlan{}
		needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, map[string]int{"logits": 9}, constFP16Eligible)

		// Extreme mask steps remain FP32; terminal MatMul + Add remain FP16.
		if !stepNeeds[1] || !stepNeeds[2] {
			t.Fatalf("expected extreme mask steps 1,2 in FP32, got %v", stepNeeds)
		}
		if stepNeeds[3] || stepNeeds[4] {
			t.Fatalf("expected non-DETR head steps 3,4 to remain FP16, got %v", stepNeeds)
		}
		if needs[6] || needs[8] {
			t.Fatalf("expected non-DETR head weights to remain FP16, got needs[6]=%v needs[8]=%v", needs[6], needs[8])
		}
	})

	t.Run("EmptyInputsAndDepthCapAndFusedTransposeSkip", func(t *testing.T) {
		p := &metalPlan{
			fusedTransposeStep: map[int]fusedTransposeInfo{
				1: {matMulStepIndex: 99, inputIndex: 0, outputIndex: 1},
			},
		}
		called := 0
		mark := func(step operators.Step) { called++ }

		p.markDETRPrecisionBridges(nil, nil, nil, nil, mark)
		p.walkDETRChainFloat32(nil, nil, nil, nil, 4, isDETRCoordOp, true, mark)
		p.walkDETRForwardDecoderFloat32(0, nil, nil, mark)
		if called != 0 {
			t.Fatalf("expected zero marks on empty inputs, got %d", called)
		}

		// Marker present, empty outputNames, fused transpose on GridSample grid,
		// unproduced root, and depth cap hit on a 4-hop Add chain with maxDepth=1.
		values := make([]operators.Value, 8)
		constants := make([]*graph.Constant, 8)
		steps := []operators.Step{
			{Index: 0, Operator: "Add", Inputs: []int{0, 0}, Outputs: []int{2}},
			{Index: 1, Operator: "Transpose", Inputs: []int{0}, Outputs: []int{1}},
			{Index: 2, Operator: "Add", Inputs: []int{2, 0}, Outputs: []int{3}},
			{Index: 3, Operator: "Add", Inputs: []int{3, 0}, Outputs: []int{4}},
			{Index: 4, Operator: "GridSample", Inputs: []int{0, 1}, Outputs: []int{5}},
			{Index: 5, Operator: "Log", Inputs: []int{4}, Outputs: []int{6}},
		}
		p.markDETRPrecisionBridges(values, steps, constants, nil, mark)
		if called == 0 {
			t.Fatal("expected Log input chain to be marked even with nil outputNames")
		}

		// Direct depth-cap and unproduced-root check on walkDETRChainFloat32.
		producer := []int{-1, 1, 0, 2, 3, 4, 5, -1}
		marked := make(map[int]bool)
		p.walkDETRChainFloat32(producer, steps, constants, []int{4, 7}, 1, isDETRCoordOp, false, func(step operators.Step) {
			marked[step.Index] = true
		})
		if !marked[3] || !marked[2] || marked[0] {
			t.Fatalf("expected depth=1 walk from v4 to mark steps 3 and 2 only, got %v", marked)
		}
	})
}

func readNpyFloat32FromZip(t *testing.T, zr *zip.ReadCloser, name string) []float32 {
	t.Helper()
	for _, f := range zr.File {
		if f.Name != name {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			t.Fatalf("open %s: %v", name, err)
		}
		defer closeForTest(t, rc)
		raw, err := io.ReadAll(rc)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		if len(raw) < 10 || string(raw[:6]) != "\x93NUMPY" {
			t.Fatalf("invalid npy %s", name)
		}
		var dataOff int
		if raw[6] == 1 {
			dataOff = 10 + int(binary.LittleEndian.Uint16(raw[8:10]))
		} else {
			dataOff = 12 + int(binary.LittleEndian.Uint32(raw[8:12]))
		}
		payload := raw[dataOff:]
		out := make([]float32, len(payload)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(payload[i*4 : i*4+4]))
		}
		return out
	}
	t.Fatalf("entry %s not found in npz", name)
	return nil
}

func TestMetalPlanDETRBenchmarkParity(t *testing.T) {
	modelPath := ".benchmarks/gauntlet6/rf-detr-medium.onnx"
	goldenPath := ".benchmarks/gauntlet6/rf-detr-medium_golden.npz"
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("benchmark model not present: %v", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden npz not present: %v", err)
	}

	zr, err := zip.OpenReader(goldenPath)
	if err != nil {
		t.Fatalf("open golden npz: %v", err)
	}
	defer closeForTest(t, zr)

	inData := readNpyFloat32FromZip(t, zr, "input_input.npy")
	inTensor, err := NewFloat32([]int64{1, 3, 576, 576}, inData)
	if err != nil {
		t.Fatalf("input tensor: %v", err)
	}
	inputs := map[string]*Tensor{"input": inTensor}
	ctx := context.Background()

	runMode := func(name string, wp WeightPrecision, ap ActivationPrecision) (map[string][]float32, SessionGPUStats, time.Duration, int, int, int) {
		opts := Options{}.WithLargeModelLimits()
		opts.Execution = ExecutionOptions{Device: DeviceMetal, WeightPrecision: wp, ActivationPrecision: ap}
		m, err := LoadFile(ctx, modelPath, opts)
		if errors.Is(err, ErrUnavailable) {
			t.Skipf("Metal unavailable: %v", err)
		}
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		defer func() { _ = m.Close() }()

		totalSteps := len(m.plan.steps)
		fp32Steps := 0
		fp32Weights := 0
		if m.plan.metal != nil {
			fp32Steps = len(m.plan.metal.stepNeedsFloat32)
			fp32Weights = m.plan.metal.stats.WeightTensors - m.plan.metal.stats.ReducedPrecisionTensors
		}

		sess, err := m.NewSession()
		if err != nil {
			t.Fatalf("session %s: %v", name, err)
		}
		defer func() { _ = sess.Close() }()

		out, err := sess.Run(ctx, inputs, RunOptions{})
		if err != nil {
			t.Fatalf("warmup %s: %v", name, err)
		}
		stats, err := sess.GPUStats()
		if err != nil {
			t.Fatalf("stats %s: %v", name, err)
		}

		times := make([]time.Duration, 5)
		for i := range times {
			t0 := time.Now()
			out, err = sess.Run(ctx, inputs, RunOptions{})
			if err != nil {
				t.Fatalf("run %s: %v", name, err)
			}
			times[i] = time.Since(t0)
		}
		sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })

		res := make(map[string][]float32, len(out))
		for _, nt := range out {
			vals, err := nt.Tensor.Float32Values()
			if err != nil {
				t.Fatalf("vals %s %s: %v", name, nt.Name, err)
			}
			cp := make([]float32, len(vals))
			copy(cp, vals)
			res[nt.Name] = cp
		}
		return res, stats, times[len(times)/2], totalSteps, fp32Steps, fp32Weights
	}

	diffStats := func(a, b []float32) (maxAbs, meanAbs float64, nans int) {
		for i := range a {
			if math.IsNaN(float64(b[i])) || math.IsInf(float64(b[i]), 0) {
				nans++
				continue
			}
			d := math.Abs(float64(a[i] - b[i]))
			if d > maxAbs {
				maxAbs = d
			}
			meanAbs += d
		}
		meanAbs /= float64(len(a))
		return
	}

	refOut, refStats, refMed, totalSteps, _, _ := runMode("FP32", WeightFloat32, ActivationFloat32)
	if refStats.ScopeSubmits != 1 || refStats.HostFallbackOps != 0 {
		t.Fatalf("FP32 stats = %+v, want ScopeSubmits=1 HostFallbackOps=0", refStats)
	}
	t.Logf("FP32:   med=%v ScopeSubmits=%d DeviceOps=%d totalSteps=%d", refMed, refStats.ScopeSubmits, refStats.DeviceOps, totalSteps)

	for _, tc := range []struct {
		name string
		wp   WeightPrecision
		ap   ActivationPrecision
	}{
		{"W16A32", WeightFloat16, ActivationFloat32},
		{"FP16", WeightFloat16, ActivationFloat16},
	} {
		gotOut, stats, med, total, fp32Steps, fp32Weights := runMode(tc.name, tc.wp, tc.ap)
		if stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
			t.Fatalf("%s stats = %+v, want ScopeSubmits=1 HostFallbackOps=0", tc.name, stats)
		}

		bMax, bMean, bNan := diffStats(refOut["pred_boxes"], gotOut["pred_boxes"])
		lMax, lMean, lNan := diffStats(refOut["pred_logits"], gotOut["pred_logits"])
		if bNan != 0 || lNan != 0 {
			t.Fatalf("%s produced NaN/Inf: boxes=%d logits=%d", tc.name, bNan, lNan)
		}

		if tc.ap == ActivationFloat16 {
			if fp32Steps == 0 || fp32Steps >= total/2 {
				t.Fatalf("FP16 fp32Steps=%d out of %d, want selective precision bridge (<50%% of steps)", fp32Steps, total)
			}
			if fp32Weights == 0 {
				t.Fatal("FP16 expected protected decoder/head weights in FP32, got 0")
			}
		}

		t.Logf("%s vs FP32: med=%v ScopeSubmits=%d fp32Steps=%d/%d fp32Weights=%d | pred_boxes max=%.6f mean=%.6f nan=%d | pred_logits max=%.6f mean=%.6f nan=%d",
			tc.name, med, stats.ScopeSubmits, fp32Steps, total, fp32Weights, bMax, bMean, bNan, lMax, lMean, lNan)
	}
}

func TestMetalPlanDETRPostTopKDecoderFP32(t *testing.T) {
	// Synthetic two-stage DETR graph:
	// Pre-TopK ViT backbone + encoder (must stay FP16):
	//   step 0: Conv (backbone patch embed, w=v1) -> v2
	//   step 1: LayerNormalization (encoder LN, scale=v3, bias=v4) -> v5
	//   step 2: MatMul (encoder large proj, w=v6) -> v7
	//   step 3: Gelu -> v8
	//   step 4: Softmax -> v9 (encoder memory)
	//   step 5: MatMul (encoder memory value_proj for GridSample X, w=v10) -> v11
	//   step 6: Reshape -> v12 (GridSample X input; stays FP16)
	// Proposal score head + TopK:
	//   step 7: MatMul (small score head, w=v13) -> v14
	//   step 8: ReduceMax -> v15
	//   step 9: TopK (in=[v15, v16]) -> v17 (vals), v18 (indices)
	// Post-TopK Transformer Decoder (all steps & weights retained in FP32):
	//   step 10: Cast(Int64) on TopK indices v18 -> v19 (traversed, not marked FP32)
	//   step 11: GatherElements (encoder memory v9, indices v19) -> v20
	//   step 12: Mul (v20 * posScale v21) -> v22
	//   step 13: Sin (v22) -> v23
	//   step 14: Cos (v22) -> v24
	//   step 15: Concat (v23, v24) -> v25
	//   step 16: Add (v20, v25) -> v26
	//   step 17: LayerNormalization (v26, decLNScale=v27, decLNBias=v28) -> v29
	//   step 18: MatMul (self_attn QKV, large weight v30 > 512*512) -> v31
	//   step 19: Transpose (fused into step 20, input=v32) -> v33 (skipped, not marked)
	//   step 20: MatMul (self_attn out, v31 x v33, fused weight v32) -> v34
	//   step 21: Transpose (fused dynamic K^T into step 22, input=v34) -> v54 (skipped, traversed)
	//   step 22: MatMul (self_attn Q @ K^T, v34 x v54) -> v55
	//   step 23: Softmax (v55) -> v35
	//   step 24: GridSample (X=v12 from encoder value_proj, grid=v35) -> v36
	//   step 25: MatMul (decoder MLP fc1, large weight v37 > 512*512) -> v38
	//   step 26: Relu (v38) -> v39
	//   step 27: MatMul (decoder MLP fc2, weight v40) -> v41
	//   step 28: Add (v36, v41) -> v42
	//   step 29: Gemm (pred_logits head, w=v43, b=v44) -> v45
	//   step 30: Gemm (pred_boxes refine head, w=v46, b=v47) -> v48
	//   step 31: Sigmoid (v48) -> v49
	// Non-decoder ops consuming post-TopK tensor (must NOT be marked FP32):
	//   step 32: Shape (v42) -> v50
	//   step 33: Conv (v42, convW=v51) -> v52
	largeWeight := func(name string) *graph.Constant {
		return graph.NewConstant(name, mustTensorF32(t, []int64{512, 513}, make([]float32, 512*513)))
	}
	smallWeight := func(name string, rows, cols int64) *graph.Constant {
		return graph.NewConstant(name, mustTensorF32(t, []int64{rows, cols}, make([]float32, rows*cols)))
	}
	vecConst := func(name string, n int64) *graph.Constant {
		return graph.NewConstant(name, mustTensorF32(t, []int64{n}, make([]float32, n)))
	}

	const numValues = 56
	values := make([]operators.Value, numValues)
	constants := make([]*graph.Constant, numValues)
	constants[1] = graph.NewConstant("patch_conv_w", mustTensorF32(t, []int64{16, 16, 1, 1}, make([]float32, 256)))
	constants[3] = vecConst("enc_ln_scale", 64)
	constants[4] = vecConst("enc_ln_bias", 64)
	constants[6] = largeWeight("enc_proj_w")
	constants[10] = largeWeight("enc_vproj_w")
	constants[13] = smallWeight("score_w", 64, 16)
	constants[21] = vecConst("pos_scale", 64)
	constants[27] = vecConst("dec_ln_scale", 64)
	constants[28] = vecConst("dec_ln_bias", 64)
	constants[30] = largeWeight("dec_self_attn_w")
	constants[32] = largeWeight("dec_self_attn_out_w")
	constants[37] = largeWeight("dec_mlp_fc1_w")
	constants[40] = smallWeight("dec_mlp_fc2_w", 64, 64)
	constants[43] = smallWeight("logits_w", 64, 20)
	constants[44] = vecConst("logits_b", 20)
	constants[46] = smallWeight("boxes_w", 64, 4)
	constants[47] = vecConst("boxes_b", 4)
	constants[51] = graph.NewConstant("trailing_conv_w", mustTensorF32(t, []int64{8, 8, 1, 1}, make([]float32, 64)))

	constFP16Eligible := make([]bool, numValues)
	for i, c := range constants {
		if c != nil {
			constFP16Eligible[i] = true
		}
	}

	steps := []operators.Step{
		{Index: 0, Operator: "Conv", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Index: 1, Operator: "LayerNormalization", Inputs: []int{2, 3, 4}, Outputs: []int{5}},
		{Index: 2, Operator: "MatMul", Inputs: []int{5, 6}, Outputs: []int{7}},
		{Index: 3, Operator: "Gelu", Inputs: []int{7}, Outputs: []int{8}},
		{Index: 4, Operator: "Softmax", Inputs: []int{8}, Outputs: []int{9}},
		{Index: 5, Operator: "MatMul", Inputs: []int{9, 10}, Outputs: []int{11}},
		{Index: 6, Operator: "Reshape", Inputs: []int{11, 53}, Outputs: []int{12}},
		{Index: 7, Operator: "MatMul", Inputs: []int{9, 13}, Outputs: []int{14}},
		{Index: 8, Operator: "ReduceMax", Inputs: []int{14}, Outputs: []int{15}},
		{Index: 9, Operator: "TopK", Inputs: []int{15, 16}, Outputs: []int{17, 18}},
		{Index: 10, Operator: "Cast", CastTo: Int64, Inputs: []int{18}, Outputs: []int{19}},
		{Index: 11, Operator: "GatherElements", Inputs: []int{9, 19}, Outputs: []int{20}},
		{Index: 12, Operator: "Mul", Inputs: []int{20, 21}, Outputs: []int{22}},
		{Index: 13, Operator: "Sin", Inputs: []int{22}, Outputs: []int{23}},
		{Index: 14, Operator: "Cos", Inputs: []int{22}, Outputs: []int{24}},
		{Index: 15, Operator: "Concat", Inputs: []int{23, 24}, Outputs: []int{25}},
		{Index: 16, Operator: "Add", Inputs: []int{20, 25}, Outputs: []int{26}},
		{Index: 17, Operator: "LayerNormalization", Inputs: []int{26, 27, 28}, Outputs: []int{29}},
		{Index: 18, Operator: "MatMul", Inputs: []int{29, 30}, Outputs: []int{31}},
		{Index: 19, Operator: "Transpose", Inputs: []int{32}, Outputs: []int{33}},
		{Index: 20, Operator: "MatMul", Inputs: []int{31, 33}, Outputs: []int{34}},
		{Index: 21, Operator: "Transpose", Inputs: []int{34}, Outputs: []int{54}},
		{Index: 22, Operator: "MatMul", Inputs: []int{34, 54}, Outputs: []int{55}},
		{Index: 23, Operator: "Softmax", Inputs: []int{55}, Outputs: []int{35}},
		{Index: 24, Operator: "GridSample", Inputs: []int{12, 35}, Outputs: []int{36}},
		{Index: 25, Operator: "MatMul", Inputs: []int{36, 37}, Outputs: []int{38}},
		{Index: 26, Operator: "Relu", Inputs: []int{38}, Outputs: []int{39}},
		{Index: 27, Operator: "MatMul", Inputs: []int{39, 40}, Outputs: []int{41}},
		{Index: 28, Operator: "Add", Inputs: []int{36, 41}, Outputs: []int{42}},
		{Index: 29, Operator: "Gemm", Inputs: []int{42, 43, 44}, Outputs: []int{45}},
		{Index: 30, Operator: "Gemm", Inputs: []int{42, 46, 47}, Outputs: []int{48}},
		{Index: 31, Operator: "Sigmoid", Inputs: []int{48}, Outputs: []int{49}},
		{Index: 32, Operator: "Shape", Inputs: []int{42}, Outputs: []int{50}},
		{Index: 33, Operator: "Conv", Inputs: []int{42, 51}, Outputs: []int{52}},
	}

	p := &metalPlan{
		options:         ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
		fusedMatMulStep: map[int]int{20: 19, 22: 21},
		fusedTransposeStep: map[int]fusedTransposeInfo{
			19: {matMulStepIndex: 20, inputIndex: 32, outputIndex: 33},
			21: {matMulStepIndex: 22, inputIndex: 34, outputIndex: 54},
		},
	}
	outputNames := map[string]int{"pred_logits": 45, "pred_boxes": 49}

	needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, outputNames, constFP16Eligible)

	// Pre-TopK ViT backbone/encoder/value_proj + skipped fused Transposes + Cast(Int64) + Shape + Conv MUST stay FP16.
	for _, fp16Step := range []int{0, 1, 2, 3, 4, 5, 6, 10, 19, 21, 32, 33} {
		if stepNeeds[fp16Step] {
			t.Fatalf("expected step %d (%s) to stay FP16, got stepNeeds[%d]=true", fp16Step, steps[fp16Step].Operator, fp16Step)
		}
	}

	// Proposal head, TopK, and the entire post-TopK decoder MUST be retained in FP32.
	for _, f32Step := range []int{7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31} {
		if !stepNeeds[f32Step] {
			t.Fatalf("expected post-TopK decoder/proposal step %d (%s) in FP32, got false", f32Step, steps[f32Step].Operator)
		}
	}

	// All pre-TopK backbone/encoder/value_proj/Conv weights MUST stay FP16-eligible.
	for _, wIdx := range []int{1, 3, 4, 6, 10, 51} {
		if needs[wIdx] {
			t.Fatalf("expected pre-TopK/Conv weight v%d to stay FP16-eligible, got needs[%d]=true", wIdx, wIdx)
		}
	}

	// All post-TopK decoder weights (including large self_attn/MLP weights, LayerNorm, fused Transpose weight, output heads)
	// and proposal score weight MUST be retained in FP32.
	for _, wIdx := range []int{13, 21, 27, 28, 30, 32, 37, 40, 43, 44, 46, 47} {
		if !needs[wIdx] {
			t.Fatalf("expected post-TopK decoder weight v%d to require Float32, got false", wIdx)
		}
	}

	// Verify W16A32 weight-protection path protects post-TopK decoder weights and all DETR LayerNorm weights.
	w16Needs := make([]bool, numValues)
	p.markDETRWeightNeedsFloat32(values, steps, constants, outputNames, w16Needs)
	for _, wIdx := range []int{1, 6, 10, 51} {
		if w16Needs[wIdx] {
			t.Fatalf("W16A32: expected pre-TopK/Conv weight v%d to stay FP16, got true", wIdx)
		}
	}
	for _, wIdx := range []int{3, 4, 13, 21, 27, 28, 30, 32, 37, 40, 43, 44, 46, 47} {
		if !w16Needs[wIdx] {
			t.Fatalf("W16A32: expected DETR LayerNorm/post-TopK decoder weight v%d to require Float32, got false", wIdx)
		}
	}

	// Non-DETR graph with TopK but NO GridSample must NOT trigger post-TopK forward decoder marking.
	nonDETRSteps := []operators.Step{
		{Index: 0, Operator: "TopK", Inputs: []int{0, 1}, Outputs: []int{2, 3}},
		{Index: 1, Operator: "MatMul", Inputs: []int{2, 4}, Outputs: []int{5}},
		{Index: 2, Operator: "LayerNormalization", Inputs: []int{5, 6, 7}, Outputs: []int{8}},
	}
	nonDETRVals := make([]operators.Value, 9)
	nonDETRConsts := make([]*graph.Constant, 9)
	nonDETRConsts[4] = largeWeight("moe_w")
	nonDETRConsts[6] = vecConst("moe_ln_s", 64)
	nonDETRConsts[7] = vecConst("moe_ln_b", 64)
	nonDETREligible := make([]bool, 9)
	nonDETREligible[4], nonDETREligible[6], nonDETREligible[7] = true, true, true

	nonDETRNeeds, nonDETRStepNeeds := (&metalPlan{}).computeActivationFloat32NeedsWithOutputs(
		nonDETRVals, nonDETRSteps, nonDETRConsts, map[string]int{"out": 8}, nonDETREligible)
	if nonDETRStepNeeds[1] || nonDETRStepNeeds[2] {
		t.Fatalf("expected non-DETR TopK-only downstream MatMul/LN to stay FP16, got stepNeeds=%v", nonDETRStepNeeds)
	}
	if nonDETRNeeds[4] || nonDETRNeeds[6] || nonDETRNeeds[7] {
		t.Fatalf("expected non-DETR TopK-only downstream weights to stay FP16, got needs=%v", nonDETRNeeds)
	}
}

func TestMetalPlanDETRPreTopKProposalHeadFP32(t *testing.T) {
	// Two-stage DETR graph with backbone Conv + LN + Gelu + Softmax + trunk MatMul (FP16),
	// followed by pre-TopK enc_output -> enc_output_norm -> enc_score_head -> ReduceMax -> TopK
	// and enc_bbox_head (2-layer Relu MLP + Sigmoid) -> GatherElements (all FP32).
	smallWeight := func(name string, r, c int64) *graph.Constant {
		return graph.NewConstant(name, mustTensorF32(t, []int64{r, c}, make([]float32, r*c)))
	}
	vecConst := func(name string, n int64) *graph.Constant {
		return graph.NewConstant(name, mustTensorF32(t, []int64{n}, make([]float32, n)))
	}

	const numValues = 36
	values := make([]operators.Value, numValues)
	constants := make([]*graph.Constant, numValues)
	constants[1] = graph.NewConstant("conv_w", mustTensorF32(t, []int64{16, 16, 1, 1}, make([]float32, 256)))
	constants[3] = vecConst("backbone_ln_s", 64)
	constants[4] = vecConst("backbone_ln_b", 64)
	constants[7] = smallWeight("enc_out_w", 64, 64)
	constants[9] = vecConst("enc_out_b", 64)
	constants[11] = vecConst("enc_out_ln_s", 64)
	constants[12] = vecConst("enc_out_ln_b", 64)
	constants[14] = smallWeight("enc_score_w", 64, 16)
	constants[16] = vecConst("enc_score_b", 16)
	constants[21] = smallWeight("enc_bbox_w0", 64, 64)
	constants[23] = vecConst("enc_bbox_b0", 64)
	constants[26] = smallWeight("enc_bbox_w1", 64, 4)
	constants[28] = vecConst("enc_bbox_b1", 4)

	constFP16Eligible := make([]bool, numValues)
	for i, c := range constants {
		if c != nil {
			constFP16Eligible[i] = true
		}
	}

	steps := []operators.Step{
		// Backbone (must stay FP16 activations; LN scale/bias weights protected in FP32 by markDETRLayerNormWeightsFloat32).
		{Index: 0, Operator: "Conv", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Index: 1, Operator: "LayerNormalization", Inputs: []int{2, 3, 4}, Outputs: []int{5}},
		{Index: 2, Operator: "Gelu", Inputs: []int{5}, Outputs: []int{6}},
		// Pre-TopK encoder proposal projection: enc_output + enc_output_norm.
		{Index: 3, Operator: "MatMul", Inputs: []int{6, 7}, Outputs: []int{8}},
		{Index: 4, Operator: "Add", Inputs: []int{8, 9}, Outputs: []int{10}},
		{Index: 5, Operator: "LayerNormalization", Inputs: []int{10, 11, 12}, Outputs: []int{13}},
		// Pre-TopK encoder score head: enc_score_head -> ReduceMax -> TopK.
		{Index: 6, Operator: "MatMul", Inputs: []int{13, 14}, Outputs: []int{15}},
		{Index: 7, Operator: "Add", Inputs: []int{15, 16}, Outputs: []int{17}},
		{Index: 8, Operator: "ReduceMax", Inputs: []int{17}, Outputs: []int{18}},
		{Index: 9, Operator: "TopK", Inputs: []int{18, 19}, Outputs: []int{20, 31}},
		// Pre-TopK encoder bbox MLP: layers.0 -> Relu -> layers.1 -> Sigmoid -> GatherElements.
		{Index: 10, Operator: "MatMul", Inputs: []int{13, 21}, Outputs: []int{22}},
		{Index: 11, Operator: "Add", Inputs: []int{22, 23}, Outputs: []int{24}},
		{Index: 12, Operator: "Relu", Inputs: []int{24}, Outputs: []int{25}},
		{Index: 13, Operator: "MatMul", Inputs: []int{25, 26}, Outputs: []int{27}},
		{Index: 14, Operator: "Add", Inputs: []int{27, 28}, Outputs: []int{29}},
		{Index: 15, Operator: "Sigmoid", Inputs: []int{29}, Outputs: []int{30}},
		{Index: 16, Operator: "GatherElements", Inputs: []int{30, 31}, Outputs: []int{32}},
		// Minimal GridSample marker.
		{Index: 17, Operator: "GridSample", Inputs: []int{2, 32}, Outputs: []int{33}},
	}

	p := &metalPlan{
		options: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
	}
	needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, map[string]int{"out": 33}, constFP16Eligible)

	// Backbone Conv, LN, and Gelu MUST stay FP16 activations.
	for _, fp16Step := range []int{0, 1, 2} {
		if stepNeeds[fp16Step] {
			t.Fatalf("expected backbone step %d (%s) to stay FP16, got true", fp16Step, steps[fp16Step].Operator)
		}
	}

	// Pre-TopK enc_output, enc_output_norm, enc_score_head, enc_bbox_head MUST be FP32.
	for _, f32Step := range []int{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17} {
		if !stepNeeds[f32Step] {
			t.Fatalf("expected pre-TopK proposal step %d (%s) in FP32, got false", f32Step, steps[f32Step].Operator)
		}
	}

	// Proposal head weights MUST require FP32; backbone Conv weight MUST stay FP16.
	if needs[1] {
		t.Fatal("expected backbone Conv weight v1 to stay FP16")
	}
	for _, wIdx := range []int{7, 9, 11, 12, 14, 16, 21, 23, 26, 28} {
		if !needs[wIdx] {
			t.Fatalf("expected proposal head weight v%d in FP32, got false", wIdx)
		}
	}

	// Helper edge cases: isDETRProposalHeadOp, hasDETRMarker, markDETRLayerNormWeightsFloat32.
	if !isDETRProposalHeadOp(operators.Step{Operator: "Relu"}) || isDETRProposalHeadOp(operators.Step{Operator: "Softmax"}) || isDETRProposalHeadOp(operators.Step{Operator: "Gelu"}) {
		t.Fatal("isDETRProposalHeadOp mismatch")
	}
	if hasDETRMarker([]operators.Step{{Operator: "Conv"}}) || !hasDETRMarker(steps) {
		t.Fatal("hasDETRMarker mismatch")
	}
	lnNeeds := make([]bool, numValues)
	markDETRLayerNormWeightsFloat32(steps, constants, lnNeeds)
	if !lnNeeds[3] || !lnNeeds[4] || !lnNeeds[11] || !lnNeeds[12] || lnNeeds[1] {
		t.Fatalf("markDETRLayerNormWeightsFloat32 mismatch: %v", lnNeeds)
	}
}
