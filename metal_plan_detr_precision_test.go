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
		defer rc.Close()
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
	defer zr.Close()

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
			if fp32Steps == 0 || fp32Steps > total/5 {
				t.Fatalf("FP16 fp32Steps=%d out of %d, want selective precision bridge (<20%% of steps)", fp32Steps, total)
			}
			if fp32Weights == 0 {
				t.Fatal("FP16 expected protected head/coord weights in FP32, got 0")
			}
		}

		t.Logf("%s vs FP32: med=%v ScopeSubmits=%d fp32Steps=%d/%d fp32Weights=%d | pred_boxes max=%.6f mean=%.6f nan=%d | pred_logits max=%.6f mean=%.6f nan=%d",
			tc.name, med, stats.ScopeSubmits, fp32Steps, total, fp32Weights, bMax, bMean, bNan, lMax, lMean, lNan)
	}
}
