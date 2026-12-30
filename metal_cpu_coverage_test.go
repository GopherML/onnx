package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func TestMetalCacheNilAndUnknownGuards(t *testing.T) {
	var nilCache *metalCache
	nilCache.beginRun()
	nilCache.release(nil)
	if err := nilCache.trimUnused(); err != nil {
		t.Fatalf("nilCache.trimUnused() = %v", err)
	}

	if n, b := nilCache.stats(); n != 0 || b != 0 {
		t.Fatalf("nilCache.stats() = (%d, %d)", n, b)
	}

	if got := nilCache.rootShape(nil); got != nil {
		t.Fatalf("nilCache.rootShape(nil) = %v, want nil", got)
	}

	shapeCache := newMetalCache(nil)
	if got := shapeCache.rootShape(nil); got != nil {
		t.Fatalf("shapeCache.rootShape(nil) = %v, want nil", got)
	}
	dummy := &gpu.Tensor{}
	shapeCache.shapes[dummy] = []int64{2, 3}
	if !slices.Equal(shapeCache.rootShape(dummy), []int64{2, 3}) {
		t.Fatalf("shapeCache.rootShape(dummy) = %v, want [2 3]", shapeCache.rootShape(dummy))
	}

	if err := nilCache.close(); err != nil {
		t.Fatalf("nilCache.close() = %v", err)
	}

	cache := newMetalCache(nil)
	cache.beginRun()
	cache.release(nil)
	cache.release(&gpu.Tensor{})
	if n, b := cache.stats(); n != 0 || b != 0 {
		t.Fatalf("empty cache.stats() = (%d, %d)", n, b)
	}

	if err := cache.trimUnused(); err != nil {
		t.Fatalf("empty cache.trimUnused() = %v", err)
	}

	if err := cache.close(); err != nil {
		t.Fatalf("empty cache.close() = %v", err)
	}
}

func TestMetalPlanPureGoLogicAndValidation(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	if _, err := newMetalPlan(cancelled, nil, nil, nil, nil, ExecutionOptions{Device: DeviceMetal}); !errors.Is(err, context.Canceled) {
		t.Fatalf("newMetalPlan(cancelled) = %v, want context.Canceled", err)
	}

	// Nil and empty close.
	var nilPlan *metalPlan
	if err := nilPlan.close(); err != nil {
		t.Fatalf("nilPlan.close() = %v", err)
	}

	p := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
		weights:                make(map[int]*gpu.Tensor),
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           make(map[int]int),
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		scalarFloat32Constants: make(map[int]float32),
	}
	if err := p.close(); err != nil {
		t.Fatalf("empty metalPlan.close() = %v", err)
	}

	// positiveShape & validGPUShape & isLastTwoAxesSwap.
	if positiveShape(nil) || positiveShape([]int64{2, 0}) || !positiveShape([]int64{2, 3}) {
		t.Fatal("positiveShape mismatch")
	}

	if validGPUShape(nil) || validGPUShape([]int64{math.MaxUint32, 2}) || !validGPUShape([]int64{2, 3}) {
		t.Fatal("validGPUShape mismatch")
	}

	if isLastTwoAxesSwap([]int64{0}) || isLastTwoAxesSwap([]int64{1, 0, 2}) || !isLastTwoAxesSwap([]int64{0, 2, 1}) {
		t.Fatal("isLastTwoAxesSwap mismatch")
	}

	// sameDeclaredShape edge cases.
	f32Dim2 := graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}
	f32Dim3 := graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 3}}}
	symA := graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "A"}}}
	symB := graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}}}
	unk := graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.UnknownDimension}}}
	sValues := []operators.Value{
		{Name: "a", Info: f32Dim2},
		{Name: "b", Info: f32Dim3},
		{Name: "sa", Info: symA},
		{Name: "sb", Info: symB},
		{Name: "u", Info: unk},
		{Name: "dyn"},
	}

	if sameDeclaredShape(sValues, -1, 0) || sameDeclaredShape(sValues, 0, 5) || sameDeclaredShape(sValues, 0, 1) ||
		sameDeclaredShape(sValues, 0, 2) || sameDeclaredShape(sValues, 2, 3) || sameDeclaredShape(sValues, 4, 4) ||
		!sameDeclaredShape(sValues, 0, 0) || !sameDeclaredShape(sValues, 2, 2) {
		t.Fatal("sameDeclaredShape edge cases failed")
	}

	// uploadConstants with scalar constants + no float32 GPU weights (int64 only) + Conv+BN invalid folds + fused Transpose+MatMul.
	f32ScalarConst := graph.NewConstant("sc", mustTensorF32(t, nil, []float32{2.5}))
	f32ConvW := graph.NewConstant("cw", mustTensorF32(t, []int64{2, 1, 1, 1}, []float32{1, 2}))
	f32BadShape := graph.NewConstant("bw", mustTensorF32(t, []int64{3}, []float32{1, 2, 3}))
	f32BadVar := graph.NewConstant("bv", mustTensorF32(t, []int64{2}, []float32{-1, 1}))
	f32NaN := graph.NewConstant("bnan", mustTensorF32(t, []int64{2}, []float32{float32(math.NaN()), 1}))
	f32Two := graph.NewConstant("ok2", mustTensorF32(t, []int64{2}, []float32{1, 1}))
	i64Only := graph.NewConstant("i64", mustTensorI64(t, []int64{2}, []int64{1, 2}))

	values := []operators.Value{
		{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "sc", Default: f32ScalarConst},
		{Name: "cw", Default: f32ConvW},
		{Name: "bw", Default: f32BadShape},
		{Name: "bv", Default: f32BadVar},
		{Name: "bnan", Default: f32NaN},
		{Name: "ok2", Default: f32Two},
		{Name: "conv_out", Producer: 0},
		{Name: "bn_out", Producer: 1},
		{Name: "i64", Default: i64Only},
		{Name: "i64_out", Producer: 2, Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "mat_a", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "mat_b", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "mat_bt", Producer: 3},
		{Name: "mat_out", Producer: 4},
	}

	steps := []operators.Step{
		{Index: 0, Operator: "Conv", Inputs: []int{0, 2, 3}, Outputs: []int{7}},
		{Index: 1, Operator: "BatchNormalization", Inputs: []int{7, 6, 6, 6, 4}, Outputs: []int{8}, CNN: operators.CNNConfig{Epsilon: 0}},
		{Index: 2, Operator: "Constant", Outputs: []int{9}, Constant: i64Only},
		{Index: 3, Operator: "Transpose", Inputs: []int{12}, Outputs: []int{13}, PermutationSet: false},
		{Index: 4, Operator: "MatMul", Inputs: []int{11, 13}, Outputs: []int{14}},
		{Index: 5, Operator: "Cast", CastTo: Float32, Inputs: []int{9}, Outputs: []int{10}},
		{Index: 6, Operator: "Cast", CastTo: Int64, Inputs: []int{0}, Outputs: []int{10}},
		{Index: 7, Operator: "Clip", Inputs: []int{0, 1, 1}, Outputs: []int{8}},
		{Index: 8, Operator: "Add", Inputs: []int{0, 11}, Outputs: []int{8}},
		{Index: 9, Operator: "LayerNormalization", Inputs: []int{0, 6, 6}, Outputs: []int{8, 10}},
		{Index: 10, Operator: "Gather", Axis: 0, Inputs: []int{11, 9}, Outputs: []int{14}},
		{Index: 11, Operator: "Expand", Inputs: []int{11, 9}, Outputs: []int{14}},
		{Index: 12, Operator: "Shape", Inputs: []int{0}, Outputs: []int{10}},
		{Index: 13, Operator: "Identity", Inputs: []int{0}, Outputs: []int{8}},
	}

	lifetimes := &valueLifetimes{
		owners:    []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},
		consumers: []int{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
		pinned:    make([]bool, 15),
	}

	// Test tryFoldPair early rejection branches without calling uploadTensor.
	consts := make([]*graph.Constant, len(values))
	consts[1], consts[2], consts[3], consts[4], consts[5], consts[6], consts[9] = f32ScalarConst, f32ConvW, f32BadShape, f32BadVar, f32NaN, f32Two, i64Only
	convByOut := map[int]operators.Step{7: steps[0]}

	if err := p.tryFoldPair(values, steps[0], operators.Step{Operator: "BatchNormalization", CNN: operators.CNNConfig{Epsilon: -1}}, consts); err != nil {
		t.Fatal(err)
	}

	// Bias shape mismatch.
	if err := p.tryFoldPair(values, steps[0], steps[1], consts); err != nil {
		t.Fatal(err)
	}

	// Missing weight constant.
	if err := p.tryFoldPair(values, operators.Step{Operator: "Conv", Inputs: []int{0, 0}}, steps[1], consts); err != nil {
		t.Fatal(err)
	}

	// Non-4D weight constant.
	if err := p.tryFoldPair(values, operators.Step{Operator: "Conv", Inputs: []int{0, 3}}, steps[1], consts); err != nil {
		t.Fatal(err)
	}

	// Negative denom in BN variance.
	if err := p.tryFoldPair(values, operators.Step{Operator: "Conv", Inputs: []int{0, 2}}, steps[1], consts); err != nil {
		t.Fatal(err)
	}

	// NaN factor in BN scale.
	if err := p.tryFoldPair(values, operators.Step{Operator: "Conv", Inputs: []int{0, 2}}, operators.Step{Operator: "BatchNormalization", Inputs: []int{7, 5, 6, 6, 6}, CNN: operators.CNNConfig{Epsilon: 1e-5}}, consts); err != nil {
		t.Fatal(err)
	}

	// Missing / wrong-shape BN param.
	if err := p.tryFoldPair(values, operators.Step{Operator: "Conv", Inputs: []int{0, 2}}, operators.Step{Operator: "BatchNormalization", Inputs: []int{7, 3, 6, 6, 6}, CNN: operators.CNNConfig{Epsilon: 1e-5}}, consts); err != nil {
		t.Fatal(err)
	}

	if err := p.tryFoldPair(values, operators.Step{Operator: "Conv", Inputs: []int{0, 2}}, operators.Step{Operator: "BatchNormalization", Inputs: []int{7, 0, 6, 6, 6}, CNN: operators.CNNConfig{Epsilon: 1e-5}}, consts); err != nil {
		t.Fatal(err)
	}

	// foldConvBatchNorm cancelled & nil lifetimes & multi-output BN.
	if err := p.foldConvBatchNorm(cancelled, values, steps, lifetimes, nil, consts, convByOut); !errors.Is(err, context.Canceled) {
		t.Fatalf("foldConvBatchNorm(cancelled) = %v", err)
	}

	if err := p.foldConvBatchNorm(context.Background(), values, steps, nil, nil, consts, convByOut); err != nil {
		t.Fatal(err)
	}

	// detectFusedTransposeMatMul guards and cancelled ctx.
	if err := p.detectFusedTransposeMatMul(context.Background(), values, steps, nil, nil); err != nil {
		t.Fatal(err)
	}

	if err := p.detectFusedTransposeMatMul(cancelled, values, steps, lifetimes, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("detectFusedTransposeMatMul(cancelled) = %v", err)
	}

	if err := p.detectFusedTransposeMatMul(context.Background(), values, steps, lifetimes, map[string]int{"mat_out": 14}); err != nil {
		t.Fatal(err)
	}

	// classifyStepInputs, computeActivationFloat32Needs, computeAllConsumersCPUOnly across all operator branches.
	usedG := make([]bool, len(values))
	usedT := make([]bool, len(values))
	needsF32 := make([]bool, len(values))
	redElig := make([]bool, len(values))
	for _, s := range steps {
		p.classifyStepInputs(s, consts, usedG, usedT, needsF32, redElig)
	}

	p.classifyStepInputs(operators.Step{Operator: "MatMul", Inputs: []int{11, 12}}, consts, usedG, usedT, needsF32, redElig)
	p.classifyStepInputs(operators.Step{Operator: "Gemm", Inputs: []int{11, 12, 6}}, consts, usedG, usedT, needsF32, redElig)
	p.classifyStepInputs(operators.Step{Operator: "Relu", Inputs: []int{0}}, consts, usedG, usedT, needsF32, redElig)
	p.classifyStepInputs(operators.Step{Operator: "BatchNormalization", Inputs: []int{0, 6, 6, 6, 6}}, consts, usedG, usedT, needsF32, redElig)
	p.classifyStepInputs(operators.Step{Operator: "ReduceMean", Inputs: []int{0}}, consts, usedG, usedT, needsF32, redElig)

	p.foldedBNStep[1] = 0
	_, _ = p.computeActivationFloat32Needs(values, steps, consts)
	_ = computeAllConsumersCPUOnly(values, steps, map[string]int{"mat_out": 14})

	// uploadConstants on a pure integer/scalar graph (zero GPU tensor allocations).
	intOnlyValues := []operators.Value{
		{Name: "a", Input: true, Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "sc", Default: f32ScalarConst},
		{Name: "b", Producer: 0},
	}
	intOnlySteps := []operators.Step{
		{Index: 0, Operator: "Neg", Inputs: []int{0}, Outputs: []int{2}},
		{Index: 1, Operator: "Shape", Inputs: []int{0}, Outputs: []int{2}},
	}
	intLT := &valueLifetimes{owners: []int{0, 1, 2}, consumers: []int{2, 0, 0}, pinned: []bool{true, true, false}}
	if err := p.uploadConstants(context.Background(), intOnlyValues, intOnlySteps, intLT, map[string]int{"b": 2}); err != nil {
		t.Fatalf("uploadConstants integer-only = %v", err)
	}

	if err := p.uploadConstants(cancelled, intOnlyValues, intOnlySteps, intLT, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("uploadConstants(cancelled) = %v", err)
	}
}

func TestMetalEvaluationPureGoHelpersAndFallbacks(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	plan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "i64", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "f32_2x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "f32_0", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 0}, {Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "f32_scalar", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "out", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
			{Name: "empty"},
			{Name: "ext"},
		},
		lifetimes: &valueLifetimes{
			owners:  []int{0, 1, 2, 3, 4, 5, 6},
			pinned:  make([]bool, 7),
			retire:  [][]int{{0}},
			members: [][]int{{0}, {1}, {2}, {3}, {4}, {5}, {6}},
		},
	}

	eval, err := newEvaluation(context.Background(), plan)
	if err != nil {
		t.Fatal(err)
	}

	i64Mat := mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})
	f32Mat := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	f32Zero := mustTensorF32(t, []int64{0, 2}, nil)
	f32Scalar := mustTensorF32(t, nil, []float32{1})
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}

	eval.storage.values[0] = i64Mat
	eval.storage.values[1] = f32Mat
	eval.storage.values[2] = f32Zero
	eval.storage.values[3] = f32Scalar
	eval.storage.setExt(6, boolExt)

	mp := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal, ActivationPrecision: ActivationFloat16, WeightPrecision: WeightFloat16},
		weights:                make(map[int]*gpu.Tensor),
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           make(map[int]int),
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		scalarFloat32Constants: map[int]float32{3: float32(math.NaN())},
	}

	m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), len(plan.values))
	defer func() {
		if closeErr := m.close(); closeErr != nil {
			t.Errorf("m.close() = %v", closeErr)
		}
	}()

	// Pure helper functions in metal_evaluation.go.
	if m.activationDType() != gpu.Float16 {
		t.Fatalf("activationDType() = %v, want Float16", m.activationDType())
	}

	if !outerRowsOne([]int64{1, 1, 4}) || outerRowsOne([]int64{2, 4}) {
		t.Fatal("outerRowsOne mismatch")
	}

	if !allInt64Equal([]int64{3, 3}) || allInt64Equal([]int64{3, 4}) || !allInt64Equal(nil) {
		t.Fatal("allInt64Equal mismatch")
	}

	if !conv2DGeometryFitsInt32([]int64{1, 1, 4, 4}, []int64{1, 1, 3, 3}, []int64{1, 1, 2, 2}, gpu.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}}) {
		t.Fatal("expected conv2DGeometryFitsInt32 true")
	}

	if pool2DGeometryFitsInt32([]int64{1, 1, 4, 4}, []int64{1, 1, 2, 2}, gpu.Pool2DConfig{Kernel: [2]int64{math.MaxInt32 + 1, 1}, Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}}) {
		t.Fatal("expected pool2DGeometryFitsInt32 false on huge kernel")
	}

	if dt, sh := m.valueMeta(eval, 6); dt != Bool || !slices.Equal(sh, []int64{2}) {
		t.Fatalf("valueMeta(ext) = (%v, %v)", dt, sh)
	}

	if dt, sh := m.valueMeta(eval, 5); dt != Invalid || sh != nil {
		t.Fatalf("valueMeta(empty) = (%v, %v)", dt, sh)
	}

	var nilM *metalEvaluation
	if nilM.shapeOf(0) != nil || m.shapeOf(-1) != nil {
		t.Fatal("shapeOf out of bounds should return nil")
	}

	if err := nilM.close(); err != nil {
		t.Fatalf("nilM.close() = %v", err)
	}

	if err := m.flush(); err != nil {
		t.Fatalf("m.flush() nil scope = %v", err)
	}

	m.releaseBuffer(nil)
	m.releaseBuffer(&gpu.Tensor{})
	m.bindAlias(4, 5)
	m.after(-1, plan.lifetimes)
	m.after(0, plan.lifetimes)

	// publishGPUValueRecord / publishGPUView shape error.
	if err := m.publishGPUValue(eval, 4, nil, nil, []int64{2, 2}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("publishGPUValue mismatch = %v, want ErrInvalidModel", err)
	}

	if err := m.publishGPUView(eval, 4, 5, nil, []int64{2, 2}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("publishGPUView mismatch = %v, want ErrInvalidModel", err)
	}

	// ensureDeviceInput error paths (missing value, non-float32).
	if _, err := m.ensureDeviceInput(eval, 5); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("ensureDeviceInput(missing) = %v", err)
	}

	if _, err := m.ensureDeviceInput(eval, 0); err == nil {
		t.Fatal("expected ensureDeviceInput(int64) error")
	}

	// materialize & materializeInputs pure paths.
	if out, err := m.materialize(eval, -1); out != nil || err != nil {
		t.Fatalf("materialize(-1) = (%v, %v)", out, err)
	}

	if out, err := m.materialize(eval, 1); out != f32Mat || err != nil {
		t.Fatalf("materialize(host) = (%v, %v)", out, err)
	}

	if out, err := m.materialize(eval, 5); out != nil || err != nil {
		t.Fatalf("materialize(empty) = (%v, %v)", out, err)
	}

	if err := m.materializeInputs(eval, operators.Step{Inputs: []int{-1, 1, 5, 6}}); err != nil {
		t.Fatalf("materializeInputs() = %v", err)
	}

	// validateAndReserve rank/dim/bytes limits.
	eval.plan.limits.MaxRank = 1
	if err := m.validateAndReserve(eval, []int64{2, 2}); !errors.Is(err, ErrLimit) {
		t.Fatalf("validateAndReserve rank = %v", err)
	}

	eval.plan.limits.MaxRank = 8
	eval.plan.limits.MaxDimension = 1
	if err := m.validateAndReserve(eval, []int64{2, 2}); !errors.Is(err, ErrLimit) {
		t.Fatalf("validateAndReserve dim = %v", err)
	}

	eval.plan.limits.MaxDimension = 1024
	eval.budget.limits.MaxTensorBytes = 4
	if err := m.validateAndReserve(eval, []int64{2, 2}); !errors.Is(err, ErrLimit) {
		t.Fatalf("validateAndReserve bytes = %v", err)
	}

	eval.budget.limits.MaxTensorBytes = 1 << 20

	// tryStep fallbacks (handled=false, err=nil) across all operators on non-float32 / zero-shape / invalid attr cases.
	fallbacks := []operators.Step{
		{Operator: "UnsupportedOp", Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "Identity", Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "Relu", Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Clip", Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Clip", Inputs: []int{1, 3}, Outputs: []int{4}},
		{Operator: "Clip", Inputs: []int{1, 5, 3}, Outputs: []int{4}},
		{Operator: "LeakyRelu", Alpha: float32(math.NaN()), Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "LeakyRelu", Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Cast", CastTo: Uint8, Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "Cast", CastTo: Float32, Inputs: []int{3}, Outputs: []int{4}},
		{Operator: "Cast", CastTo: Bool, Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Where", Inputs: []int{0, 1}, Outputs: []int{4}},
		{Operator: "Where", Inputs: []int{0, 1, 1}, Outputs: []int{4}},
		{Operator: "ConstantOfShape", FillType: Int64, Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "ConstantOfShape", FillType: Float32, Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "Softmax", Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Softmax", SchemaVersion: 13, Axis: 9, Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "Softmax", SchemaVersion: 11, Axis: 0, Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{4}},
		{Operator: "MatMul", Inputs: []int{3, 1}, Outputs: []int{4}},
		{Operator: "MatMul", Inputs: []int{2, 1}, Outputs: []int{4}},
		{Operator: "Gemm", Inputs: []int{0, 1}, Outputs: []int{4}},
		{Operator: "Gemm", Inputs: []int{3, 1}, Outputs: []int{4}},
		{Operator: "Add", Inputs: []int{0, 1}, Outputs: []int{4}},
		{Operator: "Add", Inputs: []int{3, 3}, Outputs: []int{4}},
		{Operator: "LayerNormalization", Inputs: []int{1, 1}, Outputs: []int{4, 0}},
		{Operator: "LayerNormalization", Inputs: []int{1, 1}, Outputs: []int{4, -1, 0}},
		{Operator: "LayerNormalization", Epsilon: 0, Inputs: []int{1, 1}, Outputs: []int{4}},
		{Operator: "LayerNormalization", Epsilon: 1e-5, Axis: 0, Inputs: []int{1, 1}, Outputs: []int{4}},
		{Operator: "Transpose", Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Transpose", Inputs: []int{1}, Permutation: []int64{0}, PermutationSet: true, Outputs: []int{4}},
		{Operator: "Shape", Inputs: []int{1}, Outputs: []int{4}},
		{Operator: "Reshape", Inputs: []int{0, 0}, Outputs: []int{4}},
		{Operator: "Gather", Inputs: []int{1, 1}, Outputs: []int{4}},
		{Operator: "Conv", Inputs: []int{0, 1}, Outputs: []int{4}},
		{Operator: "BatchNormalization", Inputs: []int{0, 1, 1, 1, 1}, Outputs: []int{4}},
		{Operator: "BatchNormalization", Inputs: []int{1, 1, 1, 1, 1}, Outputs: []int{4, 0}},
		{Operator: "MaxPool", Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Concat", Axis: 0, Inputs: []int{0, 1}, Outputs: []int{4}},
		{Operator: "Expand", Inputs: []int{0, 0}, Outputs: []int{4}},
		{Operator: "Split", SchemaVersion: 13, Axis: 0, Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "ReduceMean", SchemaVersion: 11, Axes: []int64{0, 1}, Inputs: []int{0}, Outputs: []int{4}},
		{Operator: "Slice", Inputs: []int{0, 0, 0}, Outputs: []int{4}},
	}

	for _, step := range fallbacks {
		handled, stepErr := m.tryStep(eval, step)
		if handled || stepErr != nil {
			t.Fatalf("tryStep(%s) = (%v, %v), want (false, nil)", step.Operator, handled, stepErr)
		}
	}

	// resolveMetalSplitMeta, resolveSingleReduceMeanAxis, resolveSingleAxisSlicePlan pure unit checks.
	if _, _, _, ok := resolveMetalSplitMeta(eval, operators.Step{Operator: "Split", SchemaVersion: 18, NumOutputsSet: true, NumOutputs: 3, Outputs: []int{4, 4}}, []int64{4, 4}); ok {
		t.Fatal("expected Split-18 mismatch false")
	}

	if first, last, ok := resolveContiguousReduceMeanAxes(eval, operators.Step{Operator: "ReduceMean", SchemaVersion: 11, Axes: []int64{-1}}, 3); !ok || first != 2 || last != 2 {
		t.Fatalf("resolveContiguousReduceMeanAxes(-1) = (%d, %d, %v)", first, last, ok)
	}

	if _, _, ok := resolveContiguousReduceMeanAxes(eval, operators.Step{Operator: "ReduceMean", SchemaVersion: 18, Inputs: []int{1, 5}}, 3); ok {
		t.Fatal("expected ReduceMean-18 missing axes tensor false")
	}

	// resolveMultiAxisSlicePlan identity & single-axis non-identity.
	eval.storage.values[5] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[4] = mustTensorI64(t, []int64{1}, []int64{2})
	if outSh, active, isZero, ok := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{1, 5, 4}}, []int64{2, 2}); !ok || isZero || len(active) != 0 || !slices.Equal(outSh, []int64{2, 2}) {
		t.Fatalf("resolveMultiAxisSlicePlan identity = (%v, %v, %v, %v)", outSh, active, isZero, ok)
	}

	eval.storage.values[4] = mustTensorI64(t, []int64{1}, []int64{1})
	if outSh, active, isZero, ok := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{1, 5, 4}}, []int64{2, 2}); !ok || isZero || len(active) != 1 || active[0].axis != 0 || active[0].start != 0 || active[0].step != 1 || !slices.Equal(outSh, []int64{1, 2}) {
		t.Fatalf("resolveMultiAxisSlicePlan = (%v, %v, %v, %v)", outSh, active, isZero, ok)
	}
}

func TestMetalEvaluationTryValidationAndPureBranches(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	plan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "x2x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "x4d", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "w4d", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "b1d", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "i64_v", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "sc_min", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "sc_max", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "out_bad", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
			{Name: "out_ok", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "out_i64", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "x2x3", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "x1x1", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "aux0"},
			{Name: "aux1"},
			{Name: "aux2"},
			{Name: "aux3"},
		},
		lifetimes: &valueLifetimes{
			owners:  make([]int, 16),
			pinned:  make([]bool, 16),
			members: make([][]int, 16),
		},
	}

	for i := range 16 {
		plan.lifetimes.owners[i] = i
		plan.lifetimes.members[i] = []int{i}
	}

	eval, err := newEvaluation(context.Background(), plan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[1] = mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[2] = mustTensorF32(t, []int64{1, 1, 1, 1}, []float32{1})
	eval.storage.values[3] = mustTensorF32(t, []int64{1}, []float32{1})
	eval.storage.values[4] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[5] = mustTensorF32(t, nil, []float32{5})
	eval.storage.values[6] = mustTensorF32(t, nil, []float32{1})
	eval.storage.values[10] = mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	eval.storage.values[11] = mustTensorF32(t, []int64{1, 1}, []float32{1})

	mp := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal},
		weights:                map[int]*gpu.Tensor{3: {}},
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           map[int]int{10: 9},
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		scalarFloat32Constants: map[int]float32{5: 5, 6: 1},
		allConsumersCPUOnly:    make([]bool, 16),
	}
	mp.allConsumersCPUOnly[8] = true

	m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), len(plan.values))
	m.foldedConvRan = map[int]bool{9: true}
	dummyGPU := &gpu.Tensor{}
	m.values[0] = dummyGPU
	m.shapes[0] = []int64{2, 2}

	// ensureDeviceInput hits pre-uploaded weight fast path.
	if w, wErr := m.ensureDeviceInput(eval, 3); wErr != nil || w != mp.weights[3] {
		t.Fatalf("ensureDeviceInput(weight) = (%v, %v)", w, wErr)
	}

	// tryIdentity success & error.
	if handled, sErr := m.tryIdentity(eval, operators.Step{Operator: "Identity", Inputs: []int{0}, Outputs: []int{8}}); !handled || sErr != nil {
		t.Fatalf("tryIdentity success = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryIdentity(eval, operators.Step{Operator: "Identity", Inputs: []int{0}, Outputs: []int{7}}); !handled || !errors.Is(sErr, ErrInvalidModel) {
		t.Fatalf("tryIdentity shape error = (%v, %v)", handled, sErr)
	}

	// tryDeferTranspose & tryShape using deferredTransposes & GPU value.
	if handled, sErr := m.tryDeferTranspose(eval, operators.Step{Operator: "Transpose", Inputs: []int{0}, Outputs: []int{8}}, fusedTransposeInfo{requiresRank2: true}); !handled || sErr != nil {
		t.Fatalf("tryDeferTranspose success = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryDeferTranspose(eval, operators.Step{Operator: "Transpose", Inputs: []int{0}, Outputs: []int{7}}, fusedTransposeInfo{requiresRank2: true}); !handled || !errors.Is(sErr, ErrInvalidModel) {
		t.Fatalf("tryDeferTranspose shape error = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryShape(eval, operators.Step{Operator: "Shape", Inputs: []int{8}, Outputs: []int{9}}); !handled || sErr != nil {
		t.Fatalf("tryShape deferred success = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryShape(eval, operators.Step{Operator: "Shape", Inputs: []int{0}, Outputs: []int{7}}); !handled || !errors.Is(sErr, ErrInvalidModel) {
		t.Fatalf("tryShape bad out = (%v, %v)", handled, sErr)
	}

	// tryBatchNorm folded BN fast path (both success and shape mismatch).
	if handled, sErr := m.tryBatchNorm(eval, operators.Step{Index: 10, Operator: "BatchNormalization", Inputs: []int{0, 3, 3, 3, 3}, Outputs: []int{8}}); !handled || sErr != nil {
		t.Fatalf("tryBatchNorm folded = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryBatchNorm(eval, operators.Step{Index: 10, Operator: "BatchNormalization", Inputs: []int{0, 3, 3, 3, 3}, Outputs: []int{7}}); !handled || !errors.Is(sErr, ErrInvalidModel) {
		t.Fatalf("tryBatchNorm folded err = (%v, %v)", handled, sErr)
	}

	// Retire deferred transpose.
	m.retireValue(8)

	// Pure-Go fallback checks (handled=false) before any GPU call.
	m.values[0] = nil
	m.shapes[0] = nil

	// Clip with minVal > maxVal returns false.
	if handled, sErr := m.tryClip(eval, operators.Step{Operator: "Clip", Inputs: []int{0, 5, 6}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryClip min>max = (%v, %v)", handled, sErr)
	}

	// MatMul fallbacks: deferred transpose rank mismatch, K mismatch, batch broadcast mismatch.
	m.deferredTransposes[8] = deferredTranspose{}
	m.shapes[8] = []int64{2, 2}
	if handled, sErr := m.tryMatMul(eval, operators.Step{Operator: "MatMul", Inputs: []int{10, 8}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryMatMul deferred K mismatch = (%v, %v)", handled, sErr)
	}

	delete(m.deferredTransposes, 8)
	if handled, sErr := m.tryMatMul(eval, operators.Step{Operator: "MatMul", Inputs: []int{10, 0}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryMatMul K mismatch = (%v, %v)", handled, sErr)
	}

	// Gemm fallbacks: TransposeA+TransposeB K mismatch, bias mismatch.
	if handled, sErr := m.tryGemm(eval, operators.Step{Operator: "Gemm", Inputs: []int{0, 10}, Outputs: []int{8}, Gemm: tensor.GemmConfig{TransposeA: true, TransposeB: true}}); handled || sErr != nil {
		t.Fatalf("tryGemm TransposeB K mismatch = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryGemm(eval, operators.Step{Operator: "Gemm", Inputs: []int{0, 0, 10}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryGemm bias broadcast mismatch = (%v, %v)", handled, sErr)
	}

	// Elementwise allConsumersCPUOnly skip & BroadcastShape mismatch.
	if handled, sErr := m.tryElementwise(eval, operators.Step{Operator: "Add", Inputs: []int{0, 0}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryElementwise allConsumersCPUOnly = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryElementwise(eval, operators.Step{Operator: "Add", Inputs: []int{0, 10}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryElementwise broadcast mismatch = (%v, %v)", handled, sErr)
	}

	// LayerNorm width mismatch & bias mismatch.
	if handled, sErr := m.tryLayerNorm(eval, operators.Step{Operator: "LayerNormalization", Epsilon: 1e-5, Axis: -1, Inputs: []int{0, 3}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryLayerNorm width mismatch = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryLayerNorm(eval, operators.Step{Operator: "LayerNormalization", Epsilon: 1e-5, Axis: -1, Inputs: []int{11, 3, 10}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryLayerNorm bias mismatch = (%v, %v)", handled, sErr)
	}

	// Gather out-of-bounds index -> ErrInvalidModel, empty indices -> false.
	eval.storage.values[12] = mustTensorI64(t, []int64{1}, []int64{99})
	if handled, sErr := m.tryGather(eval, operators.Step{Operator: "Gather", Axis: 0, Inputs: []int{10, 12}, Outputs: []int{8}}); !handled || !errors.Is(sErr, ErrInvalidModel) {
		t.Fatalf("tryGather OOB = (%v, %v)", handled, sErr)
	}

	eval.storage.values[12] = mustTensorI64(t, []int64{0}, nil)
	if handled, sErr := m.tryGather(eval, operators.Step{Operator: "Gather", Axis: 0, Inputs: []int{10, 12}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryGather empty = (%v, %v)", handled, sErr)
	}

	// Conv / Pool2D / BatchNorm / Concat / Expand / Split / ReduceMean / Slice fallbacks.
	if handled, sErr := m.tryConv(eval, operators.Step{Operator: "Conv", Inputs: []int{1, 2, 10}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryConv bad bias = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryPool2D(eval, operators.Step{Operator: "MaxPool", Inputs: []int{1}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryPool2D bad kernel = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryBatchNorm(eval, operators.Step{Operator: "BatchNormalization", Inputs: []int{1, 3, 3, 3, 10}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryBatchNorm bad shape = (%v, %v)", handled, sErr)
	}

	if handled, sErr := m.tryConcat(eval, operators.Step{Operator: "Concat", Axis: 0, Inputs: []int{0, 10}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryConcat dim mismatch = (%v, %v)", handled, sErr)
	}

	eval.storage.values[12] = mustTensorI64(t, []int64{2}, []int64{5, 5})
	if handled, sErr := m.tryExpand(eval, operators.Step{Operator: "Expand", Inputs: []int{0, 12}, Outputs: []int{8}}); handled || sErr != nil {
		t.Fatalf("tryExpand mismatch = (%v, %v)", handled, sErr)
	}

	// Split outer>1 unequal splits -> false.
	eval.storage.values[12] = mustTensorI64(t, []int64{2}, []int64{1, 2})
	if handled, sErr := m.trySplit(eval, operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 1, Inputs: []int{10, 12}, Outputs: []int{8, 8}}); handled || sErr != nil {
		t.Fatalf("trySplit unequal outer>1 = (%v, %v)", handled, sErr)
	}

	// Now force validateAndReserve to fail via tiny MaxTensorBytes so EVERY try* hits its validateAndReserve error return!
	eval.budget.limits.MaxTensorBytes = 2
	eval.storage.values[12] = mustTensorI64(t, []int64{2}, []int64{2, 2})
	eval.storage.values[13] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[14] = mustTensorI64(t, []int64{1}, []int64{1})
	eval.storage.values[15] = mustTensorI64(t, []int64{1}, []int64{-1})

	reserveChecks := []operators.Step{
		{Operator: "Relu", Inputs: []int{0}, Outputs: []int{8}},
		{Operator: "Clip", Inputs: []int{0, 6, 5}, Outputs: []int{8}},
		{Operator: "LeakyRelu", Alpha: 0.1, Inputs: []int{0}, Outputs: []int{8}},
		{Operator: "Cast", CastTo: Float32, Inputs: []int{0}, Outputs: []int{8}},
		{Operator: "Softmax", SchemaVersion: 13, Axis: -1, Inputs: []int{0}, Outputs: []int{8}},
		{Operator: "MatMul", Inputs: []int{0, 10}, Outputs: []int{8}},
		{Operator: "Gemm", Inputs: []int{0, 10, 3}, Outputs: []int{8}, Gemm: tensor.GemmConfig{Alpha: 1, Beta: 1}},
		{Operator: "Add", Inputs: []int{0, 11}, Outputs: []int{9}},
		{Operator: "LayerNormalization", Epsilon: 1e-5, Axis: -1, Inputs: []int{11, 3, 3}, Outputs: []int{8}},
		{Operator: "Transpose", Inputs: []int{0}, Permutation: []int64{1, 0}, PermutationSet: true, Outputs: []int{8}},
		{Operator: "Reshape", Inputs: []int{0, 12}, Outputs: []int{8}},
		{Operator: "Flatten", Axis: 1, Inputs: []int{1}, Outputs: []int{8}},
		{Operator: "Squeeze", SchemaVersion: 13, Inputs: []int{1}, Outputs: []int{8}},
		{Operator: "Unsqueeze", SchemaVersion: 11, Axes: []int64{0}, AxesSet: true, Inputs: []int{0}, Outputs: []int{8}},
		{Operator: "Gather", Axis: 0, Inputs: []int{10, 13}, Outputs: []int{8}},
		{Operator: "Conv", Inputs: []int{1, 2, 3}, Outputs: []int{8}, CNN: operators.CNNConfig{Conv: tensor.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}}},
		{Operator: "BatchNormalization", Inputs: []int{1, 3, 3, 3, 3}, Outputs: []int{8}, CNN: operators.CNNConfig{Epsilon: 1e-5}},
		{Operator: "GlobalAveragePool", Inputs: []int{1}, Outputs: []int{8}},
		{Operator: "Concat", Axis: 0, Inputs: []int{0, 0}, Outputs: []int{8}},
		{Operator: "Expand", Inputs: []int{11, 12}, Outputs: []int{8}},
		{Operator: "Split", SchemaVersion: 13, Axis: 0, Split: []int64{1, 1}, SplitSet: true, Inputs: []int{0}, Outputs: []int{8, 8}},
		{Operator: "ReduceMean", SchemaVersion: 18, KeepDims: true, Inputs: []int{0, 15}, Outputs: []int{8}},
		{Operator: "Slice", Inputs: []int{0, 13, 14}, Outputs: []int{8}},
	}

	for _, step := range reserveChecks {
		handled, rErr := m.tryStep(eval, step)
		if !handled || !errors.Is(rErr, ErrLimit) {
			t.Fatalf("tryStep(%s) reserve check = (%v, %v), want (true, ErrLimit)", step.Operator, handled, rErr)
		}
	}

	// Extra resolveMultiAxisSlicePlan error branches.
	eval.storage.values[12] = mustTensorI64(t, []int64{1}, []int64{0})
	if _, _, _, ok := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 13, 14, 12, 13}}, []int64{2, 2}); ok {
		t.Fatal("expected step==0 Slice false")
	}

	if _, _, _, ok := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 13, 14, 4}}, []int64{2, 2}); !ok {
		t.Fatal("expected valid axes=0 Slice true")
	}
}

func TestMetalSessionCPUFallbackAndDeviceClosedPaths(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	// Session with non-nil metalPlan + metalCache runs CPU-only ops cleanly and
	// exercises Session.Run / Session.Close metal accounting paths on CPU.
	plan := &executionPlan{
		limits:   limits,
		sessions: 1,
		refs:     1,
		metal: &metalPlan{
			weights:                make(map[int]*gpu.Tensor),
			transposedWeights:      make(map[int]*gpu.Tensor),
			foldedConvs:            make(map[int]foldedConv),
			foldedBNStep:           make(map[int]int),
			fusedTransposeStep:     make(map[int]fusedTransposeInfo),
			fusedMatMulStep:        make(map[int]int),
			scalarFloat32Constants: make(map[int]float32),
		},
		values: []operators.Value{
			{Name: "x", Input: true, Producer: -1, Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "y", Producer: 0, Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		},
		steps: []operators.Step{
			{Index: 0, Operator: "Neg", Inputs: []int{0}, Outputs: []int{1}},
		},
		inputs:        []graph.ValueInfo{{Name: "x", DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		outputs:       []graph.ValueInfo{{Name: "y", DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		indices:       map[string]int{"x": 0, "y": 1},
		inputIndices:  map[string]int{"x": 0},
		outputNames:   map[string]int{"y": 1},
		outputIndices: []int{1},
		lifetimes: &valueLifetimes{
			owners:  []int{0, 1},
			pinned:  []bool{true, false},
			retire:  [][]int{nil},
			members: [][]int{{0}, {1}},
		},
	}

	sess := newSession(plan)
	inT := intTensor(t, []int64{2}, []int64{3, -4})
	outs, err := sess.Run(context.Background(), map[string]*Tensor{"x": inT}, RunOptions{})
	if err != nil {
		t.Fatalf("sess.Run() = %v", err)
	}

	assertInt64s(t, outs[0].Tensor, []int64{2}, []int64{-3, 4})

	// Failing run exercises run.metal.close() error cleanup path in Session.Run.
	if _, err = sess.Run(context.Background(), nil, RunOptions{}); err == nil {
		t.Fatal("expected missing input error")
	}

	if err = sess.Close(); err != nil {
		t.Fatalf("sess.Close() = %v", err)
	}

	// With normal MaxTensorBytes and nil gpu.Device in metalCache, every tryStep
	// passes pure-Go shape/config validation and hits ensureDeviceInput error return.
	evalPlan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "x2x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "x4d", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "w4d", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "b1d", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "i64_0", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "sc_min", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "sc_max", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "x2x3", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "x1x1", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "out", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "aux0"},
			{Name: "aux1"},
			{Name: "aux2"},
			{Name: "aux3"},
		},
		lifetimes: &valueLifetimes{
			owners:  make([]int, 14),
			pinned:  make([]bool, 14),
			members: make([][]int, 14),
		},
	}

	for i := range 14 {
		evalPlan.lifetimes.owners[i] = i
		evalPlan.lifetimes.members[i] = []int{i}
	}

	eval, err := newEvaluation(context.Background(), evalPlan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[1] = mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[2] = mustTensorF32(t, []int64{1, 1, 1, 1}, []float32{1})
	eval.storage.values[3] = mustTensorF32(t, []int64{1}, []float32{1})
	eval.storage.values[4] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[5] = mustTensorF32(t, nil, []float32{1})
	eval.storage.values[6] = mustTensorF32(t, nil, []float32{5})
	eval.storage.values[7] = mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	eval.storage.values[8] = mustTensorF32(t, []int64{1, 1}, []float32{1})
	eval.storage.values[10] = mustTensorI64(t, []int64{2}, []int64{2, 2})
	eval.storage.values[11] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[12] = mustTensorI64(t, []int64{1}, []int64{1})
	eval.storage.values[13] = mustTensorI64(t, []int64{1}, []int64{-1})

	mp := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal},
		weights:                make(map[int]*gpu.Tensor),
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           make(map[int]int),
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		scalarFloat32Constants: map[int]float32{5: 1, 6: 5},
	}

	m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), len(evalPlan.values))
	deviceErrOps := []operators.Step{
		{Operator: "Relu", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Clip", Inputs: []int{0, 5, 6}, Outputs: []int{9}},
		{Operator: "LeakyRelu", Alpha: 0.1, Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Cast", CastTo: Float32, Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Softmax", SchemaVersion: 13, Axis: -1, Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "MatMul", Inputs: []int{0, 7}, Outputs: []int{9}},
		{Operator: "Gemm", Inputs: []int{0, 7, 3}, Outputs: []int{9}, Gemm: tensor.GemmConfig{Alpha: 1, Beta: 1}},
		{Operator: "Add", Inputs: []int{0, 8}, Outputs: []int{9}},
		{Operator: "LayerNormalization", Epsilon: 1e-5, Axis: -1, Inputs: []int{8, 3, 3}, Outputs: []int{9}},
		{Operator: "Transpose", Inputs: []int{0}, Permutation: []int64{1, 0}, PermutationSet: true, Outputs: []int{9}},
		{Operator: "Reshape", Inputs: []int{0, 10}, Outputs: []int{9}},
		{Operator: "Gather", Axis: 0, Inputs: []int{7, 11}, Outputs: []int{9}},
		{Operator: "Conv", Inputs: []int{1, 2, 3}, Outputs: []int{9}, CNN: operators.CNNConfig{Conv: tensor.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}}},
		{Operator: "BatchNormalization", Inputs: []int{1, 3, 3, 3, 3}, Outputs: []int{9}, CNN: operators.CNNConfig{Epsilon: 1e-5}},
		{Operator: "GlobalAveragePool", Inputs: []int{1}, Outputs: []int{9}},
		{Operator: "Concat", Axis: 0, Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Expand", Inputs: []int{8, 10}, Outputs: []int{9}},
		{Operator: "Split", SchemaVersion: 13, Axis: 0, Split: []int64{1, 1}, SplitSet: true, Inputs: []int{0}, Outputs: []int{9, 9}},
		{Operator: "ReduceMean", SchemaVersion: 18, KeepDims: true, Inputs: []int{0, 13}, Outputs: []int{9}},
		{Operator: "Slice", Inputs: []int{0, 11, 12}, Outputs: []int{9}},
	}

	for _, step := range deviceErrOps {
		handled, dErr := m.tryStep(eval, step)
		if !handled || dErr == nil {
			t.Fatalf("tryStep(%s) with nil device = (%v, %v), want (true, error)", step.Operator, handled, dErr)
		}
	}
}

func TestMetalPlanAndEvaluationExtraPureGoPaths(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	// uploadConstants with zero-element Float32 constants (!validGPUShape) covers
	// step scanning, Conv+BN fold attempt, Transpose+MatMul fusion, and
	// computeActivationFloat32Needs without calling device tensor allocation.
	zeroF32Const := graph.NewConstant("zf32", mustTensorF32(t, []int64{0, 2}, nil))
	zeroConvW := graph.NewConstant("zcw", mustTensorF32(t, []int64{0, 1, 1, 1}, nil))
	zeroBN := graph.NewConstant("zbn", mustTensorF32(t, []int64{0}, nil))
	p := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
		weights:                make(map[int]*gpu.Tensor),
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           map[int]int{1: 0},
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		scalarFloat32Constants: make(map[int]float32),
	}

	vals := []operators.Value{
		{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "zcw", Default: zeroConvW},
		{Name: "zbn", Default: zeroBN},
		{Name: "conv_out", Producer: 0},
		{Name: "bn_out", Producer: 1},
		{Name: "zf32", Default: zeroF32Const},
		{Name: "tr_out", Producer: 2, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "mm_out", Producer: 3, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "c_out", Producer: 4},
		{Name: "cast_out", Producer: 5},
		{Name: "id_out", Producer: 6},
	}

	steps := []operators.Step{
		{Index: 0, Operator: "Conv", Inputs: []int{0, 1, 2}, Outputs: []int{3}},
		{Index: 1, Operator: "BatchNormalization", Inputs: []int{3, 2, 2, 2, 2}, Outputs: []int{4}, CNN: operators.CNNConfig{Epsilon: 1e-5}},
		{Index: 2, Operator: "Transpose", Inputs: []int{0}, Outputs: []int{6}, Permutation: []int64{1, 0}, PermutationSet: true},
		{Index: 3, Operator: "MatMul", Inputs: []int{0, 6}, Outputs: []int{7}},
		{Index: 4, Operator: "Constant", Outputs: []int{8}, Constant: zeroF32Const},
		{Index: 5, Operator: "Cast", CastTo: Float32, Inputs: []int{5}, Outputs: []int{9}},
		{Index: 6, Operator: "Identity", Inputs: []int{9}, Outputs: []int{10}},
	}

	lt := &valueLifetimes{
		owners:    []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
		consumers: []int{3, 1, 4, 1, 0, 1, 1, 0, 0, 1, 0},
		pinned:    make([]bool, 11),
	}

	if err = p.uploadConstants(context.Background(), vals, steps, lt, map[string]int{"mm_out": 7}); err != nil {
		t.Fatalf("uploadConstants zero constants = %v", err)
	}

	// tryFoldPair executes weight/BN math cleanly and hits uploadTensor error when device == nil.
	validConvW := graph.NewConstant("vcw", mustTensorF32(t, []int64{2, 1, 1, 1}, []float32{1, 2}))
	validConvB := graph.NewConstant("vcb", mustTensorF32(t, []int64{2}, []float32{0.5, -0.5}))
	validBN := graph.NewConstant("vbn", mustTensorF32(t, []int64{2}, []float32{1, 2}))
	consts := []*graph.Constant{nil, validConvW, validConvB, validBN}
	foldConvStep := operators.Step{Index: 0, Operator: "Conv", Inputs: []int{0, 1, 2}, Outputs: []int{3}}
	foldBNStep := operators.Step{Index: 1, Operator: "BatchNormalization", Inputs: []int{3, 3, 3, 3, 3}, Outputs: []int{4}, CNN: operators.CNNConfig{Epsilon: 1e-5}}
	if foldErr := p.tryFoldPair(vals, foldConvStep, foldBNStep, consts); foldErr == nil {
		t.Fatal("expected uploadTensor error in tryFoldPair with nil device")
	}

	// Additional computeActivationFloat32Needs branches (unfolded Conv, Cast != Float32, Transpose unfused, Concat).
	p.foldedConvs = make(map[int]foldedConv)
	p.foldedBNStep = make(map[int]int)
	p.fusedTransposeStep = make(map[int]fusedTransposeInfo)
	actSteps := []operators.Step{
		{Index: 0, Operator: "Conv", Inputs: []int{0, 1, 2}, Outputs: []int{3}},
		{Index: 1, Operator: "BatchNormalization", Inputs: []int{3, 2, 2, 2, 2}, Outputs: []int{4}},
		{Index: 2, Operator: "Cast", CastTo: Int64, Inputs: []int{4}, Outputs: []int{9}},
		{Index: 3, Operator: "Cast", CastTo: Float32, Inputs: []int{9}, Outputs: []int{10}},
		{Index: 4, Operator: "Transpose", Inputs: []int{10}, Outputs: []int{6}},
		{Index: 5, Operator: "Concat", Inputs: []int{6, 0}, Outputs: []int{7}},
		{Index: 6, Operator: "Add", Inputs: []int{7, 6}, Outputs: []int{8}},
	}
	_, _ = p.computeActivationFloat32Needs(vals, actSteps, consts)

	// materializeDeferredTranspose & materializeInputs with deferredTranspose whose srcHost is already on CPU.
	evalPlan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "src"},
			{Name: "dt"},
			{Name: "out", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
			{Name: "bad_shape"},
		},
		lifetimes: &valueLifetimes{
			owners:  []int{0, 1, 2, 3},
			pinned:  make([]bool, 4),
			members: [][]int{{0}, {1}, {2}, {3}},
		},
	}

	eval, err := newEvaluation(context.Background(), evalPlan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	m := newMetalEvaluation(context.Background(), p, newMetalCache(nil), len(evalPlan.values))
	m.shapes[1] = []int64{3, 2}
	m.deferredTransposes = map[int]deferredTranspose{
		1: {
			srcIdx: 0,
			perm:   []int64{1, 0},
		},
	}

	if err = m.materializeInputs(eval, operators.Step{Inputs: []int{1}}); err != nil {
		t.Fatalf("materializeInputs(deferred) = %v", err)
	}

	if eval.storage.values[1] == nil || !slices.Equal(eval.storage.values[1].Shape(), []int64{3, 2}) {
		t.Fatalf("materialized deferred transpose = %v", eval.storage.values[1])
	}

	// tryShape bytes limit.
	eval.plan.limits.MaxTensorBytes = 4
	m.values[0] = &gpu.Tensor{}
	m.shapes[0] = []int64{2, 3}
	if handled, sErr := m.tryShape(eval, operators.Step{Operator: "Shape", Inputs: []int{0}, Outputs: []int{2}}); !handled || !errors.Is(sErr, ErrLimit) {
		t.Fatalf("tryShape bytes limit = (%v, %v)", handled, sErr)
	}

	eval.plan.limits.MaxTensorBytes = 1 << 20

	// Extra tryGather with outer > 1 and valid normIndices (runs lines 1412-1421 before ensureDeviceInput).
	eval.storage.values[3] = mustTensorI64(t, []int64{1}, []int64{-1})
	if handled, gErr := m.tryGather(eval, operators.Step{Operator: "Gather", Axis: 1, Inputs: []int{0, 3}, Outputs: []int{2}}); !handled || gErr == nil {
		t.Fatalf("tryGather outer>1 = (%v, %v)", handled, gErr)
	}

	// Extra tryConv / tryPool2D geometry fits Int32 false branches.
	if conv2DGeometryFitsInt32([]int64{1, 1, 4, 4}, []int64{1, 1, math.MaxInt32 + 1, 1}, []int64{1, 1, 2, 2}, gpu.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}}) {
		t.Fatal("expected conv2DGeometryFitsInt32 false on overflow")
	}

	// Extra resolveMetalSplitMeta & resolveSingleAxisSlicePlan & resolveSingleReduceMeanAxis false branches.
	if _, _, _, ok := resolveMetalSplitMeta(eval, operators.Step{Operator: "Split", SchemaVersion: 18, NumOutputsSet: true, NumOutputs: 1, Inputs: []int{0, 3}, Outputs: []int{2}}, []int64{2, 3}); ok {
		t.Fatal("expected Split-18 both input and num_outputs false")
	}

	if _, _, _, ok := resolveMetalSplitMeta(eval, operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 1, Split: []int64{0, 3}, SplitSet: true, Inputs: []int{0}, Outputs: []int{2, 2}}, []int64{2, 3}); ok {
		t.Fatal("expected zero split size false")
	}

	if _, _, ok := resolveContiguousReduceMeanAxes(eval, operators.Step{Operator: "ReduceMean", SchemaVersion: 18, Inputs: []int{0, 3}}, 2); !ok {
		t.Fatal("expected ReduceMean-18 single axis true")
	}

	if outSh, _, isZero, ok := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 3, 3, 3, 3}}, []int64{2, 3}); !ok || !isZero || !slices.Equal(outSh, []int64{2, 0}) {
		t.Fatalf("expected Slice empty outShape zero-element plan, got (%v, %v, %v)", outSh, isZero, ok)
	}
}

func TestMetalGauntlet5PureGoCoverage(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	plan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "x2x3x4", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "x0", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "x_scalar", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "i64_v", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "axes_1d", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "axes_2d", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "axes_empty", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "axes_dup", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "axes_oob", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "exp_half", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "exp_one", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "exp_two", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "exp_three", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "exp_vec2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "s_starts", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "s_ends", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "s_axes", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "s_steps", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "s_multi_starts", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "s_multi_ends", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "out_ok", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "out_bad", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
			{Name: "empty"},
		},
		lifetimes: &valueLifetimes{
			owners:  make([]int, 23),
			pinned:  make([]bool, 23),
			members: make([][]int, 23),
		},
	}

	for i := range 23 {
		plan.lifetimes.owners[i] = i
		plan.lifetimes.members[i] = []int{i}
	}

	eval, err := newEvaluation(context.Background(), plan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = mustTensorF32(t, []int64{2, 3, 4}, make([]float32, 24))
	eval.storage.values[1] = mustTensorF32(t, []int64{0, 2}, nil)
	eval.storage.values[2] = mustTensorF32(t, nil, []float32{3})
	eval.storage.values[3] = mustTensorI64(t, []int64{2}, []int64{0, 1})
	eval.storage.values[4] = mustTensorI64(t, []int64{2}, []int64{0, -1})
	eval.storage.values[5] = mustTensorI64(t, []int64{1, 1}, []int64{0})
	eval.storage.values[6] = mustTensorI64(t, []int64{0}, nil)
	eval.storage.values[7] = mustTensorI64(t, []int64{2}, []int64{1, 1})
	eval.storage.values[8] = mustTensorI64(t, []int64{1}, []int64{9})
	eval.storage.values[9] = mustTensorF32(t, []int64{1}, []float32{0.5})
	eval.storage.values[10] = mustTensorF32(t, []int64{1}, []float32{1.0})
	eval.storage.values[11] = mustTensorF32(t, []int64{1}, []float32{2.0})
	eval.storage.values[12] = mustTensorF32(t, []int64{1}, []float32{3.0})
	eval.storage.values[13] = mustTensorF32(t, []int64{2}, []float32{2.0, 2.0})
	eval.storage.values[14] = mustTensorI64(t, []int64{1}, []int64{-3})
	eval.storage.values[15] = mustTensorI64(t, []int64{1}, []int64{-1})
	eval.storage.values[16] = mustTensorI64(t, []int64{1}, []int64{-2})
	eval.storage.values[17] = mustTensorI64(t, []int64{1}, []int64{2})
	eval.storage.values[18] = mustTensorI64(t, []int64{2}, []int64{0, 0})
	eval.storage.values[19] = mustTensorI64(t, []int64{2}, []int64{1, 2})

	mp := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal},
		weights:                make(map[int]*gpu.Tensor),
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           make(map[int]int),
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		fusedConvActStep:       map[int]int{1: 0},
		scalarFloat32Constants: map[int]float32{2: 0.5, 22: 3.0},
	}

	m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), len(plan.values))
	m.fusedConvActRan = map[int]bool{0: true}

	// 1. float32InputShape & nonEmptyGPUShape.
	if _, ok := m.float32InputShape(eval, 3); ok {
		t.Fatal("expected non-float32 float32InputShape false")
	}

	if _, ok := m.float32InputShape(eval, 1); ok {
		t.Fatal("expected zero-dim float32InputShape false")
	}

	if _, ok := m.float32InputShape(eval, 2); ok {
		t.Fatal("expected host-only scalar float32InputShape false")
	}

	if sh, ok := m.float32InputShape(eval, 0); !ok || !slices.Equal(sh, []int64{2, 3, 4}) {
		t.Fatalf("float32InputShape(0) = (%v, %v)", sh, ok)
	}

	m.values[2] = &gpu.Tensor{}
	if sh, ok := m.float32InputShape(eval, 2); !ok || len(sh) != 0 {
		t.Fatalf("float32InputShape(gpu scalar) = (%v, %v)", sh, ok)
	}

	m.values[2] = nil
	if !slices.Equal(nonEmptyGPUShape(nil), []int64{1}) || !slices.Equal(nonEmptyGPUShape([]int64{2, 3}), []int64{2, 3}) {
		t.Fatal("nonEmptyGPUShape mismatch")
	}

	// 2. resolveReduceSumAxes, reducedStepShape, planReduceSum.
	if axes, ok := resolveReduceSumAxes(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 11, Axes: []int64{0, -1}}); !ok || !slices.Equal(axes, []int64{0, -1}) {
		t.Fatalf("resolveReduceSumAxes(v11) = (%v, %v)", axes, ok)
	}

	if axes, ok := resolveReduceSumAxes(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0}}); !ok || axes != nil {
		t.Fatalf("resolveReduceSumAxes(v13 no axes input) = (%v, %v)", axes, ok)
	}

	if axes, ok := resolveReduceSumAxes(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 4}}); !ok || !slices.Equal(axes, []int64{0, -1}) {
		t.Fatalf("resolveReduceSumAxes(v13 tensor) = (%v, %v)", axes, ok)
	}

	for _, badAxesIdx := range []int{22, 0, 5} {
		if _, ok := resolveReduceSumAxes(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, badAxesIdx}}); ok {
			t.Fatalf("expected resolveReduceSumAxes(idx=%d) false", badAxesIdx)
		}
	}

	if !slices.Equal(reducedStepShape([]int64{2, 3, 4}, 1, true), []int64{2, 1, 4}) ||
		!slices.Equal(reducedStepShape([]int64{4}, 0, false), []int64{1}) ||
		!slices.Equal(reducedStepShape([]int64{2, 3, 4}, 1, false), []int64{2, 4}) {
		t.Fatal("reducedStepShape mismatch")
	}

	// Multi-axis descending order with KeepDims=false.
	outSh, rSteps, ok := planReduceSum(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 4}, KeepDims: false}, []int64{2, 3, 4})
	if !ok || !slices.Equal(outSh, []int64{3}) || len(rSteps) != 2 ||
		rSteps[0].axis != 2 || !slices.Equal(rSteps[0].nextShape, []int64{2, 3}) ||
		rSteps[1].axis != 0 || !slices.Equal(rSteps[1].nextShape, []int64{3}) {
		t.Fatalf("planReduceSum multi-axis = (%v, %+v, %v)", outSh, rSteps, ok)
	}

	// KeepDims=true and opset < 13.
	outSh, rSteps, ok = planReduceSum(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 11, Axes: []int64{-1}, KeepDims: true}, []int64{2, 3, 4})
	if !ok || !slices.Equal(outSh, []int64{2, 3, 1}) || len(rSteps) != 1 ||
		rSteps[0].axis != 2 || !slices.Equal(rSteps[0].nextShape, []int64{2, 3, 1}) {
		t.Fatalf("planReduceSum keepdims = (%v, %+v, %v)", outSh, rSteps, ok)
	}

	// Empty axes with noop_with_empty_axes=true vs false.
	outSh, rSteps, ok = planReduceSum(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 6}, NoopWithEmptyAxes: true}, []int64{2, 3, 4})
	if !ok || !slices.Equal(outSh, []int64{2, 3, 4}) || len(rSteps) != 1 || rSteps[0].axis != -1 || !slices.Equal(rSteps[0].nextShape, []int64{2, 3, 4}) {
		t.Fatalf("planReduceSum noop empty = (%v, %+v, %v)", outSh, rSteps, ok)
	}

	outSh, rSteps, ok = planReduceSum(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 6}, NoopWithEmptyAxes: false, KeepDims: false}, []int64{2, 3})
	if !ok || len(outSh) != 0 || len(rSteps) != 2 ||
		rSteps[0].axis != 1 || !slices.Equal(rSteps[0].nextShape, []int64{2}) ||
		rSteps[1].axis != 0 || !slices.Equal(rSteps[1].nextShape, []int64{1}) {
		t.Fatalf("planReduceSum empty reduce-all = (%v, %+v, %v)", outSh, rSteps, ok)
	}

	// Rank-0 scalar with empty axes -> noop; with non-empty axes -> false.
	if outSh, rSteps, ok = planReduceSum(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{2, 6}}, nil); !ok || len(outSh) != 0 || len(rSteps) != 1 || rSteps[0].axis != -1 || !slices.Equal(rSteps[0].nextShape, []int64{1}) {
		t.Fatalf("planReduceSum scalar empty = (%v, %+v, %v)", outSh, rSteps, ok)
	}

	if _, _, ok = planReduceSum(eval, operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{2, 4}}, nil); ok {
		t.Fatal("expected planReduceSum scalar non-empty axes false")
	}

	// Duplicate, out-of-range, and invalid axes tensor.
	for _, tc := range []struct {
		step operators.Step
	}{
		{operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 7}}},
		{operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 8}}},
		{operators.Step{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 5}}},
	} {
		if _, _, ok = planReduceSum(eval, tc.step, []int64{2, 3, 4}); ok {
			t.Fatalf("expected planReduceSum(%+v) false", tc.step)
		}
	}

	// 3. resolveSupportedPowExponent.
	for _, tc := range []struct {
		expIdx int
		rank   int
		want   float32
		wantOK bool
	}{
		{2, 0, 0.5, true},
		{9, 2, 0.5, true},
		{10, 2, 1.0, true},
		{11, 2, 2.0, true},
		{9, 0, 0, false},
		{12, 2, 0, false},
		{13, 2, 0, false},
		{20, 2, 0, false},
		{22, 2, 0, false},
	} {
		got, gotOK := m.resolveSupportedPowExponent(eval, tc.expIdx, tc.rank)
		if gotOK != tc.wantOK || (gotOK && got != tc.want) {
			t.Fatalf("resolveSupportedPowExponent(%d, %d) = (%v, %v), want (%v, %v)", tc.expIdx, tc.rank, got, gotOK, tc.want, tc.wantOK)
		}
	}

	// 4. canUseMetalSliceAxis & resolveMultiAxisSlicePlan.
	if !canUseMetalSliceAxis(6, 0, 1) || canUseMetalSliceAxis(7, 0, 1) ||
		canUseMetalSliceAxis(3, math.MaxInt32+1, 1) || canUseMetalSliceAxis(3, 0, math.MinInt32-1) {
		t.Fatal("canUseMetalSliceAxis mismatch")
	}

	// outer > 1, step != 1, negative starts/ends/axes.
	if sOut, active, isZero, sOK := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 14, 15, 16, 17}}, []int64{2, 3, 4}); !sOK || isZero || len(active) != 1 || active[0].axis != 1 || active[0].start != 0 || active[0].step != 2 || !slices.Equal(sOut, []int64{2, 1, 4}) {
		t.Fatalf("resolveMultiAxisSlicePlan(outer>1, step=2) = (%v, %v, %v, %v)", sOut, active, isZero, sOK)
	}

	// Rank > 6 with outer > 1 rejected; rank > 6 with outer == 1 accepted.
	eval.storage.values[14] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[15] = mustTensorI64(t, []int64{1}, []int64{1})
	eval.storage.values[16] = mustTensorI64(t, []int64{1}, []int64{1})
	if _, _, _, sOK := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 14, 15, 16}}, []int64{2, 2, 2, 2, 2, 2, 2}); sOK {
		t.Fatal("expected rank>6 outer>1 Slice false")
	}

	if sOut, active, _, sOK := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 14, 15, 16}}, []int64{1, 2, 2, 2, 2, 2, 2}); !sOK || len(active) != 1 || active[0].axis != 1 || !slices.Equal(sOut, []int64{1, 1, 2, 2, 2, 2, 2}) {
		t.Fatalf("expected rank>6 outer==1 Slice true, got (%v, %v, %v)", sOut, active, sOK)
	}

	// Multi-axis slice accepted on rank <= 6, rejected on rank > 6.
	if sOut, active, isZero, sOK := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 18, 19}}, []int64{2, 3, 4}); !sOK || isZero || len(active) != 2 || !slices.Equal(sOut, []int64{1, 2, 4}) {
		t.Fatalf("expected multi-axis Slice accepted, got (%v, %v, %v, %v)", sOut, active, isZero, sOK)
	}

	if _, _, _, sOK := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 18, 19}}, []int64{2, 3, 4, 1, 1, 1, 1}); sOK {
		t.Fatal("expected rank>6 multi-axis Slice false")
	}

	// Zero-length slice accepted as zero-element plan.
	eval.storage.values[15] = mustTensorI64(t, []int64{1}, []int64{0})
	if sOut, active, isZero, sOK := resolveMultiAxisSlicePlan(eval, operators.Step{Operator: "Slice", Inputs: []int{0, 14, 15, 16}}, []int64{2, 3, 4}); !sOK || !isZero || len(active) != 0 || !slices.Equal(sOut, []int64{2, 0, 4}) {
		t.Fatalf("expected zero-length Slice zero-element plan, got (%v, %v, %v, %v)", sOut, active, isZero, sOK)
	}

	// 5. tryStep pre-device fallbacks, ErrLimit, and nil-device errors for Abs/Exp/Erf, ReduceSum, Pow, Slice.
	eval.storage.values[15] = mustTensorI64(t, []int64{1}, []int64{2})
	fallbackSteps := []operators.Step{
		{Operator: "Abs", Inputs: []int{2}, Outputs: []int{20}},
		{Operator: "Exp", Inputs: []int{3}, Outputs: []int{20}},
		{Operator: "Erf", Inputs: []int{1}, Outputs: []int{20}},
		{Operator: "ReduceSum", Inputs: []int{}, Outputs: []int{20}},
		{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{3, 4}, Outputs: []int{20}},
		{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 8}, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{0}, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{3, 9}, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{0, 12}, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{0, 13}, Outputs: []int{20}},
		{Operator: "Slice", Inputs: []int{0, 14}, Outputs: []int{20}},
		{Operator: "Slice", Inputs: []int{0, 14, 15, 14, 14}, Outputs: []int{20}},
	}

	for _, step := range fallbackSteps {
		handled, stepErr := m.tryStep(eval, step)
		if handled || stepErr != nil {
			t.Fatalf("tryStep(%s) fallback = (%v, %v), want (false, nil)", step.Operator, handled, stepErr)
		}
	}

	// Fused Conv+Act shape error branch.
	m.values[0] = &gpu.Tensor{}
	m.shapes[0] = []int64{2, 3, 4}
	if handled, fErr := m.tryStep(eval, operators.Step{Index: 1, Operator: "Abs", Inputs: []int{0}, Outputs: []int{21}}); !handled || !errors.Is(fErr, ErrInvalidModel) {
		t.Fatalf("tryActivation fused shape err = (%v, %v)", handled, fErr)
	}

	m.values[0] = nil
	m.shapes[0] = nil

	// Reserve ErrLimit paths.
	eval.budget.limits.MaxTensorBytes = 2
	limitSteps := []operators.Step{
		{Operator: "Abs", Inputs: []int{0}, Outputs: []int{20}},
		{Operator: "Exp", Inputs: []int{0}, Outputs: []int{20}},
		{Operator: "Erf", Inputs: []int{0}, Outputs: []int{20}},
		{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 4}, Outputs: []int{20}},
		{Operator: "ReduceSum", SchemaVersion: 13, Inputs: []int{0, 6}, NoopWithEmptyAxes: true, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{0, 9}, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{0, 10}, Outputs: []int{20}},
		{Operator: "Pow", Inputs: []int{0, 11}, Outputs: []int{20}},
		{Operator: "Slice", Inputs: []int{0, 14, 15, 16, 17}, Outputs: []int{20}},
	}

	for _, step := range limitSteps {
		handled, lErr := m.tryStep(eval, step)
		if !handled || !errors.Is(lErr, ErrLimit) {
			t.Fatalf("tryStep(%s) reserve = (%v, %v), want (true, ErrLimit)", step.Operator, handled, lErr)
		}
	}

	// Nil-device error paths after pure-Go validation passes.
	eval.budget.limits.MaxTensorBytes = 1 << 20
	for _, step := range limitSteps {
		handled, dErr := m.tryStep(eval, step)
		if !handled || dErr == nil {
			t.Fatalf("tryStep(%s) nil device = (%v, %v), want (true, error)", step.Operator, handled, dErr)
		}
	}

	// Resident dummy GPU tensor exercises ensureDeviceInput fast path into ensureDType error.
	m.values[0] = &gpu.Tensor{}
	m.shapes[0] = []int64{2, 3, 4}
	for _, step := range limitSteps {
		handled, dErr := m.tryStep(eval, step)
		if !handled || dErr == nil {
			t.Fatalf("tryStep(%s) resident nil device = (%v, %v), want (true, error)", step.Operator, handled, dErr)
		}
	}
}

func TestMetalPlanFP16MaskPreservation(t *testing.T) {
	t.Run("computeActivationFloat32Needs_preserves_extreme_mask_and_int32_rescale", func(t *testing.T) {
		extremeConst := graph.NewConstant("ext", mustTensorF32(t, []int64{1}, []float32{-math.MaxFloat32}))
		normalConst := graph.NewConstant("norm", mustTensorF32(t, []int64{1}, []float32{0.125}))
		if !hasFloat16OverflowValue([]float32{-math.MaxFloat32}) || hasFloat16OverflowValue([]float32{65504.0, -100.0}) {
			t.Fatalf("hasFloat16OverflowValue boundary mismatch")
		}

		p := &metalPlan{
			options:            ExecutionOptions{Device: DeviceMetal, ActivationPrecision: ActivationFloat16},
			foldedBNStep:       make(map[int]int),
			foldedConvs:        make(map[int]foldedConv),
			fusedTransposeStep: make(map[int]fusedTransposeInfo),
			weights:            make(map[int]*gpu.Tensor),
		}
		values := make([]operators.Value, 16)
		consts := make([]*graph.Constant, 16)
		consts[1] = extremeConst
		consts[11] = normalConst

		steps := []operators.Step{
			{Index: 0, Operator: "ConstantOfShape", FillType: Float32, FillFloat32: -math.MaxFloat32, Inputs: []int{0}, Outputs: []int{2}},
			{Index: 1, Operator: "Mul", Inputs: []int{2, 3}, Outputs: []int{4}},
			{Index: 2, Operator: "Unsqueeze", Inputs: []int{4}, Outputs: []int{5}},
			{Index: 3, Operator: "Expand", Inputs: []int{5}, Outputs: []int{6}},
			{Index: 4, Operator: "Add", Inputs: []int{6, 1}, Outputs: []int{7}},
			{Index: 5, Operator: "MatMulInteger", Inputs: []int{8, 9}, Outputs: []int{10}},
			{Index: 6, Operator: "Cast", CastTo: Float32, Inputs: []int{10}, Outputs: []int{12}},
			{Index: 7, Operator: "Mul", Inputs: []int{12, 11}, Outputs: []int{13}},
			{Index: 8, Operator: "Where", Inputs: []int{14, 7, 11}, Outputs: []int{15}},
		}

		needs, stepNeeds := p.computeActivationFloat32Needs(values, steps, consts)
		for _, idx := range []int{1, 2, 3, 4, 5, 6, 7, 12, 15} {
			if !needs[idx] {
				t.Fatalf("expected needs[%d]=true, got false", idx)
			}
		}

		for _, sIdx := range []int{1, 2, 3, 4, 7} {
			if !stepNeeds[sIdx] {
				t.Fatalf("expected stepNeeds[%d]=true, got false", sIdx)
			}
		}

		p.stepNeedsFloat32 = stepNeeds
		m := newMetalEvaluation(context.Background(), p, newMetalCache(nil), len(values))
		if got := m.stepActivationDType(1); got != gpu.Float32 {
			t.Fatalf("stepActivationDType(1) = %v, want Float32", got)
		}

		if got := m.stepActivationDType(99); got != gpu.Float16 {
			t.Fatalf("stepActivationDType(99) = %v, want Float16", got)
		}
	})
}

func TestMetalPlanSDPAFusionLongSequenceAndHeadDimLimits(t *testing.T) {
	fixed := func(v int64) graph.Dimension {
		return graph.Dimension{Kind: graph.FixedDimension, Value: v}
	}
	sym := func(name string) graph.Dimension {
		return graph.Dimension{Kind: graph.SymbolicDimension, Symbol: name}
	}
	f32Info := func(dims ...graph.Dimension) graph.ValueInfo {
		return graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: dims}
	}

	if !sdpaSupportsDims(197, 64, 64) || !sdpaSupportsDims(1500, 128, 128) || !sdpaSupportsDims(64, 192, 192) {
		t.Fatal("sdpaSupportsDims rejected supported dimensions")
	}
	if sdpaSupportsDims(0, 64, 64) || sdpaSupportsDims(65, 129, 64) || sdpaSupportsDims(65, 64, 192) || sdpaSupportsDims(32, 257, 64) || sdpaSupportsDims(32, 64, 257) {
		t.Fatal("sdpaSupportsDims accepted unsupported dimensions")
	}

	makePlan := func() *metalPlan {
		return &metalPlan{
			options:                   ExecutionOptions{Device: DeviceMetal},
			weights:                   make(map[int]*gpu.Tensor),
			transposedWeights:         make(map[int]*gpu.Tensor),
			foldedConvs:               make(map[int]foldedConv),
			foldedBNStep:              make(map[int]int),
			fusedTransposeStep:        make(map[int]fusedTransposeInfo),
			fusedMatMulStep:           make(map[int]int),
			fusedSDPA:                 make(map[int]fusedSDPAInfo),
			fusedSDPASkip:             make(map[int]int),
			fusedSDPAFinal:            make(map[int]int),
			fusedSDPATransposeSkip:    make(map[int]int),
			fusedSDPATransposeRewrite: make(map[int][]int64),
			scalarFloat32Constants:    map[int]float32{3: 8.0},
		}
	}

	runDetect := func(qInfo, rawKInfo, ktInfo, vInfo graph.ValueInfo, perm []int64) *metalPlan {
		p := makePlan()
		values := []operators.Value{
			{Name: "q", Input: true, Info: qInfo},
			{Name: "raw_k", Input: true, Info: rawKInfo},
			{Name: "v", Input: true, Info: vInfo},
			{Name: "scale", Default: graph.NewConstant("scale", mustTensorF32(t, nil, []float32{8.0}))},
			{Name: "kt", Producer: 0, Info: ktInfo},
			{Name: "scores", Producer: 1},
			{Name: "scaled", Producer: 2},
			{Name: "probs", Producer: 3},
			{Name: "out", Producer: 4},
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Transpose", Inputs: []int{1}, Outputs: []int{4}, Permutation: perm, PermutationSet: true},
			{Index: 1, Operator: "MatMul", Inputs: []int{0, 4}, Outputs: []int{5}},
			{Index: 2, Operator: "Div", Inputs: []int{5, 3}, Outputs: []int{6}},
			{Index: 3, Operator: "Softmax", Axis: -1, Inputs: []int{6}, Outputs: []int{7}},
			{Index: 4, Operator: "MatMul", Inputs: []int{7, 2}, Outputs: []int{8}},
		}
		lifetimes := &valueLifetimes{
			owners:    []int{0, 1, 2, 3, 4, 5, 6, 7, 8},
			consumers: []int{1, 1, 1, 1, 1, 1, 1, 1, 0},
			pinned:    make([]bool, 9),
		}
		p.detectFusedSDPA(values, steps, lifetimes, map[string]int{"out": 8})
		return p
	}

	t.Run("seqQ_197_headDim_64_rewrites_vit_transpose", func(t *testing.T) {
		p := runDetect(
			f32Info(fixed(1), fixed(12), fixed(197), fixed(64)),
			f32Info(fixed(1), fixed(197), fixed(12), fixed(64)),
			f32Info(fixed(1), fixed(12), fixed(64), fixed(197)),
			f32Info(fixed(1), fixed(12), fixed(197), fixed(64)),
			[]int64{0, 2, 3, 1},
		)
		info, ok := p.fusedSDPA[1]
		if !ok || info.kNeedsTrans {
			t.Fatalf("expected fused SDPA with kNeedsTrans=false, got ok=%v info=%+v", ok, info)
		}
		if got := p.fusedSDPATransposeRewrite[0]; !slices.Equal(got, []int64{0, 2, 1, 3}) {
			t.Fatalf("fusedSDPATransposeRewrite[0] = %v, want [0 2 1 3]", got)
		}
	})

	t.Run("dynamic_seqQ_headDim_64_skips_0132_transpose", func(t *testing.T) {
		p := runDetect(
			f32Info(sym("B"), fixed(6), sym("S"), fixed(64)),
			f32Info(sym("B"), fixed(6), sym("S"), fixed(64)),
			f32Info(sym("B"), fixed(6), fixed(64), sym("S")),
			f32Info(sym("B"), fixed(6), sym("S"), fixed(64)),
			[]int64{0, 1, 3, 2},
		)
		info, ok := p.fusedSDPA[1]
		if !ok || info.kNeedsTrans {
			t.Fatalf("expected fused SDPA with kNeedsTrans=false, got ok=%v info=%+v", ok, info)
		}
		if _, skipped := p.fusedSDPATransposeSkip[0]; !skipped {
			t.Fatal("expected fusedSDPATransposeSkip for dynamic seqQ with headDim <= 128")
		}
	})

	t.Run("seqQ_gt_64_and_headDim_gt_128_falls_back", func(t *testing.T) {
		p := runDetect(
			f32Info(fixed(1), fixed(4), fixed(128), fixed(192)),
			f32Info(fixed(1), fixed(4), fixed(128), fixed(192)),
			f32Info(fixed(1), fixed(4), fixed(192), fixed(128)),
			f32Info(fixed(1), fixed(4), fixed(128), fixed(192)),
			[]int64{0, 1, 3, 2},
		)
		if len(p.fusedSDPA) != 0 || len(p.fusedSDPATransposeSkip) != 0 {
			t.Fatalf("expected fallback for seqQ>64 && headDim>128, got fusedSDPA=%d trSkip=%d", len(p.fusedSDPA), len(p.fusedSDPATransposeSkip))
		}
	})

	t.Run("seqQ_le_64_and_headDim_gt_128_fuses", func(t *testing.T) {
		p := runDetect(
			f32Info(fixed(1), fixed(4), fixed(32), fixed(192)),
			f32Info(fixed(1), fixed(4), fixed(32), fixed(192)),
			f32Info(fixed(1), fixed(4), fixed(192), fixed(32)),
			f32Info(fixed(1), fixed(4), fixed(32), fixed(192)),
			[]int64{0, 1, 3, 2},
		)
		info, ok := p.fusedSDPA[1]
		if !ok || info.kNeedsTrans {
			t.Fatalf("expected fused SDPA for seqQ<=64 && headDim<=256, got ok=%v info=%+v", ok, info)
		}
	})

	t.Run("headDim_gt_256_or_mismatched_heads_guards", func(t *testing.T) {
		pTooBig := runDetect(
			f32Info(fixed(1), fixed(4), fixed(16), fixed(260)),
			f32Info(fixed(1), fixed(4), fixed(16), fixed(260)),
			f32Info(fixed(1), fixed(4), fixed(260), fixed(16)),
			f32Info(fixed(1), fixed(4), fixed(16), fixed(260)),
			[]int64{0, 1, 3, 2},
		)
		if len(pTooBig.fusedSDPA) != 0 {
			t.Fatalf("expected no SDPA fusion for headDim=260, got %d", len(pTooBig.fusedSDPA))
		}

		pValTooBig := runDetect(
			f32Info(fixed(1), fixed(4), fixed(16), fixed(64)),
			f32Info(fixed(1), fixed(4), fixed(16), fixed(64)),
			f32Info(fixed(1), fixed(4), fixed(64), fixed(16)),
			f32Info(fixed(1), fixed(4), fixed(16), fixed(260)),
			[]int64{0, 1, 3, 2},
		)
		if len(pValTooBig.fusedSDPA) != 0 {
			t.Fatalf("expected no SDPA fusion for valDim=260, got %d", len(pValTooBig.fusedSDPA))
		}

		pMismatch := runDetect(
			f32Info(fixed(1), fixed(8), fixed(128), fixed(64)),
			f32Info(fixed(1), fixed(2), fixed(128), fixed(64)),
			f32Info(fixed(1), fixed(2), fixed(64), fixed(128)),
			f32Info(fixed(1), fixed(8), fixed(128), fixed(64)),
			[]int64{0, 1, 3, 2},
		)
		if info, ok := pMismatch.fusedSDPA[1]; !ok || !info.kNeedsTrans || len(pMismatch.fusedSDPATransposeSkip) != 0 {
			t.Fatalf("expected mismatched heads not to skip K transpose, got ok=%v info=%+v trSkip=%d", ok, info, len(pMismatch.fusedSDPATransposeSkip))
		}

		pBatchMismatch := runDetect(
			f32Info(fixed(2), fixed(4), fixed(128), fixed(64)),
			f32Info(fixed(1), fixed(4), fixed(128), fixed(64)),
			f32Info(fixed(1), fixed(4), fixed(64), fixed(128)),
			f32Info(fixed(2), fixed(4), fixed(128), fixed(64)),
			[]int64{0, 1, 3, 2},
		)
		if info, ok := pBatchMismatch.fusedSDPA[1]; !ok || !info.kNeedsTrans || len(pBatchMismatch.fusedSDPATransposeSkip) != 0 {
			t.Fatalf("expected mismatched batch not to skip K transpose, got ok=%v info=%+v trSkip=%d", ok, info, len(pBatchMismatch.fusedSDPATransposeSkip))
		}
	})

	t.Run("tryFusedSDPAStart_runtime_dim_guards_and_accept", func(t *testing.T) {
		p := makePlan()
		limits, err := (Limits{}).normalized()
		if err != nil {
			t.Fatal(err)
		}

		values := make([]operators.Value, 4)
		ep := &executionPlan{
			limits: limits,
			values: values,
			lifetimes: &valueLifetimes{
				owners:  []int{0, 1, 2, 3},
				pinned:  make([]bool, 4),
				members: [][]int{{0}, {1}, {2}, {3}},
			},
		}
		eval, err := newEvaluation(context.Background(), ep)
		if err != nil {
			t.Fatal(err)
		}

		m := newMetalEvaluation(context.Background(), p, newMetalCache(nil), len(values))
		dummy := &gpu.Tensor{}
		m.values[0], m.values[1], m.values[2] = dummy, dummy, dummy

		info := fusedSDPAInfo{mm1StepIndex: 1, rank: 4, qIndex: 0, kIndex: 1, vIndex: 2, scale: 0.125}

		// Runtime fallback when seqQ > 64 and headDim > 128.
		m.shapes[0] = []int64{1, 4, 128, 192}
		m.shapes[1] = []int64{1, 4, 128, 192}
		m.shapes[2] = []int64{1, 4, 128, 192}
		if handled, err := m.tryFusedSDPAStart(eval, info); handled || err != nil {
			t.Fatalf("tryFusedSDPAStart(seqQ=128,D=192) = (%v, %v), want (false, nil)", handled, err)
		}

		// Runtime fallback when V seqK mismatches K seqK.
		m.shapes[0] = []int64{1, 4, 128, 64}
		m.shapes[1] = []int64{1, 4, 128, 64}
		m.shapes[2] = []int64{1, 4, 64, 64}
		if handled, err := m.tryFusedSDPAStart(eval, info); handled || err != nil {
			t.Fatalf("tryFusedSDPAStart(V seqK mismatch) = (%v, %v), want (false, nil)", handled, err)
		}

		// Runtime accept passes sdpaSupportsDims when seqQ > 64 and headDim <= 128, valDim <= 128,
		// reaching Metal dispatch (which errors on nil device in CPU-only test runs).
		m.shapes[0] = []int64{1, 4, 197, 64}
		m.shapes[1] = []int64{1, 4, 197, 64}
		m.shapes[2] = []int64{1, 4, 197, 64}
		if handled, err := m.tryFusedSDPAStart(eval, info); !handled || err == nil {
			t.Fatalf("tryFusedSDPAStart(seqQ=197,D=64) = (%v, %v), want (true, nil-device error)", handled, err)
		}
	})
}

func TestMetalRank3SDPADetectionAndPureGoHelpers(t *testing.T) {
	fixed := func(v int64) graph.Dimension { return graph.Dimension{Kind: graph.FixedDimension, Value: v} }
	sym := func(name string) graph.Dimension { return graph.Dimension{Kind: graph.SymbolicDimension, Symbol: name} }
	f32Info := func(dims ...graph.Dimension) graph.ValueInfo {
		return graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: dims}
	}

	makePlan := func() *metalPlan {
		return &metalPlan{
			options:                   ExecutionOptions{Device: DeviceMetal},
			weights:                   make(map[int]*gpu.Tensor),
			transposedWeights:         make(map[int]*gpu.Tensor),
			foldedConvs:               make(map[int]foldedConv),
			foldedBNStep:              make(map[int]int),
			fusedTransposeStep:        make(map[int]fusedTransposeInfo),
			fusedMatMulStep:           make(map[int]int),
			fusedSDPA:                 make(map[int]fusedSDPAInfo),
			fusedSDPASkip:             make(map[int]int),
			fusedSDPAFinal:            make(map[int]int),
			fusedSDPATransposeSkip:    make(map[int]int),
			fusedSDPATransposeRewrite: make(map[int][]int64),
			scalarFloat32Constants:    map[int]float32{3: 0.125},
		}
	}

	t.Run("rank3_unmasked_prescaled_and_transpose_bypass", func(t *testing.T) {
		p := makePlan()
		values := []operators.Value{
			{Name: "q", Input: true, Info: f32Info(fixed(12), fixed(50), fixed(64))},
			{Name: "raw_k", Input: true, Info: f32Info(fixed(12), fixed(50), fixed(64))},
			{Name: "v", Input: true, Info: f32Info(fixed(12), fixed(50), fixed(64))},
			{Name: "kt", Producer: 0, Info: f32Info(fixed(12), fixed(64), fixed(50))},
			{Name: "scores", Producer: 1},
			{Name: "probs", Producer: 2},
			{Name: "out", Producer: 3},
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Transpose", Inputs: []int{1}, Outputs: []int{3}, Permutation: []int64{0, 2, 1}, PermutationSet: true},
			{Index: 1, Operator: "MatMul", Inputs: []int{0, 3}, Outputs: []int{4}},
			{Index: 2, Operator: "Softmax", Axis: -1, Inputs: []int{4}, Outputs: []int{5}},
			{Index: 3, Operator: "MatMul", Inputs: []int{5, 2}, Outputs: []int{6}},
		}
		lt := &valueLifetimes{owners: []int{0, 1, 2, 3, 4, 5, 6}, consumers: []int{1, 1, 1, 1, 1, 1, 0}, pinned: make([]bool, 7)}
		p.detectFusedSDPA(values, steps, lt, map[string]int{"out": 6})

		info, ok := p.fusedSDPA[1]
		if !ok || info.rank != 3 || info.scale != 1.0 || info.kNeedsTrans || len(info.maskSteps) != 0 || len(info.reshapeSteps) != 0 {
			t.Fatalf("unexpected rank3 unmasked SDPA info: ok=%v info=%+v", ok, info)
		}
		if _, skipped := p.fusedSDPATransposeSkip[0]; !skipped {
			t.Fatal("expected Transpose([0,2,1]) to be skipped")
		}
	})

	t.Run("rank3_clip_text_double_reshaped_masks_and_axis2", func(t *testing.T) {
		p := makePlan()
		values := []operators.Value{
			{Name: "q", Input: true, Info: f32Info(sym("BH"), fixed(77), fixed(64))},
			{Name: "raw_k", Input: true, Info: f32Info(sym("BH"), fixed(77), fixed(64))},
			{Name: "v", Input: true, Info: f32Info(sym("BH"), fixed(77), fixed(64))},
			{Name: "scale", Default: graph.NewConstant("scale", mustTensorF32(t, nil, []float32{0.125}))},
			{Name: "kt", Producer: 0, Info: f32Info(sym("BH"), fixed(64), fixed(77))},
			{Name: "scores", Producer: 1},
			{Name: "scaled", Producer: 2},
			{Name: "s4_1", Input: true, Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(4)}}},
			{Name: "r6", Producer: 3, Info: f32Info(sym("B"), fixed(8), fixed(77), fixed(77))},
			{Name: "causal", Input: true, Info: f32Info(fixed(1), fixed(1), fixed(77), fixed(77))},
			{Name: "a1", Producer: 4},
			{Name: "s3_1", Input: true, Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(3)}}},
			{Name: "r7", Producer: 5, Info: f32Info(sym("BH"), fixed(77), fixed(77))},
			{Name: "r8", Producer: 6, Info: f32Info(sym("B"), fixed(8), fixed(77), fixed(77))},
			{Name: "pad", Input: true, Info: f32Info(sym("B"), fixed(1), fixed(1), fixed(77))},
			{Name: "a2", Producer: 7},
			{Name: "r9", Producer: 8, Info: f32Info(sym("BH"), fixed(77), fixed(77))},
			{Name: "probs", Producer: 9},
			{Name: "out", Producer: 10},
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Transpose", Inputs: []int{1}, Outputs: []int{4}, Permutation: []int64{0, 2, 1}, PermutationSet: true},
			{Index: 1, Operator: "MatMul", Inputs: []int{0, 4}, Outputs: []int{5}},
			{Index: 2, Operator: "Mul", Inputs: []int{3, 5}, Outputs: []int{6}},
			{Index: 3, Operator: "Reshape", Inputs: []int{6, 7}, Outputs: []int{8}},
			{Index: 4, Operator: "Add", Inputs: []int{9, 8}, Outputs: []int{10}}, // commutative mask on input 0
			{Index: 5, Operator: "Reshape", Inputs: []int{10, 11}, Outputs: []int{12}},
			{Index: 6, Operator: "Reshape", Inputs: []int{12, 7}, Outputs: []int{13}},
			{Index: 7, Operator: "Add", Inputs: []int{13, 14}, Outputs: []int{15}},
			{Index: 8, Operator: "Reshape", Inputs: []int{15, 11}, Outputs: []int{16}},
			{Index: 9, Operator: "Softmax", Axis: 2, Inputs: []int{16}, Outputs: []int{17}},
			{Index: 10, Operator: "MatMul", Inputs: []int{17, 2}, Outputs: []int{18}},
		}
		consumers := make([]int, len(values))
		for i := range consumers {
			consumers[i] = 1
		}
		consumers[7], consumers[11], consumers[18] = 2, 2, 0
		lt := &valueLifetimes{owners: make([]int, len(values)), consumers: consumers, pinned: make([]bool, len(values))}
		p.detectFusedSDPA(values, steps, lt, map[string]int{"out": 18})

		info, ok := p.fusedSDPA[1]
		if !ok || info.rank != 3 || info.scale != 0.125 || info.kNeedsTrans {
			t.Fatalf("unexpected CLIP-text SDPA info: ok=%v info=%+v", ok, info)
		}
		if len(info.reshapeSteps) != 2 || info.reshapeSteps[0].stepIndex != 3 || info.reshapeSteps[1].stepIndex != 6 {
			t.Fatalf("reshapeSteps = %+v, want steps 3 and 6", info.reshapeSteps)
		}
		if len(info.maskSteps) != 2 || info.maskSteps[0].maskIndex != 9 || info.maskSteps[1].maskIndex != 14 {
			t.Fatalf("maskSteps = %+v, want mask indices 9 and 14", info.maskSteps)
		}
	})

	t.Run("rank3_direct_mask_and_rejection_guards", func(t *testing.T) {
		buildDirect := func(maskInfo graph.ValueInfo, smAxis int64, fanOutAdd bool) *metalPlan {
			p := makePlan()
			values := []operators.Value{
				{Name: "q", Input: true, Info: f32Info(fixed(8), fixed(16), fixed(64))},
				{Name: "kt", Input: true, Info: f32Info(fixed(8), fixed(64), fixed(16))},
				{Name: "v", Input: true, Info: f32Info(fixed(8), fixed(16), fixed(64))},
				{Name: "mask", Input: true, Info: maskInfo},
				{Name: "scores", Producer: 0},
				{Name: "masked", Producer: 1},
				{Name: "probs", Producer: 2},
				{Name: "out", Producer: 3},
			}
			steps := []operators.Step{
				{Index: 0, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{4}},
				{Index: 1, Operator: "Add", Inputs: []int{4, 3}, Outputs: []int{5}},
				{Index: 2, Operator: "Softmax", Axis: smAxis, Inputs: []int{5}, Outputs: []int{6}},
				{Index: 3, Operator: "MatMul", Inputs: []int{6, 2}, Outputs: []int{7}},
			}
			consumers := []int{1, 1, 1, 1, 1, 1, 1, 0}
			if fanOutAdd {
				consumers[5] = 2
			}
			lt := &valueLifetimes{owners: []int{0, 1, 2, 3, 4, 5, 6, 7}, consumers: consumers, pinned: make([]bool, 8)}
			p.detectFusedSDPA(values, steps, lt, map[string]int{"out": 7})
			return p
		}

		// Valid rank-3 direct mask with axis=2.
		pOK := buildDirect(f32Info(fixed(8), fixed(16), fixed(16)), 2, false)
		if info, ok := pOK.fusedSDPA[0]; !ok || info.rank != 3 || len(info.maskSteps) != 1 || len(info.reshapeSteps) != 0 {
			t.Fatalf("expected direct rank-3 SDPA fusion, got ok=%v info=%+v", ok, info)
		}

		// Reject rank-4 direct mask on rank-3 scores.
		if pBadMask := buildDirect(f32Info(fixed(1), fixed(8), fixed(16), fixed(16)), -1, false); len(pBadMask.fusedSDPA) != 0 {
			t.Fatalf("expected rank-4 direct mask rejected on rank-3 SDPA, got %d", len(pBadMask.fusedSDPA))
		}

		// Reject non-Float32 mask.
		if pIntMask := buildDirect(graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{fixed(16)}}, -1, false); len(pIntMask.fusedSDPA) != 0 {
			t.Fatalf("expected int64 mask rejected, got %d", len(pIntMask.fusedSDPA))
		}

		// Reject Softmax axis=3 on rank-3.
		if pBadAxis := buildDirect(f32Info(fixed(16)), 3, false); len(pBadAxis.fusedSDPA) != 0 {
			t.Fatalf("expected axis=3 rejected on rank-3 SDPA, got %d", len(pBadAxis.fusedSDPA))
		}

		// Reject fan-out on Add output.
		if pFanOut := buildDirect(f32Info(fixed(16)), -1, true); len(pFanOut.fusedSDPA) != 0 {
			t.Fatalf("expected fan-out Add rejected, got %d", len(pFanOut.fusedSDPA))
		}

		// Reject direct Add with self-input (candMask == curVal) and unknown V shape.
		pSelf := makePlan()
		selfVals := []operators.Value{
			{Name: "q", Input: true, Info: f32Info(fixed(8), fixed(16), fixed(64))},
			{Name: "kt", Input: true, Info: f32Info(fixed(8), fixed(64), fixed(16))},
			{Name: "v", Input: true}, // ShapeKnown=false
			{Name: "scores", Producer: 0},
			{Name: "added", Producer: 1},
			{Name: "probs", Producer: 2},
			{Name: "out", Producer: 3},
		}
		selfSteps := []operators.Step{
			{Index: 0, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{3}},
			{Index: 1, Operator: "Add", Inputs: []int{3, 3}, Outputs: []int{4}},
			{Index: 2, Operator: "Softmax", Axis: -1, Inputs: []int{4}, Outputs: []int{5}},
			{Index: 3, Operator: "MatMul", Inputs: []int{5, 2}, Outputs: []int{6}},
		}
		selfLT := &valueLifetimes{owners: []int{0, 1, 2, 3, 4, 5, 6}, consumers: []int{1, 1, 1, 1, 1, 1, 0}, pinned: make([]bool, 7)}
		pSelf.detectFusedSDPA(selfVals, selfSteps, selfLT, map[string]int{"out": 6})
		if len(pSelf.fusedSDPA) != 0 {
			t.Fatalf("expected self-Add / unknown-V rejected, got %d", len(pSelf.fusedSDPA))
		}
	})

	t.Run("rank3_reshape_chain_rejections", func(t *testing.T) {
		runReshapeCase := func(r4Info, r3Info graph.ValueInfo, includeClosingReshape, mixDirectAdd bool) int {
			p := makePlan()
			values := []operators.Value{
				{Name: "q", Input: true, Info: f32Info(fixed(8), fixed(16), fixed(64))},
				{Name: "kt", Input: true, Info: f32Info(fixed(8), fixed(64), fixed(16))},
				{Name: "v", Input: true, Info: f32Info(fixed(8), fixed(16), fixed(64))},
				{Name: "s4", Input: true},
				{Name: "s3", Input: true},
				{Name: "m1", Input: true, Info: f32Info(fixed(1), fixed(1), fixed(16), fixed(16))},
				{Name: "scores", Producer: 0},
				{Name: "r4", Producer: 1, Info: r4Info},
				{Name: "a1", Producer: 2},
				{Name: "r3", Producer: 3, Info: r3Info},
				{Name: "a2", Producer: 4},
				{Name: "probs", Producer: 5},
				{Name: "out", Producer: 6},
			}
			steps := []operators.Step{
				{Index: 0, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{6}},
				{Index: 1, Operator: "Reshape", Inputs: []int{6, 3}, Outputs: []int{7}},
				{Index: 2, Operator: "Add", Inputs: []int{7, 5}, Outputs: []int{8}},
			}
			smIn := 8
			if includeClosingReshape {
				steps = append(steps, operators.Step{Index: 3, Operator: "Reshape", Inputs: []int{8, 4}, Outputs: []int{9}})
				smIn = 9
				if mixDirectAdd {
					steps = append(steps, operators.Step{Index: 4, Operator: "Add", Inputs: []int{9, 5}, Outputs: []int{10}})
					smIn = 10
				}
			}
			steps = append(steps,
				operators.Step{Index: 5, Operator: "Softmax", Axis: -1, Inputs: []int{smIn}, Outputs: []int{11}},
				operators.Step{Index: 6, Operator: "MatMul", Inputs: []int{11, 2}, Outputs: []int{12}},
			)
			consumers := make([]int, len(values))
			for i := range consumers {
				consumers[i] = 1
			}
			consumers[12] = 0
			lt := &valueLifetimes{owners: make([]int, len(values)), consumers: consumers, pinned: make([]bool, len(values))}
			p.detectFusedSDPA(values, steps, lt, map[string]int{"out": 12})
			return len(p.fusedSDPA)
		}

		// Opening Reshape static rank != 4 -> reject.
		if got := runReshapeCase(f32Info(fixed(8), fixed(16), fixed(16)), f32Info(fixed(8), fixed(16), fixed(16)), true, false); got != 0 {
			t.Fatalf("expected non-4D opening reshape rejected, got %d", got)
		}
		// Closing Reshape static rank != 3 -> reject.
		if got := runReshapeCase(f32Info(fixed(2), fixed(4), fixed(16), fixed(16)), f32Info(fixed(2), fixed(4), fixed(16), fixed(16)), true, false); got != 0 {
			t.Fatalf("expected non-3D closing reshape rejected, got %d", got)
		}
		// Missing closing Reshape -> reject.
		if got := runReshapeCase(f32Info(fixed(2), fixed(4), fixed(16), fixed(16)), graph.ValueInfo{}, false, false); got != 0 {
			t.Fatalf("expected unclosed 4D reshape rejected, got %d", got)
		}
		// Mixing reshaped mask with direct Add -> reject.
		if got := runReshapeCase(f32Info(fixed(2), fixed(4), fixed(16), fixed(16)), f32Info(fixed(8), fixed(16), fixed(16)), true, true); got != 0 {
			t.Fatalf("expected mixed reshaped + direct Add rejected, got %d", got)
		}
	})

	t.Run("pure_go_runtime_helpers", func(t *testing.T) {
		if !sdpaValidateMaskShape([]int64{2, 1, 1, 77}, 4) || sdpaValidateMaskShape([]int64{2, 1, 1, 77}, 3) || sdpaValidateMaskShape(nil, 4) {
			t.Fatal("sdpaValidateMaskShape mismatch")
		}

		// sdpaValidateRuntimeShapes: rank-3 kNeedsTrans=true and false, plus rejections.
		if expK, ok := sdpaValidateRuntimeShapes(3, true, []int64{16, 77, 64}, []int64{16, 64, 77}, true, []int64{16, 77, 64}); !ok || !slices.Equal(expK, []int64{16, 77, 64}) {
			t.Fatalf("rank3 kNeedsTrans=true = (%v, %v)", expK, ok)
		}
		if expK, ok := sdpaValidateRuntimeShapes(3, false, []int64{16, 77, 64}, []int64{16, 77, 64}, true, []int64{16, 77, 64}); !ok || !slices.Equal(expK, []int64{16, 77, 64}) {
			t.Fatalf("rank3 kNeedsTrans=false = (%v, %v)", expK, ok)
		}
		if _, ok := sdpaValidateRuntimeShapes(2, false, []int64{16, 64}, []int64{16, 64}, false, nil); ok {
			t.Fatal("expected rank-2 rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, false, []int64{16, 77, 64}, []int64{12, 77, 64}, false, nil); ok {
			t.Fatal("expected mismatched B*H rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, true, []int64{16, 77, 64}, []int64{16, 32, 77}, false, nil); ok {
			t.Fatal("expected mismatched K headDim rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, false, []int64{16, 77, 64}, []int64{16, 77, 64}, true, []int64{12, 77, 64}); ok {
			t.Fatal("expected mismatched V B*H rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, false, []int64{16, 77, 300}, []int64{16, 77, 300}, false, nil); ok {
			t.Fatal("expected headDim > 256 rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, false, []int64{0, 77, 64}, []int64{0, 77, 64}, false, nil); ok {
			t.Fatal("expected zero-dim Q rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, false, []int64{16, 77, 64}, []int64{16, 77, 64}, true, []int64{0, 77, 64}); ok {
			t.Fatal("expected zero-dim V rejected")
		}
		if _, ok := sdpaValidateRuntimeShapes(3, false, []int64{16, 77, 64}, []int64{16, 77, 32}, false, nil); ok {
			t.Fatal("expected mismatched K headDim (kNeedsTrans=false) rejected")
		}
		if sdpaStaticCanBypassKTranspose(
			f32Info(fixed(16), fixed(77), fixed(64)),
			f32Info(fixed(12), fixed(77), fixed(64)),
			f32Info(fixed(16), fixed(77), fixed(64)),
			3, -1,
		) {
			t.Fatal("expected mismatched B*H not to bypass rank-3 K transpose")
		}

		// sdpaResolveReshapeBatchHeads.
		if b, h, ok := sdpaResolveReshapeBatchHeads([]int64{16, 77, 64}, []int64{16, 77, 64}, []int64{2, 8, 77, 77}, false, false, 0, 0); !ok || b != 2 || h != 8 {
			t.Fatalf("sdpaResolveReshapeBatchHeads valid = (%d, %d, %v)", b, h, ok)
		}
		if b, h, ok := sdpaResolveReshapeBatchHeads([]int64{16, 77, 64}, []int64{16, 77, 64}, []int64{2, -1, 77, 77}, false, true, 2, 8); !ok || b != 2 || h != 8 {
			t.Fatalf("sdpaResolveReshapeBatchHeads inferred matching = (%d, %d, %v)", b, h, ok)
		}
		if _, _, ok := sdpaResolveReshapeBatchHeads([]int64{16, 77, 64}, []int64{16, 77, 64}, []int64{4, 4, 77, 77}, false, true, 2, 8); ok {
			t.Fatal("expected conflicting (B, H) between two reshapes rejected")
		}
		if _, _, ok := sdpaResolveReshapeBatchHeads([]int64{16, 77, 64}, []int64{16, 77, 64}, []int64{2, 8, 50, 77}, false, false, 0, 0); ok {
			t.Fatal("expected mismatched Sq rejected")
		}
		if _, _, ok := sdpaResolveReshapeBatchHeads([]int64{16, 77, 64}, []int64{16, 77, 64}, []int64{16, 77, 77}, false, false, 0, 0); ok {
			t.Fatal("expected non-4D target rejected")
		}
		if _, _, ok := sdpaResolveReshapeBatchHeads([]int64{1, 16, 77, 64}, []int64{1, 16, 77, 64}, []int64{2, 8, 77, 77}, false, false, 0, 0); ok {
			t.Fatal("expected non-3D qShape rejected")
		}

		// sdpaBatchHeads.
		if b, h := sdpaBatchHeads(4, []int64{2, 8, 77, 64}, false, 0, 0); b != 2 || h != 8 {
			t.Fatalf("sdpaBatchHeads(rank4) = (%d, %d)", b, h)
		}
		if b, h := sdpaBatchHeads(3, []int64{16, 77, 64}, true, 2, 8); b != 2 || h != 8 {
			t.Fatalf("sdpaBatchHeads(rank3 with BH) = (%d, %d)", b, h)
		}
		if b, h := sdpaBatchHeads(3, []int64{12, 50, 64}, false, 0, 0); b != 1 || h != 12 {
			t.Fatalf("sdpaBatchHeads(rank3 unmasked) = (%d, %d)", b, h)
		}

		// sdpaCombinedMaskShape & sdpaOutputShape.
		if got, ok := sdpaCombinedMaskShape([]int64{1, 1, 77, 77}, []int64{2, 1, 1, 77}, 4); !ok || !slices.Equal(got, []int64{2, 1, 77, 77}) {
			t.Fatalf("sdpaCombinedMaskShape valid = (%v, %v)", got, ok)
		}
		if _, ok := sdpaCombinedMaskShape([]int64{2, 1, 77, 77}, []int64{3, 1, 1, 77}, 4); ok {
			t.Fatal("expected incompatible broadcast masks rejected")
		}
		if got, ok := sdpaOutputShape(4, []int64{2, 8, 77, 64}, []int64{2, 8, 77, 64}, []int64{2, 8, 77, 32}); !ok || !slices.Equal(got, []int64{2, 8, 77, 32}) {
			t.Fatalf("sdpaOutputShape(rank4) = (%v, %v)", got, ok)
		}
		if got, ok := sdpaOutputShape(3, []int64{16, 77, 64}, []int64{16, 77, 64}, []int64{16, 77, 32}); !ok || !slices.Equal(got, []int64{16, 77, 32}) {
			t.Fatalf("sdpaOutputShape(rank3) = (%v, %v)", got, ok)
		}
		if _, ok := sdpaOutputShape(3, []int64{16, 77, 64}, []int64{16, 77, 64}, []int64{12, 77, 32}); ok {
			t.Fatal("expected mismatched rank3 V batch*heads rejected")
		}
		if _, ok := sdpaOutputShape(3, []int64{16, 77, 64}, []int64{16, 77, 64}, []int64{1, 16, 77, 32}); ok {
			t.Fatal("expected rank4 V on rank3 SDPA rejected")
		}

		// handleFusedSDPASkipStep, recordFusedSDPAReshape, holdFusedSDPAMask, finishFusedSDPA, tryStep paths.
		p := makePlan()
		limits, err := (Limits{}).normalized()
		if err != nil {
			t.Fatal(err)
		}
		ep := &executionPlan{
			limits: limits,
			values: make([]operators.Value, 6),
			lifetimes: &valueLifetimes{
				owners:  []int{0, 1, 2, 3, 4, 5},
				pinned:  make([]bool, 6),
				members: [][]int{{0}, {1}, {2}, {3}, {4}, {5}},
			},
		}
		eval, err := newEvaluation(context.Background(), ep)
		if err != nil {
			t.Fatal(err)
		}
		m := newMetalEvaluation(context.Background(), p, newMetalCache(nil), 6)

		// tryStep fusedSDPATransposeSkip for rank-3 tensor.
		p.fusedSDPATransposeSkip[0] = 1
		m.values[0] = &gpu.Tensor{}
		m.shapes[0] = []int64{16, 77, 64}
		if handled, err := m.tryStep(eval, operators.Step{Index: 0, Operator: "Transpose", Inputs: []int{0}, Outputs: []int{1}}); !handled || err != nil {
			t.Fatalf("tryStep(fusedSDPATransposeSkip rank3) = (%v, %v)", handled, err)
		}

		// tryFusedSDPAStart fallback guards: non-Float32 Q, bad mask, non-Float32 V, default rank=0.
		infoDefault := fusedSDPAInfo{mm1StepIndex: 1, qIndex: 0, kIndex: 1, vIndex: 2, maskSteps: []fusedSDPAMaskStep{{stepIndex: 4, maskIndex: 5}}}
		eval.storage.values[5] = mustTensorI64(t, []int64{1}, []int64{0})
		m.shapes[0] = []int64{1, 4, 8, 16}
		m.shapes[1] = []int64{1, 4, 8, 16}
		if handled, err := m.tryFusedSDPAStart(eval, infoDefault); handled || err != nil {
			t.Fatalf("tryFusedSDPAStart(int64 mask) = (%v, %v)", handled, err)
		}
		eval.storage.values[5] = nil
		eval.storage.values[2] = mustTensorI64(t, []int64{1, 4, 8, 16}, make([]int64, 4*8*16))
		if handled, err := m.tryFusedSDPAStart(eval, infoDefault); handled || err != nil {
			t.Fatalf("tryFusedSDPAStart(int64 V) = (%v, %v)", handled, err)
		}
		eval.storage.values[2] = nil
		m.values[0] = nil
		if handled, err := m.tryFusedSDPAStart(eval, infoDefault); handled || err != nil {
			t.Fatalf("tryFusedSDPAStart(missing Q) = (%v, %v)", handled, err)
		}

		info := fusedSDPAInfo{
			mm1StepIndex: 1,
			rank:         3,
			qIndex:       0,
			kIndex:       1,
			vIndex:       2,
			reshapeSteps: []fusedSDPAReshapeStep{{stepIndex: 3, shapeIdx: 4}},
			maskSteps:    []fusedSDPAMaskStep{{stepIndex: 4, maskIndex: 5}},
		}
		p.fusedSDPA[1] = info
		p.fusedSDPASkip[3] = 1
		p.fusedSDPASkip[4] = 1
		p.fusedSDPASkip[99] = 1

		// Nil held guards.
		if err := m.recordFusedSDPAReshape(eval, 1, info.reshapeSteps[0]); err != nil {
			t.Fatalf("recordFusedSDPAReshape(nil held) = %v", err)
		}
		if err := m.holdFusedSDPAMask(eval, 1, 5, 4); err != nil {
			t.Fatalf("holdFusedSDPAMask(nil held) = %v", err)
		}

		m.fusedSDPAHeld = map[int]*fusedSDPAHeld{
			1: {qShape: []int64{16, 77, 64}, kShape: []int64{16, 77, 64}},
		}

		// Missing shape tensor errors via tryStep fusedSDPASkip.
		if handled, err := m.tryStep(eval, operators.Step{Index: 3}); !handled || err == nil {
			t.Fatalf("tryStep(skip reshape missing shape) = (%v, %v)", handled, err)
		}

		// Valid shape tensor records (B=2, H=8) via tryStep fusedSDPASkip.
		eval.storage.values[4] = mustTensorI64(t, []int64{4}, []int64{2, 8, 77, 77})
		if handled, err := m.tryStep(eval, operators.Step{Index: 3}); !handled || err != nil {
			t.Fatalf("tryStep(skip reshape valid) = (%v, %v)", handled, err)
		}
		if !m.fusedSDPAHeld[1].hasBatchHeads || m.fusedSDPAHeld[1].batch != 2 || m.fusedSDPAHeld[1].heads != 8 {
			t.Fatalf("unexpected recorded batch/heads: %+v", m.fusedSDPAHeld[1])
		}

		// Incompatible shape tensor errors.
		eval.storage.values[4] = mustTensorI64(t, []int64{4}, []int64{4, 4, 77, 77})
		if err := m.handleFusedSDPASkipStep(eval, operators.Step{Index: 3}, 1, info); err == nil {
			t.Fatal("expected error for conflicting second 4D reshape")
		}

		// No-op skip step (e.g. Softmax) returns nil via tryStep.
		if handled, err := m.tryStep(eval, operators.Step{Index: 99}); !handled || err != nil {
			t.Fatalf("tryStep(no-op skip step) = (%v, %v)", handled, err)
		}

		// Invalid mask shape errors.
		eval.storage.values[5] = mustTensorF32(t, []int64{1, 1, 1, 1, 77}, make([]float32, 77))
		if err := m.handleFusedSDPASkipStep(eval, operators.Step{Index: 4}, 1, info); err == nil {
			t.Fatal("expected error for rank-5 mask")
		}

		// finishFusedSDPA rejects incompatible rank-3 V shape.
		m.values[2] = &gpu.Tensor{}
		m.shapes[2] = []int64{12, 77, 64}
		if err := m.finishFusedSDPA(eval, operators.Step{Outputs: []int{3}}, 1, info); err == nil {
			t.Fatal("expected error for incompatible rank-3 V shape")
		}

		// finishFusedSDPA with rank=0 default and valid rank-4 V reaches ensureDeviceInput/ensureScope.
		m.fusedSDPAHeld[1] = &fusedSDPAHeld{qShape: []int64{1, 4, 8, 16}, kShape: []int64{1, 4, 8, 16}}
		m.values[2] = nil
		eval.storage.values[2] = mustTensorF32(t, []int64{1, 4, 8, 16}, make([]float32, 4*8*16))
		if err := m.finishFusedSDPA(eval, operators.Step{Outputs: []int{3}}, 1, infoDefault); err == nil {
			t.Fatal("expected nil-device error in finishFusedSDPA")
		}
	})
}

func TestMetalFloat32BridgeAndConstFP16Eligible(t *testing.T) {
	t.Run("computeConstFP16Eligible", func(t *testing.T) {
		f32Scalar := graph.NewConstant("sc", mustTensorF32(t, nil, []float32{0.5}))
		f32Vec := graph.NewConstant("vec", mustTensorF32(t, []int64{4}, []float32{1, 2, 3, 4}))
		f32Overflow := graph.NewConstant("ovf", mustTensorF32(t, []int64{2}, []float32{1.0, 70000.0}))
		f32Rank7 := graph.NewConstant("r7", mustTensorF32(t, []int64{1, 1, 1, 1, 1, 1, 1}, []float32{1.0}))
		i64Vec := graph.NewConstant("i64", mustTensorI64(t, []int64{2}, []int64{1, 2}))
		f32Empty := graph.NewConstant("empty", mustTensorF32(t, []int64{0}, nil))

		constants := []*graph.Constant{
			nil,         // 0: nil
			i64Vec,      // 1: non-float32
			f32Vec,      // 2: !usedGeneral
			f32Vec,      // 3: needsFloat32
			f32Empty,    // 4: invalid GPU shape (0 dim)
			f32Rank7,    // 5: rank > 6
			f32Overflow, // 6: float16 overflow
			f32Scalar,   // 7: valid scalar
			f32Vec,      // 8: valid 1D
		}
		usedGeneral := []bool{true, true, false, true, true, true, true, true, true}
		needsFloat32 := []bool{false, false, false, true, false, false, false, false, false}

		got := computeConstFP16Eligible(constants, usedGeneral, needsFloat32)
		want := []bool{false, false, false, false, false, false, false, true, true}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("eligible[%d] = %v, want %v", i, got[i], want[i])
			}
		}
	})

	t.Run("isFloat32BridgeStep", func(t *testing.T) {
		f32Const := graph.NewConstant("w", mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4}))
		constants := []*graph.Constant{nil, nil, f32Const}

		for _, op := range []string{"Add", "Mul", "Relu", "Gelu", "LayerNormalization", "BatchNormalization", "MaxPool", "Concat", "Transpose"} {
			if !isFloat32BridgeStep(operators.Step{Operator: op}, constants) {
				t.Fatalf("expected %s to be bridge-eligible", op)
			}
		}
		if !isFloat32BridgeStep(operators.Step{Operator: "Cast", CastTo: Float32}, constants) {
			t.Fatal("expected Cast(Float32) to be bridge-eligible")
		}
		if isFloat32BridgeStep(operators.Step{Operator: "Cast", CastTo: Int64}, constants) {
			t.Fatal("expected Cast(Int64) not to be bridge-eligible")
		}
		if !isFloat32BridgeStep(operators.Step{Operator: "MatMul", Inputs: []int{0, 1}}, constants) {
			t.Fatal("expected dynamic-dynamic MatMul to be bridge-eligible")
		}
		if isFloat32BridgeStep(operators.Step{Operator: "MatMul", Inputs: []int{0, 2}}, constants) {
			t.Fatal("expected constant-weight MatMul not to be bridge-eligible")
		}
		if isFloat32BridgeStep(operators.Step{Operator: "Conv", Inputs: []int{0, 2}}, constants) {
			t.Fatal("expected Conv not to be bridge-eligible")
		}
	})

	t.Run("DynamicQuantBridgeAndShapeMetadata", func(t *testing.T) {
		wScaleConst := graph.NewConstant("ws", mustTensorF32(t, []int64{1}, []float32{0.01}))
		biasConst := graph.NewConstant("b", mustTensorF32(t, []int64{4}, []float32{0.1, 0.2, 0.3, 0.4}))
		convWConst := graph.NewConstant("cw", mustTensorF32(t, []int64{4, 4, 1, 1}, make([]float32, 16)))

		// Graph:
		// v0: input -> DynamicQuantizeLinear (step 0) -> yq=v1, yscale=v2, yzp=v3
		// v2, v4(wScale) -> Mul (step 1) -> v5 (scaleProd)
		// v1, v6(wQuant) -> ConvInteger (step 2) -> v7 (int32Range)
		// v7, v5 -> Mul (step 3) -> v8 (dequant)
		// v8, v9(bias) -> Add (step 4) -> v10
		// v10 -> Relu (step 5) -> v11
		// v11 -> BatchNormalization (step 6, folded) -> v12
		// v11 -> BatchNormalization (step 7, unfolded) -> v13
		// v13 -> DynamicQuantizeLinear (step 8) -> v14, v15, v16
		// v13 -> Transpose (step 9, fused into MatMul step 10) -> v17
		// v13, v17 -> MatMul (step 10, dynamic-dynamic) -> v18 (model output)
		// v19: normal FP16 input -> Shape (step 11) -> v20; v19, v21(convW) -> Conv (step 12) -> v22
		// v22, v21(convW) -> ConvTranspose (step 13) -> v23
		values := make([]operators.Value, 24)
		constants := make([]*graph.Constant, 24)
		constants[4] = wScaleConst
		constants[9] = biasConst
		constants[21] = convWConst

		constFP16Eligible := make([]bool, 24)
		constFP16Eligible[4] = true
		constFP16Eligible[9] = true
		constFP16Eligible[21] = true

		steps := []operators.Step{
			{Index: 0, Operator: "DynamicQuantizeLinear", Inputs: []int{0}, Outputs: []int{1, 2, 3}},
			{Index: 1, Operator: "Mul", Inputs: []int{2, 4}, Outputs: []int{5}},
			{Index: 2, Operator: "ConvInteger", Inputs: []int{1, 6}, Outputs: []int{7}},
			{Index: 3, Operator: "Mul", Inputs: []int{7, 5}, Outputs: []int{8}},
			{Index: 4, Operator: "Add", Inputs: []int{8, 9}, Outputs: []int{10}},
			{Index: 5, Operator: "Relu", Inputs: []int{10}, Outputs: []int{11}},
			{Index: 6, Operator: "BatchNormalization", Inputs: []int{11}, Outputs: []int{12}},
			{Index: 7, Operator: "BatchNormalization", Inputs: []int{11}, Outputs: []int{13}},
			{Index: 8, Operator: "DynamicQuantizeLinear", Inputs: []int{13}, Outputs: []int{14, 15, 16}},
			{Index: 9, Operator: "Transpose", Inputs: []int{13}, Outputs: []int{17}},
			{Index: 10, Operator: "MatMul", Inputs: []int{13, 17}, Outputs: []int{18}},
			{Index: 11, Operator: "Shape", Inputs: []int{19}, Outputs: []int{20}},
			{Index: 12, Operator: "Conv", Inputs: []int{19, 21}, Outputs: []int{22}},
			{Index: 13, Operator: "ConvTranspose", Inputs: []int{22, 21}, Outputs: []int{23}},
		}

		p := &metalPlan{
			foldedBNStep:       map[int]int{6: 12},
			fusedTransposeStep: map[int]fusedTransposeInfo{9: {matMulStepIndex: 10, inputIndex: 13, outputIndex: 17}},
			fusedMatMulStep:    map[int]int{10: 9},
		}
		outputNames := map[string]int{"out": 18}

		needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, outputNames, constFP16Eligible)

		// All bridge steps (scale Mul, dequant Mul, bias Add, Relu, unfolded BN, output MatMul) stay Float32.
		for _, stepIdx := range []int{1, 3, 4, 5, 7, 10} {
			if !stepNeeds[stepIdx] {
				t.Fatalf("expected stepNeeds[%d] == true", stepIdx)
			}
		}
		// Folded BN, fused Transpose, and normal FP16 Conv/ConvTranspose must NOT be marked stepNeeds.
		for _, stepIdx := range []int{6, 9, 12, 13} {
			if stepNeeds[stepIdx] {
				t.Fatalf("expected stepNeeds[%d] == false", stepIdx)
			}
		}
		// Constants consumed by bridge steps (wScale=4, bias=9) must be marked needsFloat32.
		if !needs[4] || !needs[9] {
			t.Fatalf("expected bridge constants wScale(4)=%v bias(9)=%v to need Float32", needs[4], needs[9])
		}
		// Shape (step 11) must NOT force normal FP16 Conv input (v19) to Float32.
		if needs[19] {
			t.Fatal("expected Shape not to force v19 to Float32")
		}
	})

	t.Run("NormalFP16ModelUntouched", func(t *testing.T) {
		convWConst := graph.NewConstant("cw", mustTensorF32(t, []int64{4, 4, 1, 1}, make([]float32, 16)))
		values := make([]operators.Value, 5)
		constants := make([]*graph.Constant, 5)
		constants[1] = convWConst
		constFP16Eligible := []bool{false, true, false, false, false}
		steps := []operators.Step{
			{Index: 0, Operator: "Conv", Inputs: []int{0, 1}, Outputs: []int{2}},
			{Index: 1, Operator: "Relu", Inputs: []int{2}, Outputs: []int{3}},
			{Index: 2, Operator: "Add", Inputs: []int{3, 2}, Outputs: []int{4}},
		}
		p := &metalPlan{}
		needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, map[string]int{"y": 4}, constFP16Eligible)
		if len(stepNeeds) != 0 {
			t.Fatalf("expected empty stepNeeds on normal FP16 graph, got %v", stepNeeds)
		}
		if needs[0] || needs[2] || needs[3] || needs[4] {
			t.Fatalf("expected no Float32 activation needs on normal FP16 graph, got %v", needs)
		}
	})
}

func TestCoordDecodeTailAndDynQuantProducerFP32(t *testing.T) {
	t.Run("isCoordDecodeOp", func(t *testing.T) {
		for _, op := range []string{"Add", "Sub", "Mul", "Div", "Concat", "Slice", "Reshape", "Transpose", "Unsqueeze", "Squeeze", "Identity", "Flatten"} {
			if !isCoordDecodeOp(op) {
				t.Fatalf("expected isCoordDecodeOp(%q) == true", op)
			}
		}

		for _, op := range []string{"Conv", "MatMul", "Sigmoid", "Softmax", "LayerNormalization"} {
			if isCoordDecodeOp(op) {
				t.Fatalf("expected isCoordDecodeOp(%q) == false", op)
			}
		}
	})

	t.Run("hasHighMagnitudeValue", func(t *testing.T) {
		if hasHighMagnitudeValue(nil, 64) {
			t.Fatal("expected nil slice false")
		}

		if hasHighMagnitudeValue([]float32{100}, 64) {
			t.Fatal("expected scalar slice false")
		}

		if hasHighMagnitudeValue([]float32{1, 10, 63.9}, 64) {
			t.Fatal("expected values below threshold false")
		}

		if hasHighMagnitudeValue([]float32{float32(math.NaN()), float32(math.Inf(1))}, 64) {
			t.Fatal("expected NaN/Inf false")
		}

		if !hasHighMagnitudeValue([]float32{0.5, 79.5}, 64) {
			t.Fatal("expected anchor grid true")
		}
	})

	t.Run("CoordDecodeTailPositiveAndNegative", func(t *testing.T) {
		gridConst := graph.NewConstant("grid", mustTensorF32(t, []int64{2}, []float32{0.5, 79.5}))
		strideConst := graph.NewConstant("stride", mustTensorF32(t, []int64{2}, []float32{8, 32}))
		smallConst := graph.NewConstant("small", mustTensorF32(t, []int64{2}, []float32{0.5, 1.5}))
		scalarConst := graph.NewConstant("scalar", mustTensorF32(t, nil, []float32{128}))

		values := make([]operators.Value, 12)
		constants := make([]*graph.Constant, 12)
		constants[1] = gridConst
		constants[2] = strideConst
		constants[3] = smallConst
		constants[4] = scalarConst

		steps := []operators.Step{
			{Index: 0, Operator: "Conv", Inputs: []int{0, 3}, Outputs: []int{5}},
			{Index: 1, Operator: "Sigmoid", Inputs: []int{5}, Outputs: []int{6}},
			{Index: 2, Operator: "Sub", Inputs: []int{1, 5}, Outputs: []int{7}},      // seeded by gridConst
			{Index: 3, Operator: "Add", Inputs: []int{3, 5}, Outputs: []int{8}},      // smallConst only (not seeded)
			{Index: 4, Operator: "Add", Inputs: []int{4, 5}, Outputs: []int{9}},      // scalarConst only (not seeded)
			{Index: 5, Operator: "Mul", Inputs: []int{7, 2}, Outputs: []int{10}},     // downstream of seeded 7
			{Index: 6, Operator: "Concat", Inputs: []int{10, 6}, Outputs: []int{11}}, // final output concat
		}

		p := &metalPlan{}
		needs, stepNeeds := p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, map[string]int{"out": 11}, nil)

		for _, idx := range []int{2, 5, 6} {
			if !stepNeeds[idx] {
				t.Fatalf("expected stepNeeds[%d] == true", idx)
			}
		}

		for _, idx := range []int{1, 3, 4} {
			if stepNeeds[idx] {
				t.Fatalf("expected stepNeeds[%d] == false", idx)
			}
		}

		if !needs[1] || !needs[2] || !needs[5] || !needs[6] || !needs[7] || !needs[10] {
			t.Fatalf("expected decode tail inputs/outputs to need Float32, got needs=%v", needs)
		}
	})

	t.Run("CoordDecodeTailEmptyOutputsAndUnrelatedBranch", func(t *testing.T) {
		p := &metalPlan{}
		called := false
		mark := func(step operators.Step) { called = true }

		p.markCoordDecodeTailFloat32(nil, nil, nil, nil, mark)
		if called {
			t.Fatal("expected no-op on empty outputs")
		}

		gridConst := graph.NewConstant("grid", mustTensorF32(t, []int64{2}, []float32{0.5, 79.5}))
		values := make([]operators.Value, 5)
		constants := make([]*graph.Constant, 5)
		constants[1] = gridConst
		steps := []operators.Step{
			{Index: 0, Operator: "Sub", Inputs: []int{1, 0}, Outputs: []int{2}}, // dead branch not reaching output
			{Index: 1, Operator: "Relu", Inputs: []int{3}, Outputs: []int{4}},   // output branch
		}

		p.markCoordDecodeTailFloat32(values, steps, constants, map[string]int{"out": 4}, mark)
		if called {
			t.Fatal("expected dead branch not to be marked")
		}
	})

	t.Run("DynamicQuantProducerLayerNorm", func(t *testing.T) {
		values := make([]operators.Value, 8)
		steps := []operators.Step{
			{Index: 0, Operator: "LayerNormalization", Inputs: []int{0, 1, 2}, Outputs: []int{3}},
			{Index: 1, Operator: "DynamicQuantizeLinear", Inputs: []int{3}, Outputs: []int{4, 5, 6}},
			{Index: 2, Operator: "LayerNormalization", Inputs: []int{0, 1, 2}, Outputs: []int{7}}, // not feeding DynQuant
		}

		p := &metalPlan{}
		marked := make(map[int]bool)
		p.markDynamicQuantProducersFloat32(values, steps, func(step operators.Step) { marked[step.Index] = true })
		if !marked[0] || marked[2] {
			t.Fatalf("unexpected marked steps: %v (want only 0)", marked)
		}

		// No DynamicQuantizeLinear -> no-op.
		marked = make(map[int]bool)
		p.markDynamicQuantProducersFloat32(values, steps[:1], func(step operators.Step) { marked[step.Index] = true })
		if len(marked) != 0 {
			t.Fatalf("expected no-op without DynamicQuantizeLinear, got %v", marked)
		}
	})
}

func TestShapeMemoPlanAndCache(t *testing.T) {
	t.Run("PositiveShapeOnlyChain", func(t *testing.T) {
		values := []operators.Value{
			{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32}},
			{Name: "axis", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "shape_x", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "dim0", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "unsq", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "cat", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "cat_id", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "y", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "standalone_id", Info: graph.ValueInfo{DataType: Int64}},
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Constant", Outputs: []int{1}},
			{Index: 1, Operator: "Shape", Inputs: []int{0}, Outputs: []int{2}},
			{Index: 2, Operator: "Gather", Inputs: []int{2, 1}, Outputs: []int{3}},
			{Index: 3, Operator: "Unsqueeze", Inputs: []int{3, 1}, Outputs: []int{4}},
			{Index: 4, Operator: "Concat", Inputs: []int{4, 1}, Outputs: []int{5}},
			{Index: 5, Operator: "Identity", Inputs: []int{5}, Outputs: []int{6}},
			{Index: 6, Operator: "Identity", Inputs: []int{1}, Outputs: []int{8}},
			{Index: 7, Operator: "Reshape", Inputs: []int{0, 6}, Outputs: []int{7}},
		}

		plan := computeShapeMemoPlan(values, steps, map[string]int{"y": 7}, nil)
		if !plan.active || plan.memoizedStepCnt != 5 {
			t.Fatalf("unexpected plan: active=%v count=%d steps=%v", plan.active, plan.memoizedStepCnt, plan.stepMemoized)
		}

		for _, pos := range []int{1, 2, 3, 4, 5} {
			if !plan.isStepMemoized(pos) {
				t.Fatalf("expected step %d to be memoized", pos)
			}
		}

		if plan.isStepMemoized(0) || plan.isStepMemoized(6) || plan.isStepMemoized(7) {
			t.Fatalf("unexpected memoized non-shape step: %v", plan.stepMemoized)
		}

		if !plan.isBoundary(6) || plan.isBoundary(2) || plan.isBoundary(3) || plan.isBoundary(4) || plan.isBoundary(5) {
			t.Fatalf("unexpected boundary set: values=%v", plan.boundaryValues)
		}

		var nilPlan *shapeMemoPlan
		if nilPlan.isStepMemoized(0) || nilPlan.isBoundary(0) || plan.isStepMemoized(-1) || plan.isStepMemoized(99) || plan.isBoundary(-1) || plan.isBoundary(99) {
			t.Fatal("expected out-of-range/nil guards to return false")
		}

		if empty := computeShapeMemoPlan(nil, nil, nil, nil); empty.active {
			t.Fatal("expected empty plan to be inactive")
		}

		// No memoizable steps -> inactive plan.
		noMemo := computeShapeMemoPlan(
			[]operators.Value{{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32}}, {Name: "y", Info: graph.ValueInfo{DataType: Float32}}},
			[]operators.Step{{Index: 0, Operator: "Relu", Inputs: []int{0}, Outputs: []int{1}}},
			map[string]int{"y": 1},
			nil,
		)
		if noMemo.active {
			t.Fatal("expected value-dependent Relu plan to be inactive")
		}
	})

	t.Run("RejectValueDependentAndDataDependentShapes", func(t *testing.T) {
		// Runtime input values flowing into Gather/Unsqueeze/Concat/Add must NOT be memoized.
		values := []operators.Value{
			{Name: "ids", Input: true, Info: graph.ValueInfo{DataType: Int64}},
			{Name: "c", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "g", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "u", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "s_bad", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "nz", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "s_nz", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "f32_out", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "gdq_out", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "rsh_dyn", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "s_rsh_dyn", Info: graph.ValueInfo{DataType: Int64}},
		}
		fusedGDQ := map[int]fusedGatherDQInfo{7: {}}
		steps := []operators.Step{
			{Index: 0, Operator: "Constant", Outputs: []int{1}},
			{Index: 1, Operator: "Gather", Inputs: []int{0, 1}, Outputs: []int{2}},
			{Index: 2, Operator: "Unsqueeze", Inputs: []int{2, 1}, Outputs: []int{3}},
			{Index: 3, Operator: "Shape", Inputs: []int{-1}, Outputs: []int{4}},
			{Index: 4, Operator: "NonZero", Inputs: []int{0}, Outputs: []int{5}},
			{Index: 5, Operator: "Shape", Inputs: []int{5}, Outputs: []int{6}},
			{Index: 6, Operator: "Add", Inputs: []int{1, 1}, Outputs: []int{7}},     // Float32 output stays on Metal
			{Index: 7, Operator: "Gather", Inputs: []int{1, 1}, Outputs: []int{8}},  // Fused Gather+DQ stays on Metal
			{Index: 8, Operator: "Reshape", Inputs: []int{0, 2}, Outputs: []int{9}}, // Shape input is value-dependent
			{Index: 9, Operator: "Shape", Inputs: []int{9}, Outputs: []int{10}},
		}

		plan := computeShapeMemoPlan(values, steps, map[string]int{"u": 3}, fusedGDQ)
		if plan.active {
			t.Fatalf("expected all value-dependent / data-dependent / Float32 / fusedGDQ steps to be rejected, got steps=%v", plan.stepMemoized)
		}
	})

	t.Run("Float32TriluAndConstOfShape", func(t *testing.T) {
		values := []operators.Value{
			{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32}},
			{Name: "k", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "s0", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "c0", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "s1", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "c1", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "tri", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "c_shared", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "add_out", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "c_graph_out", Info: graph.ValueInfo{DataType: Float32}},
			{Name: "c_dead", Info: graph.ValueInfo{DataType: Float32}},
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Constant", Outputs: []int{1}},
			{Index: 1, Operator: "Shape", Inputs: []int{0}, Outputs: []int{2}},
			{Index: 2, Operator: "ConstantOfShape", Inputs: []int{2}, Outputs: []int{3}},
			{Index: 3, Operator: "Shape", Inputs: []int{3}, Outputs: []int{4}},
			{Index: 4, Operator: "ConstantOfShape", Inputs: []int{4}, Outputs: []int{5}},
			{Index: 5, Operator: "Trilu", Inputs: []int{5, 1}, Outputs: []int{6}},
			{Index: 6, Operator: "ConstantOfShape", Inputs: []int{2}, Outputs: []int{7}},
			{Index: 7, Operator: "Add", Inputs: []int{0, 7}, Outputs: []int{8}},
			{Index: 8, Operator: "ConstantOfShape", Inputs: []int{2}, Outputs: []int{9}},
			{Index: 9, Operator: "ConstantOfShape", Inputs: []int{2}, Outputs: []int{10}},
		}

		plan := computeShapeMemoPlan(values, steps, map[string]int{"tri": 6, "c_graph_out": 9, "add_out": 8}, nil)
		if !plan.active {
			t.Fatal("expected shapeMemoPlan to be active")
		}

		for _, pos := range []int{1, 2, 3, 4, 5} {
			if !plan.isStepMemoized(pos) {
				t.Fatalf("expected step pos=%d (%s) to be memoized", pos, steps[pos].Operator)
			}
		}

		for _, pos := range []int{6, 7, 8, 9} {
			if plan.isStepMemoized(pos) {
				t.Fatalf("expected step pos=%d (%s) NOT to be memoized", pos, steps[pos].Operator)
			}
		}

		if !plan.isBoundary(6) {
			t.Fatalf("expected Trilu output (6) to be a shape-memo boundary")
		}

		if plan.isBoundary(3) || plan.isBoundary(5) {
			t.Fatalf("expected internal ConstantOfShape outputs (3, 5) not to be boundaries")
		}
	})

	t.Run("IsShapePreservingValueOp", func(t *testing.T) {
		valDep := []bool{true, false, true}
		cases := []struct {
			step operators.Step
			want bool
		}{
			{operators.Step{Operator: "MatMul", Inputs: []int{0, 0}}, true},
			{operators.Step{Operator: "Reshape", Inputs: []int{0, 1}}, true},
			{operators.Step{Operator: "Reshape", Inputs: []int{0, 2}}, false},
			{operators.Step{Operator: "Reshape", Inputs: []int{0}}, true},
			{operators.Step{Operator: "Tile", Inputs: []int{0, 1}}, true},
			{operators.Step{Operator: "Tile", Inputs: []int{0, 2}}, false},
			{operators.Step{Operator: "Slice", Inputs: []int{0, 1, 1}}, true},
			{operators.Step{Operator: "Slice", Inputs: []int{0, 1, 2}}, false},
			{operators.Step{Operator: "Resize", Inputs: []int{0, 1, 1}}, true},
			{operators.Step{Operator: "Resize", Inputs: []int{0, 1, 2}}, false},
			{operators.Step{Operator: "Pad", Inputs: []int{0, 1}}, true},
			{operators.Step{Operator: "Pad", Inputs: []int{0, 2}}, false},
			{operators.Step{Operator: "Range", Inputs: []int{1, 1, 1}}, true},
			{operators.Step{Operator: "Range", Inputs: []int{1, 2, 1}}, false},
			{operators.Step{Operator: "ConstantOfShape", Inputs: []int{1}}, true},
			{operators.Step{Operator: "ConstantOfShape", Inputs: []int{2}}, false},
			{operators.Step{Operator: "NonZero", Inputs: []int{0}}, false},
		}
		for _, tc := range cases {
			if got := isShapePreservingValueOp(tc.step, valDep); got != tc.want {
				t.Fatalf("isShapePreservingValueOp(%s, %v) = %v, want %v", tc.step.Operator, tc.step.Inputs, got, tc.want)
			}
		}
	})

	t.Run("CacheLookupStoreEvictReset", func(t *testing.T) {
		var nilCache *shapeMemoCache
		if _, ok := nilCache.lookup("k"); ok {
			t.Fatal("nil lookup should miss")
		}

		nilCache.store("k", &shapeMemoEntry{})
		nilCache.reset()

		var cache shapeMemoCache
		// Oversized entry must be ignored.
		cache.store("big", &shapeMemoEntry{bytes: shapeMemoMaxBytes + 1})
		if _, ok := cache.lookup("big"); ok {
			t.Fatal("oversized entry must not be stored")
		}

		// Store > shapeMemoMaxEntries to exercise FIFO eviction.
		for i := 0; i < shapeMemoMaxEntries+2; i++ {
			k := string(rune('a' + i))
			cache.store(k, &shapeMemoEntry{values: map[int]shapeMemoValue{0: {bytes: 8}}, bytes: 8})
		}

		if _, ok := cache.lookup("a"); ok {
			t.Fatal("expected oldest entry 'a' to be evicted")
		}

		if _, ok := cache.lookup(string(rune('a' + shapeMemoMaxEntries + 1))); !ok {
			t.Fatal("expected newest entry to remain cached")
		}

		// Overwrite existing key.
		lastKey := string(rune('a' + shapeMemoMaxEntries + 1))
		replacement := &shapeMemoEntry{values: map[int]shapeMemoValue{1: {bytes: 16}}, bytes: 16}
		cache.store(lastKey, replacement)
		got, ok := cache.lookup(lastKey)
		if !ok || got != replacement {
			t.Fatal("expected overwritten entry to be returned")
		}

		cache.reset()
		if _, ok := cache.lookup(lastKey); ok {
			t.Fatal("expected reset cache to be empty")
		}
	})

	t.Run("EncodeInputShapeKeyAndMetalEvalLifecycle", func(t *testing.T) {
		t1, err := tensor.FromInt64([]int64{2, 3}, []int64{1, 2, 3, 4, 5, 6})
		if err != nil {
			t.Fatal(err)
		}

		t2, err := tensor.FromInt64([]int64{3, 2}, []int64{1, 2, 3, 4, 5, 6})
		if err != nil {
			t.Fatal(err)
		}

		extB := extValue{bools: &boolTensor{shape: []int64{1, 4}, values: []bool{true, false, true, false}}}
		st1 := runStorage{values: []*tensor.Tensor{t1, nil, nil}, ext: []extValue{{}, extB, {}}}
		st2 := runStorage{values: []*tensor.Tensor{t2, nil, nil}, ext: []extValue{{}, extB, {}}}
		k1 := encodeInputShapeKey(&st1, []int{0, 1, 2})
		k1b := encodeInputShapeKey(&st1, []int{0, 1, 2})
		k2 := encodeInputShapeKey(&st2, []int{0, 1, 2})
		if k1 != k1b || k1 == k2 {
			t.Fatalf("unexpected shape keys: k1==k1b:%v k1==k2:%v", k1 == k1b, k1 == k2)
		}

		// Exercise beginShapeMemo -> captureShapeMemoBoundaries -> commitShapeMemo -> hit.
		plan := &metalPlan{
			shapeMemo: shapeMemoPlan{
				active:          true,
				inputIndices:    []int{0},
				stepMemoized:    []bool{true, true},
				boundaryValues:  []int{1, 2},
				boundarySet:     []bool{false, true, true},
				memoizedStepCnt: 2,
			},
		}
		var cache shapeMemoCache
		budget, err := newRunBudget(Limits{MaxLiveBytes: 1 << 20, MaxTensorBytes: 1 << 20, MaxWorkspaceBytes: 1 << 20}, 0)
		if err != nil {
			t.Fatal(err)
		}

		lt := &valueLifetimes{owners: []int{0, 1, 2}}
		ev := &evaluation{storage: newRunStorage(lt, budget)}
		ev.storage.values[0] = t1

		// Run 1: miss -> record both tensor and extValue boundary values -> commit.
		m1 := newMetalEvaluation(context.Background(), plan, nil, 3)
		m1.shapeMemoCache = &cache
		m1.beginShapeMemo(ev)
		if !m1.shapeMemoRecording || m1.shapeMemoHit {
			t.Fatal("expected first run to miss and record")
		}

		ev.storage.values[1] = t2
		ev.storage.setExt(2, extB)
		m1.stepPosition = 0
		m1.captureShapeMemoBoundaries(ev, operators.Step{Outputs: []int{1}})
		m1.stepPosition = 1
		m1.captureShapeMemoBoundaries(ev, operators.Step{Outputs: []int{2}})
		m1.commitShapeMemo()

		// Run 2: hit -> populates both boundary values and marks shared; tryStep skips.
		ev2 := &evaluation{storage: newRunStorage(lt, budget)}
		ev2.storage.values[0] = t1
		m2 := newMetalEvaluation(context.Background(), plan, nil, 3)
		m2.shapeMemoCache = &cache
		m2.beginShapeMemo(ev2)
		if !m2.shapeMemoHit || m2.shapeMemoRecording {
			t.Fatal("expected second run to hit cache")
		}

		if ev2.storage.values[1] != t2 || ev2.storage.ext == nil || ev2.storage.ext[2].isZero() {
			t.Fatal("expected cached boundary values to be restored")
		}

		m2.stepPosition = 0
		if handled, stepErr := m2.tryStep(ev2, operators.Step{Operator: "Gather"}); !handled || stepErr != nil {
			t.Fatalf("expected memo hit tryStep to skip, got handled=%v err=%v", handled, stepErr)
		}

		// Run 3: missing boundary value aborts recording safely.
		ev3 := &evaluation{storage: newRunStorage(lt, budget)}
		ev3.storage.values[0] = t2
		m3 := newMetalEvaluation(context.Background(), plan, nil, 3)
		m3.shapeMemoCache = &cache
		m3.beginShapeMemo(ev3)
		m3.stepPosition = 0
		m3.captureShapeMemoBoundaries(ev3, operators.Step{Outputs: []int{1}})
		if m3.shapeMemoRecording {
			t.Fatal("expected missing boundary value to abort recording")
		}

		// Oversized boundary value aborts recording safely.
		ev4 := &evaluation{storage: newRunStorage(lt, budget)}
		ev4.storage.values[0] = t2
		m4 := newMetalEvaluation(context.Background(), plan, nil, 3)
		m4.shapeMemoCache = &cache
		m4.beginShapeMemo(ev4)
		m4.shapeMemoPending.bytes = shapeMemoMaxBytes
		ev4.storage.values[1] = t2
		m4.stepPosition = 0
		m4.captureShapeMemoBoundaries(ev4, operators.Step{Outputs: []int{1}})
		if m4.shapeMemoRecording {
			t.Fatal("expected oversized boundary value to abort recording")
		}

		// Concurrent isolated caches under -race.
		var wg sync.WaitGroup
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				var local shapeMemoCache
				key := encodeInputShapeKey(&st1, []int{0})
				for i := 0; i < 20; i++ {
					local.store(key, &shapeMemoEntry{values: map[int]shapeMemoValue{id: {tensor: t1, bytes: 48}}, bytes: 48})
					if _, ok := local.lookup(key); !ok {
						t.Errorf("goroutine %d missed just-stored key", id)
					}
				}
				local.reset()
			}(g)
		}
		wg.Wait()
	})
}

func TestMetalAttentionMaskAndConstantOfShapeCPU(t *testing.T) {
	t.Run("int64ValuesAsFloat32", func(t *testing.T) {
		got, ok := int64ValuesAsFloat32(nil)
		if !ok || len(got) != 0 {
			t.Fatalf("empty: got (%v, %v)", got, ok)
		}

		got, ok = int64ValuesAsFloat32([]int64{-maxExactFloat32Int, -1, 0, 1, maxExactFloat32Int})
		if !ok || len(got) != 5 || got[0] != -float32(maxExactFloat32Int) || got[4] != float32(maxExactFloat32Int) {
			t.Fatalf("boundary: got (%v, %v)", got, ok)
		}

		if _, ok = int64ValuesAsFloat32([]int64{maxExactFloat32Int + 1}); ok {
			t.Fatal("expected overflow int64 to return ok=false")
		}

		if _, ok = int64ValuesAsFloat32([]int64{-maxExactFloat32Int - 1}); ok {
			t.Fatal("expected underflow int64 to return ok=false")
		}
	})

	t.Run("boolSliceAsFloat32", func(t *testing.T) {
		if got := boolSliceAsFloat32(nil); len(got) != 0 {
			t.Fatalf("empty: got %v", got)
		}

		got := boolSliceAsFloat32([]bool{false, true, false, true})
		if len(got) != 4 || got[0] != 0 || got[1] != 1 || got[2] != 0 || got[3] != 1 {
			t.Fatalf("got %v", got)
		}
	})

	t.Run("metalPlanPredicates", func(t *testing.T) {
		for _, op := range []string{"Where", "ConstantOfShape"} {
			if !isFloat32BridgeStep(operators.Step{Operator: op}, nil) {
				t.Fatalf("expected %s to be a Float32 bridge step", op)
			}
		}

		vals := []operators.Value{
			{Info: graph.ValueInfo{DataType: Float32}},
			{Info: graph.ValueInfo{DataType: Int64}},
			{Info: graph.ValueInfo{DataType: Bool}},
			{Info: graph.ValueInfo{DataType: Int32}},
		}

		if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Cast", CastTo: Bool, Inputs: []int{0}}, 0, vals, nil, nil) {
			t.Fatal("Cast->Bool must not be guaranteed CPU-only")
		}

		if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Cast", CastTo: Uint8, Inputs: []int{0}}, 0, vals, nil, nil) {
			t.Fatal("Cast->Uint8 should be guaranteed CPU-only")
		}

		for _, op := range []string{"Reshape", "Squeeze", "Unsqueeze"} {
			if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: op, Inputs: []int{0, 1}}, 1, vals, nil, nil) {
				t.Fatalf("%s slot 1 should be CPU-only", op)
			}
			for _, slot0 := range []int{0, 1, 2} {
				if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: op, Inputs: []int{slot0}}, 0, vals, nil, nil) {
					t.Fatalf("%s slot 0 dtype %v must not be CPU-only", op, vals[slot0].Info.DataType)
				}
			}
			if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: op, Inputs: []int{3}}, 0, vals, nil, nil) {
				t.Fatalf("%s slot 0 Int32 should be CPU-only", op)
			}
		}

		if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Expand", Inputs: []int{0, 1}}, 1, vals, nil, nil) {
			t.Fatal("Expand slot 1 should be CPU-only")
		}
		if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Expand", Inputs: []int{1}}, 0, vals, nil, nil) {
			t.Fatal("Expand slot 0 Int64 must not be CPU-only")
		}
		if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Expand", Inputs: []int{2}}, 0, vals, nil, nil) {
			t.Fatal("Expand slot 0 Bool should be CPU-only")
		}

		if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Where", Inputs: []int{2, 0, 0}}, 0, vals, nil, nil) {
			t.Fatal("Where slot 0 Bool must not be CPU-only")
		}
		if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Where", Inputs: []int{1, 0, 0}}, 0, vals, nil, nil) {
			t.Fatal("Where slot 0 Int64 should be CPU-only")
		}
		if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Where", Inputs: []int{2, 0, 0}}, 1, vals, nil, nil) {
			t.Fatal("Where slot 1 Float32 must not be CPU-only")
		}
		if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Where", Inputs: []int{2, 1, 0}}, 1, vals, nil, nil) {
			t.Fatal("Where slot 1 Int64 should be CPU-only")
		}
	})

	t.Run("valueMetaAndRetireAndGuardBranches", func(t *testing.T) {
		const n = 10
		i64OK, err := tensor.FromInt64([]int64{1, 2}, []int64{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		i64Big, err := tensor.FromInt64([]int64{1, 1}, []int64{maxExactFloat32Int + 5})
		if err != nil {
			t.Fatal(err)
		}
		f32, err := tensor.FromFloat32([]int64{1, 2}, []float32{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		f32Empty, err := tensor.FromFloat32([]int64{0, 2}, nil)
		if err != nil {
			t.Fatal(err)
		}
		rank7, err := tensor.FromFloat32([]int64{1, 1, 1, 1, 1, 1, 1}, []float32{1})
		if err != nil {
			t.Fatal(err)
		}
		badShapeI64, err := tensor.FromInt64([]int64{1}, []int64{0})
		if err != nil {
			t.Fatal(err)
		}
		rank7Shape, err := tensor.FromInt64([]int64{7}, []int64{1, 1, 1, 1, 1, 1, 1})
		if err != nil {
			t.Fatal(err)
		}
		boolT, err := newBoolTensor([]int64{1, 2}, []bool{false, true})
		if err != nil {
			t.Fatal(err)
		}

		mp := &metalPlan{
			allConsumersCPUOnly: make([]bool, n),
		}
		mp.allConsumersCPUOnly[8] = true

		ep := &executionPlan{
			values: make([]operators.Value, n),
			limits: Limits{MaxRank: 8, MaxDimension: 1000, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20},
		}
		for i := range ep.values {
			ep.values[i] = operators.Value{Name: "v", Info: graph.ValueInfo{DataType: Float32}}
		}
		ep.values[0].Info.DataType = Int64
		ep.values[1].Info.DataType = Int64
		ep.values[4].Info.DataType = Bool
		ep.values[8].Info.DataType = Int64

		eval := &evaluation{ctx: context.Background(), plan: ep}
		eval.storage.values = make([]*tensor.Tensor, n)
		eval.storage.values[0] = i64OK
		eval.storage.values[1] = i64Big
		eval.storage.values[2] = f32
		eval.storage.values[3] = f32Empty
		eval.storage.values[5] = rank7
		eval.storage.values[6] = badShapeI64
		eval.storage.values[7] = rank7Shape
		eval.storage.ext = make([]extValue, n)
		eval.storage.ext[4] = extValue{bools: boolT}
		eval.budget = &runBudget{limits: ep.limits}
		eval.storage.budget = eval.budget

		m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), n)

		// valueMeta + retireValue for int64AsFloat32 / boolAsFloat32.
		stub := &gpu.Tensor{}
		m.values[0] = stub
		m.int64AsFloat32[0] = true
		m.shapes[0] = []int64{1, 2}
		if dt, sh := m.valueMeta(eval, 0); dt != Int64 || len(sh) != 2 {
			t.Fatalf("valueMeta int64AsFloat32 = (%v, %v)", dt, sh)
		}
		m.retireValue(0)
		if m.int64AsFloat32[0] || m.values[0] != nil {
			t.Fatal("retireValue did not clear int64AsFloat32")
		}

		m.values[4] = stub
		m.boolAsFloat32[4] = true
		m.shapes[4] = []int64{1, 2}
		if dt, sh := m.valueMeta(eval, 4); dt != Bool || len(sh) != 2 {
			t.Fatalf("valueMeta boolAsFloat32 = (%v, %v)", dt, sh)
		}
		m.retireValue(4)
		if m.boolAsFloat32[4] || m.values[4] != nil {
			t.Fatal("retireValue did not clear boolAsFloat32")
		}

		// ensureInt64AsFloat32 guard paths (non-int64, out-of-range, non-int64 resident).
		if _, ok, err := m.ensureInt64AsFloat32(eval, 1); ok || err != nil {
			t.Fatalf("ensureInt64AsFloat32(big) = (%v, %v), want (false, nil)", ok, err)
		}
		if _, ok, err := m.ensureInt64AsFloat32(eval, 2); ok || err != nil {
			t.Fatalf("ensureInt64AsFloat32(f32) = (%v, %v), want (false, nil)", ok, err)
		}
		m.values[2] = stub
		if _, ok, err := m.ensureInt64AsFloat32(eval, 2); ok || err != nil {
			t.Fatalf("ensureInt64AsFloat32(resident f32) = (%v, %v), want (false, nil)", ok, err)
		}
		m.values[2] = nil

		// ensureBoolAsFloat32 guard paths (missing bools, non-bool resident).
		if _, ok, err := m.ensureBoolAsFloat32(eval, 2); ok || err != nil {
			t.Fatalf("ensureBoolAsFloat32(f32) = (%v, %v), want (false, nil)", ok, err)
		}
		m.values[2] = stub
		if _, ok, err := m.ensureBoolAsFloat32(eval, 2); ok || err != nil {
			t.Fatalf("ensureBoolAsFloat32(resident f32) = (%v, %v), want (false, nil)", ok, err)
		}
		m.values[2] = nil

		// tryCast out-of-range int64 and Cast->Bool cpuOnly/rank7.
		for _, step := range []operators.Step{
			{Operator: "Cast", CastTo: Float32, Inputs: []int{1}, Outputs: []int{9}},
			{Operator: "Cast", CastTo: Bool, Inputs: []int{5}, Outputs: []int{9}},
			{Operator: "Cast", CastTo: Bool, Inputs: []int{2}, Outputs: []int{8}},
			{Operator: "Unsqueeze", SchemaVersion: 13, Axes: []int64{0}, AxesSet: true, Inputs: []int{0}, Outputs: []int{8}},
			{Operator: "Unsqueeze", SchemaVersion: 13, Axes: []int64{0}, AxesSet: true, Inputs: []int{4}, Outputs: []int{9}},
			{Operator: "Expand", Inputs: []int{0, 6}, Outputs: []int{8}},
			{Operator: "Where", Inputs: []int{4, 2}, Outputs: []int{9}},
			{Operator: "Where", Inputs: []int{2, 2, 2}, Outputs: []int{9}},
			{Operator: "Where", Inputs: []int{4, 3, 2}, Outputs: []int{9}},
			{Operator: "Where", Inputs: []int{4, 5, 5}, Outputs: []int{9}},
			{Operator: "ConstantOfShape", FillType: Int64, Inputs: []int{6}, Outputs: []int{9}},
			{Operator: "ConstantOfShape", FillType: Float32, Inputs: []int{6}, Outputs: []int{8}},
			{Operator: "ConstantOfShape", FillType: Float32, Inputs: []int{2}, Outputs: []int{9}},
			{Operator: "ConstantOfShape", FillType: Float32, Inputs: []int{6}, Outputs: []int{9}},
			{Operator: "ConstantOfShape", FillType: Float32, Inputs: []int{7}, Outputs: []int{9}},
		} {
			if handled, stepErr := m.tryStep(eval, step); handled || stepErr != nil {
				t.Fatalf("tryStep(%s) = (%v, %v), want (false, nil)", step.Operator, handled, stepErr)
			}
		}

		// tryCastToBool and tryCast(Int64->Float32) alias paths using stub tensor.
		m.values[4] = stub
		m.boolAsFloat32[4] = true
		m.shapes[4] = []int64{1, 2}
		if handled, stepErr := m.tryCastToBool(eval, operators.Step{Operator: "Cast", CastTo: Bool, Inputs: []int{4}, Outputs: []int{4}}); !handled || stepErr != nil {
			t.Fatalf("tryCastToBool alias = (%v, %v), want (true, nil)", handled, stepErr)
		}
		if !m.boolAsFloat32[4] {
			t.Fatal("expected boolAsFloat32 preserved on Cast(Bool->Bool) alias")
		}
		if handled, stepErr := m.tryCast(eval, operators.Step{Operator: "Cast", CastTo: Float32, Inputs: []int{4}, Outputs: []int{9}}); !handled || stepErr != nil {
			t.Fatalf("tryCast(Bool->Float32) alias = (%v, %v), want (true, nil)", handled, stepErr)
		}
		if m.boolAsFloat32[9] {
			t.Fatal("expected boolAsFloat32 cleared on Cast(Bool->Float32) alias")
		}
		m.retireValue(4)
		m.retireValue(9)

		// Pure-Go dtype & shape helpers (100% coverage).
		if got := normalizeUploadShape(nil); len(got) != 1 || got[0] != 1 {
			t.Fatalf("normalizeUploadShape(nil) = %v", got)
		}
		if got := normalizeUploadShape([]int64{2, 3}); len(got) != 2 || got[0] != 2 || got[1] != 3 {
			t.Fatalf("normalizeUploadShape([2 3]) = %v", got)
		}
		if metalCastTargetDType(gpu.Float16) != gpu.Float16 || metalCastTargetDType(gpu.Float32) != gpu.Float32 || metalCastTargetDType(gpu.BFloat16) != gpu.Float32 {
			t.Fatal("unexpected metalCastTargetDType result")
		}
		if metalWhereTargetDType(gpu.Float16, gpu.Float16, gpu.Float16, gpu.Float16) != gpu.Float16 ||
			metalWhereTargetDType(gpu.Float16, gpu.Float32, gpu.Float16, gpu.Float16) != gpu.Float32 ||
			metalWhereTargetDType(gpu.Float16, gpu.Float16, gpu.Float32, gpu.Float16) != gpu.Float32 ||
			metalWhereTargetDType(gpu.Float16, gpu.Float16, gpu.Float16, gpu.Float32) != gpu.Float32 {
			t.Fatal("unexpected metalWhereTargetDType result")
		}
		if metalConstantOfShapeTargetDType(gpu.Float16, 1.0) != gpu.Float16 ||
			metalConstantOfShapeTargetDType(gpu.Float16, -math.MaxFloat32) != gpu.Float32 {
			t.Fatal("unexpected metalConstantOfShapeTargetDType result")
		}
		if outS, gpuS, ok := resolveWhereBroadcastShape(nil, nil, nil); !ok || len(outS) != 0 || len(gpuS) != 1 || gpuS[0] != 1 {
			t.Fatalf("resolveWhereBroadcastShape(scalar) = (%v, %v, %v)", outS, gpuS, ok)
		}
		if outS, gpuS, ok := resolveWhereBroadcastShape([]int64{1, 2}, []int64{3, 1}, []int64{1, 2}); !ok || len(outS) != 2 || outS[0] != 3 || outS[1] != 2 || len(gpuS) != 2 {
			t.Fatalf("resolveWhereBroadcastShape(broadcast) = (%v, %v, %v)", outS, gpuS, ok)
		}
		if _, _, ok := resolveWhereBroadcastShape([]int64{2}, []int64{3}, []int64{1}); ok {
			t.Fatal("expected incompatible broadcast to fail")
		}
		if _, _, ok := resolveWhereBroadcastShape([]int64{2}, []int64{1}, []int64{3}); ok {
			t.Fatal("expected incompatible second broadcast to fail")
		}
		if _, _, ok := resolveWhereBroadcastShape([]int64{1, 1, 1, 1, 1, 1, 1}, nil, nil); ok {
			t.Fatal("expected rank7 broadcast to fail")
		}
		if _, ok := resolveConstantOfShapeTarget(nil); ok {
			t.Fatal("expected nil shape tensor to fail")
		}
		validShape, err := tensor.FromInt64([]int64{2}, []int64{2, 3})
		if err != nil {
			t.Fatal(err)
		}
		if got, ok := resolveConstantOfShapeTarget(validShape); !ok || len(got) != 2 || got[0] != 2 || got[1] != 3 {
			t.Fatalf("resolveConstantOfShapeTarget(valid) = (%v, %v)", got, ok)
		}
		if got := float32ToInt64Slice([]float32{-3, 0, 7}); len(got) != 3 || got[0] != -3 || got[1] != 0 || got[2] != 7 {
			t.Fatalf("float32ToInt64Slice = %v", got)
		}
		if got := float32ToBoolSlice([]float32{-1, 0, 1}); len(got) != 3 || !got[0] || got[1] || !got[2] {
			t.Fatalf("float32ToBoolSlice = %v", got)
		}

		// logicalDTypeOf across all 5 logical dtypes.
		m.int32AsFloat32[0] = true
		if m.logicalDTypeOf(0) != Int32 {
			t.Fatal("expected Int32")
		}
		m.int32AsFloat32[0] = false
		m.int64AsFloat32[0] = true
		if m.logicalDTypeOf(0) != Int64 {
			t.Fatal("expected Int64")
		}
		m.int64AsFloat32[0] = false
		m.boolAsFloat32[0] = true
		if m.logicalDTypeOf(0) != Bool {
			t.Fatal("expected Bool")
		}
		m.boolAsFloat32[0] = false
		m.dynQuantShifted[0] = true
		if m.logicalDTypeOf(0) != Uint8 {
			t.Fatal("expected Uint8")
		}
		m.dynQuantShifted[0] = false
		if m.logicalDTypeOf(0) != Float32 {
			t.Fatal("expected Float32")
		}

		// Exercise reachable upload/allocate error paths in non-Metal builds.
		expandShape, err := tensor.FromInt64([]int64{2}, []int64{2, 2})
		if err != nil {
			t.Fatal(err)
		}
		eval.storage.values[7] = expandShape
		for _, step := range []operators.Step{
			{Operator: "Cast", CastTo: Float32, Inputs: []int{0}, Outputs: []int{9}},
			{Operator: "Cast", CastTo: Float32, Inputs: []int{4}, Outputs: []int{9}},
			{Operator: "Cast", CastTo: Bool, Inputs: []int{2}, Outputs: []int{9}},
			{Operator: "Unsqueeze", SchemaVersion: 13, Axes: []int64{0}, AxesSet: true, Inputs: []int{0}, Outputs: []int{9}},
			{Operator: "Expand", Inputs: []int{0, 7}, Outputs: []int{9}},
			{Operator: "Where", Inputs: []int{4, 2, 2}, Outputs: []int{9}},
			{Operator: "ConstantOfShape", FillType: Float32, FillFloat32: -math.MaxFloat32, Inputs: []int{7}, Outputs: []int{9}},
		} {
			if handled, stepErr := m.tryStep(eval, step); !handled || stepErr == nil {
				t.Fatalf("tryStep(%s) expected handled=true with closed-device error, got (%v, %v)", step.Operator, handled, stepErr)
			}
		}

		// Exercise validateAndReserve error paths via tiny MaxTensorBytes.
		eval.budget.limits.MaxTensorBytes = 1
		for _, step := range []operators.Step{
			{Operator: "Cast", CastTo: Bool, Inputs: []int{2}, Outputs: []int{9}},
			{Operator: "Where", Inputs: []int{4, 2, 2}, Outputs: []int{9}},
			{Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 1.0, Inputs: []int{7}, Outputs: []int{9}},
		} {
			if handled, stepErr := m.tryStep(eval, step); !handled || stepErr == nil {
				t.Fatalf("tryStep(%s) expected limit error, got (%v, %v)", step.Operator, handled, stepErr)
			}
		}
		eval.budget.limits.MaxTensorBytes = 1 << 20
	})

	t.Run("testOpsOrchestrationPaths", func(t *testing.T) {
		const n = 10
		i64OK, err := tensor.FromInt64([]int64{1, 2}, []int64{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		f32, err := tensor.FromFloat32([]int64{1, 2}, []float32{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		boolT, err := newBoolTensor([]int64{1, 2}, []bool{false, true})
		if err != nil {
			t.Fatal(err)
		}
		cosShape, err := tensor.FromInt64([]int64{2}, []int64{1, 2})
		if err != nil {
			t.Fatal(err)
		}

		ep := &executionPlan{
			values: make([]operators.Value, n),
			limits: Limits{MaxRank: 8, MaxDimension: 1000, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20},
		}
		for i := range ep.values {
			ep.values[i] = operators.Value{Name: "v", Info: graph.ValueInfo{DataType: Float32}}
		}
		ep.values[0].Info.DataType = Int64
		ep.values[4].Info.DataType = Bool
		ep.values[5].Info.DataType = Bool
		ep.values[6].Info.DataType = Int64

		mp := &metalPlan{allConsumersCPUOnly: make([]bool, n)}
		eval := &evaluation{ctx: context.Background(), plan: ep}
		eval.storage.values = make([]*tensor.Tensor, n)
		eval.storage.values[0] = i64OK
		eval.storage.values[2] = f32
		eval.storage.values[7] = cosShape
		eval.storage.ext = make([]extValue, n)
		eval.storage.ext[4] = extValue{bools: boolT}
		eval.budget = &runBudget{limits: ep.limits}
		eval.storage.budget = eval.budget

		stub := &gpu.Tensor{}
		boom := errors.New("boom")

		newM := func(ops *metalTestOps) *metalEvaluation {
			m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), n)
			m.testOps = ops
			return m
		}

		okOps := func() *metalTestOps {
			return &metalTestOps{
				acquireBuffer: func(dtype gpu.DType, shape []int64) (*gpu.Tensor, *gpu.Tensor, error) {
					return stub, stub, nil
				},
				uploadBuffer: func(dtype gpu.DType, shape []int64, values []float32) (*gpu.Tensor, *gpu.Tensor, error) {
					return stub, stub, nil
				},
				ensureDevice: func(valueIndex int) (*gpu.Tensor, error) {
					return stub, nil
				},
				ensureScope: func() error { return nil },
				ensureDType: func(val *gpu.Tensor, target gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) {
					return val, nil, nil
				},
				fill:  func(dst *gpu.Tensor, value float32) error { return nil },
				where: func(cond, x, y, dst *gpu.Tensor) error { return nil },
				downloadFloat32: func(src *gpu.Tensor, shape []int64, opName string) (*tensor.Tensor, error) {
					return f32, nil
				},
			}
		}

		// 1. Happy paths: Cast(Int64->Float32), Cast(Bool->Float32), Cast(Float32->Bool), Where, ConstantOfShape, materialize(int64/bool).
		m := newM(okOps())
		if handled, err := m.tryStep(eval, operators.Step{Operator: "Cast", CastTo: Float32, Inputs: []int{0}, Outputs: []int{9}}); !handled || err != nil {
			t.Fatalf("Cast(Int64->Float32) = (%v, %v)", handled, err)
		}
		if handled, err := m.tryStep(eval, operators.Step{Operator: "Cast", CastTo: Float32, Inputs: []int{4}, Outputs: []int{8}}); !handled || err != nil {
			t.Fatalf("Cast(Bool->Float32) = (%v, %v)", handled, err)
		}
		if handled, err := m.tryStep(eval, operators.Step{Operator: "Cast", CastTo: Bool, Inputs: []int{2}, Outputs: []int{5}}); !handled || err != nil {
			t.Fatalf("Cast(Float32->Bool) = (%v, %v)", handled, err)
		}
		if !m.boolAsFloat32[5] {
			t.Fatal("expected boolAsFloat32[5]")
		}
		if handled, err := m.tryStep(eval, operators.Step{Operator: "Where", Inputs: []int{5, 2, 2}, Outputs: []int{3}}); !handled || err != nil {
			t.Fatalf("Where = (%v, %v)", handled, err)
		}
		if handled, err := m.tryStep(eval, operators.Step{Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 2.5, Inputs: []int{7}, Outputs: []int{1}}); !handled || err != nil {
			t.Fatalf("ConstantOfShape = (%v, %v)", handled, err)
		}
		// Materialize int64AsFloat32 and boolAsFloat32.
		if out, err := m.materialize(eval, 0); err != nil || out == nil || out.DataType() != Int64 {
			t.Fatalf("materialize(int64AsFloat32) = (%v, %v)", out, err)
		}
		if out, err := m.materialize(eval, 4); err != nil || out != nil || eval.storage.ext[4].bools == nil {
			t.Fatalf("materialize(boolAsFloat32) = (%v, %v)", out, err)
		}
		// Clear host caches so materialize errors are actually exercised.
		eval.storage.values[0] = nil
		eval.storage.ext[4] = extValue{}
		m.testOps.downloadFloat32 = func(src *gpu.Tensor, shape []int64, opName string) (*tensor.Tensor, error) {
			return nil, boom
		}
		if _, err := m.materialize(eval, 0); !errors.Is(err, boom) {
			t.Fatalf("materialize(int64 err) = %v, want boom", err)
		}
		if _, err := m.materialize(eval, 4); !errors.Is(err, boom) {
			t.Fatalf("materialize(bool err) = %v, want boom", err)
		}
		eval.storage.values[0] = i64OK
		eval.storage.ext[4] = extValue{bools: boolT}

		// 2. tryCastToBool error matrix.
		castBoolStep := operators.Step{Operator: "Cast", CastTo: Bool, Inputs: []int{2}, Outputs: []int{5}}
		for _, tc := range []struct {
			name string
			mod  func(o *metalTestOps)
		}{
			{"ensureDevice", func(o *metalTestOps) { o.ensureDevice = func(int) (*gpu.Tensor, error) { return nil, boom } }},
			{"ensureDType", func(o *metalTestOps) {
				o.ensureDType = func(*gpu.Tensor, gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) { return nil, nil, boom }
			}},
			{"acquire1", func(o *metalTestOps) {
				c := 0
				o.acquireBuffer = func(gpu.DType, []int64) (*gpu.Tensor, *gpu.Tensor, error) {
					c++
					if c == 1 {
						return nil, nil, boom
					}
					return stub, stub, nil
				}
			}},
			{"acquire2", func(o *metalTestOps) {
				c := 0
				o.acquireBuffer = func(gpu.DType, []int64) (*gpu.Tensor, *gpu.Tensor, error) {
					c++
					if c == 2 {
						return nil, nil, boom
					}
					return stub, stub, nil
				}
			}},
			{"acquire3", func(o *metalTestOps) {
				c := 0
				o.acquireBuffer = func(gpu.DType, []int64) (*gpu.Tensor, *gpu.Tensor, error) {
					c++
					if c == 3 {
						return nil, nil, boom
					}
					return stub, stub, nil
				}
			}},
			{"ensureScope", func(o *metalTestOps) { o.ensureScope = func() error { return boom } }},
			{"fill1", func(o *metalTestOps) {
				c := 0
				o.fill = func(*gpu.Tensor, float32) error {
					c++
					if c == 1 {
						return boom
					}
					return nil
				}
			}},
			{"fill2", func(o *metalTestOps) {
				c := 0
				o.fill = func(*gpu.Tensor, float32) error {
					c++
					if c == 2 {
						return boom
					}
					return nil
				}
			}},
			{"where", func(o *metalTestOps) {
				o.where = func(*gpu.Tensor, *gpu.Tensor, *gpu.Tensor, *gpu.Tensor) error { return boom }
			}},
		} {
			o := okOps()
			tc.mod(o)
			if handled, err := newM(o).tryCastToBool(eval, castBoolStep); !handled || err == nil {
				t.Fatalf("tryCastToBool(%s) = (%v, %v), want (true, err)", tc.name, handled, err)
			}
		}
		// checkValueShape mismatch on tryCastToBool output.
		if handled, err := newM(okOps()).tryCastToBool(eval, operators.Step{Operator: "Cast", CastTo: Bool, Inputs: []int{2}, Outputs: []int{9}}); !handled || err == nil {
			t.Fatalf("tryCastToBool(shape mismatch) = (%v, %v), want (true, err)", handled, err)
		}

		// 3. tryWhere error matrix.
		whereStep := operators.Step{Operator: "Where", Inputs: []int{4, 2, 2}, Outputs: []int{9}}
		for _, tc := range []struct {
			name string
			mod  func(o *metalTestOps)
		}{
			{"uploadCond", func(o *metalTestOps) {
				o.uploadBuffer = func(gpu.DType, []int64, []float32) (*gpu.Tensor, *gpu.Tensor, error) { return nil, nil, boom }
			}},
			{"ensureX", func(o *metalTestOps) {
				c := 0
				o.ensureDevice = func(int) (*gpu.Tensor, error) {
					c++
					if c == 1 {
						return nil, boom
					}
					return stub, nil
				}
			}},
			{"ensureY", func(o *metalTestOps) {
				c := 0
				o.ensureDevice = func(int) (*gpu.Tensor, error) {
					c++
					if c == 2 {
						return nil, boom
					}
					return stub, nil
				}
			}},
			{"dtype1", func(o *metalTestOps) {
				c := 0
				o.ensureDType = func(*gpu.Tensor, gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) {
					c++
					if c == 1 {
						return nil, nil, boom
					}
					return stub, nil, nil
				}
			}},
			{"dtype2", func(o *metalTestOps) {
				c := 0
				o.ensureDType = func(*gpu.Tensor, gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) {
					c++
					if c == 2 {
						return nil, nil, boom
					}
					return stub, nil, nil
				}
			}},
			{"dtype3", func(o *metalTestOps) {
				c := 0
				o.ensureDType = func(*gpu.Tensor, gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) {
					c++
					if c == 3 {
						return nil, nil, boom
					}
					return stub, nil, nil
				}
			}},
			{"acquire", func(o *metalTestOps) {
				o.acquireBuffer = func(gpu.DType, []int64) (*gpu.Tensor, *gpu.Tensor, error) { return nil, nil, boom }
			}},
			{"ensureScope", func(o *metalTestOps) { o.ensureScope = func() error { return boom } }},
			{"where", func(o *metalTestOps) {
				o.where = func(*gpu.Tensor, *gpu.Tensor, *gpu.Tensor, *gpu.Tensor) error { return boom }
			}},
		} {
			o := okOps()
			tc.mod(o)
			if handled, err := newM(o).tryWhere(eval, whereStep); !handled || err == nil {
				t.Fatalf("tryWhere(%s) = (%v, %v), want (true, err)", tc.name, handled, err)
			}
		}

		// 4. tryConstantOfShape error matrix.
		cosStep := operators.Step{Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 1.0, Inputs: []int{7}, Outputs: []int{9}}
		for _, tc := range []struct {
			name string
			mod  func(o *metalTestOps)
		}{
			{"acquire", func(o *metalTestOps) {
				o.acquireBuffer = func(gpu.DType, []int64) (*gpu.Tensor, *gpu.Tensor, error) { return nil, nil, boom }
			}},
			{"ensureScope", func(o *metalTestOps) { o.ensureScope = func() error { return boom } }},
			{"fill", func(o *metalTestOps) { o.fill = func(*gpu.Tensor, float32) error { return boom } }},
		} {
			o := okOps()
			tc.mod(o)
			if handled, err := newM(o).tryConstantOfShape(eval, cosStep); !handled || err == nil {
				t.Fatalf("tryConstantOfShape(%s) = (%v, %v), want (true, err)", tc.name, handled, err)
			}
		}

		// 5. Fallback to default closed-device methods when testOps fields are nil.
		nm := newM(&metalTestOps{})
		if err := nm.ensureOpScope(); err == nil {
			t.Fatal("expected ensureOpScope default error")
		}
		if _, _, err := nm.ensureOpDType(stub, gpu.Float32); err == nil {
			t.Fatal("expected ensureOpDType default error on closed device")
		}
		if _, err := nm.ensureOpDevice(eval, 9); err == nil {
			t.Fatal("expected ensureOpDevice default error")
		}
	})
}

func TestShapeMemoIfSubgraphAndArgMax(t *testing.T) {
	t.Run("extraInputIndices_marks_captures_valDep_and_keys_them", func(t *testing.T) {
		values := []operators.Value{
			{Name: "cap", Info: graph.ValueInfo{DataType: Int64}},          // 0: captured from parent (Input=false)
			{Name: "target_shape", Info: graph.ValueInfo{DataType: Int64}}, // 1: constant
			{Name: "reshaped", Info: graph.ValueInfo{DataType: Int64}},     // 2: Reshape(cap, target_shape) -> value-dep!
			{Name: "cap_shape", Info: graph.ValueInfo{DataType: Int64}},    // 3: Shape(cap) -> pure shape-dep!
			{Name: "zero_idx", Info: graph.ValueInfo{DataType: Int64}},     // 4: constant
			{Name: "dim0", Info: graph.ValueInfo{DataType: Int64}},         // 5: Gather(cap_shape, zero_idx) -> pure shape-dep!
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Reshape", Inputs: []int{0, 1}, Outputs: []int{2}},
			{Index: 1, Operator: "Shape", Inputs: []int{0}, Outputs: []int{3}},
			{Index: 2, Operator: "Gather", Inputs: []int{3, 4}, Outputs: []int{5}},
		}
		plan := computeShapeMemoPlanWithInputs(values, steps, map[string]int{"reshaped": 2, "dim0": 5}, nil, []int{0})
		if !plan.active {
			t.Fatal("expected shapeMemo plan to be active")
		}
		if len(plan.inputIndices) != 1 || plan.inputIndices[0] != 0 {
			t.Fatalf("inputIndices = %v, want [0]", plan.inputIndices)
		}
		if plan.isStepMemoized(0) {
			t.Fatal("expected Reshape of captured tensor to NOT be memoized")
		}
		if !plan.isStepMemoized(1) || !plan.isStepMemoized(2) {
			t.Fatalf("expected Shape+Gather of captured tensor to be memoized, stepMemoized=%v", plan.stepMemoized)
		}
	})

	t.Run("ArgMax_is_shape_preserving", func(t *testing.T) {
		values := []operators.Value{
			{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32}},
			{Name: "idx", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "idx_shape", Info: graph.ValueInfo{DataType: Int64}},
		}
		steps := []operators.Step{
			{Index: 0, Operator: "ArgMax", Inputs: []int{0}, Outputs: []int{1}},
			{Index: 1, Operator: "Shape", Inputs: []int{1}, Outputs: []int{2}},
		}
		plan := computeShapeMemoPlan(values, steps, map[string]int{"idx_shape": 2}, nil)
		if !plan.active || !plan.isStepMemoized(1) {
			t.Fatalf("expected Shape(ArgMax(x)) to be memoized, got active=%v stepMemoized=%v", plan.active, plan.stepMemoized)
		}
	})

	t.Run("child_cache_isolation_and_gpu_shape_key", func(t *testing.T) {
		var root shapeMemoCache
		if root.child(nil) != nil {
			t.Fatal("expected nil child for nil plan")
		}
		var nilCache *shapeMemoCache
		if nilCache.child(&metalPlan{}) != nil {
			t.Fatal("expected nil child for nil receiver")
		}

		pThen := &metalPlan{}
		pElse := &metalPlan{}
		cThen := root.child(pThen)
		cElse := root.child(pElse)
		if cThen == cElse || root.child(pThen) != cThen {
			t.Fatal("expected distinct stable child caches per metalPlan")
		}

		cThen.store("k", &shapeMemoEntry{values: map[int]shapeMemoValue{}})
		if _, ok := cElse.lookup("k"); ok {
			t.Fatal("expected child caches to be isolated")
		}

		root.reset()
		if root.child(pThen) == cThen {
			t.Fatal("expected reset to clear child caches")
		}

		st := runStorage{values: make([]*tensor.Tensor, 2)}
		k1 := encodeInputShapeKeyWithGPU(&st, [][]int64{{2, 3}, {4}}, []int{0, 1})
		k2 := encodeInputShapeKeyWithGPU(&st, [][]int64{{2, 5}, {4}}, []int{0, 1})
		kMissing := encodeInputShapeKeyWithGPU(&st, nil, []int{0, 1})
		if k1 == k2 || k1 == kMissing {
			t.Fatalf("expected distinct keys for distinct GPU shapes")
		}
	})
}

func TestShapeMemoBoundedAndConcurrentSessions(t *testing.T) {
	// 1. Verify FIFO eviction and <= shapeMemoMaxEntries on root and child caches.
	var root shapeMemoCache
	pThen := &metalPlan{}
	pElse := &metalPlan{}
	for _, c := range []*shapeMemoCache{&root, root.child(pThen), root.child(pElse)} {
		for i := range shapeMemoMaxEntries * 3 {
			key := fmt.Sprintf("shape-%d", i)
			c.store(key, &shapeMemoEntry{values: map[int]shapeMemoValue{}, bytes: 16})
			if len(c.entries) > shapeMemoMaxEntries {
				t.Fatalf("cache entries %d exceeded shapeMemoMaxEntries %d", len(c.entries), shapeMemoMaxEntries)
			}
			if len(c.order) > shapeMemoMaxEntries {
				t.Fatalf("cache order len %d exceeded shapeMemoMaxEntries %d", len(c.order), shapeMemoMaxEntries)
			}
		}
		if _, ok := c.lookup("shape-0"); ok {
			t.Fatal("expected oldest entry to be evicted")
		}
		lastKey := fmt.Sprintf("shape-%d", shapeMemoMaxEntries*3-1)
		if _, ok := c.lookup(lastKey); !ok {
			t.Fatalf("expected newest entry %s to remain cached", lastKey)
		}
		// Entries larger than shapeMemoMaxBytes must be rejected.
		c.store("too-big", &shapeMemoEntry{bytes: shapeMemoMaxBytes + 1})
		if _, ok := c.lookup("too-big"); ok {
			t.Fatal("expected oversized entry to be rejected")
		}
	}

	root.reset()
	if len(root.entries) != 0 || len(root.order) != 0 || len(root.children) != 0 {
		t.Fatalf("expected reset to clear root cache, got entries=%d order=%d children=%d",
			len(root.entries), len(root.order), len(root.children))
	}

	// 2. Concurrent Session.Run calls on separate sessions from the same Model
	//    with varying shapes and an If subgraph, verifying zero races and
	//    bounded per-session shapeMemo caches.
	ctx := context.Background()
	thenGraph := &onnxpb.GraphProto{
		Name: proto.String("then_branch"),
		Node: []*onnxpb.NodeProto{
			{OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"y"}},
		},
		Output: []*onnxpb.ValueInfoProto{ifDynamicValueInfo("y", int32(onnxpb.TensorProto_INT64), []int64{-1})},
	}
	elseGraph := &onnxpb.GraphProto{
		Name: proto.String("else_branch"),
		Node: []*onnxpb.NodeProto{
			{OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"x_shape"}},
			{OpType: proto.String("Neg"), Input: []string{"x_shape"}, Output: []string{"y"}},
		},
		Output: []*onnxpb.ValueInfoProto{ifDynamicValueInfo("y", int32(onnxpb.TensorProto_INT64), []int64{-1})},
	}
	rawModel := marshalIfModel(t, &onnxpb.ModelProto{
		IrVersion:   proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(19)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("if_concurrent_shape_memo"),
			Input: []*onnxpb.ValueInfoProto{
				ifValueInfo("cond", int32(onnxpb.TensorProto_BOOL), nil),
				{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{
						Value: &onnxpb.TypeProto_TensorType{
							TensorType: &onnxpb.TypeProto_Tensor{
								ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
								Shape: &onnxpb.TensorShapeProto{
									Dim: []*onnxpb.TensorShapeProto_Dimension{
										{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "rows"}},
										{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "cols"}},
									},
								},
							},
						},
					},
				},
			},
			Output: []*onnxpb.ValueInfoProto{ifDynamicValueInfo("y", int32(onnxpb.TensorProto_INT64), []int64{-1})},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("If"),
					Input:  []string{"cond"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenGraph},
						{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseGraph},
					},
				},
			},
		},
	})

	model, err := LoadBytes(ctx, rawModel, Options{})
	if err != nil {
		t.Fatalf("LoadBytes() = %v", err)
	}
	defer func() { _ = model.Close() }()

	const numSessions = 4
	var wg sync.WaitGroup
	errs := make(chan error, numSessions*2)
	for sIdx := range numSessions {
		sess, sErr := model.NewSession()
		if sErr != nil {
			t.Fatalf("NewSession(%d) = %v", sIdx, sErr)
		}
		wg.Add(1)
		go func(sess *Session, id int) {
			defer wg.Done()
			defer func() { _ = sess.Close() }()
			for iter := range 16 {
				rows := int64(1 + (iter+id)%12)
				cols := int64(2 + (iter*3+id)%7)
				condVal := (iter+id)%2 == 0
				condT, cErr := NewBool(nil, []bool{condVal})
				if cErr != nil {
					errs <- cErr
					return
				}
				xT, xErr := NewFloat32([]int64{rows, cols}, make([]float32, rows*cols))
				if xErr != nil {
					errs <- xErr
					return
				}
				outs, rErr := sess.Run(ctx, map[string]*Tensor{"cond": condT, "x": xT}, RunOptions{})
				if rErr != nil {
					errs <- rErr
					return
				}
				got, gErr := outs[0].Tensor.Int64Values()
				if gErr != nil {
					errs <- gErr
					return
				}
				want := []int64{rows, cols}
				if !condVal {
					want = []int64{-rows, -cols}
				}
				if !slices.Equal(got, want) {
					errs <- fmt.Errorf("session %d iter %d cond=%v got %v want %v", id, iter, condVal, got, want)
					return
				}
			}
			if len(sess.shapeMemo.entries) > shapeMemoMaxEntries {
				errs <- fmt.Errorf("session %d shapeMemo entries %d > %d", id, len(sess.shapeMemo.entries), shapeMemoMaxEntries)
			}
		}(sess, sIdx)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Fatal(e)
	}

	// 3. Overlapping Run on a single Session must return ErrBusy without racing.
	single, err := model.NewSession()
	if err != nil {
		t.Fatalf("NewSession(single) = %v", err)
	}
	defer func() { _ = single.Close() }()

	condT, _ := NewBool(nil, []bool{true})
	xT, _ := NewFloat32([]int64{2, 3}, make([]float32, 6))
	var swg sync.WaitGroup
	for range 8 {
		swg.Add(1)
		go func() {
			defer swg.Done()
			for range 10 {
				if _, rErr := single.Run(ctx, map[string]*Tensor{"cond": condT, "x": xT}, RunOptions{}); rErr != nil && !errors.Is(rErr, ErrBusy) {
					t.Errorf("unexpected error on overlapping Run: %v", rErr)
				}
			}
		}()
	}
	swg.Wait()
}

func TestMetalNewLoweringsPureGoCoverage(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	plan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "x2x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "pads", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "cval", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "reps", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "reps_one", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "reps_big", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "bchw", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "bnc", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "i64", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true}},
			{Name: "out", Info: graph.ValueInfo{DataType: Float32}},
		},
		lifetimes: &valueLifetimes{
			owners:  make([]int, 10),
			pinned:  make([]bool, 10),
			members: make([][]int, 10),
		},
	}

	for i := range 10 {
		plan.lifetimes.owners[i] = i
		plan.lifetimes.members[i] = []int{i}
	}

	eval, err := newEvaluation(context.Background(), plan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[1] = mustTensorI64(t, []int64{4}, []int64{1, 1, 1, 1})
	eval.storage.values[2] = mustTensorF32(t, []int64{1}, []float32{0.5})
	eval.storage.values[3] = mustTensorI64(t, []int64{2}, []int64{2, 3})
	eval.storage.values[4] = mustTensorI64(t, []int64{2}, []int64{1, 1})
	eval.storage.values[5] = mustTensorI64(t, []int64{2}, []int64{512, 1})
	eval.storage.values[6] = mustTensorF32(t, []int64{1, 2, 2, 2}, make([]float32, 8))
	eval.storage.values[7] = mustTensorF32(t, []int64{1, 3, 2}, make([]float32, 6))
	eval.storage.values[8] = mustTensorI64(t, []int64{2}, []int64{1, 2})

	mp := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal},
		weights:                make(map[int]*gpu.Tensor),
		transposedWeights:      make(map[int]*gpu.Tensor),
		foldedConvs:            make(map[int]foldedConv),
		foldedBNStep:           make(map[int]int),
		fusedTransposeStep:     make(map[int]fusedTransposeInfo),
		fusedMatMulStep:        make(map[int]int),
		scalarFloat32Constants: make(map[int]float32),
	}

	m := newMetalEvaluation(context.Background(), mp, newMetalCache(nil), len(plan.values))

	// Fallback cases (handled=false, err=nil).
	fallbacks := []operators.Step{
		{Operator: "Neg", Inputs: []int{8}, Outputs: []int{9}},
		{Operator: "Reciprocal", Inputs: []int{8}, Outputs: []int{9}},
		{Operator: "HardSigmoid", Alpha: 0.2, Beta: 0.5, Inputs: []int{8}, Outputs: []int{9}},
		{Operator: "HardSwish", Inputs: []int{8}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{8, 1}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "invalid", Inputs: []int{0, 1}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{8, 3}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "ii->", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "ii,ij->j", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "ij,k->j", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "ij,kk->j", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "ij,jk->i", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "invalid", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Pad", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1, 0}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1, 2, 0}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1, 2, 3}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 3}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{0, 0}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{0, 1}, Outputs: []int{9}},
	}
	for _, step := range fallbacks {
		handled, fErr := m.tryStep(eval, step)
		if handled || fErr != nil {
			t.Fatalf("tryStep(%s) fallback = (%v, %v), want (false, nil)", step.Operator, handled, fErr)
		}
	}

	// Reserve ErrLimit paths.
	eval.budget.limits.MaxTensorBytes = 2
	validOps := []operators.Step{
		{Operator: "Neg", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Reciprocal", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "HardSigmoid", Alpha: 0.2, Beta: 0.5, Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "HardSwish", Inputs: []int{0}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1, 2}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "reflect", Inputs: []int{0, 1}, Outputs: []int{9}},
		{Operator: "Pad", PadMode: "edge", Inputs: []int{0, 1}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{0, 3}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{0, 4}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "bchw, bnc -> bnhw", Inputs: []int{6, 7}, Outputs: []int{9}},
		{Operator: "Einsum", EinsumEquation: "ij,jk->ik", Inputs: []int{0, 0}, Outputs: []int{9}},
	}
	for _, step := range validOps {
		handled, lErr := m.tryStep(eval, step)
		if !handled || !errors.Is(lErr, ErrLimit) {
			t.Fatalf("tryStep(%s) reserve = (%v, %v), want (true, ErrLimit)", step.Operator, handled, lErr)
		}
	}

	// Nil-device error paths (pure-Go validation succeeds).
	eval.budget.limits.MaxTensorBytes = 1 << 20
	for _, step := range validOps {
		handled, dErr := m.tryStep(eval, step)
		if !handled || dErr == nil {
			t.Fatalf("tryStep(%s) nil device = (%v, %v), want (true, error)", step.Operator, handled, dErr)
		}
	}

	// Resident dummy GPU tensor paths exercise ensureDType / acquireBufferForDType / all-one Tile fast path.
	dummyGPU := &gpu.Tensor{}
	m.values[0] = dummyGPU
	m.shapes[0] = []int64{2, 2}
	m.roots[0] = dummyGPU
	m.values[6] = dummyGPU
	m.shapes[6] = []int64{1, 2, 2, 2}
	m.values[7] = dummyGPU
	m.shapes[7] = []int64{1, 3, 2}
	for _, step := range validOps {
		handled, dErr := m.tryStep(eval, step)
		if !handled {
			t.Fatalf("tryStep(%s) resident dummy = (%v, %v), want handled=true", step.Operator, handled, dErr)
		}
	}

	// tryPad with Float16 constant value and negative/overflow pad amounts.
	eval.storage.values[2] = nil
	eval.storage.setExt(2, extValue{float16s: newOwnedScalarTensor(Float16, []int64{1}, []uint16{float32ToFloat16(0.5)})})
	if handled, pErr := m.tryStep(eval, operators.Step{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1, 2}, Outputs: []int{9}}); !handled || pErr == nil {
		t.Fatalf("tryPad fp16 const = (%v, %v), want (true, error)", handled, pErr)
	}
	eval.storage.values[1] = mustTensorI64(t, []int64{4}, []int64{-5, -5, -5, -5})
	if handled, pErr := m.tryStep(eval, operators.Step{Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1}, Outputs: []int{9}}); handled || pErr != nil {
		t.Fatalf("tryPad negative overflow = (%v, %v), want (false, nil)", handled, pErr)
	}
	// tryTile with repeat > 256 is now handled via Scope.Tile (returns error on dummy device).
	eval.storage.values[4] = mustTensorI64(t, []int64{2}, []int64{1, 300})
	if handled, tErr := m.tryStep(eval, operators.Step{Operator: "Tile", Inputs: []int{0, 4}, Outputs: []int{9}}); !handled || tErr == nil {
		t.Fatalf("tryTile repeat>256 = (%v, %v), want (true, error)", handled, tErr)
	}
}

func TestDeviceGPUAndVulkanOptions(t *testing.T) {
	cases := []struct {
		dev   Device
		valid bool
		isGPU bool
		name  string
	}{
		{DeviceCPU, true, false, "cpu"},
		{DeviceMetal, true, true, "metal"},
		{DeviceGPU, true, true, "gpu"},
		{DeviceVulkan, true, true, "vulkan"},
		{Device(99), false, false, "invalid"},
	}
	for _, tc := range cases {
		if tc.dev.Valid() != tc.valid {
			t.Errorf("%v.Valid() = %v, want %v", tc.dev, tc.dev.Valid(), tc.valid)
		}
		if tc.dev.isGPU() != tc.isGPU {
			t.Errorf("%v.isGPU() = %v, want %v", tc.dev, tc.dev.isGPU(), tc.isGPU)
		}
		if tc.dev.String() != tc.name {
			t.Errorf("%v.String() = %q, want %q", tc.dev, tc.dev.String(), tc.name)
		}
	}

	for _, dev := range []Device{DeviceGPU, DeviceVulkan} {
		opts := ExecutionOptions{
			Device:              dev,
			WeightPrecision:     WeightFloat16,
			ActivationPrecision: ActivationFloat16,
		}
		if _, err := opts.normalized(); err != nil {
			t.Errorf("%s normalized() = %v, want nil", dev, err)
		}
	}
	if _, err := (ExecutionOptions{Device: DeviceCPU, WeightPrecision: WeightFloat16}).normalized(); err == nil {
		t.Errorf("CPU + WeightFloat16 should fail")
	}
	if _, err := (ExecutionOptions{Device: DeviceCPU, ActivationPrecision: ActivationFloat16}).normalized(); err == nil {
		t.Errorf("CPU + ActivationFloat16 should fail")
	}
}

func TestRFDetrGPUOpPlannersAndInt64AsInt32(t *testing.T) {
	// resolveGridSampleConfig
	if gm, pm, ok := resolveGridSampleConfig("", ""); !ok || gm != gpu.GridSampleBilinear || pm != gpu.GridSamplePadZeros {
		t.Fatalf("default grid sample config = (%v, %v, %v)", gm, pm, ok)
	}
	if gm, pm, ok := resolveGridSampleConfig("linear", "border"); !ok || gm != gpu.GridSampleBilinear || pm != gpu.GridSamplePadBorder {
		t.Fatalf("linear/border grid sample config = (%v, %v, %v)", gm, pm, ok)
	}
	if gm, pm, ok := resolveGridSampleConfig("nearest", "reflection"); !ok || gm != gpu.GridSampleNearest || pm != gpu.GridSamplePadReflection {
		t.Fatalf("nearest/reflection grid sample config = (%v, %v, %v)", gm, pm, ok)
	}
	if _, _, ok := resolveGridSampleConfig("cubic", "zeros"); ok {
		t.Fatalf("expected cubic mode rejected")
	}
	if _, _, ok := resolveGridSampleConfig("bilinear", "wrap"); ok {
		t.Fatalf("expected wrap padding rejected")
	}

	// planGridSample
	gsStep := operators.Step{Operator: "GridSample", Inputs: []int{0, 1}, Outputs: []int{2}, GridSampleMode: "bilinear", GridSamplePaddingMode: "zeros"}
	if out, gm, pm, ok := planGridSample(gsStep, Float32, []int64{1, 4, 8, 8}, Float32, []int64{1, 2, 3, 2}); !ok || len(out) != 4 || out[2] != 2 || out[3] != 3 || gm != gpu.GridSampleBilinear || pm != gpu.GridSamplePadZeros {
		t.Fatalf("planGridSample valid = (%v, %v, %v, %v)", out, gm, pm, ok)
	}
	if _, _, _, ok := planGridSample(operators.Step{Inputs: []int{0}}, Float32, []int64{1, 4, 8, 8}, Float32, []int64{1, 2, 3, 2}); ok {
		t.Fatalf("planGridSample short inputs should fail")
	}
	if _, _, _, ok := planGridSample(gsStep, Int32, []int64{1, 4, 8, 8}, Float32, []int64{1, 2, 3, 2}); ok {
		t.Fatalf("planGridSample non-float32 should fail")
	}
	if _, _, _, ok := planGridSample(gsStep, Float32, []int64{1, 4, 8, 8}, Float32, []int64{2, 2, 3, 2}); ok {
		t.Fatalf("planGridSample batch mismatch should fail")
	}
	badGS := gsStep
	badGS.GridSampleMode = "cubic"
	if _, _, _, ok := planGridSample(badGS, Float32, []int64{1, 4, 8, 8}, Float32, []int64{1, 2, 3, 2}); ok {
		t.Fatalf("planGridSample bad mode should fail")
	}

	// planTopK
	k2 := mustTensorI64(t, []int64{1}, []int64{2})
	k0 := mustTensorI64(t, []int64{1}, []int64{0})
	kBig := mustTensorI64(t, []int64{1}, []int64{10})
	kTwo := mustTensorI64(t, []int64{2}, []int64{1, 2})
	topkStep := operators.Step{Operator: "TopK", Inputs: []int{0, 1}, Outputs: []int{2, 3}, Axis: -1, TopKLargest: true, TopKSorted: true}
	if out, ax, k, largest, sorted, ok := planTopK(topkStep, Float32, []int64{2, 5}, k2); !ok || ax != 1 || k != 2 || !largest || !sorted || out[0] != 2 || out[1] != 2 {
		t.Fatalf("planTopK valid = (%v, %d, %d, %v, %v, %v)", out, ax, k, largest, sorted, ok)
	}
	if _, _, _, _, _, ok := planTopK(operators.Step{Inputs: []int{0, 1}, Outputs: []int{2}}, Float32, []int64{2, 5}, k2); ok {
		t.Fatalf("planTopK 1 output should fail")
	}
	if _, _, _, _, _, ok := planTopK(topkStep, Int64, []int64{2, 5}, k2); ok {
		t.Fatalf("planTopK non-float32 should fail")
	}
	if _, _, _, _, _, ok := planTopK(topkStep, Float32, []int64{2, 5}, nil); ok {
		t.Fatalf("planTopK nil k should fail")
	}
	if _, _, _, _, _, ok := planTopK(topkStep, Float32, []int64{2, 5}, k0); ok {
		t.Fatalf("planTopK k=0 should fail")
	}
	if _, _, _, _, _, ok := planTopK(topkStep, Float32, []int64{2, 5}, kBig); ok {
		t.Fatalf("planTopK k>dim should fail")
	}
	if _, _, _, _, _, ok := planTopK(topkStep, Float32, []int64{2, 5}, kTwo); ok {
		t.Fatalf("planTopK len(k)!=1 should fail")
	}

	// planGatherElements
	geStep := operators.Step{Operator: "GatherElements", Inputs: []int{0, 1}, Outputs: []int{2}, Axis: -1}
	if out, ax, ok := planGatherElements(geStep, Float32, []int64{2, 4}, Int64, []int64{2, 3}, true); !ok || ax != 1 || out[0] != 2 || out[1] != 3 {
		t.Fatalf("planGatherElements valid = (%v, %d, %v)", out, ax, ok)
	}
	if _, _, ok := planGatherElements(operators.Step{Inputs: []int{0}, Outputs: []int{2}}, Float32, []int64{2, 4}, Int64, []int64{2, 3}, true); ok {
		t.Fatalf("planGatherElements short inputs should fail")
	}
	if _, _, ok := planGatherElements(geStep, Float32, []int64{2, 4}, Int64, []int64{2, 3}, false); ok {
		t.Fatalf("planGatherElements non-GPU-int32 should fail")
	}
	if _, _, ok := planGatherElements(geStep, Int32, []int64{2, 4}, Int64, []int64{2, 3}, true); ok {
		t.Fatalf("planGatherElements non-float32 data should fail")
	}
	if _, _, ok := planGatherElements(geStep, Float32, []int64{1, 1, 1, 1, 1, 1, 1}, Int64, []int64{1, 1, 1, 1, 1, 1, 1}, true); ok {
		t.Fatalf("planGatherElements rank 7 should fail")
	}
	if _, _, ok := planGatherElements(geStep, Float32, []int64{2, 4}, Int64, []int64{2}, true); ok {
		t.Fatalf("planGatherElements rank mismatch should fail")
	}
	if _, _, ok := planGatherElements(geStep, Float32, []int64{2, 4}, Int64, []int64{3, 3}, true); ok {
		t.Fatalf("planGatherElements non-axis overflow should fail")
	}

	// planTileGPU
	repOK := mustTensorI64(t, []int64{2}, []int64{2, 3})
	repZero := mustTensorI64(t, []int64{2}, []int64{1, 0})
	repMismatch := mustTensorI64(t, []int64{3}, []int64{1, 1, 1})
	if out, reps, ok := planTileGPU(Float32, []int64{2, 3}, repOK, false); !ok || out[0] != 4 || out[1] != 9 || reps[1] != 3 {
		t.Fatalf("planTileGPU float32 = (%v, %v, %v)", out, reps, ok)
	}
	if out, _, ok := planTileGPU(Int64, []int64{2, 3}, repOK, true); !ok || out[0] != 4 || out[1] != 9 {
		t.Fatalf("planTileGPU int64-as-int32 = (%v, %v)", out, ok)
	}
	if _, _, ok := planTileGPU(Int64, []int64{2, 3}, repOK, false); ok {
		t.Fatalf("planTileGPU int64 non-GPU-int32 should fail")
	}
	if _, _, ok := planTileGPU(Float32, nil, repOK, false); ok {
		t.Fatalf("planTileGPU rank 0 should fail")
	}
	if _, _, ok := planTileGPU(Float32, []int64{2, 3}, nil, false); ok {
		t.Fatalf("planTileGPU nil repeats should fail")
	}
	if _, _, ok := planTileGPU(Float32, []int64{2, 3}, repZero, false); ok {
		t.Fatalf("planTileGPU zero repeat should fail")
	}
	if _, _, ok := planTileGPU(Float32, []int64{2, 3}, repMismatch, false); ok {
		t.Fatalf("planTileGPU mismatch repeats should fail")
	}

	// int32SliceToInt64 & allRepeatsOne
	gotI64 := int32SliceToInt64([]int32{-1, 0, 42})
	if len(gotI64) != 3 || gotI64[0] != -1 || gotI64[1] != 0 || gotI64[2] != 42 {
		t.Fatalf("int32SliceToInt64 = %v", gotI64)
	}
	if !allRepeatsOne([]int64{1, 1, 1}) || allRepeatsOne([]int64{1, 2, 1}) {
		t.Fatalf("allRepeatsOne failed")
	}

	// publishInt64AsInt32 / publishInt64AsInt32Alias / valueMeta / logicalDTypeOf / retireValue / reset
	i64Info := graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 2}}}
	f32Info := graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 2}}}
	values := []operators.Value{
		{Name: "idx0", Info: i64Info},
		{Name: "idx1", Info: i64Info},
		{Name: "bad", Info: f32Info},
	}
	plan := &executionPlan{values: values, limits: Limits{MaxRank: 8, MaxDimension: 1024}}
	eval := &evaluation{ctx: context.Background(), plan: plan, storage: runStorage{values: make([]*tensor.Tensor, len(values))}}
	m := newMetalEvaluation(context.Background(), &metalPlan{}, &metalCache{}, len(values))
	dummy := &gpu.Tensor{}
	if err := m.publishInt64AsInt32(eval, 0, dummy, nil, []int64{1, 2}); err != nil {
		t.Fatalf("publishInt64AsInt32 err: %v", err)
	}
	if err := m.publishInt64AsInt32(eval, 2, dummy, nil, []int64{1, 2}); err == nil {
		t.Fatalf("publishInt64AsInt32 wrong dtype should fail")
	}
	if dt, sh := m.valueMeta(eval, 0); dt != Int64 || len(sh) != 2 {
		t.Fatalf("valueMeta(idx0) = (%v, %v)", dt, sh)
	}
	if dt := m.logicalDTypeOf(0); dt != Int64 {
		t.Fatalf("logicalDTypeOf(idx0) = %v", dt)
	}
	if err := m.publishInt64AsInt32Alias(eval, 1, 0, dummy, []int64{1, 2}); err != nil {
		t.Fatalf("publishInt64AsInt32Alias err: %v", err)
	}
	if err := m.publishInt64AsInt32Alias(eval, 2, 0, dummy, []int64{1, 2}); err == nil {
		t.Fatalf("publishInt64AsInt32Alias wrong dtype should fail")
	}
	if !m.int64AsInt32[1] || m.int64AsFloat32[1] {
		t.Fatalf("expected int64AsInt32[1]=true, int64AsFloat32[1]=false")
	}
	m.retireValue(0)
	if m.int64AsInt32[0] {
		t.Fatalf("expected retireValue to clear int64AsInt32[0]")
	}
	m.reset(context.Background(), &metalPlan{}, &metalCache{}, len(values))
	if m.int64AsInt32[1] {
		t.Fatalf("expected reset to clear int64AsInt32[1]")
	}

	// Exercise ultra-thin try* dispatch paths (fallback, ErrLimit, and closed-device errors).
	dValues := make([]operators.Value, 10)
	for i := range dValues {
		dValues[i] = operators.Value{Name: "v", Info: graph.ValueInfo{DataType: Float32}}
	}
	dValues[1].Info.DataType = Int64
	dValues[3].Info.DataType = Int64
	dValues[4].Info.DataType = Int64
	dValues[5].Info.DataType = Int64
	dValues[8].Info.DataType = Int64
	dPlan := &executionPlan{
		values:    dValues,
		limits:    Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20},
		lifetimes: &valueLifetimes{owners: make([]int, 10), pinned: make([]bool, 10), members: make([][]int, 10)},
	}
	for i := range dPlan.lifetimes.members {
		dPlan.lifetimes.owners[i] = i
		dPlan.lifetimes.members[i] = []int{i}
	}
	dEval, err := newEvaluation(context.Background(), dPlan)
	if err != nil {
		t.Fatal(err)
	}
	dEval.storage.values[0] = mustTensorF32(t, []int64{1, 2, 2, 2}, make([]float32, 8))
	dEval.storage.values[1] = mustTensorI64(t, []int64{1}, []int64{2})
	dEval.storage.values[2] = mustTensorF32(t, []int64{1, 2, 2, 2}, make([]float32, 8))
	dEval.storage.values[3] = mustTensorI64(t, []int64{2}, []int64{1, 1})
	dEval.storage.values[4] = mustTensorI64(t, []int64{2}, []int64{2, 1})
	dEval.storage.values[6] = mustTensorF32(t, []int64{2, 4}, make([]float32, 8))
	dEval.storage.values[7] = mustTensorF32(t, []int64{2, 4}, make([]float32, 8))
	dMP := &metalPlan{options: ExecutionOptions{Device: DeviceMetal}, weights: map[int]*gpu.Tensor{}}
	dm := newMetalEvaluation(context.Background(), dMP, newMetalCache(nil), len(dValues))

	// Fallbacks (handled=false, err=nil)
	for _, st := range []operators.Step{
		{Operator: "GridSample", Inputs: []int{0, 1}, Outputs: []int{9}},
		{Operator: "TopK", Inputs: []int{1, 1}, Outputs: []int{9, 8}},
		{Operator: "GatherElements", Inputs: []int{0, 1}, Outputs: []int{9}},
		{Operator: "Sin", Inputs: []int{1}, Outputs: []int{9}},
		{Operator: "Cos", Inputs: []int{1}, Outputs: []int{9}},
		{Operator: "ReduceMax", Inputs: []int{1}, Outputs: []int{9}},
		{Operator: "ReduceMin", Inputs: []int{1}, Outputs: []int{9}},
	} {
		if handled, sErr := dm.tryStep(dEval, st); handled || sErr != nil {
			t.Fatalf("tryStep(%s) fallback = (%v, %v), want (false, nil)", st.Operator, handled, sErr)
		}
	}

	// Resident/valid inputs with closed cache -> handled=true, err!=nil
	dm.values[0] = dummy
	dm.shapes[0] = []int64{1, 2, 2, 2}
	dm.values[2] = dummy
	dm.shapes[2] = []int64{1, 2, 2, 2}
	dm.values[6] = dummy
	dm.shapes[6] = []int64{2, 4}
	dm.stepPosition = 0
	dm.values[8] = dummy
	dm.shapes[8] = []int64{2, 3}
	dm.int64AsInt32[8] = true
	for _, st := range []operators.Step{
		{Operator: "GridSample", GridSampleMode: "bilinear", GridSamplePaddingMode: "zeros", Inputs: []int{0, 2}, Outputs: []int{9}},
		{Operator: "TopK", Axis: -1, TopKLargest: true, TopKSorted: true, Inputs: []int{6, 1}, Outputs: []int{9, 5}},
		{Operator: "GatherElements", Axis: -1, Inputs: []int{6, 8}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{8, 4}, Outputs: []int{9}},
		{Operator: "Tile", Inputs: []int{8, 3}, Outputs: []int{9}},
		{Operator: "Sin", Inputs: []int{6}, Outputs: []int{9}},
		{Operator: "Cos", Inputs: []int{6}, Outputs: []int{9}},
		{Operator: "ReduceMax", Axes: []int64{-1}, Inputs: []int{6}, Outputs: []int{9}},
		{Operator: "ReduceMin", Axes: []int64{-1}, Inputs: []int{6}, Outputs: []int{9}},
	} {
		if handled, sErr := dm.tryStep(dEval, st); !handled {
			t.Fatalf("tryStep(%s) valid = (%v, %v), want handled=true", st.Operator, handled, sErr)
		}
	}

	// ErrLimit paths for GridSample, TopK, GatherElements
	dEval.budget.limits.MaxTensorBytes = 2
	for _, st := range []operators.Step{
		{Operator: "GridSample", GridSampleMode: "bilinear", GridSamplePaddingMode: "zeros", Inputs: []int{0, 2}, Outputs: []int{9}},
		{Operator: "TopK", Axis: -1, TopKLargest: true, TopKSorted: true, Inputs: []int{6, 1}, Outputs: []int{9, 5}},
		{Operator: "GatherElements", Axis: -1, Inputs: []int{6, 8}, Outputs: []int{9}},
	} {
		if handled, sErr := dm.tryStep(dEval, st); !handled || sErr == nil {
			t.Fatalf("tryStep(%s) ErrLimit = (%v, %v), want (true, error)", st.Operator, handled, sErr)
		}
	}

	// prepareTypedInput upload error path, allocScopeDst error path, and materializeValue int64AsInt32 shape error.
	dm.values[0] = nil
	if _, _, pErr := dm.prepareTypedInput(dEval, 0, gpu.Float32); pErr == nil {
		t.Fatalf("expected prepareTypedInput error on closed cache")
	}
	if _, _, aErr := dm.allocScopeDst(gpu.Float32, []int64{2, 2}, "test"); aErr == nil {
		t.Fatalf("expected allocScopeDst error on closed cache")
	}
	if handled, eErr := dm.execTypedScopeOp(dEval, 0, 9, []int64{2, 4}, []int{6}, false, "test", func([]*gpu.Tensor, *gpu.Tensor) error { return nil }); !handled || eErr == nil {
		t.Fatalf("expected execTypedScopeOp error on closed cache, got (%v, %v)", handled, eErr)
	}
	if _, fErr := dm.finishInt32IndexDownload(dEval, 8, []int64{2}, []int32{1, 2, 3}); fErr == nil {
		t.Fatalf("expected finishInt32IndexDownload shape mismatch error")
	}
	if out, fErr := dm.finishInt32IndexDownload(dEval, 8, []int64{2}, []int32{4, 7}); fErr != nil || out == nil {
		t.Fatalf("finishInt32IndexDownload valid = (%v, %v), want non-nil tensor", out, fErr)
	}
	dEval.storage.values[8] = nil
	dm.stepPosition = 0
	dm.values[8] = dummy
	dm.shapes[8] = []int64{-1}
	dm.int64AsInt32[8] = true
	if _, mErr := dm.materialize(dEval, 8); mErr == nil {
		t.Fatalf("expected materialize int64AsInt32 invalid shape error")
	}
	dm.shapes[8] = []int64{2}
	if _, mErr := dm.materialize(dEval, 8); mErr == nil {
		t.Fatalf("expected materialize int64AsInt32 closed-tensor download error")
	}
	// tryTile with non-resident float32 input error path.
	dEval.budget.limits.MaxTensorBytes = 1 << 20
	if handled, tErr := dm.tryStep(dEval, operators.Step{Operator: "Tile", Inputs: []int{6, 4}, Outputs: []int{9}}); !handled || tErr == nil {
		t.Fatalf("tryTile closed cache = (%v, %v), want (true, error)", handled, tErr)
	}
	// tryGridSample with non-resident grid error path.
	dm.values[0] = dummy
	dm.values[2] = nil
	if handled, gErr := dm.tryStep(dEval, operators.Step{Operator: "GridSample", GridSampleMode: "bilinear", GridSamplePaddingMode: "zeros", Inputs: []int{0, 2}, Outputs: []int{9}}); !handled || gErr == nil {
		t.Fatalf("tryGridSample missing grid = (%v, %v), want (true, error)", handled, gErr)
	}
	// tryTopK with non-resident src error path.
	dm.values[6] = nil
	if handled, tkErr := dm.tryStep(dEval, operators.Step{Operator: "TopK", Axis: -1, TopKLargest: true, TopKSorted: true, Inputs: []int{6, 1}, Outputs: []int{9, 5}}); !handled || tkErr == nil {
		t.Fatalf("tryTopK missing src = (%v, %v), want (true, error)", handled, tkErr)
	}
	// tryGatherElements with non-resident data error path.
	dm.shapes[8] = []int64{2, 3}
	if handled, geErr := dm.tryStep(dEval, operators.Step{Operator: "GatherElements", Axis: -1, Inputs: []int{6, 8}, Outputs: []int{9}}); !handled || geErr == nil {
		t.Fatalf("tryGatherElements missing data = (%v, %v), want (true, error)", handled, geErr)
	}

	// tryIf propagating an int64AsInt32 tensor from parent capture -> subgraph output -> parent output.
	bt, err := newBoolTensor([]int64{1}, []bool{true})
	if err != nil {
		t.Fatal(err)
	}
	dEval.storage.setExt(5, extValue{bools: bt})
	dValues[5].Info.DataType = Bool
	dValues[9].Info.DataType = Int64
	subValues := []operators.Value{{Name: "cap_idx", Info: graph.ValueInfo{DataType: Int64}}}
	thenPlan := &executionPlan{
		values:        subValues,
		outputIndices: []int{0},
		lifetimes:     &valueLifetimes{owners: []int{0}, pinned: []bool{false}, members: [][]int{{0}}},
		metal:         &metalPlan{options: ExecutionOptions{Device: DeviceMetal}},
	}
	dPlan.ifPlans = []*ifBranchPlan{{thenPlan: thenPlan, elsePlan: thenPlan}}
	dm.stepPosition = 0
	dm.values[8] = dummy
	dm.shapes[8] = []int64{2, 3}
	dm.int64AsInt32[8] = true
	if handled, ifErr := dm.tryStep(dEval, operators.Step{
		Index:        0,
		Operator:     "If",
		Inputs:       []int{5},
		Outputs:      []int{9},
		ThenCaptures: []operators.CaptureBinding{{ParentIndex: 8, SubgraphIndex: 0}},
	}); !handled || ifErr != nil {
		t.Fatalf("tryIf int64AsInt32 = (%v, %v), want (true, nil)", handled, ifErr)
	}
	if !dm.int64AsInt32[9] || dm.int64AsFloat32[9] {
		t.Fatalf("expected tryIf output 9 to preserve int64AsInt32=true, int64AsFloat32=false")
	}

	// recordViews helper and planEinsumMatMulShapes (2D and 3D paths).
	beforeViews := len(dm.views)
	dm.recordViews(nil, dummy)
	if len(dm.views) != beforeViews+1 {
		t.Fatalf("recordViews len = %d, want %d", len(dm.views), beforeViews+1)
	}
	a2, b2, c2, bat2 := planEinsumMatMulShapes(1, 2, 3, 4)
	if bat2 || !slices.Equal(a2, []int64{2, 4}) || !slices.Equal(b2, []int64{4, 3}) || !slices.Equal(c2, []int64{2, 3}) {
		t.Fatalf("planEinsumMatMulShapes(2D) = (%v, %v, %v, %v)", a2, b2, c2, bat2)
	}
	a3, b3, c3, bat3 := planEinsumMatMulShapes(5, 2, 3, 4)
	if !bat3 || !slices.Equal(a3, []int64{5, 2, 4}) || !slices.Equal(b3, []int64{5, 4, 3}) || !slices.Equal(c3, []int64{5, 2, 3}) {
		t.Fatalf("planEinsumMatMulShapes(3D) = (%v, %v, %v, %v)", a3, b3, c3, bat3)
	}
}

func TestMetalCPUOnlyBorrowedAndInt32Paths(t *testing.T) {
	dummy := &gpu.Tensor{}
	f32Info := graph.ValueInfo{DataType: Float32}
	i64Info := graph.ValueInfo{DataType: Int64}
	i32Info := graph.ValueInfo{DataType: Int32}

	values := []operators.Value{
		{Name: "data_f32", Info: f32Info},   // 0
		{Name: "data_i64", Info: i64Info},   // 1
		{Name: "idx_i64", Info: i64Info},    // 2
		{Name: "idx_i64_hi", Info: i64Info}, // 3
		{Name: "idx_i32", Info: i32Info},    // 4
		{Name: "shape_eq", Info: i64Info},   // 5
		{Name: "shape_big", Info: i64Info},  // 6
		{Name: "starts", Info: i64Info},     // 7
		{Name: "ends", Info: i64Info},       // 8
		{Name: "axes", Info: i64Info},       // 9
		{Name: "steps", Info: i64Info},      // 10
		{Name: "borrowed", Info: f32Info},   // 11
		{Name: "out", Info: i64Info},        // 12
		{Name: "out_f32", Info: f32Info},    // 13
		{Name: "idx_bad", Info: i64Info},    // 14
		{Name: "idx_none", Info: f32Info},   // 15
	}
	plan := &executionPlan{
		values:    values,
		limits:    Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20},
		lifetimes: &valueLifetimes{owners: make([]int, len(values)), pinned: make([]bool, len(values)), members: make([][]int, len(values))},
	}
	for i := range plan.lifetimes.members {
		plan.lifetimes.owners[i] = i
		plan.lifetimes.members[i] = []int{i}
	}
	eval, err := newEvaluation(context.Background(), plan)
	if err != nil {
		t.Fatal(err)
	}
	eval.storage.values[2] = mustTensorI64(t, []int64{2, 2}, []int64{0, 1, 1, 0})
	eval.storage.values[3] = mustTensorI64(t, []int64{2}, []int64{0, math.MaxInt32 + 1})
	eval.storage.values[14] = mustTensorI64(t, []int64{2, 2}, []int64{0, 1, 0, 1})
	i32t := newOwnedScalarTensor(Int32, []int64{2, 2}, []int32{0, 1, 1, 0})
	eval.storage.setExt(4, extValue{int32s: i32t})
	eval.storage.values[5] = mustTensorI64(t, []int64{2}, []int64{2, 2})
	eval.storage.values[6] = mustTensorI64(t, []int64{2}, []int64{2, 4})
	eval.storage.values[7] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[8] = mustTensorI64(t, []int64{1}, []int64{2})
	eval.storage.values[9] = mustTensorI64(t, []int64{1}, []int64{0})
	eval.storage.values[10] = mustTensorI64(t, []int64{1}, []int64{1})

	borrowed, err := NewFloat32Borrowed([]int64{2, 2}, []float32{1, 2, 3, 4})
	if err != nil {
		t.Fatal(err)
	}
	eval.storage.setBorrowedF32(11, borrowed.float32s)

	cache := newMetalCache(nil)
	seedFree := func(dt gpu.DType, shape []int64) {
		key := metalCacheKey{dtype: dt, elems: metalShapeElements(shape)}
		cache.shapes[dummy] = slices.Clone(shape)
		cache.free[key] = append(cache.free[key], dummy)
	}
	mp := &metalPlan{
		options:                ExecutionOptions{Device: DeviceMetal},
		weights:                map[int]*gpu.Tensor{},
		activationNeedsFloat32: make([]bool, len(values)),
	}
	m := newMetalEvaluation(context.Background(), mp, cache, len(values))

	// ensureIntAsInt32: resident int64AsInt32, nil/non-int, out-of-range int64,
	// in-range int64 with seeded upload buffer, and ext int32 with seeded upload buffer.
	m.values[1] = dummy
	m.shapes[1] = []int64{2, 2}
	m.int64AsInt32[1] = true
	if out, ok, gErr := m.ensureIntAsInt32(eval, 1); gErr != nil || !ok || out != dummy {
		t.Fatalf("ensureIntAsInt32(resident) = (%v, %v, %v)", out, ok, gErr)
	}
	if out, ok, gErr := m.ensureIntAsInt32(eval, 15); gErr != nil || ok || out != nil {
		t.Fatalf("ensureIntAsInt32(float32) = (%v, %v, %v)", out, ok, gErr)
	}
	if out, ok, gErr := m.ensureIntAsInt32(eval, 3); gErr != nil || ok || out != nil {
		t.Fatalf("ensureIntAsInt32(overflow) = (%v, %v, %v)", out, ok, gErr)
	}
	seedFree(gpu.Int32, []int64{2, 2})
	if _, ok, gErr := m.ensureIntAsInt32(eval, 2); gErr == nil || ok {
		t.Fatalf("ensureIntAsInt32(i64 upload err) = (%v, %v), want (false, err)", ok, gErr)
	}
	seedFree(gpu.Int32, []int64{2, 2})
	if _, ok, gErr := m.ensureIntAsInt32(eval, 4); gErr == nil || ok {
		t.Fatalf("ensureIntAsInt32(i32 upload err) = (%v, %v), want (false, err)", ok, gErr)
	}

	// tryGatherElements with host-resident Int64 indices triggering ensureIntAsInt32.
	m.values[0] = dummy
	m.shapes[0] = []int64{2, 2}
	if handled, geErr := m.tryStep(eval, operators.Step{
		Operator: "GatherElements",
		Axis:     -1,
		Inputs:   []int{0, 14},
		Outputs:  []int{13},
	}); !handled || geErr == nil {
		t.Fatalf("tryGatherElements(host i64 idx) = (%v, %v), want (true, err)", handled, geErr)
	}

	// tryExpand with int64AsInt32 (Copy when repeats==1 and Tile when repeats>1).
	for _, tc := range []struct {
		srcShape []int64
		shapeIdx int
	}{
		{srcShape: []int64{2, 2}, shapeIdx: 5},
		{srcShape: []int64{2, 1}, shapeIdx: 6},
	} {
		m.shapes[1] = tc.srcShape
		seedFree(gpu.Int32, []int64{2, 2})
		seedFree(gpu.Int32, []int64{2, 4})
		if handled, exErr := m.tryExpand(eval, operators.Step{
			Operator: "Expand",
			Inputs:   []int{1, tc.shapeIdx},
			Outputs:  []int{12},
		}); !handled || exErr == nil {
			t.Fatalf("tryExpand(int64AsInt32, shapeIdx=%d) = (%v, %v), want (true, err)", tc.shapeIdx, handled, exErr)
		}
	}
	m.shapes[1] = []int64{2, 2}

	// tryConcat with int64AsInt32 (1 input and 2 inputs).
	for _, inputs := range [][]int{{1}, {1, 1}} {
		if handled, cErr := m.tryConcat(eval, operators.Step{
			Operator: "Concat",
			Axis:     0,
			Inputs:   inputs,
			Outputs:  []int{12},
		}); !handled || cErr == nil {
			t.Fatalf("tryConcat(int64AsInt32, len=%d) = (%v, %v), want (true, err)", len(inputs), handled, cErr)
		}
	}

	// tryGather with int64AsInt32 indices (outer==1) for both Float32 and int64AsInt32 data.
	hostIdx2 := eval.storage.values[2]
	eval.storage.values[2] = nil
	m.values[2] = dummy
	m.shapes[2] = []int64{2}
	m.int64AsInt32[2] = true
	for _, dataIdx := range []int{0, 1} {
		outIdx := 13
		dt := gpu.Float32
		if dataIdx == 1 {
			outIdx = 12
			dt = gpu.Int32
		}
		seedFree(dt, []int64{2, 2})
		if handled, gErr := m.tryGather(eval, operators.Step{
			Operator: "Gather",
			Axis:     0,
			Inputs:   []int{dataIdx, 2},
			Outputs:  []int{outIdx},
		}); !handled || gErr == nil {
			t.Fatalf("tryGather(idxGPUInt32, data=%d) = (%v, %v), want (true, err)", dataIdx, handled, gErr)
		}
	}
	// tryGather with int64AsInt32 indices rejected when outer != 1.
	if handled, gErr := m.tryGather(eval, operators.Step{
		Operator: "Gather",
		Axis:     1,
		Inputs:   []int{0, 2},
		Outputs:  []int{13},
	}); handled || gErr != nil {
		t.Fatalf("tryGather(outer!=1) = (%v, %v), want (false, nil)", handled, gErr)
	}
	// tryGather with int64AsInt32 data and host indices.
	eval.storage.values[2] = hostIdx2
	m.values[2] = nil
	m.int64AsInt32[2] = false
	seedFree(gpu.Int32, []int64{2, 2, 2})
	if handled, gErr := m.tryGather(eval, operators.Step{
		Operator: "Gather",
		Axis:     0,
		Inputs:   []int{1, 2},
		Outputs:  []int{12},
	}); !handled || gErr == nil {
		t.Fatalf("tryGather(dataInt32, host idx) = (%v, %v), want (true, err)", handled, gErr)
	}

	// trySlice with int64AsInt32.
	if handled, sErr := m.trySlice(eval, operators.Step{
		Operator: "Slice",
		Inputs:   []int{1, 7, 8, 9, 10},
		Outputs:  []int{12},
	}); !handled || sErr == nil {
		t.Fatalf("trySlice(int64AsInt32) = (%v, %v), want (true, err)", handled, sErr)
	}

	// tryTranspose with int64AsInt32.
	if handled, tErr := m.tryTranspose(eval, operators.Step{
		Operator:       "Transpose",
		Permutation:    []int64{1, 0},
		PermutationSet: true,
		Inputs:         []int{1},
		Outputs:        []int{12},
	}); !handled || tErr == nil {
		t.Fatalf("tryTranspose(int64AsInt32) = (%v, %v), want (true, err)", handled, tErr)
	}

	// ensureDeviceInput with borrowedF32 (Float32 and Float16 upload paths).
	seedFree(gpu.Float32, []int64{2, 2})
	if _, uErr := m.ensureDeviceInput(eval, 11); uErr == nil {
		t.Fatalf("ensureDeviceInput(borrowed f32) expected upload error on dummy tensor")
	}
	mp.options.ActivationPrecision = ActivationFloat16
	seedFree(gpu.Float16, []int64{2, 2})
	if _, uErr := m.ensureDeviceInput(eval, 11); uErr == nil {
		t.Fatalf("ensureDeviceInput(borrowed f16) expected upload error on dummy tensor")
	}

	// materializeInputs with borrowedF32 materializes into host storage.values.
	if err := m.materializeInputs(eval, operators.Step{Inputs: []int{11}}); err != nil {
		t.Fatalf("materializeInputs(borrowed): %v", err)
	}
	if eval.storage.values[11] == nil || eval.storage.borrowedF32[11] != nil {
		t.Fatalf("expected materializeInputs to materialize borrowedF32[11]")
	}
	// materializeInputs error path for corrupted borrowedF32.
	eval.storage.values[11] = nil
	eval.storage.setBorrowedF32(11, &borrowedFloat32{values: []float32{1}, rankLen: 1, inlineShape: [8]int64{2}, initialized: true})
	if err := m.materializeInputs(eval, operators.Step{Inputs: []int{11}}); err == nil {
		t.Fatalf("expected materializeInputs error for corrupted borrowedF32")
	}

	// Extra branch hits:
	// - ensureIntAsInt32 invalid shape (0-size) for Int64 and ext Int32
	eval.storage.values[14] = mustTensorI64(t, []int64{0, 2}, nil)
	if _, ok, gErr := m.ensureIntAsInt32(eval, 14); gErr != nil || ok {
		t.Fatalf("ensureIntAsInt32(empty i64) = (%v, %v)", ok, gErr)
	}
	eval.storage.setExt(4, extValue{int32s: newOwnedScalarTensor(Int32, []int64{0, 2}, []int32(nil))})
	if _, ok, gErr := m.ensureIntAsInt32(eval, 4); gErr != nil || ok {
		t.Fatalf("ensureIntAsInt32(empty i32) = (%v, %v)", ok, gErr)
	}
	// - tryGatherElements with out-of-range host Int64 indices falls back (handled=false, err=nil)
	eval.storage.values[14] = mustTensorI64(t, []int64{2, 2}, []int64{0, math.MaxInt32 + 1, 0, 1})
	if handled, geErr := m.tryStep(eval, operators.Step{
		Operator: "GatherElements",
		Axis:     -1,
		Inputs:   []int{0, 14},
		Outputs:  []int{13},
	}); handled || geErr != nil {
		t.Fatalf("tryGatherElements(overflow i64 idx) = (%v, %v), want (false, nil)", handled, geErr)
	}

	// - tryConcat Float32 branch and int64AsInt32 invalid-rank fallback
	if handled, cErr := m.tryConcat(eval, operators.Step{
		Operator: "Concat",
		Axis:     0,
		Inputs:   []int{0, 0},
		Outputs:  []int{13},
	}); !handled || cErr == nil {
		t.Fatalf("tryConcat(f32) = (%v, %v), want (true, err)", handled, cErr)
	}
	m.shapes[1] = nil
	if handled, cErr := m.tryConcat(eval, operators.Step{
		Operator: "Concat",
		Axis:     0,
		Inputs:   []int{1, 1},
		Outputs:  []int{12},
	}); handled || cErr != nil {
		t.Fatalf("tryConcat(int64AsInt32 empty shape) = (%v, %v), want (false, nil)", handled, cErr)
	}
	m.shapes[1] = []int64{2, 2}

	// - tryGather idxIsGPUInt32 validateAndReserve ErrLimit, ensureDeviceInput error, acquireBuffer error
	eval.storage.values[2] = nil
	m.values[2] = dummy
	m.shapes[2] = []int64{2}
	m.int64AsInt32[2] = true
	eval.budget.limits.MaxTensorBytes = 2
	if handled, gErr := m.tryGather(eval, operators.Step{Operator: "Gather", Axis: 0, Inputs: []int{0, 2}, Outputs: []int{13}}); !handled || gErr == nil {
		t.Fatalf("tryGather(idxGPUInt32 ErrLimit) = (%v, %v)", handled, gErr)
	}
	eval.budget.limits.MaxTensorBytes = 1 << 20
	eval.storage.values[0] = mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	m.values[0] = nil
	if handled, gErr := m.tryGather(eval, operators.Step{Operator: "Gather", Axis: 0, Inputs: []int{0, 2}, Outputs: []int{13}}); !handled || gErr == nil {
		t.Fatalf("tryGather(idxGPUInt32 missing data) = (%v, %v)", handled, gErr)
	}
	eval.storage.values[0] = nil
	m.values[0] = dummy
	if handled, gErr := m.tryGather(eval, operators.Step{Operator: "Gather", Axis: 0, Inputs: []int{0, 2}, Outputs: []int{13}}); !handled || gErr == nil {
		t.Fatalf("tryGather(idxGPUInt32 empty cache) = (%v, %v)", handled, gErr)
	}
}

func TestShapeMemoBoolLogicReduceSumAndConstOfShapeCast(t *testing.T) {
	// Verify all required comparison, boolean logic, and reduction ops are
	// classified as pure shape-memo ops and shape-preserving value ops.
	boolAndCmpOps := []string{"Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "And", "Or", "Not"}
	for _, op := range boolAndCmpOps {
		if !isPureShapeMemoOp(op) {
			t.Errorf("isPureShapeMemoOp(%q) = false, want true", op)
		}
		if !isShapePreservingValueOp(operators.Step{Operator: op, Inputs: []int{0, 1}}, []bool{true, true}) {
			t.Errorf("isShapePreservingValueOp(%q) = false, want true", op)
		}
	}
	if !isPureShapeMemoOp("ReduceSum") {
		t.Error("isPureShapeMemoOp(ReduceSum) = false, want true")
	}
	if !isShapePreservingValueOp(operators.Step{Operator: "ReduceSum", Inputs: []int{0}}, []bool{true}) {
		t.Error("isShapePreservingValueOp(ReduceSum) = false, want true")
	}

	// Build a pure shape-derived chain:
	//   Shape(x) -> Gather -> Equal -> Greater -> GreaterOrEqual -> Less -> LessOrEqual
	//   -> And -> Or -> Not -> ConstantOfShape(f32) -> Cast(f32->i64)
	//   -> Where(i64) -> ReduceSum(i64) -> Unsqueeze(i64)
	// Every step including ConstantOfShape(float32) must be memoized.
	values := []operators.Value{
		{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32}}, // 0
		{Name: "idx", Info: graph.ValueInfo{DataType: Int64}},              // 1
		{Name: "ref", Info: graph.ValueInfo{DataType: Int64}},              // 2
		{Name: "shape_1", Info: graph.ValueInfo{DataType: Int64}},          // 3
		{Name: "ax0", Info: graph.ValueInfo{DataType: Int64}},              // 4
		{Name: "x_shape", Info: graph.ValueInfo{DataType: Int64}},          // 5
		{Name: "dim", Info: graph.ValueInfo{DataType: Int64}},              // 6
		{Name: "eq", Info: graph.ValueInfo{DataType: Bool}},                // 7
		{Name: "gt", Info: graph.ValueInfo{DataType: Bool}},                // 8
		{Name: "ge", Info: graph.ValueInfo{DataType: Bool}},                // 9
		{Name: "lt", Info: graph.ValueInfo{DataType: Bool}},                // 10
		{Name: "le", Info: graph.ValueInfo{DataType: Bool}},                // 11
		{Name: "and_b", Info: graph.ValueInfo{DataType: Bool}},             // 12
		{Name: "or_b", Info: graph.ValueInfo{DataType: Bool}},              // 13
		{Name: "not_b", Info: graph.ValueInfo{DataType: Bool}},             // 14
		{Name: "cos_f32", Info: graph.ValueInfo{DataType: Float32}},        // 15
		{Name: "cos_i64", Info: graph.ValueInfo{DataType: Int64}},          // 16
		{Name: "where_i64", Info: graph.ValueInfo{DataType: Int64}},        // 17
		{Name: "rsum_i64", Info: graph.ValueInfo{DataType: Int64}},         // 18
		{Name: "unsq_i64", Info: graph.ValueInfo{DataType: Int64}},         // 19
		{Name: "val_cmp", Info: graph.ValueInfo{DataType: Bool}},           // 20
		{Name: "val_and", Info: graph.ValueInfo{DataType: Bool}},           // 21
		{Name: "val_or", Info: graph.ValueInfo{DataType: Bool}},            // 22
		{Name: "val_not", Info: graph.ValueInfo{DataType: Bool}},           // 23
		{Name: "val_shape", Info: graph.ValueInfo{DataType: Int64}},        // 24
	}
	steps := []operators.Step{
		{Index: 0, Operator: "Shape", Inputs: []int{0}, Outputs: []int{5}},
		{Index: 1, Operator: "Gather", Inputs: []int{5, 1}, Outputs: []int{6}},
		{Index: 2, Operator: "Equal", Inputs: []int{6, 2}, Outputs: []int{7}},
		{Index: 3, Operator: "Greater", Inputs: []int{6, 2}, Outputs: []int{8}},
		{Index: 4, Operator: "GreaterOrEqual", Inputs: []int{6, 2}, Outputs: []int{9}},
		{Index: 5, Operator: "Less", Inputs: []int{6, 2}, Outputs: []int{10}},
		{Index: 6, Operator: "LessOrEqual", Inputs: []int{6, 2}, Outputs: []int{11}},
		{Index: 7, Operator: "And", Inputs: []int{7, 9}, Outputs: []int{12}},
		{Index: 8, Operator: "Or", Inputs: []int{12, 11}, Outputs: []int{13}},
		{Index: 9, Operator: "Not", Inputs: []int{13}, Outputs: []int{14}},
		{Index: 10, Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 1.0, Inputs: []int{3}, Outputs: []int{15}},
		{Index: 11, Operator: "Cast", CastTo: Int64, Inputs: []int{15}, Outputs: []int{16}},
		{Index: 12, Operator: "Where", Inputs: []int{14, 6, 16}, Outputs: []int{17}},
		{Index: 13, Operator: "ReduceSum", Inputs: []int{17}, Outputs: []int{18}},
		{Index: 14, Operator: "Unsqueeze", Inputs: []int{18, 4}, Outputs: []int{19}},
		// Value-dependent bool logic ops must NOT poison downstream Shape(val_not).
		{Index: 15, Operator: "Equal", Inputs: []int{0, 0}, Outputs: []int{20}},
		{Index: 16, Operator: "And", Inputs: []int{20, 20}, Outputs: []int{21}},
		{Index: 17, Operator: "Or", Inputs: []int{21, 20}, Outputs: []int{22}},
		{Index: 18, Operator: "Not", Inputs: []int{22}, Outputs: []int{23}},
		{Index: 19, Operator: "Shape", Inputs: []int{23}, Outputs: []int{24}},
	}

	plan := computeShapeMemoPlan(values, steps, map[string]int{"unsq_i64": 19, "val_shape": 24}, nil)
	if !plan.active {
		t.Fatal("expected shapeMemoPlan to be active")
	}
	for pos := 0; pos <= 14; pos++ {
		if !plan.isStepMemoized(pos) {
			t.Errorf("step %d (%s) expected memoized, got false", pos, steps[pos].Operator)
		}
	}
	for pos := 15; pos <= 18; pos++ {
		if plan.isStepMemoized(pos) {
			t.Errorf("value-dependent step %d (%s) should NOT be memoized", pos, steps[pos].Operator)
		}
	}
	if !plan.isStepMemoized(19) {
		t.Error("Shape(val_not) after value-dependent Equal/And/Or/Not must still be memoized")
	}

	// Verify tryConstantOfShape skips GPU emission during shapeMemoRecording
	// for a memoized step even when allConsumersCPUOnly is nil.
	cosStep := operators.Step{Index: 10, Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 1.0, Inputs: []int{3}, Outputs: []int{15}}
	ev := &evaluation{
		plan:    &executionPlan{values: values},
		storage: runStorage{values: make([]*tensor.Tensor, len(values))},
	}
	ev.storage.values[3] = mustTensorI64(t, []int64{1}, []int64{2})
	m := &metalEvaluation{
		plan:               &metalPlan{shapeMemo: plan},
		values:             make([]*gpu.Tensor, len(values)),
		shapes:             make([][]int64, len(values)),
		roots:              make([]*gpu.Tensor, len(values)),
		shapeMemoRecording: true,
		stepPosition:       10,
	}
	handled, err := m.tryConstantOfShape(ev, cosStep)
	if handled || err != nil {
		t.Fatalf("tryConstantOfShape while recording memoized step = (%v, %v), want (false, nil)", handled, err)
	}
	if m.scope != nil {
		t.Fatal("expected nil scope (no GPU emission) for memoized ConstantOfShape during recording")
	}

	// Verify cache miss -> record -> commit -> cache hit lifecycle skips memoized step.
	var cache shapeMemoCache
	ev.storage.values[0] = mustTensorF32(t, []int64{1, 2, 4, 4}, make([]float32, 32))
	m.shapeMemoCache = &cache
	m.shapeMemoRecording = false
	m.beginShapeMemo(ev)
	if !m.shapeMemoRecording || m.shapeMemoHit {
		t.Fatalf("expected recording on cache miss, got recording=%v hit=%v", m.shapeMemoRecording, m.shapeMemoHit)
	}
	ev.storage.values[19] = mustTensorI64(t, []int64{1}, []int64{4})
	ev.storage.values[24] = mustTensorI64(t, []int64{4}, []int64{1, 2, 4, 4})
	m.stepPosition = 14
	m.captureShapeMemoBoundaries(ev, steps[14])
	m.stepPosition = 19
	m.captureShapeMemoBoundaries(ev, steps[19])
	m.commitShapeMemo()

	ev2 := &evaluation{
		plan: &executionPlan{values: values},
		storage: runStorage{
			values: make([]*tensor.Tensor, len(values)),
			budget: &runBudget{limits: Limits{MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20, MaxWorkspaceBytes: 1 << 20}},
		},
	}
	ev2.storage.values[0] = mustTensorF32(t, []int64{1, 2, 4, 4}, make([]float32, 32))
	m2 := &metalEvaluation{
		plan:           &metalPlan{shapeMemo: plan},
		values:         make([]*gpu.Tensor, len(values)),
		shapes:         make([][]int64, len(values)),
		roots:          make([]*gpu.Tensor, len(values)),
		shapeMemoCache: &cache,
	}
	m2.beginShapeMemo(ev2)
	if !m2.shapeMemoHit || m2.shapeMemoRecording {
		t.Fatalf("expected cache hit on second run, got hit=%v recording=%v", m2.shapeMemoHit, m2.shapeMemoRecording)
	}
	m2.stepPosition = 10
	if handled, sErr := m2.tryStep(ev2, cosStep); !handled || sErr != nil {
		t.Fatalf("expected memo hit tryStep to skip ConstantOfShape, got (%v, %v)", handled, sErr)
	}
}

func TestMetalCompareLogicalCastReduceHelpers(t *testing.T) {
	if got := int32SliceToBool([]int32{0, 1, -2, 0}); len(got) != 4 || got[0] || !got[1] || !got[2] || got[3] {
		t.Fatalf("int32SliceToBool = %v", got)
	}
	if got := boolSliceAsInt32([]bool{false, true, false, true}); len(got) != 4 || got[0] != 0 || got[1] != 1 || got[2] != 0 || got[3] != 1 {
		t.Fatalf("boolSliceAsInt32 = %v", got)
	}
	if metalCompareFloatDType(gpu.Float16, gpu.Float16, gpu.Float16) != gpu.Float16 ||
		metalCompareFloatDType(gpu.Float32, gpu.Float16, gpu.Float16) != gpu.Float32 ||
		metalCompareFloatDType(gpu.Float16, gpu.Float32, gpu.Float16) != gpu.Float32 ||
		metalCompareFloatDType(gpu.Float16, gpu.Float16, gpu.Float32) != gpu.Float32 {
		t.Fatal("unexpected metalCompareFloatDType")
	}

	// planCompareOp coverage
	cmpStep := operators.Step{Operator: "Greater", Inputs: []int{0, 1}, Outputs: []int{2}}
	if outS, gpuS, isI32, ok := planCompareOp(cmpStep, Float32, []int64{1, 4}, Float32, nil); !ok || isI32 || len(outS) != 2 || len(gpuS) != 2 {
		t.Fatalf("planCompareOp f32 scalar broadcast = (%v, %v, %v, %v)", outS, gpuS, isI32, ok)
	}
	if outS, gpuS, isI32, ok := planCompareOp(cmpStep, Int64, nil, Int64, nil); !ok || !isI32 || len(outS) != 0 || len(gpuS) != 1 || gpuS[0] != 1 {
		t.Fatalf("planCompareOp i64 scalar = (%v, %v, %v, %v)", outS, gpuS, isI32, ok)
	}
	if _, _, _, ok := planCompareOp(cmpStep, Bool, []int64{2}, Bool, []int64{2}); ok {
		t.Fatal("Greater on Bool should be rejected")
	}
	eqStep := operators.Step{Operator: "Equal", Inputs: []int{0, 1}, Outputs: []int{2}}
	if _, _, isI32, ok := planCompareOp(eqStep, Bool, []int64{2}, Bool, []int64{2}); !ok || !isI32 {
		t.Fatal("Equal on Bool should succeed in int32 mode")
	}
	if _, _, _, ok := planCompareOp(cmpStep, Uint8, []int64{2}, Uint8, []int64{2}); ok {
		t.Fatal("Compare on Uint8 should be rejected")
	}
	if _, _, _, ok := planCompareOp(cmpStep, Float32, []int64{2}, Int64, []int64{2}); ok {
		t.Fatal("Compare with mismatched types should be rejected")
	}
	if _, _, _, ok := planCompareOp(cmpStep, Float32, []int64{0, 2}, Float32, []int64{0, 2}); ok {
		t.Fatal("Compare with zero dim should be rejected")
	}
	if _, _, _, ok := planCompareOp(cmpStep, Float32, []int64{2, 3}, Float32, []int64{4, 5}); ok {
		t.Fatal("Compare with non-broadcastable shapes should be rejected")
	}

	// planLogicalBinaryOp & planLogicalNotOp coverage
	andStep := operators.Step{Operator: "And", Inputs: []int{0, 1}, Outputs: []int{2}}
	if outS, gpuS, ok := planLogicalBinaryOp(andStep, Bool, []int64{1, 4}, Bool, []int64{2, 1}); !ok || len(outS) != 2 || gpuS[0] != 2 || gpuS[1] != 4 {
		t.Fatalf("planLogicalBinaryOp = (%v, %v, %v)", outS, gpuS, ok)
	}
	if _, _, ok := planLogicalBinaryOp(andStep, Float32, []int64{2}, Bool, []int64{2}); ok {
		t.Fatal("And on non-Bool should be rejected")
	}
	if _, _, ok := planLogicalBinaryOp(andStep, Bool, []int64{0}, Bool, []int64{0}); ok {
		t.Fatal("And on empty dim should be rejected")
	}
	if _, _, ok := planLogicalBinaryOp(andStep, Bool, []int64{2}, Bool, []int64{3}); ok {
		t.Fatal("And on incompatible broadcast should be rejected")
	}
	notStep := operators.Step{Operator: "Not", Inputs: []int{0}, Outputs: []int{1}}
	if gpuS, ok := planLogicalNotOp(notStep, Bool, nil); !ok || len(gpuS) != 1 || gpuS[0] != 1 {
		t.Fatalf("planLogicalNotOp scalar = (%v, %v)", gpuS, ok)
	}
	if _, ok := planLogicalNotOp(notStep, Int64, []int64{2}); ok {
		t.Fatal("Not on Int64 should be rejected")
	}
	if _, ok := planLogicalNotOp(notStep, Bool, []int64{0}); ok {
		t.Fatal("Not on empty dim should be rejected")
	}

	// planGPUCastMode coverage
	if mode, gpuS, ok := planGPUCastMode(Bool, Int64, []int64{2, 3}, true); !ok || mode != gpuCastAliasInt32 || len(gpuS) != 2 {
		t.Fatalf("planGPUCastMode Bool->Int64 = (%v, %v, %v)", mode, gpuS, ok)
	}
	if mode, _, ok := planGPUCastMode(Bool, Float32, []int64{2, 3}, true); !ok || mode != gpuCastInt32ToFloat {
		t.Fatalf("planGPUCastMode Bool->Float32 = (%v, %v)", mode, ok)
	}
	if mode, _, ok := planGPUCastMode(Float32, Int64, nil, false); !ok || mode != gpuCastFloatToInt32 {
		t.Fatalf("planGPUCastMode Float32->Int64 scalar = (%v, %v)", mode, ok)
	}
	if _, _, ok := planGPUCastMode(Float32, Int64, []int64{0, 2}, false); ok {
		t.Fatal("planGPUCastMode with zero dim should fail")
	}
	if _, _, ok := planGPUCastMode(Float32, Float32, []int64{2}, false); ok {
		t.Fatal("planGPUCastMode Float32->Float32 should return false")
	}

	// planReduceSumInt32 coverage
	lim := Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20, MaxWorkspaceBytes: 1 << 20}
	ev := &evaluation{
		ctx: context.Background(),
		plan: &executionPlan{
			limits: lim,
			values: []operators.Value{
				{Name: "in", Info: graph.ValueInfo{DataType: Int64}},
				{Name: "out", Info: graph.ValueInfo{DataType: Int64}},
				{Name: "b", Info: graph.ValueInfo{DataType: Bool}},
				{Name: "i32", Info: graph.ValueInfo{DataType: Int32}},
			},
		},
		storage: runStorage{values: make([]*tensor.Tensor, 4), budget: &runBudget{limits: lim}},
	}
	rsStep := operators.Step{Operator: "ReduceSum", Inputs: []int{0}, Outputs: []int{1}, Axes: []int64{-1}, KeepDims: true}
	if outS, steps, ok := planReduceSumInt32(ev, rsStep, Int64, []int64{1, 4, 4}, true); !ok || len(steps) != 1 || outS[2] != 1 {
		t.Fatalf("planReduceSumInt32 = (%v, %v, %v)", outS, steps, ok)
	}
	if _, _, ok := planReduceSumInt32(ev, operators.Step{Operator: "ReduceMax", Inputs: []int{0}, Outputs: []int{1}}, Int64, []int64{2}, true); ok {
		t.Fatal("planReduceSumInt32 should reject ReduceMax")
	}

	// State/flag/download/alias/memo-skip helpers on CPU
	m := newMetalEvaluation(context.Background(), &metalPlan{
		shapeMemo: shapeMemoPlan{active: true, stepMemoized: []bool{true, false}},
	}, nil, 4)
	m.stepPosition = 0
	m.shapeMemoRecording = true
	if !m.skipForShapeMemo() {
		t.Fatal("expected skipForShapeMemo=true")
	}
	if h, err := m.tryCompare(ev, cmpStep); h || err != nil {
		t.Fatalf("tryCompare during shapeMemoRecording = (%v, %v)", h, err)
	}
	if h, err := m.tryLogical(ev, andStep); h || err != nil {
		t.Fatalf("tryLogical during shapeMemoRecording = (%v, %v)", h, err)
	}
	if h, err := m.tryCast(ev, operators.Step{Operator: "Cast", CastTo: Int64, Inputs: []int{0}, Outputs: []int{1}}); h || err != nil {
		t.Fatalf("tryCast during shapeMemoRecording = (%v, %v)", h, err)
	}
	if h, err := m.tryReduceSum(ev, rsStep); h || err != nil {
		t.Fatalf("tryReduceSum during shapeMemoRecording = (%v, %v)", h, err)
	}
	if h, err := m.tryWhere(ev, operators.Step{Operator: "Where", Inputs: []int{2, 0, 1}, Outputs: []int{3}}); h || err != nil {
		t.Fatalf("tryWhere during shapeMemoRecording = (%v, %v)", h, err)
	}

	m.shapeMemoRecording = false
	dummy := &gpu.Tensor{}
	if err := m.publishInt32Logical(ev, 2, Bool, dummy, nil, []int64{2}); err != nil {
		t.Fatalf("publishInt32Logical Bool: %v", err)
	}
	if m.logicalDTypeOf(2) != Bool || !m.isGPUInt32Value(2) {
		t.Fatal("expected logical Bool + GPU Int32")
	}
	if dt, sh := m.valueMeta(ev, 2); dt != Bool || len(sh) != 1 || sh[0] != 2 {
		t.Fatalf("valueMeta(2) = (%v, %v)", dt, sh)
	}
	if err := m.publishLogicalAlias(ev, 1, 2, dummy, Int64, []int64{2}); err != nil {
		t.Fatalf("publishLogicalAlias Bool->Int64: %v", err)
	}
	if !m.int64AsInt32[1] || m.logicalDTypeOf(1) != Int64 {
		t.Fatal("expected alias Bool(int32)->Int64(int32)")
	}
	if err := m.publishInt32Logical(ev, 3, Int32, dummy, nil, []int64{2}); err != nil {
		t.Fatalf("publishInt32Logical Int32: %v", err)
	}
	if !m.int32AsInt32[3] || m.logicalDTypeOf(3) != Int32 {
		t.Fatal("expected Int32 backed by GPU Int32")
	}
	if err := m.publishInt32Logical(ev, 0, Int64, dummy, nil, []int64{2}); err != nil {
		t.Fatalf("publishInt32Logical Int64: %v", err)
	}
	if err := m.finishBoolInt32Download(ev, 2, []int64{2}, []int32{0, 1}); err != nil {
		t.Fatalf("finishBoolInt32Download: %v", err)
	}
	if ev.storage.ext[2].bools == nil || ev.storage.ext[2].bools.values[0] || !ev.storage.ext[2].bools.values[1] {
		t.Fatal("unexpected finishBoolInt32Download result")
	}
	if err := m.finishInt32DirectDownload(ev, 3, []int64{2}, []int32{7, -3}); err != nil {
		t.Fatalf("finishInt32DirectDownload: %v", err)
	}
	if ev.storage.ext[3].int32s == nil || ev.storage.ext[3].int32s.values[0] != 7 || ev.storage.ext[3].int32s.values[1] != -3 {
		t.Fatal("unexpected finishInt32DirectDownload result")
	}
	m.retireValue(2)
	m.retireValue(3)
	if m.boolAsInt32[2] || m.int32AsInt32[3] {
		t.Fatal("retireValue did not clear boolAsInt32/int32AsInt32")
	}

	// isGuaranteedCPUOnlyConsumerSlot coverage for new ops
	vals := []operators.Value{
		{Info: graph.ValueInfo{DataType: Float32}},
		{Info: graph.ValueInfo{DataType: Int64}},
		{Info: graph.ValueInfo{DataType: Bool}},
		{Info: graph.ValueInfo{DataType: Uint8}},
	}
	if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Cast", CastTo: Int64, Inputs: []int{0}}, 0, vals, nil, nil) {
		t.Fatal("Cast->Int64 should not be guaranteed CPU-only")
	}
	if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "ReduceSum", Inputs: []int{1}}, 0, vals, nil, nil) {
		t.Fatal("ReduceSum on Int64 should not be guaranteed CPU-only")
	}
	if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Greater", Inputs: []int{0, 0}}, 0, vals, nil, nil) {
		t.Fatal("Greater on Float32 should not be guaranteed CPU-only")
	}
	if !isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Greater", Inputs: []int{3, 3}}, 0, vals, nil, nil) {
		t.Fatal("Greater on Uint8 should be guaranteed CPU-only")
	}
	if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "Equal", Inputs: []int{2, 2}}, 0, vals, nil, nil) {
		t.Fatal("Equal on Bool should not be guaranteed CPU-only")
	}
	if isGuaranteedCPUOnlyConsumerSlot(operators.Step{Operator: "And", Inputs: []int{2, 2}}, 0, vals, nil, nil) {
		t.Fatal("And on Bool should not be guaranteed CPU-only")
	}

	// Mocked GPU execution path coverage via metalTestOps for tryCompare, tryLogical,
	// tryCastGPUInt32, tryReduceSumInt32, ensureBoolAsInt32, and tryWhere(boolAsInt32).
	lim2 := Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20, MaxWorkspaceBytes: 1 << 20}
	ev2 := &evaluation{
		ctx: context.Background(),
		plan: &executionPlan{
			limits: lim2,
			values: []operators.Value{
				{Name: "f0", Info: graph.ValueInfo{DataType: Float32}},
				{Name: "f1", Info: graph.ValueInfo{DataType: Float32}},
				{Name: "b0", Info: graph.ValueInfo{DataType: Bool}},
				{Name: "b1", Info: graph.ValueInfo{DataType: Bool}},
				{Name: "i64", Info: graph.ValueInfo{DataType: Int64}},
				{Name: "i32", Info: graph.ValueInfo{DataType: Int32}},
				{Name: "f_out", Info: graph.ValueInfo{DataType: Float32}},
			},
		},
		storage: runStorage{values: make([]*tensor.Tensor, 7), budget: &runBudget{limits: lim2}},
	}
	ev2.storage.values[0] = mustTensorF32(t, []int64{1, 4}, []float32{0.1, 0.5, 0.9, 1.2})
	ev2.storage.values[1] = mustTensorF32(t, []int64{1}, []float32{0.5})
	btHost, _ := newBoolTensor([]int64{1, 4}, []bool{true, false, true, false})
	ev2.storage.setExt(3, extValue{bools: btHost})

	var encodedOps []string
	m2 := newMetalEvaluation(context.Background(), &metalPlan{}, nil, 7)
	m2.testOps = &metalTestOps{
		acquireBuffer: func(dtype gpu.DType, shape []int64) (*gpu.Tensor, *gpu.Tensor, error) {
			return &gpu.Tensor{}, nil, nil
		},
		uploadInt32: func(shape []int64, values []int32) (*gpu.Tensor, *gpu.Tensor, error) {
			return &gpu.Tensor{}, nil, nil
		},
		ensureDevice: func(valueIndex int) (*gpu.Tensor, error) {
			return &gpu.Tensor{}, nil
		},
		ensureScope: func() error { return nil },
		ensureDType: func(val *gpu.Tensor, target gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) {
			return val, nil, nil
		},
		where: func(cond, x, y, dst *gpu.Tensor) error {
			encodedOps = append(encodedOps, "Where")
			return nil
		},
		encodeInt32Op: func(op string, inputs []*gpu.Tensor, dst *gpu.Tensor, axis int) error {
			encodedOps = append(encodedOps, op)
			return nil
		},
	}

	// Compare Float32 -> boolAsInt32
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Greater", Inputs: []int{0, 1}, Outputs: []int{2}}); !h || err != nil || !m2.boolAsInt32[2] {
		t.Fatalf("tryCompare(Greater f32) = (%v, %v) boolAsInt32=%v", h, err, m2.boolAsInt32[2])
	}
	// Logical And (GPU boolAsInt32 + host Bool uploaded via ensureBoolAsInt32)
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "And", Inputs: []int{2, 3}, Outputs: []int{2}}); !h || err != nil || !m2.boolAsInt32[2] {
		t.Fatalf("tryLogical(And) = (%v, %v)", h, err)
	}
	// Logical Or & Not
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Or", Inputs: []int{2, 3}, Outputs: []int{2}}); !h || err != nil {
		t.Fatalf("tryLogical(Or) = (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Not", Inputs: []int{2}, Outputs: []int{2}}); !h || err != nil {
		t.Fatalf("tryLogical(Not) = (%v, %v)", h, err)
	}
	// Compare Bool Equal
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Equal", Inputs: []int{2, 3}, Outputs: []int{2}}); !h || err != nil {
		t.Fatalf("tryCompare(Equal bool) = (%v, %v)", h, err)
	}
	// Cast Bool(boolAsInt32) -> Int64 (zero-cost alias)
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Cast", CastTo: Int64, Inputs: []int{2}, Outputs: []int{4}}); !h || err != nil || !m2.int64AsInt32[4] {
		t.Fatalf("tryCast(Bool->Int64) = (%v, %v)", h, err)
	}
	// Compare Int64(int64AsInt32)
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "LessOrEqual", Inputs: []int{4, 4}, Outputs: []int{2}}); !h || err != nil {
		t.Fatalf("tryCompare(LessOrEqual i64) = (%v, %v)", h, err)
	}
	// ReduceSum on int64AsInt32 (axis=-1, keepdims=true) and noop empty axes (Copy)
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "ReduceSum", Axes: []int64{-1}, KeepDims: true, Inputs: []int{4}, Outputs: []int{4}}); !h || err != nil {
		t.Fatalf("tryReduceSum(int64AsInt32) = (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "ReduceSum", NoopWithEmptyAxes: true, Inputs: []int{4}, Outputs: []int{4}}); !h || err != nil {
		t.Fatalf("tryReduceSum(noop Copy) = (%v, %v)", h, err)
	}
	// Cast int64AsInt32 -> Float32 & Float32 -> Int32
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Cast", CastTo: Float32, Inputs: []int{4}, Outputs: []int{6}}); !h || err != nil {
		t.Fatalf("tryCast(int64AsInt32->Float32) = (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Cast", CastTo: Int32, Inputs: []int{0}, Outputs: []int{5}}); !h || err != nil || !m2.int32AsInt32[5] {
		t.Fatalf("tryCast(Float32->Int32) = (%v, %v)", h, err)
	}
	// Where with boolAsInt32 condition directly
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Where", Inputs: []int{2, 0, 1}, Outputs: []int{6}}); !h || err != nil {
		t.Fatalf("tryWhere(boolAsInt32) = (%v, %v)", h, err)
	}
	if len(encodedOps) < 10 {
		t.Fatalf("expected >= 10 encoded ops, got %v", encodedOps)
	}

	// Error path coverage via metalTestOps
	boom := errors.New("boom")
	m2.testOps.encodeInt32Op = func(op string, inputs []*gpu.Tensor, dst *gpu.Tensor, axis int) error { return boom }
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Greater", Inputs: []int{0, 1}, Outputs: []int{2}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected encode error for Greater, got (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Not", Inputs: []int{2}, Outputs: []int{2}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected encode error for Not, got (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Cast", CastTo: Int32, Inputs: []int{0}, Outputs: []int{5}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected encode error for Cast, got (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "ReduceSum", Axes: []int64{-1}, KeepDims: true, Inputs: []int{4}, Outputs: []int{4}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected encode error for ReduceSum, got (%v, %v)", h, err)
	}
	m2.testOps.ensureScope = func() error { return boom }
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "ReduceSum", Axes: []int64{-1}, KeepDims: true, Inputs: []int{4}, Outputs: []int{4}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected scope error for ReduceSum, got (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Not", Inputs: []int{2}, Outputs: []int{2}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected scope error for Not, got (%v, %v)", h, err)
	}
	m2.testOps.acquireBuffer = func(dtype gpu.DType, shape []int64) (*gpu.Tensor, *gpu.Tensor, error) { return nil, nil, boom }
	m2.testOps.ensureScope = func() error { return nil }
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Greater", Inputs: []int{0, 1}, Outputs: []int{2}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected alloc error for Greater, got (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "Cast", CastTo: Int32, Inputs: []int{0}, Outputs: []int{5}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected alloc error for Cast, got (%v, %v)", h, err)
	}
	if h, err := m2.tryStep(ev2, operators.Step{Operator: "ReduceSum", Axes: []int64{-1}, KeepDims: true, Inputs: []int{4}, Outputs: []int{4}}); !h || !errors.Is(err, boom) {
		t.Fatalf("expected alloc error for ReduceSum, got (%v, %v)", h, err)
	}
}

func TestZeroElemAndMultiAxisSlicePureGoCoverage(t *testing.T) {
	if isZeroElementShape([]int64{1, 2, 3}) || isZeroElementShape([]int64{1, -1, 0}) || !isZeroElementShape([]int64{1, 0, 4}) {
		t.Fatal("isZeroElementShape mismatch")
	}

	if !isSupportedEmptyHostDType(Float32) || !isSupportedEmptyHostDType(Int64) ||
		!isSupportedEmptyHostDType(Bool) || !isSupportedEmptyHostDType(Int32) ||
		isSupportedEmptyHostDType(Uint8) {
		t.Fatal("isSupportedEmptyHostDType mismatch")
	}

	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	const nVals = 24
	planVals := make([]operators.Value, nVals)
	for i := range planVals {
		planVals[i] = operators.Value{Name: fmt.Sprintf("v%d", i)}
	}
	// Slot 20 expects Int64 to test shape/type mismatch errors.
	planVals[20] = operators.Value{Name: "v20", Info: graph.ValueInfo{DataType: Int64}}

	ev := &evaluation{
		ctx:     context.Background(),
		plan:    &executionPlan{values: planVals, limits: limits},
		storage: runStorage{values: make([]*tensor.Tensor, nVals)},
	}
	m := &metalEvaluation{
		plan:            &metalPlan{},
		values:          make([]*gpu.Tensor, nVals),
		roots:           make([]*gpu.Tensor, nVals),
		shapes:          make([][]int64, nVals),
		int32AsFloat32:  make([]bool, nVals),
		int32AsInt32:    make([]bool, nVals),
		int64AsFloat32:  make([]bool, nVals),
		int64AsInt32:    make([]bool, nVals),
		boolAsFloat32:   make([]bool, nVals),
		boolAsInt32:     make([]bool, nVals),
		dynQuantShifted: make([]bool, nVals),
		refs:            map[*gpu.Tensor]int{},
		scopeLeased:     map[*gpu.Tensor]bool{},
		scopeOwnedViews: map[*gpu.Tensor]struct{}{},
	}

	// publishEmptyHostValue across all supported dtypes + error paths.
	for _, tc := range []struct {
		slot int
		dt   DataType
	}{
		{0, Float32},
		{1, Int64},
		{2, Bool},
		{3, Int32},
	} {
		if err := m.publishEmptyHostValue(ev, tc.slot, tc.dt, []int64{1, 0, 4}); err != nil {
			t.Fatalf("publishEmptyHostValue(%v) = %v", tc.dt, err)
		}
		gotDT, gotSh := m.valueMeta(ev, tc.slot)
		if gotDT != tc.dt || !slices.Equal(gotSh, []int64{1, 0, 4}) {
			t.Fatalf("valueMeta(%d) = (%v, %v), want (%v, [1 0 4])", tc.slot, gotDT, gotSh, tc.dt)
		}
	}

	if err := m.publishEmptyHostValue(ev, 20, Float32, []int64{1, 0, 4}); err == nil {
		t.Fatal("expected publishEmptyHostValue dtype mismatch error")
	}
	if err := m.publishEmptyHostValue(ev, 4, Uint8, []int64{1, 0, 4}); err == nil {
		t.Fatal("expected publishEmptyHostValue unsupported dtype error")
	}

	// publishInt64AsFloat32 success and mismatch error.
	if err := m.publishInt64AsFloat32(ev, 5, &gpu.Tensor{}, nil, []int64{1, 2}); err != nil {
		t.Fatalf("publishInt64AsFloat32 = %v", err)
	}
	if !m.int64AsFloat32[5] {
		t.Fatal("expected int64AsFloat32[5] == true")
	}
	planVals[21] = operators.Value{Name: "v21", Info: graph.ValueInfo{DataType: Float32}}
	if err := m.publishInt64AsFloat32(ev, 21, &gpu.Tensor{}, nil, []int64{1, 2}); err == nil {
		t.Fatal("expected publishInt64AsFloat32 dtype mismatch error")
	}

	// Zero-element consumers: tryCast, tryTranspose, tryShapeView, tryExpand, tryConcat, trySlice.
	ev.storage.values[6] = mustTensorI64(t, []int64{4}, []int64{1, 0, 2, 2})
	ev.storage.values[7] = mustTensorI64(t, []int64{3}, []int64{1, 0, 4})
	ev.storage.values[8] = mustTensorI64(t, []int64{1}, []int64{0})
	ev.storage.values[9] = mustTensorI64(t, []int64{1}, []int64{0})
	ev.storage.values[10] = mustTensorI64(t, []int64{1}, []int64{1})

	// tryCast on zero-element Float32 -> Int64, Bool, Int32.
	if h, err := m.tryStep(ev, operators.Step{Operator: "Cast", CastTo: Int64, Inputs: []int{0}, Outputs: []int{11}}); !h || err != nil {
		t.Fatalf("tryCast(empty->Int64) = (%v, %v)", h, err)
	}
	if h, err := m.tryStep(ev, operators.Step{Operator: "Cast", CastTo: Bool, Inputs: []int{0}, Outputs: []int{12}}); !h || err != nil {
		t.Fatalf("tryCast(empty->Bool) = (%v, %v)", h, err)
	}
	// tryTranspose on zero-element Float32.
	if h, err := m.tryStep(ev, operators.Step{Operator: "Transpose", Permutation: []int64{0, 2, 1}, PermutationSet: true, Inputs: []int{0}, Outputs: []int{13}}); !h || err != nil {
		t.Fatalf("tryTranspose(empty) = (%v, %v)", h, err)
	}
	// tryShapeView (Reshape) on zero-element Float32 and Int32.
	if h, err := m.tryStep(ev, operators.Step{Operator: "Reshape", Inputs: []int{0, 6}, Outputs: []int{14}}); !h || err != nil {
		t.Fatalf("tryShapeView(empty Reshape) = (%v, %v)", h, err)
	}
	if h, err := m.tryStep(ev, operators.Step{Operator: "Reshape", Inputs: []int{3, 6}, Outputs: []int{15}}); !h || err != nil {
		t.Fatalf("tryShapeView(empty Int32 Reshape) = (%v, %v)", h, err)
	}
	// tryExpand on zero-element Float32.
	if h, err := m.tryStep(ev, operators.Step{Operator: "Expand", Inputs: []int{0, 7}, Outputs: []int{16}}); !h || err != nil {
		t.Fatalf("tryExpand(empty) = (%v, %v)", h, err)
	}
	// tryConcat of two zero-element tensors (both Float32 and Bool).
	if h, err := m.tryStep(ev, operators.Step{Operator: "Concat", Axis: 1, Inputs: []int{0, 16}, Outputs: []int{17}}); !h || err != nil {
		t.Fatalf("tryConcat(empty Float32) = (%v, %v)", h, err)
	}
	if h, err := m.tryStep(ev, operators.Step{Operator: "Concat", Axis: 1, Inputs: []int{2, 12}, Outputs: []int{18}}); !h || err != nil {
		t.Fatalf("tryConcat(empty Bool) = (%v, %v)", h, err)
	}
	// trySlice producing zero-element output from a GPU-resident tensor WITHOUT flushing.
	m.values[19] = &gpu.Tensor{}
	m.shapes[19] = []int64{1, 300, 4}
	if h, err := m.tryStep(ev, operators.Step{Operator: "Slice", Inputs: []int{19, 8, 9, 10}, Outputs: []int{22}}); !h || err != nil {
		t.Fatalf("trySlice(gpu->empty) = (%v, %v)", h, err)
	}
	if dt, sh := m.valueMeta(ev, 22); dt != Float32 || !slices.Equal(sh, []int64{1, 0, 4}) {
		t.Fatalf("trySlice(gpu->empty) meta = (%v, %v)", dt, sh)
	}
	if m.stats.ScopeSubmits != 0 || m.stats.HostFallbackOps != 0 {
		t.Fatalf("expected 0 submits and 0 fallbacks for zero-element slice, got %+v", m.stats)
	}

	// Non-empty host-only Bool/Int64 Slice falls back cleanly when not on GPU.
	ev.storage.values[23] = mustTensorI64(t, []int64{2, 3}, []int64{1, 2, 3, 4, 5, 6})
	ev.storage.values[9] = mustTensorI64(t, []int64{1}, []int64{1})
	if h, err := m.tryStep(ev, operators.Step{Operator: "Slice", Inputs: []int{23, 8, 9, 10}, Outputs: []int{22}}); h || err != nil {
		t.Fatalf("trySlice(host Int64 non-empty) = (%v, %v), want (false, nil)", h, err)
	}
}
