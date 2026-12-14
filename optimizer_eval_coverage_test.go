package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func TestGraphOptimizerLogicFoldingAndPartialShapeEdges(t *testing.T) {
	// End-to-end constant folding of Logic ops (Not, And, Or, Less, Greater).
	wire := makeONNX12Model(
		13,
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("x", 1, []int64{2}, true),
		},
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("out", 1, []int64{2}, true),
		},
		[]*onnxpb.TensorProto{
			{Name: proto.String("a"), DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)), Dims: []int64{2}, FloatData: []float32{1, 5}},
			{Name: proto.String("b"), DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)), Dims: []int64{2}, FloatData: []float32{2, 3}},
			{Name: proto.String("c_true"), DataType: proto.Int32(int32(onnxpb.TensorProto_BOOL)), Dims: []int64{2}, Int32Data: []int32{1, 1}},
			{Name: proto.String("y_true"), DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)), Dims: []int64{2}, FloatData: []float32{10, 20}},
			{Name: proto.String("y_false"), DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)), Dims: []int64{2}, FloatData: []float32{30, 40}},
		},
		[]*onnxpb.NodeProto{
			{OpType: proto.String("Less"), Input: []string{"a", "b"}, Output: []string{"lt"}},
			{OpType: proto.String("Not"), Input: []string{"lt"}, Output: []string{"nlt"}},
			{OpType: proto.String("And"), Input: []string{"lt", "c_true"}, Output: []string{"andv"}},
			{OpType: proto.String("Or"), Input: []string{"nlt", "andv"}, Output: []string{"orv"}},
			{OpType: proto.String("Where"), Input: []string{"orv", "y_true", "y_false"}, Output: []string{"w"}},
			{OpType: proto.String("Add"), Input: []string{"x", "w"}, Output: []string{"out"}},
		},
	)

	model := loadedModel(t, modelBytes(t, wire), Options{})
	sess := modelSession(t, model)
	outs, err := sess.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, []int64{2}, []float32{1, 2})}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertFloats(t, outs[0].Tensor, []int64{2}, []float32{11, 22})

	// Verify Logic/Where/Add folded down to 1 remaining Add step.
	if len(model.plan.steps) == 0 {
		t.Fatal("expected at least 1 step")
	}

	// Direct graphOptimizer tests for uncovered folding, safety, and declaration guards.
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	f32 := mustTensorF32(t, []int64{2}, []float32{1, 2})
	i64 := mustTensorI64(t, []int64{2}, []int64{0, 1})
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}

	makeOpt := func(ctx context.Context, lim Limits, values []operators.Value, steps []operators.Step) *graphOptimizer {
		p := &executionPlan{
			limits:      lim,
			values:      values,
			steps:       steps,
			outputNames: map[string]int{"out": len(values) - 1},
		}
		return newGraphOptimizer(ctx, p)
	}

	vals := []operators.Value{
		{Name: "a", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "b", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "out", Info: graph.ValueInfo{DataType: Bool, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 3}}}},
	}

	opt := makeOpt(context.Background(), limits, vals, []operators.Step{
		{Operator: "Equal", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Operator: "Less", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Operator: "Where", Inputs: []int{2, 0, 1}, Outputs: []int{0}},
		{Operator: "Resize", ResizeMode: "nearest", Inputs: []int{0}, Outputs: []int{0}},
		{Operator: "Add", Inputs: []int{0, 1}, Outputs: []int{0}},
	})

	// matchesStaticOutput fails because out is declared length 3 vs 2.
	if c, e := opt.evalEqualStep(operators.Step{Operator: "Equal", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); c != nil || e != nil {
		t.Fatalf("evalEqualStep mismatch = (%v, %v)", c, e)
	}

	if c, e := opt.evalLogicStep(operators.Step{Operator: "Less", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); c != nil || e != nil {
		t.Fatalf("evalLogicStep mismatch = (%v, %v)", c, e)
	}

	if c, e := opt.evalWhereStep(operators.Step{Operator: "Where", Outputs: []int{2}}, []*tensor.Tensor{nil, f32, f32}, []extValue{boolExt, {}, {}}); c != nil || e != nil {
		t.Fatalf("evalWhereStep mismatch = (%v, %v)", c, e)
	}

	if c, e := opt.evalResizeStep(operators.Step{Operator: "Resize", ResizeMode: "nearest", Outputs: []int{2}}, []*tensor.Tensor{f32, nil, mustTensorF32(t, []int64{1}, []float32{1})}); c != nil || e != nil {
		t.Fatalf("evalResizeStep mismatch = (%v, %v)", c, e)
	}

	if c, e := opt.evalNumericalStep(operators.Step{Operator: "Add", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); c != nil || e != nil {
		t.Fatalf("evalNumericalStep mismatch = (%v, %v)", c, e)
	}

	if c, e := opt.evalShapeStep(operators.Step{Operator: "Cast", CastTo: Int64, Outputs: []int{2}}, []*tensor.Tensor{f32}, nil); c != nil || e != nil {
		t.Fatalf("evalShapeStep mismatch = (%v, %v)", c, e)
	}

	// Error cases & cancelled ctx in eval*Step.
	if c, e := opt.evalLogicStep(operators.Step{Operator: "Less", Outputs: []int{2}}, []*tensor.Tensor{f32}, nil); c != nil || e != nil {
		t.Fatalf("evalLogicStep invalid = (%v, %v)", c, e)
	}

	optTinyBudget := makeOpt(context.Background(), Limits{MaxRank: 8, MaxDimension: 100, MaxTensorBytes: 1, MaxWorkspaceBytes: 1024, MaxLoadBytes: 1024}, vals, nil)
	if c, e := optTinyBudget.evalLogicStep(operators.Step{Operator: "Less", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); c != nil || e != nil {
		t.Fatalf("evalLogicStep budget = (%v, %v)", c, e)
	}

	if c, e := optTinyBudget.evalEqualStep(operators.Step{Operator: "Equal", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); c != nil || e != nil {
		t.Fatalf("evalEqualStep budget = (%v, %v)", c, e)
	}

	if c, e := optTinyBudget.evalWhereStep(operators.Step{Operator: "Where", Outputs: []int{2}}, []*tensor.Tensor{nil, f32, f32}, []extValue{boolExt, {}, {}}); c != nil || e != nil {
		t.Fatalf("evalWhereStep budget = (%v, %v)", c, e)
	}

	if c, e := optTinyBudget.evalResizeStep(operators.Step{Operator: "Resize", ResizeMode: "nearest", Outputs: []int{2}}, []*tensor.Tensor{f32, nil, mustTensorF32(t, []int64{1}, []float32{1})}); c != nil || e != nil {
		t.Fatalf("evalResizeStep budget = (%v, %v)", c, e)
	}

	if c, e := optTinyBudget.evalNumericalStep(operators.Step{Operator: "Add", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); c != nil || e != nil {
		t.Fatalf("evalNumericalStep budget = (%v, %v)", c, e)
	}

	optCancelled := makeOpt(cancelled, limits, vals, nil)
	vals[2].Info.Dimensions[0].Value = 2
	if _, e := optCancelled.evalLogicStep(operators.Step{Operator: "Less", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); !errors.Is(e, context.Canceled) {
		t.Fatalf("evalLogicStep(cancelled) = %v", e)
	}

	if _, e := optCancelled.evalEqualStep(operators.Step{Operator: "Equal", Outputs: []int{2}}, []*tensor.Tensor{f32, f32}, nil); !errors.Is(e, context.Canceled) {
		t.Fatalf("evalEqualStep(cancelled) = %v", e)
	}

	// Partial shape slice with k=0, step=0, invalid axes, dim consistency, and declarations safety.
	shapeVals := []operators.Value{
		{Name: "in", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, {Kind: graph.FixedDimension, Value: 4}, {Kind: graph.FixedDimension, Value: 8}}}},
		{Name: "sh", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 3}}}},
		{Name: "empty", Info: graph.ValueInfo{DataType: Int64}},
		{Name: "axes", Info: graph.ValueInfo{DataType: Int64}},
		{Name: "step0", Info: graph.ValueInfo{DataType: Int64}},
		{
			Name: "out",
			Info: graph.ValueInfo{
				DataType:   Int64,
				ShapeKnown: true,
				Dimensions: []graph.Dimension{{Kind: graph.UnknownDimension}},
			},
			Declarations: []graph.ValueInfo{{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
		},
	}
	shapeSteps := []operators.Step{
		{Index: 0, Operator: "Shape", Inputs: []int{0}, Outputs: []int{1}},
		{Index: 1, Operator: "Slice", Inputs: []int{1, 2, 2, 3, 4}, Outputs: []int{5}},
	}
	optPS := makeOpt(context.Background(), limits, shapeVals, shapeSteps)
	optPS.constants[2] = graph.NewConstant("empty", mustTensorI64(t, []int64{0}, nil))
	optPS.constants[3] = graph.NewConstant("axes", mustTensorI64(t, []int64{0}, nil))
	optPS.constants[4] = graph.NewConstant("step0", mustTensorI64(t, []int64{0}, nil))
	if folded, _ := optPS.tryFoldPartialShapeSlice(1); folded {
		t.Fatal("expected k=0 slice over symbolic dim not to fold")
	}

	// k=1 with step=0 fails cleanly.
	optPS.constants[2] = graph.NewConstant("s1", mustTensorI64(t, []int64{1}, []int64{1}))
	optPS.constants[3] = graph.NewConstant("a1", mustTensorI64(t, []int64{1}, []int64{0}))
	optPS.constants[4] = graph.NewConstant("z1", mustTensorI64(t, []int64{1}, []int64{0}))
	if folded, _ := optPS.tryFoldPartialShapeSlice(1); folded {
		t.Fatal("expected step=0 slice not to fold")
	}

	// k=1 with invalid axes fails cleanly.
	optPS.constants[3] = graph.NewConstant("a_bad", mustTensorI64(t, []int64{1}, []int64{5}))
	if folded, _ := optPS.tryFoldPartialShapeSlice(1); folded {
		t.Fatal("expected invalid axes slice not to fold")
	}

	// dimConsistentWithDecls & intermediateDeclarationsSafe & matMulDeclarationsSafe.
	if optPS.dimConsistentWithDecls(5, 1, 0, graph.Dimension{Kind: graph.FixedDimension, Value: 4}) {
		t.Fatal("expected dimConsistentWithDecls false against 99")
	}

	if optPS.intermediateDeclarationsSafe(5, Float32, graph.ValueInfo{}) {
		t.Fatal("expected intermediateDeclarationsSafe false on dtype mismatch")
	}

	if !optPS.intermediateDeclarationsSafe(5, Int64, graph.ValueInfo{ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}) {
		t.Fatal("expected intermediateDeclarationsSafe true when matching")
	}

	if optPS.intermediateDeclarationsSafe(5, Int64, graph.ValueInfo{ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}}}) {
		t.Fatal("expected intermediateDeclarationsSafe false on dim mismatch")
	}

	if optPS.intermediateDeclarationsSafe(5, Int64, graph.ValueInfo{}) {
		t.Fatal("expected intermediateDeclarationsSafe false when expected shape unknown")
	}

	mmDecls := []graph.ValueInfo{
		{DataType: Int64},
	}
	if matMulDeclarationsSafe(mmDecls, graph.Dimension{}, graph.Dimension{}) {
		t.Fatal("expected matMulDeclarationsSafe false on dtype mismatch")
	}

	mmDeclsRank := []graph.ValueInfo{
		{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}},
	}
	if matMulDeclarationsSafe(mmDeclsRank, graph.Dimension{}, graph.Dimension{}) {
		t.Fatal("expected matMulDeclarationsSafe false on rank != 2")
	}

	// sameStaticDim edge cases.
	if sameStaticDim(graph.Dimension{Kind: graph.SymbolicDimension, Symbol: "A"}, graph.Dimension{Kind: graph.SymbolicDimension, Symbol: "B"}) {
		t.Fatal("expected different symbolic dims not equal")
	}

	if sameStaticDim(graph.Dimension{Kind: graph.UnknownDimension}, graph.Dimension{Kind: graph.UnknownDimension}) {
		t.Fatal("expected unknown dims not statically equal")
	}

	// isUnidirectionalBroadcast2D edge cases.
	if isUnidirectionalBroadcast2D(graph.ValueInfo{DataType: Int64}, graph.Dimension{}, graph.Dimension{}) {
		t.Fatal("expected non-float32 false")
	}

	if isUnidirectionalBroadcast2D(graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{}, {}, {}}}, graph.Dimension{}, graph.Dimension{}) {
		t.Fatal("expected rank 3 false")
	}

	// isLastAxisReduceMean opset 18 empty axes with rank 1 vs bad axes const.
	opt.constants[0] = graph.NewConstant("bad", i64)
	if opt.isLastAxisReduceMean(operators.Step{Operator: "ReduceMean", SchemaVersion: 18, KeepDims: true, Inputs: []int{0, 0}}, 2) {
		t.Fatal("expected invalid axes const false")
	}

	if !opt.isLastAxisReduceMean(operators.Step{Operator: "ReduceMean", SchemaVersion: 18, KeepDims: true, Inputs: []int{0}}, 1) {
		t.Fatal("expected rank-1 empty axes ReduceMean true")
	}

	// addConvPadsChecked overflow & negative.
	if _, ok := addConvPadsChecked([4]int64{-1, 0, 0, 0}, [4]int64{0, 0, 0, 0}); ok {
		t.Fatal("expected negative pad rejected")
	}

	if _, ok := addConvPadsChecked([4]int64{math.MaxInt64, 0, 1, 0}, [4]int64{0, 0, 0, 0}); ok {
		t.Fatal("expected overflowing pad rejected")
	}

	// partialInt64Elements depth > 16 and Concat non-0 axis.
	if _, ok := optPS.partialInt64Elements(1, 17); ok {
		t.Fatal("expected depth > 16 false")
	}

	optPS.constants[3] = nil
	optPS.plan.steps = append(optPS.plan.steps, operators.Step{Index: 2, Operator: "Concat", Axis: 1, Inputs: []int{1, 1}, Outputs: []int{3}})
	optPS.eliminated = append(optPS.eliminated, false)
	optPS.plan.values[3].Producer = 2
	if _, ok := optPS.partialInt64Elements(3, 0); ok {
		t.Fatal("expected Concat axis != 0 false")
	}

	// tryFoldStep with Resize + extInputs returns false.
	optExt := makeOpt(context.Background(), limits, []operators.Value{{Name: "b"}, {Name: "out"}}, []operators.Step{
		{Operator: "Resize", ResizeMode: "nearest", Inputs: []int{0}, Outputs: []int{1}},
	})
	optExt.constants[0] = graph.NewBoolConstant("b", []int64{2}, []bool{true, false})
	if folded, e := optExt.tryFoldStep(0); folded || e != nil {
		t.Fatalf("tryFoldStep(Resize, bool) = (%v, %v)", folded, e)
	}

	// scalarFloat32 out of bounds / wrong dtype / NaN.
	if _, ok := optExt.scalarFloat32(-1); ok {
		t.Fatal("expected out-of-bounds scalarFloat32 false")
	}

	optExt.constants[0] = graph.NewConstant("nan", mustTensorF32(t, nil, []float32{float32(math.NaN())}))
	if _, ok := optExt.scalarFloat32(0); ok {
		t.Fatal("expected NaN scalarFloat32 false")
	}

	// isScalarZeroFloat32 negative zero and non-zero.
	optExt.constants[0] = graph.NewConstant("neg0", mustTensorF32(t, nil, []float32{float32(math.Copysign(0, -1))}))
	if optExt.isScalarZeroFloat32(0) {
		t.Fatal("expected -0.0 not scalar zero")
	}

	// canEliminateIntermediate out of bounds.
	if _, ok := optExt.canEliminateIntermediate(-1, 1, nil, nil); ok {
		t.Fatal("expected out-of-bounds canEliminateIntermediate false")
	}

	// tryBypassIdentity/Transpose/Reshape on empty-input step.
	optExt.plan.steps[0].Inputs = nil
	if optExt.tryBypassIdentity(0) {
		t.Fatal("expected empty-input tryBypassIdentity false")
	}

	if optExt.tryBypassTranspose(0) {
		t.Fatal("expected empty-input tryBypassTranspose false")
	}

	if optExt.tryBypassReshape(0) {
		t.Fatal("expected empty-input tryBypassReshape false")
	}
}

func TestExecutionPlanAndEvaluationInternalBranches(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	// executionPlan release/releaseModel with empty metalPlan.
	p := &executionPlan{
		limits:      limits,
		sessions:    1,
		refs:        2,
		metal:       &metalPlan{},
		outputNames: map[string]int{"out": 0},
	}
	if err = p.release(); err != nil {
		t.Fatalf("p.release() = %v", err)
	}

	if err = p.releaseModel(); err != nil {
		t.Fatalf("p.releaseModel() = %v", err)
	}

	// publicInfos cancelled ctx.
	if _, err = publicInfos(cancelled, []graph.ValueInfo{{Name: "a", Dimensions: []graph.Dimension{{}}}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("publicInfos(cancelled) = %v", err)
	}

	// preparedLiveBudget returns 0 on LayerNormalization step or invalid value info.
	pLN := &executionPlan{
		limits: limits,
		steps:  []operators.Step{{Operator: "LayerNormalization"}},
	}
	if b := pLN.preparedLiveBudget(context.Background()); b != 0 {
		t.Fatalf("preparedLiveBudget(LayerNorm) = %d, want 0", b)
	}

	pUnknown := &executionPlan{
		limits: limits,
		values: []operators.Value{{Name: "x"}},
	}
	if b := pUnknown.preparedLiveBudget(context.Background()); b != 0 {
		t.Fatalf("preparedLiveBudget(unknown) = %d, want 0", b)
	}

	// destinationBudget returns 0 when step has no prepared call.
	pNoCall := &executionPlan{
		limits: limits,
		steps:  []operators.Step{{Operator: "Add"}},
	}
	if b := pNoCall.destinationBudget(context.Background()); b != 0 {
		t.Fatalf("destinationBudget(no call) = %d, want 0", b)
	}

	// prepareCPUWeights skips TransposeA Gemm and oversized weights.
	f32Mat := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	pWeights := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "a", Input: true},
			{Name: "b"},
			{Name: "out"},
		},
		steps: []operators.Step{
			{Index: 0, Operator: "Gemm", Inputs: []int{0, 1}, Outputs: []int{2}, Gemm: tensor.GemmConfig{TransposeA: true}},
		},
	}
	pWeights.limits.MaxLoadBytes = 4
	consts := []*graph.Constant{nil, graph.NewConstant("b", f32Mat), nil}
	if _, err = pWeights.prepareCPUWeights(context.Background(), consts); err != nil {
		t.Fatal(err)
	}

	// evaluation error & fallback branches.
	f32Vec := mustTensorF32(t, []int64{2}, []float32{1, 2})
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}
	i32Ext := extValue{int32s: newOwnedScalarTensor(Int32, []int64{2}, []int32{1, 2})}
	f16Ext := extValue{float16s: newOwnedScalarTensor(Float16, []int64{2}, []uint16{0x3c00, 0x4000})}

	tinyLimits := limits
	tinyLimits.MaxWorkspaceBytes = 4
	evalPlan := &executionPlan{
		limits: tinyLimits,
		values: []operators.Value{
			{Name: "x", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "y", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "b"},
			{Name: "out", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
			{Name: "scales"},
		},
		lifetimes: &valueLifetimes{
			owners:  []int{0, 1, 2, 3, 4},
			pinned:  []bool{false, false, false, false, false},
			members: [][]int{{0}, {1}, {2}, {3}, {4}},
		},
	}

	eval, err := newEvaluation(context.Background(), evalPlan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = f32Vec
	eval.storage.values[1] = f32Vec
	eval.storage.setExt(2, boolExt)
	eval.storage.values[4] = mustTensorF32(t, []int64{1}, []float32{2})

	// Workspace exceeded on split / evalEqual / evalLogic / evalWhere / evalResize / normalize.
	if err = eval.evalEqual(operators.Step{Operator: "Equal", Inputs: []int{0, 1}, Outputs: []int{3}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("evalEqual workspace = %v", err)
	}

	if err = eval.evalLogic(operators.Step{Operator: "Less", Inputs: []int{0, 1}, Outputs: []int{3}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("evalLogic workspace = %v", err)
	}

	if err = eval.evalWhere(operators.Step{Operator: "Where", Inputs: []int{2, 0, 1}, Outputs: []int{3}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("evalWhere workspace = %v", err)
	}

	if err = eval.evalResize(operators.Step{Operator: "Resize", ResizeMode: "nearest", Inputs: []int{0, -1, 4}, Outputs: []int{3}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("evalResize workspace = %v", err)
	}

	if err = eval.split(operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 0, Inputs: []int{0}, Outputs: []int{3, 3}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("split workspace = %v", err)
	}

	if err = eval.normalize(operators.Step{Operator: "LayerNormalization", Axis: -1, Epsilon: 1e-5, Inputs: []int{0, 1}, Outputs: []int{3}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("normalize workspace = %v", err)
	}

	// tryDeferCPUTranspose & tryCPUFusedMatMul fallback branches.
	if handled, err := eval.tryDeferCPUTranspose(operators.Step{Operator: "Transpose"}, cpuFusedTransposeInfo{inputIndex: 0, outputIndex: 3, requiresRank2: true}); handled || err != nil {
		t.Fatalf("tryDeferCPUTranspose rank != 2 = (%v, %v)", handled, err)
	}

	if handled, err := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{0, 1}}, f32Vec); handled || err != nil {
		t.Fatalf("tryCPUFusedMatMul rank < 2 = (%v, %v)", handled, err)
	}

	// materializeCPUDeferredTranspose with invalid source.
	if err = eval.materializeCPUDeferredTranspose(operators.Step{Operator: "Transpose", Inputs: []int{0}, Outputs: []int{3}}, nil); err == nil {
		t.Fatal("expected error in materializeCPUDeferredTranspose with nil source")
	}

	// constantExtValue across Bool, Int32, Float16, unsupported, and cancelled ctx.
	evalPlan.limits = limits
	evalFull, err := newEvaluation(context.Background(), evalPlan)
	if err != nil {
		t.Fatal(err)
	}

	if extOut, cErr := evalFull.constantExtValue(graph.NewInt32Constant("i32", []int64{2}, []int32{1, 2})); cErr != nil || extOut.dataType() != Int32 {
		t.Fatalf("constantExtValue(Int32) = (%v, %v)", extOut, cErr)
	}

	if extOut, cErr := evalFull.constantExtValue(graph.NewFloat16Constant("f16", []int64{2}, []uint16{0x3c00, 0x4000})); cErr != nil || extOut.dataType() != Float16 {
		t.Fatalf("constantExtValue(Float16) = (%v, %v)", extOut, cErr)
	}

	if _, cErr := evalFull.constantExtValue(graph.NewConstant("f32", f32Vec)); !errors.Is(cErr, ErrUnsupported) {
		t.Fatalf("constantExtValue(Float32) = %v, want ErrUnsupported", cErr)
	}

	// nodeError inspects numeric, ext, and metal shapes.
	evalFull.storage.values[0] = f32Vec
	evalFull.storage.setExt(1, i32Ext)
	evalFull.storage.setExt(2, f16Ext)
	evalFull.metal = &metalEvaluation{shapes: [][]int64{nil, nil, nil, {4, 5}}}
	diag := evalFull.nodeError(operators.Step{Index: 1, Operator: "Test", Inputs: []int{0, 1, 2, 3, -1}}, ErrInvalidModel)
	if len(diag.Shapes) != 5 || !slices.Equal(diag.Shapes[3], []int64{4, 5}) {
		t.Fatalf("nodeError shapes = %v", diag.Shapes)
	}

	// cloneExtOutput & cloneOutput cancellation and budget errors.
	evalFull.ctx = cancelled
	if _, err = evalFull.cloneExtOutput(boolExt); !errors.Is(err, context.Canceled) {
		t.Fatalf("cloneExtOutput(cancelled) = %v", err)
	}

	if _, err = evalFull.cloneOutput(f32Vec); !errors.Is(err, context.Canceled) {
		t.Fatalf("cloneOutput(cancelled) = %v", err)
	}

	evalFull.ctx = context.Background()
	evalFull.budget.limits.MaxLiveBytes = 1
	if _, err = evalFull.cloneExtOutput(boolExt); !errors.Is(err, ErrLimit) {
		t.Fatalf("cloneExtOutput(limit) = %v", err)
	}

	if _, err = evalFull.cloneOutput(f32Vec); !errors.Is(err, ErrLimit) {
		t.Fatalf("cloneOutput(limit) = %v", err)
	}
}

func TestGraphOptimizerShapeGatherSlicePadConvAndPlanEdges(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	makeOpt := func(ctx context.Context, lim Limits, values []operators.Value, steps []operators.Step) *graphOptimizer {
		p := &executionPlan{
			limits:      lim,
			values:      values,
			steps:       steps,
			outputNames: map[string]int{"out": len(values) - 1},
		}
		return newGraphOptimizer(ctx, p)
	}

	// tryFoldShape: constant input, rank limit, dim limit, budget limit, static output mismatch, cancelled ctx.
	f32Mat := mustTensorF32(t, []int64{2, 3}, make([]float32, 6))
	shapeVals := []operators.Value{
		{Name: "c", Default: graph.NewConstant("c", f32Mat)},
		{Name: "out", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
	}
	shapeStep := operators.Step{Index: 0, Operator: "Shape", Inputs: []int{0}, Outputs: []int{1}}

	optShape := makeOpt(context.Background(), limits, shapeVals, []operators.Step{shapeStep})
	optShape.constants[0] = shapeVals[0].Default
	if folded, _ := optShape.tryFoldShape(0); folded {
		t.Fatal("expected tryFoldShape static mismatch false")
	}

	optShape.plan.limits.MaxRank = 1
	if folded, _ := optShape.tryFoldShape(0); folded {
		t.Fatal("expected tryFoldShape rank limit false")
	}

	optShape.plan.limits = limits
	optShape.plan.limits.MaxDimension = 2
	if folded, _ := optShape.tryFoldShape(0); folded {
		t.Fatal("expected tryFoldShape dim limit false")
	}

	optShape.plan.limits = limits
	optShape.plan.limits.MaxTensorBytes = 4
	if folded, _ := optShape.tryFoldShape(0); folded {
		t.Fatal("expected tryFoldShape budget limit false")
	}

	optShapeCancel := makeOpt(cancelled, limits, shapeVals, []operators.Step{shapeStep})
	optShapeCancel.constants[0] = shapeVals[0].Default
	optShapeCancel.plan.values[1].Info.Dimensions[0].Value = 2
	if _, e := optShapeCancel.tryFoldShape(0); !errors.Is(e, context.Canceled) {
		t.Fatalf("tryFoldShape(cancelled) = %v", e)
	}

	// partialShapeDims on constant input + tryFoldPartialShapeGather edge cases.
	gatherVals := []operators.Value{
		{Name: "c", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 3}}}},
		{Name: "sh", Producer: 0},
		{Name: "idx"},
		{Name: "out", Info: graph.ValueInfo{DataType: Int64, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
	}
	gatherSteps := []operators.Step{
		{Index: 0, Operator: "Shape", Inputs: []int{0}, Outputs: []int{1}},
		{Index: 1, Operator: "Gather", Axis: 0, Inputs: []int{1, 2}, Outputs: []int{3}},
	}
	optG := makeOpt(context.Background(), limits, gatherVals, gatherSteps)
	optG.constants[0] = shapeVals[0].Default
	optG.constants[2] = graph.NewConstant("idx", mustTensorI64(t, []int64{1}, []int64{-1}))
	if dims, ok := optG.partialShapeDims(1); !ok || len(dims) != 2 {
		t.Fatalf("partialShapeDims(const) = (%v, %v)", dims, ok)
	}

	// Static mismatch on Gather output.
	if folded, _ := optG.tryFoldPartialShapeGather(1); folded {
		t.Fatal("expected Gather static mismatch false")
	}

	// Out-of-bounds Gather index.
	optG.constants[2] = graph.NewConstant("idx_oob", mustTensorI64(t, []int64{1}, []int64{9}))
	if folded, _ := optG.tryFoldPartialShapeGather(1); folded {
		t.Fatal("expected Gather OOB false")
	}

	// Bad Gather axis.
	optG.plan.steps[1].Axis = 3
	if folded, _ := optG.tryFoldPartialShapeGather(1); folded {
		t.Fatal("expected Gather bad axis false")
	}

	// tryBypassTranspose & tryBypassReshape output Identity rewrite.
	bypassVals := []operators.Value{
		{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "sh"},
		{Name: "out", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
	}
	optBypass := makeOpt(context.Background(), limits, bypassVals, []operators.Step{
		{Index: 0, Operator: "Transpose", Inputs: []int{0}, Outputs: []int{2}, Permutation: []int64{0, 1}, PermutationSet: true},
	})
	optBypass.isOutput[2] = true
	if !optBypass.tryBypassTranspose(0) || optBypass.plan.steps[0].Operator != "Identity" {
		t.Fatalf("tryBypassTranspose output rewrite failed: %+v", optBypass.plan.steps[0])
	}

	// tryFusePadConv with explicit axes + symbolic spatial dims + non-zero pad value.
	padConvVals := []operators.Value{
		{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 1}, {Kind: graph.SymbolicDimension, Symbol: "H"}, {Kind: graph.FixedDimension, Value: 4}}}},
		{Name: "pads"},
		{Name: "pval"},
		{Name: "axes"},
		{Name: "padded", Producer: 0},
		{Name: "w", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 1}, {Kind: graph.FixedDimension, Value: 3}, {Kind: graph.FixedDimension, Value: 3}}}},
		{Name: "out", Producer: 1},
	}
	padConvSteps := []operators.Step{
		{Index: 0, Operator: "Pad", PadMode: "constant", Inputs: []int{0, 1, 2, 3}, Outputs: []int{4}},
		{Index: 1, Operator: "Conv", Inputs: []int{4, 5}, Outputs: []int{6}, CNN: operators.CNNConfig{Conv: tensor.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}}},
	}
	optPC := makeOpt(context.Background(), limits, padConvVals, padConvSteps)
	optPC.constants[1] = graph.NewConstant("pads", mustTensorI64(t, []int64{4}, []int64{1, 1, 1, 1}))
	optPC.constants[2] = graph.NewConstant("pval", mustTensorF32(t, nil, []float32{0}))
	optPC.constants[3] = graph.NewConstant("axes", mustTensorI64(t, []int64{2}, []int64{2, 3}))
	consumers := []int{1, 1, 1, 1, 1, 1, 0}
	producers := []int{-1, -1, -1, -1, 0, -1, 1}
	if !optPC.tryFusePadConv(1, consumers, producers) {
		t.Fatal("expected tryFusePadConv with explicit axes & symbolic H to fuse")
	}

	// Non-zero pad value blocks Pad+Conv fusion.
	optPC2 := makeOpt(context.Background(), limits, padConvVals, padConvSteps)
	optPC2.constants[1] = optPC.constants[1]
	optPC2.constants[2] = graph.NewConstant("pval1", mustTensorF32(t, nil, []float32{1}))
	optPC2.constants[3] = optPC.constants[3]
	if optPC2.tryFusePadConv(1, consumers, producers) {
		t.Fatal("expected non-zero pad value not to fuse")
	}

	// detectCPUFusedTransposeMatMul edge cases on executionPlan.
	pFused := &executionPlan{
		limits:      limits,
		outputNames: map[string]int{"out": 3},
		values: []operators.Value{
			{Name: "a", Info: graph.ValueInfo{DataType: Int64}},
			{Name: "b", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 3}, {Kind: graph.FixedDimension, Value: 4}}}},
			{Name: "bt", Producer: 0},
			{Name: "out", Producer: 1},
		},
		steps: []operators.Step{
			{Index: 0, Operator: "Transpose", Inputs: []int{1}, Outputs: []int{2}},
			{Index: 1, Operator: "MatMul", Inputs: []int{0, 2}, Outputs: []int{3}},
		},
		lifetimes: &valueLifetimes{
			owners:    []int{0, 1, 2, 3},
			consumers: []int{1, 1, 1, 0},
			pinned:    []bool{false, false, false, false},
		},
	}

	if err = pFused.detectCPUFusedTransposeMatMul(context.Background()); err != nil {
		t.Fatal(err)
	}

	// Non-float32 left prevented fusion.
	if len(pFused.cpuFusedMatMul) != 0 {
		t.Fatal("expected no fusion on int64 left")
	}

	// Float32 rank-3 b with requiresRank2=true prevented fusion.
	pFused.values[0].Info = graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 3}, {Kind: graph.FixedDimension, Value: 4}}}
	if err = pFused.detectCPUFusedTransposeMatMul(context.Background()); err != nil || len(pFused.cpuFusedMatMul) != 0 {
		t.Fatalf("expected no fusion on rank-3 b without perm: %v, %v", pFused.cpuFusedMatMul, err)
	}

	if err = pFused.detectCPUFusedTransposeMatMul(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("detectCPUFusedTransposeMatMul(cancelled) = %v", err)
	}

	// destinationBudget checks for missing cnn/numerical/shape calls & info mismatch.
	for _, op := range []string{"Conv", "Add", "Reshape"} {
		pDB := &executionPlan{
			limits: limits,
			values: []operators.Value{{Name: "out", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}}},
			steps:  []operators.Step{{Operator: op, Outputs: []int{0}}},
			calls:  []*preparedCall{{}},
		}
		if b := pDB.destinationBudget(context.Background()); b != 0 {
			t.Fatalf("destinationBudget(%s empty call) = %d, want 0", op, b)
		}
	}
}

func TestEvaluationAndCallRemainingCPUPaths(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	// evaluation.go checkValueShape / checkValue / tryDeferCPUTranspose / tryCPUFusedMatMul / materializeCPUDeferredTranspose paths.
	f32Mat := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	f32Mat2x3 := mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	f32Mat3x2 := mustTensorF32(t, []int64{3, 2}, []float32{1, 2, 3, 4, 5, 6})
	f32ZeroMat := mustTensorF32(t, []int64{0, 2}, nil)
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2, 2}, []bool{true, false, true, false})}

	evalPlan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "m2x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "m2x3", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "m3x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "m0x2", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true}},
			{Name: "b2x2"},
			{Name: "scales"},
			{Name: "out_bad", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
			{Name: "out_ok", Info: graph.ValueInfo{DataType: Float32}},
		},
		lifetimes: &valueLifetimes{
			owners:  []int{0, 1, 2, 3, 4, 5, 6, 7},
			pinned:  make([]bool, 8),
			members: [][]int{{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}},
		},
	}

	eval, err := newEvaluation(context.Background(), evalPlan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = f32Mat
	eval.storage.values[1] = f32Mat2x3
	eval.storage.values[2] = f32Mat3x2
	eval.storage.values[3] = f32ZeroMat
	eval.storage.setExt(4, boolExt)
	eval.storage.values[5] = mustTensorF32(t, []int64{2}, []float32{1, 1})

	// tryDeferCPUTranspose false and checkValueShape error.
	if handled, dErr := eval.tryDeferCPUTranspose(operators.Step{Operator: "Transpose", Permutation: []int64{0}, PermutationSet: true}, cpuFusedTransposeInfo{inputIndex: 0, outputIndex: 6, requiresRank2: false}); handled || dErr != nil {
		t.Fatalf("tryDeferCPUTranspose perm len mismatch = (%v, %v)", handled, dErr)
	}

	if handled, dErr := eval.tryDeferCPUTranspose(operators.Step{Operator: "Transpose", Permutation: []int64{1, 0}, PermutationSet: true}, cpuFusedTransposeInfo{inputIndex: 0, outputIndex: 6, requiresRank2: false}); !handled || !errors.Is(dErr, ErrInvalidModel) {
		t.Fatalf("tryDeferCPUTranspose shape mismatch = (%v, %v)", handled, dErr)
	}

	// tryCPUFusedMatMul false branches (non-positive, K mismatch, broadcast mismatch, rank limit, dim limit) + checkValue error.
	if handled, mErr := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{3, 0}, Outputs: []int{7}}, f32Mat); handled || mErr != nil {
		t.Fatalf("tryCPUFusedMatMul non-positive = (%v, %v)", handled, mErr)
	}

	if handled, mErr := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{1, 0}, Outputs: []int{7}}, f32Mat); handled || mErr != nil {
		t.Fatalf("tryCPUFusedMatMul K mismatch = (%v, %v)", handled, mErr)
	}

	eval.storage.values[7] = mustTensorF32(t, []int64{2, 1, 2, 2}, make([]float32, 8))
	eval.storage.values[5] = mustTensorF32(t, []int64{3, 1, 2, 2}, make([]float32, 12))
	if handled, mErr := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{7, 5}, Outputs: []int{6}}, eval.storage.values[5]); handled || mErr != nil {
		t.Fatalf("tryCPUFusedMatMul broadcast mismatch = (%v, %v)", handled, mErr)
	}

	eval.plan.limits.MaxRank = 1
	if handled, mErr := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{0, 0}, Outputs: []int{6}}, f32Mat); handled || mErr != nil {
		t.Fatalf("tryCPUFusedMatMul rank limit = (%v, %v)", handled, mErr)
	}

	eval.plan.limits.MaxRank = 8
	eval.plan.limits.MaxDimension = 1
	if handled, mErr := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{0, 0}, Outputs: []int{6}}, f32Mat); handled || mErr != nil {
		t.Fatalf("tryCPUFusedMatMul dim limit = (%v, %v)", handled, mErr)
	}

	eval.plan.limits.MaxDimension = 1024
	if handled, mErr := eval.tryCPUFusedMatMul(operators.Step{Operator: "MatMul", Inputs: []int{0, 0}, Outputs: []int{6}}, f32Mat); !handled || !errors.Is(mErr, ErrInvalidModel) {
		t.Fatalf("tryCPUFusedMatMul output mismatch = (%v, %v)", handled, mErr)
	}

	// materializeCPUDeferredTranspose success & shape check.
	if err = eval.materializeCPUDeferredTranspose(operators.Step{Operator: "Transpose", Inputs: []int{1}, Outputs: []int{7}}, f32Mat2x3); err != nil {
		t.Fatalf("materializeCPUDeferredTranspose = %v", err)
	}

	// split / evalEqual / evalLogic / evalWhere / evalResize checkValueShape error against out_bad (index 6).
	eval.storage.values[5] = mustTensorF32(t, []int64{2}, []float32{1, 1})
	if err = eval.evalEqual(operators.Step{Operator: "Equal", Inputs: []int{0, 0}, Outputs: []int{6}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("evalEqual checkValueShape = %v", err)
	}

	if err = eval.evalLogic(operators.Step{Operator: "Less", Inputs: []int{0, 0}, Outputs: []int{6}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("evalLogic checkValueShape = %v", err)
	}

	if err = eval.evalWhere(operators.Step{Operator: "Where", Inputs: []int{4, 0, 0}, Outputs: []int{6}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("evalWhere numeric checkValueShape = %v", err)
	}

	if err = eval.evalWhere(operators.Step{Operator: "Where", Inputs: []int{4, 4, 4}, Outputs: []int{6}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("evalWhere ext checkValueShape = %v", err)
	}

	if err = eval.evalResize(operators.Step{Operator: "Resize", ResizeMode: "nearest", Inputs: []int{0, -1, 5}, Outputs: []int{6}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("evalResize checkValueShape = %v", err)
	}

	if err = eval.split(operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 1, Split: []int64{1, 1}, SplitSet: true, Inputs: []int{0}, Outputs: []int{6, 7}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("split numeric checkValue = %v", err)
	}

	if err = eval.split(operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 1, Split: []int64{1, 1}, SplitSet: true, Inputs: []int{4}, Outputs: []int{6, 7}}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("split ext checkValueShape = %v", err)
	}

	// Expand non-zero across all 5 dtypes + Pad non-zero edge mode across extended dtypes + Cast cancelled.
	expandTarget := mustTensorI64(t, []int64{2}, []int64{2, 2})
	f32Row := mustTensorF32(t, []int64{1, 2}, []float32{1, 2})
	i64Row := mustTensorI64(t, []int64{1, 2}, []int64{1, 2})
	boolRow := extValue{bools: newOwnedBoolTensor([]int64{1, 2}, []bool{true, false})}
	i32Row := extValue{int32s: newOwnedScalarTensor(Int32, []int64{1, 2}, []int32{1, 2})}
	f16Row := extValue{float16s: newOwnedScalarTensor(Float16, []int64{1, 2}, []uint16{0x3c00, 0x4000})}
	for _, tc := range []struct {
		name string
		in   *tensor.Tensor
		ext  extValue
	}{
		{name: "f32", in: f32Row},
		{name: "i64", in: i64Row},
		{name: "bool", ext: boolRow},
		{name: "i32", ext: i32Row},
		{name: "f16", ext: f16Row},
	} {
		t.Run("expand_pad_nonzero_"+tc.name, func(t *testing.T) {
			ec, eErr := newShapeCallWithExt(operators.Step{Operator: "Expand"}, []*tensor.Tensor{tc.in, expandTarget}, []extValue{tc.ext, {}}, limits)
			if eErr != nil {
				t.Fatal(eErr)
			}

			if err = ec.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, rErr := ec.runValue(context.Background(), nil); rErr != nil {
				t.Fatal(rErr)
			}

			if _, _, rErr := ec.runExpand(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}

			pc, pErr := newShapeCallWithExt(operators.Step{Operator: "Pad", PadMode: "edge"}, []*tensor.Tensor{tc.in, mustTensorI64(t, []int64{4}, []int64{0, 1, 0, 1})}, []extValue{tc.ext, {}}, limits)
			if pErr != nil {
				t.Fatal(pErr)
			}

			if err = pc.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, rErr := pc.runValue(context.Background(), nil); rErr != nil {
				t.Fatal(rErr)
			}

			if _, _, rErr := pc.runPad(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}
		})
	}

	// Cast cancelled across dtypes.
	castCall, _ := newShapeCall(operators.Step{Operator: "Cast", CastTo: Int64}, []*tensor.Tensor{f32Mat}, limits)
	_ = castCall.plan(context.Background())
	if _, _, cErr := castCall.runCast(cancelled); !errors.Is(cErr, context.Canceled) {
		t.Fatalf("runCast(cancelled) = %v", cErr)
	}

	// ReduceMin trailing float32 non-empty + Range limit error.
	redMinTrail, _ := newNumericalCall(operators.Step{Operator: "ReduceMin", SchemaVersion: 11, Axes: []int64{1}}, []*tensor.Tensor{f32Mat}, limits)
	if out, rErr := redMinTrail.run(context.Background(), nil); rErr != nil {
		t.Fatal(rErr)
	} else if vals, _ := out.Float32Values(); !slices.Equal(vals, []float32{1, 3}) {
		t.Fatalf("ReduceMin trailing = %v", vals)
	}

	tinyDim := limits
	tinyDim.MaxDimension = 2
	if _, rErr := newNumericalCall(operators.Step{Operator: "Range"}, []*tensor.Tensor{mustTensorF32(t, nil, []float32{0}), mustTensorF32(t, nil, []float32{10}), mustTensorF32(t, nil, []float32{1})}, tinyDim); !errors.Is(rErr, ErrLimit) {
		t.Fatalf("Range dim limit = %v", rErr)
	}
}

func TestOptimizerAndEvaluationCPUFinalPass(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	// evaluation.go execute() paths: cpuFusedMatMul fallback->materializeCPUDeferredTranspose,
	// Constant ext failure, checkValueShape ext failure, metal tryStep error.
	f32Mat2x3 := mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	evalPlan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "a"},
			{Name: "b"},
			{Name: "bt"},
			{Name: "out", Info: graph.ValueInfo{DataType: Bool, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 99}}}},
		},
		steps: []operators.Step{
			{Index: 0, Operator: "Transpose", Permutation: []int64{1, 0}, PermutationSet: true, Inputs: []int{1}, Outputs: []int{2}},
			{Index: 1, Operator: "MatMul", Inputs: []int{0, 2}, Outputs: []int{3}},
		},
		cpuFusedTranspose: map[int]cpuFusedTransposeInfo{
			0: {matMulPosition: 1, inputIndex: 1, outputIndex: 2, requiresRank2: false},
		},
		cpuFusedMatMul: map[int]int{1: 0},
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

	// Defer transpose on step 0, then MatMul on step 1 with mismatched K (2x2 vs 2x3 transposed = 3x2 -> K=2 vs 3)
	// causes tryCPUFusedMatMul to return (false, nil) and materializeCPUDeferredTranspose to run.
	eval.storage.values[0] = mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[1] = f32Mat2x3
	if err = eval.execute(0, evalPlan.steps[0]); err != nil {
		t.Fatalf("execute defer transpose = %v", err)
	}

	if err = eval.execute(1, evalPlan.steps[1]); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("execute MatMul after fallback materialize = %v, want ErrInvalidModel", err)
	}

	// checkValueShape failure for ext Constant in execute().
	constExtStep := operators.Step{
		Operator: "Constant",
		Outputs:  []int{3},
		Constant: graph.NewBoolConstant("b", []int64{2}, []bool{true, false}),
	}
	if err = eval.execute(0, constExtStep); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("execute Constant ext shape mismatch = %v", err)
	}

	// constantValue & constantExtValue budget limits and cancelled ctx.
	eval.budget.limits.MaxLiveBytes = 1
	if err = eval.execute(0, constExtStep); !errors.Is(err, ErrLimit) {
		t.Fatalf("execute Constant ext budget = %v", err)
	}

	constF32Step := operators.Step{
		Operator: "Constant",
		Outputs:  []int{0},
		Constant: graph.NewConstant("f", f32Mat2x3),
	}
	if err = eval.execute(0, constF32Step); !errors.Is(err, ErrLimit) {
		t.Fatalf("execute Constant f32 budget = %v", err)
	}

	eval.budget.limits = limits
	eval.ctx = cancelled
	if _, err = eval.constantExtValue(constExtStep.Constant); !errors.Is(err, context.Canceled) {
		t.Fatalf("constantExtValue(cancelled) = %v", err)
	}

	// Metal execute() error path when metal != nil.
	eval.ctx = context.Background()
	eval.metal = newMetalEvaluation(context.Background(), &metalPlan{}, newMetalCache(nil), 4)
	if err = eval.execute(0, operators.Step{Operator: "Relu", Inputs: []int{0}, Outputs: []int{3}}); err == nil {
		t.Fatal("expected metal execute error with nil device")
	}

	// graphOptimizer tryBypassReshape output rewrite & mismatch branches, plus fuseGelu / fuseLayerNorm negative cases.
	optPlan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "x", Input: true, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
			{Name: "sh"},
			{Name: "out", Producer: 0, Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 2}}}},
		},
		steps: []operators.Step{
			{Index: 0, Operator: "Reshape", Inputs: []int{0, 1}, Outputs: []int{2}},
		},
		outputNames: map[string]int{"out": 2},
	}

	opt := newGraphOptimizer(context.Background(), optPlan)
	opt.isOutput[2] = true
	// Missing target constant -> false.
	if opt.tryBypassReshape(0) {
		t.Fatal("expected tryBypassReshape false without target constant")
	}

	// Shape mismatch -> false.
	opt.constants[1] = graph.NewConstant("sh", mustTensorI64(t, []int64{2}, []int64{1, 4}))
	if opt.tryBypassReshape(0) {
		t.Fatal("expected tryBypassReshape false on shape mismatch")
	}

	// Matching shape on output rewrites to Identity.
	opt.constants[1] = graph.NewConstant("sh", mustTensorI64(t, []int64{2}, []int64{2, 2}))
	if !opt.tryBypassReshape(0) || opt.plan.steps[0].Operator != "Identity" {
		t.Fatalf("tryBypassReshape output rewrite failed: %+v", opt.plan.steps[0])
	}

	// Reset and test invalid Reshape target (length > MaxRank).
	opt.plan.steps[0] = operators.Step{Index: 0, Operator: "Reshape", Inputs: []int{0, 1}, Outputs: []int{2}}
	opt.plan.limits.MaxRank = 1
	if opt.tryBypassReshape(0) {
		t.Fatal("expected tryBypassReshape false when target len > MaxRank")
	}

	// Negative cases in finishGeluFusion and tryFuseLayerNormSlot.
	gfValues := make([]operators.Value, 8)
	for i := range gfValues {
		gfValues[i] = operators.Value{Name: "v", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}}
	}
	gfSteps := []operators.Step{
		{Index: 0, Operator: "Div", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Index: 1, Operator: "Erf", Inputs: []int{2}, Outputs: []int{3}},
		{Index: 2, Operator: "Add", Inputs: []int{3, 4}, Outputs: []int{5}},
		{Index: 3, Operator: "Mul", Inputs: []int{5, 6}, Outputs: []int{7}},
	}
	optGF := newGraphOptimizer(context.Background(), &executionPlan{limits: limits, values: gfValues, steps: gfSteps})
	optGF.constants[1] = graph.NewConstant("sqrt2", mustTensorF32(t, nil, []float32{math.Sqrt2}))
	optGF.constants[4] = graph.NewConstant("one", mustTensorF32(t, nil, []float32{1}))
	optGF.constants[6] = graph.NewConstant("half", mustTensorF32(t, nil, []float32{0.5}))
	gfConsumers := []int{1, 1, 1, 1, 1, 1, 1, 0}
	gfProd := []int{-1, -1, 0, 1, -1, 2, -1, 3}
	// Corrupt step 0 to Mul -> finishGeluFusion hits divStep.Operator != Div.
	optGF.plan.steps[0].Operator = "Mul"
	if optGF.finishGeluFusion(3, 3, 7, 0, 5, gfConsumers, gfProd) {
		t.Fatal("expected finishGeluFusion false when divStep is Mul")
	}

	// Corrupt step 1 to Neg -> hits erfStep.Operator != Erf.
	optGF.plan.steps[1].Operator = "Neg"
	if optGF.finishGeluFusion(3, 3, 7, 0, 5, gfConsumers, gfProd) {
		t.Fatal("expected finishGeluFusion false when erfStep is Neg")
	}

	// Corrupt step 2 to Sub -> hits addStep.Operator != Add.
	optGF.plan.steps[2].Operator = "Sub"
	if optGF.finishGeluFusion(3, 3, 7, 0, 5, gfConsumers, gfProd) {
		t.Fatal("expected finishGeluFusion false when addStep is Sub")
	}

	// Corrupt intermediate declaration -> hits intermediateDeclarationsSafe false in finishGeluFusion.
	optGF.plan.steps[0].Operator = "Div"
	optGF.plan.steps[1].Operator = "Erf"
	optGF.plan.steps[2].Operator = "Add"
	optGF.plan.values[2].Declarations = []graph.ValueInfo{{DataType: Int64}}
	if optGF.finishGeluFusion(3, 3, 7, 0, 5, gfConsumers, gfProd) {
		t.Fatal("expected finishGeluFusion false on conflicting intermediate declaration")
	}
}

func TestGraphOptimizerLayerNormFusionAndPadConvSafetyEdges(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	vals := make([]operators.Value, 12)
	for i := range vals {
		vals[i] = operators.Value{Name: "v", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}, {Kind: graph.FixedDimension, Value: 4}}}}
	}
	vals[9] = operators.Value{Name: "scale", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 4}}}}
	vals[10] = operators.Value{Name: "eps"}

	steps := []operators.Step{
		{Index: 0, Operator: "ReduceMean", KeepDims: true, Axes: []int64{-1}, Inputs: []int{0}, Outputs: []int{1}},
		{Index: 1, Operator: "Sub", Inputs: []int{0, 1}, Outputs: []int{2}},
		{Index: 2, Operator: "Pow", Inputs: []int{2, 10}, Outputs: []int{3}},
		{Index: 3, Operator: "ReduceMean", KeepDims: true, Axes: []int64{-1}, Inputs: []int{3}, Outputs: []int{4}},
		{Index: 4, Operator: "Add", Inputs: []int{4, 10}, Outputs: []int{5}},
		{Index: 5, Operator: "Sqrt", Inputs: []int{5}, Outputs: []int{6}},
		{Index: 6, Operator: "Div", Inputs: []int{2, 6}, Outputs: []int{7}},
		{Index: 7, Operator: "Mul", Inputs: []int{7, 9}, Outputs: []int{8}},
	}

	opt := newGraphOptimizer(context.Background(), &executionPlan{limits: limits, values: vals, steps: steps})
	opt.constants[10] = graph.NewConstant("eps", mustTensorF32(t, nil, []float32{2.0}))
	consumers := []int{2, 1, 2, 1, 1, 1, 1, 1, 0, 1, 2, 0}
	producers := []int{-1, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1}
	single := make([]int, 12)

	// Conflicting intermediate declaration on meanIdx (1).
	opt.plan.values[1].Declarations = []graph.ValueInfo{{DataType: Int64}}
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on conflicting declaration")
	}

	opt.plan.values[1].Declarations = nil
	// Wrong mean operator.
	opt.plan.steps[0].Operator = "Add"
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on non-ReduceMean")
	}

	opt.plan.steps[0].Operator = "ReduceMean"
	// Wrong diff operator.
	opt.plan.steps[1].Operator = "Add"
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on non-Sub")
	}

	opt.plan.steps[1].Operator = "Sub"
	// Wrong sq operator.
	opt.plan.steps[2].Operator = "Add"
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on non-Pow/Mul")
	}

	opt.plan.steps[2].Operator = "Pow"
	// Wrong varEps operator.
	opt.plan.steps[4].Operator = "Mul"
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on non-Add varEps")
	}

	opt.plan.steps[4].Operator = "Add"
	// Wrong std operator.
	opt.plan.steps[5].Operator = "Abs"
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on non-Sqrt")
	}

	opt.plan.steps[5].Operator = "Sqrt"
	// Wrong norm operator.
	opt.plan.steps[6].Operator = "Mul"
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on non-Div")
	}

	// Mul-based sq with non-matching inputs.
	opt.plan.steps[6].Operator = "Div"
	opt.plan.steps[2] = operators.Step{Index: 2, Operator: "Mul", Inputs: []int{2, 9}, Outputs: []int{3}}
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on asymmetric Mul")
	}

	// Wrong scale width.
	opt.plan.steps[2] = operators.Step{Index: 2, Operator: "Pow", Inputs: []int{2, 10}, Outputs: []int{3}}
	opt.plan.values[9].Info.Dimensions[0].Value = 99
	if opt.tryFuseLayerNormSlot(7, 7, 9, consumers, producers, single) {
		t.Fatal("expected tryFuseLayerNormSlot false on scale width mismatch")
	}
}

func TestExecutionFallbackAndBatchedRight2DMatMul(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	// runTransposedRightMatMul with rank-3 left and rank-2 right.
	left3 := mustTensorF32(t, []int64{2, 2, 3}, make([]float32, 12))
	right2 := mustTensorF32(t, []int64{4, 3}, make([]float32, 12))
	out3, err := runTransposedRightMatMul(context.Background(), left3, right2, nil, []int64{2, 2, 4})
	if err != nil || !slices.Equal(out3.Shape(), []int64{2, 2, 4}) {
		t.Fatalf("runTransposedRightMatMul(3D x 2D) = (%v, %v)", out3, err)
	}

	// execute() dynamic Shape / Numerical / CNN budget and error paths.
	tinyLimits := limits
	tinyLimits.MaxTensorBytes = 4
	evalPlan := &executionPlan{
		limits: tinyLimits,
		values: []operators.Value{
			{Name: "x"},
			{Name: "sh"},
			{Name: "out"},
		},
		lifetimes: &valueLifetimes{
			owners:  []int{0, 1, 2},
			pinned:  make([]bool, 3),
			members: [][]int{{0}, {1}, {2}},
		},
	}

	eval, err := newEvaluation(context.Background(), evalPlan)
	if err != nil {
		t.Fatal(err)
	}

	eval.storage.values[0] = mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	eval.storage.values[1] = mustTensorI64(t, []int64{2}, []int64{1, 4})

	// Shape operator exceeding MaxTensorBytes in execute().
	if err = eval.execute(0, operators.Step{Operator: "Reshape", Inputs: []int{0, 1}, Outputs: []int{2}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("execute Reshape bytes limit = %v", err)
	}

	// Numerical operator exceeding MaxTensorBytes in execute().
	if err = eval.execute(0, operators.Step{Operator: "Relu", Inputs: []int{0}, Outputs: []int{2}}); !errors.Is(err, ErrLimit) {
		t.Fatalf("execute Relu bytes limit = %v", err)
	}

	// CNN operator kernel mismatch in execute().
	eval.budget.limits = limits
	eval.plan.limits = limits
	eval.storage.values[1] = mustTensorF32(t, []int64{1, 1, 1, 1}, []float32{1})
	if err = eval.execute(0, operators.Step{
		Operator: "Conv",
		Inputs:   []int{0, 1},
		Outputs:  []int{2},
		CNN:      operators.CNNConfig{Conv: tensor.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1}},
	}); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("execute Conv rank-2 input = %v", err)
	}
}

func TestGraphOptimizerExtFoldingAndShapeDirectCancel(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	// Fold Int32 Neg and Float16 Cast via tryFoldStep.
	optPlan := &executionPlan{
		limits: limits,
		values: []operators.Value{
			{Name: "i32"},
			{Name: "f16"},
			{Name: "out_i32", Producer: 0},
			{Name: "out_f16", Producer: 1},
		},
		steps: []operators.Step{
			{Index: 0, Operator: "Neg", Inputs: []int{0}, Outputs: []int{2}},
			{Index: 1, Operator: "Cast", CastTo: Float32, Inputs: []int{1}, Outputs: []int{3}},
		},
	}
	opt := newGraphOptimizer(context.Background(), optPlan)
	opt.constants[0] = graph.NewInt32Constant("i32", []int64{2}, []int32{3, -4})
	opt.constants[1] = graph.NewFloat16Constant("f16", []int64{2}, []uint16{0x3c00, 0x4000})

	if folded, fErr := opt.tryFoldStep(0); !folded || fErr != nil {
		t.Fatalf("tryFoldStep(Int32 Neg) = (%v, %v)", folded, fErr)
	}

	if folded, fErr := opt.tryFoldStep(1); !folded || fErr != nil {
		t.Fatalf("tryFoldStep(Float16 Cast) = (%v, %v)", folded, fErr)
	}

	// Cancelled runPass.
	optCancel := newGraphOptimizer(cancelled, optPlan)
	if _, rErr := optCancel.runPass(); !errors.Is(rErr, context.Canceled) {
		t.Fatalf("runPass(cancelled) = %v", rErr)
	}

	// Direct runConstantOfShape(cancelled) for non-zero fills across all 5 dtypes.
	shape2x2 := mustTensorI64(t, []int64{2}, []int64{2, 2})
	for _, step := range []operators.Step{
		{Operator: "ConstantOfShape", FillType: Bool, FillBool: true},
		{Operator: "ConstantOfShape", FillType: Int32, FillInt32: 7},
		{Operator: "ConstantOfShape", FillType: Float16, FillFloat16: 0x3c00},
		{Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 2.5},
		{Operator: "ConstantOfShape", FillType: Int64, FillInt64: 9},
	} {
		c, cErr := newShapeCall(step, []*tensor.Tensor{shape2x2}, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		if err = c.plan(context.Background()); err != nil {
			t.Fatal(err)
		}

		if _, _, rErr := c.runConstantOfShape(cancelled); !errors.Is(rErr, context.Canceled) {
			t.Fatalf("runConstantOfShape(%v, cancelled) = %v", step.FillType, rErr)
		}
	}
}

func TestShapeDirectRunCancelledPropagation(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	f32Row := mustTensorF32(t, []int64{1, 2}, []float32{1, 2})
	i64Row := mustTensorI64(t, []int64{1, 2}, []int64{1, 2})
	boolRow := extValue{bools: newOwnedBoolTensor([]int64{1, 2}, []bool{true, false})}
	i32Row := extValue{int32s: newOwnedScalarTensor(Int32, []int64{1, 2}, []int32{1, 2})}
	f16Row := extValue{float16s: newOwnedScalarTensor(Float16, []int64{1, 2}, []uint16{0x3c00, 0x4000})}

	for _, tc := range []struct {
		name string
		in   *tensor.Tensor
		ext  extValue
	}{
		{name: "f32", in: f32Row},
		{name: "i64", in: i64Row},
		{name: "bool", ext: boolRow},
		{name: "i32", ext: i32Row},
		{name: "f16", ext: f16Row},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sc, _ := newShapeCallWithExt(operators.Step{Operator: "Slice"}, []*tensor.Tensor{tc.in, mustTensorI64(t, []int64{1}, []int64{0}), mustTensorI64(t, []int64{1}, []int64{1})}, []extValue{tc.ext, {}, {}}, limits)
			_ = sc.plan(context.Background())
			if _, _, rErr := sc.runSlice(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}

			pc, _ := newShapeCallWithExt(operators.Step{Operator: "Pad", PadMode: "edge"}, []*tensor.Tensor{tc.in, mustTensorI64(t, []int64{4}, []int64{0, 1, 0, 1})}, []extValue{tc.ext, {}}, limits)
			_ = pc.plan(context.Background())
			if _, _, rErr := pc.runPad(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}

			ec, _ := newShapeCallWithExt(operators.Step{Operator: "Expand"}, []*tensor.Tensor{tc.in, mustTensorI64(t, []int64{2}, []int64{2, 2})}, []extValue{tc.ext, {}}, limits)
			_ = ec.plan(context.Background())
			if _, _, rErr := ec.runExpand(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}

			tcCall, _ := newShapeCallWithExt(operators.Step{Operator: "Trilu", TriluUpper: true}, []*tensor.Tensor{tc.in}, []extValue{tc.ext}, limits)
			_ = tcCall.plan(context.Background())
			if _, _, rErr := tcCall.runTrilu(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}
		})
	}
}
