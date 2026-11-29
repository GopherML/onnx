package onnx

import (
	"context"
	"slices"

	"github.com/itsmontoya/neuralnetwork/tensor"
	"github.com/itsmontoya/onnx/internal/graph"
	"github.com/itsmontoya/onnx/internal/operators"
)

func newGraphOptimizer(ctx context.Context, plan *executionPlan) (out *graphOptimizer) {
	var o graphOptimizer
	o.ctx = ctx
	o.plan = plan
	o.constants = make([]*graph.Constant, len(plan.values))
	o.isOutput = make([]bool, len(plan.values))
	o.aliases = make([]int, len(plan.values))
	o.eliminated = make([]bool, len(plan.steps))
	o.foldedStep = make([]bool, len(plan.steps))
	o.origConsumers = make([]int, len(plan.values))
	for index := range o.aliases {
		o.aliases[index] = index
	}

	return &o
}

// graphOptimizer performs semantics-preserving, budget-bounded load-time graph
// optimizations (constant folding, no-op bypasses, and dead-node pruning) on an
// executionPlan before call preparation, lifetime analysis, and Metal upload.
type graphOptimizer struct {
	ctx           context.Context
	plan          *executionPlan
	constants     []*graph.Constant
	isOutput      []bool
	aliases       []int
	eliminated    []bool
	foldedStep    []bool
	origConsumers []int
}

func (o *graphOptimizer) optimize() (err error) {
	if err = o.ctx.Err(); err != nil {
		return err
	}

	if len(o.plan.steps) == 0 {
		return nil
	}

	if err = o.seed(); err != nil {
		return err
	}

	maxPasses := len(o.plan.steps) + 1
	for pass := 0; pass < maxPasses; pass++ {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		var changed bool
		if changed, err = o.runPass(); err != nil {
			return err
		}

		if !changed {
			break
		}
	}

	if err = o.fuseMatMulAdd(); err != nil {
		return err
	}

	if err = o.pruneDeadSteps(); err != nil {
		return err
	}

	return o.compact()
}

func (o *graphOptimizer) seed() (err error) {
	for _, index := range o.plan.outputIndices {
		o.isOutput[index] = true
	}

	for index, value := range o.plan.values {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if !value.Input && value.Producer < 0 && value.Default != nil {
			o.constants[index] = value.Default
		}
	}

	for _, step := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if step.Operator == "Constant" && step.Constant != nil && len(step.Outputs) == 1 && step.Outputs[0] >= 0 {
			o.constants[step.Outputs[0]] = step.Constant
		}

		for _, index := range step.Inputs {
			if index >= 0 {
				o.origConsumers[index]++
			}
		}
	}

	return nil
}

func (o *graphOptimizer) runPass() (changed bool, err error) {
	for pos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return false, err
		}

		if o.eliminated[pos] {
			continue
		}

		if o.rewriteInputs(pos) {
			changed = true
		}

		step := o.plan.steps[pos]
		switch step.Operator {
		case "Identity":
			if o.tryBypassIdentity(pos) {
				changed = true
			}
		case "Transpose":
			if o.tryBypassTranspose(pos) {
				changed = true
				continue
			}

			var folded bool
			if folded, err = o.tryFoldStep(pos); err != nil {
				return false, err
			}

			if folded {
				changed = true
			}
		case "Reshape":
			if o.tryBypassReshape(pos) {
				changed = true
				continue
			}

			var folded bool
			if folded, err = o.tryFoldStep(pos); err != nil {
				return false, err
			}

			if folded {
				changed = true
			}
		default:
			if !isFoldableOperator(step.Operator) {
				continue
			}

			var folded bool
			if folded, err = o.tryFoldStep(pos); err != nil {
				return false, err
			}

			if folded {
				changed = true
			}
		}
	}

	return changed, nil
}

func (o *graphOptimizer) resolveAlias(index int) (root int) {
	root = index
	for root >= 0 && o.aliases[root] != root {
		root = o.aliases[root]
	}

	return root
}

func (o *graphOptimizer) rewriteInputs(pos int) (changed bool) {
	inputs := o.plan.steps[pos].Inputs
	for slot, index := range inputs {
		if index < 0 {
			continue
		}

		resolved := o.resolveAlias(index)
		if resolved != index {
			inputs[slot] = resolved
			changed = true
		}
	}

	return changed
}

func (o *graphOptimizer) canBypassOutput(inIdx, outIdx int) (ok bool) {
	outVal := o.plan.values[outIdx]
	if len(outVal.Declarations) == 0 {
		return true
	}

	inInfo := o.plan.values[inIdx].Info
	if !inInfo.ShapeKnown || inInfo.DataType == Invalid {
		return false
	}

	inShape, concrete := concreteFixedShape(inInfo)
	if !concrete {
		return false
	}

	for _, decl := range outVal.Declarations {
		if !staticInfoSatisfied(decl, inInfo.DataType, inShape) {
			return false
		}
	}

	return true
}

func (o *graphOptimizer) tryBypassIdentity(pos int) (changed bool) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 1 || len(step.Outputs) != 1 || step.Inputs[0] < 0 || step.Outputs[0] < 0 {
		return false
	}

	inIdx, outIdx := step.Inputs[0], step.Outputs[0]
	if !o.canBypassOutput(inIdx, outIdx) {
		return false
	}

	root := o.resolveAlias(inIdx)
	if o.aliases[outIdx] != root {
		o.aliases[outIdx] = root
		changed = true
	}

	if o.constants[root] != nil && o.constants[outIdx] == nil {
		o.constants[outIdx] = o.constants[root]
		changed = true
	}

	if !o.isOutput[outIdx] {
		o.eliminated[pos] = true
		changed = true
	}

	return changed
}

func (o *graphOptimizer) tryBypassTranspose(pos int) (changed bool) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 1 || len(step.Outputs) != 1 || step.Inputs[0] < 0 || step.Outputs[0] < 0 {
		return false
	}

	inIdx, outIdx := step.Inputs[0], step.Outputs[0]
	inInfo := o.plan.values[inIdx].Info
	if !inInfo.ShapeKnown {
		return false
	}

	rank := len(inInfo.Dimensions)
	perm := step.Permutation
	if !step.PermutationSet {
		perm = operators.ReversePermutation(rank)
	}

	if operators.ValidatePermutation(perm, rank) != nil {
		return false
	}

	for axis, value := range perm {
		if value != int64(axis) {
			return false
		}
	}

	if !o.canBypassOutput(inIdx, outIdx) {
		return false
	}

	root := o.resolveAlias(inIdx)
	o.aliases[outIdx] = root
	if o.constants[root] != nil {
		o.constants[outIdx] = o.constants[root]
	}

	if !o.isOutput[outIdx] {
		o.eliminated[pos] = true
		return true
	}

	// Preserve graph output naming and independent output-copy contract via Identity.
	o.plan.steps[pos] = operators.Step{
		Index:         step.Index,
		Name:          step.Name,
		Domain:        step.Domain,
		Operator:      "Identity",
		Opset:         step.Opset,
		SchemaVersion: step.SchemaVersion,
		Inputs:        []int{root},
		Outputs:       []int{outIdx},
	}
	return true
}

func (o *graphOptimizer) tryBypassReshape(pos int) (changed bool) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 2 || len(step.Outputs) != 1 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || step.Outputs[0] < 0 {
		return false
	}

	inIdx, shapeIdx, outIdx := step.Inputs[0], step.Inputs[1], step.Outputs[0]
	inShape, concrete := concreteFixedShape(o.plan.values[inIdx].Info)
	if !concrete {
		return false
	}

	target := o.constants[shapeIdx]
	if target == nil || target.DataType() != Int64 || target.Rank() != 1 {
		return false
	}

	if target.Borrow().Len() > int64(o.plan.limits.MaxRank) || target.ByteSize() > o.plan.limits.MaxWorkspaceBytes {
		return false
	}

	var (
		targetVals []int64
		resolved   []int64
		err        error
	)

	if targetVals, err = target.Int64Values(); err != nil {
		return false
	}

	if resolved, err = operators.ResolveReshapeMode(inShape, targetVals, step.AllowZero); err != nil {
		return false
	}

	if !slices.Equal(inShape, resolved) {
		return false
	}

	if !o.canBypassOutput(inIdx, outIdx) {
		return false
	}

	root := o.resolveAlias(inIdx)
	o.aliases[outIdx] = root
	if o.constants[root] != nil {
		o.constants[outIdx] = o.constants[root]
	}

	if !o.isOutput[outIdx] {
		o.eliminated[pos] = true
		return true
	}

	o.plan.steps[pos] = operators.Step{
		Index:         step.Index,
		Name:          step.Name,
		Domain:        step.Domain,
		Operator:      "Identity",
		Opset:         step.Opset,
		SchemaVersion: step.SchemaVersion,
		Inputs:        []int{root},
		Outputs:       []int{outIdx},
	}
	return true
}

func (o *graphOptimizer) tryFoldStep(pos int) (folded bool, err error) {
	if err = o.ctx.Err(); err != nil {
		return false, err
	}

	step := o.plan.steps[pos]
	if len(step.Outputs) != 1 || step.Outputs[0] < 0 {
		return false, nil
	}

	if step.Operator == "Shape" {
		return o.tryFoldShape(pos)
	}

	inputs := make([]*tensor.Tensor, len(step.Inputs))
	for slot, index := range step.Inputs {
		if index < 0 {
			continue
		}

		if o.constants[index] == nil {
			return false, nil
		}

		inputs[slot] = o.constants[index].Borrow()
	}

	var outTensor *tensor.Tensor
	if operators.IsShapeOperator(step.Operator) {
		if outTensor, err = o.evalShapeStep(step, inputs); err != nil {
			return false, err
		}
	} else {
		if outTensor, err = o.evalNumericalStep(step, inputs); err != nil {
			return false, err
		}
	}

	if outTensor == nil {
		return false, nil
	}

	return o.installFoldedConstant(pos, outTensor), nil
}

func (o *graphOptimizer) tryFoldShape(pos int) (folded bool, err error) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 1 || step.Inputs[0] < 0 {
		return false, nil
	}

	var (
		inIdx    = step.Inputs[0]
		inShape  []int64
		concrete bool
	)

	if o.constants[inIdx] != nil {
		inShape = o.constants[inIdx].Borrow().Shape()
		concrete = true
	} else {
		inShape, concrete = concreteFixedShape(o.plan.values[inIdx].Info)
	}

	if !concrete {
		return false, nil
	}

	if len(inShape) > o.plan.limits.MaxRank {
		return false, nil
	}

	for _, dim := range inShape {
		if dim < 0 || dim > o.plan.limits.MaxDimension {
			return false, nil
		}
	}

	start, end := operators.ShapeRange(step, len(inShape))
	outShape := []int64{int64(end - start)}
	outValues := inShape[start:end]
	workspace := int64(len(inShape)) * 8
	var bytes int64
	if _, bytes, err = tensor.ValidateShape(outShape, Int64); err != nil {
		return false, nil
	}

	if !o.withinFoldBudget(bytes, workspace) {
		return false, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], Int64, outShape) {
		return false, nil
	}

	var outTensor *tensor.Tensor
	if outTensor, err = tensor.FromInt64(outShape, outValues); err != nil {
		return false, nil
	}

	if err = o.ctx.Err(); err != nil {
		return false, err
	}

	return o.installFoldedConstant(pos, outTensor), nil
}

func (o *graphOptimizer) evalShapeStep(step operators.Step, inputs []*tensor.Tensor) (out *tensor.Tensor, err error) {
	var call *shapeCall
	if call, err = newShapeCall(step, inputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if err = call.plan(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], call.dataType, call.shape) {
		return nil, nil
	}

	if out, err = call.run(o.ctx, nil); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	return out, nil
}

func (o *graphOptimizer) evalNumericalStep(step operators.Step, inputs []*tensor.Tensor) (out *tensor.Tensor, err error) {
	var call *numericalCall
	if call, err = newNumericalCall(step, inputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], Float32, call.shape) {
		return nil, nil
	}

	if out, err = call.run(o.ctx, nil); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	return out, nil
}

func (o *graphOptimizer) withinFoldBudget(bytes, workspace int64) (ok bool) {
	if bytes < 0 || workspace < 0 {
		return false
	}

	if bytes > o.plan.limits.MaxTensorBytes || workspace > o.plan.limits.MaxWorkspaceBytes {
		return false
	}

	available := o.plan.limits.MaxLoadBytes - o.plan.loadBytes
	if bytes > available {
		return false
	}

	return true
}

func (o *graphOptimizer) matchesStaticOutput(outIdx int, dataType DataType, shape []int64) (ok bool) {
	if len(shape) > o.plan.limits.MaxRank {
		return false
	}

	for _, dim := range shape {
		if dim < 0 || dim > o.plan.limits.MaxDimension {
			return false
		}
	}

	value := o.plan.values[outIdx]
	for _, decl := range value.Declarations {
		if !staticInfoSatisfied(decl, dataType, shape) {
			return false
		}
	}

	return staticInfoSatisfied(value.Info, dataType, shape)
}

func (o *graphOptimizer) installFoldedConstant(pos int, outTensor *tensor.Tensor) (installed bool) {
	step := o.plan.steps[pos]
	outIdx := step.Outputs[0]
	folded := graph.NewConstant(o.plan.values[outIdx].Name, outTensor)
	o.plan.steps[pos] = operators.Step{
		Index:         step.Index,
		Name:          step.Name,
		Domain:        step.Domain,
		Operator:      "Constant",
		Opset:         step.Opset,
		SchemaVersion: step.SchemaVersion,
		Outputs:       []int{outIdx},
		Constant:      folded,
	}
	o.constants[outIdx] = folded
	o.foldedStep[pos] = true
	o.plan.loadBytes += outTensor.ByteSize()
	o.refineConcreteInfo(outIdx, outTensor.DataType(), outTensor.Shape())
	return true
}

func (o *graphOptimizer) refineConcreteInfo(valueIdx int, dataType DataType, shape []int64) {
	info := o.plan.values[valueIdx].Info
	if info.ShapeKnown && info.DataType == dataType {
		if _, concrete := concreteFixedShape(info); concrete {
			return
		}
	}

	dims := make([]graph.Dimension, len(shape))
	for axis, size := range shape {
		dims[axis] = graph.Dimension{Kind: graph.FixedDimension, Value: size}
	}

	info.DataType = dataType
	info.ShapeKnown = true
	info.Dimensions = dims
	o.plan.values[valueIdx].Info = info
	o.plan.values[valueIdx].Deferred = false
}

func (o *graphOptimizer) fuseMatMulAdd() (err error) {
	consumers := make([]int, len(o.plan.values))
	matmulPosByOutput := make(map[int]int)
	for pos, step := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[pos] {
			continue
		}

		for _, index := range step.Inputs {
			if index >= 0 {
				consumers[index]++
			}
		}

		if step.Operator == "MatMul" && len(step.Inputs) == 2 && step.Inputs[0] >= 0 && step.Inputs[1] >= 0 && len(step.Outputs) == 1 && step.Outputs[0] >= 0 {
			matmulPosByOutput[step.Outputs[0]] = pos
		}
	}

	if len(matmulPosByOutput) == 0 {
		return nil
	}

	for addPos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[addPos] {
			continue
		}

		addStep := o.plan.steps[addPos]
		if addStep.Operator != "Add" || len(addStep.Inputs) != 2 || addStep.Inputs[0] < 0 || addStep.Inputs[1] < 0 || len(addStep.Outputs) != 1 || addStep.Outputs[0] < 0 {
			continue
		}

		if addStep.Inputs[0] == addStep.Inputs[1] {
			continue
		}

		if o.tryFuseMatMulAddSlot(addPos, addStep.Inputs[0], addStep.Inputs[1], consumers, matmulPosByOutput) {
			continue
		}

		o.tryFuseMatMulAddSlot(addPos, addStep.Inputs[1], addStep.Inputs[0], consumers, matmulPosByOutput)
	}

	return nil
}

func (o *graphOptimizer) tryFuseMatMulAddSlot(
	addPos int,
	prodIdx int,
	biasIdx int,
	consumers []int,
	matmulPosByOutput map[int]int,
) (fused bool) {
	mmPos, hasMM := matmulPosByOutput[prodIdx]
	if !hasMM || o.eliminated[mmPos] {
		return false
	}

	if o.isOutput[prodIdx] || consumers[prodIdx] != 1 || o.aliases[prodIdx] != prodIdx || o.plan.values[prodIdx].Input {
		return false
	}

	mmStep := o.plan.steps[mmPos]
	aIdx, bIdx := mmStep.Inputs[0], mmStep.Inputs[1]
	aInfo := o.plan.values[aIdx].Info
	bInfo := o.plan.values[bIdx].Info
	if !isStaticRank2Float32(aInfo) || !isStaticRank2Float32(bInfo) {
		return false
	}

	aK, bK := aInfo.Dimensions[1], bInfo.Dimensions[0]
	if aK.Kind == graph.FixedDimension && bK.Kind == graph.FixedDimension && aK.Value != bK.Value {
		return false
	}

	mDim, nDim := aInfo.Dimensions[0], bInfo.Dimensions[1]
	if !matMulDeclarationsSafe(o.plan.values[prodIdx].Declarations, mDim, nDim) {
		return false
	}

	cInfo := o.plan.values[biasIdx].Info
	if !isUnidirectionalBroadcast2D(cInfo, mDim, nDim) {
		return false
	}

	addStep := o.plan.steps[addPos]
	o.eliminated[mmPos] = true
	o.plan.steps[addPos] = operators.Step{
		Index:         addStep.Index,
		Name:          addStep.Name,
		Domain:        addStep.Domain,
		Operator:      "Gemm",
		Opset:         addStep.Opset,
		SchemaVersion: addStep.SchemaVersion,
		Inputs:        []int{aIdx, bIdx, biasIdx},
		Outputs:       addStep.Outputs,
		Gemm: tensor.GemmConfig{
			Alpha: 1,
			Beta:  1,
		},
	}
	return true
}

func isStaticRank2Float32(info graph.ValueInfo) (ok bool) {
	return info.DataType == Float32 && info.ShapeKnown && len(info.Dimensions) == 2
}

func isUnidirectionalBroadcast2D(cInfo graph.ValueInfo, mDim, nDim graph.Dimension) (ok bool) {
	if cInfo.DataType != Float32 || !cInfo.ShapeKnown {
		return false
	}

	switch len(cInfo.Dimensions) {
	case 0:
		return true
	case 1:
		return isFixedOneDim(cInfo.Dimensions[0]) || sameStaticDim(cInfo.Dimensions[0], nDim)
	case 2:
		rowOK := isFixedOneDim(cInfo.Dimensions[0]) || sameStaticDim(cInfo.Dimensions[0], mDim)
		colOK := isFixedOneDim(cInfo.Dimensions[1]) || sameStaticDim(cInfo.Dimensions[1], nDim)
		return rowOK && colOK
	default:
		return false
	}
}

func isFixedOneDim(dim graph.Dimension) (ok bool) {
	return dim.Kind == graph.FixedDimension && dim.Value == 1
}

func sameStaticDim(left, right graph.Dimension) (ok bool) {
	if left.Kind != right.Kind {
		return false
	}

	switch left.Kind {
	case graph.FixedDimension:
		return left.Value >= 0 && left.Value == right.Value
	case graph.SymbolicDimension:
		return left.Symbol != "" && left.Symbol == right.Symbol
	default:
		return false
	}
}

func matMulDeclarationsSafe(decls []graph.ValueInfo, mDim, nDim graph.Dimension) (ok bool) {
	for _, decl := range decls {
		if decl.DataType != Invalid && decl.DataType != Float32 {
			return false
		}

		if !decl.ShapeKnown {
			continue
		}

		if len(decl.Dimensions) != 2 {
			return false
		}

		if decl.Dimensions[0].Kind != graph.UnknownDimension && !sameStaticDim(decl.Dimensions[0], mDim) {
			return false
		}

		if decl.Dimensions[1].Kind != graph.UnknownDimension && !sameStaticDim(decl.Dimensions[1], nDim) {
			return false
		}
	}

	return true
}

func (o *graphOptimizer) pruneDeadSteps() (err error) {
	consumers := make([]int, len(o.plan.values))
	for {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		clear(consumers)
		for pos, step := range o.plan.steps {
			if o.eliminated[pos] {
				continue
			}

			for _, index := range step.Inputs {
				if index >= 0 {
					consumers[index]++
				}
			}
		}

		pruned := false
		for pos := len(o.plan.steps) - 1; pos >= 0; pos-- {
			if o.eliminated[pos] {
				continue
			}

			step := o.plan.steps[pos]
			if step.Operator != "Constant" {
				continue
			}

			if len(step.Outputs) != 1 || step.Outputs[0] < 0 {
				continue
			}

			outIdx := step.Outputs[0]
			if o.isOutput[outIdx] || consumers[outIdx] > 0 {
				continue
			}

			// Preserve original unused Constant steps if they had no consumers originally,
			// while pruning any Constant made dead by folding or bypass.
			if !o.foldedStep[pos] && o.origConsumers[outIdx] == 0 {
				continue
			}

			o.eliminated[pos] = true
			pruned = true
		}

		if !pruned {
			break
		}
	}

	// Update residentBytes for surviving folded constants and reclaimed dead
	// initializers that became unreferenced due to folding/bypass.
	for pos, step := range o.plan.steps {
		if o.eliminated[pos] {
			if !o.foldedStep[pos] && step.Operator == "Constant" && step.Constant != nil {
				o.plan.residentBytes -= step.Constant.ByteSize()
			}

			continue
		}

		if o.foldedStep[pos] && step.Constant != nil {
			o.plan.residentBytes += step.Constant.ByteSize()
		}
	}

	for index := range o.plan.values {
		val := &o.plan.values[index]
		if val.Input || val.Producer >= 0 || val.Default == nil {
			continue
		}

		if o.isOutput[index] || consumers[index] > 0 || o.origConsumers[index] == 0 {
			continue
		}

		o.plan.residentBytes -= val.Default.ByteSize()
		val.Default = nil
	}

	if o.plan.residentBytes < 0 {
		o.plan.residentBytes = 0
	}

	return nil
}

func (o *graphOptimizer) compact() (err error) {
	kept := 0
	for pos := range o.plan.steps {
		if !o.eliminated[pos] {
			kept++
		}
	}

	if kept == len(o.plan.steps) {
		return nil
	}

	steps := make([]operators.Step, 0, kept)
	for pos, step := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[pos] {
			for _, outIdx := range step.Outputs {
				if outIdx >= 0 {
					o.plan.values[outIdx].Producer = -1
				}
			}

			continue
		}

		newPos := len(steps)
		steps = append(steps, step)
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 {
				o.plan.values[outIdx].Producer = newPos
			}
		}
	}

	o.plan.steps = steps
	return nil
}

func isFoldableOperator(operator string) (ok bool) {
	switch operator {
	case "Add", "Sub", "Mul", "Div", "Pow",
		"Relu", "Sigmoid", "Tanh", "Softmax", "Gelu",
		"Clip", "LeakyRelu", "Erf", "Sqrt", "ReduceMean",
		"Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze",
		"Gather", "Concat", "MatMul", "Gemm", "Shape":
		return true
	}

	return false
}

func concreteFixedShape(info graph.ValueInfo) (shape []int64, ok bool) {
	if !info.ShapeKnown {
		return nil, false
	}

	shape = make([]int64, len(info.Dimensions))
	for axis, dimension := range info.Dimensions {
		if dimension.Kind != graph.FixedDimension || dimension.Value < 0 {
			return nil, false
		}

		shape[axis] = dimension.Value
	}

	return shape, true
}

func staticInfoSatisfied(info graph.ValueInfo, dataType DataType, shape []int64) (ok bool) {
	if info.DataType != Invalid && info.DataType != dataType {
		return false
	}

	if !info.ShapeKnown {
		return true
	}

	if len(info.Dimensions) != len(shape) {
		return false
	}

	for axis, dimension := range info.Dimensions {
		if dimension.Kind == graph.FixedDimension && dimension.Value != shape[axis] {
			return false
		}

		if dimension.Kind == graph.SymbolicDimension {
			return false
		}
	}

	return true
}
