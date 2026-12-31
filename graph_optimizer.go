package onnx

import (
	"context"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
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

	if err = o.fuseLayerNorm(); err != nil {
		return err
	}

	if err = o.fuseGelu(); err != nil {
		return err
	}

	if err = o.fuseSilu(); err != nil {
		return err
	}

	if err = o.fuseMatMulAdd(); err != nil {
		return err
	}

	if err = o.fusePadConv(); err != nil {
		return err
	}

	if err = o.fuseConsecutiveTransposesAndCasts(); err != nil {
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
		for _, capture := range step.ThenCaptures {
			if capture.ParentIndex >= 0 {
				o.origConsumers[capture.ParentIndex]++
			}
		}
		for _, capture := range step.ElseCaptures {
			if capture.ParentIndex >= 0 {
				o.origConsumers[capture.ParentIndex]++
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
				continue
			}

			if o.refineTransposePartialInfo(pos) {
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
				continue
			}

			if o.refineReshapePartialInfo(pos) {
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

	thenCaptures := o.plan.steps[pos].ThenCaptures
	for slot := range thenCaptures {
		index := thenCaptures[slot].ParentIndex
		if index < 0 {
			continue
		}

		resolved := o.resolveAlias(index)
		if resolved != index {
			thenCaptures[slot].ParentIndex = resolved
			changed = true
		}
	}

	elseCaptures := o.plan.steps[pos].ElseCaptures
	for slot := range elseCaptures {
		index := elseCaptures[slot].ParentIndex
		if index < 0 {
			continue
		}

		resolved := o.resolveAlias(index)
		if resolved != index {
			elseCaptures[slot].ParentIndex = resolved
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

	if step.Operator == "Gather" && len(step.Inputs) == 2 && step.Inputs[0] >= 0 && o.constants[step.Inputs[0]] == nil {
		return o.tryFoldPartialShapeGather(pos)
	}

	if step.Operator == "Slice" && len(step.Inputs) >= 3 && step.Inputs[0] >= 0 && o.constants[step.Inputs[0]] == nil {
		return o.tryFoldPartialShapeSlice(pos)
	}

	inputs := make([]*tensor.Tensor, len(step.Inputs))
	var extInputs []extValue
	for slot, index := range step.Inputs {
		if index < 0 {
			continue
		}

		constant := o.constants[index]
		if constant == nil {
			return false, nil
		}

		if isExtDataType(constant.DataType()) {
			if extInputs == nil {
				extInputs = make([]extValue, len(step.Inputs))
			}

			switch constant.DataType() {
			case Bool:
				var vals []bool
				if vals, err = constant.BoolValues(); err != nil {
					return false, nil
				}

				extInputs[slot].bools = newOwnedBoolTensor(constant.Shape(), vals)
			case Int32:
				var vals []int32
				if vals, err = constant.Int32Values(); err != nil {
					return false, nil
				}

				extInputs[slot].int32s = newOwnedScalarTensor(Int32, constant.Shape(), vals)
			case Float16:
				var vals []uint16
				if vals, err = constant.Float16Values(); err != nil {
					return false, nil
				}

				extInputs[slot].float16s = newOwnedScalarTensor(Float16, constant.Shape(), vals)
			case Int8:
				var vals []int8
				if vals, err = constant.Int8Values(); err != nil {
					return false, nil
				}

				extInputs[slot].int8s = newOwnedScalarTensor(Int8, constant.Shape(), vals)
			case Uint8:
				var vals []uint8
				if vals, err = constant.Uint8Values(); err != nil {
					return false, nil
				}

				extInputs[slot].uint8s = newOwnedScalarTensor(Uint8, constant.Shape(), vals)
			}

			continue
		}

		inputs[slot] = constant.Borrow()
	}

	var outConst *graph.Constant
	switch {
	case step.Operator == "Equal":
		outConst, err = o.evalEqualStep(step, inputs, extInputs)
	case isLogicOperator(step.Operator):
		outConst, err = o.evalLogicStep(step, inputs, extInputs)
	case step.Operator == "Where":
		outConst, err = o.evalWhereStep(step, inputs, extInputs)
	case step.Operator == "Resize":
		if extInputs != nil {
			return false, nil
		}

		outConst, err = o.evalResizeStep(step, inputs)
	case step.Operator == "QuantizeLinear" || step.Operator == "DequantizeLinear":
		outConst, err = o.evalQDQStep(step, inputs, extInputs)
	case step.Operator == "Tile":
		outConst, err = o.evalTileStep(step, inputs, extInputs)
	case step.Operator == "ArgMax":
		outConst, err = o.evalArgMaxStep(step, inputs, extInputs)
	case operators.IsShapeOperator(step.Operator):
		outConst, err = o.evalShapeStep(step, inputs, extInputs)
	default:
		outConst, err = o.evalNumericalStep(step, inputs, extInputs)
	}

	if err != nil {
		return false, err
	}

	if outConst == nil {
		return false, nil
	}

	return o.installFoldedConstant(pos, outConst), nil
}

func (o *graphOptimizer) tryFoldShape(pos int) (folded bool, err error) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 1 || step.Inputs[0] < 0 {
		return false, nil
	}

	var (
		inIdx     = step.Inputs[0]
		rank      int
		start     int
		end       int
		outValues []int64
	)

	if o.constants[inIdx] != nil {
		inShape := o.constants[inIdx].Shape()
		rank = len(inShape)
		if rank > o.plan.limits.MaxRank {
			return false, nil
		}

		start, end = operators.ShapeRange(step, rank)
		outValues = slices.Clone(inShape[start:end])
		for _, dim := range outValues {
			if dim < 0 || dim > o.plan.limits.MaxDimension {
				return false, nil
			}
		}
	} else {
		inInfo := o.plan.values[inIdx].Info
		if !inInfo.ShapeKnown || len(inInfo.Dimensions) > o.plan.limits.MaxRank {
			return false, nil
		}

		rank = len(inInfo.Dimensions)
		start, end = operators.ShapeRange(step, rank)
		outValues = make([]int64, end-start)
		for offset := start; offset < end; offset++ {
			dim := inInfo.Dimensions[offset]
			if dim.Kind != graph.FixedDimension || dim.Value < 0 || dim.Value > o.plan.limits.MaxDimension {
				return false, nil
			}

			outValues[offset-start] = dim.Value
		}
	}

	outShape := []int64{int64(len(outValues))}
	workspace := int64(rank) * 8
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

	foldedConst := graph.NewConstant(o.plan.values[step.Outputs[0]].Name, outTensor)
	return o.installFoldedConstant(pos, foldedConst), nil
}

func (o *graphOptimizer) partialShapeDims(valueIdx int) (dims []graph.Dimension, ok bool) {
	if valueIdx < 0 || valueIdx >= len(o.plan.values) {
		return nil, false
	}

	prodPos := o.plan.values[valueIdx].Producer
	if prodPos < 0 || prodPos >= len(o.plan.steps) || o.eliminated[prodPos] {
		return nil, false
	}

	shapeStep := o.plan.steps[prodPos]
	if shapeStep.Operator != "Shape" || len(shapeStep.Inputs) != 1 || shapeStep.Inputs[0] < 0 {
		return nil, false
	}

	srcIdx := o.resolveAlias(shapeStep.Inputs[0])
	if o.constants[srcIdx] != nil {
		srcShape := o.constants[srcIdx].Shape()
		if len(srcShape) > o.plan.limits.MaxRank {
			return nil, false
		}

		start, end := operators.ShapeRange(shapeStep, len(srcShape))
		dims = make([]graph.Dimension, end-start)
		for offset := start; offset < end; offset++ {
			dims[offset-start] = graph.Dimension{Kind: graph.FixedDimension, Value: srcShape[offset]}
		}

		return dims, true
	}

	srcInfo := o.plan.values[srcIdx].Info
	if !srcInfo.ShapeKnown || len(srcInfo.Dimensions) > o.plan.limits.MaxRank {
		return nil, false
	}

	start, end := operators.ShapeRange(shapeStep, len(srcInfo.Dimensions))
	return srcInfo.Dimensions[start:end], true
}

func (o *graphOptimizer) partialInt64Elements(valueIdx int, depth int) (elems []graph.Dimension, ok bool) {
	if depth > 16 || valueIdx < 0 || valueIdx >= len(o.plan.values) {
		return nil, false
	}

	valueIdx = o.resolveAlias(valueIdx)
	if constant := o.constants[valueIdx]; constant != nil {
		if constant.DataType() != Int64 || constant.Rank() != 1 || constant.Len() > int64(o.plan.limits.MaxRank) {
			return nil, false
		}

		vals, err := constant.Int64Values()
		if err != nil {
			return nil, false
		}

		elems = make([]graph.Dimension, len(vals))
		for index, val := range vals {
			elems[index] = graph.Dimension{Kind: graph.FixedDimension, Value: val}
		}

		return elems, true
	}

	prodPos := o.plan.values[valueIdx].Producer
	if prodPos < 0 || prodPos >= len(o.plan.steps) || o.eliminated[prodPos] {
		return nil, false
	}

	prodStep := o.plan.steps[prodPos]
	switch prodStep.Operator {
	case "Shape":
		return o.partialShapeDims(valueIdx)
	case "Concat":
		if prodStep.Axis != 0 && prodStep.Axis != -1 {
			return nil, false
		}

		for _, inIdx := range prodStep.Inputs {
			if inIdx < 0 {
				return nil, false
			}

			inIdx = o.resolveAlias(inIdx)
			if sub, subOK := o.partialInt64Elements(inIdx, depth+1); subOK {
				elems = append(elems, sub...)
			} else {
				info := o.plan.values[inIdx].Info
				if info.DataType != Int64 || !info.ShapeKnown || len(info.Dimensions) != 1 || info.Dimensions[0].Kind != graph.FixedDimension {
					return nil, false
				}

				segLen := info.Dimensions[0].Value
				if segLen < 0 || segLen > int64(o.plan.limits.MaxRank) || int64(len(elems))+segLen > int64(o.plan.limits.MaxRank) {
					return nil, false
				}

				elems = append(elems, make([]graph.Dimension, int(segLen))...)
			}

			if len(elems) > o.plan.limits.MaxRank {
				return nil, false
			}
		}

		return elems, true
	default:
		return nil, false
	}
}

func (o *graphOptimizer) dimConsistentWithDecls(valueIdx, rank, axis int, candidate graph.Dimension) (ok bool) {
	for _, decl := range o.plan.values[valueIdx].Declarations {
		if !decl.ShapeKnown || len(decl.Dimensions) != rank {
			continue
		}

		dim := decl.Dimensions[axis]
		if dim.Kind == graph.UnknownDimension {
			continue
		}

		if !sameStaticDim(dim, candidate) {
			return false
		}
	}

	return true
}

func (o *graphOptimizer) refineReshapePartialInfo(pos int) (changed bool) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) != 1 || step.Outputs[0] < 0 {
		return false
	}

	elems, ok := o.partialInt64Elements(step.Inputs[1], 0)
	if !ok || len(elems) > o.plan.limits.MaxRank {
		return false
	}

	outIdx := step.Outputs[0]
	outInfo := o.plan.values[outIdx].Info
	if !outInfo.ShapeKnown || len(outInfo.Dimensions) != len(elems) {
		return false
	}

	inInfo := o.plan.values[step.Inputs[0]].Info
	dims := slices.Clone(outInfo.Dimensions)
	for axis, elem := range elems {
		if dims[axis].Kind != graph.UnknownDimension || elem.Kind != graph.FixedDimension {
			continue
		}

		var candidate graph.Dimension
		if elem.Value > 0 {
			candidate = graph.Dimension{Kind: graph.FixedDimension, Value: elem.Value}
		} else if elem.Value == 0 {
			if step.AllowZero {
				candidate = graph.Dimension{Kind: graph.FixedDimension, Value: 0}
			} else if inInfo.ShapeKnown && axis < len(inInfo.Dimensions) {
				candidate = inInfo.Dimensions[axis]
			}
		}

		if candidate.Kind != graph.UnknownDimension && o.dimConsistentWithDecls(outIdx, len(elems), axis, candidate) {
			dims[axis] = candidate
			changed = true
		}
	}

	if changed {
		outInfo.Dimensions = dims
		o.plan.values[outIdx].Info = outInfo
	}

	return changed
}

func (o *graphOptimizer) refineTransposePartialInfo(pos int) (changed bool) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 1 || step.Inputs[0] < 0 || len(step.Outputs) != 1 || step.Outputs[0] < 0 {
		return false
	}

	inInfo := o.plan.values[step.Inputs[0]].Info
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

	outIdx := step.Outputs[0]
	outInfo := o.plan.values[outIdx].Info
	if !outInfo.ShapeKnown || len(outInfo.Dimensions) != rank {
		return false
	}

	dims := slices.Clone(outInfo.Dimensions)
	for axis, src := range perm {
		candidate := inInfo.Dimensions[src]
		if dims[axis].Kind == graph.UnknownDimension && candidate.Kind != graph.UnknownDimension && o.dimConsistentWithDecls(outIdx, rank, axis, candidate) {
			dims[axis] = candidate
			changed = true
		}
	}

	if changed {
		outInfo.Dimensions = dims
		o.plan.values[outIdx].Info = outInfo
	}

	return changed
}

func (o *graphOptimizer) tryFoldPartialShapeGather(pos int) (folded bool, err error) {
	step := o.plan.steps[pos]
	if len(step.Inputs) != 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 {
		return false, nil
	}

	dims, ok := o.partialShapeDims(step.Inputs[0])
	if !ok {
		return false, nil
	}

	indicesConst := o.constants[step.Inputs[1]]
	if indicesConst == nil || indicesConst.DataType() != Int64 || indicesConst.Rank() > o.plan.limits.MaxRank {
		return false, nil
	}

	if _, err = tensor.NormalizeAxis(step.Axis, 1); err != nil {
		return false, nil
	}

	var rawIndices []int64
	if rawIndices, err = indicesConst.Int64Values(); err != nil {
		return false, nil
	}

	dimCount := int64(len(dims))
	outValues := make([]int64, len(rawIndices))
	for index, rawIdx := range rawIndices {
		if index%1024 == 0 {
			if err = o.ctx.Err(); err != nil {
				return false, err
			}
		}

		idx := rawIdx
		if idx < 0 {
			idx += dimCount
		}

		if idx < 0 || idx >= dimCount {
			return false, nil
		}

		dim := dims[idx]
		if dim.Kind != graph.FixedDimension || dim.Value < 0 || dim.Value > o.plan.limits.MaxDimension {
			return false, nil
		}

		outValues[index] = dim.Value
	}

	outShape := slices.Clone(indicesConst.Shape())
	var bytes int64
	if _, bytes, err = tensor.ValidateShape(outShape, Int64); err != nil {
		return false, nil
	}

	workspace := indicesConst.ByteSize()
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

	foldedConst := graph.NewConstant(o.plan.values[step.Outputs[0]].Name, outTensor)
	return o.installFoldedConstant(pos, foldedConst), nil
}

func (o *graphOptimizer) tryFoldPartialShapeSlice(pos int) (folded bool, err error) {
	step := o.plan.steps[pos]
	if len(step.Inputs) < 3 || len(step.Inputs) > 5 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || step.Inputs[2] < 0 {
		return false, nil
	}

	dims, ok := o.partialShapeDims(step.Inputs[0])
	if !ok {
		return false, nil
	}

	var (
		startsConst = o.constants[step.Inputs[1]]
		endsConst   = o.constants[step.Inputs[2]]
		axesConst   *graph.Constant
		stepsConst  *graph.Constant
	)

	if startsConst == nil || endsConst == nil ||
		startsConst.DataType() != Int64 || startsConst.Rank() != 1 ||
		endsConst.DataType() != Int64 || endsConst.Rank() != 1 {
		return false, nil
	}

	k := startsConst.Len()
	if endsConst.Len() != k || k > 1 {
		return false, nil
	}

	workspace := startsConst.ByteSize() + endsConst.ByteSize()
	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		axesConst = o.constants[step.Inputs[3]]
		if axesConst == nil || axesConst.DataType() != Int64 || axesConst.Rank() != 1 || axesConst.Len() != k {
			return false, nil
		}

		workspace += axesConst.ByteSize()
	}

	if len(step.Inputs) > 4 && step.Inputs[4] >= 0 {
		stepsConst = o.constants[step.Inputs[4]]
		if stepsConst == nil || stepsConst.DataType() != Int64 || stepsConst.Rank() != 1 || stepsConst.Len() != k {
			return false, nil
		}

		workspace += stepsConst.ByteSize()
	}

	var outValues []int64
	if k == 0 {
		outValues = make([]int64, len(dims))
		for index, dim := range dims {
			if dim.Kind != graph.FixedDimension || dim.Value < 0 || dim.Value > o.plan.limits.MaxDimension {
				return false, nil
			}

			outValues[index] = dim.Value
		}
	} else {
		var (
			startsVals []int64
			endsVals   []int64
			axesVals   []int64
			stepsVals  []int64
		)

		if startsVals, err = startsConst.Int64Values(); err != nil {
			return false, nil
		}

		if endsVals, err = endsConst.Int64Values(); err != nil {
			return false, nil
		}

		if axesConst != nil {
			if axesVals, err = axesConst.Int64Values(); err != nil {
				return false, nil
			}

			if _, err = operators.NormalizeAxes(axesVals, 1); err != nil {
				return false, nil
			}
		}

		stepVal := int64(1)
		if stepsConst != nil {
			if stepsVals, err = stepsConst.Int64Values(); err != nil {
				return false, nil
			}

			stepVal = stepsVals[0]
			if stepVal == 0 {
				return false, nil
			}
		}

		outDim, clampedStart := operators.ResolveSliceAxis(int64(len(dims)), startsVals[0], endsVals[0], stepVal)
		outValues = make([]int64, outDim)
		for index := int64(0); index < outDim; index++ {
			dim := dims[clampedStart+index*stepVal]
			if dim.Kind != graph.FixedDimension || dim.Value < 0 || dim.Value > o.plan.limits.MaxDimension {
				return false, nil
			}

			outValues[index] = dim.Value
		}
	}

	outShape := []int64{int64(len(outValues))}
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

	foldedConst := graph.NewConstant(o.plan.values[step.Outputs[0]].Name, outTensor)
	return o.installFoldedConstant(pos, foldedConst), nil
}

func (o *graphOptimizer) evalShapeStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *shapeCall
	if call, err = newShapeCallWithExt(step, inputs, extInputs, o.plan.limits); err != nil {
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

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.runValue(o.ctx, nil); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	name := o.plan.values[step.Outputs[0]].Name
	if !outExt.isZero() {
		return outExt.toConstant(name), nil
	}

	return graph.NewConstant(name, outNumeric), nil
}

func (o *graphOptimizer) evalEqualStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *equalCall
	if call, err = newEqualCall(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], Bool, call.shape) {
		return nil, nil
	}

	var outBool *boolTensor
	if outBool, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	return graph.NewBoolConstant(o.plan.values[step.Outputs[0]].Name, outBool.shape, outBool.values), nil
}

func (o *graphOptimizer) evalLogicStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *logicCall
	if call, err = newLogicCall(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], Bool, call.shape) {
		return nil, nil
	}

	var outBool *boolTensor
	if outBool, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	return graph.NewBoolConstant(o.plan.values[step.Outputs[0]].Name, outBool.shape, outBool.values), nil
}

func (o *graphOptimizer) evalWhereStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *whereCall
	if call, err = newWhereCall(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], call.dataType, call.shape) {
		return nil, nil
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	name := o.plan.values[step.Outputs[0]].Name
	if !outExt.isZero() {
		return outExt.toConstant(name), nil
	}

	return graph.NewConstant(name, outNumeric), nil
}

func (o *graphOptimizer) evalResizeStep(step operators.Step, inputs []*tensor.Tensor) (out *graph.Constant, err error) {
	var call *resizeCall
	if call, err = newResizeCall(step, inputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], Float32, call.shape) {
		return nil, nil
	}

	var outTensor *tensor.Tensor
	if outTensor, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	return graph.NewConstant(o.plan.values[step.Outputs[0]].Name, outTensor), nil
}

func (o *graphOptimizer) evalQDQStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *qdqCall
	if call, err = newQDQCall(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], call.dataType, call.shape) {
		return nil, nil
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	name := o.plan.values[step.Outputs[0]].Name
	if !outExt.isZero() {
		return outExt.toConstant(name), nil
	}

	return graph.NewConstant(name, outNumeric), nil
}

func (o *graphOptimizer) evalTileStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *tileCall
	if call, err = newTileCall(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], call.dataType, call.shape) {
		return nil, nil
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	name := o.plan.values[step.Outputs[0]].Name
	if !outExt.isZero() {
		return outExt.toConstant(name), nil
	}

	return graph.NewConstant(name, outNumeric), nil
}

func (o *graphOptimizer) evalArgMaxStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *argMaxCall
	if call, err = newArgMaxCall(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], Int64, call.shape) {
		return nil, nil
	}

	var outTensor *tensor.Tensor
	if outTensor, err = call.run(o.ctx); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	return graph.NewConstant(o.plan.values[step.Outputs[0]].Name, outTensor), nil
}

func (o *graphOptimizer) evalNumericalStep(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue) (out *graph.Constant, err error) {
	var call *numericalCall
	if call, err = newNumericalCallWithExt(step, inputs, extInputs, o.plan.limits); err != nil {
		return nil, nil
	}

	if !o.withinFoldBudget(call.bytes, call.workspace) {
		return nil, nil
	}

	if !o.matchesStaticOutput(step.Outputs[0], call.dataType, call.shape) {
		return nil, nil
	}

	var (
		outTensor *tensor.Tensor
		outExt    extValue
	)

	if outTensor, outExt, err = call.runValue(o.ctx, nil); err != nil {
		if o.ctx.Err() != nil {
			return nil, o.ctx.Err()
		}

		return nil, nil
	}

	name := o.plan.values[step.Outputs[0]].Name
	if !outExt.isZero() {
		return outExt.toConstant(name), nil
	}

	return graph.NewConstant(name, outTensor), nil
}

func (o *graphOptimizer) withinFoldBudget(bytes, workspace int64) (ok bool) {
	if bytes < 0 || workspace < 0 {
		return false
	}

	if bytes > o.plan.limits.MaxTensorBytes || workspace > o.plan.limits.MaxWorkspaceBytes {
		return false
	}

	available := o.plan.limits.MaxLoadBytes - o.plan.loadBytes
	return bytes <= available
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

func (o *graphOptimizer) installFoldedConstant(pos int, folded *graph.Constant) (installed bool) {
	step := o.plan.steps[pos]
	outIdx := step.Outputs[0]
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
	o.plan.loadBytes += folded.ByteSize()
	o.refineConcreteInfo(outIdx, folded.DataType(), folded.Shape())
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

const fusionConstTolerance = 1e-5

func (o *graphOptimizer) buildStepGraphIndex() (consumers, producerPos, singleConsumerPos []int, err error) {
	consumers = make([]int, len(o.plan.values))
	producerPos = make([]int, len(o.plan.values))
	singleConsumerPos = make([]int, len(o.plan.values))
	for index := range producerPos {
		producerPos[index] = -1
		singleConsumerPos[index] = -1
	}

	for pos, step := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return nil, nil, nil, err
		}

		if o.eliminated[pos] {
			continue
		}

		for _, index := range step.Inputs {
			if index >= 0 {
				consumers[index]++
				if consumers[index] == 1 {
					singleConsumerPos[index] = pos
				} else {
					singleConsumerPos[index] = -1
				}
			}
		}

		for _, capture := range step.ThenCaptures {
			index := capture.ParentIndex
			if index >= 0 {
				consumers[index]++
				if consumers[index] == 1 {
					singleConsumerPos[index] = pos
				} else {
					singleConsumerPos[index] = -1
				}
			}
		}

		for _, capture := range step.ElseCaptures {
			index := capture.ParentIndex
			if index >= 0 {
				consumers[index]++
				if consumers[index] == 1 {
					singleConsumerPos[index] = pos
				} else {
					singleConsumerPos[index] = -1
				}
			}
		}

		for _, outIdx := range step.Outputs {
			if outIdx >= 0 {
				producerPos[outIdx] = pos
			}
		}
	}

	return consumers, producerPos, singleConsumerPos, nil
}

func (o *graphOptimizer) scalarFloat32(valueIdx int) (val float32, ok bool) {
	if valueIdx < 0 || valueIdx >= len(o.constants) {
		return 0, false
	}

	constant := o.constants[valueIdx]
	if constant == nil || constant.DataType() != Float32 {
		return 0, false
	}

	shape := constant.Borrow().Shape()
	if len(shape) > 1 || (len(shape) == 1 && shape[0] != 1) {
		return 0, false
	}

	var (
		values []float32
		err    error
	)

	if values, err = constant.Float32Values(); err != nil || len(values) != 1 {
		return 0, false
	}

	if math.IsNaN(float64(values[0])) {
		return 0, false
	}

	return values[0], true
}

func (o *graphOptimizer) isScalarClose(valueIdx int, target float64) (ok bool) {
	val, valid := o.scalarFloat32(valueIdx)
	if !valid {
		return false
	}

	return math.Abs(float64(val)-target) <= fusionConstTolerance
}

func (o *graphOptimizer) canEliminateIntermediate(valueIdx, expectedConsumers int, consumers, producerPos []int) (pos int, ok bool) {
	if valueIdx < 0 || valueIdx >= len(o.plan.values) {
		return -1, false
	}

	if o.isOutput[valueIdx] || o.plan.values[valueIdx].Input || o.aliases[valueIdx] != valueIdx {
		return -1, false
	}

	if consumers[valueIdx] != expectedConsumers {
		return -1, false
	}

	pos = producerPos[valueIdx]
	if pos < 0 || o.eliminated[pos] {
		return -1, false
	}

	return pos, true
}

func (o *graphOptimizer) intermediateDeclarationsSafe(valueIdx int, expectedType DataType, expectedInfo graph.ValueInfo) (ok bool) {
	for _, decl := range o.plan.values[valueIdx].Declarations {
		if decl.DataType != Invalid && decl.DataType != expectedType {
			return false
		}

		if !decl.ShapeKnown {
			continue
		}

		if !expectedInfo.ShapeKnown || len(decl.Dimensions) != len(expectedInfo.Dimensions) {
			return false
		}

		for axis, dim := range decl.Dimensions {
			if dim.Kind != graph.UnknownDimension && !sameStaticDim(dim, expectedInfo.Dimensions[axis]) {
				return false
			}
		}
	}

	return true
}

func (o *graphOptimizer) fuseGelu() (err error) {
	var (
		consumers   []int
		producerPos []int
	)

	if consumers, producerPos, _, err = o.buildStepGraphIndex(); err != nil {
		return err
	}

	for finalPos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[finalPos] {
			continue
		}

		finalStep := o.plan.steps[finalPos]
		if finalStep.Operator != "Mul" || len(finalStep.Inputs) != 2 || finalStep.Inputs[0] < 0 || finalStep.Inputs[1] < 0 || len(finalStep.Outputs) != 1 || finalStep.Outputs[0] < 0 {
			continue
		}

		if finalStep.Inputs[0] == finalStep.Inputs[1] {
			continue
		}

		o.tryFuseGelu(finalPos, consumers, producerPos)
	}

	return nil
}

func (o *graphOptimizer) tryFuseGelu(finalPos int, consumers, producerPos []int) (fused bool) {
	finalStep := o.plan.steps[finalPos]
	aIdx, bIdx := finalStep.Inputs[0], finalStep.Inputs[1]

	// Pattern A: Mul(Mul(x, Add(Erf(Div(x, sqrt2)), 1)), 0.5) (commutative).
	if o.isScalarClose(aIdx, 0.5) && o.matchGeluMulWithHalf(finalPos, bIdx, consumers, producerPos) {
		return true
	}

	if o.isScalarClose(bIdx, 0.5) && o.matchGeluMulWithHalf(finalPos, aIdx, consumers, producerPos) {
		return true
	}

	// Pattern B: Mul(Mul(x, 0.5), Add(Erf(Div(x, sqrt2)), 1)) (commutative).
	if o.matchGeluAddAndHalfX(finalPos, aIdx, bIdx, consumers, producerPos) {
		return true
	}

	if o.matchGeluAddAndHalfX(finalPos, bIdx, aIdx, consumers, producerPos) {
		return true
	}

	// Pattern C: Mul(x, Mul(Add(Erf(Div(x, sqrt2)), 1), 0.5)) (commutative).
	if o.matchGeluXAndHalfAdd(finalPos, aIdx, bIdx, consumers, producerPos) {
		return true
	}

	return o.matchGeluXAndHalfAdd(finalPos, bIdx, aIdx, consumers, producerPos)
}

func (o *graphOptimizer) matchGeluMulWithHalf(finalPos, mulIdx int, consumers, producerPos []int) (fused bool) {
	mulPos, ok := o.canEliminateIntermediate(mulIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	mulStep := o.plan.steps[mulPos]
	if mulStep.Operator != "Mul" || len(mulStep.Inputs) != 2 || mulStep.Inputs[0] < 0 || mulStep.Inputs[1] < 0 || mulStep.Inputs[0] == mulStep.Inputs[1] {
		return false
	}

	if o.finishGeluFusion(finalPos, mulPos, mulIdx, mulStep.Inputs[0], mulStep.Inputs[1], consumers, producerPos) {
		return true
	}

	return o.finishGeluFusion(finalPos, mulPos, mulIdx, mulStep.Inputs[1], mulStep.Inputs[0], consumers, producerPos)
}

func (o *graphOptimizer) matchGeluAddAndHalfX(finalPos, addIdx, halfXIdx int, consumers, producerPos []int) (fused bool) {
	halfXPos, ok := o.canEliminateIntermediate(halfXIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	halfXStep := o.plan.steps[halfXPos]
	if halfXStep.Operator != "Mul" || len(halfXStep.Inputs) != 2 || halfXStep.Inputs[0] < 0 || halfXStep.Inputs[1] < 0 {
		return false
	}

	var xIdx int
	switch {
	case o.isScalarClose(halfXStep.Inputs[0], 0.5):
		xIdx = halfXStep.Inputs[1]
	case o.isScalarClose(halfXStep.Inputs[1], 0.5):
		xIdx = halfXStep.Inputs[0]
	default:
		return false
	}

	return o.finishGeluFusion(finalPos, halfXPos, halfXIdx, xIdx, addIdx, consumers, producerPos)
}

func (o *graphOptimizer) matchGeluXAndHalfAdd(finalPos, xIdx, halfAddIdx int, consumers, producerPos []int) (fused bool) {
	halfAddPos, ok := o.canEliminateIntermediate(halfAddIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	halfAddStep := o.plan.steps[halfAddPos]
	if halfAddStep.Operator != "Mul" || len(halfAddStep.Inputs) != 2 || halfAddStep.Inputs[0] < 0 || halfAddStep.Inputs[1] < 0 {
		return false
	}

	var addIdx int
	switch {
	case o.isScalarClose(halfAddStep.Inputs[0], 0.5):
		addIdx = halfAddStep.Inputs[1]
	case o.isScalarClose(halfAddStep.Inputs[1], 0.5):
		addIdx = halfAddStep.Inputs[0]
	default:
		return false
	}

	return o.finishGeluFusion(finalPos, halfAddPos, halfAddIdx, xIdx, addIdx, consumers, producerPos)
}

func (o *graphOptimizer) finishGeluFusion(
	finalPos int,
	midMulPos int,
	midMulIdx int,
	xIdx int,
	addIdx int,
	consumers []int,
	producerPos []int,
) (fused bool) {
	if xIdx < 0 || xIdx >= len(o.plan.values) || o.plan.values[xIdx].Info.DataType != Float32 {
		return false
	}

	addPos, ok := o.canEliminateIntermediate(addIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	addStep := o.plan.steps[addPos]
	if addStep.Operator != "Add" || len(addStep.Inputs) != 2 || addStep.Inputs[0] < 0 || addStep.Inputs[1] < 0 {
		return false
	}

	var erfIdx int
	switch {
	case o.isScalarClose(addStep.Inputs[0], 1.0):
		erfIdx = addStep.Inputs[1]
	case o.isScalarClose(addStep.Inputs[1], 1.0):
		erfIdx = addStep.Inputs[0]
	default:
		return false
	}

	erfPos, ok := o.canEliminateIntermediate(erfIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	erfStep := o.plan.steps[erfPos]
	if erfStep.Operator == "Tanh" && len(erfStep.Inputs) == 1 && erfStep.Inputs[0] >= 0 {
		return o.finishGeluTanhFusion(finalPos, midMulPos, midMulIdx, addPos, addIdx, erfPos, erfIdx, xIdx, erfStep.Inputs[0], consumers, producerPos)
	}
	if erfStep.Operator != "Erf" || len(erfStep.Inputs) != 1 || erfStep.Inputs[0] < 0 {
		return false
	}

	divIdx := erfStep.Inputs[0]
	divPos, ok := o.canEliminateIntermediate(divIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	divStep := o.plan.steps[divPos]
	scaledOK := false
	switch divStep.Operator {
	case "Div":
		scaledOK = len(divStep.Inputs) == 2 && divStep.Inputs[0] == xIdx && o.isScalarClose(divStep.Inputs[1], math.Sqrt2)
	case "Mul":
		const invSqrt2 = 1.0 / math.Sqrt2
		scaledOK = len(divStep.Inputs) == 2 &&
			((divStep.Inputs[0] == xIdx && o.isScalarClose(divStep.Inputs[1], invSqrt2)) ||
				(divStep.Inputs[1] == xIdx && o.isScalarClose(divStep.Inputs[0], invSqrt2)))
	}
	if !scaledOK {
		return false
	}

	xInfo := o.plan.values[xIdx].Info
	if !o.intermediateDeclarationsSafe(divIdx, Float32, xInfo) ||
		!o.intermediateDeclarationsSafe(erfIdx, Float32, xInfo) ||
		!o.intermediateDeclarationsSafe(addIdx, Float32, xInfo) ||
		!o.intermediateDeclarationsSafe(midMulIdx, Float32, xInfo) {
		return false
	}

	finalStep := o.plan.steps[finalPos]
	o.eliminated[divPos] = true
	o.eliminated[erfPos] = true
	o.eliminated[addPos] = true
	o.eliminated[midMulPos] = true
	o.plan.steps[finalPos] = operators.Step{
		Index:         finalStep.Index,
		Name:          finalStep.Name,
		Domain:        finalStep.Domain,
		Operator:      "Gelu",
		Opset:         finalStep.Opset,
		SchemaVersion: finalStep.SchemaVersion,
		Inputs:        []int{xIdx},
		Outputs:       finalStep.Outputs,
		Approximate:   "none",
	}
	return true
}

// finishGeluTanhFusion matches Tanh-approximated GELU:
// 0.5 * x * (1 + Tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// supporting both Pow(x, 3) and Mul(Mul(x, x), x) cubic forms.
func (o *graphOptimizer) finishGeluTanhFusion(
	finalPos, midMulPos, midMulIdx, addPos, addIdx, tanhPos, tanhIdx, xIdx, innerIdx int,
	consumers, producerPos []int,
) bool {
	const (
		sqrt2OverPi = 0.7978845608028654
		cubicCoeff  = 0.044715
	)
	scalePos, ok := o.canEliminateIntermediate(innerIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}
	scaleStep := o.plan.steps[scalePos]
	if scaleStep.Operator != "Mul" || len(scaleStep.Inputs) != 2 {
		return false
	}
	var sumIdx int
	switch {
	case o.isScalarClose(scaleStep.Inputs[0], sqrt2OverPi):
		sumIdx = scaleStep.Inputs[1]
	case o.isScalarClose(scaleStep.Inputs[1], sqrt2OverPi):
		sumIdx = scaleStep.Inputs[0]
	default:
		return false
	}

	sumPos, ok := o.canEliminateIntermediate(sumIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}
	sumStep := o.plan.steps[sumPos]
	if sumStep.Operator != "Add" || len(sumStep.Inputs) != 2 {
		return false
	}
	var termIdx int
	switch {
	case sumStep.Inputs[0] == xIdx:
		termIdx = sumStep.Inputs[1]
	case sumStep.Inputs[1] == xIdx:
		termIdx = sumStep.Inputs[0]
	default:
		return false
	}

	termPos, ok := o.canEliminateIntermediate(termIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}
	termStep := o.plan.steps[termPos]
	if termStep.Operator != "Mul" || len(termStep.Inputs) != 2 {
		return false
	}
	var cubeIdx int
	switch {
	case o.isScalarClose(termStep.Inputs[0], cubicCoeff):
		cubeIdx = termStep.Inputs[1]
	case o.isScalarClose(termStep.Inputs[1], cubicCoeff):
		cubeIdx = termStep.Inputs[0]
	default:
		return false
	}

	cubePos, ok := o.canEliminateIntermediate(cubeIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}
	cubeStep := o.plan.steps[cubePos]
	extraPos := -1
	extraIdx := -1
	switch cubeStep.Operator {
	case "Pow":
		if len(cubeStep.Inputs) != 2 || cubeStep.Inputs[0] != xIdx || !o.isScalarClose(cubeStep.Inputs[1], 3.0) {
			return false
		}
	case "Mul":
		if len(cubeStep.Inputs) != 2 {
			return false
		}
		var sqIdx int
		switch {
		case cubeStep.Inputs[0] == xIdx:
			sqIdx = cubeStep.Inputs[1]
		case cubeStep.Inputs[1] == xIdx:
			sqIdx = cubeStep.Inputs[0]
		default:
			return false
		}
		sqPos, sqOK := o.canEliminateIntermediate(sqIdx, 1, consumers, producerPos)
		if !sqOK {
			return false
		}
		sqStep := o.plan.steps[sqPos]
		if sqStep.Operator != "Mul" || len(sqStep.Inputs) != 2 || sqStep.Inputs[0] != xIdx || sqStep.Inputs[1] != xIdx {
			return false
		}
		extraPos = sqPos
		extraIdx = sqIdx
	default:
		return false
	}

	xInfo := o.plan.values[xIdx].Info
	for _, vIdx := range []int{midMulIdx, addIdx, tanhIdx, innerIdx, sumIdx, termIdx, cubeIdx} {
		if !o.intermediateDeclarationsSafe(vIdx, Float32, xInfo) {
			return false
		}
	}
	if extraIdx >= 0 && !o.intermediateDeclarationsSafe(extraIdx, Float32, xInfo) {
		return false
	}

	finalStep := o.plan.steps[finalPos]
	o.eliminated[cubePos] = true
	if extraPos >= 0 {
		o.eliminated[extraPos] = true
	}
	o.eliminated[termPos] = true
	o.eliminated[sumPos] = true
	o.eliminated[scalePos] = true
	o.eliminated[tanhPos] = true
	o.eliminated[addPos] = true
	o.eliminated[midMulPos] = true
	o.plan.steps[finalPos] = operators.Step{
		Index:         finalStep.Index,
		Name:          finalStep.Name,
		Domain:        finalStep.Domain,
		Operator:      "Gelu",
		Opset:         finalStep.Opset,
		SchemaVersion: finalStep.SchemaVersion,
		Inputs:        []int{xIdx},
		Outputs:       finalStep.Outputs,
		Approximate:   "tanh",
	}
	return true
}

// fuseConsecutiveTransposesAndCasts eliminates redundant Cast ops, composes
// consecutive Transpose->Transpose pairs (canceling identity pairs), and
// collapses the 4-op DINOv2 window-unpartition pattern
// Reshape([a,b,c,d,e]) -> Transpose([0,2,1,3,4]) -> Reshape([1,a*c,b*d,e]) -> Transpose([0,3,1,2])
// into a single 5D Transpose([4,0,2,1,3]) -> Reshape([1,e,a*c,b*d]).
func (o *graphOptimizer) fuseConsecutiveTransposesAndCasts() error {
	consumers, producerPos, singleConsumerPos, err := o.buildStepGraphIndex()
	if err != nil {
		return err
	}

	// 1. Collapse consecutive Cast(x, to=T1) -> Cast(y, to=T2) when T1 == x.DataType (redundant first Cast).
	for pos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}
		if o.eliminated[pos] {
			continue
		}
		step := o.plan.steps[pos]
		if step.Operator == "Cast" && len(step.Inputs) == 1 && len(step.Outputs) == 1 && step.Inputs[0] >= 0 && step.Outputs[0] >= 0 {
			midIdx := step.Inputs[0]
			prevPos, ok := o.canEliminateIntermediate(midIdx, 1, consumers, producerPos)
			if !ok {
				continue
			}
			prev := o.plan.steps[prevPos]
			if prev.Operator == "Cast" && len(prev.Inputs) == 1 && prev.Inputs[0] >= 0 {
				srcIdx := prev.Inputs[0]
				if srcInfo := o.plan.values[srcIdx].Info; srcInfo.DataType != Invalid && srcInfo.DataType == prev.CastTo {
					o.eliminated[prevPos] = true
					o.plan.steps[pos].Inputs = []int{srcIdx}
				}
			}
		}
	}

	// 2. Compose consecutive single-consumer Transpose -> Transpose.
	for pos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}
		if o.eliminated[pos] {
			continue
		}
		o.rewriteInputs(pos)
		step := o.plan.steps[pos]
		if step.Operator != "Transpose" || len(step.Inputs) != 1 || len(step.Outputs) != 1 || step.Inputs[0] < 0 || step.Outputs[0] < 0 {
			continue
		}
		midIdx, outIdx := step.Inputs[0], step.Outputs[0]
		prevPos, ok := o.canEliminateIntermediate(midIdx, 1, consumers, producerPos)
		if !ok {
			continue
		}
		prevStep := o.plan.steps[prevPos]
		if prevStep.Operator != "Transpose" || len(prevStep.Inputs) != 1 || prevStep.Inputs[0] < 0 {
			continue
		}
		srcIdx := prevStep.Inputs[0]
		srcInfo := o.plan.values[srcIdx].Info
		if !srcInfo.ShapeKnown {
			continue
		}
		rank := len(srcInfo.Dimensions)
		p1 := prevStep.Permutation
		if !prevStep.PermutationSet {
			p1 = operators.ReversePermutation(rank)
		}
		p2 := step.Permutation
		if !step.PermutationSet {
			p2 = operators.ReversePermutation(rank)
		}
		if operators.ValidatePermutation(p1, rank) != nil || operators.ValidatePermutation(p2, rank) != nil {
			continue
		}
		// Preserve trailing last-2-axis swap Transpose feeding a MatMul right operand
		// so CPU/GPU Transpose+MatMul & SDPA K-transpose-skip fusion can absorb it at zero cost.
		if rank >= 2 && p2[rank-2] == int64(rank-1) && p2[rank-1] == int64(rank-2) && consumers[outIdx] == 1 {
			isPureLast2Swap := true
			for a := 0; a < rank-2; a++ {
				if p2[a] != int64(a) {
					isPureLast2Swap = false
					break
				}
			}
			if isPureLast2Swap {
				if cPos := singleConsumerPos[outIdx]; cPos >= 0 && !o.eliminated[cPos] {
					cStep := o.plan.steps[cPos]
					if cStep.Operator == "MatMul" && len(cStep.Inputs) == 2 && cStep.Inputs[1] == outIdx {
						continue
					}
				}
			}
		}
		composed := make([]int64, rank)
		isIdentity := true
		for i := range rank {
			composed[i] = p1[p2[i]]
			if composed[i] != int64(i) {
				isIdentity = false
			}
		}
		if isIdentity && o.canBypassOutput(srcIdx, outIdx) {
			o.eliminated[prevPos] = true
			root := o.resolveAlias(srcIdx)
			o.aliases[outIdx] = root
			if !o.isOutput[outIdx] {
				o.eliminated[pos] = true
			} else {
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
			}
			continue
		}
		o.eliminated[prevPos] = true
		o.plan.steps[pos].Inputs = []int{srcIdx}
		o.plan.steps[pos].Permutation = composed
		o.plan.steps[pos].PermutationSet = true
	}

	// 3. Collapse DINOv2 window unpartition:
	// t1: Transpose(x [a,b,c,d,e], [0,2,1,3,4]) -> [a,c,b,d,e]
	// r1: Reshape(t1, [1, a*c, b*d, e])
	// t2: Transpose(r1, [0,3,1,2]) -> [1, e, a*c, b*d]
	// ==> t1': Transpose(x, [4,0,2,1,3]) -> [e,a,c,b,d]
	// ==> r1': Reshape(t1', [1, e, a*c, b*d]) (eliminates t2!)
	for t1Pos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}
		if o.eliminated[t1Pos] {
			continue
		}
		o.rewriteInputs(t1Pos)
		t1 := o.plan.steps[t1Pos]
		if t1.Operator != "Transpose" || !t1.PermutationSet || !slices.Equal(t1.Permutation, []int64{0, 2, 1, 3, 4}) ||
			len(t1.Inputs) != 1 || len(t1.Outputs) != 1 || t1.Inputs[0] < 0 || t1.Outputs[0] < 0 {
			continue
		}
		xIdx := t1.Inputs[0]
		xShape, xConcrete := concreteFixedShape(o.plan.values[xIdx].Info)
		if !xConcrete || len(xShape) != 5 {
			continue
		}
		a, b, c, d, e := xShape[0], xShape[1], xShape[2], xShape[3], xShape[4]
		t1Out := t1.Outputs[0]
		if o.isOutput[t1Out] || consumers[t1Out] != 1 || o.aliases[t1Out] != t1Out {
			continue
		}
		r1Pos := singleConsumerPos[t1Out]
		if r1Pos < 0 || o.eliminated[r1Pos] {
			continue
		}
		r1 := o.plan.steps[r1Pos]
		if r1.Operator != "Reshape" || len(r1.Inputs) != 2 || r1.Inputs[0] != t1Out || r1.Inputs[1] < 0 || len(r1.Outputs) != 1 || r1.Outputs[0] < 0 {
			continue
		}
		r1Out := r1.Outputs[0]
		r1Shape, r1Concrete := concreteFixedShape(o.plan.values[r1Out].Info)
		if !r1Concrete || len(r1Shape) != 4 || r1Shape[0] != 1 || r1Shape[1] != a*c || r1Shape[2] != b*d || r1Shape[3] != e {
			continue
		}
		if o.isOutput[r1Out] || consumers[r1Out] != 1 || o.aliases[r1Out] != r1Out {
			continue
		}
		t2Pos := singleConsumerPos[r1Out]
		if t2Pos < 0 || o.eliminated[t2Pos] {
			continue
		}
		t2 := o.plan.steps[t2Pos]
		if t2.Operator != "Transpose" || !t2.PermutationSet || !slices.Equal(t2.Permutation, []int64{0, 3, 1, 2}) ||
			len(t2.Inputs) != 1 || t2.Inputs[0] != r1Out || len(t2.Outputs) != 1 || t2.Outputs[0] < 0 {
			continue
		}
		if len(o.plan.values[t1Out].Declarations) > 0 || len(o.plan.values[r1Out].Declarations) > 0 {
			continue
		}
		shapeT, shapeErr := tensor.FromInt64([]int64{4}, []int64{1, e, a * c, b * d})
		if shapeErr != nil {
			continue
		}
		shapeConst := graph.NewConstant(t2.Name+"_fused_unpart_shape", shapeT)
		// Append a new constant value slot for the fused reshape target.
		newShapeValIdx := len(o.plan.values)
		o.plan.values = append(o.plan.values, operators.Value{
			Name:     t2.Name + "_fused_unpart_shape",
			Producer: -1,
			Default:  shapeConst,
			Info: graph.ValueInfo{
				DataType:   Int64,
				ShapeKnown: true,
				Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 4}},
			},
		})
		o.constants = append(o.constants, shapeConst)
		o.isOutput = append(o.isOutput, false)
		o.aliases = append(o.aliases, newShapeValIdx)
		o.origConsumers = append(o.origConsumers, 1)

		// Rewrite t1 to Transpose([4,0,2,1,3]), update t1Out info, eliminate r1, rewrite t2 to Reshape(t1Out, [1,e,a*c,b*d]).
		o.plan.steps[t1Pos].Permutation = []int64{4, 0, 2, 1, 3}
		o.plan.values[t1Out].Info = graph.ValueInfo{
			DataType:   o.plan.values[xIdx].Info.DataType,
			ShapeKnown: true,
			Dimensions: []graph.Dimension{
				{Kind: graph.FixedDimension, Value: e},
				{Kind: graph.FixedDimension, Value: a},
				{Kind: graph.FixedDimension, Value: c},
				{Kind: graph.FixedDimension, Value: b},
				{Kind: graph.FixedDimension, Value: d},
			},
		}
		o.eliminated[r1Pos] = true
		o.plan.steps[t2Pos] = operators.Step{
			Index:         t2.Index,
			Name:          t2.Name,
			Domain:        t2.Domain,
			Operator:      "Reshape",
			Opset:         r1.Opset,
			SchemaVersion: r1.SchemaVersion,
			Inputs:        []int{t1Out, newShapeValIdx},
			Outputs:       t2.Outputs,
		}
	}

	// Final rewrite of inputs in case any aliases were created above.
	for pos := range o.plan.steps {
		if !o.eliminated[pos] {
			o.rewriteInputs(pos)
		}
	}
	return nil
}

func (o *graphOptimizer) fuseLayerNorm() (err error) {
	var (
		consumers         []int
		producerPos       []int
		singleConsumerPos []int
	)

	if consumers, producerPos, singleConsumerPos, err = o.buildStepGraphIndex(); err != nil {
		return err
	}

	for scalePos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[scalePos] {
			continue
		}

		scaleStep := o.plan.steps[scalePos]
		if scaleStep.Operator != "Mul" || len(scaleStep.Inputs) != 2 || scaleStep.Inputs[0] < 0 || scaleStep.Inputs[1] < 0 || len(scaleStep.Outputs) != 1 || scaleStep.Outputs[0] < 0 {
			continue
		}

		if scaleStep.Inputs[0] == scaleStep.Inputs[1] {
			continue
		}

		if o.tryFuseLayerNormSlot(scalePos, scaleStep.Inputs[0], scaleStep.Inputs[1], consumers, producerPos, singleConsumerPos) {
			continue
		}

		o.tryFuseLayerNormSlot(scalePos, scaleStep.Inputs[1], scaleStep.Inputs[0], consumers, producerPos, singleConsumerPos)
	}

	return nil
}

type layerNormTail struct {
	scalePos       int
	anchorPos      int
	anchorStep     operators.Step
	inputs         []int
	eliminateScale bool
}

func (o *graphOptimizer) resolveLayerNormTail(
	scalePos int,
	xIdx int,
	scaleIdx int,
	widthDim graph.Dimension,
	xInfo graph.ValueInfo,
	coreValues [7]int,
	consumers []int,
	singleConsumerPos []int,
) (tail layerNormTail, ok bool) {
	if !o.isLayerNormParam(scaleIdx, widthDim) || slices.Contains(coreValues[:], scaleIdx) {
		return tail, false
	}

	scaleStep := o.plan.steps[scalePos]
	scaledIdx := scaleStep.Outputs[0]
	tail = layerNormTail{
		scalePos:   scalePos,
		anchorPos:  scalePos,
		anchorStep: scaleStep,
		inputs:     []int{xIdx, scaleIdx},
	}

	if !o.isOutput[scaledIdx] && !o.plan.values[scaledIdx].Input && o.aliases[scaledIdx] == scaledIdx && consumers[scaledIdx] == 1 && o.intermediateDeclarationsSafe(scaledIdx, Float32, xInfo) {
		addPos := singleConsumerPos[scaledIdx]
		if addPos >= 0 && !o.eliminated[addPos] {
			addStep := o.plan.steps[addPos]
			if addStep.Operator == "Add" && len(addStep.Inputs) == 2 && len(addStep.Outputs) == 1 && addStep.Outputs[0] >= 0 && addStep.Inputs[0] != addStep.Inputs[1] {
				biasIdx := addStep.Inputs[0]
				if biasIdx == scaledIdx {
					biasIdx = addStep.Inputs[1]
				}

				if o.isLayerNormParam(biasIdx, widthDim) && !slices.Contains(coreValues[:], biasIdx) {
					tail.anchorPos = addPos
					tail.anchorStep = addStep
					tail.inputs = append(tail.inputs, biasIdx)
					tail.eliminateScale = true
				}
			}
		}
	}

	return tail, true
}

func (o *graphOptimizer) tryFuseLayerNormSlot(
	scalePos int,
	normIdx int,
	scaleIdx int,
	consumers []int,
	producerPos []int,
	singleConsumerPos []int,
) (fused bool) {
	if normIdx < 0 || normIdx >= len(o.plan.values) || consumers[normIdx] < 1 {
		return false
	}

	normPos, ok := o.canEliminateIntermediate(normIdx, consumers[normIdx], consumers, producerPos)
	if !ok {
		return false
	}

	normStep := o.plan.steps[normPos]
	if normStep.Operator != "Div" || len(normStep.Inputs) != 2 || normStep.Inputs[0] < 0 || normStep.Inputs[1] < 0 {
		return false
	}

	diffIdx, stdIdx := normStep.Inputs[0], normStep.Inputs[1]
	stdPos, ok := o.canEliminateIntermediate(stdIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	stdStep := o.plan.steps[stdPos]
	if stdStep.Operator != "Sqrt" || len(stdStep.Inputs) != 1 || stdStep.Inputs[0] < 0 {
		return false
	}

	varEpsIdx := stdStep.Inputs[0]
	varEpsPos, ok := o.canEliminateIntermediate(varEpsIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	varEpsStep := o.plan.steps[varEpsPos]
	if varEpsStep.Operator != "Add" || len(varEpsStep.Inputs) != 2 || varEpsStep.Inputs[0] < 0 || varEpsStep.Inputs[1] < 0 {
		return false
	}

	varIdx, varPos, eps, foundVar := o.matchLayerNormVarEps(varEpsStep, consumers, producerPos)
	if !foundVar {
		return false
	}

	varStep := o.plan.steps[varPos]
	if len(varStep.Inputs) < 1 || varStep.Inputs[0] < 0 {
		return false
	}

	sqIdx := varStep.Inputs[0]
	sqPos, ok := o.canEliminateIntermediate(sqIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	sqStep := o.plan.steps[sqPos]
	var expectedDiffConsumers int
	switch sqStep.Operator {
	case "Pow":
		if len(sqStep.Inputs) != 2 || sqStep.Inputs[0] != diffIdx || !o.isScalarClose(sqStep.Inputs[1], 2.0) {
			return false
		}

		expectedDiffConsumers = 2
	case "Mul":
		if len(sqStep.Inputs) != 2 || sqStep.Inputs[0] != diffIdx || sqStep.Inputs[1] != diffIdx {
			return false
		}

		expectedDiffConsumers = 3
	default:
		return false
	}

	diffPos, ok := o.canEliminateIntermediate(diffIdx, expectedDiffConsumers, consumers, producerPos)
	if !ok {
		return false
	}

	diffStep := o.plan.steps[diffPos]
	if diffStep.Operator != "Sub" || len(diffStep.Inputs) != 2 || diffStep.Inputs[0] < 0 || diffStep.Inputs[1] < 0 {
		return false
	}

	xIdx, meanIdx := diffStep.Inputs[0], diffStep.Inputs[1]
	meanPos, ok := o.canEliminateIntermediate(meanIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	meanStep := o.plan.steps[meanPos]
	if meanStep.Operator != "ReduceMean" || len(meanStep.Inputs) < 1 || meanStep.Inputs[0] != xIdx {
		return false
	}

	if xIdx < 0 || xIdx >= len(o.plan.values) {
		return false
	}

	xInfo := o.plan.values[xIdx].Info
	if xInfo.DataType != Float32 || !xInfo.ShapeKnown || len(xInfo.Dimensions) < 1 {
		return false
	}

	rank := len(xInfo.Dimensions)
	if !o.isLastAxisReduceMean(meanStep, rank) || !o.isLastAxisReduceMean(varStep, rank) {
		return false
	}

	widthDim := xInfo.Dimensions[rank-1]
	coreValues := [7]int{meanIdx, diffIdx, sqIdx, varIdx, varEpsIdx, stdIdx, normIdx}

	reducedInfo := xInfo
	reducedInfo.Dimensions = slices.Clone(xInfo.Dimensions)
	reducedInfo.Dimensions[rank-1] = graph.Dimension{Kind: graph.FixedDimension, Value: 1}
	if !o.intermediateDeclarationsSafe(meanIdx, Float32, reducedInfo) ||
		!o.intermediateDeclarationsSafe(varIdx, Float32, reducedInfo) ||
		!o.intermediateDeclarationsSafe(varEpsIdx, Float32, reducedInfo) ||
		!o.intermediateDeclarationsSafe(stdIdx, Float32, reducedInfo) ||
		!o.intermediateDeclarationsSafe(diffIdx, Float32, xInfo) ||
		!o.intermediateDeclarationsSafe(sqIdx, Float32, xInfo) ||
		!o.intermediateDeclarationsSafe(normIdx, Float32, xInfo) {
		return false
	}

	var tails []layerNormTail
	if consumers[normIdx] == 1 {
		tail, valid := o.resolveLayerNormTail(scalePos, xIdx, scaleIdx, widthDim, xInfo, coreValues, consumers, singleConsumerPos)
		if !valid {
			return false
		}

		tails = []layerNormTail{tail}
	} else {
		tails = make([]layerNormTail, 0, consumers[normIdx])
		usedAnchors := make(map[int]struct{}, consumers[normIdx])
		for cPos := normPos + 1; cPos < len(o.plan.steps); cPos++ {
			if o.eliminated[cPos] {
				continue
			}

			cStep := o.plan.steps[cPos]
			usesNorm := false
			for _, inIdx := range cStep.Inputs {
				if inIdx == normIdx {
					usesNorm = true
					break
				}
			}

			if !usesNorm {
				continue
			}

			if cStep.Operator != "Mul" || len(cStep.Inputs) != 2 || cStep.Inputs[0] < 0 || cStep.Inputs[1] < 0 ||
				cStep.Inputs[0] == cStep.Inputs[1] || len(cStep.Outputs) != 1 || cStep.Outputs[0] < 0 {
				return false
			}

			cScaleIdx := cStep.Inputs[0]
			if cScaleIdx == normIdx {
				cScaleIdx = cStep.Inputs[1]
			}

			tail, valid := o.resolveLayerNormTail(cPos, xIdx, cScaleIdx, widthDim, xInfo, coreValues, consumers, singleConsumerPos)
			if !valid {
				return false
			}

			if _, dup := usedAnchors[tail.anchorPos]; dup {
				return false
			}

			usedAnchors[tail.anchorPos] = struct{}{}
			tails = append(tails, tail)
		}

		if len(tails) != consumers[normIdx] {
			return false
		}
	}

	o.eliminated[meanPos] = true
	o.eliminated[diffPos] = true
	o.eliminated[sqPos] = true
	o.eliminated[varPos] = true
	o.eliminated[varEpsPos] = true
	o.eliminated[stdPos] = true
	o.eliminated[normPos] = true

	for _, tail := range tails {
		if tail.eliminateScale {
			o.eliminated[tail.scalePos] = true
		}

		o.plan.steps[tail.anchorPos] = operators.Step{
			Index:         tail.anchorStep.Index,
			Name:          tail.anchorStep.Name,
			Domain:        tail.anchorStep.Domain,
			Operator:      "LayerNormalization",
			Opset:         tail.anchorStep.Opset,
			SchemaVersion: 17,
			Inputs:        tail.inputs,
			Outputs:       tail.anchorStep.Outputs,
			Axis:          -1,
			Epsilon:       eps,
		}
	}

	return true
}

func (o *graphOptimizer) matchLayerNormVarEps(varEpsStep operators.Step, consumers, producerPos []int) (varIdx, varPos int, eps float32, ok bool) {
	aIdx, bIdx := varEpsStep.Inputs[0], varEpsStep.Inputs[1]
	if val, valid := o.scalarFloat32(bIdx); valid && val > 0 && !math.IsInf(float64(val), 0) {
		if pos, canElim := o.canEliminateIntermediate(aIdx, 1, consumers, producerPos); canElim && o.plan.steps[pos].Operator == "ReduceMean" {
			return aIdx, pos, val, true
		}
	}

	if val, valid := o.scalarFloat32(aIdx); valid && val > 0 && !math.IsInf(float64(val), 0) {
		if pos, canElim := o.canEliminateIntermediate(bIdx, 1, consumers, producerPos); canElim && o.plan.steps[pos].Operator == "ReduceMean" {
			return bIdx, pos, val, true
		}
	}

	return -1, -1, 0, false
}

func (o *graphOptimizer) isLastAxisReduceMean(step operators.Step, rank int) (ok bool) {
	if step.Operator != "ReduceMean" || !step.KeepDims || rank < 1 {
		return false
	}

	var axes []int64
	if step.SchemaVersion == 18 {
		if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
			axesConst := o.constants[step.Inputs[1]]
			if axesConst == nil || axesConst.DataType() != Int64 || axesConst.Rank() != 1 {
				return false
			}

			var err error
			if axes, err = axesConst.Int64Values(); err != nil {
				return false
			}
		} else if rank == 1 && !step.NoopWithEmptyAxes {
			return true
		}
	} else {
		axes = step.Axes
	}

	return len(axes) == 1 && (axes[0] == -1 || axes[0] == int64(rank-1))
}

func (o *graphOptimizer) isLayerNormParam(valueIdx int, widthDim graph.Dimension) (ok bool) {
	if valueIdx < 0 || valueIdx >= len(o.plan.values) {
		return false
	}

	info := o.plan.values[valueIdx].Info
	if info.DataType != Float32 || !info.ShapeKnown || len(info.Dimensions) != 1 {
		return false
	}

	return sameStaticDim(info.Dimensions[0], widthDim)
}

func (o *graphOptimizer) fuseSilu() (err error) {
	consumers := make([]int, len(o.plan.values))
	sigmoidPosByOutput := make(map[int]int)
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

		if step.Operator == "Sigmoid" && len(step.Inputs) == 1 && step.Inputs[0] >= 0 && len(step.Outputs) == 1 && step.Outputs[0] >= 0 {
			sigmoidPosByOutput[step.Outputs[0]] = pos
		}
	}

	if len(sigmoidPosByOutput) == 0 {
		return nil
	}

	for mulPos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[mulPos] {
			continue
		}

		mulStep := o.plan.steps[mulPos]
		if mulStep.Operator != "Mul" || len(mulStep.Inputs) != 2 || mulStep.Inputs[0] < 0 || mulStep.Inputs[1] < 0 || len(mulStep.Outputs) != 1 || mulStep.Outputs[0] < 0 {
			continue
		}

		if mulStep.Inputs[0] == mulStep.Inputs[1] {
			continue
		}

		if o.tryFuseSiluSlot(mulPos, mulStep.Inputs[0], mulStep.Inputs[1], consumers, sigmoidPosByOutput) {
			continue
		}

		o.tryFuseSiluSlot(mulPos, mulStep.Inputs[1], mulStep.Inputs[0], consumers, sigmoidPosByOutput)
	}

	return nil
}

func (o *graphOptimizer) tryFuseSiluSlot(
	mulPos int,
	sigIdx int,
	xIdx int,
	consumers []int,
	sigmoidPosByOutput map[int]int,
) (fused bool) {
	sigPos, hasSig := sigmoidPosByOutput[sigIdx]
	if !hasSig || o.eliminated[sigPos] {
		return false
	}

	if o.isOutput[sigIdx] || consumers[sigIdx] != 1 || o.aliases[sigIdx] != sigIdx || o.plan.values[sigIdx].Input {
		return false
	}

	sigStep := o.plan.steps[sigPos]
	if sigStep.Inputs[0] != xIdx {
		return false
	}

	if o.plan.values[xIdx].Info.DataType != Float32 {
		return false
	}

	mulStep := o.plan.steps[mulPos]
	o.eliminated[sigPos] = true
	o.plan.steps[mulPos] = operators.Step{
		Index:         mulStep.Index,
		Name:          mulStep.Name,
		Domain:        mulStep.Domain,
		Operator:      "Silu",
		Opset:         mulStep.Opset,
		SchemaVersion: mulStep.SchemaVersion,
		Inputs:        []int{xIdx},
		Outputs:       mulStep.Outputs,
	}
	return true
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

func (o *graphOptimizer) fusePadConv() (err error) {
	var (
		consumers   []int
		producerPos []int
	)

	if consumers, producerPos, _, err = o.buildStepGraphIndex(); err != nil {
		return err
	}

	for convPos := range o.plan.steps {
		if err = o.ctx.Err(); err != nil {
			return err
		}

		if o.eliminated[convPos] {
			continue
		}

		for o.tryFusePadConv(convPos, consumers, producerPos) {
		}
	}

	return nil
}

func (o *graphOptimizer) tryFusePadConv(convPos int, consumers, producerPos []int) (fused bool) {
	convStep := o.plan.steps[convPos]
	if convStep.Operator != "Conv" || len(convStep.Inputs) < 2 || convStep.Inputs[0] < 0 || convStep.Inputs[1] < 0 || len(convStep.Outputs) != 1 || convStep.Outputs[0] < 0 {
		return false
	}

	if convStep.CNN.AutoPad != "" && convStep.CNN.AutoPad != "NOTSET" {
		return false
	}

	wIdx := convStep.Inputs[1]
	if wIdx >= len(o.plan.values) {
		return false
	}

	wInfo := o.plan.values[wIdx].Info
	if !wInfo.ShapeKnown || len(wInfo.Dimensions) != 4 {
		return false
	}

	paddedIdx := convStep.Inputs[0]
	padPos, ok := o.canEliminateIntermediate(paddedIdx, 1, consumers, producerPos)
	if !ok {
		return false
	}

	padStep := o.plan.steps[padPos]
	if padStep.Operator != "Pad" || len(padStep.Inputs) < 2 || padStep.Inputs[0] < 0 || padStep.Inputs[1] < 0 || len(padStep.Outputs) != 1 || padStep.Outputs[0] != paddedIdx {
		return false
	}

	if padStep.PadMode != "" && padStep.PadMode != "constant" {
		return false
	}

	if len(padStep.Inputs) > 2 && padStep.Inputs[2] >= 0 && !o.isScalarZeroFloat32(padStep.Inputs[2]) {
		return false
	}

	dataIdx := padStep.Inputs[0]
	if dataIdx >= len(o.plan.values) {
		return false
	}

	dataInfo := o.plan.values[dataIdx].Info
	if dataInfo.DataType != Float32 || !dataInfo.ShapeKnown || len(dataInfo.Dimensions) != 4 {
		return false
	}

	begins, ends, ok := o.resolveConstPad4D(padStep)
	if !ok {
		return false
	}

	if begins[0] != 0 || ends[0] != 0 || begins[1] != 0 || ends[1] != 0 {
		return false
	}

	h0, w0, h1, w1 := begins[2], begins[3], ends[2], ends[3]
	if h0 < 0 || w0 < 0 || h1 < 0 || w1 < 0 {
		return false
	}

	paddedInfo, ok := padOutputInfo4D(dataInfo, begins, ends)
	if !ok || !o.intermediateDeclarationsSafe(paddedIdx, Float32, paddedInfo) {
		return false
	}

	newPads, ok := addConvPadsChecked(convStep.CNN.Conv.Pads, [4]int64{h0, w0, h1, w1})
	if !ok {
		return false
	}

	o.eliminated[padPos] = true
	o.plan.steps[convPos].Inputs[0] = dataIdx
	o.plan.steps[convPos].CNN.Conv.Pads = newPads
	o.plan.steps[convPos].CNN.Pool.Pads = newPads
	return true
}

func (o *graphOptimizer) isScalarZeroFloat32(valueIdx int) (ok bool) {
	if valueIdx < 0 || valueIdx >= len(o.constants) {
		return false
	}

	constant := o.constants[valueIdx]
	if constant == nil || constant.DataType() != Float32 || constant.Rank() != 0 {
		return false
	}

	var (
		values []float32
		err    error
	)

	if values, err = constant.Float32Values(); err != nil || len(values) != 1 {
		return false
	}

	return values[0] == 0 && !math.Signbit(float64(values[0]))
}

func (o *graphOptimizer) resolveConstPad4D(padStep operators.Step) (begins, ends []int64, ok bool) {
	padsIdx := padStep.Inputs[1]
	if padsIdx < 0 || padsIdx >= len(o.constants) {
		return nil, nil, false
	}

	padsConst := o.constants[padsIdx]
	if padsConst == nil || padsConst.DataType() != Int64 || padsConst.Rank() != 1 {
		return nil, nil, false
	}

	var (
		padVals  []int64
		axisVals []int64
		err      error
	)

	if padVals, err = padsConst.Int64Values(); err != nil {
		return nil, nil, false
	}

	hasAxes := len(padStep.Inputs) > 3 && padStep.Inputs[3] >= 0
	if hasAxes {
		axesIdx := padStep.Inputs[3]
		if axesIdx >= len(o.constants) {
			return nil, nil, false
		}

		axesConst := o.constants[axesIdx]
		if axesConst == nil || axesConst.DataType() != Int64 || axesConst.Rank() != 1 {
			return nil, nil, false
		}

		if axisVals, err = axesConst.Int64Values(); err != nil {
			return nil, nil, false
		}
	}

	if begins, ends, err = operators.ResolvePadAxesAndAmounts(4, padVals, axisVals, hasAxes); err != nil {
		return nil, nil, false
	}

	return begins, ends, true
}

func padOutputInfo4D(dataInfo graph.ValueInfo, begins, ends []int64) (out graph.ValueInfo, ok bool) {
	out = dataInfo
	out.Dimensions = slices.Clone(dataInfo.Dimensions)
	for axis := 2; axis < 4; axis++ {
		inDim := dataInfo.Dimensions[axis]
		if inDim.Kind == graph.FixedDimension {
			outDim, err := operators.ResolvePadAxis(inDim.Value, begins[axis], ends[axis], "constant")
			if err != nil {
				return graph.ValueInfo{}, false
			}

			out.Dimensions[axis] = graph.Dimension{Kind: graph.FixedDimension, Value: outDim}
		} else if begins[axis] != 0 || ends[axis] != 0 {
			out.Dimensions[axis] = graph.Dimension{}
		}
	}

	return out, true
}

func addConvPadsChecked(convPads, extraPads [4]int64) (out [4]int64, ok bool) {
	for axis := range out {
		if convPads[axis] < 0 || extraPads[axis] < 0 || convPads[axis] > math.MaxInt64-extraPads[axis] {
			return out, false
		}

		out[axis] = convPads[axis] + extraPads[axis]
	}

	if out[0] > math.MaxInt64-out[2] || out[1] > math.MaxInt64-out[3] {
		return out, false
	}

	return out, true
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
			for _, capture := range step.ThenCaptures {
				if capture.ParentIndex >= 0 {
					consumers[capture.ParentIndex]++
				}
			}
			for _, capture := range step.ElseCaptures {
				if capture.ParentIndex >= 0 {
					consumers[capture.ParentIndex]++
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
	case "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max", "Range",
		"Relu", "Sigmoid", "Tanh", "Softmax", "Gelu", "Silu",
		"Clip", "LeakyRelu", "Erf", "Sqrt",
		"Neg", "Reciprocal", "Abs", "Exp", "Log", "Floor", "Sin", "Cos", "HardSigmoid", "HardSwish",
		"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin",
		"Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze",
		"Gather", "Concat", "MatMul", "Gemm", "Shape", "Size",
		"Slice", "ConstantOfShape", "Cast", "Pad", "Expand", "Trilu", "Tile", "ArgMax", "Resize",
		"QuantizeLinear", "DequantizeLinear",
		"Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Not", "And", "Or", "Where":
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
