package onnx

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

func newEvaluation(ctx context.Context, plan *executionPlan) (out *evaluation, err error) {
	var e evaluation
	if err = e.reset(ctx, plan); err != nil {
		return nil, err
	}
	return &e, nil
}

func (e *evaluation) reset(ctx context.Context, plan *executionPlan) (err error) {
	if err = ctx.Err(); err != nil {
		return err
	}

	if e.budget, err = newRunBudget(plan.limits, plan.residentBytes); err != nil {
		return err
	}

	e.ctx, e.plan = ctx, plan
	e.storage.reset(plan.lifetimes, e.budget)
	e.shapeCache = nil
	e.metal = nil
	if len(e.deferredTransposes) > 0 {
		clear(e.deferredTransposes)
	}
	e.bypassQuantEpilogue = false
	if e.symbols == nil {
		e.symbols = make(map[string]int64)
	} else {
		clear(e.symbols)
	}
	e.arguments = [3]*tensor.Tensor{}
	return nil
}

// evaluation owns call-local values and symbols. Static alias/consumer groups
// allow conservative reuse without changing returned-output ownership.
type evaluation struct {
	ctx                 context.Context
	plan                *executionPlan
	budget              *runBudget
	storage             runStorage
	shapeCache          *shapeVectorCache
	metal               *metalEvaluation
	deferredTransposes  map[int]*tensor.Tensor
	bypassQuantEpilogue bool
	symbols             map[string]int64
	arguments           [3]*tensor.Tensor
}

func (e *evaluation) run(inputs map[string]*Tensor, options RunOptions) (outputs []NamedTensor, err error) {
	var requested []int
	if requested, err = e.requested(options.Outputs); err != nil {
		return nil, err
	}

	if err = e.checkNames(inputs); err != nil {
		return nil, err
	}

	if err = e.bind(inputs); err != nil {
		return nil, err
	}

	if e.metal != nil {
		e.metal.beginShapeMemo(e)
	}

	for position, step := range e.plan.steps {
		if err = e.ctx.Err(); err != nil {
			return nil, e.nodeError(step, err)
		}

		if err = e.execute(position, step); err != nil {
			return nil, e.nodeError(step, err)
		}

		if e.metal != nil && e.metal.shapeMemoRecording {
			e.metal.captureShapeMemoBoundaries(e, step)
		}

		if err = e.ctx.Err(); err != nil {
			return nil, e.nodeError(step, err)
		}

		e.storage.after(position)
		if e.metal != nil {
			e.metal.after(position, e.plan.lifetimes)
		}
	}
	if e.metal != nil && e.metal.shapeMemoRecording {
		e.metal.commitShapeMemo()
	}
	e.storage.trim()
	outputs, err = e.publish(requested)
	e.storage.recycleExt()
	return outputs, err
}

func (e *evaluation) requested(names []string) (indices []int, err error) {
	if len(names) == 0 {
		return e.plan.outputIndices, nil
	}

	seen := make(map[string]bool)
	for _, name := range names {
		if err = e.ctx.Err(); err != nil {
			return nil, err
		}

		index, declared := e.plan.outputNames[name]
		if !declared || seen[name] {
			return nil, operationError("run", fmt.Errorf("%w: requested output must be declared and unique", ErrInvalidArgument), name)
		}

		seen[name] = true
		indices = append(indices, index)
	}
	return indices, nil
}

func (e *evaluation) checkNames(inputs map[string]*Tensor) (err error) {
	var unexpected string
	var found bool
	for name := range inputs {
		if err = e.ctx.Err(); err != nil {
			return err
		}

		if _, exists := e.plan.inputIndices[name]; !exists && (!found || name < unexpected) {
			unexpected, found = name, true
		}
	}

	if found {
		return operationError("run", fmt.Errorf("%w: unexpected input", ErrInvalidArgument), unexpected)
	}

	return nil
}

func (e *evaluation) bind(inputs map[string]*Tensor) (err error) {
	for index, value := range e.plan.values {
		if err = e.ctx.Err(); err != nil {
			return err
		}

		if value.Producer >= 0 {
			continue
		}

		if !value.Input && value.Default == nil {
			continue
		}

		var (
			backend    *tensor.Tensor
			extBackend extValue
		)

		if provided, exists := inputs[value.Name]; value.Input && exists {
			if err = provided.Validate(); err != nil {
				return operationError("run", err, value.Name)
			}

			if err = e.storage.reserve(provided.ByteSize(), 0); err != nil {
				return operationError("run", err, value.Name)
			}

			if provided.float32s != nil {
				if err = e.checkValueShape(value, Float32, provided.float32s.shapeSlice(), ErrInvalidArgument); err != nil {
					return operationError("run", err, value.Name)
				}

				e.storage.setBorrowedF32(index, provided.float32s)
				continue
			}

			backend = provided.value
			extBackend = extValue{
				bools:    provided.bools,
				int32s:   provided.int32s,
				float16s: provided.float16s,
				int8s:    provided.int8s,
				uint8s:   provided.uint8s,
			}
		} else if value.Default != nil {
			if isExtDataType(value.Default.DataType()) {
				if extBackend, err = e.constantExtValue(value.Default); err != nil {
					return operationError("run", err, value.Name)
				}
			} else if backend, err = e.constantValue(value.Default); err != nil {
				return operationError("run", err, value.Name)
			}
		} else {
			return operationError("run", fmt.Errorf("%w: required input is missing", ErrInvalidArgument), value.Name)
		}

		kind := ErrInvalidModel
		if value.Input {
			kind = ErrInvalidArgument
		}

		if !extBackend.isZero() {
			if err = e.checkValueShape(value, extBackend.dataType(), extBackend.shape(), kind); err != nil {
				return operationError("run", err, value.Name)
			}

			e.storage.setExt(index, extBackend)
			continue
		}

		if err = e.checkValue(value, backend, kind); err != nil {
			return operationError("run", err, value.Name)
		}

		e.storage.values[index] = backend
	}
	return nil
}

func (e *evaluation) execute(position int, step operators.Step) (err error) {
	if e.metal != nil {
		var handled bool
		e.metal.stepPosition = position
		if handled, err = e.metal.tryStep(e, step); err != nil {
			return err
		}

		if handled {
			return nil
		}

		if err = e.metal.materializeInputs(e, step); err != nil {
			return err
		}

		if step.Operator != "Constant" && step.Operator != "Identity" {
			e.metal.stats.HostFallbackOps++
		}
	} else {
		if e.storage.borrowedF32 != nil {
			for _, idx := range step.Inputs {
				if idx >= 0 && e.storage.values[idx] == nil && e.storage.borrowedF32[idx] != nil {
					if _, err = e.ensureHostTensor(idx); err != nil {
						return err
					}
				}
			}
		}

		if !e.bypassQuantEpilogue {
			if e.plan.cpuQuantEpilogueSkip != nil && e.plan.cpuQuantEpilogueSkip[position] {
				return nil
			}

			if e.plan.cpuQuantEpilogueRun != nil {
				if info, ok := e.plan.cpuQuantEpilogueRun[position]; ok {
					return e.evalCPUQuantEpilogue(info)
				}
			}
		}

		if step.Operator == "Transpose" && e.plan.cpuFusedTranspose != nil {
			if fused, ok := e.plan.cpuFusedTranspose[position]; ok {
				var handled bool
				if handled, err = e.tryDeferCPUTranspose(step, fused); err != nil {
					return err
				}

				if handled {
					return nil
				}
			}
		}

		if step.Operator == "MatMul" && e.plan.cpuFusedMatMul != nil {
			if trPos, ok := e.plan.cpuFusedMatMul[position]; ok {
				if right, deferred := e.deferredTransposes[step.Inputs[1]]; deferred {
					delete(e.deferredTransposes, step.Inputs[1])
					var handled bool
					if handled, err = e.tryCPUFusedMatMul(step, right); err != nil {
						return err
					}

					if handled {
						return nil
					}

					if err = e.materializeCPUDeferredTranspose(e.plan.steps[trPos], right); err != nil {
						return err
					}
				}
			}
		}
	}

	if step.Operator == "LayerNormalization" {
		return e.normalize(step)
	}

	if step.Operator == "Split" {
		return e.split(step)
	}

	if step.Operator == "Equal" {
		return e.evalEqual(step)
	}

	if isLogicOperator(step.Operator) {
		return e.evalLogic(step)
	}

	if step.Operator == "Where" {
		return e.evalWhere(step)
	}

	if step.Operator == "Resize" {
		return e.evalResize(step)
	}

	if step.Operator == "QuantizeLinear" || step.Operator == "DequantizeLinear" {
		return e.evalQDQ(step)
	}

	if step.Operator == "DynamicQuantizeLinear" || step.Operator == "MatMulInteger" || step.Operator == "ConvInteger" {
		return e.evalDynamicQuant(position, step)
	}

	if step.Operator == "ConvTranspose" {
		return e.evalConvTranspose(step)
	}

	if step.Operator == "Tile" {
		return e.evalTile(step)
	}

	if step.Operator == "ArgMax" {
		return e.evalArgMax(step)
	}

	if step.Operator == "TopK" {
		return e.evalTopK(step)
	}

	if step.Operator == "GatherElements" {
		return e.evalGatherElements(step)
	}

	if step.Operator == "GridSample" {
		return e.evalGridSample(step)
	}

	if step.Operator == "Einsum" {
		return e.evalEinsum(step)
	}

	if step.Operator == "If" {
		return e.evalIf(position, step)
	}

	var (
		backend    *tensor.Tensor
		extBackend extValue
	)

	e.storage.slot, e.storage.fresh = -1, false

	switch step.Operator {
	case "Identity":
		if e.storage.ext != nil && !e.storage.ext[step.Inputs[0]].isZero() {
			extBackend = e.storage.ext[step.Inputs[0]]
		} else {
			backend = e.storage.values[step.Inputs[0]]
		}
	case "Constant":
		if isExtDataType(step.Constant.DataType()) {
			if extBackend, err = e.constantExtValue(step.Constant); err != nil {
				return err
			}
		} else if backend, err = e.constantValue(step.Constant); err != nil {
			return err
		}
	default:
		var call *numericalCall
		inputs, extInputs := e.nodeSlotArguments(step.Inputs)
		if position >= 0 && position < len(e.plan.calls) && e.plan.calls[position] != nil && extInputs == nil {
			e.storage.slot = position
			if backend, err = e.plan.calls[position].run(e, inputs); err != nil {
				return err
			}

			break
		}

		if operators.IsCNNOperator(step.Operator) {
			var cnn *cnnCall
			if cnn, err = newCNNCall(step, inputs, e.plan.limits); err != nil {
				return err
			}

			var destination *tensor.Tensor
			if destination, err = e.storage.destination(Float32, cnn.shape, cnn.bytes, cnn.workspace); err != nil {
				return err
			}

			defer e.budget.releaseWorkspace()
			if backend, err = cnn.run(e.ctx, destination); err != nil {
				return err
			}

			break
		}

		if operators.IsShapeOperator(step.Operator) {
			var shape *shapeCall
			if shape, err = newShapeCallWithExt(step, inputs, extInputs, e.plan.limits); err != nil {
				return err
			}

			if err = e.storage.reserve(0, shape.workspace); err != nil {
				return err
			}

			defer e.budget.releaseWorkspace()
			if err = shape.plan(e.ctx); err != nil {
				return err
			}

			var destination *tensor.Tensor
			if isExtDataType(shape.dataType) || shape.step.Operator == "Shape" || shape.step.Operator == "Size" ||
				shape.step.Operator == "Slice" || shape.step.Operator == "ConstantOfShape" ||
				shape.step.Operator == "Cast" || shape.step.Operator == "Pad" ||
				shape.step.Operator == "Expand" || shape.step.Operator == "Trilu" {
				err = e.storage.reserve(shape.bytes, 0)
			} else {
				destination, err = e.storage.destination(shape.dataType, shape.shape, shape.bytes, 0)
			}

			if err != nil {
				return err
			}

			if shape.step.Operator == "Shape" && e.shapeCache != nil {
				var cached bool
				if backend, cached, err = e.shapeCache.getOrCreate(shape.shapeValues); err != nil {
					return fmt.Errorf("construct Shape destination: %w", err)
				}
				if cached {
					e.storage.markShared(step.Outputs[0])
				}
				break
			}

			if backend, extBackend, err = shape.runValue(e.ctx, destination); err != nil {
				return err
			}

			break
		}

		if call, err = newNumericalCallWithExt(step, inputs, extInputs, e.plan.limits); err != nil {
			return err
		}

		call.preparedWeight = e.plan.preparedWeight(position)
		var destination *tensor.Tensor
		if isExtDataType(call.dataType) {
			err = e.storage.reserve(call.bytes, call.workspace)
		} else {
			destination, err = e.storage.destination(call.dataType, call.shape, call.bytes, call.workspace)
		}

		if err != nil {
			return err
		}

		defer e.budget.releaseWorkspace()
		if backend, extBackend, err = call.runValue(e.ctx, destination); err != nil {
			return err
		}
	}

	index := step.Outputs[0]
	if !extBackend.isZero() {
		if err = e.checkValueShape(e.plan.values[index], extBackend.dataType(), extBackend.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, extBackend)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], backend, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	if e.storage.fresh {
		e.storage.destinations.keep(e.storage.slot, backend, e.budget)
	}

	e.storage.values[index] = backend
	return nil
}

func (e *evaluation) tryDeferCPUTranspose(step operators.Step, fused cpuFusedTransposeInfo) (handled bool, err error) {
	source := e.storage.values[fused.inputIndex]
	if source == nil || source.DataType() != Float32 || source.Rank() < 2 {
		return false, nil
	}

	if fused.requiresRank2 && source.Rank() != 2 {
		return false, nil
	}

	if !fused.requiresRank2 && source.Rank() != len(step.Permutation) {
		return false, nil
	}

	outShape := slices.Clone(source.Shape())
	rank := len(outShape)
	outShape[rank-2], outShape[rank-1] = outShape[rank-1], outShape[rank-2]
	if err = e.checkValueShape(e.plan.values[fused.outputIndex], Float32, outShape, ErrInvalidModel); err != nil {
		return true, operationError("run", err, e.plan.values[fused.outputIndex].Name)
	}

	if e.deferredTransposes == nil {
		e.deferredTransposes = make(map[int]*tensor.Tensor)
	}

	e.deferredTransposes[fused.outputIndex] = source
	return true, nil
}

func (e *evaluation) tryCPUFusedMatMul(step operators.Step, right *tensor.Tensor) (handled bool, err error) {
	left := e.storage.values[step.Inputs[0]]
	if left == nil || left.DataType() != Float32 || left.Rank() < 2 || right.DataType() != Float32 || right.Rank() < 2 {
		return false, nil
	}

	leftShape, rightShape := left.Shape(), right.Shape()
	if !positiveShape(leftShape) || !positiveShape(rightShape) {
		return false, nil
	}

	leftRank, rightRank := len(leftShape), len(rightShape)
	if leftShape[leftRank-1] != rightShape[rightRank-1] {
		return false, nil
	}

	var outBatch []int64
	if outBatch, err = tensor.BroadcastShape(leftShape[:leftRank-2], rightShape[:rightRank-2]); err != nil {
		return false, nil
	}

	outShape := make([]int64, len(outBatch)+2)
	copy(outShape, outBatch)
	outShape[len(outBatch)] = leftShape[leftRank-2]
	outShape[len(outBatch)+1] = rightShape[rightRank-2]
	if len(outShape) > e.plan.limits.MaxRank {
		return false, nil
	}

	for _, dim := range outShape {
		if dim > e.plan.limits.MaxDimension {
			return false, nil
		}
	}

	var outBytes int64
	if _, outBytes, err = tensor.ValidateShape(outShape, Float32); err != nil {
		return false, nil
	}

	e.storage.slot, e.storage.fresh = -1, false
	var destination *tensor.Tensor
	if destination, err = e.storage.destination(Float32, outShape, outBytes, outBytes); err != nil {
		return true, err
	}

	defer e.budget.releaseWorkspace()
	var backend *tensor.Tensor
	if backend, err = runTransposedRightMatMul(e.ctx, left, right, destination, outShape); err != nil {
		return true, err
	}

	outIdx := step.Outputs[0]
	if err = e.checkValue(e.plan.values[outIdx], backend, ErrInvalidModel); err != nil {
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	e.storage.values[outIdx] = backend
	return true, nil
}

func (e *evaluation) materializeCPUDeferredTranspose(trStep operators.Step, source *tensor.Tensor) (err error) {
	var shape *shapeCall
	if shape, err = newShapeCall(trStep, []*tensor.Tensor{source}, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, shape.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = shape.plan(e.ctx); err != nil {
		return err
	}

	var destination *tensor.Tensor
	if destination, err = e.storage.destination(shape.dataType, shape.shape, shape.bytes, 0); err != nil {
		return err
	}

	var materialized *tensor.Tensor
	if materialized, err = shape.run(e.ctx, destination); err != nil {
		return err
	}

	e.storage.values[trStep.Outputs[0]] = materialized
	return nil
}

func (e *evaluation) normalize(step operators.Step) (err error) {
	inputs := e.nodeArguments(len(step.Inputs))
	for slot, index := range step.Inputs {
		if index >= 0 {
			inputs[slot] = e.storage.values[index]
		}
	}
	var call *normalizationCall
	if call, err = newNormalizationCall(step, inputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	for _, bytes := range call.bytes {
		if err = e.storage.reserve(bytes, 0); err != nil {
			return err
		}
	}
	var outputs []*tensor.Tensor
	if outputs, err = call.run(e.ctx); err != nil {
		return err
	}

	for slot, index := range step.Outputs {
		if index < 0 {
			continue
		}

		if err = e.checkValue(e.plan.values[index], outputs[slot], ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.values[index] = outputs[slot]
	}
	return nil
}

func (e *evaluation) split(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *splitCall
	if call, err = newSplitCallWithExt(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	for _, bytes := range call.bytes {
		if err = e.storage.reserve(bytes, 0); err != nil {
			return err
		}
	}

	var (
		outputs    []*tensor.Tensor
		extOutputs []extValue
	)

	if outputs, extOutputs, err = call.runValues(e.ctx); err != nil {
		return err
	}

	for slot, index := range step.Outputs {
		if index < 0 {
			continue
		}

		if len(extOutputs) > 0 {
			if err = e.checkValueShape(e.plan.values[index], extOutputs[slot].dataType(), extOutputs[slot].shape(), ErrInvalidModel); err != nil {
				return operationError("run", err, e.plan.values[index].Name)
			}

			e.storage.setExt(index, extOutputs[slot])
			continue
		}

		if err = e.checkValue(e.plan.values[index], outputs[slot], ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.values[index] = outputs[slot]
	}

	return nil
}

func (e *evaluation) evalEqual(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *equalCall
	if call, err = newEqualCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var outBool *boolTensor
	if outBool, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if err = e.checkValueShape(e.plan.values[index], Bool, outBool.shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.setExt(index, extValue{bools: outBool})
	return nil
}

func (e *evaluation) evalLogic(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *logicCall
	if call, err = newLogicCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var outBool *boolTensor
	if outBool, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if err = e.checkValueShape(e.plan.values[index], Bool, outBool.shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.setExt(index, extValue{bools: outBool})
	return nil
}

func (e *evaluation) evalWhere(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *whereCall
	if call, err = newWhereCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) evalResize(step operators.Step) (err error) {
	inputs := e.nodeArguments(len(step.Inputs))
	for slot, index := range step.Inputs {
		if index >= 0 {
			inputs[slot] = e.storage.values[index]
		}
	}

	var call *resizeCall
	if call, err = newResizeCall(step, inputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var outTensor *tensor.Tensor
	if outTensor, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if err = e.checkValue(e.plan.values[index], outTensor, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outTensor
	return nil
}

func (e *evaluation) evalDynamicQuant(position int, step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *dynamicQuantCall
	if call, err = newDynamicQuantCallWithPrepared(step, inputs, extInputs, e.plan.preparedQuantWeight(position), e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	for _, bytes := range call.bytes {
		if err = e.storage.reserve(bytes, 0); err != nil {
			return err
		}
	}

	var (
		outputs    []*tensor.Tensor
		extOutputs []extValue
	)

	if outputs, extOutputs, err = call.run(e.ctx); err != nil {
		return err
	}

	for slot, index := range step.Outputs {
		if index < 0 {
			continue
		}

		if slot < len(extOutputs) && !extOutputs[slot].isZero() {
			if err = e.checkValueShape(e.plan.values[index], extOutputs[slot].dataType(), extOutputs[slot].shape(), ErrInvalidModel); err != nil {
				return operationError("run", err, e.plan.values[index].Name)
			}

			e.storage.setExt(index, extOutputs[slot])
			continue
		}

		if err = e.checkValue(e.plan.values[index], outputs[slot], ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.values[index] = outputs[slot]
	}

	return nil
}

func (e *evaluation) evalCPUQuantEpilogue(info *cpuQuantEpilogueInfo) (err error) {
	quantStep := e.plan.steps[info.quantPos]
	scaleTensor := e.storage.values[info.scaleIdx]
	var biasTensor *tensor.Tensor
	if info.biasIdx >= 0 {
		biasTensor = e.storage.values[info.biasIdx]
	}

	inputs, extInputs := e.nodeSlotArguments(quantStep.Inputs)
	var call *dynamicQuantCall
	if call, err = newDynamicQuantCallWithPrepared(quantStep, inputs, extInputs, e.plan.preparedQuantWeight(info.quantPos), e.plan.limits); err != nil {
		return err
	}

	var (
		epilogue *quantEpilogue
		ok       bool
	)

	if epilogue, ok, err = newQuantEpilogue(quantStep.Operator, call.outShapes[0], call.rightVector, scaleTensor, biasTensor, info.hasRelu); err != nil {
		return err
	}

	if !ok {
		return e.evalCPUQuantEpilogueFallback(info)
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes[0], 0); err != nil {
		return err
	}

	var outTensor *tensor.Tensor
	if outTensor, err = call.runFused(e.ctx, epilogue); err != nil {
		return err
	}

	if err = e.checkValue(e.plan.values[info.finalOut], outTensor, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[info.finalOut].Name)
	}

	e.storage.values[info.finalOut] = outTensor
	return nil
}

func (e *evaluation) evalCPUQuantEpilogueFallback(info *cpuQuantEpilogueInfo) (err error) {
	e.bypassQuantEpilogue = true
	defer func() {
		e.bypassQuantEpilogue = false
	}()

	positions := []int{info.quantPos, info.castPos, info.mulPos}
	if info.addPos >= 0 {
		positions = append(positions, info.addPos)
	}

	if info.reluPos >= 0 {
		positions = append(positions, info.reluPos)
	}

	for i, pos := range positions {
		if err = e.execute(pos, e.plan.steps[pos]); err != nil {
			for j := 0; j < i; j++ {
				e.releaseSlot(e.plan.steps[positions[j]].Outputs[0])
			}

			return err
		}

		if i > 0 {
			e.releaseSlot(e.plan.steps[positions[i-1]].Outputs[0])
		}
	}

	return nil
}

func (e *evaluation) releaseSlot(index int) {
	if index < 0 || index >= len(e.storage.values) {
		return
	}

	if val := e.storage.values[index]; val != nil {
		e.budget.release(val.ByteSize())
		e.storage.values[index] = nil
	}

	if e.storage.ext != nil && !e.storage.ext[index].isZero() {
		ext := e.storage.ext[index]
		e.budget.release(ext.byteSize())
		ext.recycle()
		e.storage.ext[index] = extValue{}
	}
}

func (e *evaluation) evalQDQ(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *qdqCall
	if call, err = newQDQCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) evalConvTranspose(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *convTransposeCall
	if call, err = newConvTransposeCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) evalTile(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *tileCall
	if call, err = newTileCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) evalArgMax(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *argMaxCall
	if call, err = newArgMaxCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var outTensor *tensor.Tensor
	if outTensor, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if err = e.checkValue(e.plan.values[index], outTensor, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outTensor
	return nil
}

func (e *evaluation) evalTopK(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *topKCall
	if call, err = newTopKCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	var totalBytes int64
	if totalBytes, err = sumScratch(call.valBytes, call.idxBytes); err != nil {
		return err
	}

	if err = e.storage.reserve(totalBytes, 0); err != nil {
		return err
	}

	var (
		valOut    *tensor.Tensor
		extValOut extValue
		idxOut    *tensor.Tensor
	)

	if valOut, extValOut, idxOut, err = call.run(e.ctx); err != nil {
		return err
	}

	valIdx := step.Outputs[0]
	if !extValOut.isZero() {
		if err = e.checkValueShape(e.plan.values[valIdx], extValOut.dataType(), extValOut.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[valIdx].Name)
		}

		e.storage.setExt(valIdx, extValOut)
	} else {
		if err = e.checkValue(e.plan.values[valIdx], valOut, ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[valIdx].Name)
		}

		e.storage.values[valIdx] = valOut
	}

	idxIdx := step.Outputs[1]
	if err = e.checkValue(e.plan.values[idxIdx], idxOut, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[idxIdx].Name)
	}

	e.storage.values[idxIdx] = idxOut
	return nil
}

func (e *evaluation) evalGatherElements(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *gatherElementsCall
	if call, err = newGatherElementsCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) evalGridSample(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *gridSampleCall
	if call, err = newGridSampleCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) evalEinsum(step operators.Step) (err error) {
	inputs, extInputs := e.nodeSlotArguments(step.Inputs)
	var call *einsumCall
	if call, err = newEinsumCall(step, inputs, extInputs, e.plan.limits); err != nil {
		return err
	}

	if err = e.storage.reserve(0, call.workspace); err != nil {
		return err
	}

	defer e.budget.releaseWorkspace()
	if err = e.storage.reserve(call.bytes, 0); err != nil {
		return err
	}

	var (
		outNumeric *tensor.Tensor
		outExt     extValue
	)

	if outNumeric, outExt, err = call.run(e.ctx); err != nil {
		return err
	}

	index := step.Outputs[0]
	if !outExt.isZero() {
		if err = e.checkValueShape(e.plan.values[index], outExt.dataType(), outExt.shape(), ErrInvalidModel); err != nil {
			return operationError("run", err, e.plan.values[index].Name)
		}

		e.storage.setExt(index, outExt)
		return nil
	}

	if err = e.checkValue(e.plan.values[index], outNumeric, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[index].Name)
	}

	e.storage.values[index] = outNumeric
	return nil
}

func (e *evaluation) ensureHostTensor(index int) (out *tensor.Tensor, err error) {
	if index < 0 {
		return nil, nil
	}

	if out = e.storage.values[index]; out != nil {
		return out, nil
	}

	if e.storage.borrowedF32 == nil || e.storage.borrowedF32[index] == nil {
		return nil, nil
	}

	b := e.storage.borrowedF32[index]
	if out, err = tensor.FromFloat32(b.shapeSlice(), b.values); err != nil {
		return nil, fmt.Errorf("%w: materialize borrowed float32 input: %w", ErrInvalidArgument, err)
	}

	e.storage.values[index] = out
	e.storage.borrowedF32[index] = nil
	return out, nil
}

func (e *evaluation) nodeSlotArguments(indices []int) (inputs []*tensor.Tensor, extInputs []extValue) {
	inputs = e.nodeArguments(len(indices))
	for slot, valueIndex := range indices {
		if valueIndex < 0 {
			continue
		}

		if e.storage.ext != nil && !e.storage.ext[valueIndex].isZero() {
			if extInputs == nil {
				extInputs = make([]extValue, len(indices))
			}

			extInputs[slot] = e.storage.ext[valueIndex]
			continue
		}

		inputs[slot] = e.storage.values[valueIndex]
	}

	return inputs, extInputs
}

// nodeArguments reuses invocation-local storage while handlers run synchronously.
// Clearing preserves omitted optional inputs after a preceding wider call.
func (e *evaluation) nodeArguments(count int) (inputs []*tensor.Tensor) {
	if count > len(e.arguments) {
		return make([]*tensor.Tensor, count)
	}

	inputs = e.arguments[:count]
	clear(inputs)
	return inputs
}

func (e *evaluation) checkValue(value operators.Value, backend *tensor.Tensor, kind error) (err error) {
	return e.checkValueShape(value, backend.DataType(), backend.Shape(), kind)
}

func (e *evaluation) checkValueShape(value operators.Value, dataType DataType, shape []int64, kind error) (err error) {
	if len(shape) > e.plan.limits.MaxRank {
		return fmt.Errorf("%w: runtime rank %d", ErrLimit, len(shape))
	}

	for axis, size := range shape {
		if err = e.ctx.Err(); err != nil {
			return err
		}

		if size > e.plan.limits.MaxDimension {
			return fmt.Errorf("%w: runtime axis %d size %d", ErrLimit, axis, size)
		}
	}

	// Graph inputs strictly bind and validate symbolic dim_param values across
	// inputs. Outputs and intermediate value_info declarations still enforce
	// dtype, rank, and fixed dimensions while permitting reused dim_param names
	// on downsampled or resized runtime shapes.
	bindSymbols := value.Input || kind == ErrInvalidArgument
	for _, declaration := range value.Declarations {
		if err = e.checkInfo(declaration, dataType, shape, kind, bindSymbols); err != nil {
			return err
		}
	}

	return e.checkInfo(value.Info, dataType, shape, kind, bindSymbols)
}

func (e *evaluation) checkInfo(info graph.ValueInfo, dataType DataType, shape []int64, kind error, bindSymbols bool) (err error) {
	if err = e.ctx.Err(); err != nil {
		return err
	}

	if info.DataType != Invalid && info.DataType != dataType {
		return fmt.Errorf("%w: dtype %v, declared %v", kind, dataType, info.DataType)
	}

	if !info.ShapeKnown {
		return nil
	}

	if len(info.Dimensions) != len(shape) {
		return fmt.Errorf("%w: rank %d, declared %d", kind, len(shape), len(info.Dimensions))
	}

	for axis, dimension := range info.Dimensions {
		if err = e.ctx.Err(); err != nil {
			return err
		}

		size := shape[axis]
		if dimension.Kind == graph.FixedDimension && dimension.Value != size {
			return fmt.Errorf("%w: axis %d size %d, declared %d", kind, axis, size, dimension.Value)
		}

		if dimension.Kind != graph.SymbolicDimension || !bindSymbols {
			continue
		}

		if previous, exists := e.symbols[dimension.Symbol]; exists && previous != size {
			return fmt.Errorf("%w: axis %d symbol %q size %d, bound %d", kind, axis, dimension.Symbol, size, previous)
		}

		e.symbols[dimension.Symbol] = size
	}
	return nil
}

func (e *evaluation) constantValue(constant *graph.Constant) (out *tensor.Tensor, err error) {
	if err = e.ctx.Err(); err != nil {
		return nil, err
	}

	// Sources and Constant outputs (including Identity aliases) are pinned by
	// the lifetime plan and cannot become writable destinations. Keep the legacy
	// logical reservation so live/workspace limit behavior remains unchanged,
	// even though the decoded resident payload now serves both roles.
	if err = e.storage.reserve(constant.ByteSize(), 0); err != nil {
		return nil, err
	}

	defer e.budget.releaseWorkspace()
	out = constant.Borrow()
	if err = e.ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (e *evaluation) constantExtValue(constant *graph.Constant) (out extValue, err error) {
	if err = e.ctx.Err(); err != nil {
		return out, err
	}

	if err = e.storage.reserve(constant.ByteSize(), 0); err != nil {
		return out, err
	}

	defer e.budget.releaseWorkspace()
	shape := constant.Shape()
	switch constant.DataType() {
	case Bool:
		var values []bool
		if values, err = constant.BoolValues(); err != nil {
			return out, err
		}

		if out.bools, err = newBoolTensor(shape, values); err != nil {
			return out, err
		}
	case Int32:
		var values []int32
		if values, err = constant.Int32Values(); err != nil {
			return out, err
		}

		if out.int32s, err = newScalarTensor(Int32, shape, values); err != nil {
			return out, err
		}
	case Float16:
		var bits []uint16
		if bits, err = constant.Float16Values(); err != nil {
			return out, err
		}

		if out.float16s, err = newScalarTensor(Float16, shape, bits); err != nil {
			return out, err
		}
	case Int8:
		var values []int8
		if values, err = constant.Int8Values(); err != nil {
			return out, err
		}

		if out.int8s, err = newScalarTensor(Int8, shape, values); err != nil {
			return out, err
		}
	case Uint8:
		var values []uint8
		if values, err = constant.Uint8Values(); err != nil {
			return out, err
		}

		if out.uint8s, err = newScalarTensor(Uint8, shape, values); err != nil {
			return out, err
		}
	default:
		return out, fmt.Errorf("%w: constant data type %v unsupported", ErrUnsupported, constant.DataType())
	}

	if err = e.ctx.Err(); err != nil {
		return extValue{}, err
	}

	return out, nil
}

func (e *evaluation) publish(indices []int) (outputs []NamedTensor, err error) {
	if e.metal != nil {
		if err = e.metal.prepareOutputsForDownload(e, indices); err != nil {
			return nil, err
		}

		if err = e.metal.flush(); err != nil {
			return nil, err
		}
	}

	outputs = make([]NamedTensor, len(indices))
	for index, valueIndex := range indices {
		if err = e.ctx.Err(); err != nil {
			return nil, err
		}

		name := e.plan.values[valueIndex].Name
		if e.storage.ext != nil && !e.storage.ext[valueIndex].isZero() {
			var value *Tensor
			if value, err = e.cloneExtOutput(e.storage.ext[valueIndex]); err != nil {
				return nil, operationError("run", err, name)
			}

			outputs[index] = NamedTensor{Name: name, Tensor: value}
			continue
		}

		var source *tensor.Tensor
		if e.metal != nil && e.storage.values[valueIndex] == nil && e.metal.values[valueIndex] != nil {
			if source, err = e.metal.materialize(e, valueIndex); err != nil {
				return nil, operationError("run", err, name)
			}

			if source == nil && e.storage.ext != nil && !e.storage.ext[valueIndex].isZero() {
				var value *Tensor
				if value, err = e.cloneExtOutput(e.storage.ext[valueIndex]); err != nil {
					return nil, operationError("run", err, name)
				}

				outputs[index] = NamedTensor{Name: name, Tensor: value}
				continue
			}
		} else if e.storage.borrowedF32 != nil && e.storage.borrowedF32[valueIndex] != nil {
			b := e.storage.borrowedF32[valueIndex]
			if err = e.storage.reserve(b.byteSize(), 0); err != nil {
				return nil, operationError("run", err, name)
			}

			var value Tensor
			if value.value, err = tensor.FromFloat32(b.shapeSlice(), b.values); err != nil {
				return nil, operationError("run", fmt.Errorf("clone requested output: %w", err), name)
			}

			if err = e.ctx.Err(); err != nil {
				return nil, err
			}

			outputs[index] = NamedTensor{Name: name, Tensor: &value}
			continue
		} else {
			source = e.storage.values[valueIndex]
		}

		var value *Tensor
		if value, err = e.cloneOutput(source); err != nil {
			return nil, operationError("run", err, name)
		}

		outputs[index] = NamedTensor{Name: name, Tensor: value}
	}

	if err = e.ctx.Err(); err != nil {
		return nil, err
	}

	return outputs, nil
}

func (e *evaluation) cloneExtOutput(source extValue) (out *Tensor, err error) {
	if err = e.storage.reserve(source.byteSize(), 0); err != nil {
		return nil, err
	}

	defer e.budget.releaseWorkspace()
	if out, err = source.cloneTensor(); err != nil {
		return nil, err
	}

	if err = e.ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (e *evaluation) cloneOutput(source *tensor.Tensor) (out *Tensor, err error) {
	if err = e.storage.reserve(source.ByteSize(), 0); err != nil {
		return nil, err
	}

	defer e.budget.releaseWorkspace()
	var value Tensor
	if value.value, err = source.Clone(); err != nil {
		return nil, fmt.Errorf("clone requested output: %w", err)
	}

	if err = e.ctx.Err(); err != nil {
		return nil, err
	}

	return &value, nil
}

func (e *evaluation) nodeError(step operators.Step, cause error) (out *Error) {
	diagnostic := operationError("run", cause, "")
	diagnostic.NodeIndex, diagnostic.NodeName = step.Index, step.Name
	diagnostic.Domain, diagnostic.Operator, diagnostic.Opset = step.Domain, step.Operator, step.Opset
	for _, index := range step.Inputs {
		var shape []int64
		if index >= 0 {
			if e.storage.values[index] != nil {
				shape = e.storage.values[index].Shape()
			} else if e.storage.borrowedF32 != nil && e.storage.borrowedF32[index] != nil {
				shape = e.storage.borrowedF32[index].shapeSlice()
			} else if e.storage.ext != nil && !e.storage.ext[index].isZero() {
				shape = e.storage.ext[index].shapeCopy()
			} else if e.metal != nil {
				shape = e.metal.shapeOf(index)
			}
		}

		diagnostic.Shapes = append(diagnostic.Shapes, shape)
	}
	return diagnostic
}

func (e *evaluation) readIfCondition(condIdx int) (cond bool, err error) {
	if condIdx < 0 || e.storage.ext == nil || e.storage.ext[condIdx].bools == nil {
		return false, fmt.Errorf("%w: If condition must be a bool tensor", ErrInvalidArgument)
	}

	b := e.storage.ext[condIdx].bools
	if len(b.shape) > 1 || len(b.values) != 1 {
		return false, fmt.Errorf("%w: If condition must be scalar or 1-element 1D bool tensor, got shape %v", ErrInvalidArgument, b.shape)
	}

	return b.values[0], nil
}

func (e *evaluation) evalIf(position int, step operators.Step) (err error) {
	var cond bool
	if cond, err = e.readIfCondition(step.Inputs[0]); err != nil {
		return err
	}

	if position < 0 || position >= len(e.plan.ifPlans) || e.plan.ifPlans[position] == nil {
		return fmt.Errorf("%w: If branch plans missing", ErrInvalidModel)
	}

	branch := e.plan.ifPlans[position]
	branchPlan := branch.elsePlan
	captures := step.ElseCaptures
	if cond {
		branchPlan = branch.thenPlan
		captures = step.ThenCaptures
	}

	var subEval evaluation
	subEval.ctx = e.ctx
	subEval.plan = branchPlan
	subEval.budget = e.budget
	subEval.storage = newRunStorage(branchPlan.lifetimes, e.budget)
	subEval.shapeCache = e.shapeCache
	subEval.symbols = make(map[string]int64)

	if err = subEval.bind(nil); err != nil {
		return err
	}

	for _, capture := range captures {
		if e.storage.ext != nil && !e.storage.ext[capture.ParentIndex].isZero() {
			subEval.storage.setExt(capture.SubgraphIndex, e.storage.ext[capture.ParentIndex])
		} else if e.storage.values[capture.ParentIndex] != nil {
			subEval.storage.values[capture.SubgraphIndex] = e.storage.values[capture.ParentIndex]
			subEval.storage.markShared(capture.SubgraphIndex)
		} else if e.storage.borrowedF32 != nil && e.storage.borrowedF32[capture.ParentIndex] != nil {
			subEval.storage.setBorrowedF32(capture.SubgraphIndex, e.storage.borrowedF32[capture.ParentIndex])
			subEval.storage.markShared(capture.SubgraphIndex)
		}
	}

	for subPos, subStep := range branchPlan.steps {
		if err = e.ctx.Err(); err != nil {
			return subEval.nodeError(subStep, err)
		}

		if err = subEval.execute(subPos, subStep); err != nil {
			return subEval.nodeError(subStep, err)
		}

		if err = e.ctx.Err(); err != nil {
			return subEval.nodeError(subStep, err)
		}

		subEval.storage.after(subPos)
	}

	subEval.storage.trim()

	for slot, parentOutIdx := range step.Outputs {
		if parentOutIdx < 0 {
			continue
		}

		subOutIdx := branchPlan.outputIndices[slot]
		if subEval.storage.ext != nil && !subEval.storage.ext[subOutIdx].isZero() {
			extOut := subEval.storage.ext[subOutIdx]
			if err = e.checkValueShape(e.plan.values[parentOutIdx], extOut.dataType(), extOut.shape(), ErrInvalidModel); err != nil {
				return operationError("run", err, e.plan.values[parentOutIdx].Name)
			}

			e.storage.setExt(parentOutIdx, extOut)
			continue
		}

		if subEval.storage.values[subOutIdx] != nil {
			outVal := subEval.storage.values[subOutIdx]
			if err = e.checkValue(e.plan.values[parentOutIdx], outVal, ErrInvalidModel); err != nil {
				return operationError("run", err, e.plan.values[parentOutIdx].Name)
			}

			e.storage.values[parentOutIdx] = outVal
			if (subEval.storage.shared != nil && subEval.storage.shared[subOutIdx]) || branchPlan.values[subOutIdx].Producer < 0 {
				e.storage.markShared(parentOutIdx)
			}

			continue
		}

		return fmt.Errorf("%w: If branch output %q missing", ErrInvalidModel, branchPlan.outputs[slot].Name)
	}

	return nil
}
