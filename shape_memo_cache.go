package onnx

import (
	"encoding/binary"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

const (
	shapeMemoMaxEntries = 8
	shapeMemoMaxBytes   = 4 << 20 // 4 MiB per cached input-shape signature
)

// shapeMemoPlan records the static analysis of pure shape-derived steps whose
// outputs depend strictly on runtime tensor shapes and constant initializers,
// never on runtime tensor values.
type shapeMemoPlan struct {
	inputIndices    []int
	stepMemoized    []bool
	boundaryValues  []int
	boundarySet     []bool
	active          bool
	memoizedStepCnt int
}

func (p *shapeMemoPlan) isStepMemoized(position int) bool {
	return p != nil && p.active && position >= 0 && position < len(p.stepMemoized) && p.stepMemoized[position]
}

func (p *shapeMemoPlan) isBoundary(valIdx int) bool {
	return p != nil && p.active && valIdx >= 0 && valIdx < len(p.boundarySet) && p.boundarySet[valIdx]
}

func isPureShapeMemoOp(op string) bool {
	switch op {
	case "Gather", "Unsqueeze", "Squeeze", "Concat", "Slice",
		"Reshape", "Flatten", "Transpose", "Expand", "Tile",
		"ConstantOfShape", "Range", "Trilu", "Where", "Cast",
		"Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual",
		"And", "Or", "Not",
		"Add", "Sub", "Mul", "Div", "Mod", "Floor", "Ceil",
		"Min", "Max", "Neg", "Abs", "ReduceSum", "ReduceProd", "Split", "Identity":
		return true
	default:
		return false
	}
}

// isShapePreservingValueOp reports whether op's output shape is strictly a
// function of its input tensor shapes (and any non-value-dependent shape
// arguments), so value-dependence in its data input(s) does not make its
// output shape data-dependent.
func isShapePreservingValueOp(step operators.Step, valDep []bool) bool {
	inputValDep := func(slot int) bool {
		if slot >= len(step.Inputs) {
			return false
		}

		idx := step.Inputs[slot]
		return idx >= 0 && idx < len(valDep) && valDep[idx]
	}

	switch step.Operator {
	case "MatMul", "Gemm", "Conv", "ConvTranspose",
		"Add", "Sub", "Mul", "Div", "Mod", "Pow", "Min", "Max",
		"Relu", "Sigmoid", "Tanh", "Gelu", "Silu", "Sqrt", "Abs", "Exp", "Erf", "Log",
		"Sin", "Cos", "Reciprocal", "Sign", "Round", "HardSigmoid", "HardSwish",
		"Clip", "LeakyRelu", "Neg", "Floor", "Ceil", "Cast",
		"Softmax", "LayerNormalization", "BatchNormalization",
		"MaxPool", "AveragePool", "GlobalAveragePool",
		"Transpose", "Flatten", "Concat", "Split",
		"ReduceMean", "ReduceSum", "ReduceProd", "ReduceMax", "ReduceMin", "ArgMax",
		"Einsum", "Gather", "GatherElements", "GridSample",
		"ScatterND", "ScatterElements", "CumSum",
		"Where", "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual",
		"And", "Or", "Not",
		"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear",
		"MatMulInteger", "ConvInteger", "Identity", "Trilu":
		return true
	case "Reshape", "Squeeze", "Unsqueeze", "Expand", "TopK":
		return !inputValDep(1)
	case "Tile":
		return !inputValDep(1)
	case "Slice":
		for slot := 1; slot < len(step.Inputs); slot++ {
			if inputValDep(slot) {
				return false
			}
		}

		return true
	case "Resize":
		for slot := 2; slot < len(step.Inputs); slot++ {
			if inputValDep(slot) {
				return false
			}
		}

		return true
	case "Pad":
		for slot := 1; slot < len(step.Inputs); slot++ {
			if inputValDep(slot) {
				return false
			}
		}

		return true
	case "Range":
		for slot := 0; slot < len(step.Inputs); slot++ {
			if inputValDep(slot) {
				return false
			}
		}

		return true
	case "ConstantOfShape":
		return !inputValDep(0)
	default:
		return false
	}
}

// computeShapeMemoPlan analyzes a topologically ordered step list and marks
// pure shape-derived steps whose outputs depend solely on runtime input shapes
// and constant initializers (never on runtime tensor values).
//
// Shape(x) and Size(x) break value-dependence into pure shape-dependence, as
// long as x's own shape is not data-dependent (e.g. from NonZero, If, Loop, or
// a value-dependent Reshape/Slice/Range).
func computeShapeMemoPlan(
	values []operators.Value,
	steps []operators.Step,
	outputNames map[string]int,
	fusedGatherDQSkip map[int]fusedGatherDQInfo,
) shapeMemoPlan {
	return computeShapeMemoPlanWithInputs(values, steps, outputNames, fusedGatherDQSkip, nil)
}

func computeShapeMemoPlanWithInputs(
	values []operators.Value,
	steps []operators.Step,
	outputNames map[string]int,
	fusedGatherDQSkip map[int]fusedGatherDQInfo,
	extraInputIndices []int,
) shapeMemoPlan {
	var plan shapeMemoPlan
	if len(steps) == 0 || len(values) == 0 {
		return plan
	}

	valDep := make([]bool, len(values))
	shapeDataDep := make([]bool, len(values))
	for i, v := range values {
		if v.Input {
			valDep[i] = true
			plan.inputIndices = append(plan.inputIndices, i)
		}
	}

	for _, i := range extraInputIndices {
		if i >= 0 && i < len(values) && !valDep[i] {
			valDep[i] = true
			plan.inputIndices = append(plan.inputIndices, i)
		}
	}

	stepMemoized := make([]bool, len(steps))
	producedByMemo := make([]bool, len(values))
	pureFloat32ConstOfShape := make([]bool, len(steps))
	memoCount := 0

	for pos, step := range steps {
		if step.Operator == "Constant" {
			continue
		}

		allOutputsValid := len(step.Outputs) > 0
		for _, outIdx := range step.Outputs {
			if outIdx < 0 || outIdx >= len(values) {
				allOutputsValid = false
				break
			}
		}

		var outValDep, outShapeDataDep bool
		switch step.Operator {
		case "Shape", "Size":
			outValDep = false
			if len(step.Inputs) > 0 && step.Inputs[0] >= 0 && step.Inputs[0] < len(shapeDataDep) {
				outShapeDataDep = shapeDataDep[step.Inputs[0]]
			} else {
				outShapeDataDep = true
			}
		default:
			for _, inIdx := range step.Inputs {
				if inIdx < 0 || inIdx >= len(values) {
					continue
				}

				if valDep[inIdx] {
					outValDep = true
				}

				if shapeDataDep[inIdx] {
					outShapeDataDep = true
				}
			}

			if !outShapeDataDep && !isShapePreservingValueOp(step, valDep) {
				outShapeDataDep = true
			}
		}

		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(values) {
				valDep[outIdx] = outValDep
				shapeDataDep[outIdx] = outShapeDataDep
			}
		}

		isMemoOp := step.Operator == "Shape" || step.Operator == "Size" || isPureShapeMemoOp(step.Operator)
		if !allOutputsValid || !isMemoOp || outValDep || outShapeDataDep {
			continue
		}

		if fusedGatherDQSkip != nil {
			if _, fused := fusedGatherDQSkip[step.Index]; fused {
				continue
			}
		}

		// Keep Float32 ops (e.g. position_embeddings Gather, CLS Expand/Concat)
		// and fused Gather+DQ steps on Metal instead of memoizing them on host.
		// Trilu and Range have no Metal kernel, so memoize them regardless of
		// dtype, and record pure Float32 ConstantOfShape steps so the backward
		// pass below can memoize them when all their consumers are already memoized.
		if step.Operator != "Shape" && step.Operator != "Size" && step.Operator != "Trilu" && step.Operator != "Range" && values[step.Outputs[0]].Info.DataType == Float32 {
			if step.Operator == "ConstantOfShape" {
				pureFloat32ConstOfShape[pos] = true
			}

			continue
		}

		// Do not count standalone Identity as a memoized step unless one of its
		// inputs was produced by another memoized step (otherwise it's free).
		if step.Operator == "Identity" {
			if len(step.Inputs) != 1 || step.Inputs[0] < 0 || !producedByMemo[step.Inputs[0]] {
				continue
			}
		}

		stepMemoized[pos] = true
		memoCount++
		for _, outIdx := range step.Outputs {
			producedByMemo[outIdx] = true
		}
	}

	if memoCount == 0 {
		return plan
	}

	outputSet := make([]bool, len(values))
	for _, outIdx := range outputNames {
		if outIdx >= 0 && outIdx < len(outputSet) {
			outputSet[outIdx] = true
		}
	}

	consumers := make([][]int, len(values))
	for pos, step := range steps {
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(consumers) {
				consumers[inIdx] = append(consumers[inIdx], pos)
			}
		}
	}

	for pos := len(steps) - 1; pos >= 0; pos-- {
		if stepMemoized[pos] || !pureFloat32ConstOfShape[pos] {
			continue
		}

		allMemoConsumers := true
		for _, outIdx := range steps[pos].Outputs {
			if outputSet[outIdx] || len(consumers[outIdx]) == 0 {
				allMemoConsumers = false
				break
			}

			for _, cPos := range consumers[outIdx] {
				if !stepMemoized[cPos] {
					allMemoConsumers = false
					break
				}
			}

			if !allMemoConsumers {
				break
			}
		}

		if allMemoConsumers {
			stepMemoized[pos] = true
			memoCount++
			for _, outIdx := range steps[pos].Outputs {
				producedByMemo[outIdx] = true
			}
		}
	}

	boundarySet := make([]bool, len(values))
	var boundaryValues []int
	markBoundary := func(idx int) {
		if idx >= 0 && idx < len(producedByMemo) && producedByMemo[idx] && !boundarySet[idx] {
			boundarySet[idx] = true
			boundaryValues = append(boundaryValues, idx)
		}
	}

	for _, outIdx := range outputNames {
		markBoundary(outIdx)
	}

	for pos, step := range steps {
		if stepMemoized[pos] {
			continue
		}

		for _, inIdx := range step.Inputs {
			markBoundary(inIdx)
		}
	}

	plan.stepMemoized = stepMemoized
	plan.boundaryValues = boundaryValues
	plan.boundarySet = boundarySet
	plan.memoizedStepCnt = memoCount
	plan.active = true
	return plan
}

type shapeMemoValue struct {
	tensor *tensor.Tensor
	ext    extValue
	bytes  int64
}

type shapeMemoEntry struct {
	values map[int]shapeMemoValue
	bytes  int64
}

// shapeMemoCache is owned by a single Session (serialized by Session.mu) and
// stores immutable boundary tensors for pure shape-derived subgraphs keyed by
// the runtime input tensor shapes signature.
type shapeMemoCache struct {
	entries  map[string]*shapeMemoEntry
	order    []string
	children map[*metalPlan]*shapeMemoCache
}

func (c *shapeMemoCache) child(plan *metalPlan) *shapeMemoCache {
	if c == nil || plan == nil {
		return nil
	}

	if c.children == nil {
		c.children = make(map[*metalPlan]*shapeMemoCache)
	}

	if ch, ok := c.children[plan]; ok {
		return ch
	}

	ch := &shapeMemoCache{}
	c.children[plan] = ch
	return ch
}

func (c *shapeMemoCache) lookup(key string) (entry *shapeMemoEntry, ok bool) {
	if c == nil || c.entries == nil {
		return nil, false
	}

	entry, ok = c.entries[key]
	return entry, ok
}

func (c *shapeMemoCache) store(key string, entry *shapeMemoEntry) {
	if c == nil || entry == nil || entry.bytes > shapeMemoMaxBytes {
		return
	}

	if c.entries == nil {
		c.entries = make(map[string]*shapeMemoEntry, shapeMemoMaxEntries)
	}

	if _, exists := c.entries[key]; exists {
		c.entries[key] = entry
		return
	}

	if len(c.entries) >= shapeMemoMaxEntries && len(c.order) > 0 {
		evict := c.order[0]
		c.order = c.order[1:]
		delete(c.entries, evict)
	}

	c.entries[key] = entry
	c.order = append(c.order, key)
}

func (c *shapeMemoCache) reset() {
	if c == nil {
		return
	}

	c.entries = nil
	c.order = nil
	c.children = nil
}

// encodeInputShapeKey encodes the runtime shapes of inputIndices into a
// collision-free binary key.
func encodeInputShapeKey(storage *runStorage, inputIndices []int) string {
	return encodeInputShapeKeyWithGPU(storage, nil, inputIndices)
}

func encodeInputShapeKeyWithGPU(storage *runStorage, gpuShapes [][]int64, inputIndices []int) string {
	var stack [128]byte
	buf := stack[:0]
	var tmp [8]byte
	for _, idx := range inputIndices {
		var shape []int64
		if idx >= 0 && idx < len(storage.values) && storage.values[idx] != nil {
			shape = storage.values[idx].Shape()
		} else if storage.borrowedF32 != nil && idx >= 0 && idx < len(storage.borrowedF32) && storage.borrowedF32[idx] != nil {
			shape = storage.borrowedF32[idx].shapeSlice()
		} else if storage.ext != nil && idx >= 0 && idx < len(storage.ext) && !storage.ext[idx].isZero() {
			shape = storage.ext[idx].shape()
		} else if idx >= 0 && idx < len(gpuShapes) && gpuShapes[idx] != nil {
			shape = gpuShapes[idx]
		} else {
			// Sentinel for missing optional input.
			binary.LittleEndian.PutUint64(tmp[:], ^uint64(0))
			buf = append(buf, tmp[:]...)
			continue
		}

		binary.LittleEndian.PutUint64(tmp[:], uint64(len(shape)))
		buf = append(buf, tmp[:]...)
		for _, dim := range shape {
			binary.LittleEndian.PutUint64(tmp[:], uint64(dim))
			buf = append(buf, tmp[:]...)
		}
	}

	return string(buf)
}
