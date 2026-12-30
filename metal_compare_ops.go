package onnx

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

type gpuCastMode uint8

const (
	gpuCastNone gpuCastMode = iota
	gpuCastAliasInt32
	gpuCastInt32ToFloat
	gpuCastFloatToInt32
)

func int32SliceToBool(src []int32) []bool {
	out := make([]bool, len(src))
	for i, v := range src {
		out[i] = v != 0
	}
	return out
}

func boolSliceAsInt32(src []bool) []int32 {
	out := make([]int32, len(src))
	for i, v := range src {
		if v {
			out[i] = 1
		}
	}
	return out
}

func metalCompareFloatDType(stepDType, leftDType, rightDType gpu.DType) gpu.DType {
	if stepDType == gpu.Float32 || leftDType == gpu.Float32 || rightDType == gpu.Float32 {
		return gpu.Float32
	}
	return gpu.Float16
}

func planCompareOp(step operators.Step, lType DataType, lShape []int64, rType DataType, rShape []int64) (outShape, gpuOutShape []int64, isInt32Mode, ok bool) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 || lType != rType {
		return nil, nil, false, false
	}
	switch lType {
	case Float32:
		isInt32Mode = false
	case Int64, Int32:
		isInt32Mode = true
	case Bool:
		if step.Operator != "Equal" {
			return nil, nil, false, false
		}
		isInt32Mode = true
	default:
		return nil, nil, false, false
	}
	if (len(lShape) > 0 && !validGPUShape(lShape)) || (len(rShape) > 0 && !validGPUShape(rShape)) {
		return nil, nil, false, false
	}
	var err error
	if outShape, err = tensor.BroadcastShape(lShape, rShape); err != nil || len(outShape) > 6 || (len(outShape) > 0 && !validGPUShape(outShape)) {
		return nil, nil, false, false
	}
	return outShape, nonEmptyGPUShape(outShape), isInt32Mode, true
}

func planLogicalBinaryOp(step operators.Step, lType DataType, lShape []int64, rType DataType, rShape []int64) (outShape, gpuOutShape []int64, ok bool) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 || lType != Bool || rType != Bool {
		return nil, nil, false
	}
	if (len(lShape) > 0 && !validGPUShape(lShape)) || (len(rShape) > 0 && !validGPUShape(rShape)) {
		return nil, nil, false
	}
	var err error
	if outShape, err = tensor.BroadcastShape(lShape, rShape); err != nil || len(outShape) > 6 || (len(outShape) > 0 && !validGPUShape(outShape)) {
		return nil, nil, false
	}
	return outShape, nonEmptyGPUShape(outShape), true
}

func planLogicalNotOp(step operators.Step, inType DataType, inShape []int64) (gpuOutShape []int64, ok bool) {
	if len(step.Inputs) < 1 || step.Inputs[0] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 || inType != Bool {
		return nil, false
	}
	if len(inShape) > 0 && !validGPUShape(inShape) {
		return nil, false
	}
	return nonEmptyGPUShape(inShape), true
}

func planGPUCastMode(inType, castTo DataType, inShape []int64, isGPUInt32 bool) (mode gpuCastMode, gpuOutShape []int64, ok bool) {
	if len(inShape) > 0 && !validGPUShape(inShape) {
		return gpuCastNone, nil, false
	}
	if isGPUInt32 && (inType == Bool || inType == Int64 || inType == Int32) {
		if castTo == Int64 || castTo == Int32 {
			return gpuCastAliasInt32, nonEmptyGPUShape(inShape), true
		}
		if castTo == Float32 {
			return gpuCastInt32ToFloat, nonEmptyGPUShape(inShape), true
		}
	}
	if inType == Float32 && (castTo == Int64 || castTo == Int32) {
		return gpuCastFloatToInt32, nonEmptyGPUShape(inShape), true
	}
	return gpuCastNone, nil, false
}

func planReduceSumInt32(e *evaluation, step operators.Step, inType DataType, inShape []int64, isGPUInt32 bool) (outShape []int64, reduceSteps []reduceSumStep, ok bool) {
	if step.Operator != "ReduceSum" || !isGPUInt32 || (inType != Int64 && inType != Int32 && inType != Bool) || len(inShape) == 0 || !validGPUShape(inShape) {
		return nil, nil, false
	}
	return planReduceSum(e, step, inShape)
}

func (m *metalEvaluation) skipForShapeMemo() bool {
	return m.shapeMemoRecording && m.plan.shapeMemo.isStepMemoized(m.stepPosition)
}

func (m *metalEvaluation) isGPUInt32Value(idx int) bool {
	return m.values[idx] != nil && (m.int64AsInt32[idx] || m.int32AsInt32[idx] || m.boolAsInt32[idx])
}

func (m *metalEvaluation) setBoolAsInt32Flags(outIdx int) {
	m.int32AsFloat32[outIdx], m.int32AsInt32[outIdx], m.int64AsFloat32[outIdx], m.int64AsInt32[outIdx], m.boolAsFloat32[outIdx], m.boolAsInt32[outIdx], m.dynQuantShifted[outIdx] = false, false, false, false, false, true, false
}

func (m *metalEvaluation) setInt32AsInt32Flags(outIdx int) {
	m.int32AsFloat32[outIdx], m.int32AsInt32[outIdx], m.int64AsFloat32[outIdx], m.int64AsInt32[outIdx], m.boolAsFloat32[outIdx], m.boolAsInt32[outIdx], m.dynQuantShifted[outIdx] = false, true, false, false, false, false, false
}

func (m *metalEvaluation) publishInt32Logical(e *evaluation, outIdx int, logicalType DataType, dst, root *gpu.Tensor, shape []int64) error {
	if err := e.checkValueShape(e.plan.values[outIdx], logicalType, shape, ErrInvalidModel); err != nil {
		m.releaseBuffer(root)
		return operationError("run", err, e.plan.values[outIdx].Name)
	}
	m.values[outIdx], m.roots[outIdx], m.shapes[outIdx] = dst, root, shape
	switch logicalType {
	case Bool:
		m.setBoolAsInt32Flags(outIdx)
	case Int32:
		m.setInt32AsInt32Flags(outIdx)
	default:
		m.setInt64AsInt32Flags(outIdx)
	}
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) finishBoolInt32Download(e *evaluation, valueIndex int, shape []int64, i32Vals []int32) error {
	bt, err := newBoolTensor(shape, int32SliceToBool(i32Vals))
	if err != nil {
		return err
	}
	e.storage.setExt(valueIndex, extValue{bools: bt})
	m.stats.HostDownloads++
	return nil
}

func (m *metalEvaluation) finishInt32DirectDownload(e *evaluation, valueIndex int, shape []int64, i32Vals []int32) error {
	st, err := newScalarTensor(Int32, shape, i32Vals)
	if err != nil {
		return err
	}
	e.storage.setExt(valueIndex, extValue{int32s: st})
	m.stats.HostDownloads++
	return nil
}

func (m *metalEvaluation) uploadOpInt32(shape []int64, vals []int32) (out, root *gpu.Tensor, err error) {
	if m.testOps != nil && m.testOps.uploadInt32 != nil {
		return m.testOps.uploadInt32(shape, vals)
	}
	if out, root, err = m.acquireUploadBufferForDType(gpu.Int32, shape); err != nil {
		return nil, nil, fmt.Errorf("allocate Metal int32 upload buffer: %w", err)
	}
	if err = out.UploadInt32(vals); err != nil {
		m.releaseBuffer(root)
		return nil, nil, fmt.Errorf("upload host int32 tensor to Metal: %w", err)
	}
	return out, root, nil
}

func (m *metalEvaluation) allocOpScopeDst(dtype gpu.DType, shape []int64, op string) (dst, root *gpu.Tensor, err error) {
	if dst, root, err = m.acquireOpBuffer(dtype, shape); err != nil {
		return nil, nil, fmt.Errorf("allocate Metal %s destination: %w", op, err)
	}
	if err = m.ensureOpScope(); err != nil {
		m.releaseBuffer(root)
		return nil, nil, err
	}
	return dst, root, nil
}

func (m *metalEvaluation) encodeInt32ScopeOp(op string, inputs []*gpu.Tensor, dst *gpu.Tensor, axis int) error {
	if m.testOps != nil && m.testOps.encodeInt32Op != nil {
		return m.testOps.encodeInt32Op(op, inputs, dst, axis)
	}
	switch op {
	case "Greater":
		return m.scope.Greater(inputs[0], inputs[1], dst)
	case "GreaterOrEqual":
		return m.scope.GreaterOrEqual(inputs[0], inputs[1], dst)
	case "Less":
		return m.scope.Less(inputs[0], inputs[1], dst)
	case "LessOrEqual":
		return m.scope.LessOrEqual(inputs[0], inputs[1], dst)
	case "Equal":
		return m.scope.Equal(inputs[0], inputs[1], dst)
	case "And":
		return m.scope.LogicalAnd(inputs[0], inputs[1], dst)
	case "Or":
		return m.scope.LogicalOr(inputs[0], inputs[1], dst)
	case "Not":
		return m.scope.LogicalNot(inputs[0], dst)
	case "Cast":
		return m.scope.Cast(inputs[0], dst)
	case "Copy":
		return m.scope.Copy(inputs[0], dst)
	default:
		return m.scope.ReduceSum(inputs[0], dst, axis)
	}
}

func (m *metalEvaluation) ensureBoolAsInt32(e *evaluation, valueIndex int) (out *gpu.Tensor, ok bool, err error) {
	if m.values[valueIndex] != nil {
		return m.values[valueIndex], m.boolAsInt32[valueIndex], nil
	}
	if e.storage.ext == nil || e.storage.ext[valueIndex].bools == nil {
		return nil, false, nil
	}
	bt := e.storage.ext[valueIndex].bools
	shape := bt.shapeCopy()
	if len(shape) > 0 && !validGPUShape(shape) {
		return nil, false, nil
	}
	var root *gpu.Tensor
	if out, root, err = m.uploadOpInt32(normalizeUploadShape(shape), boolSliceAsInt32(bt.values)); err != nil {
		return nil, false, err
	}
	m.values[valueIndex], m.roots[valueIndex], m.shapes[valueIndex] = out, root, shape
	m.setBoolAsInt32Flags(valueIndex)
	m.stats.HostUploads++
	return out, true, nil
}

func (m *metalEvaluation) tryCompare(e *evaluation, step operators.Step) (handled bool, err error) {
	if m.skipForShapeMemo() {
		return false, nil
	}
	lIdx, rIdx, outIdx := step.Inputs[0], step.Inputs[1], step.Outputs[0]
	lType, lShape := m.valueMeta(e, lIdx)
	rType, rShape := m.valueMeta(e, rIdx)
	outShape, gpuOutShape, isInt32Mode, ok := planCompareOp(step, lType, lShape, rType, rShape)
	if !ok || (m.values[lIdx] == nil && m.values[rIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[outIdx]) {
		return false, nil
	}
	var left, right, lTmp, rTmp *gpu.Tensor
	defer func() { m.releaseBuffer(lTmp); m.releaseBuffer(rTmp) }()
	if isInt32Mode {
		ensureFn := m.ensureIntAsInt32
		if lType == Bool {
			ensureFn = m.ensureBoolAsInt32
		}
		if left, ok, err = ensureFn(e, lIdx); err != nil || !ok {
			return err != nil, err
		}
		if right, ok, err = ensureFn(e, rIdx); err != nil || !ok {
			return err != nil, err
		}
	} else {
		if left, err = m.ensureOpDevice(e, lIdx); err != nil {
			return true, err
		}
		if right, err = m.ensureOpDevice(e, rIdx); err != nil {
			return true, err
		}
		target := metalCompareFloatDType(m.stepActivationDType(step.Index), left.DType(), right.DType())
		if left, lTmp, err = m.ensureOpDType(left, target); err != nil {
			return true, err
		}
		if right, rTmp, err = m.ensureOpDType(right, target); err != nil {
			return true, err
		}
	}
	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}
	dst, dstRoot, err := m.allocOpScopeDst(gpu.Int32, gpuOutShape, step.Operator)
	if err != nil {
		return true, err
	}
	if err = m.encodeInt32ScopeOp(step.Operator, []*gpu.Tensor{left, right}, dst, 0); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
	}
	return true, m.publishInt32Logical(e, outIdx, Bool, dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryLogical(e *evaluation, step operators.Step) (handled bool, err error) {
	if m.skipForShapeMemo() {
		return false, nil
	}
	var outShape, gpuOutShape []int64
	var ok bool
	outIdx := step.Outputs[0]
	var inputs []*gpu.Tensor
	if step.Operator == "Not" {
		inIdx := step.Inputs[0]
		inType, inShape := m.valueMeta(e, inIdx)
		if gpuOutShape, ok = planLogicalNotOp(step, inType, inShape); !ok || (m.values[inIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[outIdx]) {
			return false, nil
		}
		in, ok, err := m.ensureBoolAsInt32(e, inIdx)
		if err != nil || !ok {
			return err != nil, err
		}
		outShape, inputs = inShape, []*gpu.Tensor{in}
	} else {
		lIdx, rIdx := step.Inputs[0], step.Inputs[1]
		lType, lShape := m.valueMeta(e, lIdx)
		rType, rShape := m.valueMeta(e, rIdx)
		if outShape, gpuOutShape, ok = planLogicalBinaryOp(step, lType, lShape, rType, rShape); !ok || (m.values[lIdx] == nil && m.values[rIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[outIdx]) {
			return false, nil
		}
		left, ok, err := m.ensureBoolAsInt32(e, lIdx)
		if err != nil || !ok {
			return err != nil, err
		}
		right, ok, err := m.ensureBoolAsInt32(e, rIdx)
		if err != nil || !ok {
			return err != nil, err
		}
		inputs = []*gpu.Tensor{left, right}
	}
	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}
	dst, dstRoot, err := m.allocOpScopeDst(gpu.Int32, gpuOutShape, step.Operator)
	if err != nil {
		return true, err
	}
	if err = m.encodeInt32ScopeOp(step.Operator, inputs, dst, 0); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
	}
	return true, m.publishInt32Logical(e, outIdx, Bool, dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryCastGPUInt32(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx, outIdx := step.Inputs[0], step.Outputs[0]
	inType, inShape := m.valueMeta(e, inIdx)
	mode, gpuOutShape, ok := planGPUCastMode(inType, step.CastTo, inShape, m.isGPUInt32Value(inIdx))
	if !ok {
		return false, nil
	}
	if mode == gpuCastAliasInt32 {
		return true, m.publishLogicalAlias(e, outIdx, inIdx, m.values[inIdx], step.CastTo, inShape)
	}
	if mode == gpuCastFloatToInt32 && m.values[inIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[outIdx] {
		return false, nil
	}
	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}
	input := m.values[inIdx]
	dstDType := gpu.Int32
	if mode == gpuCastInt32ToFloat {
		dstDType = m.stepActivationDType(step.Index)
	} else if input, err = m.ensureOpDevice(e, inIdx); err != nil {
		return true, err
	}
	dst, dstRoot, err := m.allocOpScopeDst(dstDType, gpuOutShape, "Cast")
	if err != nil {
		return true, err
	}
	if err = m.encodeInt32ScopeOp("Cast", []*gpu.Tensor{input}, dst, 0); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Cast: %w", err)
	}
	if mode == gpuCastInt32ToFloat {
		return true, m.publishGPUValue(e, outIdx, dst, dstRoot, inShape)
	}
	return true, m.publishInt32Logical(e, outIdx, step.CastTo, dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryReduceSumInt32(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx := step.Inputs[0]
	inType, inShape := m.valueMeta(e, inIdx)
	outShape, reduceSteps, ok := planReduceSumInt32(e, step, inType, inShape, m.isGPUInt32Value(inIdx))
	if !ok {
		return false, nil
	}
	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}
	if err = m.ensureOpScope(); err != nil {
		return true, err
	}
	cur := m.values[inIdx]
	var curRoot *gpu.Tensor
	for _, rs := range reduceSteps {
		next, nextRoot, err := m.acquireOpBuffer(gpu.Int32, rs.nextShape)
		if err != nil {
			m.releaseBuffer(curRoot)
			return true, fmt.Errorf("allocate Metal ReduceSum destination: %w", err)
		}
		op := "ReduceSum"
		if rs.axis < 0 {
			op = "Copy"
		}
		if err = m.encodeInt32ScopeOp(op, []*gpu.Tensor{cur}, next, rs.axis); err != nil {
			m.releaseBuffer(curRoot)
			m.releaseBuffer(nextRoot)
			return true, fmt.Errorf("encode Metal ReduceSum: %w", err)
		}
		m.releaseBuffer(curRoot)
		cur, curRoot = next, nextRoot
	}
	return true, m.publishInt32Logical(e, step.Outputs[0], inType, cur, curRoot, outShape)
}
