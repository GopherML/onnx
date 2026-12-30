package onnx

import (
	"fmt"
	"math"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func resolveGridSampleConfig(mode, paddingMode string) (gm gpu.GridSampleMode, pm gpu.GridSamplePaddingMode, ok bool) {
	switch mode {
	case "", "bilinear", "linear":
		gm = gpu.GridSampleBilinear
	case "nearest":
		gm = gpu.GridSampleNearest
	default:
		return 0, 0, false
	}
	switch paddingMode {
	case "", "zeros":
		pm = gpu.GridSamplePadZeros
	case "border":
		pm = gpu.GridSamplePadBorder
	case "reflection":
		pm = gpu.GridSamplePadReflection
	default:
		return 0, 0, false
	}
	return gm, pm, true
}

func planGridSample(step operators.Step, xType DataType, xShape []int64, gType DataType, gShape []int64) (outShape []int64, gm gpu.GridSampleMode, pm gpu.GridSamplePaddingMode, ok bool) {
	if len(step.Inputs) < 2 || len(step.Outputs) == 0 || step.Outputs[0] < 0 || xType != Float32 || gType != Float32 || !validGPUShape(xShape) || !validGPUShape(gShape) {
		return nil, 0, 0, false
	}
	outShape, err := operators.ResolveGridSampleShape(xShape, gShape)
	if err != nil || !validGPUShape(outShape) {
		return nil, 0, 0, false
	}
	gm, pm, ok = resolveGridSampleConfig(step.GridSampleMode, step.GridSamplePaddingMode)
	return outShape, gm, pm, ok
}

func planTopK(step operators.Step, inType DataType, inShape []int64, kTensor *tensor.Tensor) (outShape []int64, axis, k int, largest, sorted, ok bool) {
	if len(step.Inputs) < 2 || len(step.Outputs) < 2 || step.Outputs[0] < 0 || step.Outputs[1] < 0 || inType != Float32 || len(inShape) == 0 || !validGPUShape(inShape) || kTensor == nil || kTensor.DataType() != Int64 || kTensor.Len() != 1 {
		return nil, 0, 0, false, false, false
	}
	kVals, err := kTensor.Int64Values()
	if err != nil || len(kVals) != 1 || kVals[0] < 1 {
		return nil, 0, 0, false, false, false
	}
	if outShape, axis, err = operators.ResolveTopKShape(inShape, int64(step.Axis), kVals[0]); err != nil || !validGPUShape(outShape) {
		return nil, 0, 0, false, false, false
	}
	return outShape, axis, int(kVals[0]), step.TopKLargest, step.TopKSorted, true
}

func planGatherElements(step operators.Step, dataType DataType, dataShape []int64, idxType DataType, idxShape []int64, idxIsGPUInt32 bool) (outShape []int64, axis int, ok bool) {
	if len(step.Inputs) < 2 || len(step.Outputs) == 0 || step.Outputs[0] < 0 || dataType != Float32 || (idxType != Int64 && idxType != Int32) || !idxIsGPUInt32 || len(dataShape) < 1 || len(dataShape) > 6 || !validGPUShape(dataShape) || !validGPUShape(idxShape) {
		return nil, 0, false
	}
	outShape, axis, err := operators.ResolveGatherElementsShape(dataShape, idxShape, int64(step.Axis))
	if err != nil || !validGPUShape(outShape) {
		return nil, 0, false
	}
	for d := range dataShape {
		if d != axis && idxShape[d] > dataShape[d] {
			return nil, 0, false
		}
	}
	return outShape, axis, true
}

func planTileGPU(inType DataType, inShape []int64, repTensor *tensor.Tensor, isGPUInt32 bool) (outShape, repeats []int64, ok bool) {
	supportedType := inType == Float32 || inType == Int32 || (inType == Int64 && isGPUInt32)
	if !supportedType || len(inShape) < 1 || len(inShape) > 6 || !validGPUShape(inShape) || repTensor == nil || repTensor.DataType() != Int64 || repTensor.Rank() != 1 {
		return nil, nil, false
	}
	repeats, err := repTensor.Int64Values()
	if err != nil {
		return nil, nil, false
	}
	for _, r := range repeats {
		if r < 1 {
			return nil, nil, false
		}
	}
	if outShape, err = operators.ResolveTileShape(inShape, repeats); err != nil || !validGPUShape(outShape) {
		return nil, nil, false
	}
	return outShape, repeats, true
}

func int32SliceToInt64(src []int32) []int64 {
	out := make([]int64, len(src))
	for i, v := range src {
		out[i] = int64(v)
	}
	return out
}

func allRepeatsOne(repeats []int64) bool {
	for _, r := range repeats {
		if r != 1 {
			return false
		}
	}
	return true
}

func (m *metalEvaluation) finishInt32IndexDownload(e *evaluation, valueIndex int, shape []int64, i32Vals []int32) (*tensor.Tensor, error) {
	out, err := tensor.FromInt64(shape, int32SliceToInt64(i32Vals))
	if err != nil {
		return nil, err
	}
	e.storage.values[valueIndex] = out
	m.stats.HostDownloads++
	return out, nil
}

func (m *metalEvaluation) setInt64AsInt32Flags(outIdx int) {
	m.int32AsFloat32[outIdx], m.int32AsInt32[outIdx], m.int64AsFloat32[outIdx], m.int64AsInt32[outIdx], m.boolAsFloat32[outIdx], m.boolAsInt32[outIdx], m.dynQuantShifted[outIdx] = false, false, false, true, false, false, false
}

func (m *metalEvaluation) publishInt64AsInt32(e *evaluation, outIdx int, dst, root *gpu.Tensor, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], Int64, shape, ErrInvalidModel); err != nil {
		m.releaseBuffer(root)
		return operationError("run", err, e.plan.values[outIdx].Name)
	}
	m.values[outIdx], m.roots[outIdx], m.shapes[outIdx] = dst, root, shape
	m.setInt64AsInt32Flags(outIdx)
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) publishInt64AsInt32Alias(e *evaluation, outIdx, inIdx int, view *gpu.Tensor, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], Int64, shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[outIdx].Name)
	}
	m.values[outIdx], m.shapes[outIdx] = view, shape
	m.setInt64AsInt32Flags(outIdx)
	e.storage.values[outIdx] = nil
	m.bindAlias(outIdx, inIdx)
	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) prepareTypedInput(e *evaluation, idx int, target gpu.DType) (t, tmpRoot *gpu.Tensor, err error) {
	if t, err = m.ensureDeviceInput(e, idx); err != nil {
		return nil, nil, err
	}
	return m.ensureDType(t, target)
}

func (m *metalEvaluation) allocScopeDst(dtype gpu.DType, shape []int64, op string) (dst, root *gpu.Tensor, err error) {
	if dst, root, err = m.acquireBufferForDType(dtype, shape); err != nil {
		return nil, nil, fmt.Errorf("allocate Metal %s destination: %w", op, err)
	}
	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(root)
		return nil, nil, err
	}
	return dst, root, nil
}

func (m *metalEvaluation) execTypedScopeOp(e *evaluation, stepIndex, outIdx int, outShape []int64, inputIndices []int, asInt32 bool, op string, encode func(inputs []*gpu.Tensor, dst *gpu.Tensor) error) (handled bool, err error) {
	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}
	target := m.stepActivationDType(stepIndex)
	if asInt32 {
		target = gpu.Int32
	}
	inputs := make([]*gpu.Tensor, len(inputIndices))
	tmps := make([]*gpu.Tensor, 0, len(inputIndices))
	defer func() {
		for _, tmp := range tmps {
			m.releaseBuffer(tmp)
		}
	}()
	for i, idx := range inputIndices {
		var tmp *gpu.Tensor
		if inputs[i], tmp, err = m.prepareTypedInput(e, idx, target); err != nil {
			return true, err
		}
		tmps = append(tmps, tmp)
	}
	dst, dstRoot, err := m.allocScopeDst(target, outShape, op)
	if err != nil {
		return true, err
	}
	if err = encode(inputs, dst); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal %s: %w", op, err)
	}
	if asInt32 {
		return true, m.publishInt64AsInt32(e, outIdx, dst, dstRoot, outShape)
	}
	return true, m.publishGPUValue(e, outIdx, dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryGridSample(e *evaluation, step operators.Step) (handled bool, err error) {
	xType, xShape := m.valueMeta(e, step.Inputs[0])
	gType, gShape := m.valueMeta(e, step.Inputs[1])
	outShape, gm, pm, ok := planGridSample(step, xType, xShape, gType, gShape)
	if !ok {
		return false, nil
	}
	return m.execTypedScopeOp(e, step.Index, step.Outputs[0], outShape, step.Inputs[:2], false, "GridSample", func(in []*gpu.Tensor, dst *gpu.Tensor) error {
		return m.scope.GridSample2D(in[0], in[1], dst, gm, pm, step.GridSampleAlignCorners)
	})
}

func (m *metalEvaluation) ensureIntAsInt32(e *evaluation, valueIndex int) (out *gpu.Tensor, ok bool, err error) {
	if m.values[valueIndex] != nil {
		return m.values[valueIndex], m.int64AsInt32[valueIndex] || m.int32AsInt32[valueIndex], nil
	}

	var (
		shape   []int64
		i32Vals []int32
		isInt64 bool
	)

	if host := e.storage.values[valueIndex]; host != nil && host.DataType() == Int64 {
		isInt64 = true
		shape = host.Shape()
		if len(shape) > 0 && !validGPUShape(shape) {
			return nil, false, nil
		}
		var i64Vals []int64
		if i64Vals, err = host.Int64Values(); err != nil {
			return nil, false, nil
		}
		i32Vals = make([]int32, len(i64Vals))
		for i, v := range i64Vals {
			if v < math.MinInt32 || v > math.MaxInt32 {
				return nil, false, nil
			}
			i32Vals[i] = int32(v)
		}
	} else if e.storage.ext != nil && e.storage.ext[valueIndex].int32s != nil {
		it := e.storage.ext[valueIndex].int32s
		shape = it.shapeCopy()
		if len(shape) > 0 && !validGPUShape(shape) {
			return nil, false, nil
		}
		i32Vals = it.values
	} else {
		return nil, false, nil
	}

	uploadShape := normalizeUploadShape(shape)
	var root *gpu.Tensor
	if out, root, err = m.acquireUploadBufferForDType(gpu.Int32, uploadShape); err != nil {
		return nil, false, fmt.Errorf("allocate Metal int32 index buffer: %w", err)
	}
	if err = out.UploadInt32(i32Vals); err != nil {
		m.releaseBuffer(root)
		return nil, false, fmt.Errorf("upload host int32 indices to Metal: %w", err)
	}

	m.values[valueIndex] = out
	m.roots[valueIndex] = root
	m.shapes[valueIndex] = shape
	if isInt64 {
		m.setInt64AsInt32Flags(valueIndex)
	} else {
		m.setInt32AsInt32Flags(valueIndex)
	}
	m.stats.HostUploads++
	return out, true, nil
}

func (m *metalEvaluation) tryGatherElements(e *evaluation, step operators.Step) (handled bool, err error) {
	dataIdx, idxIdx := step.Inputs[0], step.Inputs[1]
	dataType, dataShape := m.valueMeta(e, dataIdx)
	idxType, idxShape := m.valueMeta(e, idxIdx)
	idxIsGPUInt32 := m.values[idxIdx] != nil && (m.int64AsInt32[idxIdx] || m.values[idxIdx].DType() == gpu.Int32)
	if !idxIsGPUInt32 && m.values[idxIdx] == nil && (idxType == Int64 || idxType == Int32) {
		if _, _, eligible := planGatherElements(step, dataType, dataShape, idxType, idxShape, true); eligible {
			var ok bool
			if _, ok, err = m.ensureIntAsInt32(e, idxIdx); err != nil {
				return true, err
			}
			idxIsGPUInt32 = ok
		}
	}
	outShape, axis, ok := planGatherElements(step, dataType, dataShape, idxType, idxShape, idxIsGPUInt32)
	if !ok {
		return false, nil
	}
	return m.execTypedScopeOp(e, step.Index, step.Outputs[0], outShape, step.Inputs[:1], false, "GatherElements", func(in []*gpu.Tensor, dst *gpu.Tensor) error {
		return m.scope.GatherElements(in[0], m.values[idxIdx], dst, axis)
	})
}

func (m *metalEvaluation) tryTopK(e *evaluation, step operators.Step) (handled bool, err error) {
	inType, inShape := m.valueMeta(e, step.Inputs[0])
	outShape, axis, k, largest, sorted, ok := planTopK(step, inType, inShape, e.storage.values[step.Inputs[1]])
	if !ok {
		return false, nil
	}
	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}
	target := m.stepActivationDType(step.Index)
	src, srcTmp, err := m.prepareTypedInput(e, step.Inputs[0], target)
	if err != nil {
		return true, err
	}
	defer m.releaseBuffer(srcTmp)
	valsDst, valsRoot, err := m.allocScopeDst(target, outShape, "TopK values")
	if err != nil {
		return true, err
	}
	idxDst, idxRoot, err := m.allocScopeDst(gpu.Int32, outShape, "TopK indices")
	if err == nil {
		err = m.scope.TopK(src, valsDst, idxDst, axis, k, largest, sorted)
		if err == nil {
			err = m.publishGPUValueRecord(e, step.Outputs[0], valsDst, valsRoot, outShape)
		}
	}
	if err != nil {
		m.releaseBuffer(valsRoot)
		m.releaseBuffer(idxRoot)
		return true, fmt.Errorf("encode Metal TopK: %w", err)
	}
	return true, m.publishInt64AsInt32(e, step.Outputs[1], idxDst, idxRoot, outShape)
}
