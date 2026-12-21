package onnx

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newDynamicQuantCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *dynamicQuantCall, err error) {
	return newDynamicQuantCallWithPrepared(step, inputs, extInputs, nil, limits)
}

func newDynamicQuantCallWithPrepared(
	step operators.Step,
	inputs []*tensor.Tensor,
	extInputs []extValue,
	prepared *preparedQuantWeight,
	limits Limits,
) (out *dynamicQuantCall, err error) {
	var c dynamicQuantCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.prepared = prepared

	switch step.Operator {
	case "DynamicQuantizeLinear":
		err = c.planDynamicQuantize(limits)
	case "MatMulInteger":
		err = c.planMatMulInteger(limits)
	case "ConvInteger":
		err = c.planConvInteger(limits)
	default:
		return nil, fmt.Errorf("%w: dynamic quant operator %q unsupported", ErrUnsupported, step.Operator)
	}

	if err != nil {
		return nil, err
	}

	return &c, nil
}

// dynamicQuantCall validates and executes DynamicQuantizeLinear, MatMulInteger,
// and ConvInteger with exact integer accumulation and ONNX round-to-even rules.
type dynamicQuantCall struct {
	step        operators.Step
	inputs      []*tensor.Tensor
	extInputs   []extValue
	prepared    *preparedQuantWeight
	outShapes   [][]int64
	bytes       []int64
	workspace   int64
	elements    int64
	aType       DataType
	bType       DataType
	hasAZP      bool
	hasBZP      bool
	aShape      []int64
	bShape      []int64
	outBatch    []int64
	aBatch      []int64
	bBatch      []int64
	mDim        int64
	kDim        int64
	nDim        int64
	leftVector  bool
	rightVector bool
	conv        tensor.Conv2DConfig
}

func (c *dynamicQuantCall) planDynamicQuantize(limits Limits) (err error) {
	if len(c.inputs) != 1 {
		return fmt.Errorf("%w: DynamicQuantizeLinear requires 1 input", ErrInvalidModel)
	}

	xType, xShape, xBytes := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	if xType != Float32 {
		return fmt.Errorf("%w: DynamicQuantizeLinear x must be float32", ErrInvalidModel)
	}

	if err = validateRankAndDims("DynamicQuantizeLinear", xShape, limits); err != nil {
		return err
	}

	var (
		elements int64
		yBytes   int64
	)

	if elements, yBytes, err = validateShape(xShape, Uint8); err != nil {
		return fmt.Errorf("%w: DynamicQuantizeLinear output: %w", ErrLimit, err)
	}

	if yBytes > limits.MaxTensorBytes || limits.MaxTensorBytes < 4 {
		return fmt.Errorf("%w: DynamicQuantizeLinear output bytes exceeds limit %d", ErrLimit, limits.MaxTensorBytes)
	}

	c.elements = elements
	c.outShapes = [][]int64{slices.Clone(xShape), nil, nil}
	c.bytes = []int64{yBytes, 4, 1}
	if elements > 0 {
		c.workspace = xBytes
	}

	return nil
}

func (c *dynamicQuantCall) planMatMulInteger(limits Limits) (err error) {
	if len(c.inputs) < 2 || len(c.inputs) > 4 {
		return fmt.Errorf("%w: MatMulInteger requires 2 to 4 inputs", ErrInvalidModel)
	}

	aType, aShape, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	if aType != Uint8 && aType != Int8 {
		return fmt.Errorf("%w: MatMulInteger A dtype %v must be uint8 or int8", ErrInvalidModel, aType)
	}

	bType, bShape, _ := valueSlotMeta(c.inputs[1], extAt(c.extInputs, 1))
	if bType != Uint8 && bType != Int8 {
		return fmt.Errorf("%w: MatMulInteger B dtype %v must be uint8 or int8", ErrInvalidModel, bType)
	}

	if len(aShape) == 0 || len(bShape) == 0 {
		return fmt.Errorf("%w: MatMulInteger inputs must have rank >= 1", ErrInvalidModel)
	}

	leftVector := len(aShape) == 1
	rightVector := len(bShape) == 1
	aPadded := aShape
	if leftVector {
		aPadded = []int64{1, aShape[0]}
	}

	bPadded := bShape
	if rightVector {
		bPadded = []int64{bShape[0], 1}
	}

	kA := aPadded[len(aPadded)-1]
	kB := bPadded[len(bPadded)-2]
	if kA != kB {
		return fmt.Errorf("%w: MatMulInteger contraction dimensions %d and %d differ", ErrInvalidModel, kA, kB)
	}

	mDim := aPadded[len(aPadded)-2]
	nDim := bPadded[len(bPadded)-1]

	hasAZP := len(c.inputs) > 2 && (c.inputs[2] != nil || !extAt(c.extInputs, 2).isZero())
	var aZPBytes int64
	if hasAZP {
		aZPType, aZPShape, bytes := valueSlotMeta(c.inputs[2], extAt(c.extInputs, 2))
		if aZPType != aType {
			return fmt.Errorf("%w: MatMulInteger a_zero_point dtype %v differs from A dtype %v", ErrInvalidModel, aZPType, aType)
		}

		if err = validateMatMulZPShape("a_zero_point", aZPShape, len(aShape), mDim); err != nil {
			return err
		}

		aZPBytes = bytes
	}

	hasBZP := len(c.inputs) > 3 && (c.inputs[3] != nil || !extAt(c.extInputs, 3).isZero())
	var bZPBytes int64
	if hasBZP {
		bZPType, bZPShape, bytes := valueSlotMeta(c.inputs[3], extAt(c.extInputs, 3))
		if bZPType != bType {
			return fmt.Errorf("%w: MatMulInteger b_zero_point dtype %v differs from B dtype %v", ErrInvalidModel, bZPType, bType)
		}

		if err = validateMatMulZPShape("b_zero_point", bZPShape, len(bShape), nDim); err != nil {
			return err
		}

		bZPBytes = bytes
	}

	aBatch := aPadded[:len(aPadded)-2]
	bBatch := bPadded[:len(bPadded)-2]
	var outBatch []int64
	if outBatch, err = operators.ResolveBroadcastShape(aBatch, bBatch); err != nil {
		return fmt.Errorf("%w: MatMulInteger batch broadcast: %w", ErrInvalidModel, err)
	}

	outShape := make([]int64, 0, len(outBatch)+2)
	outShape = append(outShape, outBatch...)
	if !leftVector {
		outShape = append(outShape, mDim)
	}

	if !rightVector {
		outShape = append(outShape, nDim)
	}

	if err = validateRankAndDims("MatMulInteger", outShape, limits); err != nil {
		return err
	}

	var (
		elements int64
		outBytes int64
	)

	if elements, outBytes, err = validateShape(outShape, Int32); err != nil {
		return fmt.Errorf("%w: MatMulInteger output: %w", ErrLimit, err)
	}

	if outBytes > limits.MaxTensorBytes {
		return fmt.Errorf("%w: MatMulInteger output bytes %d exceeds limit %d", ErrLimit, outBytes, limits.MaxTensorBytes)
	}

	if c.prepared != nil && (c.prepared.operator != "MatMulInteger" || c.prepared.dataType != bType || c.prepared.kDim != int(kA) || c.prepared.nDim != int(nDim)) {
		c.prepared = nil
	}

	var workspace int64
	if elements > 0 && kA > 0 {
		rowScratch, scratchErr := checkedScratch(kA, 4*int64(runtime.GOMAXPROCS(0)))
		if scratchErr != nil {
			return scratchErr
		}

		if c.prepared != nil {
			aTotalM := mDim
			for _, dim := range outBatch {
				if dim > math.MaxInt64/max(aTotalM, 1) {
					aTotalM = mDim
					break
				}

				aTotalM *= dim
			}

			aBlocks := (aTotalM + quantGemmTile - 1) / quantGemmTile
			if aBlocks <= math.MaxInt64/(kA*quantGemmTile*2) {
				aPackedBytes := aBlocks * kA * quantGemmTile * 2
				if aPackedBytes > rowScratch {
					rowScratch = aPackedBytes
				}
			}
		}

		if workspace, err = sumScratch(rowScratch, aZPBytes, bZPBytes); err != nil {
			return err
		}
	}

	c.aType = aType
	c.bType = bType
	c.hasAZP = hasAZP
	c.hasBZP = hasBZP
	c.aShape = aShape
	c.bShape = bShape
	c.outBatch = outBatch
	c.aBatch = aBatch
	c.bBatch = bBatch
	c.mDim = mDim
	c.kDim = kA
	c.nDim = nDim
	c.leftVector = leftVector
	c.rightVector = rightVector
	c.elements = elements
	c.outShapes = [][]int64{outShape}
	c.bytes = []int64{outBytes}
	c.workspace = workspace
	return nil
}

func (c *dynamicQuantCall) planConvInteger(limits Limits) (err error) {
	if len(c.inputs) < 2 || len(c.inputs) > 4 {
		return fmt.Errorf("%w: ConvInteger requires 2 to 4 inputs", ErrInvalidModel)
	}

	xType, xShape, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	if xType != Uint8 && xType != Int8 {
		return fmt.Errorf("%w: ConvInteger x dtype %v must be uint8 or int8", ErrInvalidModel, xType)
	}

	wType, wShape, _ := valueSlotMeta(c.inputs[1], extAt(c.extInputs, 1))
	if wType != Uint8 && wType != Int8 {
		return fmt.Errorf("%w: ConvInteger w dtype %v must be uint8 or int8", ErrInvalidModel, wType)
	}

	var outShape []int64
	if outShape, c.conv, _, err = c.step.CNN.Shape("ConvInteger", [][]int64{xShape, wShape}); err != nil {
		return fmt.Errorf("%w: ConvInteger shape: %w", ErrInvalidModel, err)
	}

	hasXZP := len(c.inputs) > 2 && (c.inputs[2] != nil || !extAt(c.extInputs, 2).isZero())
	if hasXZP {
		xzpType, xzpShape, _ := valueSlotMeta(c.inputs[2], extAt(c.extInputs, 2))
		if xzpType != xType {
			return fmt.Errorf("%w: ConvInteger x_zero_point dtype %v differs from x dtype %v", ErrInvalidModel, xzpType, xType)
		}

		if len(xzpShape) > 1 || (len(xzpShape) == 1 && xzpShape[0] != 1) {
			return fmt.Errorf("%w: ConvInteger x_zero_point must be scalar", ErrInvalidModel)
		}
	}

	hasWZP := len(c.inputs) > 3 && (c.inputs[3] != nil || !extAt(c.extInputs, 3).isZero())
	if hasWZP {
		wzpType, wzpShape, _ := valueSlotMeta(c.inputs[3], extAt(c.extInputs, 3))
		if wzpType != wType {
			return fmt.Errorf("%w: ConvInteger w_zero_point dtype %v differs from w dtype %v", ErrInvalidModel, wzpType, wType)
		}

		if len(wzpShape) > 1 || (len(wzpShape) == 1 && wzpShape[0] != 1 && wzpShape[0] != wShape[0]) {
			return fmt.Errorf("%w: ConvInteger w_zero_point shape %v incompatible with weights %v", ErrInvalidModel, wzpShape, wShape)
		}
	}

	if err = validateRankAndDims("ConvInteger", outShape, limits); err != nil {
		return err
	}

	var (
		elements int64
		outBytes int64
	)

	if elements, outBytes, err = validateShape(outShape, Int32); err != nil {
		return fmt.Errorf("%w: ConvInteger output: %w", ErrLimit, err)
	}

	if outBytes > limits.MaxTensorBytes {
		return fmt.Errorf("%w: ConvInteger output bytes %d exceeds limit %d", ErrLimit, outBytes, limits.MaxTensorBytes)
	}

	outPerGroup := wShape[0] / c.conv.Groups
	if c.prepared != nil && (c.prepared.operator != "ConvInteger" || c.prepared.dataType != wType || c.prepared.groups != int(c.conv.Groups) || c.prepared.mDim != int(outPerGroup)) {
		c.prepared = nil
	}

	var workspace int64
	if elements > 0 {
		xElems, _, xErr := validateShape(xShape, Uint8)
		if xErr != nil {
			return fmt.Errorf("%w: ConvInteger input scratch: %w", ErrLimit, xErr)
		}

		var xScratch int64
		if xScratch, err = checkedScratch(xElems, 2); err != nil {
			return fmt.Errorf("%w: ConvInteger input scratch: %w", ErrLimit, err)
		}

		var colScratch int64
		isPW := isConvIntegerPointwise(xShape, wShape, outShape, c.conv)
		if !isPW && outPerGroup > 1 {
			kDim := wShape[1] * wShape[2]
			outSpatial := outShape[2]
			if len(xShape) == 4 {
				kDim *= wShape[3]
				outSpatial *= outShape[3]
			}

			var colElems int64
			if colElems, err = checkedScratch(kDim, outSpatial); err != nil {
				return fmt.Errorf("%w: ConvInteger im2col scratch: %w", ErrLimit, err)
			}

			if colScratch, err = checkedScratch(colElems, 2); err != nil {
				return fmt.Errorf("%w: ConvInteger im2col scratch: %w", ErrLimit, err)
			}
		}

		var wScratch int64
		if c.prepared == nil {
			if packedElems, ok := quantConvPackedElems(c.step, wShape); ok {
				if wScratch, err = checkedScratch(packedElems, 2); err != nil {
					return fmt.Errorf("%w: ConvInteger weight scratch: %w", ErrLimit, err)
				}
			}
		}

		if workspace, err = sumScratch(xScratch, colScratch, wScratch); err != nil {
			return err
		}
	}

	c.aType = xType
	c.bType = wType
	c.hasAZP = hasXZP
	c.hasBZP = hasWZP
	c.aShape = xShape
	c.bShape = wShape
	c.elements = elements
	c.outShapes = [][]int64{outShape}
	c.bytes = []int64{outBytes}
	c.workspace = workspace
	return nil
}

func (c *dynamicQuantCall) run(ctx context.Context) (outputs []*tensor.Tensor, extOutputs []extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, nil, err
	}

	switch c.step.Operator {
	case "DynamicQuantizeLinear":
		return c.runDynamicQuantize(ctx)
	case "MatMulInteger":
		return c.runMatMulInteger(ctx)
	case "ConvInteger":
		return c.runConvInteger(ctx)
	default:
		return nil, nil, fmt.Errorf("%w: dynamic quant operator %q unsupported", ErrUnsupported, c.step.Operator)
	}
}

func (c *dynamicQuantCall) runFused(ctx context.Context, epilogue *quantEpilogue) (out *tensor.Tensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	switch c.step.Operator {
	case "MatMulInteger":
		return c.runMatMulIntegerFused(ctx, epilogue)
	case "ConvInteger":
		return c.runConvIntegerFused(ctx, epilogue)
	default:
		return nil, fmt.Errorf("%w: fused dynamic quant operator %q unsupported", ErrUnsupported, c.step.Operator)
	}
}

func (c *dynamicQuantCall) runDynamicQuantize(ctx context.Context) (outputs []*tensor.Tensor, extOutputs []extValue, err error) {
	if c.elements == 0 {
		var (
			yZero    *scalarTensor[uint8]
			yScale   *tensor.Tensor
			zpScalar *scalarTensor[uint8]
		)

		if yZero, err = newZeroScalarTensor[uint8](Uint8, c.outShapes[0]); err != nil {
			return nil, nil, fmt.Errorf("allocate DynamicQuantizeLinear destination: %w", err)
		}

		if yScale, err = tensor.FromFloat32(nil, []float32{0}); err != nil {
			return nil, nil, fmt.Errorf("allocate DynamicQuantizeLinear scale: %w", err)
		}

		zpScalar = newOwnedScalarTensor(Uint8, nil, []uint8{0})
		return []*tensor.Tensor{nil, yScale, nil}, []extValue{{uint8s: yZero}, {}, {uint8s: zpScalar}}, ctx.Err()
	}

	var xVals []float32
	if xVals, err = c.inputs[0].Float32Values(); err != nil {
		return nil, nil, fmt.Errorf("%w: read DynamicQuantizeLinear x: %w", ErrInvalidModel, err)
	}

	minX, maxX, scanErr := scanMinMaxFloat32(ctx, xVals)
	if scanErr != nil {
		return nil, nil, scanErr
	}

	yScale := float32((maxX - minX) / 255.0)
	yVals := acquireUint8ScratchSlice(len(xVals))
	var zp uint8
	if yScale != 0 {
		scaleF64 := float64(yScale)
		zp = saturateUint8(math.RoundToEven(-minX / scaleF64))
		if err = quantizeFloat32ToUint8(ctx, xVals, yVals, yScale, float64(zp)); err != nil {
			releaseUint8ScratchSlice(yVals)
			return nil, nil, err
		}
	} else {
		clear(yVals)
	}

	var yScaleTensor *tensor.Tensor
	if yScaleTensor, err = tensor.FromFloat32(nil, []float32{yScale}); err != nil {
		releaseUint8ScratchSlice(yVals)
		return nil, nil, fmt.Errorf("construct DynamicQuantizeLinear scale: %w", err)
	}

	yOut := extValue{uint8s: newOwnedPooledScalarTensor(Uint8, c.outShapes[0], yVals)}
	zpOut := extValue{uint8s: newOwnedScalarTensor(Uint8, nil, []uint8{zp})}
	return []*tensor.Tensor{nil, yScaleTensor, nil}, []extValue{yOut, {}, zpOut}, ctx.Err()
}

func scanMinMaxFloat32(ctx context.Context, xVals []float32) (minOut, maxOut float64, err error) {
	n := len(xVals)
	workers := 1
	if n >= 131072 {
		workers = quantWorkers(n / 32768)
	}

	if workers <= 1 {
		minF, maxF := scanMinMaxChunk(xVals)
		return float64(minF), float64(maxF), ctx.Err()
	}

	type rangePair struct {
		minV float32
		maxV float32
	}

	pairs := make([]rangePair, workers)
	chunk := (n + workers - 1) / workers
	activeWorkers := (n + chunk - 1) / chunk
	var (
		errOnce  sync.Once
		firstErr error
	)

	defaultCPUWorkerPool.dispatch(activeWorkers, func(idx int) {
		start := idx * chunk
		if start >= n {
			return
		}

		if ctxErr := ctx.Err(); ctxErr != nil {
			errOnce.Do(func() { firstErr = ctxErr })
			return
		}

		end := min(start+chunk, n)
		mn, mx := scanMinMaxChunk(xVals[start:end])
		pairs[idx] = rangePair{minV: mn, maxV: mx}
	})

	if firstErr != nil {
		return 0, 0, firstErr
	}

	var minF, maxF float32
	for _, p := range pairs {
		if p.minV < minF {
			minF = p.minV
		}

		if p.maxV > maxF {
			maxF = p.maxV
		}
	}

	return float64(minF), float64(maxF), nil
}

func quantizeFloat32ToUint8(ctx context.Context, xVals []float32, yVals []uint8, yScale float32, zpF64 float64) (err error) {
	n := len(xVals)
	workers := 1
	if n >= 131072 {
		workers = quantWorkers(n / 32768)
	}

	zpF32 := float32(zpF64)
	return runParallelRows(ctx, workers, n, func(start, end int) error {
		const checkChunk = 65536
		for off := start; off < end; off += checkChunk {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return ctxErr
			}

			chunkEnd := min(off+checkChunk, end)
			quantizeChunkFloat32ToUint8(xVals[off:chunkEnd], yVals[off:chunkEnd], yScale, zpF32)
		}

		return nil
	})
}

func (c *dynamicQuantCall) runMatMulInteger(ctx context.Context) (outputs []*tensor.Tensor, extOutputs []extValue, err error) {
	if c.elements == 0 {
		var outZero *scalarTensor[int32]
		if outZero, err = newZeroScalarTensor[int32](Int32, c.outShapes[0]); err != nil {
			return nil, nil, fmt.Errorf("allocate MatMulInteger destination: %w", err)
		}

		return nil, []extValue{{int32s: outZero}}, ctx.Err()
	}

	outVals := acquireInt32ScratchSlice(int(c.elements))
	if c.kDim == 0 {
		clear(outVals)
		outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
		return nil, []extValue{outExt}, ctx.Err()
	}

	var (
		aU8 []uint8
		aI8 []int8
		bU8 []uint8
		bI8 []int8
	)

	if c.aType == Uint8 {
		aU8 = extAt(c.extInputs, 0).uint8s.values
	} else {
		aI8 = extAt(c.extInputs, 0).int8s.values
	}

	if c.bType == Uint8 {
		bU8 = extAt(c.extInputs, 1).uint8s.values
	} else {
		bI8 = extAt(c.extInputs, 1).int8s.values
	}

	batchCount := int64(1)
	for _, dim := range c.outBatch {
		batchCount *= dim
	}

	aStrides := broadcastBatchStrides(c.aBatch, c.outBatch)
	bStrides := broadcastBatchStrides(c.bBatch, c.outBatch)
	m := int(c.mDim)
	k := int(c.kDim)
	n := int(c.nDim)
	aMatElems := m * k
	bMatElems := k * n
	outMatElems := m * n

	if c.prepared != nil {
		aZP := readZeroPointsInt16(c.hasAZP, c.aType, extAt(c.extInputs, 2))
		if err = runPreparedMatMulInteger(
			ctx, aU8, aI8, aZP, c.prepared,
			int(batchCount), c.outBatch, aStrides, bStrides,
			m, k, n, outVals,
		); err != nil {
			releaseInt32ScratchSlice(outVals)
			return nil, nil, err
		}

		outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
		return nil, []extValue{outExt}, ctx.Err()
	}

	if m >= quantGemmTile && int64(m)*int64(k)*int64(n) >= 4096 {
		aZP := readZeroPointsInt16(c.hasAZP, c.aType, extAt(c.extInputs, 2))
		bZP := readZeroPointsInt16(c.hasBZP, c.bType, extAt(c.extInputs, 3))
		if err = runDynamicPackedMatMulInteger(
			ctx, aU8, aI8, bU8, bI8, aZP, bZP,
			int(batchCount), c.outBatch, aStrides, bStrides,
			m, k, n, outVals,
		); err != nil {
			releaseInt32ScratchSlice(outVals)
			return nil, nil, err
		}

		outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
		return nil, []extValue{outExt}, ctx.Err()
	}

	clear(outVals)

	aZP := readZeroPointsInt32(c.hasAZP, c.aType, extAt(c.extInputs, 2))
	bZP := readZeroPointsInt32(c.hasBZP, c.bType, extAt(c.extInputs, 3))
	bZPScalar := len(bZP) == 1
	totalRows := int(batchCount) * m
	totalMACs := batchCount * c.mDim * c.kDim * c.nDim
	workers := 1
	if totalMACs >= 65536 {
		workers = quantWorkers(max(totalRows, 1))
	}

	if batchCount == 1 && m == 1 && totalMACs >= 65536 && n >= 64 {
		aRow := make([]int32, k)
		az := int32(0)
		if len(aZP) > 0 {
			az = aZP[0]
		}

		aSum := copySubInt8OrUint8(aU8, aI8, 0, aRow, az)
		nWorkers := quantWorkers(n / 32)
		if nWorkers > 1 {
			if err = runParallelRows(ctx, nWorkers, n, func(nStart, nEnd int) error {
				if err := ctx.Err(); err != nil {
					return err
				}

				if bU8 != nil {
					matMulRowRange(aRow, aSum, bU8, bZP, bZPScalar, k, n, nStart, nEnd, outVals)
				} else {
					matMulRowRange(aRow, aSum, bI8, bZP, bZPScalar, k, n, nStart, nEnd, outVals)
				}

				return nil
			}); err != nil {
				releaseInt32ScratchSlice(outVals)
				return nil, nil, err
			}

			outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
			return nil, []extValue{outExt}, ctx.Err()
		}
	}

	if err = runParallelRows(ctx, workers, totalRows, func(rowStart, rowEnd int) error {
		aRow := make([]int32, k)
		for rowIdx := rowStart; rowIdx < rowEnd; rowIdx++ {
			if (rowIdx-rowStart)&63 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			batchIdx := rowIdx / m
			mIdx := rowIdx % m
			aBatchOff, bBatchOff := batchOffsets(batchIdx, c.outBatch, aStrides, bStrides)
			aOff := aBatchOff*aMatElems + mIdx*k
			bOff := bBatchOff * bMatElems
			outOff := batchIdx*outMatElems + mIdx*n

			az := int32(0)
			if len(aZP) == 1 {
				az = aZP[0]
			} else if len(aZP) > 1 {
				az = aZP[mIdx]
			}

			aSum := copySubInt8OrUint8(aU8, aI8, aOff, aRow, az)
			if bU8 != nil {
				matMulRowRange(aRow, aSum, bU8[bOff:bOff+bMatElems], bZP, bZPScalar, k, n, 0, n, outVals[outOff:outOff+n])
			} else {
				matMulRowRange(aRow, aSum, bI8[bOff:bOff+bMatElems], bZP, bZPScalar, k, n, 0, n, outVals[outOff:outOff+n])
			}
		}

		return nil
	}); err != nil {
		releaseInt32ScratchSlice(outVals)
		return nil, nil, err
	}

	outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
	return nil, []extValue{outExt}, ctx.Err()
}

func (c *dynamicQuantCall) runMatMulIntegerFused(ctx context.Context, epilogue *quantEpilogue) (out *tensor.Tensor, err error) {
	if c.elements == 0 {
		if out, err = tensor.FromFloat32(c.outShapes[0], nil); err != nil {
			return nil, fmt.Errorf("allocate fused MatMulInteger destination: %w", err)
		}

		return out, ctx.Err()
	}

	outVals := acquireFloat32ScratchSlice(int(c.elements))
	defer releaseFloat32ScratchSlice(outVals)

	batchCount := int64(1)
	for _, dim := range c.outBatch {
		batchCount *= dim
	}

	m := int(c.mDim)
	k := int(c.kDim)
	n := int(c.nDim)
	if c.kDim == 0 {
		epilogue.applyZeros(outVals, int(batchCount)*m, n)
		if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
			return nil, fmt.Errorf("construct fused MatMulInteger output: %w", err)
		}

		return out, ctx.Err()
	}

	var (
		aU8 []uint8
		aI8 []int8
		bU8 []uint8
		bI8 []int8
	)

	if c.aType == Uint8 {
		aU8 = extAt(c.extInputs, 0).uint8s.values
	} else {
		aI8 = extAt(c.extInputs, 0).int8s.values
	}

	if c.bType == Uint8 {
		bU8 = extAt(c.extInputs, 1).uint8s.values
	} else {
		bI8 = extAt(c.extInputs, 1).int8s.values
	}

	aStrides := broadcastBatchStrides(c.aBatch, c.outBatch)
	bStrides := broadcastBatchStrides(c.bBatch, c.outBatch)
	aMatElems := m * k
	bMatElems := k * n
	outMatElems := m * n

	if c.prepared != nil {
		aZP := readZeroPointsInt16(c.hasAZP, c.aType, extAt(c.extInputs, 2))
		if err = runPreparedMatMulIntegerEpilogue(
			ctx, aU8, aI8, aZP, c.prepared,
			int(batchCount), c.outBatch, aStrides, bStrides,
			m, k, n, outVals, epilogue,
		); err != nil {
			return nil, err
		}

		if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
			return nil, fmt.Errorf("construct fused MatMulInteger output: %w", err)
		}

		return out, ctx.Err()
	}

	if m >= quantGemmTile && int64(m)*int64(k)*int64(n) >= 4096 {
		aZP := readZeroPointsInt16(c.hasAZP, c.aType, extAt(c.extInputs, 2))
		bZP := readZeroPointsInt16(c.hasBZP, c.bType, extAt(c.extInputs, 3))
		if err = runDynamicPackedMatMulIntegerEpilogue(
			ctx, aU8, aI8, bU8, bI8, aZP, bZP,
			int(batchCount), c.outBatch, aStrides, bStrides,
			m, k, n, outVals, epilogue,
		); err != nil {
			return nil, err
		}

		if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
			return nil, fmt.Errorf("construct fused MatMulInteger output: %w", err)
		}

		return out, ctx.Err()
	}

	aZP := readZeroPointsInt32(c.hasAZP, c.aType, extAt(c.extInputs, 2))
	bZP := readZeroPointsInt32(c.hasBZP, c.bType, extAt(c.extInputs, 3))
	bZPScalar := len(bZP) == 1
	totalRows := int(batchCount) * m
	totalMACs := batchCount * c.mDim * c.kDim * c.nDim
	workers := 1
	if totalMACs >= 65536 {
		workers = quantWorkers(max(totalRows, 1))
	}

	if batchCount == 1 && m == 1 && totalMACs >= 65536 && n >= 64 {
		aRow := make([]int32, k)
		az := int32(0)
		if len(aZP) > 0 {
			az = aZP[0]
		}

		aSum := copySubInt8OrUint8(aU8, aI8, 0, aRow, az)
		nWorkers := quantWorkers(n / 32)
		if nWorkers > 1 {
			tmpI32 := acquireInt32ScratchSlice(n)
			defer releaseInt32ScratchSlice(tmpI32)
			clear(tmpI32)

			if err = runParallelRows(ctx, nWorkers, n, func(nStart, nEnd int) error {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				if bU8 != nil {
					matMulRowRange(aRow, aSum, bU8, bZP, bZPScalar, k, n, nStart, nEnd, tmpI32)
				} else {
					matMulRowRange(aRow, aSum, bI8, bZP, bZPScalar, k, n, nStart, nEnd, tmpI32)
				}

				epilogue.applyRowPerCol(tmpI32[nStart:nEnd], outVals[nStart:nEnd], nStart)
				return nil
			}); err != nil {
				return nil, err
			}

			if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
				return nil, fmt.Errorf("construct fused MatMulInteger output: %w", err)
			}

			return out, ctx.Err()
		}
	}

	if err = runParallelRows(ctx, workers, totalRows, func(rowStart, rowEnd int) error {
		aRow := make([]int32, k)
		rowTmp := make([]int32, n)
		for rowIdx := rowStart; rowIdx < rowEnd; rowIdx++ {
			if (rowIdx-rowStart)&63 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			batchIdx := rowIdx / m
			mIdx := rowIdx % m
			aBatchOff, bBatchOff := batchOffsets(batchIdx, c.outBatch, aStrides, bStrides)
			aOff := aBatchOff*aMatElems + mIdx*k
			bOff := bBatchOff * bMatElems
			outOff := batchIdx*outMatElems + mIdx*n

			az := int32(0)
			if len(aZP) == 1 {
				az = aZP[0]
			} else if len(aZP) > 1 {
				az = aZP[mIdx]
			}

			clear(rowTmp)
			aSum := copySubInt8OrUint8(aU8, aI8, aOff, aRow, az)
			if bU8 != nil {
				matMulRowRange(aRow, aSum, bU8[bOff:bOff+bMatElems], bZP, bZPScalar, k, n, 0, n, rowTmp)
			} else {
				matMulRowRange(aRow, aSum, bI8[bOff:bOff+bMatElems], bZP, bZPScalar, k, n, 0, n, rowTmp)
			}

			epilogue.applyRowPerCol(rowTmp, outVals[outOff:outOff+n], 0)
		}

		return nil
	}); err != nil {
		return nil, err
	}

	if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
		return nil, fmt.Errorf("construct fused MatMulInteger output: %w", err)
	}

	return out, ctx.Err()
}

func runPreparedMatMulIntegerEpilogue(
	ctx context.Context,
	aU8 []uint8,
	aI8 []int8,
	aZP []int16,
	prepared *preparedQuantWeight,
	batchCount int,
	outBatch []int64,
	aStrides, bStrides []int,
	m, k, n int,
	outVals []float32,
	epilogue *quantEpilogue,
) (err error) {
	if prepared.sdotValues != nil {
		return runPreparedMatMulIntegerSDOTEpilogue(
			ctx, aU8, aI8, aZP, prepared,
			batchCount, outBatch, aStrides, bStrides,
			m, k, n, outVals, epilogue,
		)
	}

	aMatElems := m * k
	outMatElems := m * n
	bPacked := prepared.values
	bStride := prepared.blockStride

	if batchCount > 1 && allZeroStrides(bStrides) && allContiguousAStrides(aStrides, outBatch) && len(aZP) <= 1 {
		totalM := batchCount * m
		mBlocks := (totalM + quantGemmTile - 1) / quantGemmTile
		aScratch, aPacked := acquireInt16Scratch(mBlocks * k * quantGemmTile)
		defer aScratch.release()

		if aU8 != nil {
			err = packMatMulAInt16(ctx, aU8, aZP, totalM, k, aPacked)
		} else {
			err = packMatMulAInt16(ctx, aI8, aZP, totalM, k, aPacked)
		}

		if err != nil {
			return err
		}

		return gemmPackedMatMul4x4Epilogue(ctx, aPacked, totalM, k, bPacked, n, outVals, epilogue)
	}

	if m == 1 {
		aScratch, aRow := acquireInt16Scratch(k)
		defer aScratch.release()

		zp := int16(0)
		if len(aZP) > 0 {
			zp = aZP[0]
		}

		for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
			aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
			aOff := aBatchOff * aMatElems
			bOff := bBatchOff * bStride
			outOff := batchIdx * outMatElems
			if aU8 != nil {
				shiftSubToInt16(aU8[aOff:aOff+k], aRow, zp)
			} else {
				shiftSubToInt16(aI8[aOff:aOff+k], aRow, zp)
			}

			if err = gemmMatMulSmallMEpilogue(ctx, aRow, k, bPacked[bOff:], n, outVals[outOff:outOff+n], epilogue); err != nil {
				return err
			}
		}

		return nil
	}

	mBlocks := (m + quantGemmTile - 1) / quantGemmTile
	aScratch, aPacked := acquireInt16Scratch(mBlocks * k * quantGemmTile)
	defer aScratch.release()

	for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
		aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
		aOff := aBatchOff * aMatElems
		bOff := bBatchOff * bStride
		outOff := batchIdx * outMatElems

		if aU8 != nil {
			err = packMatMulAInt16(ctx, aU8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		} else {
			err = packMatMulAInt16(ctx, aI8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		}

		if err != nil {
			return err
		}

		if err = gemmPackedMatMul4x4Epilogue(ctx, aPacked, m, k, bPacked[bOff:], n, outVals[outOff:outOff+outMatElems], epilogue); err != nil {
			return err
		}
	}

	return nil
}

func runDynamicPackedMatMulIntegerEpilogue(
	ctx context.Context,
	aU8 []uint8,
	aI8 []int8,
	bU8 []uint8,
	bI8 []int8,
	aZP, bZP []int16,
	batchCount int,
	outBatch []int64,
	aStrides, bStrides []int,
	m, k, n int,
	outVals []float32,
	epilogue *quantEpilogue,
) (err error) {
	nBlocks := (n + quantGemmTile - 1) / quantGemmTile
	bStride := nBlocks * k * quantGemmTile
	bMatElems := k * n
	aMatElems := m * k
	outMatElems := m * n

	bScratch, bPacked := acquireInt16Scratch(bStride)
	defer bScratch.release()

	mBlocks := (m + quantGemmTile - 1) / quantGemmTile
	aScratch, aPacked := acquireInt16Scratch(mBlocks * k * quantGemmTile)
	defer aScratch.release()

	lastBBatch := -1
	for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
		aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
		if bBatchOff != lastBBatch {
			bOff := bBatchOff * bMatElems
			if bU8 != nil {
				packMatMulBInt16(bU8[bOff:bOff+bMatElems], bZP, 1, k, n, bPacked)
			} else {
				packMatMulBInt16(bI8[bOff:bOff+bMatElems], bZP, 1, k, n, bPacked)
			}

			lastBBatch = bBatchOff
		}

		aOff := aBatchOff * aMatElems
		if aU8 != nil {
			err = packMatMulAInt16(ctx, aU8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		} else {
			err = packMatMulAInt16(ctx, aI8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		}

		if err != nil {
			return err
		}

		outOff := batchIdx * outMatElems
		if err = gemmPackedMatMul4x4Epilogue(ctx, aPacked, m, k, bPacked, n, outVals[outOff:outOff+outMatElems], epilogue); err != nil {
			return err
		}
	}

	return nil
}

func runPreparedMatMulInteger(
	ctx context.Context,
	aU8 []uint8,
	aI8 []int8,
	aZP []int16,
	prepared *preparedQuantWeight,
	batchCount int,
	outBatch []int64,
	aStrides, bStrides []int,
	m, k, n int,
	outVals []int32,
) (err error) {
	if prepared.sdotValues != nil {
		return runPreparedMatMulIntegerSDOT(
			ctx, aU8, aI8, aZP, prepared,
			batchCount, outBatch, aStrides, bStrides,
			m, k, n, outVals,
		)
	}

	aMatElems := m * k
	outMatElems := m * n
	bPacked := prepared.values
	bStride := prepared.blockStride

	// When B is unbatched/broadcast across A batches and a_zero_point is scalar,
	// flatten batchCount*m into one larger M so GEMM runs in a single call.
	if batchCount > 1 && allZeroStrides(bStrides) && allContiguousAStrides(aStrides, outBatch) && len(aZP) <= 1 {
		totalM := batchCount * m
		mBlocks := (totalM + quantGemmTile - 1) / quantGemmTile
		aScratch, aPacked := acquireInt16Scratch(mBlocks * k * quantGemmTile)
		defer aScratch.release()

		if aU8 != nil {
			err = packMatMulAInt16(ctx, aU8, aZP, totalM, k, aPacked)
		} else {
			err = packMatMulAInt16(ctx, aI8, aZP, totalM, k, aPacked)
		}

		if err != nil {
			return err
		}

		return gemmPackedMatMul4x4(ctx, aPacked, totalM, k, bPacked, n, outVals)
	}

	if m == 1 {
		aScratch, aRow := acquireInt16Scratch(k)
		defer aScratch.release()

		zp := int16(0)
		if len(aZP) > 0 {
			zp = aZP[0]
		}

		for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
			aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
			aOff := aBatchOff * aMatElems
			bOff := bBatchOff * bStride
			outOff := batchIdx * outMatElems
			if aU8 != nil {
				shiftSubToInt16(aU8[aOff:aOff+k], aRow, zp)
			} else {
				shiftSubToInt16(aI8[aOff:aOff+k], aRow, zp)
			}

			if err = gemmMatMulSmallM(ctx, aRow, k, bPacked[bOff:], n, outVals[outOff:outOff+n]); err != nil {
				return err
			}
		}

		return nil
	}

	mBlocks := (m + quantGemmTile - 1) / quantGemmTile
	aScratch, aPacked := acquireInt16Scratch(mBlocks * k * quantGemmTile)
	defer aScratch.release()

	for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
		aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
		aOff := aBatchOff * aMatElems
		bOff := bBatchOff * bStride
		outOff := batchIdx * outMatElems

		if aU8 != nil {
			err = packMatMulAInt16(ctx, aU8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		} else {
			err = packMatMulAInt16(ctx, aI8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		}

		if err != nil {
			return err
		}

		if err = gemmPackedMatMul4x4(ctx, aPacked, m, k, bPacked[bOff:], n, outVals[outOff:outOff+outMatElems]); err != nil {
			return err
		}
	}

	return nil
}

func runDynamicPackedMatMulInteger(
	ctx context.Context,
	aU8 []uint8,
	aI8 []int8,
	bU8 []uint8,
	bI8 []int8,
	aZP, bZP []int16,
	batchCount int,
	outBatch []int64,
	aStrides, bStrides []int,
	m, k, n int,
	outVals []int32,
) (err error) {
	nBlocks := (n + quantGemmTile - 1) / quantGemmTile
	bStride := nBlocks * k * quantGemmTile
	bMatElems := k * n
	aMatElems := m * k
	outMatElems := m * n

	bScratch, bPacked := acquireInt16Scratch(bStride)
	defer bScratch.release()

	mBlocks := (m + quantGemmTile - 1) / quantGemmTile
	aScratch, aPacked := acquireInt16Scratch(mBlocks * k * quantGemmTile)
	defer aScratch.release()

	lastBBatch := -1
	for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
		aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
		if bBatchOff != lastBBatch {
			bOff := bBatchOff * bMatElems
			if bU8 != nil {
				packMatMulBInt16(bU8[bOff:bOff+bMatElems], bZP, 1, k, n, bPacked)
			} else {
				packMatMulBInt16(bI8[bOff:bOff+bMatElems], bZP, 1, k, n, bPacked)
			}

			lastBBatch = bBatchOff
		}

		aOff := aBatchOff * aMatElems
		if aU8 != nil {
			err = packMatMulAInt16(ctx, aU8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		} else {
			err = packMatMulAInt16(ctx, aI8[aOff:aOff+aMatElems], aZP, m, k, aPacked)
		}

		if err != nil {
			return err
		}

		outOff := batchIdx * outMatElems
		if err = gemmPackedMatMul4x4(ctx, aPacked, m, k, bPacked, n, outVals[outOff:outOff+outMatElems]); err != nil {
			return err
		}
	}

	return nil
}

func allZeroStrides(strides []int) (zero bool) {
	for _, s := range strides {
		if s != 0 {
			return false
		}
	}

	return true
}

func allContiguousAStrides(aStrides []int, outBatch []int64) (ok bool) {
	stride := 1
	for axis := len(outBatch) - 1; axis >= 0; axis-- {
		dim := int(outBatch[axis])
		if dim > 1 && aStrides[axis] != stride {
			return false
		}

		stride *= dim
	}

	return true
}

func (c *dynamicQuantCall) runConvInteger(ctx context.Context) (outputs []*tensor.Tensor, extOutputs []extValue, err error) {
	if c.elements == 0 {
		var outZero *scalarTensor[int32]
		if outZero, err = newZeroScalarTensor[int32](Int32, c.outShapes[0]); err != nil {
			return nil, nil, fmt.Errorf("allocate ConvInteger destination: %w", err)
		}

		return nil, []extValue{{int32s: outZero}}, ctx.Err()
	}

	var (
		xU8 []uint8
		xI8 []int8
		wU8 []uint8
		wI8 []int8
	)

	if c.aType == Uint8 {
		xU8 = extAt(c.extInputs, 0).uint8s.values
	} else {
		xI8 = extAt(c.extInputs, 0).int8s.values
	}

	if c.bType == Uint8 {
		wU8 = extAt(c.extInputs, 1).uint8s.values
	} else {
		wI8 = extAt(c.extInputs, 1).int8s.values
	}

	xZPs := readZeroPointsInt16(c.hasAZP, c.aType, extAt(c.extInputs, 2))
	xZP := int16(0)
	if len(xZPs) == 1 {
		xZP = xZPs[0]
	}

	nBatch := int(c.aShape[0])
	inC := int(c.aShape[1])
	outC := int(c.bShape[0])
	cPerGroup := int(c.bShape[1])
	groups := int(c.conv.Groups)
	outPerGroup := outC / groups

	var (
		inH, inW   int
		kH, kW     int
		outH, outW int
	)

	if len(c.aShape) == 3 {
		inH, inW = 1, int(c.aShape[2])
		kH, kW = 1, int(c.bShape[2])
		outH, outW = 1, int(c.outShapes[0][2])
	} else {
		inH, inW = int(c.aShape[2]), int(c.aShape[3])
		kH, kW = int(c.bShape[2]), int(c.bShape[3])
		outH, outW = int(c.outShapes[0][2]), int(c.outShapes[0][3])
	}

	if c.prepared != nil && c.prepared.sdotValues != nil {
		outVals := acquireInt32ScratchSlice(int(c.elements))
		if err = runPreparedConvIntegerSDOT(
			ctx, xU8, xI8, xZP, c.aType, c.prepared,
			nBatch, inC, outC, cPerGroup, outPerGroup, groups,
			inH, inW, kH, kW, outH, outW,
			int(c.conv.Strides[0]), int(c.conv.Strides[1]),
			int(c.conv.Dilations[0]), int(c.conv.Dilations[1]),
			int(c.conv.Pads[0]), int(c.conv.Pads[1]),
			isConvIntegerPointwise(c.aShape, c.bShape, c.outShapes[0], c.conv),
			outVals,
		); err != nil {
			releaseInt32ScratchSlice(outVals)
			return nil, nil, err
		}

		outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
		return nil, []extValue{outExt}, ctx.Err()
	}

	xTotal := nBatch * inC * inH * inW
	xScratch, xBuf := acquireInt16Scratch(xTotal)
	defer xScratch.release()

	if err = shiftInputInt16(ctx, xU8, xI8, xBuf, xZP); err != nil {
		return nil, nil, err
	}

	wKernelElems := cPerGroup * kH * kW
	var (
		wPacked      []int16
		wGroupStride int
		wFlat        bool
		wScratch     *int16Scratch
	)

	if c.prepared != nil {
		wPacked = c.prepared.values
		wGroupStride = c.prepared.blockStride
		wFlat = c.prepared.flat
	} else {
		wZPs := readZeroPointsInt16(c.hasBZP, c.bType, extAt(c.extInputs, 3))
		wFlat = outPerGroup == 1
		if wFlat {
			wScratch, wPacked = acquireInt16Scratch(outC * wKernelElems)
			defer wScratch.release()
			shiftConvWFlatInt16(wU8, wI8, wZPs, outC, wKernelElems, wPacked)
			wGroupStride = wKernelElems
		} else {
			mBlocks := (outPerGroup + quantGemmTile - 1) / quantGemmTile
			wGroupStride = mBlocks * wKernelElems * quantGemmTile
			wScratch, wPacked = acquireInt16Scratch(groups * wGroupStride)
			defer wScratch.release()
			if wU8 != nil {
				packConvWInt16(wU8, wZPs, groups, outPerGroup, wKernelElems, wPacked)
			} else {
				packConvWInt16(wI8, wZPs, groups, outPerGroup, wKernelElems, wPacked)
			}
		}
	}

	outVals := acquireInt32ScratchSlice(int(c.elements))
	strideH := int(c.conv.Strides[0])
	strideW := int(c.conv.Strides[1])
	dilH := int(c.conv.Dilations[0])
	dilW := int(c.conv.Dilations[1])
	padTop := int(c.conv.Pads[0])
	padLeft := int(c.conv.Pads[1])
	isPointwise := isConvIntegerPointwise(c.aShape, c.bShape, c.outShapes[0], c.conv)
	inSpatial := inH * inW
	outSpatial := outH * outW

	if wFlat {
		clear(outVals)
		if err = runConvIntegerDepthwise(
			ctx, xBuf, wPacked, outVals,
			nBatch, inC, outC, cPerGroup, outPerGroup,
			inH, inW, kH, kW, outH, outW,
			strideH, strideW, dilH, dilW, padTop, padLeft,
			isPointwise,
		); err != nil {
			releaseInt32ScratchSlice(outVals)
			return nil, nil, err
		}

		outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
		return nil, []extValue{outExt}, ctx.Err()
	}

	if isPointwise {
		for n := 0; n < nBatch; n++ {
			xBatchBase := n * inC * inSpatial
			for g := 0; g < groups; g++ {
				xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
				wGroup := wPacked[g*wGroupStride:]
				yGroup := outVals[(n*outC+g*outPerGroup)*outSpatial:]
				if err = gemmConvPackedLHS(ctx, wGroup, outPerGroup, wKernelElems, xGroup, outSpatial, yGroup); err != nil {
					releaseInt32ScratchSlice(outVals)
					return nil, nil, err
				}
			}
		}

		outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
		return nil, []extValue{outExt}, ctx.Err()
	}

	colScratch, colBuf := acquireInt16Scratch(wKernelElems * outSpatial)
	defer colScratch.release()

	for n := 0; n < nBatch; n++ {
		xBatchBase := n * inC * inSpatial
		for g := 0; g < groups; g++ {
			xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
			if err = im2colInt16(
				ctx, xGroup,
				cPerGroup, inH, inW,
				kH, kW, outH, outW,
				strideH, strideW, dilH, dilW,
				padTop, padLeft, colBuf,
			); err != nil {
				releaseInt32ScratchSlice(outVals)
				return nil, nil, err
			}

			wGroup := wPacked[g*wGroupStride:]
			yGroup := outVals[(n*outC+g*outPerGroup)*outSpatial:]
			if err = gemmConvPackedLHS(ctx, wGroup, outPerGroup, wKernelElems, colBuf, outSpatial, yGroup); err != nil {
				releaseInt32ScratchSlice(outVals)
				return nil, nil, err
			}
		}
	}

	outExt := extValue{int32s: newOwnedPooledScalarTensor(Int32, c.outShapes[0], outVals)}
	return nil, []extValue{outExt}, ctx.Err()
}

func (c *dynamicQuantCall) runConvIntegerFused(ctx context.Context, epilogue *quantEpilogue) (out *tensor.Tensor, err error) {
	if c.elements == 0 {
		if out, err = tensor.FromFloat32(c.outShapes[0], nil); err != nil {
			return nil, fmt.Errorf("allocate fused ConvInteger destination: %w", err)
		}

		return out, ctx.Err()
	}

	var (
		xU8 []uint8
		xI8 []int8
		wU8 []uint8
		wI8 []int8
	)

	if c.aType == Uint8 {
		xU8 = extAt(c.extInputs, 0).uint8s.values
	} else {
		xI8 = extAt(c.extInputs, 0).int8s.values
	}

	if c.bType == Uint8 {
		wU8 = extAt(c.extInputs, 1).uint8s.values
	} else {
		wI8 = extAt(c.extInputs, 1).int8s.values
	}

	xZPs := readZeroPointsInt16(c.hasAZP, c.aType, extAt(c.extInputs, 2))
	xZP := int16(0)
	if len(xZPs) == 1 {
		xZP = xZPs[0]
	}

	nBatch := int(c.aShape[0])
	inC := int(c.aShape[1])
	outC := int(c.bShape[0])
	cPerGroup := int(c.bShape[1])
	groups := int(c.conv.Groups)
	outPerGroup := outC / groups

	var (
		inH, inW   int
		kH, kW     int
		outH, outW int
	)

	if len(c.aShape) == 3 {
		inH, inW = 1, int(c.aShape[2])
		kH, kW = 1, int(c.bShape[2])
		outH, outW = 1, int(c.outShapes[0][2])
	} else {
		inH, inW = int(c.aShape[2]), int(c.aShape[3])
		kH, kW = int(c.bShape[2]), int(c.bShape[3])
		outH, outW = int(c.outShapes[0][2]), int(c.outShapes[0][3])
	}

	if c.prepared != nil && c.prepared.sdotValues != nil {
		outVals := acquireFloat32ScratchSlice(int(c.elements))
		defer releaseFloat32ScratchSlice(outVals)
		if err = runPreparedConvIntegerSDOTEpilogue(
			ctx, xU8, xI8, xZP, c.aType, c.prepared,
			nBatch, inC, outC, cPerGroup, outPerGroup, groups,
			inH, inW, kH, kW, outH, outW,
			int(c.conv.Strides[0]), int(c.conv.Strides[1]),
			int(c.conv.Dilations[0]), int(c.conv.Dilations[1]),
			int(c.conv.Pads[0]), int(c.conv.Pads[1]),
			isConvIntegerPointwise(c.aShape, c.bShape, c.outShapes[0], c.conv),
			outVals, epilogue,
		); err != nil {
			return nil, err
		}

		if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
			return nil, fmt.Errorf("construct fused ConvInteger output: %w", err)
		}

		return out, ctx.Err()
	}

	xTotal := nBatch * inC * inH * inW
	xScratch, xBuf := acquireInt16Scratch(xTotal)
	defer xScratch.release()

	if err = shiftInputInt16(ctx, xU8, xI8, xBuf, xZP); err != nil {
		return nil, err
	}

	wKernelElems := cPerGroup * kH * kW
	var (
		wPacked      []int16
		wGroupStride int
		wFlat        bool
		wScratch     *int16Scratch
	)

	if c.prepared != nil {
		wPacked = c.prepared.values
		wGroupStride = c.prepared.blockStride
		wFlat = c.prepared.flat
	} else {
		wZPs := readZeroPointsInt16(c.hasBZP, c.bType, extAt(c.extInputs, 3))
		wFlat = outPerGroup == 1
		if wFlat {
			wScratch, wPacked = acquireInt16Scratch(outC * wKernelElems)
			defer wScratch.release()
			shiftConvWFlatInt16(wU8, wI8, wZPs, outC, wKernelElems, wPacked)
			wGroupStride = wKernelElems
		} else {
			mBlocks := (outPerGroup + quantGemmTile - 1) / quantGemmTile
			wGroupStride = mBlocks * wKernelElems * quantGemmTile
			wScratch, wPacked = acquireInt16Scratch(groups * wGroupStride)
			defer wScratch.release()
			if wU8 != nil {
				packConvWInt16(wU8, wZPs, groups, outPerGroup, wKernelElems, wPacked)
			} else {
				packConvWInt16(wI8, wZPs, groups, outPerGroup, wKernelElems, wPacked)
			}
		}
	}

	outVals := acquireFloat32ScratchSlice(int(c.elements))
	defer releaseFloat32ScratchSlice(outVals)

	strideH := int(c.conv.Strides[0])
	strideW := int(c.conv.Strides[1])
	dilH := int(c.conv.Dilations[0])
	dilW := int(c.conv.Dilations[1])
	padTop := int(c.conv.Pads[0])
	padLeft := int(c.conv.Pads[1])
	isPointwise := isConvIntegerPointwise(c.aShape, c.bShape, c.outShapes[0], c.conv)
	inSpatial := inH * inW
	outSpatial := outH * outW

	if wFlat {
		if err = runConvIntegerDepthwiseEpilogue(
			ctx, xBuf, wPacked, outVals, epilogue,
			nBatch, inC, outC, cPerGroup, outPerGroup,
			inH, inW, kH, kW, outH, outW,
			strideH, strideW, dilH, dilW, padTop, padLeft,
			isPointwise,
		); err != nil {
			return nil, err
		}

		if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
			return nil, fmt.Errorf("construct fused ConvInteger output: %w", err)
		}

		return out, ctx.Err()
	}

	if isPointwise {
		for n := 0; n < nBatch; n++ {
			xBatchBase := n * inC * inSpatial
			for g := 0; g < groups; g++ {
				xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
				wGroup := wPacked[g*wGroupStride:]
				yGroup := outVals[(n*outC+g*outPerGroup)*outSpatial:]
				groupEp := epilogue.sliceRows(g*outPerGroup, outPerGroup)
				if err = gemmConvPackedLHSEpilogue(ctx, wGroup, outPerGroup, wKernelElems, xGroup, outSpatial, yGroup, &groupEp); err != nil {
					return nil, err
				}
			}
		}

		if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
			return nil, fmt.Errorf("construct fused ConvInteger output: %w", err)
		}

		return out, ctx.Err()
	}

	colScratch, colBuf := acquireInt16Scratch(wKernelElems * outSpatial)
	defer colScratch.release()

	for n := 0; n < nBatch; n++ {
		xBatchBase := n * inC * inSpatial
		for g := 0; g < groups; g++ {
			xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
			if err = im2colInt16(
				ctx, xGroup,
				cPerGroup, inH, inW,
				kH, kW, outH, outW,
				strideH, strideW, dilH, dilW,
				padTop, padLeft, colBuf,
			); err != nil {
				return nil, err
			}

			wGroup := wPacked[g*wGroupStride:]
			yGroup := outVals[(n*outC+g*outPerGroup)*outSpatial:]
			groupEp := epilogue.sliceRows(g*outPerGroup, outPerGroup)
			if err = gemmConvPackedLHSEpilogue(ctx, wGroup, outPerGroup, wKernelElems, colBuf, outSpatial, yGroup, &groupEp); err != nil {
				return nil, err
			}
		}
	}

	if out, err = tensor.FromFloat32(c.outShapes[0], outVals); err != nil {
		return nil, fmt.Errorf("construct fused ConvInteger output: %w", err)
	}

	return out, ctx.Err()
}

func runConvIntegerDepthwiseEpilogue(
	ctx context.Context,
	xBuf, wBuf []int16,
	outVals []float32,
	epilogue *quantEpilogue,
	nBatch, inC, outC, cPerGroup, outPerGroup int,
	inH, inW, kH, kW, outH, outW int,
	strideH, strideW, dilH, dilW, padTop, padLeft int,
	isPointwise bool,
) (err error) {
	wKernelElems := cPerGroup * kH * kW
	inSpatial := inH * inW
	outSpatial := outH * outW
	totalJobs := nBatch * outC
	totalMACs := int64(totalJobs) * int64(outSpatial) * int64(wKernelElems)
	workers := 1
	if totalMACs >= 65536 {
		workers = quantWorkers(max(totalJobs, 1))
	}

	return runParallelRows(ctx, workers, totalJobs, func(jobStart, jobEnd int) error {
		ySlice := make([]int32, outSpatial)
		for job := jobStart; job < jobEnd; job++ {
			if (job-jobStart)&15 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			clear(ySlice)
			n := job / outC
			m := job % outC
			g := m / outPerGroup
			cBase := g * cPerGroup
			xBatchBase := n * inC * inSpatial
			wBase := m * wKernelElems
			yBase := (n*outC + m) * outSpatial
			dstSlice := outVals[yBase : yBase+outSpatial]

			if isPointwise {
				for ic := 0; ic < cPerGroup; ic++ {
					wv := int32(wBuf[wBase+ic])
					if wv == 0 {
						continue
					}

					xSlice := xBuf[xBatchBase+(cBase+ic)*inSpatial : xBatchBase+(cBase+ic+1)*inSpatial]
					_ = xSlice[outSpatial-1]
					_ = ySlice[outSpatial-1]
					hw := 0
					for ; hw+3 < outSpatial; hw += 4 {
						ySlice[hw] += wv * int32(xSlice[hw])
						ySlice[hw+1] += wv * int32(xSlice[hw+1])
						ySlice[hw+2] += wv * int32(xSlice[hw+2])
						ySlice[hw+3] += wv * int32(xSlice[hw+3])
					}

					for ; hw < outSpatial; hw++ {
						ySlice[hw] += wv * int32(xSlice[hw])
					}
				}

				epilogue.applyRowUniform(ySlice, dstSlice, m)
				continue
			}

			for ic := 0; ic < cPerGroup; ic++ {
				xChanBase := xBatchBase + (cBase+ic)*inSpatial
				wChanBase := wBase + ic*kH*kW
				for kh := 0; kh < kH; kh++ {
					khOff := kh*dilH - padTop
					for kw := 0; kw < kW; kw++ {
						wv := int32(wBuf[wChanBase+kh*kW+kw])
						if wv == 0 {
							continue
						}

						kwOff := kw*dilW - padLeft
						owMin, owMax := convWBounds(inW, outW, kwOff, strideW)
						if owMin >= owMax {
							continue
						}

						for oh := 0; oh < outH; oh++ {
							ih := oh*strideH + khOff
							if ih < 0 || ih >= inH {
								continue
							}

							xRow := xBuf[xChanBase+ih*inW:]
							yRow := ySlice[oh*outW:]
							if strideW == 1 {
								ow := owMin
								for ; ow+3 < owMax; ow += 4 {
									yRow[ow] += wv * int32(xRow[ow+kwOff])
									yRow[ow+1] += wv * int32(xRow[ow+1+kwOff])
									yRow[ow+2] += wv * int32(xRow[ow+2+kwOff])
									yRow[ow+3] += wv * int32(xRow[ow+3+kwOff])
								}

								for ; ow < owMax; ow++ {
									yRow[ow] += wv * int32(xRow[ow+kwOff])
								}
							} else {
								for ow := owMin; ow < owMax; ow++ {
									yRow[ow] += wv * int32(xRow[ow*strideW+kwOff])
								}
							}
						}
					}
				}
			}

			epilogue.applyRowUniform(ySlice, dstSlice, m)
		}

		return nil
	})
}

func isConvIntegerPointwise(xShape, wShape, outShape []int64, conv tensor.Conv2DConfig) (ok bool) {
	if conv.Strides[0] != 1 || conv.Strides[1] != 1 {
		return false
	}

	if conv.Pads[0] != 0 || conv.Pads[1] != 0 || conv.Pads[2] != 0 || conv.Pads[3] != 0 {
		return false
	}

	if len(xShape) == 3 {
		return wShape[2] == 1 && xShape[2] == outShape[2]
	}

	return wShape[2] == 1 && wShape[3] == 1 && xShape[2] == outShape[2] && xShape[3] == outShape[3]
}

func shiftInputInt16(ctx context.Context, srcU8 []uint8, srcI8 []int8, dst []int16, zp int16) (err error) {
	n := len(dst)
	workers := 1
	if n >= 262144 {
		workers = quantWorkers(n / 65536)
	}

	return runParallelRows(ctx, workers, n, func(start, end int) error {
		if srcU8 != nil {
			shiftSubToInt16(srcU8[start:end], dst[start:end], zp)
		} else {
			shiftSubToInt16(srcI8[start:end], dst[start:end], zp)
		}

		return nil
	})
}

func runConvIntegerDepthwise(
	ctx context.Context,
	xBuf, wBuf []int16,
	outVals []int32,
	nBatch, inC, outC, cPerGroup, outPerGroup int,
	inH, inW, kH, kW, outH, outW int,
	strideH, strideW, dilH, dilW, padTop, padLeft int,
	isPointwise bool,
) (err error) {
	wKernelElems := cPerGroup * kH * kW
	inSpatial := inH * inW
	outSpatial := outH * outW
	totalJobs := nBatch * outC
	totalMACs := int64(totalJobs) * int64(outSpatial) * int64(wKernelElems)
	workers := 1
	if totalMACs >= 65536 {
		workers = quantWorkers(max(totalJobs, 1))
	}

	return runParallelRows(ctx, workers, totalJobs, func(jobStart, jobEnd int) error {
		for job := jobStart; job < jobEnd; job++ {
			if (job-jobStart)&15 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			n := job / outC
			m := job % outC
			g := m / outPerGroup
			cBase := g * cPerGroup
			xBatchBase := n * inC * inSpatial
			wBase := m * wKernelElems
			yBase := (n*outC + m) * outSpatial
			ySlice := outVals[yBase : yBase+outSpatial]

			if isPointwise {
				for ic := 0; ic < cPerGroup; ic++ {
					wv := int32(wBuf[wBase+ic])
					if wv == 0 {
						continue
					}

					xSlice := xBuf[xBatchBase+(cBase+ic)*inSpatial : xBatchBase+(cBase+ic+1)*inSpatial]
					_ = xSlice[outSpatial-1]
					_ = ySlice[outSpatial-1]
					hw := 0
					for ; hw+3 < outSpatial; hw += 4 {
						ySlice[hw] += wv * int32(xSlice[hw])
						ySlice[hw+1] += wv * int32(xSlice[hw+1])
						ySlice[hw+2] += wv * int32(xSlice[hw+2])
						ySlice[hw+3] += wv * int32(xSlice[hw+3])
					}

					for ; hw < outSpatial; hw++ {
						ySlice[hw] += wv * int32(xSlice[hw])
					}
				}

				continue
			}

			for ic := 0; ic < cPerGroup; ic++ {
				xChanBase := xBatchBase + (cBase+ic)*inSpatial
				wChanBase := wBase + ic*kH*kW
				for kh := 0; kh < kH; kh++ {
					khOff := kh*dilH - padTop
					for kw := 0; kw < kW; kw++ {
						wv := int32(wBuf[wChanBase+kh*kW+kw])
						if wv == 0 {
							continue
						}

						kwOff := kw*dilW - padLeft
						owMin, owMax := convWBounds(inW, outW, kwOff, strideW)
						if owMin >= owMax {
							continue
						}

						for oh := 0; oh < outH; oh++ {
							ih := oh*strideH + khOff
							if ih < 0 || ih >= inH {
								continue
							}

							xRow := xBuf[xChanBase+ih*inW:]
							yRow := ySlice[oh*outW:]
							if strideW == 1 {
								ow := owMin
								for ; ow+3 < owMax; ow += 4 {
									yRow[ow] += wv * int32(xRow[ow+kwOff])
									yRow[ow+1] += wv * int32(xRow[ow+1+kwOff])
									yRow[ow+2] += wv * int32(xRow[ow+2+kwOff])
									yRow[ow+3] += wv * int32(xRow[ow+3+kwOff])
								}

								for ; ow < owMax; ow++ {
									yRow[ow] += wv * int32(xRow[ow+kwOff])
								}
							} else {
								for ow := owMin; ow < owMax; ow++ {
									yRow[ow] += wv * int32(xRow[ow*strideW+kwOff])
								}
							}
						}
					}
				}
			}
		}

		return nil
	})
}

func validateRankAndDims(op string, shape []int64, limits Limits) (err error) {
	if len(shape) > limits.MaxRank {
		return fmt.Errorf("%w: %s output rank %d exceeds limit %d", ErrLimit, op, len(shape), limits.MaxRank)
	}

	for _, dim := range shape {
		if dim > limits.MaxDimension {
			return fmt.Errorf("%w: %s output dimension %d exceeds limit %d", ErrLimit, op, dim, limits.MaxDimension)
		}
	}

	return nil
}

func validateMatMulZPShape(name string, zpShape []int64, dataRank int, targetDim int64) (err error) {
	if len(zpShape) > 1 {
		return fmt.Errorf("%w: MatMulInteger %s must be scalar or 1D", ErrInvalidModel, name)
	}

	if len(zpShape) == 1 && zpShape[0] != 1 {
		if dataRank < 2 || zpShape[0] != targetDim {
			return fmt.Errorf("%w: MatMulInteger %s shape %v incompatible with dim %d", ErrInvalidModel, name, zpShape, targetDim)
		}
	}

	return nil
}

func readZeroPointsInt16(hasZP bool, dataType DataType, ext extValue) (out []int16) {
	if !hasZP {
		return nil
	}

	if dataType == Uint8 {
		vals := ext.uint8s.values
		out = make([]int16, len(vals))
		for i, v := range vals {
			out[i] = int16(v)
		}

		return out
	}

	vals := ext.int8s.values
	out = make([]int16, len(vals))
	for i, v := range vals {
		out[i] = int16(v)
	}

	return out
}

func readZeroPointsInt32(hasZP bool, dataType DataType, ext extValue) (out []int32) {
	if !hasZP {
		return nil
	}

	if dataType == Uint8 {
		vals := ext.uint8s.values
		out = make([]int32, len(vals))
		for i, v := range vals {
			out[i] = int32(v)
		}

		return out
	}

	vals := ext.int8s.values
	out = make([]int32, len(vals))
	for i, v := range vals {
		out[i] = int32(v)
	}

	return out
}

func copySubInt8OrUint8(srcU8 []uint8, srcI8 []int8, offset int, dst []int32, zp int32) (sum int32) {
	if srcU8 != nil {
		src := srcU8[offset : offset+len(dst)]
		for i, v := range src {
			d := int32(v) - zp
			dst[i] = d
			sum += d
		}

		return sum
	}

	src := srcI8[offset : offset+len(dst)]
	for i, v := range src {
		d := int32(v) - zp
		dst[i] = d
		sum += d
	}

	return sum
}

func matMulRowRange[T uint8 | int8](
	aRow []int32,
	aSum int32,
	b []T,
	bZP []int32,
	bZPScalar bool,
	kDim, nDim, nStart, nEnd int,
	outRow []int32,
) {
	const tileN = 1024
	for tStart := nStart; tStart < nEnd; tStart += tileN {
		tEnd := min(tStart+tileN, nEnd)
		outTile := outRow[tStart:tEnd]
		k := 0
		for ; k+3 < kDim; k += 4 {
			a0, a1, a2, a3 := aRow[k], aRow[k+1], aRow[k+2], aRow[k+3]
			b0 := b[k*nDim+tStart : k*nDim+tEnd]
			b1 := b[(k+1)*nDim+tStart : (k+1)*nDim+tEnd]
			b2 := b[(k+2)*nDim+tStart : (k+2)*nDim+tEnd]
			b3 := b[(k+3)*nDim+tStart : (k+3)*nDim+tEnd]
			for idx := range outTile {
				outTile[idx] += a0*int32(b0[idx]) + a1*int32(b1[idx]) + a2*int32(b2[idx]) + a3*int32(b3[idx])
			}
		}

		for ; k < kDim; k++ {
			ak := aRow[k]
			bk := b[k*nDim+tStart : k*nDim+tEnd]
			for idx := range outTile {
				outTile[idx] += ak * int32(bk[idx])
			}
		}

		if len(bZP) > 0 {
			if bZPScalar {
				if bz := bZP[0]; bz != 0 {
					sub := bz * aSum
					for idx := range outTile {
						outTile[idx] -= sub
					}
				}
			} else {
				zpSlice := bZP[tStart:tEnd]
				for idx := range outTile {
					outTile[idx] -= zpSlice[idx] * aSum
				}
			}
		}
	}
}

func convWBounds(inW, outW, kwOff, strideW int) (owMin, owMax int) {
	if kwOff < 0 {
		owMin = (-kwOff + strideW - 1) / strideW
	}

	limit := inW - kwOff
	if limit > 0 {
		owMax = (limit + strideW - 1) / strideW
	}

	if owMin < 0 {
		owMin = 0
	}

	if owMax > outW {
		owMax = outW
	}

	return owMin, owMax
}

func broadcastBatchStrides(inBatch, outBatch []int64) (strides []int) {
	if len(outBatch) == 0 {
		return nil
	}

	strides = make([]int, len(outBatch))
	stride := 1
	offset := len(outBatch) - len(inBatch)
	for axis := len(inBatch) - 1; axis >= 0; axis-- {
		dim := int(inBatch[axis])
		if dim > 1 {
			strides[offset+axis] = stride
		}

		stride *= dim
	}

	return strides
}

func batchOffsets(batchIdx int, outBatch []int64, aStrides, bStrides []int) (aOff, bOff int) {
	rem := batchIdx
	for axis := len(outBatch) - 1; axis >= 0; axis-- {
		dim := int(outBatch[axis])
		coord := rem % dim
		rem /= dim
		aOff += coord * aStrides[axis]
		bOff += coord * bStrides[axis]
	}

	return aOff, bOff
}
