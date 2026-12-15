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
	var c dynamicQuantCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs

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

	var workspace int64
	if elements > 0 && kA > 0 {
		rowScratch, scratchErr := checkedScratch(kA, 4*int64(runtime.GOMAXPROCS(0)))
		if scratchErr != nil {
			return scratchErr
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

	var workspace int64
	if elements > 0 {
		_, xBytes, xErr := validateShape(xShape, Int32)
		if xErr != nil {
			return fmt.Errorf("%w: ConvInteger input scratch: %w", ErrLimit, xErr)
		}

		_, wBytes, wErr := validateShape(wShape, Int32)
		if wErr != nil {
			return fmt.Errorf("%w: ConvInteger weight scratch: %w", ErrLimit, wErr)
		}

		if workspace, err = sumScratch(xBytes, wBytes); err != nil {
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

	minX := 0.0
	maxX := 0.0
	for idx, v := range xVals {
		if idx&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, nil, err
			}
		}

		fv := float64(v)
		if fv < minX {
			minX = fv
		}

		if fv > maxX {
			maxX = fv
		}
	}

	yScale := float32((maxX - minX) / 255.0)
	yVals := make([]uint8, len(xVals))
	var zp uint8
	if yScale != 0 {
		scaleF64 := float64(yScale)
		zp = saturateUint8(math.RoundToEven(-minX / scaleF64))
		zpF64 := float64(zp)
		for idx, v := range xVals {
			if idx&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, nil, err
				}
			}

			q := math.RoundToEven(float64(v/yScale)) + zpF64
			yVals[idx] = saturateUint8(q)
		}
	}

	var yScaleTensor *tensor.Tensor
	if yScaleTensor, err = tensor.FromFloat32(nil, []float32{yScale}); err != nil {
		return nil, nil, fmt.Errorf("construct DynamicQuantizeLinear scale: %w", err)
	}

	yOut := extValue{uint8s: newOwnedScalarTensor(Uint8, c.outShapes[0], yVals)}
	zpOut := extValue{uint8s: newOwnedScalarTensor(Uint8, nil, []uint8{zp})}
	return []*tensor.Tensor{nil, yScaleTensor, nil}, []extValue{yOut, {}, zpOut}, ctx.Err()
}

func (c *dynamicQuantCall) runMatMulInteger(ctx context.Context) (outputs []*tensor.Tensor, extOutputs []extValue, err error) {
	if c.elements == 0 {
		var outZero *scalarTensor[int32]
		if outZero, err = newZeroScalarTensor[int32](Int32, c.outShapes[0]); err != nil {
			return nil, nil, fmt.Errorf("allocate MatMulInteger destination: %w", err)
		}

		return nil, []extValue{{int32s: outZero}}, ctx.Err()
	}

	outVals := make([]int32, int(c.elements))
	if c.kDim == 0 {
		outExt := extValue{int32s: newOwnedScalarTensor(Int32, c.outShapes[0], outVals)}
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

	aZP := readZeroPointsInt32(c.hasAZP, c.aType, extAt(c.extInputs, 2))
	bZP := readZeroPointsInt32(c.hasBZP, c.bType, extAt(c.extInputs, 3))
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
	bZPScalar := len(bZP) == 1

	totalRows := int(batchCount) * m
	totalMACs := batchCount * c.mDim * c.kDim * c.nDim
	workers := 1
	if totalMACs >= 65536 {
		workers = min(runtime.GOMAXPROCS(0), max(totalRows, 1))
	}

	if batchCount == 1 && m == 1 && totalMACs >= 65536 && n >= 64 {
		aRow := make([]int32, k)
		az := int32(0)
		if len(aZP) > 0 {
			az = aZP[0]
		}

		aSum := copySubInt8OrUint8(aU8, aI8, 0, aRow, az)
		nWorkers := min(runtime.GOMAXPROCS(0), n/32)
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
				return nil, nil, err
			}

			outExt := extValue{int32s: newOwnedScalarTensor(Int32, c.outShapes[0], outVals)}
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
		return nil, nil, err
	}

	outExt := extValue{int32s: newOwnedScalarTensor(Int32, c.outShapes[0], outVals)}
	return nil, []extValue{outExt}, ctx.Err()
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

	xZPs := readZeroPointsInt32(c.hasAZP, c.aType, extAt(c.extInputs, 2))
	xZP := int32(0)
	if len(xZPs) == 1 {
		xZP = xZPs[0]
	}

	wZPs := readZeroPointsInt32(c.hasBZP, c.bType, extAt(c.extInputs, 3))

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

	xTotal := nBatch * inC * inH * inW
	xBuf := make([]int32, xTotal)
	copySubInt8OrUint8(xU8, xI8, 0, xBuf, xZP)

	wKernelElems := cPerGroup * kH * kW
	wBuf := make([]int32, outC*wKernelElems)
	for m := 0; m < outC; m++ {
		if m&63 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, nil, err
			}
		}

		wz := int32(0)
		if len(wZPs) == 1 {
			wz = wZPs[0]
		} else if len(wZPs) > 1 {
			wz = wZPs[m]
		}

		off := m * wKernelElems
		copySubInt8OrUint8(wU8, wI8, off, wBuf[off:off+wKernelElems], wz)
	}

	outVals := make([]int32, int(c.elements))
	strideH := int(c.conv.Strides[0])
	strideW := int(c.conv.Strides[1])
	dilH := int(c.conv.Dilations[0])
	dilW := int(c.conv.Dilations[1])
	padTop := int(c.conv.Pads[0])
	padLeft := int(c.conv.Pads[1])

	isPointwise := kH == 1 && kW == 1 && strideH == 1 && strideW == 1 && padTop == 0 && padLeft == 0 && c.conv.Pads[2] == 0 && c.conv.Pads[3] == 0 && inH == outH && inW == outW
	totalJobs := nBatch * outC
	totalMACs := int64(totalJobs) * int64(outH) * int64(outW) * int64(wKernelElems)
	workers := 1
	if totalMACs >= 65536 {
		workers = min(runtime.GOMAXPROCS(0), max(totalJobs, 1))
	}

	inSpatial := inH * inW
	outSpatial := outH * outW
	if err = runParallelRows(ctx, workers, totalJobs, func(jobStart, jobEnd int) error {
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
					wv := wBuf[wBase+ic]
					if wv == 0 {
						continue
					}

					xSlice := xBuf[xBatchBase+(cBase+ic)*inSpatial : xBatchBase+(cBase+ic+1)*inSpatial]
					for hw := 0; hw < outSpatial; hw++ {
						ySlice[hw] += wv * xSlice[hw]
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
						wv := wBuf[wChanBase+kh*kW+kw]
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
								for ow := owMin; ow < owMax; ow++ {
									yRow[ow] += wv * xRow[ow+kwOff]
								}
							} else {
								for ow := owMin; ow < owMax; ow++ {
									yRow[ow] += wv * xRow[ow*strideW+kwOff]
								}
							}
						}
					}
				}
			}
		}

		return nil
	}); err != nil {
		return nil, nil, err
	}

	outExt := extValue{int32s: newOwnedScalarTensor(Int32, c.outShapes[0], outVals)}
	return nil, []extValue{outExt}, ctx.Err()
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

func runParallelRows(ctx context.Context, workers, total int, fn func(start, end int) error) (err error) {
	if workers <= 1 || total <= 1 {
		return fn(0, total)
	}

	var (
		wg       sync.WaitGroup
		errOnce  sync.Once
		firstErr error
	)

	chunk := (total + workers - 1) / workers
	for w := 0; w < workers; w++ {
		start := w * chunk
		if start >= total {
			break
		}

		end := min(start+chunk, total)
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			if ctx.Err() != nil {
				errOnce.Do(func() { firstErr = ctx.Err() })
				return
			}

			if callErr := fn(s, e); callErr != nil {
				errOnce.Do(func() { firstErr = callErr })
			}
		}(start, end)
	}

	wg.Wait()
	return firstErr
}
