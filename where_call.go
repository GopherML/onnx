package onnx

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newWhereCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *whereCall, err error) {
	if len(inputs) != 3 {
		return nil, fmt.Errorf("%w: Where requires three inputs", ErrInvalidModel)
	}

	condType, condShape, condBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if condType != Bool {
		return nil, fmt.Errorf("%w: Where condition input must be bool", ErrInvalidModel)
	}

	xType, xShape, xBytes := valueSlotMeta(inputs[1], extAt(extInputs, 1))
	yType, yShape, yBytes := valueSlotMeta(inputs[2], extAt(extInputs, 2))
	if xType == Invalid || yType == Invalid {
		return nil, fmt.Errorf("%w: Where requires valid X and Y inputs", ErrInvalidModel)
	}

	if xType != yType {
		return nil, fmt.Errorf("%w: Where X and Y input types differ (%v vs %v)", ErrInvalidModel, xType, yType)
	}

	if !isSupportedShapeDataType(xType) {
		return nil, fmt.Errorf("%w: Where input type %v unsupported", ErrInvalidModel, xType)
	}

	var c whereCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = xType
	c.condShape = condShape
	c.xShape = xShape
	c.yShape = yShape

	if c.shape, err = operators.ResolveBroadcastShape(condShape, xShape, yShape); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidModel, err)
	}

	if len(c.shape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: Where output rank", ErrLimit)
	}

	for _, size := range c.shape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: Where output dimension", ErrLimit)
		}
	}

	if c.elements, c.bytes, err = validateShape(c.shape, c.dataType); err != nil {
		return nil, fmt.Errorf("%w: Where output: %w", ErrLimit, err)
	}

	if c.bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: Where output bytes %d exceeds limit %d", ErrLimit, c.bytes, limits.MaxTensorBytes)
	}

	if c.bytes > 0 {
		if c.workspace, err = sumScratch(condBytes, xBytes, yBytes); err != nil {
			return nil, err
		}
	}

	return &c, nil
}

type whereCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	condShape []int64
	xShape    []int64
	yShape    []int64
	shape     []int64
	elements  int64
	bytes     int64
	workspace int64
}

func (c *whereCall) run(ctx context.Context) (numeric *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.elements == 0 {
		switch c.dataType {
		case Bool:
			if extOut.bools, err = newZeroBoolTensor(c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Where bool destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		case Int32:
			if extOut.int32s, err = newZeroScalarTensor[int32](Int32, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Where int32 destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		case Float16:
			if extOut.float16s, err = newZeroScalarTensor[uint16](Float16, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Where float16 destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if numeric, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Where destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	}

	condVals := c.extInputs[0].bools.values
	outLen := int(c.elements)

	switch c.dataType {
	case Float32:
		var (
			xVals   []float32
			yVals   []float32
			outVals []float32
		)

		if xVals, err = c.inputs[1].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Where float32 X input: %w", ErrInvalidModel, err)
		}

		if yVals, err = c.inputs[2].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Where float32 Y input: %w", ErrInvalidModel, err)
		}

		if outVals, err = whereSlices(ctx, condVals, xVals, yVals, c.condShape, c.xShape, c.yShape, c.shape, outLen); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Where float32 destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Int64:
		var (
			xVals   []int64
			yVals   []int64
			outVals []int64
		)

		if xVals, err = c.inputs[1].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Where int64 X input: %w", ErrInvalidModel, err)
		}

		if yVals, err = c.inputs[2].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Where int64 Y input: %w", ErrInvalidModel, err)
		}

		if outVals, err = whereSlices(ctx, condVals, xVals, yVals, c.condShape, c.xShape, c.yShape, c.shape, outLen); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Where int64 destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if outVals, err = whereSlices(ctx, condVals, c.extInputs[1].int32s.values, c.extInputs[2].int32s.values, c.condShape, c.xShape, c.yShape, c.shape, outLen); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if outVals, err = whereSlices(ctx, condVals, c.extInputs[1].float16s.values, c.extInputs[2].float16s.values, c.condShape, c.xShape, c.yShape, c.shape, outLen); err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	default:
		var outVals []bool
		if outVals, err = whereSlices(ctx, condVals, c.extInputs[1].bools.values, c.extInputs[2].bools.values, c.condShape, c.xShape, c.yShape, c.shape, outLen); err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	}
}

func whereSlices[T float32 | int64 | bool | int32 | uint16](
	ctx context.Context,
	condVals []bool,
	xVals []T,
	yVals []T,
	condShape []int64,
	xShape []int64,
	yShape []int64,
	outShape []int64,
	outLen int,
) (outVals []T, err error) {
	outVals = make([]T, outLen)
	switch {
	case slices.Equal(condShape, outShape) && slices.Equal(xShape, outShape) && slices.Equal(yShape, outShape):
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if condVals[index] {
				outVals[index] = xVals[index]
			} else {
				outVals[index] = yVals[index]
			}
		}
	case len(condVals) == 1 && slices.Equal(xShape, outShape) && slices.Equal(yShape, outShape):
		if condVals[0] {
			copy(outVals, xVals)
		} else {
			copy(outVals, yVals)
		}
	default:
		rank := len(outShape)
		condStrides := broadcastStrides(condShape, rank)
		xStrides := broadcastStrides(xShape, rank)
		yStrides := broadcastStrides(yShape, rank)
		coords := make([]int64, rank)
		var (
			condIdx int
			xIdx    int
			yIdx    int
		)

		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if condVals[condIdx] {
				outVals[index] = xVals[xIdx]
			} else {
				outVals[index] = yVals[yIdx]
			}

			for axis := rank - 1; axis >= 0; axis-- {
				coords[axis]++
				condIdx += condStrides[axis]
				xIdx += xStrides[axis]
				yIdx += yStrides[axis]
				if coords[axis] < outShape[axis] {
					break
				}

				condIdx -= int(outShape[axis]) * condStrides[axis]
				xIdx -= int(outShape[axis]) * xStrides[axis]
				yIdx -= int(outShape[axis]) * yStrides[axis]
				coords[axis] = 0
			}
		}
	}

	return outVals, ctx.Err()
}
