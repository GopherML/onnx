package onnx

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newEqualCall(step operators.Step, inputs []*tensor.Tensor, boolInputs []*boolTensor, limits Limits) (out *equalCall, err error) {
	if len(inputs) != 2 {
		return nil, fmt.Errorf("%w: Equal requires two inputs", ErrInvalidModel)
	}

	leftType, leftShape, leftBytes := valueSlotMeta(inputs[0], boolAt(boolInputs, 0))
	rightType, rightShape, rightBytes := valueSlotMeta(inputs[1], boolAt(boolInputs, 1))
	if leftType == Invalid || rightType == Invalid {
		return nil, fmt.Errorf("%w: Equal requires two valid inputs", ErrInvalidModel)
	}

	if leftType != rightType {
		return nil, fmt.Errorf("%w: Equal input types differ (%v vs %v)", ErrInvalidModel, leftType, rightType)
	}

	if leftType != Float32 && leftType != Int64 && leftType != Bool {
		return nil, fmt.Errorf("%w: Equal input type %v unsupported", ErrInvalidModel, leftType)
	}

	var c equalCall
	c.step = step
	c.inputs = inputs
	c.boolInputs = boolInputs
	c.dataType = leftType
	c.leftShape = leftShape
	c.rightShape = rightShape

	if c.shape, err = operators.ResolveBroadcastShape(leftShape, rightShape); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidModel, err)
	}

	if len(c.shape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: Equal output rank", ErrLimit)
	}

	for _, size := range c.shape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: Equal output dimension", ErrLimit)
		}
	}

	if _, c.bytes, err = validateShape(c.shape, Bool); err != nil {
		return nil, fmt.Errorf("%w: Equal output: %w", ErrLimit, err)
	}

	if c.bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: Equal output bytes %d exceeds limit %d", ErrLimit, c.bytes, limits.MaxTensorBytes)
	}

	if c.bytes > 0 {
		if c.workspace, err = sumScratch(leftBytes, rightBytes); err != nil {
			return nil, err
		}
	}

	return &c, nil
}

type equalCall struct {
	step       operators.Step
	inputs     []*tensor.Tensor
	boolInputs []*boolTensor
	dataType   DataType
	leftShape  []int64
	rightShape []int64
	shape      []int64
	bytes      int64
	workspace  int64
}

func (c *equalCall) run(ctx context.Context) (out *boolTensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if c.bytes == 0 {
		return newZeroBoolTensor(c.shape)
	}

	var outVals []bool
	switch c.dataType {
	case Float32:
		var (
			leftVals  []float32
			rightVals []float32
		)

		if leftVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Equal float32 left input: %w", ErrInvalidModel, err)
		}

		if rightVals, err = c.inputs[1].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Equal float32 right input: %w", ErrInvalidModel, err)
		}

		outVals, err = broadcastBoolBinary(ctx, leftVals, rightVals, c.leftShape, c.rightShape, c.shape, int(c.bytes), func(a, b float32) bool { return a == b })
	case Int64:
		var (
			leftVals  []int64
			rightVals []int64
		)

		if leftVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read Equal int64 left input: %w", ErrInvalidModel, err)
		}

		if rightVals, err = c.inputs[1].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read Equal int64 right input: %w", ErrInvalidModel, err)
		}

		outVals, err = broadcastBoolBinary(ctx, leftVals, rightVals, c.leftShape, c.rightShape, c.shape, int(c.bytes), func(a, b int64) bool { return a == b })
	case Bool:
		outVals, err = broadcastBoolBinary(ctx, c.boolInputs[0].values, c.boolInputs[1].values, c.leftShape, c.rightShape, c.shape, int(c.bytes), func(a, b bool) bool { return a == b })
	}

	if err != nil {
		return nil, err
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return newOwnedBoolTensor(c.shape, outVals), nil
}

func broadcastBoolBinary[T float32 | int64 | bool](
	ctx context.Context,
	leftVals []T,
	rightVals []T,
	leftShape []int64,
	rightShape []int64,
	outShape []int64,
	outLen int,
	fn func(T, T) bool,
) (outVals []bool, err error) {
	outVals = make([]bool, outLen)
	switch {
	case slices.Equal(leftShape, rightShape):
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = fn(leftVals[index], rightVals[index])
		}
	case len(rightVals) == 1:
		right := rightVals[0]
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = fn(leftVals[index], right)
		}
	case len(leftVals) == 1:
		left := leftVals[0]
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = fn(left, rightVals[index])
		}
	default:
		rank := len(outShape)
		leftStrides := broadcastStrides(leftShape, rank)
		rightStrides := broadcastStrides(rightShape, rank)
		coords := make([]int64, rank)
		var (
			leftIdx  int
			rightIdx int
		)

		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = fn(leftVals[leftIdx], rightVals[rightIdx])
			for axis := rank - 1; axis >= 0; axis-- {
				coords[axis]++
				leftIdx += leftStrides[axis]
				rightIdx += rightStrides[axis]
				if coords[axis] < outShape[axis] {
					break
				}

				leftIdx -= int(outShape[axis]) * leftStrides[axis]
				rightIdx -= int(outShape[axis]) * rightStrides[axis]
				coords[axis] = 0
			}
		}
	}

	return outVals, ctx.Err()
}

func valueSlotMeta(numeric *tensor.Tensor, bools *boolTensor) (dataType DataType, shape []int64, byteSize int64) {
	if bools != nil {
		return Bool, bools.shape, bools.byteSize()
	}

	if numeric != nil {
		return numeric.DataType(), numeric.Shape(), numeric.ByteSize()
	}

	return Invalid, nil, 0
}

func boolAt(boolInputs []*boolTensor, slot int) (out *boolTensor) {
	if slot < 0 || slot >= len(boolInputs) {
		return nil
	}

	return boolInputs[slot]
}
