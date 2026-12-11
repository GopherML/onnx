package onnx

import (
	"context"
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func isLogicOperator(operator string) (ok bool) {
	switch operator {
	case "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Not", "And", "Or":
		return true
	}

	return false
}

func newLogicCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *logicCall, err error) {
	var c logicCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs

	if step.Operator == "Not" {
		if len(inputs) != 1 {
			return nil, fmt.Errorf("%w: Not requires one input", ErrInvalidModel)
		}

		inType, inShape, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if inType != Bool {
			return nil, fmt.Errorf("%w: Not input must be bool", ErrInvalidModel)
		}

		c.dataType = Bool
		c.leftShape = inShape
		c.shape = inShape
		if err = c.validateOutput(limits, inBytes); err != nil {
			return nil, err
		}

		return &c, nil
	}

	if len(inputs) != 2 {
		return nil, fmt.Errorf("%w: %s requires two inputs", ErrInvalidModel, step.Operator)
	}

	leftType, leftShape, leftBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	rightType, rightShape, rightBytes := valueSlotMeta(inputs[1], extAt(extInputs, 1))
	if leftType == Invalid || rightType == Invalid {
		return nil, fmt.Errorf("%w: %s requires two valid inputs", ErrInvalidModel, step.Operator)
	}

	if leftType != rightType {
		return nil, fmt.Errorf("%w: %s input types differ (%v vs %v)", ErrInvalidModel, step.Operator, leftType, rightType)
	}

	if step.Operator == "And" || step.Operator == "Or" {
		if leftType != Bool {
			return nil, fmt.Errorf("%w: %s inputs must be bool", ErrInvalidModel, step.Operator)
		}
	} else if leftType != Float32 && leftType != Int64 && leftType != Int32 {
		return nil, fmt.Errorf("%w: %s input type %v unsupported", ErrInvalidModel, step.Operator, leftType)
	}

	c.dataType = leftType
	c.leftShape = leftShape
	c.rightShape = rightShape

	if c.shape, err = operators.ResolveBroadcastShape(leftShape, rightShape); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidModel, err)
	}

	if err = c.validateOutput(limits, leftBytes, rightBytes); err != nil {
		return nil, err
	}

	return &c, nil
}

type logicCall struct {
	step       operators.Step
	inputs     []*tensor.Tensor
	extInputs  []extValue
	dataType   DataType
	leftShape  []int64
	rightShape []int64
	shape      []int64
	bytes      int64
	workspace  int64
}

func (c *logicCall) validateOutput(limits Limits, inputBytes ...int64) (err error) {
	if len(c.shape) > limits.MaxRank {
		return fmt.Errorf("%w: %s output rank", ErrLimit, c.step.Operator)
	}

	for _, size := range c.shape {
		if size > limits.MaxDimension {
			return fmt.Errorf("%w: %s output dimension", ErrLimit, c.step.Operator)
		}
	}

	if _, c.bytes, err = validateShape(c.shape, Bool); err != nil {
		return fmt.Errorf("%w: %s output: %w", ErrLimit, c.step.Operator, err)
	}

	if c.bytes > limits.MaxTensorBytes {
		return fmt.Errorf("%w: %s output bytes %d exceeds limit %d", ErrLimit, c.step.Operator, c.bytes, limits.MaxTensorBytes)
	}

	if c.bytes > 0 {
		if c.workspace, err = sumScratch(inputBytes...); err != nil {
			return err
		}
	}

	return nil
}

func (c *logicCall) run(ctx context.Context) (out *boolTensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if c.bytes == 0 {
		return newZeroBoolTensor(c.shape)
	}

	outLen := int(c.bytes)
	if c.step.Operator == "Not" {
		inVals := c.extInputs[0].bools.values
		outVals := make([]bool, outLen)
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = !inVals[index]
		}

		return newOwnedBoolTensor(c.shape, outVals), ctx.Err()
	}

	var outVals []bool
	switch c.dataType {
	case Float32:
		var (
			leftVals  []float32
			rightVals []float32
		)

		if leftVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read %s float32 left input: %w", ErrInvalidModel, c.step.Operator, err)
		}

		if rightVals, err = c.inputs[1].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read %s float32 right input: %w", ErrInvalidModel, c.step.Operator, err)
		}

		outVals, err = broadcastBoolBinary(ctx, leftVals, rightVals, c.leftShape, c.rightShape, c.shape, outLen, compareOrdered[float32](c.step.Operator))
	case Int64:
		var (
			leftVals  []int64
			rightVals []int64
		)

		if leftVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read %s int64 left input: %w", ErrInvalidModel, c.step.Operator, err)
		}

		if rightVals, err = c.inputs[1].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read %s int64 right input: %w", ErrInvalidModel, c.step.Operator, err)
		}

		outVals, err = broadcastBoolBinary(ctx, leftVals, rightVals, c.leftShape, c.rightShape, c.shape, outLen, compareOrdered[int64](c.step.Operator))
	case Int32:
		outVals, err = broadcastBoolBinary(ctx, c.extInputs[0].int32s.values, c.extInputs[1].int32s.values, c.leftShape, c.rightShape, c.shape, outLen, compareOrdered[int32](c.step.Operator))
	case Bool:
		fn := func(a, b bool) bool { return a && b }
		if c.step.Operator == "Or" {
			fn = func(a, b bool) bool { return a || b }
		}

		outVals, err = broadcastBoolBinary(ctx, c.extInputs[0].bools.values, c.extInputs[1].bools.values, c.leftShape, c.rightShape, c.shape, outLen, fn)
	}

	if err != nil {
		return nil, err
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return newOwnedBoolTensor(c.shape, outVals), nil
}

func compareOrdered[T float32 | int64 | int32](operator string) func(T, T) bool {
	switch operator {
	case "Less":
		return func(a, b T) bool { return a < b }
	case "LessOrEqual":
		return func(a, b T) bool { return a <= b }
	case "Greater":
		return func(a, b T) bool { return a > b }
	default:
		return func(a, b T) bool { return a >= b }
	}
}
