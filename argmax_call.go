package onnx

import (
	"context"
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newArgMaxCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *argMaxCall, err error) {
	if len(inputs) != 1 || (inputs[0] == nil && extAt(extInputs, 0).isZero()) {
		return nil, fmt.Errorf("%w: ArgMax requires one input tensor", ErrInvalidModel)
	}

	dt, inShape, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if !isArgMaxDataType(dt) {
		return nil, fmt.Errorf("%w: ArgMax input dtype %v unsupported", ErrInvalidModel, dt)
	}

	var (
		outShape []int64
		normAxis int
	)

	if outShape, normAxis, err = operators.ResolveArgMaxShape(inShape, step.Axis, step.KeepDims); err != nil {
		return nil, err
	}

	if len(outShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: ArgMax output rank %d exceeds limit %d", ErrLimit, len(outShape), limits.MaxRank)
	}

	for axis, size := range outShape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: ArgMax output axis %d size %d exceeds limit %d", ErrLimit, axis, size, limits.MaxDimension)
		}
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(outShape, Int64); err != nil {
		return nil, fmt.Errorf("%w: ArgMax output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: ArgMax output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var c argMaxCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dt
	c.inShape = inShape
	c.axis = normAxis
	c.shape = outShape
	c.elements = elements
	c.bytes = bytes
	c.workspace = inBytes
	return &c, nil
}

type argMaxCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	inShape   []int64
	axis      int
	shape     []int64
	elements  int64
	bytes     int64
	workspace int64
}

func isArgMaxDataType(dt DataType) (supported bool) {
	switch dt {
	case Float32, Float16, Int64, Int32, Int8, Uint8:
		return true
	}

	return false
}

func (c *argMaxCall) run(ctx context.Context) (out *tensor.Tensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if c.elements == 0 {
		if out, err = tensor.New(Int64, c.shape); err != nil {
			return nil, fmt.Errorf("allocate ArgMax destination: %w", err)
		}

		return out, ctx.Err()
	}

	outer := 1
	for _, dim := range c.inShape[:c.axis] {
		outer *= int(dim)
	}

	axisDim := int(c.inShape[c.axis])
	inner := 1
	for _, dim := range c.inShape[c.axis+1:] {
		inner *= int(dim)
	}

	var outVals []int64
	switch c.dataType {
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read ArgMax float32 input: %w", ErrInvalidModel, err)
		}

		outVals, err = argMaxSlice(ctx, inVals, outer, axisDim, inner, c.step.SelectLastIndex)
	case Int64:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read ArgMax int64 input: %w", ErrInvalidModel, err)
		}

		outVals, err = argMaxSlice(ctx, inVals, outer, axisDim, inner, c.step.SelectLastIndex)
	case Int32:
		outVals, err = argMaxSlice(ctx, c.extInputs[0].int32s.values, outer, axisDim, inner, c.step.SelectLastIndex)
	case Int8:
		outVals, err = argMaxSlice(ctx, c.extInputs[0].int8s.values, outer, axisDim, inner, c.step.SelectLastIndex)
	case Uint8:
		outVals, err = argMaxSlice(ctx, c.extInputs[0].uint8s.values, outer, axisDim, inner, c.step.SelectLastIndex)
	case Float16:
		outVals, err = argMaxFloat16Slice(ctx, c.extInputs[0].float16s.values, outer, axisDim, inner, c.step.SelectLastIndex)
	}

	if err != nil {
		return nil, err
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("construct ArgMax int64 destination: %w", err)
	}

	return out, ctx.Err()
}

func argMaxSlice[T float32 | int64 | int32 | int8 | uint8](
	ctx context.Context,
	inVals []T,
	outer int,
	axisDim int,
	inner int,
	selectLast bool,
) (outVals []int64, err error) {
	outVals = make([]int64, outer*inner)
	if inner == 1 {
		for o := 0; o < outer; o++ {
			if o&1023 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			base := o * axisDim
			bestVal := inVals[base]
			var bestIdx int64
			if selectLast {
				for k := 1; k < axisDim; k++ {
					if v := inVals[base+k]; v >= bestVal {
						bestVal = v
						bestIdx = int64(k)
					}
				}
			} else {
				for k := 1; k < axisDim; k++ {
					if v := inVals[base+k]; v > bestVal {
						bestVal = v
						bestIdx = int64(k)
					}
				}
			}

			outVals[o] = bestIdx
		}

		return outVals, ctx.Err()
	}

	stride := axisDim * inner
	for o := 0; o < outer; o++ {
		outBase := o * inner
		inBase := o * stride
		for i := 0; i < inner; i++ {
			if (outBase+i)&1023 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			pos := inBase + i
			bestVal := inVals[pos]
			var bestIdx int64
			if selectLast {
				for k := 1; k < axisDim; k++ {
					if v := inVals[pos+k*inner]; v >= bestVal {
						bestVal = v
						bestIdx = int64(k)
					}
				}
			} else {
				for k := 1; k < axisDim; k++ {
					if v := inVals[pos+k*inner]; v > bestVal {
						bestVal = v
						bestIdx = int64(k)
					}
				}
			}

			outVals[outBase+i] = bestIdx
		}
	}

	return outVals, ctx.Err()
}

func argMaxFloat16Slice(
	ctx context.Context,
	inBits []uint16,
	outer int,
	axisDim int,
	inner int,
	selectLast bool,
) (outVals []int64, err error) {
	outVals = make([]int64, outer*inner)
	stride := axisDim * inner
	for o := 0; o < outer; o++ {
		outBase := o * inner
		inBase := o * stride
		for i := 0; i < inner; i++ {
			if (outBase+i)&1023 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			pos := inBase + i
			bestVal := float16ToFloat32(inBits[pos])
			var bestIdx int64
			if selectLast {
				for k := 1; k < axisDim; k++ {
					if v := float16ToFloat32(inBits[pos+k*inner]); v >= bestVal {
						bestVal = v
						bestIdx = int64(k)
					}
				}
			} else {
				for k := 1; k < axisDim; k++ {
					if v := float16ToFloat32(inBits[pos+k*inner]); v > bestVal {
						bestVal = v
						bestIdx = int64(k)
					}
				}
			}

			outVals[outBase+i] = bestIdx
		}
	}

	return outVals, ctx.Err()
}
