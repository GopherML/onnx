package onnx

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newTileCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *tileCall, err error) {
	if len(inputs) != 2 || (inputs[0] == nil && extAt(extInputs, 0).isZero()) || inputs[1] == nil {
		return nil, fmt.Errorf("%w: Tile requires input and repeats tensors", ErrInvalidModel)
	}

	dt, inShape, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if !isSupportedShapeDataType(dt) {
		return nil, fmt.Errorf("%w: Tile input dtype %v unsupported", ErrInvalidModel, dt)
	}

	if inputs[1].DataType() != Int64 || inputs[1].Rank() != 1 {
		return nil, fmt.Errorf("%w: Tile repeats input must be 1D int64", ErrInvalidModel)
	}

	var repeats []int64
	if repeats, err = inputs[1].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read Tile repeats: %w", ErrInvalidModel, err)
	}

	var outShape []int64
	if outShape, err = operators.ResolveTileShape(inShape, repeats); err != nil {
		return nil, err
	}

	if len(outShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: Tile output rank %d exceeds limit %d", ErrLimit, len(outShape), limits.MaxRank)
	}

	for axis, size := range outShape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: Tile output axis %d size %d exceeds limit %d", ErrLimit, axis, size, limits.MaxDimension)
		}
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(outShape, dt); err != nil {
		return nil, fmt.Errorf("%w: Tile output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: Tile output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var workspace int64
	if bytes > 0 {
		if workspace, err = sumScratch(inBytes, inputs[1].ByteSize()); err != nil {
			return nil, err
		}
	}

	var c tileCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dt
	c.inShape = inShape
	c.repeats = repeats
	c.shape = outShape
	c.elements = elements
	c.bytes = bytes
	c.workspace = workspace
	return &c, nil
}

type tileCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	inShape   []int64
	repeats   []int64
	shape     []int64
	elements  int64
	bytes     int64
	workspace int64
}

func (c *tileCall) run(ctx context.Context) (numeric *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.elements == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = allocateTileExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Tile destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if numeric, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Tile destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	}

	switch c.dataType {
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Tile float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if outVals, err = tileSlice(ctx, inVals, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Tile float32 destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Int64:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Tile int64 input: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if outVals, err = tileSlice(ctx, inVals, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Tile int64 destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Bool:
		var outVals []bool
		if outVals, err = tileSlice(ctx, c.extInputs[0].bools.values, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if outVals, err = tileSlice(ctx, c.extInputs[0].int32s.values, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if outVals, err = tileSlice(ctx, c.extInputs[0].float16s.values, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int8:
		var outVals []int8
		if outVals, err = tileSlice(ctx, c.extInputs[0].int8s.values, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		extOut.int8s = newOwnedScalarTensor(Int8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	default:
		var outVals []uint8
		if outVals, err = tileSlice(ctx, c.extInputs[0].uint8s.values, c.inShape, c.repeats, c.shape, int(c.elements)); err != nil {
			return nil, extOut, err
		}

		extOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	}
}

func allocateTileExtZero(dataType DataType, shape []int64) (extOut extValue, err error) {
	switch dataType {
	case Bool:
		extOut.bools, err = newZeroBoolTensor(shape)
	case Int32:
		extOut.int32s, err = newZeroScalarTensor[int32](Int32, shape)
	case Float16:
		extOut.float16s, err = newZeroScalarTensor[uint16](Float16, shape)
	case Int8:
		extOut.int8s, err = newZeroScalarTensor[int8](Int8, shape)
	case Uint8:
		extOut.uint8s, err = newZeroScalarTensor[uint8](Uint8, shape)
	}

	return extOut, err
}

func tileSlice[T float32 | int64 | bool | int32 | uint16 | int8 | uint8](
	ctx context.Context,
	inVals []T,
	inShape []int64,
	repeats []int64,
	outShape []int64,
	outLen int,
) (outVals []T, err error) {
	if len(inShape) == 0 || slices.Equal(inShape, outShape) {
		outVals = slices.Clone(inVals)
		return outVals, ctx.Err()
	}

	rank := len(inShape)
	inBlocks := make([]int, rank)
	outBlocks := make([]int, rank)
	inStride := 1
	outStride := 1
	for axis := rank - 1; axis >= 0; axis-- {
		inBlocks[axis] = inStride
		outBlocks[axis] = outStride
		inStride *= int(inShape[axis])
		outStride *= int(outShape[axis])
	}

	outVals = make([]T, outLen)
	if err = tileAxis(ctx, inVals, outVals, inShape, repeats, inBlocks, outBlocks, 0, 0, 0); err != nil {
		return nil, err
	}

	return outVals, ctx.Err()
}

func tileAxis[T any](
	ctx context.Context,
	inVals []T,
	outVals []T,
	inShape []int64,
	repeats []int64,
	inBlocks []int,
	outBlocks []int,
	axis int,
	inOffset int,
	outOffset int,
) (err error) {
	if err = ctx.Err(); err != nil {
		return err
	}

	dim := int(inShape[axis])
	rep := int(repeats[axis])
	if axis == len(inShape)-1 {
		copy(outVals[outOffset:outOffset+dim], inVals[inOffset:inOffset+dim])
		repeatChunk(outVals[outOffset:outOffset+dim*rep], dim)
		return nil
	}

	inStep := inBlocks[axis]
	outStep := outBlocks[axis]
	for i := 0; i < dim; i++ {
		if err = tileAxis(ctx, inVals, outVals, inShape, repeats, inBlocks, outBlocks, axis+1, inOffset+i*inStep, outOffset+i*outStep); err != nil {
			return err
		}
	}

	tileLen := dim * outStep
	repeatChunk(outVals[outOffset:outOffset+tileLen*rep], tileLen)
	return nil
}

func repeatChunk[T any](dst []T, unit int) {
	for filled := unit; filled < len(dst); filled *= 2 {
		n := min(filled, len(dst)-filled)
		copy(dst[filled:filled+n], dst[:n])
	}
}
