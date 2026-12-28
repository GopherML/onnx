package onnx

import (
	"context"
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newGatherElementsCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *gatherElementsCall, err error) {
	if len(inputs) != 2 || (inputs[0] == nil && extAt(extInputs, 0).isZero()) || (inputs[1] == nil && extAt(extInputs, 1).isZero()) {
		return nil, fmt.Errorf("%w: GatherElements requires data and indices tensors", ErrInvalidModel)
	}

	dt, dataShape, dataBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if !isSupportedShapeDataType(dt) {
		return nil, fmt.Errorf("%w: GatherElements data dtype %v unsupported", ErrInvalidModel, dt)
	}

	idxDT, idxShape, idxBytes := valueSlotMeta(inputs[1], extAt(extInputs, 1))
	if idxDT != Int64 && idxDT != Int32 {
		return nil, fmt.Errorf("%w: GatherElements indices dtype %v must be int64 or int32", ErrInvalidModel, idxDT)
	}

	var (
		outShape []int64
		normAxis int
	)

	if outShape, normAxis, err = operators.ResolveGatherElementsShape(dataShape, idxShape, step.Axis); err != nil {
		return nil, err
	}

	if len(outShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: GatherElements output rank %d exceeds limit %d", ErrLimit, len(outShape), limits.MaxRank)
	}

	for axis, size := range outShape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: GatherElements output axis %d size %d exceeds limit %d", ErrLimit, axis, size, limits.MaxDimension)
		}
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(outShape, dt); err != nil {
		return nil, fmt.Errorf("%w: GatherElements output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: GatherElements output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var workspace int64
	if bytes > 0 {
		if workspace, err = sumScratch(dataBytes, idxBytes); err != nil {
			return nil, err
		}
	}

	var c gatherElementsCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dt
	c.idxType = idxDT
	c.dataShape = dataShape
	c.axis = normAxis
	c.shape = outShape
	c.elements = elements
	c.bytes = bytes
	c.workspace = workspace
	return &c, nil
}

type gatherElementsCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	idxType   DataType
	dataShape []int64
	axis      int
	shape     []int64
	elements  int64
	bytes     int64
	workspace int64
}

func (c *gatherElementsCall) run(ctx context.Context) (numeric *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.elements == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = allocateTileExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate GatherElements destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if numeric, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate GatherElements destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	}

	var indices []int64
	if c.idxType == Int64 {
		if indices, err = c.inputs[1].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read GatherElements int64 indices: %w", ErrInvalidModel, err)
		}
	} else {
		raw := c.extInputs[1].int32s.values
		indices = make([]int64, len(raw))
		for i, v := range raw {
			indices[i] = int64(v)
		}
	}

	switch c.dataType {
	case Float32:
		var data []float32
		if data, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read GatherElements float32 data: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if outVals, err = gatherElementsSlice(ctx, data, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct GatherElements float32 output: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Int64:
		var data []int64
		if data, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read GatherElements int64 data: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if outVals, err = gatherElementsSlice(ctx, data, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct GatherElements int64 output: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Bool:
		var outVals []bool
		if outVals, err = gatherElementsSlice(ctx, c.extInputs[0].bools.values, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if outVals, err = gatherElementsSlice(ctx, c.extInputs[0].int32s.values, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if outVals, err = gatherElementsSlice(ctx, c.extInputs[0].float16s.values, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int8:
		var outVals []int8
		if outVals, err = gatherElementsSlice(ctx, c.extInputs[0].int8s.values, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		extOut.int8s = newOwnedScalarTensor(Int8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	default:
		var outVals []uint8
		if outVals, err = gatherElementsSlice(ctx, c.extInputs[0].uint8s.values, c.dataShape, indices, c.shape, c.axis); err != nil {
			return nil, extOut, err
		}

		extOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	}
}

func gatherElementsSlice[T float32 | int64 | bool | int32 | uint16 | int8 | uint8](
	ctx context.Context,
	data []T,
	dataShape []int64,
	indices []int64,
	outShape []int64,
	axis int,
) (outVals []T, err error) {
	rank := len(outShape)
	dataStrides := make([]int, rank)
	stride := 1
	for i := rank - 1; i >= 0; i-- {
		dataStrides[i] = stride
		stride *= int(dataShape[i])
	}

	axisDim := dataShape[axis]
	axisStride := dataStrides[axis]
	outLen := len(indices)
	outVals = make([]T, outLen)
	coords := make([]int, rank)

	for outIdx := 0; outIdx < outLen; outIdx++ {
		if outIdx&4095 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		rem := outIdx
		srcBase := 0
		for d := rank - 1; d >= 0; d-- {
			dim := int(outShape[d])
			c := rem % dim
			rem /= dim
			coords[d] = c
			if d != axis {
				if c >= int(dataShape[d]) {
					return nil, fmt.Errorf("%w: GatherElements coordinate %d on axis %d exceeds data extent %d", ErrInvalidModel, c, d, dataShape[d])
				}

				srcBase += c * dataStrides[d]
			}
		}

		idx := indices[outIdx]
		if idx < 0 {
			idx += axisDim
		}

		if idx < 0 || idx >= axisDim {
			return nil, fmt.Errorf("%w: GatherElements index %d out of range for axis %d size %d", ErrInvalidModel, indices[outIdx], axis, axisDim)
		}

		outVals[outIdx] = data[srcBase+int(idx)*axisStride]
	}

	return outVals, ctx.Err()
}
