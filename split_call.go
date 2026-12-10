package onnx

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newSplitCall(step operators.Step, inputs []*tensor.Tensor, limits Limits) (out *splitCall, err error) {
	return newSplitCallWithBools(step, inputs, nil, limits)
}

func newSplitCallWithBools(step operators.Step, inputs []*tensor.Tensor, boolInputs []*boolTensor, limits Limits) (out *splitCall, err error) {
	var s splitCall
	s.step, s.inputs, s.boolInputs = step, inputs, boolInputs
	if len(inputs) == 0 || (inputs[0] == nil && boolAt(boolInputs, 0) == nil) {
		return nil, fmt.Errorf("%w: Split requires input tensor", ErrInvalidModel)
	}

	var (
		inShape      []int64
		totalInBytes int64
	)

	s.dataType, inShape, totalInBytes = valueSlotMeta(inputs[0], boolAt(boolInputs, 0))
	if s.dataType != Float32 && s.dataType != Int64 && s.dataType != Bool {
		return nil, fmt.Errorf("%w: Split input must be float32, int64, or bool", ErrInvalidModel)
	}

	rank := len(inShape)
	if rank == 0 {
		return nil, fmt.Errorf("%w: Split input rank must be at least 1", ErrInvalidModel)
	}

	if s.axis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
		return nil, fmt.Errorf("%w: Split axis: %w", ErrInvalidModel, err)
	}

	var (
		splitSizes  []int64
		hasSplit    bool
		splitBytes  int64
		numOutputs  = len(step.Outputs)
		maxOutBytes int64
	)

	if len(inputs) > 1 && inputs[1] != nil {
		hasSplit = true
		if step.SchemaVersion == 18 && step.NumOutputsSet {
			return nil, fmt.Errorf("%w: Split-18 forbids setting both split input and num_outputs attribute", ErrInvalidModel)
		}

		if inputs[1].DataType() != Int64 {
			return nil, fmt.Errorf("%w: Split split input must be int64", ErrInvalidModel)
		}

		if inputs[1].Rank() != 1 {
			return nil, fmt.Errorf("%w: Split split input must have rank one", ErrInvalidModel)
		}

		if inputs[1].Len() != int64(numOutputs) {
			return nil, fmt.Errorf("%w: Split split length %d differs from outputs %d", ErrInvalidModel, inputs[1].Len(), numOutputs)
		}

		splitBytes = inputs[1].ByteSize()
		if splitSizes, err = inputs[1].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read Split sizes: %w", ErrInvalidModel, err)
		}
	} else if step.SchemaVersion < 13 && step.SplitSet {
		hasSplit = true
		splitSizes = step.Split
	} else if step.SchemaVersion == 18 && step.NumOutputsSet {
		if step.NumOutputs <= 0 || step.NumOutputs != int64(numOutputs) {
			return nil, fmt.Errorf("%w: Split-18 num_outputs %d must be positive and equal output count %d", ErrInvalidModel, step.NumOutputs, numOutputs)
		}
	}

	if s.sizes, err = operators.ResolveSplitSizes(inShape[s.axis], numOutputs, step.SchemaVersion, splitSizes, hasSplit); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidModel, err)
	}

	s.shapes = make([][]int64, numOutputs)
	s.bytes = make([]int64, numOutputs)
	for slot, size := range s.sizes {
		outShape := slices.Clone(inShape)
		outShape[s.axis] = size
		if len(outShape) > limits.MaxRank {
			return nil, fmt.Errorf("%w: Split output rank", ErrLimit)
		}

		for _, dim := range outShape {
			if dim > limits.MaxDimension {
				return nil, fmt.Errorf("%w: Split output dimension", ErrLimit)
			}
		}

		var outBytes int64
		if _, outBytes, err = validateShape(outShape, s.dataType); err != nil {
			return nil, fmt.Errorf("%w: Split output: %w", ErrLimit, err)
		}

		if outBytes > limits.MaxTensorBytes {
			return nil, fmt.Errorf("%w: Split output bytes %d exceeds limit %d", ErrLimit, outBytes, limits.MaxTensorBytes)
		}

		s.shapes[slot] = outShape
		s.bytes[slot] = outBytes
		if outBytes > maxOutBytes {
			maxOutBytes = outBytes
		}
	}

	if totalInBytes == 0 || maxOutBytes == 0 {
		s.workspace = splitBytes
	} else if s.workspace, err = sumScratch(splitBytes, totalInBytes, maxOutBytes); err != nil {
		return nil, err
	}

	return &s, nil
}

// splitCall validates and executes multi-output Split-13/18 steps without
// mutating inputs, preserving float32 bit patterns and exact int64 values.
type splitCall struct {
	step       operators.Step
	inputs     []*tensor.Tensor
	boolInputs []*boolTensor
	dataType   DataType
	axis       int
	sizes      []int64
	shapes     [][]int64
	bytes      []int64
	workspace  int64
}

func (s *splitCall) run(ctx context.Context) (outputs []*tensor.Tensor, err error) {
	var boolOutputs []*boolTensor
	if outputs, boolOutputs, err = s.runValues(ctx); err != nil {
		return nil, err
	}

	if len(boolOutputs) > 0 {
		return nil, fmt.Errorf("%w: Split produced bool outputs", ErrInvalidModel)
	}

	return outputs, nil
}

func (s *splitCall) runValues(ctx context.Context) (outputs []*tensor.Tensor, boolOutputs []*boolTensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, nil, err
	}

	_, inShape, inBytes := valueSlotMeta(s.inputs[0], boolAt(s.boolInputs, 0))
	outer := int64(1)
	for axis := 0; axis < s.axis; axis++ {
		outer *= inShape[axis]
	}

	inner := int64(1)
	for axis := s.axis + 1; axis < len(inShape); axis++ {
		inner *= inShape[axis]
	}

	axisDim := inShape[s.axis]
	if s.dataType == Bool {
		if inBytes == 0 {
			boolOutputs = make([]*boolTensor, len(s.sizes))
			for slot := range s.sizes {
				if err = ctx.Err(); err != nil {
					return nil, nil, err
				}

				if boolOutputs[slot], err = newZeroBoolTensor(s.shapes[slot]); err != nil {
					return nil, nil, fmt.Errorf("allocate Split bool output %d: %w", slot, err)
				}
			}

			return nil, boolOutputs, ctx.Err()
		}

		boolOutputs, err = splitCopy(ctx, s.boolInputs[0].values, s.shapes, s.sizes, outer, axisDim, inner, newZeroBoolTensor, func(shape []int64, values []bool) (*boolTensor, error) {
			return newOwnedBoolTensor(shape, values), nil
		})
		return nil, boolOutputs, err
	}

	if inBytes == 0 {
		outputs = make([]*tensor.Tensor, len(s.sizes))
		for slot := range s.sizes {
			if err = ctx.Err(); err != nil {
				return nil, nil, err
			}

			if outputs[slot], err = tensor.New(s.dataType, s.shapes[slot]); err != nil {
				return nil, nil, fmt.Errorf("allocate Split output %d: %w", slot, err)
			}
		}

		return outputs, nil, ctx.Err()
	}

	makeNumericZero := func(shape []int64) (*tensor.Tensor, error) {
		return tensor.New(s.dataType, shape)
	}

	if s.dataType == Float32 {
		var inVals []float32
		if inVals, err = s.inputs[0].Float32Values(); err != nil {
			return nil, nil, fmt.Errorf("%w: read Split float32 input: %w", ErrInvalidModel, err)
		}

		outputs, err = splitCopy(ctx, inVals, s.shapes, s.sizes, outer, axisDim, inner, makeNumericZero, tensor.FromFloat32)
		return outputs, nil, err
	}

	var inVals []int64
	if inVals, err = s.inputs[0].Int64Values(); err != nil {
		return nil, nil, fmt.Errorf("%w: read Split int64 input: %w", ErrInvalidModel, err)
	}

	outputs, err = splitCopy(ctx, inVals, s.shapes, s.sizes, outer, axisDim, inner, makeNumericZero, tensor.FromInt64)
	return outputs, nil, err
}

func splitCopy[T float32 | int64 | bool, O any](
	ctx context.Context,
	inVals []T,
	shapes [][]int64,
	sizes []int64,
	outer int64,
	axisDim int64,
	inner int64,
	makeZero func([]int64) (O, error),
	makeTensor func([]int64, []T) (O, error),
) (outputs []O, err error) {
	outputs = make([]O, len(sizes))
	var axisOffset int64
	for slot, size := range sizes {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		if size == 0 || outer == 0 || inner == 0 {
			if outputs[slot], err = makeZero(shapes[slot]); err != nil {
				return nil, fmt.Errorf("allocate Split output %d: %w", slot, err)
			}

			axisOffset += size
			continue
		}

		chunkLen := int(size * inner)
		totalLen := int(outer) * chunkLen
		outVals := make([]T, totalLen)
		if outer == 1 {
			srcStart := int(axisOffset * inner)
			copy(outVals, inVals[srcStart:srcStart+chunkLen])
		} else {
			for o := int64(0); o < outer; o++ {
				if o&4095 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, err
					}
				}

				srcStart := int((o*axisDim + axisOffset) * inner)
				dstStart := int(o) * chunkLen
				copy(outVals[dstStart:dstStart+chunkLen], inVals[srcStart:srcStart+chunkLen])
			}
		}

		if outputs[slot], err = makeTensor(shapes[slot], outVals); err != nil {
			return nil, fmt.Errorf("construct Split output %d: %w", slot, err)
		}

		axisOffset += size
	}

	return outputs, ctx.Err()
}
