package onnx

import (
	"context"
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newEinsumCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *einsumCall, err error) {
	if len(inputs) < 1 {
		return nil, fmt.Errorf("%w: Einsum requires at least one input", ErrInvalidModel)
	}

	var (
		dt        DataType
		shapes    = make([][]int64, len(inputs))
		totalWork int64
	)

	for i := range inputs {
		if inputs[i] == nil && extAt(extInputs, i).isZero() {
			return nil, fmt.Errorf("%w: Einsum input[%d] is missing", ErrInvalidModel, i)
		}

		inDT, inShape, inBytes := valueSlotMeta(inputs[i], extAt(extInputs, i))
		if i == 0 {
			dt = inDT
			switch dt {
			case Float32, Float16, Int64, Int32:
			default:
				return nil, fmt.Errorf("%w: Einsum input dtype %v unsupported", ErrInvalidModel, dt)
			}
		} else if inDT != dt {
			return nil, fmt.Errorf("%w: Einsum input[%d] dtype %v differs from %v", ErrInvalidModel, i, inDT, dt)
		}

		shapes[i] = inShape
		var next int64
		if next, err = sumScratch(totalWork, inBytes); err != nil {
			return nil, err
		}

		totalWork = next
	}

	var resolved operators.ResolvedEinsum
	if resolved, err = operators.ResolveEinsum(step.EinsumEquation, shapes); err != nil {
		return nil, err
	}

	if len(resolved.OutShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: Einsum output rank %d exceeds limit %d", ErrLimit, len(resolved.OutShape), limits.MaxRank)
	}

	for axis, size := range resolved.OutShape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: Einsum output axis %d size %d exceeds limit %d", ErrLimit, axis, size, limits.MaxDimension)
		}
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(resolved.OutShape, dt); err != nil {
		return nil, fmt.Errorf("%w: Einsum output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: Einsum output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var c einsumCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dt
	c.shapes = shapes
	c.resolved = resolved
	c.elements = elements
	c.bytes = bytes
	c.workspace = totalWork
	return &c, nil
}

type einsumCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	shapes    [][]int64
	resolved  operators.ResolvedEinsum
	elements  int64
	bytes     int64
	workspace int64
}

func (c *einsumCall) run(ctx context.Context) (numeric *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.elements == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = allocateTileExtZero(c.dataType, c.resolved.OutShape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Einsum destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if numeric, err = tensor.New(c.dataType, c.resolved.OutShape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Einsum destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	}

	switch c.dataType {
	case Float32:
		operands := make([][]float32, len(c.inputs))
		for i, t := range c.inputs {
			if operands[i], err = t.Float32Values(); err != nil {
				return nil, extOut, fmt.Errorf("%w: read Einsum float32 input[%d]: %w", ErrInvalidModel, i, err)
			}
		}

		var outVals []float32
		if outVals, err = evalEinsumGeneric(ctx, operands, c.shapes, c.resolved); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromFloat32(c.resolved.OutShape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Einsum float32 output: %w", err)
		}

		return numeric, extOut, ctx.Err()
	case Float16:
		operands := make([][]float32, len(c.inputs))
		for i := range c.inputs {
			raw := c.extInputs[i].float16s.values
			vals := make([]float32, len(raw))
			for j, b := range raw {
				vals[j] = float16ToFloat32(b)
			}

			operands[i] = vals
		}

		var outF32 []float32
		if outF32, err = evalEinsumGeneric(ctx, operands, c.shapes, c.resolved); err != nil {
			return nil, extOut, err
		}

		outBits := make([]uint16, len(outF32))
		for i, v := range outF32 {
			outBits[i] = float32ToFloat16(v)
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.resolved.OutShape, outBits)
		return nil, extOut, ctx.Err()
	case Int64:
		operands := make([][]int64, len(c.inputs))
		for i, t := range c.inputs {
			if operands[i], err = t.Int64Values(); err != nil {
				return nil, extOut, fmt.Errorf("%w: read Einsum int64 input[%d]: %w", ErrInvalidModel, i, err)
			}
		}

		var outVals []int64
		if outVals, err = evalEinsumGeneric(ctx, operands, c.shapes, c.resolved); err != nil {
			return nil, extOut, err
		}

		if numeric, err = tensor.FromInt64(c.resolved.OutShape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Einsum int64 output: %w", err)
		}

		return numeric, extOut, ctx.Err()
	default: // Int32
		operands := make([][]int32, len(c.inputs))
		for i := range c.inputs {
			operands[i] = c.extInputs[i].int32s.values
		}

		var outVals []int32
		if outVals, err = evalEinsumGeneric(ctx, operands, c.shapes, c.resolved); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.resolved.OutShape, outVals)
		return nil, extOut, ctx.Err()
	}
}

func evalEinsumGeneric[T float32 | int64 | int32](
	ctx context.Context,
	operands [][]T,
	shapes [][]int64,
	resolved operators.ResolvedEinsum,
) (out []T, err error) {
	numLabels := len(resolved.Sizes)
	inLabelStrides := make([][]int, len(operands))
	for i, labels := range resolved.Inputs {
		rank := len(labels)
		axisStrides := make([]int, rank)
		stride := 1
		for a := rank - 1; a >= 0; a-- {
			axisStrides[a] = stride
			stride *= int(shapes[i][a])
		}

		lStrides := make([]int, numLabels)
		for a, l := range labels {
			if shapes[i][a] == 1 && resolved.Sizes[l] != 1 {
				// Broadcast axis contributes stride 0.
				continue
			}

			lStrides[l] += axisStrides[a]
		}

		inLabelStrides[i] = lStrides
	}

	isOutput := make([]bool, numLabels)
	for _, l := range resolved.Output {
		isOutput[l] = true
	}

	var contractLabels []int
	for l := 0; l < numLabels; l++ {
		if !isOutput[l] {
			contractLabels = append(contractLabels, l)
		}
	}

	outLen := 1
	for _, d := range resolved.OutShape {
		outLen *= int(d)
	}

	out = make([]T, outLen)
	coords := make([]int, numLabels)
	offsets := make([]int, len(operands))

	var contract func(pos int) T
	contract = func(pos int) T {
		if pos == len(contractLabels) {
			prod := operands[0][offsets[0]]
			for i := 1; i < len(operands); i++ {
				prod *= operands[i][offsets[i]]
			}

			return prod
		}

		l := contractLabels[pos]
		dim := int(resolved.Sizes[l])
		var sum T
		for k := 0; k < dim; k++ {
			sum += contract(pos + 1)
			for i := range operands {
				offsets[i] += inLabelStrides[i][l]
			}
		}

		for i := range operands {
			offsets[i] -= dim * inLabelStrides[i][l]
		}

		return sum
	}

	for outIdx := 0; outIdx < outLen; outIdx++ {
		if outIdx&1023 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		rem := outIdx
		for j := len(resolved.Output) - 1; j >= 0; j-- {
			l := resolved.Output[j]
			dim := int(resolved.Sizes[l])
			coords[l] = rem % dim
			rem /= dim
		}

		for i := range operands {
			off := 0
			for _, l := range resolved.Output {
				off += coords[l] * inLabelStrides[i][l]
			}

			offsets[i] = off
		}

		out[outIdx] = contract(0)
	}

	return out, ctx.Err()
}
