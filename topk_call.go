package onnx

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newTopKCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *topKCall, err error) {
	if len(inputs) != 2 || (inputs[0] == nil && extAt(extInputs, 0).isZero()) || inputs[1] == nil {
		return nil, fmt.Errorf("%w: TopK requires X and K input tensors", ErrInvalidModel)
	}

	dt, inShape, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if !isArgMaxDataType(dt) {
		return nil, fmt.Errorf("%w: TopK input dtype %v unsupported", ErrInvalidModel, dt)
	}

	if inputs[1].DataType() != Int64 || (inputs[1].Rank() != 0 && inputs[1].Rank() != 1) {
		return nil, fmt.Errorf("%w: TopK k input must be scalar or 1D int64", ErrInvalidModel)
	}

	var kVals []int64
	if kVals, err = inputs[1].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read TopK k input: %w", ErrInvalidModel, err)
	}

	if len(kVals) != 1 {
		return nil, fmt.Errorf("%w: TopK k input must have 1 element, got %d", ErrInvalidModel, len(kVals))
	}

	var (
		outShape []int64
		normAxis int
	)

	if outShape, normAxis, err = operators.ResolveTopKShape(inShape, step.Axis, kVals[0]); err != nil {
		return nil, err
	}

	if len(outShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: TopK output rank %d exceeds limit %d", ErrLimit, len(outShape), limits.MaxRank)
	}

	for axis, size := range outShape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: TopK output axis %d size %d exceeds limit %d", ErrLimit, axis, size, limits.MaxDimension)
		}
	}

	var (
		elements int64
		valBytes int64
		idxBytes int64
	)

	if elements, valBytes, err = validateShape(outShape, dt); err != nil {
		return nil, fmt.Errorf("%w: TopK values output: %w", ErrLimit, err)
	}

	if _, idxBytes, err = validateShape(outShape, Int64); err != nil {
		return nil, fmt.Errorf("%w: TopK indices output: %w", ErrLimit, err)
	}

	if valBytes > limits.MaxTensorBytes || idxBytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: TopK output bytes exceed limit %d", ErrLimit, limits.MaxTensorBytes)
	}

	var c topKCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dt
	c.inShape = inShape
	c.axis = normAxis
	c.k = int(kVals[0])
	c.shape = outShape
	c.elements = elements
	c.valBytes = valBytes
	c.idxBytes = idxBytes
	c.workspace = inBytes
	return &c, nil
}

type topKCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	inShape   []int64
	axis      int
	k         int
	shape     []int64
	elements  int64
	valBytes  int64
	idxBytes  int64
	workspace int64
}

type topKEntry[T float32 | int64 | int32 | int8 | uint8] struct {
	val T
	idx int64
}

func (c *topKCall) run(ctx context.Context) (valOut *tensor.Tensor, extValOut extValue, idxOut *tensor.Tensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extValOut, nil, err
	}

	if c.elements == 0 {
		if isExtDataType(c.dataType) {
			if extValOut, err = allocateTileExtZero(c.dataType, c.shape); err != nil {
				return nil, extValOut, nil, fmt.Errorf("allocate TopK values destination: %w", err)
			}
		} else if valOut, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extValOut, nil, fmt.Errorf("allocate TopK values destination: %w", err)
		}

		if idxOut, err = tensor.New(Int64, c.shape); err != nil {
			return nil, extValOut, nil, fmt.Errorf("allocate TopK indices destination: %w", err)
		}

		return valOut, extValOut, idxOut, ctx.Err()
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

	var outIdx []int64
	switch c.dataType {
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extValOut, nil, fmt.Errorf("%w: read TopK float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if outVals, outIdx, err = topKSlice(ctx, inVals, outer, axisDim, inner, c.k, c.step.TopKLargest); err != nil {
			return nil, extValOut, nil, err
		}

		if valOut, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extValOut, nil, fmt.Errorf("construct TopK float32 values: %w", err)
		}
	case Int64:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extValOut, nil, fmt.Errorf("%w: read TopK int64 input: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if outVals, outIdx, err = topKSlice(ctx, inVals, outer, axisDim, inner, c.k, c.step.TopKLargest); err != nil {
			return nil, extValOut, nil, err
		}

		if valOut, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extValOut, nil, fmt.Errorf("construct TopK int64 values: %w", err)
		}
	case Int32:
		var outVals []int32
		if outVals, outIdx, err = topKSlice(ctx, c.extInputs[0].int32s.values, outer, axisDim, inner, c.k, c.step.TopKLargest); err != nil {
			return nil, extValOut, nil, err
		}

		extValOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
	case Int8:
		var outVals []int8
		if outVals, outIdx, err = topKSlice(ctx, c.extInputs[0].int8s.values, outer, axisDim, inner, c.k, c.step.TopKLargest); err != nil {
			return nil, extValOut, nil, err
		}

		extValOut.int8s = newOwnedScalarTensor(Int8, c.shape, outVals)
	case Uint8:
		var outVals []uint8
		if outVals, outIdx, err = topKSlice(ctx, c.extInputs[0].uint8s.values, outer, axisDim, inner, c.k, c.step.TopKLargest); err != nil {
			return nil, extValOut, nil, err
		}

		extValOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outVals)
	case Float16:
		var outVals []uint16
		if outVals, outIdx, err = topKFloat16Slice(ctx, c.extInputs[0].float16s.values, outer, axisDim, inner, c.k, c.step.TopKLargest); err != nil {
			return nil, extValOut, nil, err
		}

		extValOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
	}

	if idxOut, err = tensor.FromInt64(c.shape, outIdx); err != nil {
		return nil, extValOut, nil, fmt.Errorf("construct TopK indices: %w", err)
	}

	return valOut, extValOut, idxOut, ctx.Err()
}

func topKSlice[T float32 | int64 | int32 | int8 | uint8](
	ctx context.Context,
	inVals []T,
	outer int,
	axisDim int,
	inner int,
	k int,
	largest bool,
) (outVals []T, outIdx []int64, err error) {
	total := outer * k * inner
	outVals = make([]T, total)
	outIdx = make([]int64, total)
	entries := make([]topKEntry[T], axisDim)

	cmp := func(a, b topKEntry[T]) int {
		if a.val != b.val {
			if largest {
				if a.val > b.val {
					return -1
				}

				return 1
			}

			if a.val < b.val {
				return -1
			}

			return 1
		}

		if a.idx < b.idx {
			return -1
		}

		if a.idx > b.idx {
			return 1
		}

		return 0
	}

	inStride := axisDim * inner
	outStride := k * inner
	for o := 0; o < outer; o++ {
		inBase := o * inStride
		outBase := o * outStride
		for i := 0; i < inner; i++ {
			if (o*inner+i)&255 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, nil, err
				}
			}

			pos := inBase + i
			for j := 0; j < axisDim; j++ {
				entries[j] = topKEntry[T]{
					val: inVals[pos+j*inner],
					idx: int64(j),
				}
			}

			slices.SortFunc(entries, cmp)
			outPos := outBase + i
			for j := 0; j < k; j++ {
				outVals[outPos+j*inner] = entries[j].val
				outIdx[outPos+j*inner] = entries[j].idx
			}
		}
	}

	return outVals, outIdx, ctx.Err()
}

func topKFloat16Slice(
	ctx context.Context,
	inBits []uint16,
	outer int,
	axisDim int,
	inner int,
	k int,
	largest bool,
) (outBits []uint16, outIdx []int64, err error) {
	type fp16Entry struct {
		val  float32
		bits uint16
		idx  int64
	}

	total := outer * k * inner
	outBits = make([]uint16, total)
	outIdx = make([]int64, total)
	entries := make([]fp16Entry, axisDim)

	cmp := func(a, b fp16Entry) int {
		if a.val != b.val {
			if largest {
				if a.val > b.val {
					return -1
				}

				return 1
			}

			if a.val < b.val {
				return -1
			}

			return 1
		}

		if a.idx < b.idx {
			return -1
		}

		if a.idx > b.idx {
			return 1
		}

		return 0
	}

	inStride := axisDim * inner
	outStride := k * inner
	for o := 0; o < outer; o++ {
		inBase := o * inStride
		outBase := o * outStride
		for i := 0; i < inner; i++ {
			if (o*inner+i)&255 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, nil, err
				}
			}

			pos := inBase + i
			for j := 0; j < axisDim; j++ {
				bits := inBits[pos+j*inner]
				entries[j] = fp16Entry{
					val:  float16ToFloat32(bits),
					bits: bits,
					idx:  int64(j),
				}
			}

			slices.SortFunc(entries, cmp)
			outPos := outBase + i
			for j := 0; j < k; j++ {
				outBits[outPos+j*inner] = entries[j].bits
				outIdx[outPos+j*inner] = entries[j].idx
			}
		}
	}

	return outBits, outIdx, ctx.Err()
}
