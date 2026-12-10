package onnx

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

func newShapeCall(step operators.Step, inputs []*tensor.Tensor, limits Limits) (out *shapeCall, err error) {
	var c shapeCall
	c.step, c.inputs, c.limits = step, inputs, limits
	if step.Operator == "ConstantOfShape" {
		if inputs[0].DataType() != Int64 {
			return nil, fmt.Errorf("%w: ConstantOfShape input must be int64", ErrInvalidModel)
		}

		if inputs[0].Rank() != 1 {
			return nil, fmt.Errorf("%w: ConstantOfShape input must have rank one", ErrInvalidModel)
		}

		if inputs[0].Len() > int64(limits.MaxRank) {
			return nil, fmt.Errorf("%w: ConstantOfShape output rank exceeds limit", ErrLimit)
		}

		c.dataType = step.FillType
		c.workspace = inputs[0].ByteSize()
		return &c, nil
	}

	if step.Operator == "Slice" {
		c.dataType = inputs[0].DataType()
		if c.dataType != Float32 && c.dataType != Int64 {
			return nil, fmt.Errorf("%w: Slice data input must be float32 or int64", ErrInvalidModel)
		}

		if inputs[0].Rank() < 1 {
			return nil, fmt.Errorf("%w: Slice data rank must be at least 1", ErrInvalidModel)
		}

		var k int64
		for slot := 1; slot < len(inputs); slot++ {
			if inputs[slot] == nil {
				continue
			}

			if inputs[slot].DataType() != Int64 {
				return nil, fmt.Errorf("%w: Slice input %d must be int64", ErrInvalidModel, slot)
			}

			if inputs[slot].Rank() != 1 {
				return nil, fmt.Errorf("%w: Slice input %d must have rank one", ErrInvalidModel, slot)
			}

			length := inputs[slot].Len()
			if slot == 1 {
				k = length
			} else if length != k {
				return nil, fmt.Errorf("%w: Slice control input %d length %d differs from %d", ErrInvalidModel, slot, length, k)
			}

			if k > int64(inputs[0].Rank()) {
				return nil, fmt.Errorf("%w: Slice slice count %d exceeds data rank %d", ErrInvalidModel, k, inputs[0].Rank())
			}

			if c.workspace, err = sumScratch(c.workspace, inputs[slot].ByteSize()); err != nil {
				return nil, err
			}
		}

		return &c, nil
	}

	if step.Operator == "Cast" {
		dt := inputs[0].DataType()
		if dt != Float32 && dt != Int64 {
			return nil, fmt.Errorf("%w: Cast input must be float32 or int64", ErrInvalidModel)
		}

		c.dataType = step.CastTo
		c.workspace = inputs[0].ByteSize()
		return &c, nil
	}

	if step.Operator == "Pad" {
		dt := inputs[0].DataType()
		if dt != Float32 && dt != Int64 {
			return nil, fmt.Errorf("%w: Pad data input must be float32 or int64", ErrInvalidModel)
		}

		if inputs[1].DataType() != Int64 {
			return nil, fmt.Errorf("%w: Pad pads input must be int64", ErrInvalidModel)
		}

		if inputs[1].Rank() != 1 {
			return nil, fmt.Errorf("%w: Pad pads input must have rank one", ErrInvalidModel)
		}

		if inputs[1].Len()%2 != 0 {
			return nil, fmt.Errorf("%w: Pad pads length %d must be even", ErrInvalidModel, inputs[1].Len())
		}

		if len(inputs) > 2 && inputs[2] != nil {
			if inputs[2].DataType() != dt {
				return nil, fmt.Errorf("%w: Pad constant_value type %v differs from data type %v", ErrInvalidModel, inputs[2].DataType(), dt)
			}

			if inputs[2].Rank() != 0 {
				return nil, fmt.Errorf("%w: Pad constant_value must be rank-0 scalar", ErrInvalidModel)
			}
		}

		if len(inputs) > 3 && inputs[3] != nil {
			if inputs[3].DataType() != Int64 {
				return nil, fmt.Errorf("%w: Pad axes input must be int64", ErrInvalidModel)
			}

			if inputs[3].Rank() != 1 {
				return nil, fmt.Errorf("%w: Pad axes input must have rank one", ErrInvalidModel)
			}

			if inputs[1].Len() != 2*inputs[3].Len() {
				return nil, fmt.Errorf("%w: Pad pads length %d differs from 2*len(axes) %d", ErrInvalidModel, inputs[1].Len(), 2*inputs[3].Len())
			}

			if inputs[3].Len() > int64(inputs[0].Rank()) {
				return nil, fmt.Errorf("%w: Pad axes count %d exceeds data rank %d", ErrInvalidModel, inputs[3].Len(), inputs[0].Rank())
			}
		} else if inputs[1].Len() != 2*int64(inputs[0].Rank()) {
			return nil, fmt.Errorf("%w: Pad pads length %d differs from 2*rank %d", ErrInvalidModel, inputs[1].Len(), 2*inputs[0].Rank())
		}

		c.dataType = dt
		for _, input := range inputs {
			if input == nil {
				continue
			}

			if c.workspace, err = sumScratch(c.workspace, input.ByteSize()); err != nil {
				return nil, err
			}
		}

		return &c, nil
	}

	if step.Operator == "Expand" {
		dt := inputs[0].DataType()
		if dt != Float32 && dt != Int64 {
			return nil, fmt.Errorf("%w: Expand input must be float32 or int64", ErrInvalidModel)
		}

		if inputs[1].DataType() != Int64 {
			return nil, fmt.Errorf("%w: Expand shape input must be int64", ErrInvalidModel)
		}

		if inputs[1].Rank() != 1 {
			return nil, fmt.Errorf("%w: Expand shape input must have rank one", ErrInvalidModel)
		}

		if inputs[1].Len() > int64(limits.MaxRank) {
			return nil, fmt.Errorf("%w: Expand target rank %d exceeds limit %d", ErrLimit, inputs[1].Len(), limits.MaxRank)
		}

		c.dataType = dt
		if c.workspace, err = sumScratch(inputs[0].ByteSize(), inputs[1].ByteSize()); err != nil {
			return nil, err
		}

		return &c, nil
	}

	c.dataType = inputs[0].DataType()
	if step.Operator == "Shape" {
		c.dataType = Int64
		c.workspace = int64(inputs[0].Rank()) * 8
	}

	if step.SchemaVersion < 13 && (step.Operator == "Squeeze" || step.Operator == "Unsqueeze") && step.AxesSet {
		count := int64(len(step.Axes))
		if count > int64(limits.MaxRank) || step.Operator == "Squeeze" && count > int64(inputs[0].Rank()) || step.Operator == "Unsqueeze" && count > int64(limits.MaxRank-inputs[0].Rank()) {
			return nil, fmt.Errorf("%w: shape or axes length exceeds applicable rank", ErrLimit)
		}

		c.axes = slices.Clone(step.Axes)
	}

	if len(inputs) > 1 && inputs[1] != nil && step.Operator != "Concat" {
		if inputs[1].DataType() != Int64 {
			return nil, fmt.Errorf("%w: %s input 1 must be int64", ErrInvalidModel, step.Operator)
		}

		if step.Operator != "Gather" {
			if inputs[1].Rank() != 1 {
				return nil, fmt.Errorf("%w: shape or axes input must have rank one", ErrInvalidModel)
			}

			count := inputs[1].Len()
			if count > int64(limits.MaxRank) || step.Operator == "Squeeze" && count > int64(inputs[0].Rank()) || step.Operator == "Unsqueeze" && count > int64(limits.MaxRank-inputs[0].Rank()) {
				return nil, fmt.Errorf("%w: shape or axes length exceeds applicable rank", ErrLimit)
			}

			c.workspace = inputs[1].ByteSize()
		}
	}

	return &c, nil
}

func newPreparedReshapeCall(ctx context.Context, step operators.Step, left []int64, dataType DataType, target *graph.Constant, limits Limits) (out *shapeCall) {
	if target == nil || target.DataType() != Int64 || target.Rank() != 1 || target.Borrow().Len() > int64(limits.MaxRank) {
		return nil
	}

	var (
		c   shapeCall
		err error
	)

	c.step, c.limits = step, limits
	c.dataType, c.workspace = dataType, target.ByteSize()
	if c.axes, err = target.Int64Values(); err != nil {
		return nil
	}

	if err = c.planShape(ctx, left); err != nil {
		return nil
	}

	return &c
}

// shapeCall reserves accessor staging before planning, then the complete
// destination before allocation. Released transforms/indexing copy directly
// into destinations and allocate no additional numerical scratch.
type shapeCall struct {
	step           operators.Step
	inputs         []*tensor.Tensor
	limits         Limits
	dataType       DataType
	shape          []int64
	axes           []int64
	permutation    []int64
	shapeValues    []int64
	sliceStarts    []int64
	sliceEnds      []int64
	sliceAxes      []int64
	sliceSteps     []int64
	sliceAxisStart []int64
	sliceAxisStep  []int64
	padRaw         []int64
	padAxes        []int64
	padBegins      []int64
	padEnds        []int64
	padConstFloat  float32
	padConstInt    int64
	bytes          int64
	workspace      int64
}

func (c *shapeCall) plan(ctx context.Context) (err error) {
	if err = ctx.Err(); err != nil {
		return err
	}

	if c.step.Operator == "ConstantOfShape" {
		if c.axes, err = c.inputs[0].Int64Values(); err != nil {
			return err
		}

		return c.planShape(ctx, nil)
	}

	if c.step.Operator == "Cast" {
		return c.planShape(ctx, c.inputs[0].Shape())
	}

	if c.step.Operator == "Pad" {
		if c.padRaw, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}

		if len(c.inputs) > 2 && c.inputs[2] != nil {
			if c.dataType == Float32 {
				var vals []float32
				if vals, err = c.inputs[2].Float32Values(); err != nil {
					return err
				}

				c.padConstFloat = vals[0]
			} else {
				var vals []int64
				if vals, err = c.inputs[2].Int64Values(); err != nil {
					return err
				}

				c.padConstInt = vals[0]
			}
		}

		if len(c.inputs) > 3 && c.inputs[3] != nil {
			if c.padAxes, err = c.inputs[3].Int64Values(); err != nil {
				return err
			}
		}

		return c.planShape(ctx, c.inputs[0].Shape())
	}

	if c.step.Operator == "Expand" {
		if c.axes, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}

		return c.planShape(ctx, c.inputs[0].Shape())
	}

	if c.step.Operator == "Slice" {
		if c.sliceStarts, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}

		if c.sliceEnds, err = c.inputs[2].Int64Values(); err != nil {
			return err
		}

		if len(c.inputs) > 3 && c.inputs[3] != nil {
			if c.sliceAxes, err = c.inputs[3].Int64Values(); err != nil {
				return err
			}
		}

		if len(c.inputs) > 4 && c.inputs[4] != nil {
			if c.sliceSteps, err = c.inputs[4].Int64Values(); err != nil {
				return err
			}
		}

		return c.planShape(ctx, c.inputs[0].Shape())
	}

	left := c.inputs[0].Shape()
	if c.workspace > 0 && c.step.Operator != "Shape" {
		if c.axes, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}
	}

	return c.planShape(ctx, left)
}

func (c *shapeCall) planShape(ctx context.Context, left []int64) (err error) {
	switch c.step.Operator {
	case "Shape":
		start, end := operators.ShapeRange(c.step, len(left))
		c.shape, c.shapeValues = []int64{int64(end - start)}, left[start:end]
	case "Flatten":
		c.shape, err = tensor.FlattenShape(left, c.step.Axis)
	case "Transpose":
		c.permutation = c.step.Permutation
		if !c.step.PermutationSet {
			c.permutation = operators.ReversePermutation(len(left))
		}

		if err = operators.ValidatePermutation(c.permutation, len(left)); err != nil {
			return err
		}

		c.shape, err = tensor.TransposeShape(left, c.permutation)
	case "Reshape":
		c.shape, err = operators.ResolveReshapeMode(left, c.axes, c.step.AllowZero)
	case "Squeeze":
		omitted := (c.step.SchemaVersion >= 13 && (len(c.inputs) == 1 || c.inputs[1] == nil)) || (c.step.SchemaVersion < 13 && !c.step.AxesSet)
		if omitted {
			c.axes = nil
			for axis, dimension := range left {
				if dimension == 1 {
					c.axes = append(c.axes, int64(axis))
				}
			}
		}

		c.shape, err = tensor.SqueezeShape(left, c.axes)
	case "Unsqueeze":
		c.shape, err = tensor.UnsqueezeShape(left, c.axes)
	case "Gather":
		c.shape, err = tensor.GatherShape(left, c.inputs[1].Shape(), c.step.Axis)
	case "Concat":
		shapes := make([][]int64, len(c.inputs))
		for index, input := range c.inputs {
			if err = ctx.Err(); err != nil {
				return err
			}

			if input.DataType() != c.dataType {
				return fmt.Errorf("%w: Concat types differ", ErrInvalidModel)
			}

			shapes[index] = input.Shape()
		}
		c.shape, err = tensor.ConcatShape(shapes, c.step.Axis)
	case "ConstantOfShape":
		c.shape = slices.Clone(c.axes)
		for _, dim := range c.shape {
			if dim < 0 {
				return fmt.Errorf("%w: ConstantOfShape dimension %d must be nonnegative", ErrInvalidModel, dim)
			}
		}
	case "Slice":
		err = c.planSlice(left)
	case "Cast":
		c.shape = slices.Clone(left)
	case "Pad":
		err = c.planPad(left)
	case "Expand":
		c.shape, err = operators.ResolveExpandShape(left, c.axes)
	}
	if err != nil {
		return fmt.Errorf("%w: shape: %w", ErrInvalidModel, err)
	}

	if len(c.shape) > c.limits.MaxRank {
		return fmt.Errorf("%w: shape output rank", ErrLimit)
	}

	for _, size := range c.shape {
		if size > c.limits.MaxDimension {
			return fmt.Errorf("%w: shape output dimension", ErrLimit)
		}
	}
	if _, c.bytes, err = tensor.ValidateShape(c.shape, c.dataType); err != nil {
		return fmt.Errorf("%w: shape output: %w", ErrLimit, err)
	}

	if c.bytes > c.limits.MaxTensorBytes {
		return fmt.Errorf("%w: shape output bytes %d exceeds limit %d", ErrLimit, c.bytes, c.limits.MaxTensorBytes)
	}

	return ctx.Err()
}

func (c *shapeCall) planSlice(left []int64) (err error) {
	rank := len(left)
	k := len(c.sliceStarts)
	var normAxes []int
	if len(c.inputs) <= 3 || c.inputs[3] == nil {
		if k > rank {
			return fmt.Errorf("%w: Slice slice count %d exceeds data rank %d", ErrInvalidModel, k, rank)
		}

		normAxes = make([]int, k)
		for index := range normAxes {
			normAxes[index] = index
		}
	} else if normAxes, err = operators.NormalizeAxes(c.sliceAxes, rank); err != nil {
		return err
	}

	hasSteps := len(c.inputs) > 4 && c.inputs[4] != nil
	c.shape = slices.Clone(left)
	c.sliceAxisStart = make([]int64, rank)
	c.sliceAxisStep = make([]int64, rank)
	for axis := range c.sliceAxisStep {
		c.sliceAxisStep[axis] = 1
	}

	for index, axis := range normAxes {
		stepVal := int64(1)
		if hasSteps {
			stepVal = c.sliceSteps[index]
			if stepVal == 0 {
				return fmt.Errorf("%w: Slice step must be nonzero", ErrInvalidModel)
			}
		}

		outDim, clampedStart := operators.ResolveSliceAxis(left[axis], c.sliceStarts[index], c.sliceEnds[index], stepVal)
		c.shape[axis] = outDim
		c.sliceAxisStart[axis] = clampedStart
		c.sliceAxisStep[axis] = stepVal
	}

	return nil
}

func (c *shapeCall) planPad(left []int64) (err error) {
	rank := len(left)
	hasAxes := len(c.inputs) > 3 && c.inputs[3] != nil
	if c.padBegins, c.padEnds, err = operators.ResolvePadAxesAndAmounts(rank, c.padRaw, c.padAxes, hasAxes); err != nil {
		return err
	}

	c.shape = make([]int64, rank)
	for axis := 0; axis < rank; axis++ {
		if c.shape[axis], err = operators.ResolvePadAxis(left[axis], c.padBegins[axis], c.padEnds[axis], c.step.PadMode); err != nil {
			return err
		}
	}

	return nil
}

func (c *shapeCall) run(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if c.step.Operator == "Shape" {
		if out, err = tensor.FromInt64(c.shape, c.shapeValues); err != nil {
			return nil, fmt.Errorf("construct Shape destination: %w", err)
		}

		return out, ctx.Err()
	}

	if c.step.Operator == "ConstantOfShape" {
		return c.runConstantOfShape(ctx)
	}

	if c.step.Operator == "Slice" {
		return c.runSlice(ctx)
	}

	if c.step.Operator == "Cast" {
		return c.runCast(ctx)
	}

	if c.step.Operator == "Pad" {
		return c.runPad(ctx)
	}

	if c.step.Operator == "Expand" {
		return c.runExpand(ctx)
	}

	out = destination
	if out == nil {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, fmt.Errorf("allocate shape destination: %w", err)
		}
	}

	switch c.step.Operator {
	case "Flatten":
		err = tensor.FlattenInto(c.inputs[0], out, c.step.Axis)
	case "Transpose":
		err = tensor.TransposeInto(c.inputs[0], out, c.permutation)
	case "Reshape":
		err = tensor.ReshapeInto(c.inputs[0], out)
	case "Squeeze":
		err = tensor.SqueezeInto(c.inputs[0], out, c.axes)
	case "Unsqueeze":
		err = tensor.UnsqueezeInto(c.inputs[0], out, c.axes)
	case "Gather":
		err = tensor.GatherInto(c.inputs[0], c.inputs[1], out, c.step.Axis)
	case "Concat":
		err = tensor.ConcatInto(c.inputs, out, c.step.Axis)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: shape kernel: %w", ErrInvalidModel, err)
	}

	return out, ctx.Err()
}

func (c *shapeCall) runConstantOfShape(ctx context.Context) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
		}

		return out, ctx.Err()
	}

	if c.dataType == Float32 {
		if math.Float32bits(c.step.FillFloat32) == 0 {
			if out, err = tensor.New(Float32, c.shape); err != nil {
				return nil, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
			}

			return out, ctx.Err()
		}

		elemCount := int(c.bytes / 4)
		vals := make([]float32, elemCount)
		fill := c.step.FillFloat32
		for index := range vals {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			vals[index] = fill
		}

		if out, err = tensor.FromFloat32(c.shape, vals); err != nil {
			return nil, fmt.Errorf("construct ConstantOfShape float32 destination: %w", err)
		}

		return out, ctx.Err()
	}

	if c.step.FillInt64 == 0 {
		if out, err = tensor.New(Int64, c.shape); err != nil {
			return nil, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
		}

		return out, ctx.Err()
	}

	elemCount := int(c.bytes / 8)
	vals := make([]int64, elemCount)
	fill := c.step.FillInt64
	for index := range vals {
		if index&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		vals[index] = fill
	}

	if out, err = tensor.FromInt64(c.shape, vals); err != nil {
		return nil, fmt.Errorf("construct ConstantOfShape int64 destination: %w", err)
	}

	return out, ctx.Err()
}

func (c *shapeCall) runSlice(ctx context.Context) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, fmt.Errorf("allocate Slice destination: %w", err)
		}

		return out, ctx.Err()
	}

	inShape := c.inputs[0].Shape()
	if c.dataType == Float32 {
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Slice float32 input: %w", ErrInvalidModel, err)
		}

		outLen := int(c.bytes / 4)
		var outVals []float32
		if outVals, err = sliceCopy(ctx, inVals, inShape, c.shape, outLen, c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, err
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("construct Slice float32 destination: %w", err)
		}

		return out, ctx.Err()
	}

	var inVals []int64
	if inVals, err = c.inputs[0].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read Slice int64 input: %w", ErrInvalidModel, err)
	}

	outLen := int(c.bytes / 8)
	var outVals []int64
	if outVals, err = sliceCopy(ctx, inVals, inShape, c.shape, outLen, c.sliceAxisStart, c.sliceAxisStep); err != nil {
		return nil, err
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("construct Slice int64 destination: %w", err)
	}

	return out, ctx.Err()
}

func sliceCopy[T float32 | int64](
	ctx context.Context,
	inVals []T,
	inShape []int64,
	outShape []int64,
	outLen int,
	axisStart []int64,
	axisStep []int64,
) (outVals []T, err error) {
	outVals = make([]T, outLen)
	rank := len(inShape)
	inStrides := make([]int, rank)
	stride := 1
	for axis := rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= int(inShape[axis])
	}

	baseOffset := 0
	stepStrides := make([]int, rank)
	for axis := 0; axis < rank; axis++ {
		baseOffset += int(axisStart[axis]) * inStrides[axis]
		stepStrides[axis] = int(axisStep[axis]) * inStrides[axis]
	}

	innerDim := int(outShape[rank-1])
	innerStep := stepStrides[rank-1]
	if rank == 1 {
		if innerStep == 1 {
			copy(outVals, inVals[baseOffset:baseOffset+innerDim])
			return outVals, ctx.Err()
		}

		for j := 0; j < innerDim; j++ {
			if j&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[j] = inVals[baseOffset+j*innerStep]
		}

		return outVals, ctx.Err()
	}

	coords := make([]int64, rank-1)
	inPos := baseOffset
	for outPos := 0; outPos < outLen; outPos += innerDim {
		if (outPos >> 12) != ((outPos + innerDim) >> 12) {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		if innerStep == 1 {
			copy(outVals[outPos:outPos+innerDim], inVals[inPos:inPos+innerDim])
		} else {
			for j := 0; j < innerDim; j++ {
				outVals[outPos+j] = inVals[inPos+j*innerStep]
			}
		}

		for axis := rank - 2; axis >= 0; axis-- {
			coords[axis]++
			inPos += stepStrides[axis]
			if coords[axis] < outShape[axis] {
				break
			}

			inPos -= int(outShape[axis]) * stepStrides[axis]
			coords[axis] = 0
		}
	}

	return outVals, ctx.Err()
}

func (c *shapeCall) runCast(ctx context.Context) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, fmt.Errorf("allocate Cast destination: %w", err)
		}

		return out, ctx.Err()
	}

	srcType := c.inputs[0].DataType()
	switch {
	case srcType == Float32 && c.dataType == Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Cast float32 input: %w", ErrInvalidModel, err)
		}

		if out, err = tensor.FromFloat32(c.shape, inVals); err != nil {
			return nil, fmt.Errorf("construct Cast float32 destination: %w", err)
		}

		return out, ctx.Err()
	case srcType == Int64 && c.dataType == Int64:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read Cast int64 input: %w", ErrInvalidModel, err)
		}

		if out, err = tensor.FromInt64(c.shape, inVals); err != nil {
			return nil, fmt.Errorf("construct Cast int64 destination: %w", err)
		}

		return out, ctx.Err()
	case srcType == Int64 && c.dataType == Float32:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: read Cast int64 input: %w", ErrInvalidModel, err)
		}

		outVals := make([]float32, len(inVals))
		for index, value := range inVals {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = float32(value)
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("construct Cast float32 destination: %w", err)
		}

		return out, ctx.Err()
	default:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Cast float32 input: %w", ErrInvalidModel, err)
		}

		outVals := make([]int64, len(inVals))
		for index, value := range inVals {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = int64(value)
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("construct Cast int64 destination: %w", err)
		}

		return out, ctx.Err()
	}
}

func (c *shapeCall) runPad(ctx context.Context) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, fmt.Errorf("allocate Pad destination: %w", err)
		}

		return out, ctx.Err()
	}

	inShape := c.inputs[0].Shape()
	if c.dataType == Float32 {
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Pad float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if len(c.shape) == 0 {
			outVals = inVals
		} else {
			outLen := int(c.bytes / 4)
			if outVals, err = padCopy(ctx, inVals, inShape, c.shape, outLen, c.padBegins, c.step.PadMode, c.padConstFloat); err != nil {
				return nil, err
			}
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("construct Pad float32 destination: %w", err)
		}

		return out, ctx.Err()
	}

	var inVals []int64
	if inVals, err = c.inputs[0].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read Pad int64 input: %w", ErrInvalidModel, err)
	}

	var outVals []int64
	if len(c.shape) == 0 {
		outVals = inVals
	} else {
		outLen := int(c.bytes / 8)
		if outVals, err = padCopy(ctx, inVals, inShape, c.shape, outLen, c.padBegins, c.step.PadMode, c.padConstInt); err != nil {
			return nil, err
		}
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("construct Pad int64 destination: %w", err)
	}

	return out, ctx.Err()
}

func padCopy[T float32 | int64](
	ctx context.Context,
	inVals []T,
	inShape []int64,
	outShape []int64,
	outLen int,
	begins []int64,
	mode string,
	constVal T,
) (outVals []T, err error) {
	outVals = make([]T, outLen)
	if len(inVals) == 0 {
		for index := range outVals {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = constVal
		}

		return outVals, ctx.Err()
	}

	rank := len(outShape)
	inStrides := make([]int, rank)
	stride := 1
	for axis := rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= int(inShape[axis])
	}

	innerOut := outShape[rank-1]
	innerIn := inShape[rank-1]
	innerBegin := begins[rank-1]
	innerOutInt := int(innerOut)

	jStart := min(innerOut, max(0, innerBegin))
	jEnd := innerOut
	if innerBegin <= math.MaxInt64-innerIn {
		jEnd = max(jStart, min(innerOut, innerBegin+innerIn))
	}

	jStartInt, jEndInt := int(jStart), int(jEnd)
	inStartInt := int(jStart - innerBegin)

	coords := make([]int64, rank-1)
	outerSrc := make([]int64, rank-1)
	outerValid := make([]bool, rank-1)
	invalidCount := 0
	for axis := 0; axis < rank-1; axis++ {
		outerSrc[axis], outerValid[axis] = padSourceIndex(0, inShape[axis], begins[axis], mode)
		if !outerValid[axis] {
			invalidCount++
		}
	}

	for outPos := 0; outPos < outLen; outPos += innerOutInt {
		if (outPos >> 12) != ((outPos + innerOutInt) >> 12) {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		if invalidCount > 0 {
			for j := 0; j < innerOutInt; j++ {
				outVals[outPos+j] = constVal
			}
		} else {
			rowBase := 0
			for axis := 0; axis < rank-1; axis++ {
				rowBase += int(outerSrc[axis]) * inStrides[axis]
			}

			for j := 0; j < jStartInt; j++ {
				src, valid := padSourceIndex(int64(j), innerIn, innerBegin, mode)
				if valid {
					outVals[outPos+j] = inVals[rowBase+int(src)]
				} else {
					outVals[outPos+j] = constVal
				}
			}

			if jEndInt > jStartInt {
				copy(outVals[outPos+jStartInt:outPos+jEndInt], inVals[rowBase+inStartInt:rowBase+inStartInt+(jEndInt-jStartInt)])
			}

			for j := jEndInt; j < innerOutInt; j++ {
				src, valid := padSourceIndex(int64(j), innerIn, innerBegin, mode)
				if valid {
					outVals[outPos+j] = inVals[rowBase+int(src)]
				} else {
					outVals[outPos+j] = constVal
				}
			}
		}

		for axis := rank - 2; axis >= 0; axis-- {
			coords[axis]++
			next := coords[axis]
			if coords[axis] < outShape[axis] {
				src, valid := padSourceIndex(next, inShape[axis], begins[axis], mode)
				if outerValid[axis] != valid {
					if valid {
						invalidCount--
					} else {
						invalidCount++
					}

					outerValid[axis] = valid
				}

				outerSrc[axis] = src
				break
			}

			coords[axis] = 0
			src, valid := padSourceIndex(0, inShape[axis], begins[axis], mode)
			if outerValid[axis] != valid {
				if valid {
					invalidCount--
				} else {
					invalidCount++
				}

				outerValid[axis] = valid
			}

			outerSrc[axis] = src
		}
	}

	return outVals, ctx.Err()
}

func padSourceIndex(outIdx, inDim, padBegin int64, mode string) (src int64, valid bool) {
	if outIdx >= padBegin {
		if padBegin < 0 && outIdx > math.MaxInt64+padBegin {
			src = inDim
		} else {
			src = outIdx - padBegin
		}

		if src < inDim {
			return src, true
		}

		if mode == "edge" {
			return inDim - 1, true
		}
	} else if mode == "edge" {
		return 0, true
	}

	if mode == "constant" {
		return 0, false
	}

	period := 2 * (inDim - 1)
	mod := ((outIdx % period) - (padBegin % period)) % period
	if mod < 0 {
		mod += period
	}

	if mod >= inDim {
		mod = period - mod
	}

	return mod, true
}

func (c *shapeCall) runExpand(ctx context.Context) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, fmt.Errorf("allocate Expand destination: %w", err)
		}

		return out, ctx.Err()
	}

	inShape := c.inputs[0].Shape()
	if c.dataType == Float32 {
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: read Expand float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if len(c.shape) == 0 {
			outVals = inVals
		} else {
			outLen := int(c.bytes / 4)
			if outVals, err = expandCopy(ctx, inVals, inShape, c.shape, outLen); err != nil {
				return nil, err
			}
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("construct Expand float32 destination: %w", err)
		}

		return out, ctx.Err()
	}

	var inVals []int64
	if inVals, err = c.inputs[0].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read Expand int64 input: %w", ErrInvalidModel, err)
	}

	var outVals []int64
	if len(c.shape) == 0 {
		outVals = inVals
	} else {
		outLen := int(c.bytes / 8)
		if outVals, err = expandCopy(ctx, inVals, inShape, c.shape, outLen); err != nil {
			return nil, err
		}
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("construct Expand int64 destination: %w", err)
	}

	return out, ctx.Err()
}

func expandCopy[T float32 | int64](
	ctx context.Context,
	inVals []T,
	inShape []int64,
	outShape []int64,
	outLen int,
) (outVals []T, err error) {
	outVals = make([]T, outLen)
	if slices.Equal(inShape, outShape) {
		copy(outVals, inVals)
		return outVals, ctx.Err()
	}

	if len(inVals) == 1 {
		fill := inVals[0]
		for index := range outVals {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = fill
		}

		return outVals, ctx.Err()
	}

	rank := len(outShape)
	inStrides := make([]int, rank)
	stride := 1
	offset := rank - len(inShape)
	for axis := len(inShape) - 1; axis >= 0; axis-- {
		if inShape[axis] > 1 {
			inStrides[offset+axis] = stride
		}

		stride *= int(inShape[axis])
	}

	innerDim := int(outShape[rank-1])
	innerStride := inStrides[rank-1]
	coords := make([]int64, rank-1)
	inPos := 0
	for outPos := 0; outPos < outLen; outPos += innerDim {
		if (outPos >> 12) != ((outPos + innerDim) >> 12) {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		if innerStride == 1 {
			copy(outVals[outPos:outPos+innerDim], inVals[inPos:inPos+innerDim])
		} else {
			fill := inVals[inPos]
			for j := 0; j < innerDim; j++ {
				outVals[outPos+j] = fill
			}
		}

		for axis := rank - 2; axis >= 0; axis-- {
			coords[axis]++
			inPos += inStrides[axis]
			if coords[axis] < outShape[axis] {
				break
			}

			inPos -= int(outShape[axis]) * inStrides[axis]
			coords[axis] = 0
		}
	}

	return outVals, ctx.Err()
}
