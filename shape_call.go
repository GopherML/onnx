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
	return newShapeCallWithExt(step, inputs, nil, limits)
}

func isSupportedShapeDataType(dt DataType) (supported bool) {
	return dt == Float32 || dt == Int64 || dt == Bool || dt == Int32 || dt == Float16 || dt == Int8 || dt == Uint8
}

func newShapeCallWithExt(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *shapeCall, err error) {
	var c shapeCall
	c.step, c.inputs, c.extInputs, c.limits = step, inputs, extInputs, limits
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
		var inShape []int64
		c.dataType, inShape, _ = valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if !isSupportedShapeDataType(c.dataType) {
			return nil, fmt.Errorf("%w: Slice data input must be float32, float16, int64, int32, or bool", ErrInvalidModel)
		}

		inRank := len(inShape)
		if inRank < 1 {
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

			if k > int64(inRank) {
				return nil, fmt.Errorf("%w: Slice slice count %d exceeds data rank %d", ErrInvalidModel, k, inRank)
			}

			if c.workspace, err = sumScratch(c.workspace, inputs[slot].ByteSize()); err != nil {
				return nil, err
			}
		}

		return &c, nil
	}

	if step.Operator == "Cast" {
		dt, _, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if !isSupportedShapeDataType(dt) {
			return nil, fmt.Errorf("%w: Cast input must be float32, float16, int64, int32, or bool", ErrInvalidModel)
		}

		c.dataType = step.CastTo
		c.workspace = inBytes
		return &c, nil
	}

	if step.Operator == "Pad" {
		dt, inShape, _ := valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if !isSupportedShapeDataType(dt) {
			return nil, fmt.Errorf("%w: Pad data input must be float32, float16, int64, int32, or bool", ErrInvalidModel)
		}

		inRank := len(inShape)
		if inputs[1].DataType() != Int64 {
			return nil, fmt.Errorf("%w: Pad pads input must be int64", ErrInvalidModel)
		}

		if inputs[1].Rank() != 1 {
			return nil, fmt.Errorf("%w: Pad pads input must have rank one", ErrInvalidModel)
		}

		if inputs[1].Len()%2 != 0 {
			return nil, fmt.Errorf("%w: Pad pads length %d must be even", ErrInvalidModel, inputs[1].Len())
		}

		if len(inputs) > 2 && (inputs[2] != nil || !extAt(extInputs, 2).isZero()) {
			cvType, cvShape, _ := valueSlotMeta(inputs[2], extAt(extInputs, 2))
			if cvType != dt {
				return nil, fmt.Errorf("%w: Pad constant_value type %v differs from data type %v", ErrInvalidModel, cvType, dt)
			}

			if len(cvShape) != 0 {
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

			if inputs[3].Len() > int64(inRank) {
				return nil, fmt.Errorf("%w: Pad axes count %d exceeds data rank %d", ErrInvalidModel, inputs[3].Len(), inRank)
			}
		} else if inputs[1].Len() != 2*int64(inRank) {
			return nil, fmt.Errorf("%w: Pad pads length %d differs from 2*rank %d", ErrInvalidModel, inputs[1].Len(), 2*inRank)
		}

		c.dataType = dt
		for slot := range inputs {
			_, _, slotBytes := valueSlotMeta(inputs[slot], extAt(extInputs, slot))
			if slotBytes == 0 {
				continue
			}

			if c.workspace, err = sumScratch(c.workspace, slotBytes); err != nil {
				return nil, err
			}
		}

		return &c, nil
	}

	if step.Operator == "Expand" {
		dt, _, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if !isSupportedShapeDataType(dt) {
			return nil, fmt.Errorf("%w: Expand input must be float32, float16, int64, int32, or bool", ErrInvalidModel)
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
		if c.workspace, err = sumScratch(inBytes, inputs[1].ByteSize()); err != nil {
			return nil, err
		}

		return &c, nil
	}

	if step.Operator == "Size" {
		dt, inShape, _ := valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if !isSupportedShapeDataType(dt) {
			return nil, fmt.Errorf("%w: Size input must be float32, float16, int64, int32, or bool", ErrInvalidModel)
		}

		var elements int64
		if elements, _, err = validateShape(inShape, dt); err != nil {
			return nil, fmt.Errorf("%w: Size input: %w", ErrInvalidModel, err)
		}

		c.dataType = Int64
		c.sizeCount = elements
		c.workspace = 0
		return &c, nil
	}

	if step.Operator == "Trilu" {
		dt, inShape, inBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
		if !isSupportedShapeDataType(dt) {
			return nil, fmt.Errorf("%w: Trilu input must be float32, float16, int64, int32, or bool", ErrInvalidModel)
		}

		if len(inShape) < 2 {
			return nil, fmt.Errorf("%w: Trilu input rank %d must be at least 2", ErrInvalidModel, len(inShape))
		}

		c.dataType = dt
		c.workspace = inBytes
		if len(inputs) > 1 && inputs[1] != nil {
			if inputs[1].DataType() != Int64 {
				return nil, fmt.Errorf("%w: Trilu k input must be int64", ErrInvalidModel)
			}

			if inputs[1].Rank() != 0 {
				return nil, fmt.Errorf("%w: Trilu k input must be rank-0 scalar", ErrInvalidModel)
			}

			if c.workspace, err = sumScratch(c.workspace, inputs[1].ByteSize()); err != nil {
				return nil, err
			}
		}

		return &c, nil
	}

	var inShape []int64
	c.dataType, inShape, _ = valueSlotMeta(inputs[0], extAt(extInputs, 0))
	inRank := len(inShape)
	if step.Operator == "Shape" {
		c.dataType = Int64
		c.workspace = int64(inRank) * 8
	}

	if step.SchemaVersion < 13 && (step.Operator == "Squeeze" || step.Operator == "Unsqueeze") && step.AxesSet {
		count := int64(len(step.Axes))
		if count > int64(limits.MaxRank) || step.Operator == "Squeeze" && count > int64(inRank) || step.Operator == "Unsqueeze" && count > int64(limits.MaxRank-inRank) {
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
			if count > int64(limits.MaxRank) || step.Operator == "Squeeze" && count > int64(inRank) || step.Operator == "Unsqueeze" && count > int64(limits.MaxRank-inRank) {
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
	step            operators.Step
	inputs          []*tensor.Tensor
	extInputs       []extValue
	limits          Limits
	dataType        DataType
	shape           []int64
	axes            []int64
	permutation     []int64
	shapeValues     []int64
	sliceStarts     []int64
	sliceEnds       []int64
	sliceAxes       []int64
	sliceSteps      []int64
	sliceAxisStart  []int64
	sliceAxisStep   []int64
	padRaw          []int64
	padAxes         []int64
	padBegins       []int64
	padEnds         []int64
	padConstFloat   float32
	padConstInt     int64
	padConstBool    bool
	padConstInt32   int32
	padConstFloat16 uint16
	sizeCount       int64
	triluK          int64
	bytes           int64
	workspace       int64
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

	if c.step.Operator == "Size" {
		return c.planShape(ctx, nil)
	}

	_, inShape, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	if c.step.Operator == "Trilu" {
		if len(c.inputs) > 1 && c.inputs[1] != nil {
			var kVals []int64
			if kVals, err = c.inputs[1].Int64Values(); err != nil {
				return err
			}

			c.triluK = kVals[0]
		}

		return c.planShape(ctx, inShape)
	}

	if c.step.Operator == "Cast" {
		return c.planShape(ctx, inShape)
	}

	if c.step.Operator == "Pad" {
		if c.padRaw, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}

		if len(c.inputs) > 2 && (c.inputs[2] != nil || !extAt(c.extInputs, 2).isZero()) {
			switch c.dataType {
			case Float32:
				var vals []float32
				if vals, err = c.inputs[2].Float32Values(); err != nil {
					return err
				}

				c.padConstFloat = vals[0]
			case Int64:
				var vals []int64
				if vals, err = c.inputs[2].Int64Values(); err != nil {
					return err
				}

				c.padConstInt = vals[0]
			case Bool:
				c.padConstBool = c.extInputs[2].bools.values[0]
			case Int32:
				c.padConstInt32 = c.extInputs[2].int32s.values[0]
			case Float16:
				c.padConstFloat16 = c.extInputs[2].float16s.values[0]
			}
		}

		if len(c.inputs) > 3 && c.inputs[3] != nil {
			if c.padAxes, err = c.inputs[3].Int64Values(); err != nil {
				return err
			}
		}

		return c.planShape(ctx, inShape)
	}

	if c.step.Operator == "Expand" {
		if c.axes, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}

		return c.planShape(ctx, inShape)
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

		return c.planShape(ctx, inShape)
	}

	if c.workspace > 0 && c.step.Operator != "Shape" {
		if c.axes, err = c.inputs[1].Int64Values(); err != nil {
			return err
		}
	}

	return c.planShape(ctx, inShape)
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
		for index := range c.inputs {
			if err = ctx.Err(); err != nil {
				return err
			}

			slotType, slotShape, _ := valueSlotMeta(c.inputs[index], extAt(c.extInputs, index))
			if slotType != c.dataType {
				return fmt.Errorf("%w: Concat types differ", ErrInvalidModel)
			}

			shapes[index] = slotShape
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
	case "Size":
		c.shape = nil
	case "Trilu":
		c.shape = slices.Clone(left)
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
	if _, c.bytes, err = validateShape(c.shape, c.dataType); err != nil {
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
	var extOut extValue
	if out, extOut, err = c.runValue(ctx, destination); err != nil {
		return nil, err
	}

	if !extOut.isZero() {
		return nil, fmt.Errorf("%w: shape call produced extended tensor %v", ErrInvalidModel, extOut.dataType())
	}

	return out, nil
}

func (c *shapeCall) runValue(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.step.Operator == "Shape" {
		if out, err = tensor.FromInt64(c.shape, c.shapeValues); err != nil {
			return nil, extOut, fmt.Errorf("construct Shape destination: %w", err)
		}

		return out, extOut, ctx.Err()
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

	if c.step.Operator == "Size" {
		if out, err = tensor.FromInt64(nil, []int64{c.sizeCount}); err != nil {
			return nil, extOut, fmt.Errorf("construct Size destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	if c.step.Operator == "Trilu" {
		return c.runTrilu(ctx)
	}

	if isExtDataType(c.dataType) {
		switch c.dataType {
		case Bool:
			inSlices := make([][]bool, len(c.extInputs))
			inShapes := make([][]int64, len(c.extInputs))
			for idx, ext := range c.extInputs {
				if ext.bools != nil {
					inSlices[idx] = ext.bools.values
					inShapes[idx] = ext.bools.shape
				}
			}

			var outVals []bool
			if outVals, err = runExtShapeSlice(ctx, c.step.Operator, inSlices, inShapes, c.inputs, c.shape, c.permutation, c.step.Axis); err != nil {
				return nil, extOut, err
			}

			extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		case Int32:
			inSlices := make([][]int32, len(c.extInputs))
			inShapes := make([][]int64, len(c.extInputs))
			for idx, ext := range c.extInputs {
				if ext.int32s != nil {
					inSlices[idx] = ext.int32s.values
					inShapes[idx] = ext.int32s.shape
				}
			}

			var outVals []int32
			if outVals, err = runExtShapeSlice(ctx, c.step.Operator, inSlices, inShapes, c.inputs, c.shape, c.permutation, c.step.Axis); err != nil {
				return nil, extOut, err
			}

			extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		case Float16:
			inSlices := make([][]uint16, len(c.extInputs))
			inShapes := make([][]int64, len(c.extInputs))
			for idx, ext := range c.extInputs {
				if ext.float16s != nil {
					inSlices[idx] = ext.float16s.values
					inShapes[idx] = ext.float16s.shape
				}
			}

			var outVals []uint16
			if outVals, err = runExtShapeSlice(ctx, c.step.Operator, inSlices, inShapes, c.inputs, c.shape, c.permutation, c.step.Axis); err != nil {
				return nil, extOut, err
			}

			extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		case Int8:
			inSlices := make([][]int8, len(c.extInputs))
			inShapes := make([][]int64, len(c.extInputs))
			for idx, ext := range c.extInputs {
				if ext.int8s != nil {
					inSlices[idx] = ext.int8s.values
					inShapes[idx] = ext.int8s.shape
				}
			}

			var outVals []int8
			if outVals, err = runExtShapeSlice(ctx, c.step.Operator, inSlices, inShapes, c.inputs, c.shape, c.permutation, c.step.Axis); err != nil {
				return nil, extOut, err
			}

			extOut.int8s = newOwnedScalarTensor(Int8, c.shape, outVals)
		case Uint8:
			inSlices := make([][]uint8, len(c.extInputs))
			inShapes := make([][]int64, len(c.extInputs))
			for idx, ext := range c.extInputs {
				if ext.uint8s != nil {
					inSlices[idx] = ext.uint8s.values
					inShapes[idx] = ext.uint8s.shape
				}
			}

			var outVals []uint8
			if outVals, err = runExtShapeSlice(ctx, c.step.Operator, inSlices, inShapes, c.inputs, c.shape, c.permutation, c.step.Axis); err != nil {
				return nil, extOut, err
			}

			extOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outVals)
		}

		return nil, extOut, ctx.Err()
	}

	out = destination
	if out == nil {
		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate shape destination: %w", err)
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
		return nil, extOut, fmt.Errorf("%w: shape kernel: %w", ErrInvalidModel, err)
	}

	return out, extOut, ctx.Err()
}

func (c *shapeCall) allocateExtZero(dataType DataType, shape []int64) (extOut extValue, err error) {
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

func fillSlice[T any](ctx context.Context, count int, fill T) (vals []T, err error) {
	vals = make([]T, count)
	for index := range vals {
		if index&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		vals[index] = fill
	}

	return vals, ctx.Err()
}

func (c *shapeCall) runConstantOfShape(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = c.allocateExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	switch c.dataType {
	case Bool:
		if !c.step.FillBool {
			if extOut.bools, err = newZeroBoolTensor(c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate ConstantOfShape bool destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		var vals []bool
		if vals, err = fillSlice(ctx, int(c.bytes), true); err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, vals)
		return nil, extOut, ctx.Err()
	case Int32:
		if c.step.FillInt32 == 0 {
			if extOut.int32s, err = newZeroScalarTensor[int32](Int32, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate ConstantOfShape int32 destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		var vals []int32
		if vals, err = fillSlice(ctx, int(c.bytes/4), c.step.FillInt32); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, vals)
		return nil, extOut, ctx.Err()
	case Float16:
		if c.step.FillFloat16 == 0 {
			if extOut.float16s, err = newZeroScalarTensor[uint16](Float16, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate ConstantOfShape float16 destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		var vals []uint16
		if vals, err = fillSlice(ctx, int(c.bytes/2), c.step.FillFloat16); err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, vals)
		return nil, extOut, ctx.Err()
	case Float32:
		if math.Float32bits(c.step.FillFloat32) == 0 {
			if out, err = tensor.New(Float32, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
			}

			return out, extOut, ctx.Err()
		}

		var vals []float32
		if vals, err = fillSlice(ctx, int(c.bytes/4), c.step.FillFloat32); err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromFloat32(c.shape, vals); err != nil {
			return nil, extOut, fmt.Errorf("construct ConstantOfShape float32 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	default:
		if c.step.FillInt64 == 0 {
			if out, err = tensor.New(Int64, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate ConstantOfShape destination: %w", err)
			}

			return out, extOut, ctx.Err()
		}

		var vals []int64
		if vals, err = fillSlice(ctx, int(c.bytes/8), c.step.FillInt64); err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromInt64(c.shape, vals); err != nil {
			return nil, extOut, fmt.Errorf("construct ConstantOfShape int64 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}
}

func (c *shapeCall) runSlice(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = c.allocateExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Slice destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Slice destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	_, inShape, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	switch c.dataType {
	case Bool:
		var outVals []bool
		if outVals, err = sliceCopy(ctx, c.extInputs[0].bools.values, inShape, c.shape, int(c.bytes), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if outVals, err = sliceCopy(ctx, c.extInputs[0].int32s.values, inShape, c.shape, int(c.bytes/4), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if outVals, err = sliceCopy(ctx, c.extInputs[0].float16s.values, inShape, c.shape, int(c.bytes/2), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int8:
		var outVals []int8
		if outVals, err = sliceCopy(ctx, c.extInputs[0].int8s.values, inShape, c.shape, int(c.bytes), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		extOut.int8s = newOwnedScalarTensor(Int8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Uint8:
		var outVals []uint8
		if outVals, err = sliceCopy(ctx, c.extInputs[0].uint8s.values, inShape, c.shape, int(c.bytes), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		extOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Slice float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if outVals, err = sliceCopy(ctx, inVals, inShape, c.shape, int(c.bytes/4), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Slice float32 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	default:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Slice int64 input: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if outVals, err = sliceCopy(ctx, inVals, inShape, c.shape, int(c.bytes/8), c.sliceAxisStart, c.sliceAxisStep); err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Slice int64 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}
}

func sliceCopy[T float32 | int64 | bool | int32 | uint16 | int8 | uint8](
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

func castSlice[S, D any](ctx context.Context, in []S, fn func(S) D) (out []D, err error) {
	out = make([]D, len(in))
	for index, value := range in {
		if index&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		out[index] = fn(value)
	}

	return out, ctx.Err()
}

func boolToNum[D int64 | int32 | int8 | uint8 | float32](value bool) (out D) {
	if value {
		return 1
	}

	return 0
}

func (c *shapeCall) runCast(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = c.allocateExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Cast destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Cast destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	srcType, _, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	var (
		srcF32 []float32
		srcI64 []int64
		srcB   []bool
		srcI32 []int32
		srcF16 []uint16
		srcI8  []int8
		srcU8  []uint8
	)

	switch srcType {
	case Float32:
		if srcF32, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Cast float32 input: %w", ErrInvalidModel, err)
		}
	case Int64:
		if srcI64, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Cast int64 input: %w", ErrInvalidModel, err)
		}
	case Bool:
		srcB = c.extInputs[0].bools.values
	case Int32:
		srcI32 = c.extInputs[0].int32s.values
	case Float16:
		srcF16 = c.extInputs[0].float16s.values
	case Int8:
		srcI8 = c.extInputs[0].int8s.values
	case Uint8:
		srcU8 = c.extInputs[0].uint8s.values
	}

	switch c.dataType {
	case Float32:
		var outVals []float32
		switch srcType {
		case Float32:
			outVals = srcF32
		case Float16:
			outVals, err = castSlice(ctx, srcF16, float16ToFloat32)
		case Int64:
			outVals, err = castSlice(ctx, srcI64, func(v int64) float32 { return float32(v) })
		case Int32:
			outVals, err = castSlice(ctx, srcI32, func(v int32) float32 { return float32(v) })
		case Int8:
			outVals, err = castSlice(ctx, srcI8, func(v int8) float32 { return float32(v) })
		case Uint8:
			outVals, err = castSlice(ctx, srcU8, func(v uint8) float32 { return float32(v) })
		case Bool:
			outVals, err = castSlice(ctx, srcB, boolToNum[float32])
		}

		if err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Cast float32 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	case Float16:
		var outBits []uint16
		switch srcType {
		case Float16:
			outBits = slices.Clone(srcF16)
		case Float32:
			outBits, err = castSlice(ctx, srcF32, float32ToFloat16)
		case Int64:
			outBits, err = castSlice(ctx, srcI64, func(v int64) uint16 { return float32ToFloat16(float32(v)) })
		case Int32:
			outBits, err = castSlice(ctx, srcI32, func(v int32) uint16 { return float32ToFloat16(float32(v)) })
		case Int8:
			outBits, err = castSlice(ctx, srcI8, func(v int8) uint16 { return float32ToFloat16(float32(v)) })
		case Uint8:
			outBits, err = castSlice(ctx, srcU8, func(v uint8) uint16 { return float32ToFloat16(float32(v)) })
		case Bool:
			outBits, err = castSlice(ctx, srcB, func(v bool) uint16 {
				if v {
					return 0x3C00
				}

				return 0
			})
		}

		if err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outBits)
		return nil, extOut, ctx.Err()
	case Int64:
		var outVals []int64
		switch srcType {
		case Int64:
			outVals = srcI64
		case Float32:
			outVals, err = castSlice(ctx, srcF32, func(v float32) int64 { return int64(v) })
		case Float16:
			outVals, err = castSlice(ctx, srcF16, func(v uint16) int64 { return int64(float16ToFloat32(v)) })
		case Int32:
			outVals, err = castSlice(ctx, srcI32, func(v int32) int64 { return int64(v) })
		case Int8:
			outVals, err = castSlice(ctx, srcI8, func(v int8) int64 { return int64(v) })
		case Uint8:
			outVals, err = castSlice(ctx, srcU8, func(v uint8) int64 { return int64(v) })
		case Bool:
			outVals, err = castSlice(ctx, srcB, boolToNum[int64])
		}

		if err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Cast int64 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		switch srcType {
		case Int32:
			outVals = slices.Clone(srcI32)
		case Float32:
			outVals, err = castSlice(ctx, srcF32, func(v float32) int32 { return int32(v) })
		case Float16:
			outVals, err = castSlice(ctx, srcF16, func(v uint16) int32 { return int32(float16ToFloat32(v)) })
		case Int64:
			outVals, err = castSlice(ctx, srcI64, func(v int64) int32 { return int32(v) })
		case Int8:
			outVals, err = castSlice(ctx, srcI8, func(v int8) int32 { return int32(v) })
		case Uint8:
			outVals, err = castSlice(ctx, srcU8, func(v uint8) int32 { return int32(v) })
		case Bool:
			outVals, err = castSlice(ctx, srcB, boolToNum[int32])
		}

		if err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int8:
		var outVals []int8
		switch srcType {
		case Int8:
			outVals = slices.Clone(srcI8)
		case Float32:
			outVals, err = castSlice(ctx, srcF32, func(v float32) int8 { return int8(v) })
		case Float16:
			outVals, err = castSlice(ctx, srcF16, func(v uint16) int8 { return int8(float16ToFloat32(v)) })
		case Int64:
			outVals, err = castSlice(ctx, srcI64, func(v int64) int8 { return int8(v) })
		case Int32:
			outVals, err = castSlice(ctx, srcI32, func(v int32) int8 { return int8(v) })
		case Uint8:
			outVals, err = castSlice(ctx, srcU8, func(v uint8) int8 { return int8(v) })
		case Bool:
			outVals, err = castSlice(ctx, srcB, boolToNum[int8])
		}

		if err != nil {
			return nil, extOut, err
		}

		extOut.int8s = newOwnedScalarTensor(Int8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Uint8:
		var outVals []uint8
		switch srcType {
		case Uint8:
			outVals = slices.Clone(srcU8)
		case Float32:
			outVals, err = castSlice(ctx, srcF32, func(v float32) uint8 { return uint8(v) })
		case Float16:
			outVals, err = castSlice(ctx, srcF16, func(v uint16) uint8 { return uint8(float16ToFloat32(v)) })
		case Int64:
			outVals, err = castSlice(ctx, srcI64, func(v int64) uint8 { return uint8(v) })
		case Int32:
			outVals, err = castSlice(ctx, srcI32, func(v int32) uint8 { return uint8(v) })
		case Int8:
			outVals, err = castSlice(ctx, srcI8, func(v int8) uint8 { return uint8(v) })
		case Bool:
			outVals, err = castSlice(ctx, srcB, boolToNum[uint8])
		}

		if err != nil {
			return nil, extOut, err
		}

		extOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outVals)
		return nil, extOut, ctx.Err()
	default:
		var outVals []bool
		switch srcType {
		case Bool:
			outVals = slices.Clone(srcB)
		case Float32:
			outVals, err = castSlice(ctx, srcF32, func(v float32) bool { return v != 0 })
		case Float16:
			outVals, err = castSlice(ctx, srcF16, func(v uint16) bool { return (v & 0x7FFF) != 0 })
		case Int64:
			outVals, err = castSlice(ctx, srcI64, func(v int64) bool { return v != 0 })
		case Int32:
			outVals, err = castSlice(ctx, srcI32, func(v int32) bool { return v != 0 })
		case Int8:
			outVals, err = castSlice(ctx, srcI8, func(v int8) bool { return v != 0 })
		case Uint8:
			outVals, err = castSlice(ctx, srcU8, func(v uint8) bool { return v != 0 })
		}

		if err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	}
}

func (c *shapeCall) runPad(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = c.allocateExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Pad destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Pad destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	_, inShape, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	switch c.dataType {
	case Bool:
		var outVals []bool
		if len(c.shape) == 0 {
			outVals = slices.Clone(c.extInputs[0].bools.values)
		} else {
			if outVals, err = padCopy(ctx, c.extInputs[0].bools.values, inShape, c.shape, int(c.bytes), c.padBegins, c.step.PadMode, c.padConstBool); err != nil {
				return nil, extOut, err
			}
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if len(c.shape) == 0 {
			outVals = slices.Clone(c.extInputs[0].int32s.values)
		} else {
			if outVals, err = padCopy(ctx, c.extInputs[0].int32s.values, inShape, c.shape, int(c.bytes/4), c.padBegins, c.step.PadMode, c.padConstInt32); err != nil {
				return nil, extOut, err
			}
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if len(c.shape) == 0 {
			outVals = slices.Clone(c.extInputs[0].float16s.values)
		} else {
			if outVals, err = padCopy(ctx, c.extInputs[0].float16s.values, inShape, c.shape, int(c.bytes/2), c.padBegins, c.step.PadMode, c.padConstFloat16); err != nil {
				return nil, extOut, err
			}
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Pad float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if len(c.shape) == 0 {
			outVals = inVals
		} else {
			if outVals, err = padCopy(ctx, inVals, inShape, c.shape, int(c.bytes/4), c.padBegins, c.step.PadMode, c.padConstFloat); err != nil {
				return nil, extOut, err
			}
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Pad float32 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	default:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Pad int64 input: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if len(c.shape) == 0 {
			outVals = inVals
		} else {
			if outVals, err = padCopy(ctx, inVals, inShape, c.shape, int(c.bytes/8), c.padBegins, c.step.PadMode, c.padConstInt); err != nil {
				return nil, extOut, err
			}
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Pad int64 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}
}

func padCopy[T float32 | int64 | bool | int32 | uint16](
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

func (c *shapeCall) runExpand(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = c.allocateExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Expand destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Expand destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	_, inShape, _ := valueSlotMeta(c.inputs[0], extAt(c.extInputs, 0))
	switch c.dataType {
	case Bool:
		var outVals []bool
		if len(c.shape) == 0 {
			outVals = slices.Clone(c.extInputs[0].bools.values)
		} else {
			if outVals, err = expandCopy(ctx, c.extInputs[0].bools.values, inShape, c.shape, int(c.bytes)); err != nil {
				return nil, extOut, err
			}
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if len(c.shape) == 0 {
			outVals = slices.Clone(c.extInputs[0].int32s.values)
		} else {
			if outVals, err = expandCopy(ctx, c.extInputs[0].int32s.values, inShape, c.shape, int(c.bytes/4)); err != nil {
				return nil, extOut, err
			}
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if len(c.shape) == 0 {
			outVals = slices.Clone(c.extInputs[0].float16s.values)
		} else {
			if outVals, err = expandCopy(ctx, c.extInputs[0].float16s.values, inShape, c.shape, int(c.bytes/2)); err != nil {
				return nil, extOut, err
			}
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Expand float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if len(c.shape) == 0 {
			outVals = inVals
		} else {
			if outVals, err = expandCopy(ctx, inVals, inShape, c.shape, int(c.bytes/4)); err != nil {
				return nil, extOut, err
			}
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Expand float32 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	default:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Expand int64 input: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if len(c.shape) == 0 {
			outVals = inVals
		} else {
			if outVals, err = expandCopy(ctx, inVals, inShape, c.shape, int(c.bytes/8)); err != nil {
				return nil, extOut, err
			}
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Expand int64 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}
}

func expandCopy[T float32 | int64 | bool | int32 | uint16](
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

func runExtShapeSlice[T bool | int32 | uint16 | int8 | uint8](
	ctx context.Context,
	operator string,
	inSlices [][]T,
	inShapes [][]int64,
	inputs []*tensor.Tensor,
	outShape []int64,
	permutation []int64,
	rawAxis int64,
) (outVals []T, err error) {
	switch operator {
	case "Flatten", "Reshape", "Squeeze", "Unsqueeze":
		return slices.Clone(inSlices[0]), nil
	case "Transpose":
		return transposeSlice(ctx, inSlices[0], inShapes[0], outShape, permutation)
	case "Gather":
		return gatherSlice(ctx, inSlices[0], inShapes[0], inputs[1], outShape, rawAxis)
	case "Concat":
		return concatSlice(ctx, inSlices, inShapes, outShape, rawAxis)
	default:
		return nil, fmt.Errorf("%w: unsupported extended shape operator %q", ErrUnsupported, operator)
	}
}

func transposeSlice[T bool | int32 | uint16 | int8 | uint8](ctx context.Context, inVals []T, inShape, outShape, permutation []int64) (outVals []T, err error) {
	if len(inVals) == 0 || len(inShape) == 0 {
		return slices.Clone(inVals), nil
	}

	rank := len(inShape)
	inStrides := make([]int, rank)
	stride := 1
	for axis := rank - 1; axis >= 0; axis-- {
		inStrides[axis] = stride
		stride *= int(inShape[axis])
	}

	permStrides := make([]int, rank)
	for axis, source := range permutation {
		permStrides[axis] = inStrides[int(source)]
	}

	outLen := len(inVals)
	outVals = make([]T, outLen)
	coords := make([]int64, rank)
	inPos := 0
	for outPos := 0; outPos < outLen; outPos++ {
		if outPos&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		outVals[outPos] = inVals[inPos]
		for axis := rank - 1; axis >= 0; axis-- {
			coords[axis]++
			inPos += permStrides[axis]
			if coords[axis] < outShape[axis] {
				break
			}

			inPos -= int(outShape[axis]) * permStrides[axis]
			coords[axis] = 0
		}
	}

	return outVals, ctx.Err()
}

func gatherSlice[T bool | int32 | uint16 | int8 | uint8](ctx context.Context, dataVals []T, dataShape []int64, indicesTensor *tensor.Tensor, outShape []int64, rawAxis int64) (outVals []T, err error) {
	var axis int
	if axis, err = tensor.NormalizeAxis(rawAxis, len(dataShape)); err != nil {
		return nil, fmt.Errorf("%w: Gather axis: %w", ErrInvalidModel, err)
	}

	var elements int64
	if elements, _, err = validateShape(outShape, Bool); err != nil {
		return nil, fmt.Errorf("%w: Gather shape: %w", ErrLimit, err)
	}

	if elements == 0 {
		return []T{}, nil
	}

	var rawIndices []int64
	if rawIndices, err = indicesTensor.Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read Gather indices: %w", ErrInvalidModel, err)
	}

	axisDim := dataShape[axis]
	indices := make([]int64, len(rawIndices))
	for i, idx := range rawIndices {
		if idx < 0 {
			idx += axisDim
		}

		if idx < 0 || idx >= axisDim {
			return nil, fmt.Errorf("%w: Gather index %d out of bounds for dimension %d", ErrInvalidModel, rawIndices[i], axisDim)
		}

		indices[i] = idx
	}

	outer := int64(1)
	for a := 0; a < axis; a++ {
		outer *= dataShape[a]
	}

	inner := int64(1)
	for a := axis + 1; a < len(dataShape); a++ {
		inner *= dataShape[a]
	}

	outVals = make([]T, int(elements))
	innerInt := int(inner)
	dstPos := 0
	for o := int64(0); o < outer; o++ {
		for i, idx := range indices {
			if i&4095 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			srcStart := int((o*axisDim + idx) * inner)
			copy(outVals[dstPos:dstPos+innerInt], dataVals[srcStart:srcStart+innerInt])
			dstPos += innerInt
		}
	}

	return outVals, ctx.Err()
}

func concatSlice[T bool | int32 | uint16 | int8 | uint8](ctx context.Context, inSlices [][]T, inShapes [][]int64, outShape []int64, rawAxis int64) (outVals []T, err error) {
	var axis int
	if axis, err = tensor.NormalizeAxis(rawAxis, len(outShape)); err != nil {
		return nil, fmt.Errorf("%w: Concat axis: %w", ErrInvalidModel, err)
	}

	var elements int64
	if elements, _, err = validateShape(outShape, Bool); err != nil {
		return nil, fmt.Errorf("%w: Concat shape: %w", ErrLimit, err)
	}

	if elements == 0 {
		return []T{}, nil
	}

	outer := int64(1)
	for a := 0; a < axis; a++ {
		outer *= outShape[a]
	}

	inner := int64(1)
	for a := axis + 1; a < len(outShape); a++ {
		inner *= outShape[a]
	}

	outVals = make([]T, int(elements))
	dstPos := 0
	for o := int64(0); o < outer; o++ {
		if o&4095 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		for idx, inVals := range inSlices {
			chunk := int(inShapes[idx][axis] * inner)
			if chunk == 0 {
				continue
			}

			srcStart := int(o) * chunk
			copy(outVals[dstPos:dstPos+chunk], inVals[srcStart:srcStart+chunk])
			dstPos += chunk
		}
	}

	return outVals, ctx.Err()
}

func (c *shapeCall) runTrilu(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if isExtDataType(c.dataType) {
			if extOut, err = c.allocateExtZero(c.dataType, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate Trilu destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if out, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate Trilu destination: %w", err)
		}

		return out, extOut, ctx.Err()
	}

	switch c.dataType {
	case Float32:
		var inVals []float32
		if inVals, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Trilu float32 input: %w", ErrInvalidModel, err)
		}

		var outVals []float32
		if outVals, err = triluCopy(ctx, inVals, c.shape, c.step.TriluUpper, c.triluK); err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Trilu float32 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	case Int64:
		var inVals []int64
		if inVals, err = c.inputs[0].Int64Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read Trilu int64 input: %w", ErrInvalidModel, err)
		}

		var outVals []int64
		if outVals, err = triluCopy(ctx, inVals, c.shape, c.step.TriluUpper, c.triluK); err != nil {
			return nil, extOut, err
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, extOut, fmt.Errorf("construct Trilu int64 destination: %w", err)
		}

		return out, extOut, ctx.Err()
	case Int32:
		var outVals []int32
		if outVals, err = triluCopy(ctx, c.extInputs[0].int32s.values, c.shape, c.step.TriluUpper, c.triluK); err != nil {
			return nil, extOut, err
		}

		extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
		return nil, extOut, ctx.Err()
	case Float16:
		var outVals []uint16
		if outVals, err = triluCopy(ctx, c.extInputs[0].float16s.values, c.shape, c.step.TriluUpper, c.triluK); err != nil {
			return nil, extOut, err
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outVals)
		return nil, extOut, ctx.Err()
	default:
		var outVals []bool
		if outVals, err = triluCopy(ctx, c.extInputs[0].bools.values, c.shape, c.step.TriluUpper, c.triluK); err != nil {
			return nil, extOut, err
		}

		extOut.bools = newOwnedBoolTensor(c.shape, outVals)
		return nil, extOut, ctx.Err()
	}
}

func triluCopy[T float32 | int64 | bool | int32 | uint16](ctx context.Context, inVals []T, shape []int64, upper bool, k int64) (outVals []T, err error) {
	rows := int(shape[len(shape)-2])
	cols := int(shape[len(shape)-1])
	matElems := rows * cols
	batches := len(inVals) / matElems
	outVals = make([]T, len(inVals))
	idx := 0
	for b := 0; b < batches; b++ {
		for r := 0; r < rows; r++ {
			for col := 0; col < cols; col++ {
				if idx&65535 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, err
					}
				}

				diff := int64(col) - int64(r)
				if (upper && diff >= k) || (!upper && diff <= k) {
					outVals[idx] = inVals[idx]
				}

				idx++
			}
		}
	}

	return outVals, ctx.Err()
}
