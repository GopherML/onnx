package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newNumericalCall(step operators.Step, inputs []*tensor.Tensor, limits Limits) (out *numericalCall, err error) {
	return newNumericalCallWithExt(step, inputs, nil, limits)
}

func newNumericalCallWithExt(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *numericalCall, err error) {
	var c numericalCall
	c.step, c.inputs, c.extInputs = step, inputs, extInputs
	isInt64CapableOp := isInt64NumericalOperator(step.Operator)
	isInt32CapableOp := isInt32NumericalOperator(step.Operator)
	isReduceOp := isReduceOperator(step.Operator)
	for slot := range inputs {
		dt, _, _ := valueSlotMeta(inputs[slot], extAt(extInputs, slot))
		if dt == Invalid {
			continue
		}

		if isReduceOp && operators.IsAxesInputReduce(step.Operator, step.SchemaVersion) && slot == 1 {
			if dt != Int64 {
				return nil, fmt.Errorf("%w: %s axes input must be int64", ErrInvalidModel, step.Operator)
			}

			continue
		}

		if isInt32CapableOp && dt == Int32 {
			continue
		}

		if isInt64CapableOp {
			if dt != Float32 && dt != Int64 {
				return nil, fmt.Errorf("%w: %s input must be float32 or int64", ErrInvalidModel, step.Operator)
			}

			continue
		}

		if dt != Float32 {
			return nil, fmt.Errorf("%w: numerical input must be float32", ErrInvalidModel)
		}
	}

	c.dataType, _, _ = valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if isMatchingMultiInputOp(step.Operator) {
		for slot := 1; slot < len(inputs); slot++ {
			slotType, _, _ := valueSlotMeta(inputs[slot], extAt(extInputs, slot))
			if slotType != Invalid && slotType != c.dataType {
				return nil, fmt.Errorf("%w: %s input types differ (%v vs %v)", ErrInvalidModel, step.Operator, c.dataType, slotType)
			}
		}
	}

	var (
		right    []int64
		bias     []int64
		axes     []int64
		hasRight bool
		hasBias  bool
	)

	_, left, _ := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if len(inputs) > 1 {
		if rType, rShape, _ := valueSlotMeta(inputs[1], extAt(extInputs, 1)); rType != Invalid {
			right = rShape
			hasRight = true
		}
	}

	if len(inputs) > 2 {
		if bType, bShape, _ := valueSlotMeta(inputs[2], extAt(extInputs, 2)); bType != Invalid {
			bias = bShape
			hasBias = true
		}
	}

	if isReduceOp {
		if operators.IsAxesInputReduce(step.Operator, step.SchemaVersion) && hasRight {
			if inputs[1].Rank() != 1 {
				return nil, fmt.Errorf("%w: %s axes input must be rank 1", ErrInvalidModel, step.Operator)
			}

			if axes, err = inputs[1].Int64Values(); err != nil {
				return nil, fmt.Errorf("%w: read %s axes: %w", ErrInvalidModel, step.Operator, err)
			}
		} else {
			axes = step.Axes
		}
	}

	if err = c.plan(left, right, bias, hasRight, hasBias, axes, limits); err != nil {
		return nil, err
	}

	return &c, nil
}

func isInt32NumericalOperator(operator string) (supported bool) {
	switch operator {
	case "Add", "Sub", "Mul", "Div", "Neg", "Abs", "Min", "Max":
		return true
	}

	return false
}

func isInt64NumericalOperator(operator string) (supported bool) {
	switch operator {
	case "Add", "Sub", "Mul", "Div", "Neg", "Abs", "Min", "Max", "ReduceSum", "ReduceMax", "ReduceMin", "Range":
		return true
	}

	return false
}

func isReduceOperator(operator string) (supported bool) {
	switch operator {
	case "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin":
		return true
	}

	return false
}

func isMatchingMultiInputOp(operator string) (supported bool) {
	switch operator {
	case "Add", "Sub", "Mul", "Div", "Min", "Max", "Range":
		return true
	}

	return false
}

func newPreparedNumericalCall(step operators.Step, shapes [][]int64, limits Limits) (out *numericalCall) {
	var (
		c        numericalCall
		right    []int64
		bias     []int64
		hasRight bool
		hasBias  bool
	)

	c.step = step
	c.dataType = Float32
	if len(shapes) > 1 && len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		right = shapes[1]
		hasRight = true
	}

	if len(shapes) > 2 && len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
		bias = shapes[2]
		hasBias = true
	}

	if c.plan(shapes[0], right, bias, hasRight, hasBias, step.Axes, limits) != nil {
		return nil
	}

	return &c
}

// numericalCall audits the pinned kernel paths before numerical allocation.
// Workspace conservatively includes every call-local buffer across all batches.
type numericalCall struct {
	step           operators.Step
	inputs         []*tensor.Tensor
	extInputs      []extValue
	dataType       DataType
	preparedWeight *tensor.PreparedRightTranspose
	reducedAxes    []bool
	softmaxAxis    int
	rangeCount     int64
	rangeStartF    float32
	rangeDeltaF    float32
	rangeStartI    int64
	rangeDeltaI    int64
	shape          []int64
	bytes          int64
	workspace      int64
}

func (c *numericalCall) plan(left, right, bias []int64, hasRight, hasBias bool, axes []int64, limits Limits) (err error) {
	switch c.step.Operator {
	case "Add", "Sub", "Mul", "Div":
		if c.dataType == Int64 || c.dataType == Int32 {
			c.shape, err = operators.ResolveBroadcastShape(left, right)
		} else {
			c.shape, err = tensor.BroadcastShape(left, right)
		}
	case "Pow":
		c.shape, err = tensor.BroadcastShape(left, right)
	case "MatMul":
		c.shape, err = tensor.MatMulShape(left, right)
	case "Gemm":
		c.shape, err = tensor.GemmShape(left, right, c.step.Gemm)
		if err == nil && hasBias {
			err = tensor.ValidateBroadcastTo(bias, c.shape)
		}
	case "Relu", "Sigmoid", "Tanh", "Gelu", "Silu", "LeakyRelu", "Erf", "Sqrt",
		"Neg", "Reciprocal", "Abs", "Exp", "Log", "Floor", "Sin", "Cos", "HardSigmoid", "HardSwish":
		c.shape = left
	case "Min", "Max":
		shapes := make([][]int64, len(c.inputs))
		for index := range c.inputs {
			_, shapes[index], _ = valueSlotMeta(c.inputs[index], extAt(c.extInputs, index))
		}

		c.shape, err = operators.ResolveBroadcastShape(shapes...)
	case "Range":
		if err = c.planRange(limits); err != nil {
			return err
		}
	case "Clip":
		if hasRight && len(right) != 0 {
			return fmt.Errorf("%w: Clip min input must be scalar", ErrInvalidModel)
		}

		if hasBias && len(bias) != 0 {
			return fmt.Errorf("%w: Clip max input must be scalar", ErrInvalidModel)
		}

		c.shape = left
	case "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin":
		if c.reducedAxes, err = operators.ResolveReduceAxes(len(left), axes, c.step.NoopWithEmptyAxes); err != nil {
			return fmt.Errorf("%w: %w", ErrInvalidModel, err)
		}

		c.shape = make([]int64, 0, len(left))
		for axis, size := range left {
			if c.reducedAxes[axis] {
				if c.step.KeepDims {
					c.shape = append(c.shape, 1)
				}
			} else {
				c.shape = append(c.shape, size)
			}
		}
	case "Softmax":
		c.shape = left
		c.softmaxAxis, err = tensor.NormalizeAxis(c.step.Axis, len(left))
	default:
		return fmt.Errorf("%w: missing numerical handler", ErrUnsupported)
	}
	if err != nil {
		return fmt.Errorf("%w: %w", ErrInvalidModel, err)
	}

	if len(c.shape) > limits.MaxRank {
		return fmt.Errorf("%w: numerical output rank", ErrLimit)
	}

	for _, size := range c.shape {
		if size > limits.MaxDimension {
			return fmt.Errorf("%w: numerical output dimension", ErrLimit)
		}
	}
	if _, c.bytes, err = validateShape(c.shape, c.dataType); err != nil {
		return fmt.Errorf("%w: numerical output: %w", ErrLimit, err)
	}

	if c.workspace, err = c.scratch(left, right); err != nil {
		return err
	}

	return nil
}

func (c *numericalCall) scratch(left, right []int64) (bytes int64, err error) {
	if c.bytes == 0 {
		return 0, nil
	}

	switch c.step.Operator {
	case "Relu":
		return checkedScratch(c.bytes, 6)
	case "Sigmoid", "Tanh":
		return checkedScratch(c.bytes, 3)
	case "Gelu", "Silu", "Clip", "LeakyRelu", "Erf", "Sqrt",
		"Neg", "Reciprocal", "Abs", "Exp", "Log", "Floor", "Sin", "Cos", "HardSigmoid", "HardSwish":
		return c.bytes, nil
	case "Min", "Max":
		total := c.bytes
		for slot := range c.inputs {
			_, _, slotBytes := valueSlotMeta(c.inputs[slot], extAt(c.extInputs, slot))
			if total, err = sumScratch(total, slotBytes); err != nil {
				return 0, err
			}
		}

		return total, nil
	case "Range":
		return sumScratch(24, c.bytes)
	case "Pow":
		var (
			leftBytes  int64
			rightBytes int64
		)

		if _, leftBytes, err = tensor.ValidateShape(left, Float32); err != nil {
			return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
		}

		if _, rightBytes, err = tensor.ValidateShape(right, Float32); err != nil {
			return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
		}

		return sumScratch(leftBytes, rightBytes, c.bytes)
	case "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin":
		var leftBytes int64
		if _, leftBytes, err = tensor.ValidateShape(left, c.dataType); err != nil {
			return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
		}

		return sumScratch(leftBytes, c.bytes)
	case "Add", "Sub", "Mul", "Div":
		if c.dataType == Int64 || c.dataType == Int32 {
			var (
				leftBytes  int64
				rightBytes int64
			)

			if _, leftBytes, err = validateShape(left, c.dataType); err != nil {
				return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
			}

			if _, rightBytes, err = validateShape(right, c.dataType); err != nil {
				return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
			}

			return sumScratch(leftBytes, rightBytes, c.bytes)
		}

		if c.step.Operator != "Div" && slices.Equal(left, right) {
			return checkedScratch(c.bytes, 4)
		}

		return 0, nil
	case "Gemm":
		return c.bytes, nil
	case "Softmax":
		if c.step.SchemaVersion < 13 && c.softmaxAxis < len(left)-1 {
			return checkedScratch(c.bytes, 2)
		}

		return 0, nil
	case "MatMul":
		if left[len(left)-1] == 0 {
			return 0, nil
		}

		return c.bytes, nil
	}
	return 0, nil
}

func (c *numericalCall) run(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	var extOut extValue
	if out, extOut, err = c.runValue(ctx, destination); err != nil {
		return nil, err
	}

	if !extOut.isZero() {
		return nil, fmt.Errorf("%w: numerical call produced extended tensor %v", ErrInvalidModel, extOut.dataType())
	}

	return out, nil
}

func (c *numericalCall) runValue(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.dataType == Int32 {
		switch c.step.Operator {
		case "Neg", "Abs":
			return c.runInt32Unary(ctx)
		case "Min", "Max":
			return c.runInt32MinMax(ctx)
		default:
			return c.runInt32Binary(ctx)
		}
	}

	if c.dataType == Int64 {
		switch c.step.Operator {
		case "Neg", "Abs":
			out, err = c.runInt64Unary(ctx, destination)
			return out, extOut, err
		case "Min", "Max":
			out, err = c.runVariadicMinMax(ctx, destination)
			return out, extOut, err
		case "ReduceSum", "ReduceMax", "ReduceMin":
			out, err = c.runReduce(ctx, destination)
			return out, extOut, err
		case "Range":
			out, err = c.runRange(ctx, destination)
			return out, extOut, err
		default:
			out, err = c.runInt64Binary(ctx, destination)
			return out, extOut, err
		}
	}

	out = destination
	if out == nil {
		if out, err = tensor.New(Float32, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate numerical destination: %w", err)
		}
	}

	if c.step.Operator == "Relu" && c.bytes != 0 {
		out, err = c.runPreservingRelu(ctx, out)
		return out, extOut, err
	}

	switch c.step.Operator {
	case "Gelu":
		out, err = c.runGelu(ctx, out)
		return out, extOut, err
	case "Silu":
		out, err = c.runSilu(ctx, out)
		return out, extOut, err
	case "Clip":
		out, err = c.runClip(ctx, out)
		return out, extOut, err
	case "LeakyRelu":
		out, err = c.runLeakyRelu(ctx, out)
		return out, extOut, err
	case "Erf":
		out, err = c.runErf(ctx, out)
		return out, extOut, err
	case "Sqrt":
		out, err = c.runSqrt(ctx, out)
		return out, extOut, err
	case "Neg", "Reciprocal", "Abs", "Exp", "Log", "Floor", "Sin", "Cos", "HardSigmoid", "HardSwish":
		out, err = c.runUnaryFloat32(ctx, out)
		return out, extOut, err
	case "Min", "Max":
		out, err = c.runVariadicMinMax(ctx, out)
		return out, extOut, err
	case "Range":
		out, err = c.runRange(ctx, out)
		return out, extOut, err
	case "Pow":
		out, err = c.runPow(ctx, out)
		return out, extOut, err
	case "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin":
		out, err = c.runReduce(ctx, out)
		return out, extOut, err
	}

	left := c.inputs[0]
	switch c.step.Operator {
	case "Add":
		err = tensor.AddInto(left, c.inputs[1], out)
	case "Sub":
		err = tensor.SubInto(left, c.inputs[1], out)
	case "Mul":
		err = tensor.MulInto(left, c.inputs[1], out)
	case "Div":
		err = tensor.DivInto(left, c.inputs[1], out)
	case "MatMul":
		if c.preparedWeight != nil && c.bytes != 0 && left.Rank() >= 2 {
			err = c.runPreparedMatMul(left, out)
		} else {
			err = tensor.MatMulInto(left, c.inputs[1], out)
		}
	case "Gemm":
		var bias *tensor.Tensor
		if len(c.inputs) > 2 {
			bias = c.inputs[2]
		}

		if c.preparedWeight != nil && c.bytes != 0 {
			cfg := c.step.Gemm
			cfg.TransposeB = true
			err = c.preparedWeight.GemmInto(left, bias, out, cfg)
		} else {
			err = tensor.GemmInto(left, c.inputs[1], bias, out, c.step.Gemm)
		}
	case "Relu":
		err = tensor.ReLUInto(left, out)
	case "Sigmoid":
		err = tensor.SigmoidInto(left, out)
	case "Tanh":
		err = tensor.TanhInto(left, out)
	case "Softmax":
		if c.step.SchemaVersion < 13 && c.softmaxAxis < left.Rank()-1 {
			err = runSoftmax2DCoerced(left, out, c.softmaxAxis)
		} else {
			err = tensor.SoftmaxInto(left, out, int64(c.softmaxAxis))
		}
	}
	if err != nil {
		return nil, extOut, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	return out, extOut, nil
}

func runSoftmax2DCoerced(left, out *tensor.Tensor, axis int) (err error) {
	if left.Len() == 0 {
		return nil
	}

	shape := left.Shape()
	outer := int64(1)
	for _, dim := range shape[:axis] {
		outer *= dim
	}

	inner := int64(1)
	for _, dim := range shape[axis:] {
		inner *= dim
	}

	var (
		flatIn  *tensor.Tensor
		flatOut *tensor.Tensor
	)

	if flatIn, err = tensor.New(Float32, []int64{outer, inner}); err != nil {
		return err
	}

	if err = tensor.ReshapeInto(left, flatIn); err != nil {
		return err
	}

	if flatOut, err = tensor.New(Float32, []int64{outer, inner}); err != nil {
		return err
	}

	if err = tensor.SoftmaxInto(flatIn, flatOut, 1); err != nil {
		return err
	}

	return tensor.ReshapeInto(flatOut, out)
}

func (c *numericalCall) runPreparedMatMul(left, out *tensor.Tensor) (err error) {
	cfg := tensor.GemmConfig{
		Alpha:      1,
		Beta:       0,
		TransposeB: true,
	}
	if left.Rank() == 2 {
		return c.preparedWeight.GemmInto(left, nil, out, cfg)
	}

	leftShape := left.Shape()
	kDim := leftShape[len(leftShape)-1]
	outerRows := left.Len() / kDim
	nDim := c.shape[len(c.shape)-1]

	var (
		flatLeft *tensor.Tensor
		flatOut  *tensor.Tensor
	)

	if flatLeft, err = tensor.New(Float32, []int64{outerRows, kDim}); err != nil {
		return err
	}

	if err = tensor.ReshapeInto(left, flatLeft); err != nil {
		return err
	}

	if flatOut, err = tensor.New(Float32, []int64{outerRows, nDim}); err != nil {
		return err
	}

	if err = c.preparedWeight.GemmInto(flatLeft, nil, flatOut, cfg); err != nil {
		return err
	}

	return tensor.ReshapeInto(flatOut, out)
}

// runTransposedRightMatMul computes left @ right^T (transposing the last two
// axes of right) directly via GemmInto(TransposeB: true) without materializing
// the transposed right tensor. All input dimensions must be positive and
// left/right must have rank >= 2 with matching trailing K dimensions.
func runTransposedRightMatMul(ctx context.Context, left, right, destination *tensor.Tensor, outShape []int64) (out *tensor.Tensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	cfg := tensor.GemmConfig{
		Alpha:      1,
		Beta:       0,
		TransposeB: true,
	}

	if left.Rank() == 2 && right.Rank() == 2 {
		out = destination
		if out == nil {
			if out, err = tensor.New(Float32, outShape); err != nil {
				return nil, fmt.Errorf("allocate fused MatMul destination: %w", err)
			}
		}

		if err = tensor.GemmInto(left, right, nil, out, cfg); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	if right.Rank() == 2 {
		leftShape := left.Shape()
		kDim := leftShape[len(leftShape)-1]
		outerRows := left.Len() / kDim
		nDim := outShape[len(outShape)-1]

		var (
			flatLeft *tensor.Tensor
			flatOut  *tensor.Tensor
		)

		if flatLeft, err = tensor.New(Float32, []int64{outerRows, kDim}); err != nil {
			return nil, fmt.Errorf("allocate flattened MatMul input: %w", err)
		}

		if err = tensor.ReshapeInto(left, flatLeft); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if flatOut, err = tensor.New(Float32, []int64{outerRows, nDim}); err != nil {
			return nil, fmt.Errorf("allocate flattened MatMul output: %w", err)
		}

		if err = tensor.GemmInto(flatLeft, right, nil, flatOut, cfg); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		out = destination
		if out == nil {
			if out, err = tensor.New(Float32, outShape); err != nil {
				return nil, fmt.Errorf("allocate fused MatMul destination: %w", err)
			}
		}

		if err = tensor.ReshapeInto(flatOut, out); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	leftShape, rightShape := left.Shape(), right.Shape()
	leftRank, rightRank := len(leftShape), len(rightShape)
	mDim, kDim := leftShape[leftRank-2], leftShape[leftRank-1]
	nDim := rightShape[rightRank-2]
	outBatch := outShape[:len(outShape)-2]
	batchRank := len(outBatch)
	batchCount := int64(1)
	for _, dim := range outBatch {
		batchCount *= dim
	}

	var (
		leftVals  []float32
		rightVals []float32
		cSlice    *tensor.Tensor
	)

	if leftVals, err = left.Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if rightVals, err = right.Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if cSlice, err = tensor.New(Float32, []int64{mDim, nDim}); err != nil {
		return nil, fmt.Errorf("allocate batched MatMul slice: %w", err)
	}

	aMatElems := int(mDim * kDim)
	bMatElems := int(nDim * kDim)
	cMatElems := int(mDim * nDim)
	outVals := make([]float32, int(batchCount)*cMatElems)
	leftStrides := broadcastStrides(leftShape[:leftRank-2], batchRank)
	rightStrides := broadcastStrides(rightShape[:rightRank-2], batchRank)
	coords := make([]int64, batchRank)

	var (
		leftBatchIdx  int
		rightBatchIdx int
		aSlice        *tensor.Tensor
		bSlice        *tensor.Tensor
		cVals         []float32
	)

	for batchIdx := 0; batchIdx < int(batchCount); batchIdx++ {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		aOff := leftBatchIdx * aMatElems
		bOff := rightBatchIdx * bMatElems
		if aSlice, err = tensor.FromFloat32([]int64{mDim, kDim}, leftVals[aOff:aOff+aMatElems]); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if bSlice, err = tensor.FromFloat32([]int64{nDim, kDim}, rightVals[bOff:bOff+bMatElems]); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = tensor.GemmInto(aSlice, bSlice, nil, cSlice, cfg); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if cVals, err = cSlice.Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		copy(outVals[batchIdx*cMatElems:(batchIdx+1)*cMatElems], cVals)
		for axis := batchRank - 1; axis >= 0; axis-- {
			coords[axis]++
			leftBatchIdx += leftStrides[axis]
			rightBatchIdx += rightStrides[axis]
			if coords[axis] < outBatch[axis] {
				break
			}

			leftBatchIdx -= int(outBatch[axis]) * leftStrides[axis]
			rightBatchIdx -= int(outBatch[axis]) * rightStrides[axis]
			coords[axis] = 0
		}
	}

	if out, err = tensor.FromFloat32(outShape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

// runPreservingRelu retains the legacy private destination on NaNs and
// cancellation without snapshotting finite inputs. Scratch charging is unchanged.
func (c *numericalCall) runPreservingRelu(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	var (
		hasNaN     bool
		restoreErr error
	)

	if hasNaN, err = tensor.ReLUPreservingNaNInto(ctx, c.inputs[0], destination); err != nil {
		if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		// Cancellation previously followed a complete legacy kernel. Restore
		// that state even when the context-aware traversal stopped early.
		if restoreErr = tensor.ReLUInto(c.inputs[0], destination); restoreErr != nil {
			return nil, fmt.Errorf("%w: restore ReLU destination: %w", ErrInvalidModel, restoreErr)
		}

		return nil, err
	}

	if !hasNaN {
		return destination, nil
	}

	// NaNs still return independent storage and leave the supplied destination
	// with the legacy NaN-to-zero result, including if cloning fails.
	out, err = destination.Clone()
	if restoreErr = tensor.ReLUInto(c.inputs[0], destination); restoreErr != nil {
		return nil, fmt.Errorf("%w: restore ReLU destination: %w", ErrInvalidModel, restoreErr)
	}

	return out, err
}

const (
	geluSqrt2OverPi = 0.7978845608028654 // sqrt(2 / pi)
	geluTanhCoeff   = 0.044715
)

func (c *numericalCall) runGelu(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var values []float32
	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	useTanh := c.step.Approximate == "tanh"
	parallelUnaryFloat32(len(values), func(start, end int) {
		for index := start; index < end; index++ {
			x := float64(values[index])
			if math.IsNaN(x) {
				continue
			}

			if math.IsInf(x, -1) {
				values[index] = 0
				continue
			}

			if math.IsInf(x, 1) {
				values[index] = float32(math.Inf(1))
				continue
			}

			if useTanh {
				inner := geluSqrt2OverPi * (x + geluTanhCoeff*x*x*x)
				values[index] = float32(0.5 * x * (1.0 + math.Tanh(inner)))
			} else {
				values[index] = float32(0.5 * x * (1.0 + math.Erf(x/math.Sqrt2)))
			}
		}
	})

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runSilu(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var values []float32
	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	parallelUnaryFloat32(len(values), func(start, end int) {
		for index := start; index < end; index++ {
			x := float64(values[index])
			values[index] = float32(x / (1.0 + math.Exp(-x)))
		}
	})

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

const parallelUnaryMinElems = 16384
const parallelUnaryChunkElems = 8192

func parallelUnaryFloat32(n int, fn func(start, end int)) {
	if n < parallelUnaryMinElems {
		fn(0, n)
		return
	}

	workers := min(runtime.GOMAXPROCS(0), n/parallelUnaryChunkElems)
	if workers <= 1 {
		fn(0, n)
		return
	}

	var (
		chunk = (n + workers - 1) / workers
		wg    sync.WaitGroup
	)
	for w := 1; w < workers; w++ {
		start := w * chunk
		if start >= n {
			break
		}
		end := min(start+chunk, n)
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}
	fn(0, min(chunk, n))
	wg.Wait()
}

func (c *numericalCall) runClip(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var (
		values []float32
		minVal float32
		maxVal float32
		hasMin bool
		hasMax bool
	)

	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if len(c.inputs) > 1 && c.inputs[1] != nil {
		var minVals []float32
		if minVals, err = c.inputs[1].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		minVal = minVals[0]
		hasMin = true
	}

	if len(c.inputs) > 2 && c.inputs[2] != nil {
		var maxVals []float32
		if maxVals, err = c.inputs[2].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		maxVal = maxVals[0]
		hasMax = true
	}

	minNaN := hasMin && math.IsNaN(float64(minVal))
	maxNaN := hasMax && math.IsNaN(float64(maxVal))
	for index, value := range values {
		if math.IsNaN(float64(value)) {
			continue
		}

		if hasMin {
			if minNaN {
				value = minVal
			} else if value < minVal {
				value = minVal
			}
		}

		if hasMax {
			if maxNaN {
				value = maxVal
			} else if value > maxVal {
				value = maxVal
			}
		}

		values[index] = value
	}

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runLeakyRelu(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var values []float32
	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	alpha := c.step.Alpha
	for index, value := range values {
		if math.IsNaN(float64(value)) {
			continue
		}

		if value < 0 {
			values[index] = alpha * value
		}
	}

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runErf(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var values []float32
	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	for index, value := range values {
		values[index] = float32(math.Erf(float64(value)))
	}

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runSqrt(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var values []float32
	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	for index, value := range values {
		values[index] = float32(math.Sqrt(float64(value)))
	}

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runPow(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var (
		leftVals  []float32
		rightVals []float32
	)

	if leftVals, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if rightVals, err = c.inputs[1].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	outLen := int(c.bytes / 4)
	outVals := make([]float32, outLen)
	leftShape, rightShape := c.inputs[0].Shape(), c.inputs[1].Shape()

	switch {
	case slices.Equal(leftShape, rightShape):
		for index := 0; index < outLen; index++ {
			outVals[index] = float32(math.Pow(float64(leftVals[index]), float64(rightVals[index])))
		}
	case len(rightVals) == 1:
		exp := float64(rightVals[0])
		for index := 0; index < outLen; index++ {
			outVals[index] = float32(math.Pow(float64(leftVals[index]), exp))
		}
	case len(leftVals) == 1:
		base := float64(leftVals[0])
		for index := 0; index < outLen; index++ {
			outVals[index] = float32(math.Pow(base, float64(rightVals[index])))
		}
	default:
		rank := len(c.shape)
		leftStrides := broadcastStrides(leftShape, rank)
		rightStrides := broadcastStrides(rightShape, rank)
		coords := make([]int64, rank)
		var (
			leftIdx  int
			rightIdx int
		)

		for index := 0; index < outLen; index++ {
			outVals[index] = float32(math.Pow(float64(leftVals[leftIdx]), float64(rightVals[rightIdx])))
			for axis := rank - 1; axis >= 0; axis-- {
				coords[axis]++
				leftIdx += leftStrides[axis]
				rightIdx += rightStrides[axis]
				if coords[axis] < c.shape[axis] {
					break
				}

				leftIdx -= int(c.shape[axis]) * leftStrides[axis]
				rightIdx -= int(c.shape[axis]) * rightStrides[axis]
				coords[axis] = 0
			}
		}
	}

	if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runReduce(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		out = destination
		if out == nil {
			if out, err = tensor.New(c.dataType, c.shape); err != nil {
				return nil, fmt.Errorf("allocate %s destination: %w", c.step.Operator, err)
			}
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	inShape := c.inputs[0].Shape()
	reduceCount := int64(1)
	for axis, size := range inShape {
		if c.reducedAxes[axis] {
			reduceCount *= size
		}
	}

	if c.dataType == Int64 {
		return c.runReduceInt64(ctx, inShape, reduceCount)
	}

	return c.runReduceFloat32(ctx, inShape, reduceCount)
}

func (c *numericalCall) runReduceFloat32(ctx context.Context, inShape []int64, reduceCount int64) (out *tensor.Tensor, err error) {
	outLen := int(c.bytes / 4)
	if reduceCount == 0 {
		outVals := make([]float32, outLen)
		var fill float32
		switch c.step.Operator {
		case "ReduceMean":
			fill = float32(math.NaN())
		case "ReduceSum":
			fill = 0
		case "ReduceMax":
			fill = float32(math.Inf(-1))
		case "ReduceMin":
			fill = float32(math.Inf(1))
		}

		for index := range outVals {
			outVals[index] = fill
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	var inVals []float32
	if inVals, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if reduceCount == 1 && len(inVals) == outLen {
		if out, err = tensor.FromFloat32(c.shape, inVals); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	outVals := make([]float32, outLen)
	trailing := isTrailingReduction(c.reducedAxes)
	if c.step.Operator == "ReduceMean" || c.step.Operator == "ReduceSum" {
		divisor := float64(reduceCount)
		if trailing {
			count := int(reduceCount)
			for outIdx := 0; outIdx < outLen; outIdx++ {
				if outIdx&1023 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, err
					}
				}

				base := outIdx * count
				var sum float64
				for k := 0; k < count; k++ {
					sum += float64(inVals[base+k])
				}

				if c.step.Operator == "ReduceMean" {
					outVals[outIdx] = float32(sum / divisor)
				} else {
					outVals[outIdx] = float32(sum)
				}
			}
		} else {
			accum := make([]float64, outLen)
			if err = walkReductionIndices(ctx, inShape, c.reducedAxes, len(inVals), func(inIdx, outIdx int) {
				accum[outIdx] += float64(inVals[inIdx])
			}); err != nil {
				return nil, err
			}

			for index := 0; index < outLen; index++ {
				if c.step.Operator == "ReduceMean" {
					outVals[index] = float32(accum[index] / divisor)
				} else {
					outVals[index] = float32(accum[index])
				}
			}
		}
	} else {
		isMax := c.step.Operator == "ReduceMax"
		if trailing {
			count := int(reduceCount)
			for outIdx := 0; outIdx < outLen; outIdx++ {
				if outIdx&1023 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, err
					}
				}

				base := outIdx * count
				acc := float64(inVals[base])
				for k := 1; k < count; k++ {
					v := float64(inVals[base+k])
					if isMax {
						acc = math.Max(acc, v)
					} else {
						acc = math.Min(acc, v)
					}
				}

				outVals[outIdx] = float32(acc)
			}
		} else {
			seen := make([]bool, outLen)
			if err = walkReductionIndices(ctx, inShape, c.reducedAxes, len(inVals), func(inIdx, outIdx int) {
				v := inVals[inIdx]
				if !seen[outIdx] {
					seen[outIdx] = true
					outVals[outIdx] = v
					return
				}

				if isMax {
					outVals[outIdx] = float32(math.Max(float64(outVals[outIdx]), float64(v)))
				} else {
					outVals[outIdx] = float32(math.Min(float64(outVals[outIdx]), float64(v)))
				}
			}); err != nil {
				return nil, err
			}
		}
	}

	if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runReduceInt64(ctx context.Context, inShape []int64, reduceCount int64) (out *tensor.Tensor, err error) {
	outLen := int(c.bytes / 8)
	if reduceCount == 0 {
		outVals := make([]int64, outLen)
		var fill int64
		switch c.step.Operator {
		case "ReduceSum":
			fill = 0
		case "ReduceMax":
			fill = math.MinInt64
		case "ReduceMin":
			fill = math.MaxInt64
		}

		for index := range outVals {
			outVals[index] = fill
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	var inVals []int64
	if inVals, err = c.inputs[0].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if reduceCount == 1 && len(inVals) == outLen {
		if out, err = tensor.FromInt64(c.shape, inVals); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	outVals := make([]int64, outLen)
	trailing := isTrailingReduction(c.reducedAxes)
	switch c.step.Operator {
	case "ReduceSum":
		if trailing {
			count := int(reduceCount)
			for outIdx := 0; outIdx < outLen; outIdx++ {
				if outIdx&1023 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, err
					}
				}

				base := outIdx * count
				var sum int64
				for k := 0; k < count; k++ {
					sum += inVals[base+k]
				}

				outVals[outIdx] = sum
			}
		} else {
			if err = walkReductionIndices(ctx, inShape, c.reducedAxes, len(inVals), func(inIdx, outIdx int) {
				outVals[outIdx] += inVals[inIdx]
			}); err != nil {
				return nil, err
			}
		}
	default:
		isMax := c.step.Operator == "ReduceMax"
		if trailing {
			count := int(reduceCount)
			for outIdx := 0; outIdx < outLen; outIdx++ {
				if outIdx&1023 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, err
					}
				}

				base := outIdx * count
				best := inVals[base]
				for k := 1; k < count; k++ {
					v := inVals[base+k]
					if (isMax && v > best) || (!isMax && v < best) {
						best = v
					}
				}

				outVals[outIdx] = best
			}
		} else {
			seen := make([]bool, outLen)
			if err = walkReductionIndices(ctx, inShape, c.reducedAxes, len(inVals), func(inIdx, outIdx int) {
				v := inVals[inIdx]
				if !seen[outIdx] {
					seen[outIdx] = true
					outVals[outIdx] = v
					return
				}

				if (isMax && v > outVals[outIdx]) || (!isMax && v < outVals[outIdx]) {
					outVals[outIdx] = v
				}
			}); err != nil {
				return nil, err
			}
		}
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func walkReductionIndices(ctx context.Context, inShape []int64, reducedAxes []bool, inLen int, visit func(inIdx, outIdx int)) (err error) {
	rank := len(inShape)
	outStrides := make([]int, rank)
	stride := 1
	for axis := rank - 1; axis >= 0; axis-- {
		if !reducedAxes[axis] {
			outStrides[axis] = stride
			stride *= int(inShape[axis])
		}
	}

	coords := make([]int64, rank)
	outIdx := 0
	for inIdx := 0; inIdx < inLen; inIdx++ {
		if inIdx&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return err
			}
		}

		visit(inIdx, outIdx)
		for axis := rank - 1; axis >= 0; axis-- {
			coords[axis]++
			outIdx += outStrides[axis]
			if coords[axis] < inShape[axis] {
				break
			}

			outIdx -= int(inShape[axis]) * outStrides[axis]
			coords[axis] = 0
		}
	}

	return ctx.Err()
}

func (c *numericalCall) runUnaryFloat32(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	var values []float32
	if values, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	switch c.step.Operator {
	case "Neg":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = -v
		}
	case "Reciprocal":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(1) / v
		}
	case "Abs":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(math.Abs(float64(v)))
		}
	case "Exp":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(math.Exp(float64(v)))
		}
	case "Log":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(math.Log(float64(v)))
		}
	case "Floor":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(math.Floor(float64(v)))
		}
	case "Sin":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(math.Sin(float64(v)))
		}
	case "Cos":
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = float32(math.Cos(float64(v)))
		}
	case "HardSigmoid":
		alpha, beta := c.step.Alpha, c.step.Beta
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = hardSigmoidFloat32(v, alpha, beta)
		}
	case "HardSwish":
		const alpha = float32(1.0 / 6.0)
		const beta = float32(0.5)
		for index, v := range values {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			values[index] = v * hardSigmoidFloat32(v, alpha, beta)
		}
	}

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func hardSigmoidFloat32(x, alpha, beta float32) (out float32) {
	y := alpha*x + beta
	if math.IsNaN(float64(y)) {
		return y
	}

	if y <= 0 {
		return 0
	}

	if y >= 1 {
		return 1
	}

	return y
}

func applyIntUnarySlice[T int64 | int32](ctx context.Context, operator string, values []T) (err error) {
	isNeg := operator == "Neg"
	for index, v := range values {
		if index&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return err
			}
		}

		if isNeg {
			values[index] = -v
		} else if v < 0 {
			values[index] = -v
		}
	}

	return ctx.Err()
}

func (c *numericalCall) runInt32Unary(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if extOut.int32s, err = newZeroScalarTensor[int32](Int32, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate numerical destination: %w", err)
		}

		return nil, extOut, ctx.Err()
	}

	values := c.extInputs[0].int32s.valuesCopy()
	if err = applyIntUnarySlice(ctx, c.step.Operator, values); err != nil {
		return nil, extOut, err
	}

	extOut.int32s = newOwnedScalarTensor(Int32, c.shape, values)
	return nil, extOut, ctx.Err()
}

func (c *numericalCall) runInt64Unary(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		out = destination
		if out == nil {
			if out, err = tensor.New(Int64, c.shape); err != nil {
				return nil, fmt.Errorf("allocate numerical destination: %w", err)
			}
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	var values []int64
	if values, err = c.inputs[0].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = applyIntUnarySlice(ctx, c.step.Operator, values); err != nil {
		return nil, err
	}

	if out, err = tensor.FromInt64(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func (c *numericalCall) runInt32MinMax(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if extOut.int32s, err = newZeroScalarTensor[int32](Int32, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate %s destination: %w", c.step.Operator, err)
		}

		return nil, extOut, ctx.Err()
	}

	outLen := int(c.bytes / 4)
	isMax := c.step.Operator == "Max"
	var outVals []int32
	if outVals, err = broadcastCopy(ctx, c.extInputs[0].int32s.values, c.extInputs[0].int32s.shape, c.shape, outLen); err != nil {
		return nil, extOut, err
	}

	for slot := 1; slot < len(c.extInputs); slot++ {
		if err = foldBroadcast(ctx, outVals, c.extInputs[slot].int32s.values, c.extInputs[slot].int32s.shape, c.shape, outLen, func(a, b int32) int32 {
			if (isMax && b > a) || (!isMax && b < a) {
				return b
			}

			return a
		}); err != nil {
			return nil, extOut, err
		}
	}

	extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
	return nil, extOut, ctx.Err()
}

func (c *numericalCall) runVariadicMinMax(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		out = destination
		if out == nil {
			if out, err = tensor.New(c.dataType, c.shape); err != nil {
				return nil, fmt.Errorf("allocate %s destination: %w", c.step.Operator, err)
			}
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	isMax := c.step.Operator == "Max"
	if c.dataType == Int64 {
		outLen := int(c.bytes / 8)
		var outVals []int64
		var vals0 []int64
		if vals0, err = c.inputs[0].Int64Values(); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if outVals, err = broadcastCopy(ctx, vals0, c.inputs[0].Shape(), c.shape, outLen); err != nil {
			return nil, err
		}

		for slot := 1; slot < len(c.inputs); slot++ {
			var nextVals []int64
			if nextVals, err = c.inputs[slot].Int64Values(); err != nil {
				return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
			}

			if err = foldBroadcast(ctx, outVals, nextVals, c.inputs[slot].Shape(), c.shape, outLen, func(a, b int64) int64 {
				if (isMax && b > a) || (!isMax && b < a) {
					return b
				}

				return a
			}); err != nil {
				return nil, err
			}
		}

		if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		return out, ctx.Err()
	}

	outLen := int(c.bytes / 4)
	var outVals []float32
	var vals0 []float32
	if vals0, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if outVals, err = broadcastCopy(ctx, vals0, c.inputs[0].Shape(), c.shape, outLen); err != nil {
		return nil, err
	}

	for slot := 1; slot < len(c.inputs); slot++ {
		var nextVals []float32
		if nextVals, err = c.inputs[slot].Float32Values(); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		if err = foldBroadcast(ctx, outVals, nextVals, c.inputs[slot].Shape(), c.shape, outLen, func(a, b float32) float32 {
			if isMax {
				return float32(math.Max(float64(a), float64(b)))
			}

			return float32(math.Min(float64(a), float64(b)))
		}); err != nil {
			return nil, err
		}
	}

	if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	return out, ctx.Err()
}

func broadcastCopy[T float32 | int64 | int32](ctx context.Context, inVals []T, inShape, outShape []int64, outLen int) (outVals []T, err error) {
	if slices.Equal(inShape, outShape) {
		outVals = make([]T, outLen)
		copy(outVals, inVals)
		return outVals, ctx.Err()
	}

	outVals = make([]T, outLen)
	if len(inVals) == 1 {
		v := inVals[0]
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = v
		}

		return outVals, ctx.Err()
	}

	rank := len(outShape)
	strides := broadcastStrides(inShape, rank)
	coords := make([]int64, rank)
	inIdx := 0
	for index := 0; index < outLen; index++ {
		if index&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		outVals[index] = inVals[inIdx]
		for axis := rank - 1; axis >= 0; axis-- {
			coords[axis]++
			inIdx += strides[axis]
			if coords[axis] < outShape[axis] {
				break
			}

			inIdx -= int(outShape[axis]) * strides[axis]
			coords[axis] = 0
		}
	}

	return outVals, ctx.Err()
}

func foldBroadcast[T float32 | int64 | int32](
	ctx context.Context,
	accVals []T,
	inVals []T,
	inShape []int64,
	outShape []int64,
	outLen int,
	fn func(T, T) T,
) (err error) {
	switch {
	case slices.Equal(inShape, outShape):
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return err
				}
			}

			accVals[index] = fn(accVals[index], inVals[index])
		}
	case len(inVals) == 1:
		v := inVals[0]
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return err
				}
			}

			accVals[index] = fn(accVals[index], v)
		}
	default:
		rank := len(outShape)
		strides := broadcastStrides(inShape, rank)
		coords := make([]int64, rank)
		inIdx := 0
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return err
				}
			}

			accVals[index] = fn(accVals[index], inVals[inIdx])
			for axis := rank - 1; axis >= 0; axis-- {
				coords[axis]++
				inIdx += strides[axis]
				if coords[axis] < outShape[axis] {
					break
				}

				inIdx -= int(outShape[axis]) * strides[axis]
				coords[axis] = 0
			}
		}
	}

	return ctx.Err()
}

func (c *numericalCall) planRange(limits Limits) (err error) {
	if len(c.inputs) != 3 {
		return fmt.Errorf("%w: Range requires three inputs", ErrInvalidModel)
	}

	for slot, input := range c.inputs {
		if input == nil || input.Rank() != 0 {
			return fmt.Errorf("%w: Range input %d must be rank-0 scalar", ErrInvalidModel, slot)
		}
	}

	if c.dataType == Float32 {
		var (
			sVals []float32
			lVals []float32
			dVals []float32
		)

		if sVals, err = c.inputs[0].Float32Values(); err != nil {
			return fmt.Errorf("%w: read Range start: %w", ErrInvalidModel, err)
		}

		if lVals, err = c.inputs[1].Float32Values(); err != nil {
			return fmt.Errorf("%w: read Range limit: %w", ErrInvalidModel, err)
		}

		if dVals, err = c.inputs[2].Float32Values(); err != nil {
			return fmt.Errorf("%w: read Range delta: %w", ErrInvalidModel, err)
		}

		c.rangeStartF, c.rangeDeltaF = sVals[0], dVals[0]
		if c.rangeCount, err = operators.ResolveRangeFloat32(c.rangeStartF, lVals[0], c.rangeDeltaF, limits.MaxDimension); err != nil {
			return err
		}
	} else {
		var (
			sVals []int64
			lVals []int64
			dVals []int64
		)

		if sVals, err = c.inputs[0].Int64Values(); err != nil {
			return fmt.Errorf("%w: read Range start: %w", ErrInvalidModel, err)
		}

		if lVals, err = c.inputs[1].Int64Values(); err != nil {
			return fmt.Errorf("%w: read Range limit: %w", ErrInvalidModel, err)
		}

		if dVals, err = c.inputs[2].Int64Values(); err != nil {
			return fmt.Errorf("%w: read Range delta: %w", ErrInvalidModel, err)
		}

		c.rangeStartI, c.rangeDeltaI = sVals[0], dVals[0]
		if c.rangeCount, err = operators.ResolveRangeInt64(c.rangeStartI, lVals[0], c.rangeDeltaI, limits.MaxDimension); err != nil {
			return err
		}
	}

	c.shape = []int64{c.rangeCount}
	return nil
}

func (c *numericalCall) runRange(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		out = destination
		if out == nil {
			if out, err = tensor.New(c.dataType, c.shape); err != nil {
				return nil, fmt.Errorf("allocate Range destination: %w", err)
			}
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	count := int(c.rangeCount)
	if c.dataType == Float32 {
		outVals := make([]float32, count)
		start := float64(c.rangeStartF)
		delta := float64(c.rangeDeltaF)
		for index := 0; index < count; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			outVals[index] = float32(start + float64(index)*delta)
		}

		if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
			return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
		}

		return out, ctx.Err()
	}

	outVals := make([]int64, count)
	start := c.rangeStartI
	delta := c.rangeDeltaI
	for index := 0; index < count; index++ {
		if index&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		outVals[index] = start + int64(index)*delta
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	return out, ctx.Err()
}

func (c *numericalCall) runInt32Binary(ctx context.Context) (out *tensor.Tensor, extOut extValue, err error) {
	if c.bytes == 0 {
		if extOut.int32s, err = newZeroScalarTensor[int32](Int32, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate numerical destination: %w", err)
		}

		return nil, extOut, ctx.Err()
	}

	outVals, err := runIntBinarySlice(ctx, c.step.Operator, c.extInputs[0].int32s.values, c.extInputs[1].int32s.values, c.extInputs[0].int32s.shape, c.extInputs[1].int32s.shape, c.shape, int(c.bytes/4))
	if err != nil {
		return nil, extOut, err
	}

	extOut.int32s = newOwnedScalarTensor(Int32, c.shape, outVals)
	return nil, extOut, ctx.Err()
}

func (c *numericalCall) runInt64Binary(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		out = destination
		if out == nil {
			if out, err = tensor.New(Int64, c.shape); err != nil {
				return nil, fmt.Errorf("allocate numerical destination: %w", err)
			}
		}

		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return out, nil
	}

	var (
		leftVals  []int64
		rightVals []int64
	)

	if leftVals, err = c.inputs[0].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if rightVals, err = c.inputs[1].Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	outVals, err := runIntBinarySlice(ctx, c.step.Operator, leftVals, rightVals, c.inputs[0].Shape(), c.inputs[1].Shape(), c.shape, int(c.bytes/8))
	if err != nil {
		return nil, err
	}

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func runIntBinarySlice[T int64 | int32](
	ctx context.Context,
	operator string,
	leftVals []T,
	rightVals []T,
	leftShape []int64,
	rightShape []int64,
	outShape []int64,
	outLen int,
) (outVals []T, err error) {
	outVals = make([]T, outLen)
	switch {
	case slices.Equal(leftShape, rightShape):
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if outVals[index], err = applyIntBinary(operator, leftVals[index], rightVals[index]); err != nil {
				return nil, err
			}
		}
	case len(rightVals) == 1:
		right := rightVals[0]
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if outVals[index], err = applyIntBinary(operator, leftVals[index], right); err != nil {
				return nil, err
			}
		}
	case len(leftVals) == 1:
		left := leftVals[0]
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if outVals[index], err = applyIntBinary(operator, left, rightVals[index]); err != nil {
				return nil, err
			}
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

			if outVals[index], err = applyIntBinary(operator, leftVals[leftIdx], rightVals[rightIdx]); err != nil {
				return nil, err
			}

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

func applyIntBinary[T int64 | int32](operator string, left, right T) (result T, err error) {
	switch operator {
	case "Add":
		return left + right, nil
	case "Sub":
		return left - right, nil
	case "Mul":
		return left * right, nil
	case "Div":
		if right == 0 {
			return 0, fmt.Errorf("%w: integer division by zero", ErrInvalidModel)
		}

		if left < 0 && left == -left && right == -1 {
			return 0, fmt.Errorf("%w: integer division overflow", ErrInvalidModel)
		}

		return left / right, nil
	default:
		return 0, fmt.Errorf("%w: unsupported integer operator %q", ErrUnsupported, operator)
	}
}

func broadcastStrides(shape []int64, outRank int) (strides []int) {
	strides = make([]int, outRank)
	if len(shape) == 0 {
		return strides
	}

	stride := 1
	offset := outRank - len(shape)
	for axis := len(shape) - 1; axis >= 0; axis-- {
		if shape[axis] > 1 {
			strides[offset+axis] = stride
		}

		stride *= int(shape[axis])
	}

	return strides
}

func isTrailingReduction(reduced []bool) (trailing bool) {
	seenReduced := false
	for _, isReduced := range reduced {
		if isReduced {
			seenReduced = true
		} else if seenReduced {
			return false
		}
	}

	return seenReduced
}

func checkedScratch(bytes, count int64) (total int64, err error) {
	if bytes < 0 || count < 0 || count != 0 && bytes > math.MaxInt64/count {
		return 0, fmt.Errorf("%w: numerical workspace overflow", ErrLimit)
	}

	return bytes * count, nil
}

func sumScratch(parts ...int64) (total int64, err error) {
	for _, bytes := range parts {
		if bytes < 0 || bytes > math.MaxInt64-total {
			return 0, fmt.Errorf("%w: numerical workspace overflow", ErrLimit)
		}

		total += bytes
	}
	return total, nil
}
