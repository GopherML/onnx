package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newNumericalCall(step operators.Step, inputs []*tensor.Tensor, limits Limits) (out *numericalCall, err error) {
	var c numericalCall
	c.step, c.inputs = step, inputs
	isInt64BinaryOp := step.Operator == "Add" || step.Operator == "Sub" || step.Operator == "Mul" || step.Operator == "Div"
	for slot, input := range inputs {
		if input == nil {
			continue
		}

		if step.Operator == "ReduceMean" && slot == 1 {
			if input.DataType() != Int64 {
				return nil, fmt.Errorf("%w: ReduceMean axes input must be int64", ErrInvalidModel)
			}

			continue
		}

		dt := input.DataType()
		if isInt64BinaryOp {
			if dt != Float32 && dt != Int64 {
				return nil, fmt.Errorf("%w: %s input must be float32 or int64", ErrInvalidModel, step.Operator)
			}

			continue
		}

		if dt != Float32 {
			return nil, fmt.Errorf("%w: numerical input must be float32", ErrInvalidModel)
		}
	}

	c.dataType = inputs[0].DataType()
	if isInt64BinaryOp && len(inputs) > 1 && inputs[1] != nil && inputs[1].DataType() != c.dataType {
		return nil, fmt.Errorf("%w: %s input types differ (%v vs %v)", ErrInvalidModel, step.Operator, c.dataType, inputs[1].DataType())
	}

	var (
		right    []int64
		bias     []int64
		axes     []int64
		hasRight bool
		hasBias  bool
	)

	left := inputs[0].Shape()
	if len(inputs) > 1 && inputs[1] != nil {
		right = inputs[1].Shape()
		hasRight = true
	}

	if len(inputs) > 2 && inputs[2] != nil {
		bias = inputs[2].Shape()
		hasBias = true
	}

	if step.Operator == "ReduceMean" {
		if step.SchemaVersion == 18 && hasRight {
			if inputs[1].Rank() != 1 {
				return nil, fmt.Errorf("%w: ReduceMean axes input must be rank 1", ErrInvalidModel)
			}

			if axes, err = inputs[1].Int64Values(); err != nil {
				return nil, fmt.Errorf("%w: read ReduceMean axes: %w", ErrInvalidModel, err)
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
	dataType       DataType
	preparedWeight *tensor.PreparedRightTranspose
	reducedAxes    []bool
	softmaxAxis    int
	shape          []int64
	bytes          int64
	workspace      int64
}

func (c *numericalCall) plan(left, right, bias []int64, hasRight, hasBias bool, axes []int64, limits Limits) (err error) {
	switch c.step.Operator {
	case "Add", "Sub", "Mul", "Div":
		if c.dataType == Int64 {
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
	case "Relu", "Sigmoid", "Tanh", "Gelu", "LeakyRelu", "Erf", "Sqrt":
		c.shape = left
	case "Clip":
		if hasRight && len(right) != 0 {
			return fmt.Errorf("%w: Clip min input must be scalar", ErrInvalidModel)
		}

		if hasBias && len(bias) != 0 {
			return fmt.Errorf("%w: Clip max input must be scalar", ErrInvalidModel)
		}

		c.shape = left
	case "ReduceMean":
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
	case "Gelu", "Clip", "LeakyRelu", "Erf", "Sqrt":
		return c.bytes, nil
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
	case "ReduceMean":
		var leftBytes int64
		if _, leftBytes, err = tensor.ValidateShape(left, Float32); err != nil {
			return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
		}

		return sumScratch(leftBytes, c.bytes)
	case "Add", "Sub", "Mul", "Div":
		if c.dataType == Int64 {
			var (
				leftBytes  int64
				rightBytes int64
			)

			if _, leftBytes, err = tensor.ValidateShape(left, Int64); err != nil {
				return 0, fmt.Errorf("%w: numerical workspace: %w", ErrLimit, err)
			}

			if _, rightBytes, err = tensor.ValidateShape(right, Int64); err != nil {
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
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if c.dataType == Int64 {
		return c.runInt64Binary(ctx, destination)
	}

	out = destination
	if out == nil {
		if out, err = tensor.New(Float32, c.shape); err != nil {
			return nil, fmt.Errorf("allocate numerical destination: %w", err)
		}
	}

	if c.step.Operator == "Relu" && c.bytes != 0 {
		return c.runPreservingRelu(ctx, out)
	}

	switch c.step.Operator {
	case "Gelu":
		return c.runGelu(ctx, out)
	case "Clip":
		return c.runClip(ctx, out)
	case "LeakyRelu":
		return c.runLeakyRelu(ctx, out)
	case "Erf":
		return c.runErf(ctx, out)
	case "Sqrt":
		return c.runSqrt(ctx, out)
	case "Pow":
		return c.runPow(ctx, out)
	case "ReduceMean":
		return c.runReduceMean(ctx, out)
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
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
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
	for index, value := range values {
		x := float64(value)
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

	if out, err = tensor.FromFloat32(c.shape, values); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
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

func (c *numericalCall) runReduceMean(ctx context.Context, destination *tensor.Tensor) (out *tensor.Tensor, err error) {
	if c.bytes == 0 {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		return destination, nil
	}

	outLen := int(c.bytes / 4)
	inShape := c.inputs[0].Shape()
	reduceCount := int64(1)
	for axis, size := range inShape {
		if c.reducedAxes[axis] {
			reduceCount *= size
		}
	}

	if reduceCount == 0 {
		outVals := make([]float32, outLen)
		nanVal := float32(math.NaN())
		for index := range outVals {
			outVals[index] = nanVal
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
	divisor := float64(reduceCount)
	if isTrailingReduction(c.reducedAxes) {
		count := int(reduceCount)
		for outIdx := 0; outIdx < outLen; outIdx++ {
			base := outIdx * count
			var sum float64
			for k := 0; k < count; k++ {
				sum += float64(inVals[base+k])
			}
			outVals[outIdx] = float32(sum / divisor)
		}
	} else {
		rank := len(inShape)
		outStrides := make([]int, rank)
		stride := 1
		for axis := rank - 1; axis >= 0; axis-- {
			if !c.reducedAxes[axis] {
				outStrides[axis] = stride
				stride *= int(inShape[axis])
			}
		}

		accum := make([]float64, outLen)
		coords := make([]int64, rank)
		outIdx := 0
		for inIdx := 0; inIdx < len(inVals); inIdx++ {
			accum[outIdx] += float64(inVals[inIdx])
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

		for index := 0; index < outLen; index++ {
			outVals[index] = float32(accum[index] / divisor)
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

	outLen := int(c.bytes / 8)
	outVals := make([]int64, outLen)
	leftShape, rightShape := c.inputs[0].Shape(), c.inputs[1].Shape()

	switch {
	case slices.Equal(leftShape, rightShape):
		for index := 0; index < outLen; index++ {
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if outVals[index], err = applyInt64Binary(c.step.Operator, leftVals[index], rightVals[index]); err != nil {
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

			if outVals[index], err = applyInt64Binary(c.step.Operator, leftVals[index], right); err != nil {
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

			if outVals[index], err = applyInt64Binary(c.step.Operator, left, rightVals[index]); err != nil {
				return nil, err
			}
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
			if index&65535 == 0 {
				if err = ctx.Err(); err != nil {
					return nil, err
				}
			}

			if outVals[index], err = applyInt64Binary(c.step.Operator, leftVals[leftIdx], rightVals[rightIdx]); err != nil {
				return nil, err
			}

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

	if out, err = tensor.FromInt64(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
}

func applyInt64Binary(operator string, left, right int64) (result int64, err error) {
	switch operator {
	case "Add":
		return left + right, nil
	case "Sub":
		return left - right, nil
	case "Mul":
		return left * right, nil
	case "Div":
		if right == 0 {
			return 0, fmt.Errorf("%w: int64 division by zero", ErrInvalidModel)
		}

		if left == math.MinInt64 && right == -1 {
			return 0, fmt.Errorf("%w: int64 division overflow", ErrInvalidModel)
		}

		return left / right, nil
	default:
		return 0, fmt.Errorf("%w: unsupported int64 operator %q", ErrUnsupported, operator)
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
