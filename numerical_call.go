package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/itsmontoya/neuralnetwork/tensor"
	"github.com/itsmontoya/onnx/internal/operators"
)

func newNumericalCall(step operators.Step, inputs []*tensor.Tensor, limits Limits) (out *numericalCall, err error) {
	var c numericalCall
	c.step, c.inputs = step, inputs
	for _, input := range inputs {
		if input != nil && input.DataType() != Float32 {
			return nil, fmt.Errorf("%w: numerical input must be float32", ErrInvalidModel)
		}
	}
	var (
		right []int64
		bias  []int64
	)

	left := inputs[0].Shape()
	if len(inputs) > 1 {
		right = inputs[1].Shape()
	}

	if len(inputs) > 2 && inputs[2] != nil {
		bias = inputs[2].Shape()
	}

	if err = c.plan(left, right, bias, len(inputs) > 2 && inputs[2] != nil, limits); err != nil {
		return nil, err
	}

	return &c, nil
}

func newPreparedNumericalCall(step operators.Step, shapes [][]int64, limits Limits) (out *numericalCall) {
	var (
		c       numericalCall
		right   []int64
		bias    []int64
		hasBias bool
	)

	c.step = step
	if len(shapes) > 1 {
		right = shapes[1]
	}

	if len(shapes) > 2 && len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
		bias = shapes[2]
		hasBias = true
	}

	if c.plan(shapes[0], right, bias, hasBias, limits) != nil {
		return nil
	}

	return &c
}

// numericalCall audits the pinned kernel paths before numerical allocation.
// Workspace conservatively includes every call-local buffer across all batches.
type numericalCall struct {
	step           operators.Step
	inputs         []*tensor.Tensor
	preparedWeight *tensor.PreparedRightTranspose
	shape          []int64
	bytes          int64
	workspace      int64
}

func (c *numericalCall) plan(left, right, bias []int64, hasBias bool, limits Limits) (err error) {
	switch c.step.Operator {
	case "Add", "Sub", "Mul", "Div":
		c.shape, err = tensor.BroadcastShape(left, right)
	case "MatMul":
		c.shape, err = tensor.MatMulShape(left, right)
	case "Gemm":
		c.shape, err = tensor.GemmShape(left, right, c.step.Gemm)
		if err == nil && hasBias {
			err = tensor.ValidateBroadcastTo(bias, c.shape)
		}
	case "Relu", "Sigmoid", "Tanh", "Gelu":
		c.shape = left
	case "Softmax":
		c.shape = left
		_, err = tensor.NormalizeAxis(c.step.Axis, len(left))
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
	if _, c.bytes, err = tensor.ValidateShape(c.shape, Float32); err != nil {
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
	case "Gelu":
		return c.bytes, nil
	case "Add", "Sub", "Mul":
		if slices.Equal(left, right) {
			return checkedScratch(c.bytes, 4)
		}

		return 0, nil
	case "Gemm":
		return c.bytes, nil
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

	out = destination
	if out == nil {
		if out, err = tensor.New(Float32, c.shape); err != nil {
			return nil, fmt.Errorf("allocate numerical destination: %w", err)
		}
	}

	if c.step.Operator == "Relu" && c.bytes != 0 {
		return c.runPreservingRelu(ctx, out)
	}

	if c.step.Operator == "Gelu" {
		return c.runGelu(ctx, out)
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
		err = tensor.SoftmaxInto(left, out, c.step.Axis)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: kernel: %w", ErrInvalidModel, err)
	}

	if err = ctx.Err(); err != nil {
		return nil, err
	}

	return out, nil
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
