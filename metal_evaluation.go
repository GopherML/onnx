package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/itsmontoya/neuralnetwork/gpu"
	"github.com/itsmontoya/neuralnetwork/tensor"
	"github.com/itsmontoya/onnx/internal/operators"
)

func newMetalEvaluation(ctx context.Context, plan *metalPlan, cache *metalCache, valueCount int) (out *metalEvaluation) {
	var m metalEvaluation
	m.ctx = ctx
	m.plan = plan
	m.cache = cache
	m.values = make([]*gpu.Tensor, valueCount)
	m.roots = make([]*gpu.Tensor, valueCount)
	m.shapes = make([][]int64, valueCount)
	m.refs = make(map[*gpu.Tensor]int)
	m.scopeLeased = make(map[*gpu.Tensor]bool)
	m.stats.Active = true
	return &m
}

type deferredTranspose struct {
	trStepIndex int
	srcIdx      int
	srcTensor   *gpu.Tensor
	srcShape    []int64
	perm        []int64
}

// metalEvaluation tracks resident Metal tensors and batches consecutive
// GPU-supported operators into one gpu.Scope during a single Session.Run.
type metalEvaluation struct {
	ctx                context.Context
	plan               *metalPlan
	cache              *metalCache
	scope              *gpu.Scope
	values             []*gpu.Tensor
	roots              []*gpu.Tensor
	shapes             [][]int64
	refs               map[*gpu.Tensor]int
	scopeLeased        map[*gpu.Tensor]bool
	views              []*gpu.Tensor
	foldedConvRan      map[int]bool
	deferredTransposes map[int]deferredTranspose
	stats              SessionGPUStats
}

func (m *metalEvaluation) tryStep(e *evaluation, step operators.Step) (handled bool, err error) {
	switch step.Operator {
	case "Identity":
		return m.tryIdentity(e, step)
	case "MatMul":
		return m.tryMatMul(e, step)
	case "Gemm":
		return m.tryGemm(e, step)
	case "Add", "Sub", "Mul", "Div":
		return m.tryElementwise(e, step)
	case "Relu", "Sigmoid", "Tanh", "Gelu":
		return m.tryActivation(e, step)
	case "Clip":
		return m.tryClip(e, step)
	case "LeakyRelu":
		return m.tryLeakyRelu(e, step)
	case "Cast":
		return m.tryCast(e, step)
	case "Softmax":
		return m.trySoftmax(e, step)
	case "LayerNormalization":
		return m.tryLayerNorm(e, step)
	case "Transpose":
		return m.tryTranspose(e, step)
	case "Reshape", "Flatten", "Squeeze", "Unsqueeze":
		return m.tryShapeView(e, step)
	case "Gather":
		return m.tryGather(e, step)
	case "Conv":
		return m.tryConv(e, step)
	case "BatchNormalization":
		return m.tryBatchNorm(e, step)
	case "MaxPool", "AveragePool", "GlobalAveragePool":
		return m.tryPool2D(e, step)
	case "Concat":
		return m.tryConcat(e, step)
	default:
		return false, nil
	}
}

func (m *metalEvaluation) tryIdentity(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx := step.Inputs[0]
	if m.values[inIdx] == nil {
		return false, nil
	}

	outIdx := step.Outputs[0]
	shape := m.shapes[inIdx]
	if err = e.checkValueShape(e.plan.values[outIdx], Float32, shape, ErrInvalidModel); err != nil {
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = m.values[inIdx]
	m.shapes[outIdx] = shape
	e.storage.values[outIdx] = e.storage.values[inIdx]
	m.bindAlias(outIdx, inIdx)
	m.stats.DeviceOps++
	return true, nil
}

func (m *metalEvaluation) tryActivation(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	target := gpu.Float32
	if step.Operator == "Relu" {
		target = m.activationDType()
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal %s destination: %w", step.Operator, err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	switch step.Operator {
	case "Relu":
		err = m.scope.ReLU(input, dst)
	case "Sigmoid":
		err = m.scope.Sigmoid(input, dst)
	case "Tanh":
		err = m.scope.Tanh(input, dst)
	case "Gelu":
		if step.Approximate == "tanh" {
			err = m.scope.GELUTanh(input, dst)
		} else {
			err = m.scope.GELU(input, dst)
		}
	}

	if err != nil {
		return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryClip(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	minVal := float32(math.Inf(-1))
	maxVal := float32(math.Inf(1))
	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		bound, ok := m.plan.scalarFloat32Constants[step.Inputs[1]]
		if !ok || math.IsNaN(float64(bound)) {
			return false, nil
		}

		minVal = bound
	}

	if len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
		bound, ok := m.plan.scalarFloat32Constants[step.Inputs[2]]
		if !ok || math.IsNaN(float64(bound)) {
			return false, nil
		}

		maxVal = bound
	}

	if minVal > maxVal {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	var (
		target       = m.activationDType()
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal Clip destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.Clip(input, dst, minVal, maxVal); err != nil {
		return true, fmt.Errorf("encode Metal Clip: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryLeakyRelu(e *evaluation, step operators.Step) (handled bool, err error) {
	alpha := step.Alpha
	if math.IsNaN(float64(alpha)) || math.IsInf(float64(alpha), 0) {
		return false, nil
	}

	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	var (
		target       = m.activationDType()
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal LeakyRelu destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.LeakyReLU(input, dst, alpha); err != nil {
		return true, fmt.Errorf("encode Metal LeakyRelu: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryCast(e *evaluation, step operators.Step) (handled bool, err error) {
	if step.CastTo != Float32 {
		return false, nil
	}

	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	var (
		input   *gpu.Tensor
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	target := input.DType()
	if target != gpu.Float32 && target != gpu.Float16 {
		target = gpu.Float32
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal Cast destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.Cast(input, dst); err != nil {
		return true, fmt.Errorf("encode Metal Cast: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) trySoftmax(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
		axis    int
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	if axis, err = tensor.NormalizeAxis(step.Axis, len(inShape)); err != nil {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, gpu.Float32); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBuffer(inShape); err != nil {
		return true, fmt.Errorf("allocate Metal Softmax destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if axis == len(inShape)-1 {
		err = m.scope.Softmax(input, dst)
	} else {
		err = m.scope.SoftmaxAxis(input, dst, axis)
	}

	if err != nil {
		return true, fmt.Errorf("encode Metal Softmax: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryMatMul(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		leftIdx    = step.Inputs[0]
		rightIdx   = step.Inputs[1]
		leftType   DataType
		rightType  DataType
		leftShape  []int64
		rightShape []int64
		outShape   []int64
		deferred   deferredTranspose
		isDeferred bool
	)

	leftType, leftShape = m.valueMeta(e, leftIdx)
	if m.deferredTransposes != nil {
		deferred, isDeferred = m.deferredTransposes[rightIdx]
	}

	if isDeferred {
		rightType = Float32
		rightShape = m.shapes[rightIdx]
	} else {
		rightType, rightShape = m.valueMeta(e, rightIdx)
	}

	if leftType != Float32 || rightType != Float32 {
		return false, nil
	}

	if len(leftShape) < 2 || len(rightShape) < 2 || len(leftShape) > 6 || len(rightShape) > 6 {
		return false, nil
	}

	if !validGPUShape(leftShape) || !validGPUShape(rightShape) {
		return false, nil
	}

	if outShape, err = tensor.MatMulShape(leftShape, rightShape); err != nil || len(outShape) > 6 || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		left          *gpu.Tensor
		leftTmpRoot   *gpu.Tensor
		right         *gpu.Tensor
		rightTmpRoot  *gpu.Tensor
		dst           *gpu.Tensor
		dstRoot       *gpu.Tensor
		preTransposed bool
	)

	if left, err = m.ensureDeviceInput(e, leftIdx); err != nil {
		return true, err
	}

	if left, leftTmpRoot, err = m.ensureDType(left, gpu.Float32); err != nil {
		return true, err
	}

	defer m.releaseBuffer(leftTmpRoot)
	if isDeferred {
		right = deferred.srcTensor
		if right, rightTmpRoot, err = m.ensureDType(right, gpu.Float32); err != nil {
			return true, err
		}

		defer m.releaseBuffer(rightTmpRoot)
	} else if len(rightShape) == 2 {
		if weightT, ok := m.plan.transposedWeights[rightIdx]; ok {
			right = weightT
			preTransposed = true
		} else {
			if right, err = m.ensureDeviceInput(e, rightIdx); err != nil {
				return true, err
			}

			if _, isWeight := m.plan.weights[rightIdx]; !isWeight {
				if right, rightTmpRoot, err = m.ensureDType(right, gpu.Float32); err != nil {
					return true, err
				}

				defer m.releaseBuffer(rightTmpRoot)
			}
		}
	} else {
		if right, err = m.ensureDeviceInput(e, rightIdx); err != nil {
			return true, err
		}

		if _, isWeight := m.plan.weights[rightIdx]; !isWeight {
			if right, rightTmpRoot, err = m.ensureDType(right, gpu.Float32); err != nil {
				return true, err
			}

			defer m.releaseBuffer(rightTmpRoot)
		}
	}

	if dst, dstRoot, err = m.acquireBuffer(outShape); err != nil {
		return true, fmt.Errorf("allocate Metal MatMul destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if isDeferred {
		if len(leftShape) == 2 && len(deferred.srcShape) == 2 {
			err = m.scope.MatMulRightTranspose(left, right, dst)
		} else {
			err = m.scope.BatchedMatMulRightTranspose(left, right, dst)
		}
	} else if preTransposed {
		if len(leftShape) == 2 {
			err = m.scope.MatMulRightTranspose(left, right, dst)
		} else if outerRowsOne(leftShape) {
			err = m.encodeFlattenedMatMulRightTranspose(left, leftShape, right, dst, outShape)
		} else {
			err = m.scope.BatchedMatMulRightTranspose(left, right, dst)
		}
	} else if len(leftShape) == 2 && len(rightShape) == 2 {
		err = m.scope.MatMul(left, right, dst)
	} else {
		err = m.scope.BatchedMatMul(left, right, dst)
	}

	if err != nil {
		return true, fmt.Errorf("encode Metal MatMul: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func outerRowsOne(shape []int64) (one bool) {
	for _, dim := range shape[:len(shape)-1] {
		if dim != 1 {
			return false
		}
	}

	return true
}

func (m *metalEvaluation) encodeFlattenedMatMulRightTranspose(
	left *gpu.Tensor,
	leftShape []int64,
	right *gpu.Tensor,
	dst *gpu.Tensor,
	outShape []int64,
) (err error) {
	outerRows := int64(1)
	for _, dim := range leftShape[:len(leftShape)-1] {
		outerRows *= dim
	}

	kDim := leftShape[len(leftShape)-1]
	nDim := outShape[len(outShape)-1]

	var (
		left2D *gpu.Tensor
		dst2D  *gpu.Tensor
	)

	if left2D, err = left.View([]int64{outerRows, kDim}); err != nil {
		return err
	}

	m.views = append(m.views, left2D)
	if dst2D, err = dst.View([]int64{outerRows, nDim}); err != nil {
		return err
	}

	m.views = append(m.views, dst2D)
	return m.scope.MatMulRightTranspose(left2D, right, dst2D)
}

func (m *metalEvaluation) tryGemm(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		leftIdx    = step.Inputs[0]
		rightIdx   = step.Inputs[1]
		hasBias    = len(step.Inputs) > 2 && step.Inputs[2] >= 0
		leftType   DataType
		rightType  DataType
		leftShape  []int64
		rightShape []int64
	)

	leftType, leftShape = m.valueMeta(e, leftIdx)
	rightType, rightShape = m.valueMeta(e, rightIdx)
	if leftType != Float32 || rightType != Float32 {
		return false, nil
	}

	if len(leftShape) != 2 || len(rightShape) != 2 || !validGPUShape(leftShape) || !validGPUShape(rightShape) {
		return false, nil
	}

	var (
		rows int64
		kDim int64
		cols int64
	)

	if step.Gemm.TransposeA {
		kDim = leftShape[0]
		rows = leftShape[1]
	} else {
		rows = leftShape[0]
		kDim = leftShape[1]
	}

	if step.Gemm.TransposeB {
		if rightShape[1] != kDim {
			return false, nil
		}

		cols = rightShape[0]
	} else {
		if rightShape[0] != kDim {
			return false, nil
		}

		cols = rightShape[1]
	}

	outShape := []int64{rows, cols}
	if !validGPUShape(outShape) {
		return false, nil
	}

	var (
		biasIdx   = -1
		biasShape []int64
		useBias   bool
	)

	if hasBias {
		biasIdx = step.Inputs[2]
		var biasType DataType
		biasType, biasShape = m.valueMeta(e, biasIdx)
		if biasType != Float32 {
			return false, nil
		}

		if len(biasShape) > 0 && !validGPUShape(biasShape) {
			return false, nil
		}

		if err = tensor.ValidateBroadcastTo(biasShape, outShape); err != nil {
			return false, nil
		}

		useBias = step.Gemm.Beta != 0
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		left          *gpu.Tensor
		leftTmpRoot   *gpu.Tensor
		right         *gpu.Tensor
		rightTmpRoot  *gpu.Tensor
		dst           *gpu.Tensor
		dstRoot       *gpu.Tensor
		preTransposed bool
	)

	if left, err = m.ensureDeviceInput(e, leftIdx); err != nil {
		return true, err
	}

	if left, leftTmpRoot, err = m.ensureDType(left, gpu.Float32); err != nil {
		return true, err
	}

	defer m.releaseBuffer(leftTmpRoot)
	if !step.Gemm.TransposeA && !step.Gemm.TransposeB {
		if weightT, ok := m.plan.transposedWeights[rightIdx]; ok {
			right = weightT
			preTransposed = true
		}
	}

	if !preTransposed {
		if right, err = m.ensureDeviceInput(e, rightIdx); err != nil {
			return true, err
		}

		if _, isWeight := m.plan.weights[rightIdx]; !isWeight {
			if right, rightTmpRoot, err = m.ensureDType(right, gpu.Float32); err != nil {
				return true, err
			}

			defer m.releaseBuffer(rightTmpRoot)
		}
	}

	if dst, dstRoot, err = m.acquireBuffer(outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Gemm destination: %w", err)
	}

	needAlpha := step.Gemm.Alpha != 1
	prodDst := dst
	var prodRoot *gpu.Tensor
	if needAlpha || useBias {
		if prodDst, prodRoot, err = m.acquireBuffer(outShape); err != nil {
			return true, fmt.Errorf("allocate Metal Gemm product buffer: %w", err)
		}
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	switch {
	case !step.Gemm.TransposeA && !step.Gemm.TransposeB:
		if preTransposed {
			err = m.scope.MatMulRightTranspose(left, right, prodDst)
		} else {
			err = m.scope.MatMul(left, right, prodDst)
		}
	case !step.Gemm.TransposeA && step.Gemm.TransposeB:
		err = m.scope.MatMulRightTranspose(left, right, prodDst)
	case step.Gemm.TransposeA && !step.Gemm.TransposeB:
		err = m.scope.MatMulLeftTranspose(left, right, prodDst)
	default:
		var (
			leftT     *gpu.Tensor
			leftTRoot *gpu.Tensor
		)

		if leftT, leftTRoot, err = m.acquireBuffer([]int64{rows, kDim}); err != nil {
			return true, fmt.Errorf("allocate Metal Gemm transposed left buffer: %w", err)
		}

		if err = m.scope.Transpose(left, leftT, []int{1, 0}); err != nil {
			return true, fmt.Errorf("encode Metal Gemm left transpose: %w", err)
		}

		err = m.scope.MatMulRightTranspose(leftT, right, prodDst)
		m.releaseBuffer(leftTRoot)
	}

	if err != nil {
		return true, fmt.Errorf("encode Metal Gemm projection: %w", err)
	}

	current := prodDst
	currentRoot := prodRoot
	if needAlpha {
		scaleDst := dst
		var scaleRoot *gpu.Tensor
		if useBias {
			if scaleDst, scaleRoot, err = m.acquireBuffer(outShape); err != nil {
				return true, fmt.Errorf("allocate Metal Gemm alpha buffer: %w", err)
			}
		}

		if err = m.scope.Scale(current, scaleDst, step.Gemm.Alpha); err != nil {
			return true, fmt.Errorf("encode Metal Gemm alpha scale: %w", err)
		}

		m.releaseBuffer(currentRoot)
		current = scaleDst
		currentRoot = scaleRoot
	}

	if useBias {
		var (
			bias        *gpu.Tensor
			biasTmpRoot *gpu.Tensor
		)

		if bias, err = m.ensureDeviceInput(e, biasIdx); err != nil {
			return true, err
		}

		if bias, biasTmpRoot, err = m.ensureDType(bias, gpu.Float32); err != nil {
			return true, err
		}

		defer m.releaseBuffer(biasTmpRoot)

		var (
			biasOperand    = bias
			scaledBias     *gpu.Tensor
			scaledBiasRoot *gpu.Tensor
		)

		if step.Gemm.Beta != 1 {
			if scaledBias, scaledBiasRoot, err = m.acquireBuffer(bias.Shape()); err != nil {
				return true, fmt.Errorf("allocate Metal Gemm beta buffer: %w", err)
			}

			if err = m.scope.Scale(bias, scaledBias, step.Gemm.Beta); err != nil {
				return true, fmt.Errorf("encode Metal Gemm beta scale: %w", err)
			}

			biasOperand = scaledBias
		}

		if slices.Equal(biasShape, outShape) {
			err = m.scope.Add(current, biasOperand, dst)
		} else {
			err = m.scope.AddBroadcast(current, biasOperand, dst)
		}

		m.releaseBuffer(currentRoot)
		m.releaseBuffer(scaledBiasRoot)
		if err != nil {
			return true, fmt.Errorf("encode Metal Gemm bias add: %w", err)
		}
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryElementwise(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		leftIdx    = step.Inputs[0]
		rightIdx   = step.Inputs[1]
		leftType   DataType
		rightType  DataType
		leftShape  []int64
		rightShape []int64
		outShape   []int64
	)

	leftType, leftShape = m.valueMeta(e, leftIdx)
	rightType, rightShape = m.valueMeta(e, rightIdx)
	if leftType != Float32 || rightType != Float32 {
		return false, nil
	}

	if (len(leftShape) > 0 && !validGPUShape(leftShape)) || (len(rightShape) > 0 && !validGPUShape(rightShape)) {
		return false, nil
	}

	if outShape, err = tensor.BroadcastShape(leftShape, rightShape); err != nil || len(outShape) == 0 || len(outShape) > 6 || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		sameShape    = slices.Equal(leftShape, rightShape) && len(leftShape) > 0
		target       = gpu.Float32
		left         *gpu.Tensor
		leftTmpRoot  *gpu.Tensor
		right        *gpu.Tensor
		rightTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if m.plan.options.ActivationPrecision == ActivationFloat16 && step.Operator == "Add" && sameShape {
		target = gpu.Float16
	}

	if left, err = m.ensureDeviceInput(e, leftIdx); err != nil {
		return true, err
	}

	if left, leftTmpRoot, err = m.ensureDType(left, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(leftTmpRoot)
	if right, err = m.ensureDeviceInput(e, rightIdx); err != nil {
		return true, err
	}

	if right, rightTmpRoot, err = m.ensureDType(right, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(rightTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal %s destination: %w", step.Operator, err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if sameShape {
		switch step.Operator {
		case "Add":
			err = m.scope.Add(left, right, dst)
		case "Sub":
			err = m.scope.Sub(left, right, dst)
		case "Mul":
			err = m.scope.Mul(left, right, dst)
		case "Div":
			err = m.scope.Div(left, right, dst)
		}
	} else {
		switch step.Operator {
		case "Add":
			err = m.scope.AddBroadcast(left, right, dst)
		case "Sub":
			err = m.scope.SubBroadcast(left, right, dst)
		case "Mul":
			err = m.scope.MulBroadcast(left, right, dst)
		case "Div":
			err = m.scope.DivBroadcast(left, right, dst)
		}
	}

	if err != nil {
		return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryLayerNorm(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Outputs) > 1 && step.Outputs[1] >= 0 {
		return false, nil
	}

	if len(step.Outputs) > 2 && step.Outputs[2] >= 0 {
		return false, nil
	}

	if !(step.Epsilon > 0) || math.IsNaN(float64(step.Epsilon)) || math.IsInf(float64(step.Epsilon), 0) {
		return false, nil
	}

	var (
		xIdx    = step.Inputs[0]
		wIdx    = step.Inputs[1]
		hasBias = len(step.Inputs) > 2 && step.Inputs[2] >= 0
		xType   DataType
		wType   DataType
		xShape  []int64
		wShape  []int64
		axis    int
	)

	xType, xShape = m.valueMeta(e, xIdx)
	wType, wShape = m.valueMeta(e, wIdx)
	if xType != Float32 || wType != Float32 || !validGPUShape(xShape) {
		return false, nil
	}

	if axis, err = tensor.NormalizeAxis(step.Axis, len(xShape)); err != nil || axis != len(xShape)-1 {
		return false, nil
	}

	width := xShape[len(xShape)-1]
	if len(wShape) != 1 || wShape[0] != width {
		return false, nil
	}

	bIdx := -1
	if hasBias {
		bIdx = step.Inputs[2]
		bType, bShape := m.valueMeta(e, bIdx)
		if bType != Float32 || len(bShape) != 1 || bShape[0] != width {
			return false, nil
		}
	}

	if err = m.validateAndReserve(e, xShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		weight       *gpu.Tensor
		bias         *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, xIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, gpu.Float32); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)

	if weight, err = m.ensureDeviceInput(e, wIdx); err != nil {
		return true, err
	}

	if hasBias {
		if bias, err = m.ensureDeviceInput(e, bIdx); err != nil {
			return true, err
		}
	}

	if dst, dstRoot, err = m.acquireBuffer(xShape); err != nil {
		return true, fmt.Errorf("allocate Metal LayerNormalization destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.LayerNorm(input, weight, bias, dst, step.Epsilon); err != nil {
		return true, fmt.Errorf("encode Metal LayerNormalization: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, xShape)
}

func (m *metalEvaluation) tryTranspose(e *evaluation, step operators.Step) (handled bool, err error) {
	if fused, ok := m.plan.fusedTransposeStep[step.Index]; ok {
		if handled, err = m.tryDeferTranspose(e, step, fused); handled || err != nil {
			return handled, err
		}
	}

	var (
		inIdx    = step.Inputs[0]
		inType   DataType
		inShape  []int64
		outShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || len(inShape) == 0 || len(inShape) > 6 || !validGPUShape(inShape) {
		return false, nil
	}

	rawPerm := step.Permutation
	if !step.PermutationSet {
		rawPerm = operators.ReversePermutation(len(inShape))
	}

	if err = operators.ValidatePermutation(rawPerm, len(inShape)); err != nil {
		return false, nil
	}

	if outShape, err = tensor.TransposeShape(inShape, rawPerm); err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	perm := make([]int, len(rawPerm))
	for i, axis := range rawPerm {
		perm[i] = int(axis)
	}

	var (
		input   *gpu.Tensor
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if dst, dstRoot, err = m.acquireBufferForDType(input.DType(), outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Transpose destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.Transpose(input, dst, perm); err != nil {
		return true, fmt.Errorf("encode Metal Transpose: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryDeferTranspose(e *evaluation, step operators.Step, fused fusedTransposeInfo) (handled bool, err error) {
	var (
		inIdx    = step.Inputs[0]
		outIdx   = step.Outputs[0]
		inType   DataType
		inShape  []int64
		outShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || len(inShape) < 2 || len(inShape) > 6 || !validGPUShape(inShape) {
		return false, nil
	}

	if fused.requiresRank2 && len(inShape) != 2 {
		return false, nil
	}

	rawPerm := step.Permutation
	if !step.PermutationSet {
		rawPerm = operators.ReversePermutation(len(inShape))
	}

	if len(rawPerm) != len(inShape) || !isLastTwoAxesSwap(rawPerm) {
		return false, nil
	}

	if outShape, err = tensor.TransposeShape(inShape, rawPerm); err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	if err = e.checkValueShape(e.plan.values[outIdx], Float32, outShape, ErrInvalidModel); err != nil {
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	var srcTensor *gpu.Tensor
	if srcTensor, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if m.deferredTransposes == nil {
		m.deferredTransposes = make(map[int]deferredTranspose, len(m.plan.fusedTransposeStep))
	}

	m.deferredTransposes[outIdx] = deferredTranspose{
		trStepIndex: step.Index,
		srcIdx:      inIdx,
		srcTensor:   srcTensor,
		srcShape:    inShape,
		perm:        rawPerm,
	}
	m.shapes[outIdx] = outShape
	e.storage.values[outIdx] = nil
	// Retain the source root buffer until the paired MatMul retires outIdx.
	m.bindAlias(outIdx, inIdx)
	return true, nil
}

func (m *metalEvaluation) tryShapeView(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		inIdx    = step.Inputs[0]
		inType   DataType
		inShape  []int64
		outShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	var axes []int64
	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		axesTensor := e.storage.values[step.Inputs[1]]
		if axesTensor == nil || axesTensor.DataType() != Int64 || axesTensor.Rank() != 1 {
			return false, nil
		}

		count := axesTensor.Len()
		if count > int64(e.plan.limits.MaxRank) ||
			(step.Operator == "Squeeze" && count > int64(len(inShape))) ||
			(step.Operator == "Unsqueeze" && count > int64(e.plan.limits.MaxRank-len(inShape))) {
			return false, nil
		}

		if axes, err = axesTensor.Int64Values(); err != nil {
			return false, nil
		}
	}

	switch step.Operator {
	case "Reshape":
		outShape, err = operators.ResolveReshapeMode(inShape, axes, step.AllowZero)
	case "Flatten":
		outShape, err = tensor.FlattenShape(inShape, step.Axis)
	case "Squeeze":
		if len(step.Inputs) == 1 || step.Inputs[1] < 0 {
			for axis, dimension := range inShape {
				if dimension == 1 {
					axes = append(axes, int64(axis))
				}
			}
		}

		outShape, err = tensor.SqueezeShape(inShape, axes)
	case "Unsqueeze":
		outShape, err = tensor.UnsqueezeShape(inShape, axes)
	}

	if err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		input *gpu.Tensor
		view  *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if view, err = input.View(outShape); err != nil {
		return true, fmt.Errorf("create Metal %s view: %w", step.Operator, err)
	}

	m.views = append(m.views, view)
	return true, m.publishGPUView(e, step.Outputs[0], inIdx, view, outShape)
}

func (m *metalEvaluation) tryGather(e *evaluation, step operators.Step) (handled bool, err error) {
	if step.Axis != 0 {
		return false, nil
	}

	var (
		dataIdx      = step.Inputs[0]
		indicesIdx   = step.Inputs[1]
		dataType     DataType
		indicesType  DataType
		dataShape    []int64
		indicesShape []int64
	)

	dataType, dataShape = m.valueMeta(e, dataIdx)
	indicesType, indicesShape = m.valueMeta(e, indicesIdx)
	if dataType != Float32 || indicesType != Int64 {
		return false, nil
	}

	if len(dataShape) != 2 || len(indicesShape) != 1 || !validGPUShape(dataShape) || !validGPUShape(indicesShape) {
		return false, nil
	}

	var rawRows []int64
	if rawRows, err = e.storage.values[indicesIdx].Int64Values(); err != nil {
		return true, err
	}

	rows := make([]int64, len(rawRows))
	rowCount := dataShape[0]
	for index, row := range rawRows {
		if row < 0 {
			row += rowCount
		}

		if row < 0 || row >= rowCount {
			return true, fmt.Errorf("%w: Gather index %d out of bounds for axis length %d", ErrInvalidModel, rawRows[index], rowCount)
		}

		rows[index] = row
	}

	outShape := []int64{int64(len(rows)), dataShape[1]}
	if !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		data    *gpu.Tensor
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if data, err = m.ensureDeviceInput(e, dataIdx); err != nil {
		return true, err
	}

	if dst, dstRoot, err = m.acquireBuffer(outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Gather destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.GatherRows(data, rows, dst); err != nil {
		return true, fmt.Errorf("encode Metal GatherRows: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryConv(e *evaluation, step operators.Step) (handled bool, err error) {
	var (
		xIdx    = step.Inputs[0]
		wIdx    = step.Inputs[1]
		hasBias = len(step.Inputs) > 2 && step.Inputs[2] >= 0
		xType   DataType
		wType   DataType
		xShape  []int64
		wShape  []int64
		bShape  []int64
	)

	xType, xShape = m.valueMeta(e, xIdx)
	wType, wShape = m.valueMeta(e, wIdx)
	if xType != Float32 || wType != Float32 {
		return false, nil
	}

	if !validGPUShape(xShape) || !validGPUShape(wShape) {
		return false, nil
	}

	bIdx := -1
	if hasBias {
		bIdx = step.Inputs[2]
		var bType DataType
		bType, bShape = m.valueMeta(e, bIdx)
		if bType != Float32 || !validGPUShape(bShape) {
			return false, nil
		}
	}

	shapes := [][]int64{xShape, wShape}
	if hasBias {
		shapes = append(shapes, bShape)
	}

	var (
		outShape []int64
		convCfg  tensor.Conv2DConfig
	)

	if outShape, convCfg, _, err = step.CNN.Shape("Conv", shapes); err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	gpuCfg := gpu.Conv2DConfig{
		Strides:   convCfg.Strides,
		Pads:      convCfg.Pads,
		Dilations: convCfg.Dilations,
		Groups:    convCfg.Groups,
	}

	if _, err = gpu.Conv2DShape(xShape, wShape, gpuCfg); err != nil {
		return false, nil
	}

	if !conv2DGeometryFitsInt32(xShape, wShape, outShape, gpuCfg) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		weights      *gpu.Tensor
		bias         *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, xIdx); err != nil {
		return true, err
	}

	folded, isFolded := m.plan.foldedConvs[step.Index]
	if isFolded {
		weights = folded.weights
		bias = folded.bias
	} else {
		if weights, err = m.ensureDeviceInput(e, wIdx); err != nil {
			return true, err
		}

		if hasBias {
			if bias, err = m.ensureDeviceInput(e, bIdx); err != nil {
				return true, err
			}
		}
	}

	target := gpu.Float32
	if m.plan.options.ActivationPrecision == ActivationFloat16 &&
		weights.DType() == gpu.Float16 &&
		(bias == nil || bias.DType() == gpu.Float16 || bias.DType() == gpu.Float32) {
		target = gpu.Float16
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Conv destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.Conv2D(input, weights, bias, dst, gpuCfg); err != nil {
		return true, fmt.Errorf("encode Metal Conv: %w", err)
	}

	if err = m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape); err != nil {
		return true, err
	}

	if isFolded {
		if m.foldedConvRan == nil {
			m.foldedConvRan = make(map[int]bool, len(m.plan.foldedConvs))
		}

		m.foldedConvRan[step.Index] = true
	}

	return true, nil
}

func (m *metalEvaluation) tryBatchNorm(e *evaluation, step operators.Step) (handled bool, err error) {
	if convStepIdx, folded := m.plan.foldedBNStep[step.Index]; folded && m.foldedConvRan[convStepIdx] {
		inIdx := step.Inputs[0]
		if m.values[inIdx] != nil {
			outIdx := step.Outputs[0]
			shape := m.shapes[inIdx]
			if err = e.checkValueShape(e.plan.values[outIdx], Float32, shape, ErrInvalidModel); err != nil {
				return true, operationError("run", err, e.plan.values[outIdx].Name)
			}

			m.values[outIdx] = m.values[inIdx]
			m.shapes[outIdx] = shape
			e.storage.values[outIdx] = nil
			m.bindAlias(outIdx, inIdx)
			return true, nil
		}
	}

	if len(step.Outputs) > 1 && step.Outputs[1] >= 0 {
		return false, nil
	}

	if len(step.Inputs) != 5 {
		return false, nil
	}

	epsilon := step.CNN.Epsilon
	if !(epsilon >= 0 && epsilon <= math.MaxFloat32) {
		return false, nil
	}

	shapes := make([][]int64, len(step.Inputs))
	for slot, idx := range step.Inputs {
		if idx < 0 {
			return false, nil
		}

		var (
			inType  DataType
			inShape []int64
		)

		inType, inShape = m.valueMeta(e, idx)
		if inType != Float32 || !validGPUShape(inShape) {
			return false, nil
		}

		shapes[slot] = inShape
	}

	var outShape []int64
	if outShape, _, _, err = step.CNN.Shape("BatchNormalization", shapes); err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		target    = m.activationDType()
		gpuInputs [5]*gpu.Tensor
		tmpRoots  [5]*gpu.Tensor
		dst       *gpu.Tensor
		dstRoot   *gpu.Tensor
	)

	defer func() {
		for _, tmp := range tmpRoots {
			m.releaseBuffer(tmp)
		}
	}()

	for slot, idx := range step.Inputs {
		if gpuInputs[slot], err = m.ensureDeviceInput(e, idx); err != nil {
			return true, err
		}

		slotTarget := gpu.Float32
		if slot == 0 {
			slotTarget = target
		}

		if gpuInputs[slot], tmpRoots[slot], err = m.ensureDType(gpuInputs[slot], slotTarget); err != nil {
			return true, err
		}
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal BatchNormalization destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.BatchNorm(
		gpuInputs[0],
		gpuInputs[1],
		gpuInputs[2],
		gpuInputs[3],
		gpuInputs[4],
		dst,
		epsilon,
	); err != nil {
		return true, fmt.Errorf("encode Metal BatchNormalization: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryPool2D(e *evaluation, step operators.Step) (handled bool, err error) {
	if step.Operator == "MaxPool" && len(step.Outputs) > 1 && step.Outputs[1] >= 0 {
		return false, nil
	}

	var (
		xIdx   = step.Inputs[0]
		xType  DataType
		xShape []int64
	)

	xType, xShape = m.valueMeta(e, xIdx)
	if xType != Float32 || len(xShape) != 4 || !validGPUShape(xShape) {
		return false, nil
	}

	var (
		outShape []int64
		poolCfg  tensor.Pool2DConfig
	)

	if outShape, _, poolCfg, err = step.CNN.Shape(step.Operator, [][]int64{xShape}); err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	var gpuCfg gpu.Pool2DConfig
	if step.Operator == "GlobalAveragePool" {
		gpuCfg = gpu.Pool2DConfig{
			Kernel:    [2]int64{xShape[2], xShape[3]},
			Strides:   [2]int64{1, 1},
			Dilations: [2]int64{1, 1},
		}
	} else {
		gpuCfg = gpu.Pool2DConfig{
			Kernel:          poolCfg.Kernel,
			Strides:         poolCfg.Strides,
			Pads:            poolCfg.Pads,
			Dilations:       poolCfg.Dilations,
			CeilMode:        poolCfg.CeilMode,
			CountIncludePad: poolCfg.CountIncludePad,
		}
	}

	if _, err = gpu.Pool2DShape(xShape, gpuCfg); err != nil {
		return false, nil
	}

	if !pool2DGeometryFitsInt32(xShape, outShape, gpuCfg) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		target       = m.activationDType()
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, xIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal %s destination: %w", step.Operator, err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if step.Operator == "MaxPool" {
		err = m.scope.MaxPool2D(input, dst, gpuCfg)
	} else {
		err = m.scope.AvgPool2D(input, dst, gpuCfg)
	}

	if err != nil {
		return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryConcat(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) == 0 {
		return false, nil
	}

	var (
		rank     int
		axis     int
		outShape []int64
	)

	for slot, idx := range step.Inputs {
		if idx < 0 {
			return false, nil
		}

		var (
			inType  DataType
			inShape []int64
		)

		inType, inShape = m.valueMeta(e, idx)
		if inType != Float32 || !validGPUShape(inShape) || len(inShape) > 6 {
			return false, nil
		}

		if slot == 0 {
			rank = len(inShape)
			if axis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
				return false, nil
			}

			outShape = slices.Clone(inShape)
			continue
		}

		if len(inShape) != rank {
			return false, nil
		}

		for dim := range rank {
			if dim != axis && inShape[dim] != outShape[dim] {
				return false, nil
			}
		}

		if inShape[axis] > math.MaxInt64-outShape[axis] {
			return false, nil
		}

		outShape[axis] += inShape[axis]
	}

	if !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	inputs := make([]*gpu.Tensor, len(step.Inputs))
	for slot, idx := range step.Inputs {
		if inputs[slot], err = m.ensureDeviceInput(e, idx); err != nil {
			return true, err
		}
	}

	target := inputs[0].DType()
	if target != gpu.Float16 && target != gpu.Float32 {
		target = gpu.Float32
	}

	for _, in := range inputs[1:] {
		if in.DType() != target {
			target = gpu.Float32
			break
		}
	}

	tmpRoots := make([]*gpu.Tensor, len(inputs))
	defer func() {
		for _, tmp := range tmpRoots {
			m.releaseBuffer(tmp)
		}
	}()

	for slot, in := range inputs {
		if inputs[slot], tmpRoots[slot], err = m.ensureDType(in, target); err != nil {
			return true, err
		}
	}

	var (
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Concat destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.Concat(inputs, dst, axis); err != nil {
		return true, fmt.Errorf("encode Metal Concat: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func conv2DGeometryFitsInt32(xShape, wShape, outShape []int64, cfg gpu.Conv2DConfig) (ok bool) {
	return spatialGeometryFitsInt32(
		xShape[2], xShape[3],
		outShape[2], outShape[3],
		wShape[2], wShape[3],
		cfg.Strides, cfg.Pads, cfg.Dilations,
	)
}

func pool2DGeometryFitsInt32(xShape, outShape []int64, cfg gpu.Pool2DConfig) (ok bool) {
	return spatialGeometryFitsInt32(
		xShape[2], xShape[3],
		outShape[2], outShape[3],
		cfg.Kernel[0], cfg.Kernel[1],
		cfg.Strides, cfg.Pads, cfg.Dilations,
	)
}

func spatialGeometryFitsInt32(
	inH, inW, outH, outW, kernelH, kernelW int64,
	strides [2]int64,
	pads [4]int64,
	dilations [2]int64,
) (ok bool) {
	return inH <= math.MaxInt32 && inW <= math.MaxInt32 &&
		outH <= math.MaxInt32 && outW <= math.MaxInt32 &&
		kernelH <= math.MaxInt32 && kernelW <= math.MaxInt32 &&
		strides[0] <= math.MaxInt32 && strides[1] <= math.MaxInt32 &&
		pads[0] <= math.MaxInt32 && pads[1] <= math.MaxInt32 &&
		dilations[0] <= math.MaxInt32 && dilations[1] <= math.MaxInt32 &&
		inH+pads[0] <= math.MaxInt32 && inW+pads[1] <= math.MaxInt32 &&
		pads[0]+dilations[0] <= math.MaxInt32 && pads[1]+dilations[1] <= math.MaxInt32 &&
		(outH-1)*strides[0]+(kernelH-1)*dilations[0] <= math.MaxInt32 &&
		(outW-1)*strides[1]+(kernelW-1)*dilations[1] <= math.MaxInt32
}

func (m *metalEvaluation) publishGPUValue(e *evaluation, outIdx int, dst, root *gpu.Tensor, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], Float32, shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = dst
	m.roots[outIdx] = root
	m.shapes[outIdx] = shape
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) publishGPUView(e *evaluation, outIdx, inIdx int, view *gpu.Tensor, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], Float32, shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = view
	m.shapes[outIdx] = shape
	e.storage.values[outIdx] = nil
	m.bindAlias(outIdx, inIdx)
	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) activationDType() (dtype gpu.DType) {
	return m.plan.options.ActivationPrecision.gpuDType()
}

func (m *metalEvaluation) ensureDType(val *gpu.Tensor, target gpu.DType) (out, tmpRoot *gpu.Tensor, err error) {
	if val.DType() == target {
		return val, nil, nil
	}

	var dst *gpu.Tensor
	if dst, tmpRoot, err = m.acquireBufferForDType(target, val.Shape()); err != nil {
		return nil, nil, fmt.Errorf("allocate Metal %s cast buffer: %w", target, err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(tmpRoot)
		return nil, nil, err
	}

	if err = m.scope.Cast(val, dst); err != nil {
		m.releaseBuffer(tmpRoot)
		return nil, nil, fmt.Errorf("encode Metal %s->%s cast: %w", val.DType(), target, err)
	}

	return dst, tmpRoot, nil
}

func (m *metalEvaluation) acquireBuffer(shape []int64) (out, root *gpu.Tensor, err error) {
	return m.acquireBufferForDType(gpu.Float32, shape)
}

func (m *metalEvaluation) acquireBufferForDType(dtype gpu.DType, shape []int64) (out, root *gpu.Tensor, err error) {
	if root, err = m.cache.acquireDType(dtype, shape); err != nil {
		return nil, nil, err
	}

	m.refs[root]++
	if slices.Equal(root.Shape(), shape) {
		return root, root, nil
	}

	if out, err = root.View(shape); err != nil {
		return nil, nil, err
	}

	m.views = append(m.views, out)
	return out, root, nil
}

func (m *metalEvaluation) acquireUploadBufferForDType(dtype gpu.DType, shape []int64) (out, root *gpu.Tensor, err error) {
	if root, err = m.cache.acquireDTypeForUpload(dtype, shape, m.scopeLeased); err != nil {
		return nil, nil, err
	}

	m.refs[root]++
	if slices.Equal(root.Shape(), shape) {
		return root, root, nil
	}

	if out, err = root.View(shape); err != nil {
		return nil, nil, err
	}

	m.views = append(m.views, out)
	return out, root, nil
}

func (m *metalEvaluation) releaseBuffer(buf *gpu.Tensor) {
	if buf == nil {
		return
	}

	count, ok := m.refs[buf]
	if !ok {
		return
	}

	if count <= 1 {
		delete(m.refs, buf)
		if m.scope != nil {
			m.scopeLeased[buf] = true
		}

		m.cache.release(buf)
		return
	}

	m.refs[buf] = count - 1
}

func (m *metalEvaluation) bindAlias(outIdx, inIdx int) {
	root := m.roots[inIdx]
	if root == nil {
		return
	}

	m.roots[outIdx] = root
	m.refs[root]++
}

func (m *metalEvaluation) after(position int, lifetimes *valueLifetimes) {
	if lifetimes == nil || position < 0 || position >= len(lifetimes.retire) {
		return
	}

	for _, owner := range lifetimes.retire[position] {
		for _, index := range lifetimes.members[owner] {
			m.retireValue(index)
		}
	}
}

func (m *metalEvaluation) retireValue(index int) {
	root := m.roots[index]
	m.values[index] = nil
	m.roots[index] = nil
	if m.deferredTransposes != nil {
		delete(m.deferredTransposes, index)
	}

	m.releaseBuffer(root)
}

func (m *metalEvaluation) validateAndReserve(e *evaluation, shape []int64) (err error) {
	if len(shape) > e.plan.limits.MaxRank {
		return fmt.Errorf("%w: numerical output rank", ErrLimit)
	}

	for _, size := range shape {
		if size > e.plan.limits.MaxDimension {
			return fmt.Errorf("%w: numerical output dimension", ErrLimit)
		}
	}

	var bytes int64
	if _, bytes, err = tensor.ValidateShape(shape, Float32); err != nil {
		return fmt.Errorf("%w: numerical output: %w", ErrLimit, err)
	}

	if err = e.storage.reserve(bytes, 0); err != nil {
		return err
	}

	return nil
}

func (m *metalEvaluation) ensureScope() (err error) {
	if m.scope != nil {
		return nil
	}

	if m.scope, err = m.plan.device.NewScope(); err != nil {
		return fmt.Errorf("create Metal scope: %w", err)
	}

	return nil
}

func (m *metalEvaluation) ensureDeviceInput(e *evaluation, valueIndex int) (out *gpu.Tensor, err error) {
	if m.values[valueIndex] != nil {
		return m.values[valueIndex], nil
	}

	if weight, ok := m.plan.weights[valueIndex]; ok {
		return weight, nil
	}

	host := e.storage.values[valueIndex]
	if host == nil {
		return nil, fmt.Errorf("%w: missing value %d for Metal upload", ErrInvalidModel, valueIndex)
	}

	var values []float32
	if values, err = host.Float32Values(); err != nil {
		return nil, fmt.Errorf("read host input for Metal upload: %w", err)
	}

	shape := host.Shape()
	uploadShape := shape
	if len(uploadShape) == 0 {
		uploadShape = []int64{1}
	}

	target := gpu.Float32
	if m.plan.options.ActivationPrecision == ActivationFloat16 &&
		valueIndex >= 0 &&
		valueIndex < len(m.plan.activationNeedsFloat32) &&
		!m.plan.activationNeedsFloat32[valueIndex] {
		target = gpu.Float16
	}

	var (
		f32Buf  *gpu.Tensor
		f32Root *gpu.Tensor
	)

	if f32Buf, f32Root, err = m.acquireUploadBufferForDType(gpu.Float32, uploadShape); err != nil {
		return nil, fmt.Errorf("allocate Metal input buffer: %w", err)
	}

	if err = f32Buf.Upload(values); err != nil {
		m.releaseBuffer(f32Root)
		return nil, fmt.Errorf("upload host input to Metal: %w", err)
	}

	var root *gpu.Tensor
	if target == gpu.Float16 {
		if out, root, err = m.castUploadedInputToFloat16(f32Buf, f32Root, uploadShape); err != nil {
			return nil, err
		}
	} else {
		out, root = f32Buf, f32Root
	}

	m.values[valueIndex] = out
	m.roots[valueIndex] = root
	m.shapes[valueIndex] = shape
	m.stats.HostUploads++
	return out, nil
}

func (m *metalEvaluation) castUploadedInputToFloat16(f32Buf, f32Root *gpu.Tensor, shape []int64) (out, root *gpu.Tensor, err error) {
	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(f32Root)
		return nil, nil, err
	}

	if out, root, err = m.acquireBufferForDType(gpu.Float16, shape); err != nil {
		m.releaseBuffer(f32Root)
		return nil, nil, fmt.Errorf("allocate Metal input cast buffer: %w", err)
	}

	if err = m.scope.Cast(f32Buf, out); err != nil {
		m.releaseBuffer(f32Root)
		m.releaseBuffer(root)
		return nil, nil, fmt.Errorf("encode Metal Float32->Float16 input cast: %w", err)
	}

	// Retain f32Root in scopeLeased until m.flush() completes Wait(), then pool it.
	m.releaseBuffer(f32Root)
	return out, root, nil
}

func (m *metalEvaluation) materialize(e *evaluation, valueIndex int) (out *tensor.Tensor, err error) {
	if valueIndex < 0 {
		return nil, nil
	}

	if e.storage.values[valueIndex] != nil {
		return e.storage.values[valueIndex], nil
	}

	if m.deferredTransposes != nil {
		if dt, ok := m.deferredTransposes[valueIndex]; ok {
			return m.materializeDeferredTranspose(e, valueIndex, dt)
		}
	}

	resident := m.values[valueIndex]
	if resident == nil {
		return nil, nil
	}

	if out, err = m.downloadFloat32(resident, m.shapes[valueIndex], "Metal tensor"); err != nil {
		return nil, err
	}

	e.storage.values[valueIndex] = out
	m.stats.HostDownloads++
	return out, nil
}

func (m *metalEvaluation) materializeInputs(e *evaluation, step operators.Step) (err error) {
	for _, valueIndex := range step.Inputs {
		if valueIndex < 0 || e.storage.values[valueIndex] != nil {
			continue
		}

		isDeferred := false
		if m.deferredTransposes != nil {
			_, isDeferred = m.deferredTransposes[valueIndex]
		}

		if m.values[valueIndex] == nil && !isDeferred {
			continue
		}

		if _, err = m.materialize(e, valueIndex); err != nil {
			return err
		}
	}

	return nil
}

func (m *metalEvaluation) materializeDeferredTranspose(e *evaluation, valueIndex int, dt deferredTranspose) (out *tensor.Tensor, err error) {
	srcHost := e.storage.values[dt.srcIdx]
	if srcHost == nil {
		if srcHost, err = m.downloadFloat32(dt.srcTensor, dt.srcShape, "Metal deferred transpose source"); err != nil {
			return nil, err
		}

		m.stats.HostDownloads++
	}

	if out, err = tensor.New(Float32, m.shapes[valueIndex]); err != nil {
		return nil, fmt.Errorf("allocate deferred transpose destination: %w", err)
	}

	if err = tensor.TransposeInto(srcHost, out, dt.perm); err != nil {
		return nil, fmt.Errorf("materialize deferred transpose: %w", err)
	}

	e.storage.values[valueIndex] = out
	return out, nil
}

func (m *metalEvaluation) downloadFloat32(src *gpu.Tensor, logicalShape []int64, opName string) (out *tensor.Tensor, err error) {
	var (
		downloadTensor = src
		f32Root        *gpu.Tensor
	)

	if src.DType() != gpu.Float32 && !src.DType().IsQuantized() {
		if err = m.ensureScope(); err != nil {
			return nil, err
		}

		if downloadTensor, f32Root, err = m.acquireBufferForDType(gpu.Float32, src.Shape()); err != nil {
			return nil, fmt.Errorf("allocate Metal %s cast buffer: %w", opName, err)
		}

		defer m.releaseBuffer(f32Root)
		if err = m.scope.Cast(src, downloadTensor); err != nil {
			return nil, fmt.Errorf("encode Metal %s->float32 %s cast: %w", src.DType(), opName, err)
		}
	}

	if err = m.flush(); err != nil {
		return nil, err
	}

	var elements int64
	if elements, _, err = tensor.ValidateShape(logicalShape, Float32); err != nil {
		return nil, err
	}

	buf := make([]float32, elements)
	if downloadTensor.DType() == gpu.Float32 {
		err = downloadTensor.DownloadInto(buf)
	} else {
		err = downloadTensor.DownloadFloat32Into(buf)
	}

	if err != nil {
		return nil, fmt.Errorf("download %s: %w", opName, err)
	}

	if out, err = tensor.FromFloat32(logicalShape, buf); err != nil {
		return nil, fmt.Errorf("construct host tensor from Metal download: %w", err)
	}

	return out, nil
}

func (m *metalEvaluation) flush() (err error) {
	if m.scope == nil {
		return nil
	}

	scope := m.scope
	m.scope = nil
	if err = scope.Submit(m.ctx); err != nil {
		_ = scope.Close()
		return fmt.Errorf("submit Metal scope: %w", err)
	}

	m.stats.ScopeSubmits++
	if err = scope.Wait(m.ctx); err != nil {
		_ = scope.Close()
		return fmt.Errorf("wait Metal scope: %w", err)
	}

	if err = scope.Close(); err != nil {
		return fmt.Errorf("close Metal scope: %w", err)
	}

	clear(m.scopeLeased)
	return nil
}

func (m *metalEvaluation) valueMeta(e *evaluation, valueIndex int) (dataType DataType, shape []int64) {
	if m.values[valueIndex] != nil {
		return Float32, m.shapes[valueIndex]
	}

	if e.storage.values[valueIndex] != nil {
		return e.storage.values[valueIndex].DataType(), e.storage.values[valueIndex].Shape()
	}

	return Invalid, nil
}

func (m *metalEvaluation) shapeOf(valueIndex int) (shape []int64) {
	if m == nil || valueIndex < 0 || valueIndex >= len(m.shapes) {
		return nil
	}

	return m.shapes[valueIndex]
}

func (m *metalEvaluation) close() (err error) {
	if m == nil {
		return nil
	}

	if m.scope != nil {
		err = errors.Join(err, m.scope.Close())
		m.scope = nil
	}

	for _, view := range m.views {
		if view != nil {
			err = errors.Join(err, view.Close())
		}
	}

	m.views = nil
	for buf := range m.refs {
		delete(m.refs, buf)
		m.cache.release(buf)
	}

	return err
}
