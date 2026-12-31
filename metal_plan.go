package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

func newMetalPlan(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
	options ExecutionOptions,
) (out *metalPlan, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	var device *gpu.Device
	if options.Device == DeviceVulkan {
		device, err = gpu.OpenVulkan()
	} else {
		device, err = gpu.OpenDefault()
	}
	if err != nil {
		if errors.Is(err, gpu.ErrUnavailable) || errors.Is(err, gpu.ErrBackendUnavailable) {
			return nil, fmt.Errorf("%w: open %s device: %w", ErrUnavailable, options.Device, err)
		}

		return nil, fmt.Errorf("open %s device: %w", options.Device, err)
	}

	shared := make(map[sharedWeightKey]*gpu.Tensor)
	return newMetalPlanWithDevice(ctx, device, true, shared, values, steps, lifetimes, outputNames, options)
}

func newMetalPlanWithDevice(
	ctx context.Context,
	device *gpu.Device,
	ownedDevice bool,
	sharedWeights map[sharedWeightKey]*gpu.Tensor,
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
	options ExecutionOptions,
) (out *metalPlan, err error) {
	if err = ctx.Err(); err != nil {
		if ownedDevice && device != nil {
			_ = device.Close()
		}

		return nil, err
	}

	var p metalPlan
	p.device = device
	p.ownedDevice = ownedDevice
	p.sharedWeights = sharedWeights
	p.options = options
	p.weights = make(map[int]*gpu.Tensor)
	p.transposedWeights = make(map[int]*gpu.Tensor)
	p.foldedConvs = make(map[int]foldedConv)
	p.foldedBNStep = make(map[int]int)
	p.fusedTransposeStep = make(map[int]fusedTransposeInfo)
	p.fusedMatMulStep = make(map[int]int)
	p.fusedConvAct = make(map[int]fusedConvActInfo)
	p.fusedConvActStep = make(map[int]int)
	p.fusedLNChFirst = make(map[int]fusedLNChFirstInfo)
	p.fusedLNChFirstSkip = make(map[int]int)
	p.fusedLNChFirstFinal = make(map[int]int)
	p.fusedSDPA = make(map[int]fusedSDPAInfo)
	p.fusedSDPASkip = make(map[int]int)
	p.fusedSDPAFinal = make(map[int]int)
	p.fusedSDPATransposeSkip = make(map[int]int)
	p.fusedSDPATransposeRewrite = make(map[int][]int64)
	p.fusedSDPAPreSkip = make(map[int]int)
	p.fusedLinear = make(map[int]fusedLinearInfo)
	p.fusedLinearSkip = make(map[int]int)
	p.fusedLinearFinal = make(map[int]int)
	p.fusedAddLN = make(map[int]fusedAddLNInfo)
	p.fusedAddLNFinal = make(map[int]int)
	p.fusedLayerScale = make(map[int]fusedLayerScaleInfo)
	p.fusedLayerScaleSkip = make(map[int]int)
	p.fusedLayerScaleFinal = make(map[int]int)
	p.fusedSplitQKV = make(map[int]fusedSplitQKVInfo)
	p.fusedSplitQKVSkip = make(map[int]int)
	p.fusedSplitQKVFinal = make(map[int]fusedSplitQKVOut)
	p.fusedGridSample = make(map[int]fusedGridSampleInfo)
	p.fusedGridSampleSkip = make(map[int]int)
	p.fusedGridSampleFinal = make(map[int]int)
	p.fusedGridSampleAffineSkip = make(map[int]int)
	p.fusedInvSigAddSig = make(map[int]fusedInvSigAddSigInfo)
	p.fusedInvSigAddSigSkip = make(map[int]int)
	p.fusedInvSigAddSigFinal = make(map[int]int)
	p.fusedQDQSkip = make(map[int]fusedQDQInfo)
	p.fusedQDQFinal = make(map[int]fusedQDQInfo)
	p.dynQuantSteps = make(map[int]bool)
	p.dynQuantMatMulWeights = make(map[int]dynamicQuantGPUWeight)
	p.dynQuantConvWeights = make(map[int]dynamicQuantGPUWeight)
	p.fusedGatherDQSkip = make(map[int]fusedGatherDQInfo)
	p.fusedGatherDQFinal = make(map[int]fusedGatherDQInfo)
	p.scalarFloat32Constants = make(map[int]float32)
	p.stats = GPUStats{
		Active:              true,
		WeightPrecision:     options.WeightPrecision,
		ActivationPrecision: options.ActivationPrecision,
	}
	if device != nil {
		p.stats = gpuStatsWithDeviceInfo(p.stats, device.Info())
	}

	if err = p.uploadConstants(ctx, values, steps, lifetimes, outputNames); err != nil {
		_ = p.close()
		return nil, err
	}

	p.shapeMemo = computeShapeMemoPlan(values, steps, outputNames, p.fusedGatherDQSkip)
	return &p, nil
}

type sharedWeightKey struct {
	constant   *graph.Constant
	dtype      gpu.DType
	transposed bool
}

type foldedConv struct {
	weights *gpu.Tensor
	bias    *gpu.Tensor
}

type fusedTransposeInfo struct {
	matMulStepIndex int
	inputIndex      int
	outputIndex     int
	requiresRank2   bool
}

// metalPlan owns the immutable Metal device handle and pre-uploaded constant
// weights shared across sessions of one loaded Model.
type metalPlan struct {
	device                    *gpu.Device
	ownedDevice               bool
	sharedWeights             map[sharedWeightKey]*gpu.Tensor
	options                   ExecutionOptions
	weights                   map[int]*gpu.Tensor
	transposedWeights         map[int]*gpu.Tensor
	foldedConvs               map[int]foldedConv
	foldedBNStep              map[int]int
	fusedTransposeStep        map[int]fusedTransposeInfo
	fusedMatMulStep           map[int]int
	fusedConvAct              map[int]fusedConvActInfo
	fusedConvActStep          map[int]int
	fusedLNChFirst            map[int]fusedLNChFirstInfo
	fusedLNChFirstSkip        map[int]int
	fusedLNChFirstFinal       map[int]int
	fusedSDPA                 map[int]fusedSDPAInfo
	fusedSDPASkip             map[int]int
	fusedSDPAFinal            map[int]int
	fusedSDPATransposeSkip    map[int]int
	fusedSDPATransposeRewrite map[int][]int64
	fusedSDPAPreSkip          map[int]int
	fusedLinear               map[int]fusedLinearInfo
	fusedLinearSkip           map[int]int
	fusedLinearFinal          map[int]int
	fusedAddLN                map[int]fusedAddLNInfo
	fusedAddLNFinal           map[int]int
	fusedLayerScale           map[int]fusedLayerScaleInfo
	fusedLayerScaleSkip       map[int]int
	fusedLayerScaleFinal      map[int]int
	fusedSplitQKV             map[int]fusedSplitQKVInfo
	fusedSplitQKVSkip         map[int]int
	fusedSplitQKVFinal        map[int]fusedSplitQKVOut
	fusedGridSample           map[int]fusedGridSampleInfo
	fusedGridSampleSkip       map[int]int
	fusedGridSampleFinal      map[int]int
	fusedGridSampleAffineSkip map[int]int
	fusedInvSigAddSig         map[int]fusedInvSigAddSigInfo
	fusedInvSigAddSigSkip     map[int]int
	fusedInvSigAddSigFinal    map[int]int
	fusedQDQSkip              map[int]fusedQDQInfo
	fusedQDQFinal             map[int]fusedQDQInfo
	dynQuantSteps             map[int]bool
	dynQuantMatMulWeights     map[int]dynamicQuantGPUWeight
	dynQuantConvWeights       map[int]dynamicQuantGPUWeight
	fusedGatherDQSkip         map[int]fusedGatherDQInfo
	fusedGatherDQFinal        map[int]fusedGatherDQInfo
	scalarFloat32Constants    map[int]float32
	activationNeedsFloat32    []bool
	stepNeedsFloat32          map[int]bool
	allConsumersCPUOnly       []bool
	shapeMemo                 shapeMemoPlan
	stats                     GPUStats
}

func (p *metalPlan) uploadConstants(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) (err error) {
	var (
		constants         = make([]*graph.Constant, len(values))
		allConstants      = make([]*graph.Constant, len(values))
		convStepsByOutput = make(map[int]operators.Step)
		usedGeneral       = make([]bool, len(values))
		usedTransposed    = make([]bool, len(values))
		needsFloat32      = make([]bool, len(values))
		reducedEligible   = make([]bool, len(values))
	)

	for index, value := range values {
		if err = ctx.Err(); err != nil {
			return err
		}

		if !value.Input && value.Producer < 0 && value.Default != nil {
			allConstants[index] = value.Default
			if value.Default.DataType() == Float32 {
				constants[index] = value.Default
			}
		}
	}

	for _, step := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if step.Operator == "Constant" && step.Constant != nil {
			allConstants[step.Outputs[0]] = step.Constant
			if step.Constant.DataType() == Float32 {
				constants[step.Outputs[0]] = step.Constant
			}

			continue
		}

		if step.Operator == "Conv" && len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
			convStepsByOutput[step.Outputs[0]] = step
		}
	}

	for index, constant := range constants {
		if err = ctx.Err(); err != nil {
			return err
		}

		if constant != nil && (constant.Rank() == 0 || (constant.Rank() == 1 && constant.Len() == 1)) {
			var vals []float32
			if vals, err = constant.Float32Values(); err != nil {
				return fmt.Errorf("read scalar constant %q: %w", values[index].Name, err)
			}

			if len(vals) == 1 {
				p.scalarFloat32Constants[index] = vals[0]
			}
		}
	}

	if err = p.foldConvBatchNorm(ctx, values, steps, lifetimes, outputNames, constants, convStepsByOutput); err != nil {
		return err
	}

	if err = p.detectFusedTransposeMatMul(ctx, values, steps, lifetimes, outputNames); err != nil {
		return err
	}

	if err = p.detectFusedQDQ(ctx, values, steps, allConstants, lifetimes, outputNames); err != nil {
		return err
	}

	if err = p.detectDynamicQuantMetal(ctx, values, steps, allConstants, outputNames); err != nil {
		return err
	}

	if err = p.detectFusedGatherDQ(ctx, values, steps, allConstants, lifetimes, outputNames); err != nil {
		return err
	}

	for _, step := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if step.Operator == "Constant" {
			continue
		}

		if step.Operator == "QuantizeLinear" {
			if _, fused := p.fusedQDQSkip[step.Index]; fused {
				if input := step.Inputs[0]; input >= 0 {
					usedGeneral[input] = true
					if p.options.ActivationPrecision != ActivationFloat16 {
						needsFloat32[input] = true
					}
				}

				continue
			}
		}

		if step.Operator == "DequantizeLinear" {
			if _, fused := p.fusedQDQFinal[step.Index]; fused {
				continue
			}

			if _, fused := p.fusedGatherDQFinal[step.Index]; fused {
				continue
			}
		}

		if step.Operator == "Gather" {
			if _, fused := p.fusedGatherDQSkip[step.Index]; fused {
				continue
			}
		}

		if step.Operator == "DynamicQuantizeLinear" {
			if p.dynQuantSteps[step.Index] {
				if input := step.Inputs[0]; input >= 0 {
					usedGeneral[input] = true
					needsFloat32[input] = true
				}

				continue
			}
		}

		if step.Operator == "BatchNormalization" {
			if _, folded := p.foldedBNStep[step.Index]; folded {
				continue
			}
		}

		if step.Operator == "Conv" {
			if _, folded := p.foldedConvs[step.Index]; folded {
				if input := step.Inputs[0]; input >= 0 {
					usedGeneral[input] = true
					needsFloat32[input] = true
				}

				continue
			}
		}

		if step.Operator == "Transpose" {
			if _, fused := p.fusedTransposeStep[step.Index]; fused {
				continue
			}
		}

		if step.Operator == "MatMul" {
			if trStepIdx, fused := p.fusedMatMulStep[step.Index]; fused {
				if left := step.Inputs[0]; left >= 0 {
					usedGeneral[left] = true
					if p.options.ActivationPrecision != ActivationFloat16 {
						needsFloat32[left] = true
					}
				}

				if right := p.fusedTransposeStep[trStepIdx].inputIndex; right >= 0 {
					usedGeneral[right] = true
					if constants[right] != nil && constants[right].Rank() >= 2 && constants[right].Rank() <= 6 {
						reducedEligible[right] = true
					} else if p.options.ActivationPrecision != ActivationFloat16 {
						needsFloat32[right] = true
					}
				}

				continue
			}
		}

		p.classifyStepInputs(step, constants, usedGeneral, usedTransposed, needsFloat32, reducedEligible)
	}

	if p.options.WeightPrecision != WeightFloat32 || p.options.ActivationPrecision == ActivationFloat16 {
		markDETRLayerNormWeightsFloat32(steps, constants, needsFloat32)
	}

	if p.options.ActivationPrecision == ActivationFloat16 {
		constFP16Eligible := computeConstFP16Eligible(constants, usedGeneral, needsFloat32)
		p.activationNeedsFloat32, p.stepNeedsFloat32 = p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, outputNames, constFP16Eligible)
		for index, need := range p.activationNeedsFloat32 {
			if need {
				needsFloat32[index] = true
			}
		}
	} else if p.options.WeightPrecision != WeightFloat32 {
		p.markDETRWeightNeedsFloat32(values, steps, constants, outputNames, needsFloat32)
	}

	for index, constant := range constants {
		if err = ctx.Err(); err != nil {
			return err
		}

		if constant == nil || constant.DataType() != Float32 || (!usedGeneral[index] && !usedTransposed[index]) {
			continue
		}

		shape := constant.Borrow().Shape()
		uploadShape := shape
		if len(shape) == 0 {
			uploadShape = []int64{1}
		} else if !validGPUShape(shape) {
			continue
		}

		var hostValues []float32
		if hostValues, err = constant.Float32Values(); err != nil {
			return fmt.Errorf("read constant %q for Metal upload: %w", values[index].Name, err)
		}

		if usedGeneral[index] {
			dtype := gpu.Float32
			if p.options.ActivationPrecision == ActivationFloat16 && !needsFloat32[index] && !hasFloat16OverflowValue(hostValues) && len(uploadShape) >= 1 && len(uploadShape) <= 6 {
				dtype = gpu.Float16
			} else if p.options.WeightPrecision != WeightFloat32 && reducedEligible[index] && !needsFloat32[index] && len(shape) >= 1 && len(shape) <= 6 {
				dtype = p.options.WeightPrecision.gpuDType()
			}

			key := sharedWeightKey{constant: constant, dtype: dtype, transposed: false}
			if cached, ok := p.sharedWeights[key]; ok {
				p.weights[index] = cached
			} else {
				var weight *gpu.Tensor
				if weight, err = p.uploadTensor(uploadShape, dtype, hostValues); err != nil {
					return fmt.Errorf("upload Metal weight %q: %w", values[index].Name, err)
				}

				if p.sharedWeights != nil {
					p.sharedWeights[key] = weight
				}

				p.weights[index] = weight
				p.recordWeight(weight, uint64(len(hostValues))*4)
			}
		}

		if usedTransposed[index] {
			dtype := p.options.WeightPrecision.gpuDType()
			if needsFloat32[index] {
				dtype = gpu.Float32
			}
			key := sharedWeightKey{constant: constant, dtype: dtype, transposed: true}
			if cached, ok := p.sharedWeights[key]; ok {
				p.transposedWeights[index] = cached
			} else {
				transposed := transposeFloat32Matrix(hostValues, shape[0], shape[1])
				transposedShape := []int64{shape[1], shape[0]}

				var weightT *gpu.Tensor
				if weightT, err = p.uploadTensor(transposedShape, dtype, transposed); err != nil {
					return fmt.Errorf("upload pre-transposed Metal weight %q: %w", values[index].Name, err)
				}

				if p.sharedWeights != nil {
					p.sharedWeights[key] = weightT
				}

				p.transposedWeights[index] = weightT
				p.recordWeight(weightT, uint64(len(transposed))*4)
			}
		}
	}

	if err = p.detectPhaseBFusions(ctx, values, steps, constants, lifetimes, outputNames); err != nil {
		return err
	}

	p.allConsumersCPUOnly = computeAllConsumersCPUOnlyWithFusions(values, steps, outputNames, p.fusedQDQSkip, p.dynQuantSteps)
	return nil
}

func (p *metalPlan) foldConvBatchNorm(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
	constants []*graph.Constant,
	convStepsByOutput map[int]operators.Step,
) (err error) {
	if lifetimes == nil || len(convStepsByOutput) == 0 {
		return nil
	}

	for _, bnStep := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if bnStep.Operator != "BatchNormalization" || len(bnStep.Inputs) != 5 || len(bnStep.Outputs) == 0 || bnStep.Outputs[0] < 0 {
			continue
		}

		if len(bnStep.Outputs) > 1 && bnStep.Outputs[1] >= 0 {
			continue
		}

		convOut := bnStep.Inputs[0]
		if convOut < 0 || convOut >= len(values) || convOut >= len(lifetimes.consumers) {
			continue
		}

		convStep, hasConv := convStepsByOutput[convOut]
		if !hasConv || len(convStep.Inputs) < 2 || convStep.Inputs[1] < 0 {
			continue
		}

		if _, isOutput := outputNames[values[convOut].Name]; isOutput {
			continue
		}

		if lifetimes.consumers[convOut] != 1 || lifetimes.owners[convOut] != convOut || lifetimes.pinned[convOut] {
			continue
		}

		if err = p.tryFoldPair(values, convStep, bnStep, constants); err != nil {
			return err
		}
	}

	return nil
}

func (p *metalPlan) tryFoldPair(
	values []operators.Value,
	convStep operators.Step,
	bnStep operators.Step,
	constants []*graph.Constant,
) (err error) {
	epsilon := float64(bnStep.CNN.Epsilon)
	if !(epsilon >= 0 && epsilon <= math.MaxFloat32) {
		return nil
	}

	wIdx := convStep.Inputs[1]
	wConst := constants[wIdx]
	if wConst == nil {
		return nil
	}

	wShape := wConst.Borrow().Shape()
	if len(wShape) != 4 || !validGPUShape(wShape) {
		return nil
	}

	outChannels := wShape[0]
	var (
		hasBias = len(convStep.Inputs) > 2 && convStep.Inputs[2] >= 0
		bConst  *graph.Constant
	)

	if hasBias {
		bConst = constants[convStep.Inputs[2]]
		if bConst == nil {
			return nil
		}

		bShape := bConst.Borrow().Shape()
		if len(bShape) != 1 || bShape[0] != outChannels {
			return nil
		}
	}

	var bnConsts [4]*graph.Constant
	for slot := range 4 {
		idx := bnStep.Inputs[1+slot]
		if idx < 0 || constants[idx] == nil {
			return nil
		}

		paramShape := constants[idx].Borrow().Shape()
		if len(paramShape) != 1 || paramShape[0] != outChannels {
			return nil
		}

		bnConsts[slot] = constants[idx]
	}

	var (
		wValues     []float32
		bValues     []float32
		scaleValues []float32
		bnBias      []float32
		meanValues  []float32
		varValues   []float32
	)

	if wValues, err = wConst.Float32Values(); err != nil {
		return fmt.Errorf("read Conv weight %q for folding: %w", values[wIdx].Name, err)
	}

	if hasBias {
		if bValues, err = bConst.Float32Values(); err != nil {
			return fmt.Errorf("read Conv bias %q for folding: %w", values[convStep.Inputs[2]].Name, err)
		}
	}

	if scaleValues, err = bnConsts[0].Float32Values(); err != nil {
		return fmt.Errorf("read BatchNormalization scale %q for folding: %w", values[bnStep.Inputs[1]].Name, err)
	}

	if bnBias, err = bnConsts[1].Float32Values(); err != nil {
		return fmt.Errorf("read BatchNormalization bias %q for folding: %w", values[bnStep.Inputs[2]].Name, err)
	}

	if meanValues, err = bnConsts[2].Float32Values(); err != nil {
		return fmt.Errorf("read BatchNormalization mean %q for folding: %w", values[bnStep.Inputs[3]].Name, err)
	}

	if varValues, err = bnConsts[3].Float32Values(); err != nil {
		return fmt.Errorf("read BatchNormalization variance %q for folding: %w", values[bnStep.Inputs[4]].Name, err)
	}

	mCount := int(outChannels)
	factors := make([]float64, mCount)
	for m := range mCount {
		denom := float64(varValues[m]) + epsilon
		if !(denom > 0) || math.IsNaN(denom) || math.IsInf(denom, 0) {
			return nil
		}

		factor := float64(scaleValues[m]) / math.Sqrt(denom)
		if math.IsNaN(factor) || math.IsInf(factor, 0) {
			return nil
		}

		factors[m] = factor
	}

	perChannel := len(wValues) / mCount
	foldedWeights := make([]float32, len(wValues))
	foldedBias := make([]float32, mCount)
	for m := range mCount {
		factor := factors[m]
		base := m * perChannel
		for j := range perChannel {
			foldedWeights[base+j] = float32(float64(wValues[base+j]) * factor)
		}

		var convBias float64
		if hasBias {
			convBias = float64(bValues[m])
		}

		foldedBias[m] = float32((convBias-float64(meanValues[m]))*factor + float64(bnBias[m]))
	}

	dtype := p.options.WeightPrecision.gpuDType()
	var (
		wTensor *gpu.Tensor
		bTensor *gpu.Tensor
	)

	if wTensor, err = p.uploadTensor(wShape, dtype, foldedWeights); err != nil {
		return fmt.Errorf("upload folded Metal Conv weight %q: %w", values[wIdx].Name, err)
	}

	if bTensor, err = p.uploadTensor([]int64{outChannels}, dtype, foldedBias); err != nil {
		_ = wTensor.Close()
		return fmt.Errorf("upload folded Metal Conv bias for %q: %w", values[convStep.Outputs[0]].Name, err)
	}

	p.foldedConvs[convStep.Index] = foldedConv{
		weights: wTensor,
		bias:    bTensor,
	}
	p.foldedBNStep[bnStep.Index] = convStep.Index
	p.recordWeight(wTensor, uint64(len(foldedWeights))*4)
	p.recordWeight(bTensor, uint64(len(foldedBias))*4)
	return nil
}

func (p *metalPlan) detectFusedTransposeMatMul(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) (err error) {
	if lifetimes == nil {
		return nil
	}

	transposeByOutput := make(map[int]operators.Step)
	for _, step := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if step.Operator == "Transpose" && len(step.Inputs) == 1 && step.Inputs[0] >= 0 && len(step.Outputs) == 1 && step.Outputs[0] >= 0 {
			transposeByOutput[step.Outputs[0]] = step
		}
	}

	if len(transposeByOutput) == 0 {
		return nil
	}

	for _, mmStep := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if mmStep.Operator != "MatMul" || len(mmStep.Inputs) != 2 || mmStep.Inputs[0] < 0 || mmStep.Inputs[1] < 0 {
			continue
		}

		leftIdx, btIdx := mmStep.Inputs[0], mmStep.Inputs[1]
		if leftIdx == btIdx || btIdx >= len(values) || btIdx >= len(lifetimes.consumers) {
			continue
		}

		trStep, hasTr := transposeByOutput[btIdx]
		if !hasTr {
			continue
		}

		if _, isOutput := outputNames[values[btIdx].Name]; isOutput {
			continue
		}

		if lifetimes.consumers[btIdx] != 1 || lifetimes.owners[btIdx] != btIdx || lifetimes.pinned[btIdx] {
			continue
		}

		bIdx := trStep.Inputs[0]
		if bIdx < 0 || bIdx >= len(values) || leftIdx >= len(values) {
			continue
		}

		leftInfo := values[leftIdx].Info
		if leftInfo.DataType != Invalid && leftInfo.DataType != Float32 {
			continue
		}

		if leftInfo.ShapeKnown && (len(leftInfo.Dimensions) < 2 || len(leftInfo.Dimensions) > 6) {
			continue
		}

		bInfo := values[bIdx].Info
		if bInfo.DataType != Invalid && bInfo.DataType != Float32 {
			continue
		}

		if bInfo.ShapeKnown && (len(bInfo.Dimensions) < 2 || len(bInfo.Dimensions) > 6) {
			continue
		}

		var requiresRank2 bool
		if trStep.PermutationSet {
			if len(trStep.Permutation) > 6 || !isLastTwoAxesSwap(trStep.Permutation) {
				continue
			}

			if bInfo.ShapeKnown && len(bInfo.Dimensions) != len(trStep.Permutation) {
				continue
			}
		} else {
			requiresRank2 = true
			if bInfo.ShapeKnown && len(bInfo.Dimensions) != 2 {
				continue
			}
		}

		p.fusedTransposeStep[trStep.Index] = fusedTransposeInfo{
			matMulStepIndex: mmStep.Index,
			inputIndex:      bIdx,
			outputIndex:     btIdx,
			requiresRank2:   requiresRank2,
		}
		p.fusedMatMulStep[mmStep.Index] = trStep.Index
	}

	return nil
}

func isLastTwoAxesSwap(perm []int64) (ok bool) {
	rank := len(perm)
	if rank < 2 {
		return false
	}

	for axis := range rank - 2 {
		if perm[axis] != int64(axis) {
			return false
		}
	}

	return perm[rank-2] == int64(rank-1) && perm[rank-1] == int64(rank-2)
}

func (p *metalPlan) classifyStepInputs(
	step operators.Step,
	constants []*graph.Constant,
	usedGeneral []bool,
	usedTransposed []bool,
	needsFloat32 []bool,
	reducedEligible []bool,
) {
	fp16Act := p.options.ActivationPrecision == ActivationFloat16
	switch step.Operator {
	case "MatMul":
		if left := step.Inputs[0]; left >= 0 {
			usedGeneral[left] = true
			if !fp16Act {
				needsFloat32[left] = true
			}
		}

		if right := step.Inputs[1]; right >= 0 {
			if constants[right] != nil && constants[right].Rank() == 2 && validGPUShape(constants[right].Borrow().Shape()) {
				usedTransposed[right] = true
			} else {
				usedGeneral[right] = true
				if constants[right] != nil && constants[right].Rank() >= 2 && constants[right].Rank() <= 6 {
					reducedEligible[right] = true
				} else if !fp16Act {
					needsFloat32[right] = true
				}
			}
		}
	case "Gemm":
		gemmNeedsF32 := !fp16Act || (step.Gemm.TransposeA && !step.Gemm.TransposeB)
		if left := step.Inputs[0]; left >= 0 {
			usedGeneral[left] = true
			if gemmNeedsF32 {
				needsFloat32[left] = true
			}
		}

		if right := step.Inputs[1]; right >= 0 {
			if !step.Gemm.TransposeA && !step.Gemm.TransposeB && constants[right] != nil && constants[right].Rank() == 2 && validGPUShape(constants[right].Borrow().Shape()) {
				usedTransposed[right] = true
			} else {
				usedGeneral[right] = true
				if constants[right] != nil && constants[right].Rank() == 2 {
					reducedEligible[right] = true
				} else if gemmNeedsF32 {
					needsFloat32[right] = true
				}
			}
		}

		if len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
			bias := step.Inputs[2]
			usedGeneral[bias] = true
			if gemmNeedsF32 {
				needsFloat32[bias] = true
			}
		}
	case "Add", "Sub", "Mul", "Div":
		if left := step.Inputs[0]; left >= 0 {
			usedGeneral[left] = true
			if !fp16Act {
				needsFloat32[left] = true
			}
		}

		if right := step.Inputs[1]; right >= 0 {
			usedGeneral[right] = true
			if !fp16Act {
				needsFloat32[right] = true
			}
		}
	case "Relu", "LeakyRelu", "Sigmoid", "Tanh", "Gelu", "Silu", "Sqrt", "Abs", "Exp", "Erf", "Softmax", "Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze",
		"MaxPool", "AveragePool", "GlobalAveragePool":
		if input := step.Inputs[0]; input >= 0 {
			usedGeneral[input] = true
			if !fp16Act {
				needsFloat32[input] = true
			}
		}
	case "Clip":
		if input := step.Inputs[0]; input >= 0 {
			usedGeneral[input] = true
			if !fp16Act {
				needsFloat32[input] = true
			}
		}
	case "Cast":
		if step.CastTo == Float32 && step.Inputs[0] >= 0 {
			input := step.Inputs[0]
			usedGeneral[input] = true
			if !fp16Act {
				needsFloat32[input] = true
			}
		}
	case "Conv", "ConvTranspose":
		if input := step.Inputs[0]; input >= 0 {
			usedGeneral[input] = true
			if !fp16Act {
				needsFloat32[input] = true
			}
		}

		if weights := step.Inputs[1]; weights >= 0 {
			usedGeneral[weights] = true
			if constants[weights] != nil && (constants[weights].Rank() == 3 || constants[weights].Rank() == 4) {
				reducedEligible[weights] = true
			} else if !fp16Act {
				needsFloat32[weights] = true
			}
		}

		if len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
			bias := step.Inputs[2]
			usedGeneral[bias] = true
			if constants[bias] != nil && constants[bias].Rank() == 1 {
				reducedEligible[bias] = true
			} else if !fp16Act {
				needsFloat32[bias] = true
			}
		}
	case "BatchNormalization":
		for slot, input := range step.Inputs {
			if input >= 0 {
				usedGeneral[input] = true
				if slot > 0 || !fp16Act {
					needsFloat32[input] = true
				}
			}
		}
	case "Concat":
		for _, input := range step.Inputs {
			if input >= 0 {
				usedGeneral[input] = true
				if !fp16Act {
					needsFloat32[input] = true
				}
			}
		}
	case "LayerNormalization":
		if input := step.Inputs[0]; input >= 0 {
			usedGeneral[input] = true
			if !fp16Act {
				needsFloat32[input] = true
			}
		}

		if scale := step.Inputs[1]; scale >= 0 {
			usedGeneral[scale] = true
			if constants[scale] != nil && constants[scale].Rank() == 1 {
				reducedEligible[scale] = true
			} else if !fp16Act {
				needsFloat32[scale] = true
			}
		}

		if len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
			bias := step.Inputs[2]
			usedGeneral[bias] = true
			if constants[bias] != nil && constants[bias].Rank() == 1 {
				reducedEligible[bias] = true
			} else if !fp16Act {
				needsFloat32[bias] = true
			}
		}
	case "Gather":
		if step.Inputs[0] >= 0 {
			data := step.Inputs[0]
			usedGeneral[data] = true
			if step.Axis == 0 && constants[data] != nil && constants[data].Rank() == 2 {
				reducedEligible[data] = true
			} else if !fp16Act {
				needsFloat32[data] = true
			}
		}
	case "Expand", "Split", "ReduceMean", "ReduceSum", "Pow", "Resize", "Slice":
		if len(step.Inputs) > 0 && step.Inputs[0] >= 0 {
			usedGeneral[step.Inputs[0]] = true
			if !fp16Act {
				needsFloat32[step.Inputs[0]] = true
			}
		}
	}
}

func (p *metalPlan) uploadTensor(shape []int64, dtype gpu.DType, values []float32) (out *gpu.Tensor, err error) {
	if out, err = p.device.NewTensorWithDType(shape, dtype); err != nil {
		return nil, err
	}

	if err = out.UploadFloat32As(values); err != nil {
		_ = out.Close()
		return nil, err
	}

	return out, nil
}

func (p *metalPlan) recordWeight(weight *gpu.Tensor, fp32Bytes uint64) {
	p.stats.WeightTensors++
	p.stats.WeightBytes += weight.Bytes()
	p.stats.FP32EquivalentWeightBytes += fp32Bytes
	if weight.DType() != gpu.Float32 {
		p.stats.ReducedPrecisionTensors++
	}
}

func (p *metalPlan) close() (err error) {
	if p == nil {
		return nil
	}

	if p.sharedWeights == nil {
		for index, weight := range p.weights {
			if weight != nil {
				err = errors.Join(err, weight.Close())
			}

			delete(p.weights, index)
		}

		for index, weight := range p.transposedWeights {
			if weight != nil {
				err = errors.Join(err, weight.Close())
			}

			delete(p.transposedWeights, index)
		}
	} else {
		clear(p.weights)
		clear(p.transposedWeights)
		if p.ownedDevice {
			for key, weight := range p.sharedWeights {
				if weight != nil {
					err = errors.Join(err, weight.Close())
				}

				delete(p.sharedWeights, key)
			}
		}
	}

	for index, folded := range p.foldedConvs {
		if folded.weights != nil {
			err = errors.Join(err, folded.weights.Close())
		}

		if folded.bias != nil {
			err = errors.Join(err, folded.bias.Close())
		}

		delete(p.foldedConvs, index)
	}

	for index, ln := range p.fusedLNChFirst {
		if ln.weight != nil {
			err = errors.Join(err, ln.weight.Close())
		}

		if ln.bias != nil {
			err = errors.Join(err, ln.bias.Close())
		}

		delete(p.fusedLNChFirst, index)
	}

	for index, weight := range p.dynQuantMatMulWeights {
		if weight.weight != nil {
			err = errors.Join(err, weight.weight.Close())
		}

		delete(p.dynQuantMatMulWeights, index)
	}

	for index, weight := range p.dynQuantConvWeights {
		if weight.weight != nil {
			err = errors.Join(err, weight.weight.Close())
		}

		delete(p.dynQuantConvWeights, index)
	}

	for index, info := range p.fusedGatherDQSkip {
		if info.table != nil {
			err = errors.Join(err, info.table.Close())
		}

		delete(p.fusedGatherDQSkip, index)
	}

	for index, info := range p.fusedSplitQKV {
		if info.bias != nil {
			err = errors.Join(err, info.bias.Close())
		}
		if info.biasF32 != nil && info.biasF32 != info.bias {
			err = errors.Join(err, info.biasF32.Close())
		}

		delete(p.fusedSplitQKV, index)
	}

	if p.ownedDevice && p.device != nil {
		err = errors.Join(err, p.device.Close())
	}

	p.device = nil
	return err
}

func positiveShape(shape []int64) (ok bool) {
	if len(shape) == 0 {
		return false
	}

	for _, dimension := range shape {
		if dimension <= 0 {
			return false
		}
	}

	return true
}

func validGPUShape(shape []int64) (ok bool) {
	if !positiveShape(shape) {
		return false
	}

	count := int64(1)
	for _, dimension := range shape {
		if dimension > math.MaxUint32/count {
			return false
		}

		count *= dimension
	}

	return true
}

const float16MaxFinite = 65504.0

func isFloat16OverflowFinite(v float32) (overflow bool) {
	f := float64(v)
	return !math.IsNaN(f) && !math.IsInf(f, 0) && math.Abs(f) > float16MaxFinite
}

func hasFloat16OverflowValue(values []float32) (overflow bool) {
	for _, v := range values {
		if isFloat16OverflowFinite(v) {
			return true
		}
	}

	return false
}

func (p *metalPlan) computeActivationFloat32Needs(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
) (needs []bool, stepNeeds map[int]bool) {
	return p.computeActivationFloat32NeedsWithOutputs(values, steps, constants, nil, nil)
}

func (p *metalPlan) computeActivationFloat32NeedsWithOutputs(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	outputNames map[string]int,
	constFP16Eligible []bool,
) (needs []bool, stepNeeds map[int]bool) {
	needs = make([]bool, len(values))
	extremeFloat32 := make([]bool, len(values))
	int32Range := make([]bool, len(values))

	isConstFP16 := func(idx int) bool {
		if idx < 0 {
			return false
		}

		if idx < len(constFP16Eligible) && constFP16Eligible[idx] {
			return true
		}

		return p.weights != nil && p.weights[idx] != nil && p.weights[idx].DType() == gpu.Float16
	}

	for idx, constant := range constants {
		if constant == nil || constant.DataType() != Float32 {
			continue
		}

		if vals, err := constant.Float32Values(); err == nil && hasFloat16OverflowValue(vals) {
			extremeFloat32[idx] = true
			needs[idx] = true
		}
	}

	markStepFloat32 := func(step operators.Step) {
		if stepNeeds == nil {
			stepNeeds = make(map[int]bool)
		}

		stepNeeds[step.Index] = true
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(needs) {
				needs[inIdx] = true
			}
		}

		if step.Operator == "MatMul" && p.fusedMatMulStep != nil {
			if trStepIdx, fused := p.fusedMatMulStep[step.Index]; fused {
				if trInfo, ok := p.fusedTransposeStep[trStepIdx]; ok && trInfo.inputIndex >= 0 && trInfo.inputIndex < len(needs) {
					needs[trInfo.inputIndex] = true
				}
			}
		}
	}

	for _, step := range steps {
		switch step.Operator {
		case "Constant", "Shape", "Size":
			continue
		case "ConstantOfShape":
			if step.FillType == Float32 && isFloat16OverflowFinite(step.FillFloat32) && len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
				outIdx := step.Outputs[0]
				extremeFloat32[outIdx] = true
				needs[outIdx] = true
			}

			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
				}
			}
		case "MatMulInteger", "ConvInteger":
			if len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
				int32Range[step.Outputs[0]] = true
			}

			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
				}
			}
		case "BatchNormalization":
			if _, folded := p.foldedBNStep[step.Index]; folded {
				continue
			}

			for slot := 1; slot < len(step.Inputs); slot++ {
				if idx := step.Inputs[slot]; idx >= 0 {
					needs[idx] = true
				}
			}
		case "Conv":
			if _, folded := p.foldedConvs[step.Index]; folded {
				continue
			}

			wIdx := step.Inputs[1]
			wFP16 := isConstFP16(wIdx)
			if !wFP16 {
				for _, idx := range step.Inputs {
					if idx >= 0 {
						needs[idx] = true
					}
				}
			} else if len(step.Inputs) > 2 && step.Inputs[2] >= 0 && (step.Inputs[2] >= len(constants) || constants[step.Inputs[2]] == nil) && (p.weights == nil || p.weights[step.Inputs[2]] == nil) {
				needs[step.Inputs[2]] = true
			}
		case "ConvTranspose":
			wIdx := step.Inputs[1]
			wFP16 := isConstFP16(wIdx)
			bFP16 := len(step.Inputs) <= 2 || step.Inputs[2] < 0 || isConstFP16(step.Inputs[2])
			if !wFP16 || !bFP16 {
				for _, idx := range step.Inputs {
					if idx >= 0 {
						needs[idx] = true
					}
				}
			}
		case "QuantizeLinear":
			if _, fused := p.fusedQDQSkip[step.Index]; fused {
				continue
			}

			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
				}
			}
		case "DequantizeLinear":
			if _, fused := p.fusedQDQFinal[step.Index]; fused {
				continue
			}

			if _, fused := p.fusedGatherDQFinal[step.Index]; fused {
				continue
			}

			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
				}
			}
		case "DynamicQuantizeLinear":
			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
				}
			}
		case "Mul", "Div", "Sub":
			hasExtreme := false
			hasInt32 := false
			for _, idx := range step.Inputs {
				if idx >= 0 {
					if extremeFloat32[idx] {
						hasExtreme = true
					}

					if int32Range[idx] {
						hasInt32 = true
					}
				}
			}

			if hasExtreme {
				markStepFloat32(step)
				if len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
					extremeFloat32[step.Outputs[0]] = true
					needs[step.Outputs[0]] = true
				}
			} else if hasInt32 && (step.Operator == "Mul" || step.Operator == "Div") {
				markStepFloat32(step)
			}
		case "Add":
			if len(step.Inputs) == 2 && step.Inputs[0] >= 0 && step.Inputs[1] >= 0 &&
				extremeFloat32[step.Inputs[0]] && extremeFloat32[step.Inputs[1]] {
				markStepFloat32(step)
				if len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
					extremeFloat32[step.Outputs[0]] = true
					needs[step.Outputs[0]] = true
				}
			}
		case "Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "Expand", "Slice", "Concat":
			hasExtreme := false
			for _, idx := range step.Inputs {
				if idx >= 0 && extremeFloat32[idx] {
					hasExtreme = true
					break
				}
			}

			if hasExtreme {
				markStepFloat32(step)
				if len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
					extremeFloat32[step.Outputs[0]] = true
					needs[step.Outputs[0]] = true
				}
			}
		case "TopK", "GridSample", "GatherElements", "Log":
			markStepFloat32(step)
		case "Relu", "LeakyRelu", "Sigmoid", "Tanh", "Gelu", "Silu", "Sqrt", "Abs", "Exp", "Erf",
			"Softmax", "LayerNormalization", "MaxPool", "AveragePool", "GlobalAveragePool",
			"Gather", "Split", "ReduceMean", "ReduceSum", "Pow", "Resize",
			"MatMul":
			continue
		case "Gemm":
			if step.Gemm.TransposeA && !step.Gemm.TransposeB {
				for _, idx := range step.Inputs {
					if idx >= 0 {
						needs[idx] = true
					}
				}
			}
		case "Clip":
			for slot := 1; slot < len(step.Inputs); slot++ {
				if idx := step.Inputs[slot]; idx >= 0 && constants[idx] == nil {
					needs[idx] = true
				}
			}
		case "Cast":
			if step.CastTo != Float32 && len(step.Inputs) > 0 && step.Inputs[0] >= 0 {
				needs[step.Inputs[0]] = true
			} else if step.CastTo == Float32 && len(step.Inputs) > 0 && step.Inputs[0] >= 0 && len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
				inIdx := step.Inputs[0]
				outIdx := step.Outputs[0]
				if int32Range[inIdx] {
					int32Range[outIdx] = true
					needs[outIdx] = true
				}

				if extremeFloat32[inIdx] {
					extremeFloat32[outIdx] = true
					needs[outIdx] = true
				}
			}
		default:
			hasExtreme := false
			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
					if extremeFloat32[idx] {
						hasExtreme = true
					}
				}
			}

			if hasExtreme {
				for _, outIdx := range step.Outputs {
					if outIdx >= 0 {
						extremeFloat32[outIdx] = true
						needs[outIdx] = true
					}
				}
			}
		}
	}

	p.markCoordDecodeTailFloat32(values, steps, constants, outputNames, markStepFloat32)
	p.markDETRPrecisionBridges(values, steps, constants, outputNames, markStepFloat32)
	p.markDynamicQuantProducersFloat32(values, steps, markStepFloat32)
	p.propagateFloat32Bridge(values, steps, constants, outputNames, &stepNeeds, markStepFloat32)

	for i := len(steps) - 1; i >= 0; i-- {
		step := steps[i]
		if len(step.Outputs) == 0 || step.Outputs[0] < 0 || !needs[step.Outputs[0]] {
			continue
		}

		switch step.Operator {
		case "Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze":
			if len(step.Inputs) > 0 && step.Inputs[0] >= 0 {
				needs[step.Inputs[0]] = true
			}
		case "Cast":
			if step.CastTo == Float32 && len(step.Inputs) > 0 && step.Inputs[0] >= 0 {
				needs[step.Inputs[0]] = true
			}
		case "Transpose":
			if _, fused := p.fusedTransposeStep[step.Index]; !fused && len(step.Inputs) > 0 && step.Inputs[0] >= 0 {
				needs[step.Inputs[0]] = true
			}
		case "Concat":
			for _, idx := range step.Inputs {
				if idx >= 0 {
					needs[idx] = true
				}
			}
		}
	}

	return needs, stepNeeds
}

func computeConstFP16Eligible(
	constants []*graph.Constant,
	usedGeneral []bool,
	needsFloat32 []bool,
) (eligible []bool) {
	eligible = make([]bool, len(constants))
	for index, constant := range constants {
		if constant == nil || constant.DataType() != Float32 || !usedGeneral[index] || needsFloat32[index] {
			continue
		}

		shape := constant.Borrow().Shape()
		uploadShape := shape
		if len(shape) == 0 {
			uploadShape = []int64{1}
		} else if !validGPUShape(shape) {
			continue
		}

		if len(uploadShape) < 1 || len(uploadShape) > 6 {
			continue
		}

		if hostValues, err := constant.Float32Values(); err == nil && !hasFloat16OverflowValue(hostValues) {
			eligible[index] = true
		}
	}

	return eligible
}

func isFloat32BridgeStep(step operators.Step, constants []*graph.Constant) (ok bool) {
	switch step.Operator {
	case "Add", "Sub", "Mul", "Div",
		"Relu", "LeakyRelu", "Sigmoid", "Tanh", "Gelu", "Silu", "Sqrt", "Abs", "Exp", "Log", "Erf", "Clip",
		"Softmax", "LayerNormalization", "BatchNormalization",
		"MaxPool", "AveragePool", "GlobalAveragePool",
		"Concat", "Split", "Slice", "Expand", "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "Pow", "Resize",
		"Where", "ConstantOfShape",
		"Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose":
		return true
	case "Cast":
		return step.CastTo == Float32
	case "MatMul":
		return len(step.Inputs) >= 2 &&
			step.Inputs[0] >= 0 && step.Inputs[1] >= 0 &&
			step.Inputs[0] < len(constants) && step.Inputs[1] < len(constants) &&
			constants[step.Inputs[0]] == nil && constants[step.Inputs[1]] == nil
	default:
		return false
	}
}

func isConstantAt(constants []*graph.Constant, idx int) (ok bool) {
	return idx >= 0 && idx < len(constants) && constants[idx] != nil
}

func isCoordDecodeOp(op string) (ok bool) {
	switch op {
	case "Add", "Sub", "Mul", "Div",
		"Concat", "Slice", "Reshape", "Transpose",
		"Unsqueeze", "Squeeze", "Identity", "Flatten":
		return true
	default:
		return false
	}
}

func hasHighMagnitudeValue(values []float32, threshold float64) (high bool) {
	if len(values) <= 1 {
		return false
	}

	for _, v := range values {
		f := math.Abs(float64(v))
		if !math.IsNaN(f) && !math.IsInf(f, 0) && f >= threshold {
			return true
		}
	}

	return false
}

// markCoordDecodeTailFloat32 keeps terminal coordinate-decode tails in FP32
// when they combine dynamic tensors with high-magnitude grid/anchor constants.
func (p *metalPlan) markCoordDecodeTailFloat32(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	outputNames map[string]int,
	markStepFloat32 func(step operators.Step),
) {
	if len(outputNames) == 0 || len(steps) == 0 {
		return
	}

	reachesOutput := make([]bool, len(values))
	for _, outIdx := range outputNames {
		if outIdx >= 0 && outIdx < len(reachesOutput) {
			reachesOutput[outIdx] = true
		}
	}

	for i := len(steps) - 1; i >= 0; i-- {
		step := steps[i]
		if !isCoordDecodeOp(step.Operator) {
			continue
		}

		feedsOut := false
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(reachesOutput) && reachesOutput[outIdx] {
				feedsOut = true
				break
			}
		}

		if !feedsOut {
			continue
		}

		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(reachesOutput) && !isConstantAt(constants, inIdx) {
				reachesOutput[inIdx] = true
			}
		}
	}

	const coordGridThreshold = 64.0
	highMagConst := make([]bool, len(constants))
	for idx, constant := range constants {
		if constant == nil || constant.DataType() != Float32 || constant.Rank() == 0 || constant.Len() <= 1 {
			continue
		}

		if vals, err := constant.Float32Values(); err == nil && hasHighMagnitudeValue(vals, coordGridThreshold) {
			highMagConst[idx] = true
		}
	}

	inDecodeTail := make([]bool, len(values))
	for _, step := range steps {
		if !isCoordDecodeOp(step.Operator) {
			continue
		}

		feedsOut := false
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(reachesOutput) && reachesOutput[outIdx] {
				feedsOut = true
				break
			}
		}

		if !feedsOut {
			continue
		}

		seeded := false
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(inDecodeTail) && inDecodeTail[inIdx] {
				seeded = true
				break
			}
		}

		if !seeded && (step.Operator == "Add" || step.Operator == "Sub") {
			hasDynamic := false
			hasHighMag := false
			for _, inIdx := range step.Inputs {
				if inIdx < 0 || inIdx >= len(values) {
					continue
				}

				if isConstantAt(constants, inIdx) {
					if highMagConst[inIdx] {
						hasHighMag = true
					}
				} else {
					hasDynamic = true
				}
			}

			seeded = hasDynamic && hasHighMag
		}

		if !seeded {
			continue
		}

		markStepFloat32(step)
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(inDecodeTail) {
				inDecodeTail[outIdx] = true
			}
		}
	}
}

const maxDETRHeadWeightElements = 512 * 512

func isDETRMarkerOp(op string) (ok bool) {
	switch op {
	case "GridSample", "TopK", "GatherElements", "Log":
		return true
	default:
		return false
	}
}

func isDETRCoordOp(step operators.Step) (ok bool) {
	switch step.Operator {
	case "Add", "Sub", "Mul", "Div", "Neg",
		"Sigmoid", "Log", "Exp", "Clip",
		"Concat", "Slice", "Split", "Reshape", "Transpose",
		"Unsqueeze", "Squeeze", "Identity", "Flatten",
		"Gather", "GatherElements", "Expand", "Tile", "Where":
		return true
	case "Cast":
		return step.CastTo == Float32
	default:
		return false
	}
}

func isDETRDecodeTailOp(step operators.Step) (ok bool) {
	switch step.Operator {
	case "ReduceMax", "ReduceMin", "ReduceMean", "Softmax":
		return true
	default:
		return isDETRCoordOp(step)
	}
}

func isDETRProposalHeadOp(step operators.Step) (ok bool) {
	switch step.Operator {
	case "Relu", "Silu", "Tanh", "LeakyRelu",
		"ReduceMax", "ReduceMin", "ReduceMean":
		return true
	default:
		return isDETRCoordOp(step)
	}
}

func hasDETRMarker(steps []operators.Step) (ok bool) {
	for _, step := range steps {
		if isDETRMarkerOp(step.Operator) {
			return true
		}
	}

	return false
}

func markDETRLayerNormWeightsFloat32(
	steps []operators.Step,
	constants []*graph.Constant,
	needsFloat32 []bool,
) {
	if !hasDETRMarker(steps) || len(needsFloat32) == 0 {
		return
	}

	for _, step := range steps {
		if step.Operator != "LayerNormalization" {
			continue
		}

		for slot := 1; slot < len(step.Inputs) && slot <= 2; slot++ {
			inIdx := step.Inputs[slot]
			if inIdx >= 0 && inIdx < len(needsFloat32) && isConstantAt(constants, inIdx) {
				needsFloat32[inIdx] = true
			}
		}
	}
}

func isDETRDecoderOp(step operators.Step) (ok bool) {
	switch step.Operator {
	case "MatMul", "Gemm",
		"Add", "Sub", "Mul", "Div", "Neg",
		"LayerNormalization", "Softmax",
		"Relu", "Gelu", "Silu", "Sigmoid", "Tanh", "LeakyRelu",
		"Sin", "Cos", "Exp", "Log", "Pow", "Sqrt", "Abs", "Erf", "Clip",
		"ReduceMax", "ReduceMin", "ReduceMean", "ReduceSum",
		"Concat", "Split", "Slice", "Reshape", "Transpose",
		"Unsqueeze", "Squeeze", "Identity", "Flatten",
		"Gather", "GatherElements", "Expand", "Tile", "Where",
		"GridSample", "TopK":
		return true
	case "Cast":
		return step.CastTo == Float32
	default:
		return false
	}
}

func (p *metalPlan) walkDETRForwardDecoderFloat32(
	numValues int,
	steps []operators.Step,
	roots []int,
	markStepFloat32 func(step operators.Step),
) {
	if len(roots) == 0 || numValues <= 0 || len(steps) == 0 {
		return
	}

	consumers := make([][]int, numValues)
	for stepPos, step := range steps {
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < numValues {
				consumers[inIdx] = append(consumers[inIdx], stepPos)
			}
		}
	}

	visitedVal := make([]bool, numValues)
	visitedStep := make([]bool, len(steps))
	queue := make([]int, 0, len(roots))
	for _, r := range roots {
		if r >= 0 && r < numValues && !visitedVal[r] {
			visitedVal[r] = true
			queue = append(queue, r)
		}
	}

	for len(queue) > 0 {
		valIdx := queue[0]
		queue = queue[1:]

		for _, stepPos := range consumers[valIdx] {
			if visitedStep[stepPos] {
				continue
			}

			step := steps[stepPos]
			isFusedTranspose := false
			if step.Operator == "Transpose" && p.fusedTransposeStep != nil {
				_, isFusedTranspose = p.fusedTransposeStep[step.Index]
			}

			allowed := isDETRDecoderOp(step)
			if !allowed && step.Operator != "Cast" {
				continue
			}

			visitedStep[stepPos] = true
			if allowed && !isFusedTranspose {
				markStepFloat32(step)
			}

			for _, outIdx := range step.Outputs {
				if outIdx >= 0 && outIdx < numValues && !visitedVal[outIdx] {
					visitedVal[outIdx] = true
					queue = append(queue, outIdx)
				}
			}
		}
	}
}

func (p *metalPlan) isSmallLinearHeadStep(step operators.Step, constants []*graph.Constant) (ok bool) {
	if (step.Operator != "MatMul" && step.Operator != "Gemm") || len(step.Inputs) < 2 {
		return false
	}

	wIdx := step.Inputs[1]
	if step.Operator == "MatMul" && p.fusedMatMulStep != nil {
		if trStepIdx, fused := p.fusedMatMulStep[step.Index]; fused {
			if trInfo, found := p.fusedTransposeStep[trStepIdx]; found {
				wIdx = trInfo.inputIndex
			}
		}
	}

	if !isConstantAt(constants, wIdx) {
		return false
	}

	n := constants[wIdx].Len()
	return n > 0 && n <= maxDETRHeadWeightElements
}

func detrDataInputSlots(step operators.Step) (inputs []int) {
	switch step.Operator {
	case "Slice", "Reshape", "Expand", "Tile", "Gather", "GatherElements",
		"Unsqueeze", "Squeeze", "ReduceMax", "ReduceMin", "ReduceMean", "Clip":
		if len(step.Inputs) > 0 {
			return step.Inputs[:1]
		}

		return nil
	case "Where":
		if len(step.Inputs) >= 3 {
			return step.Inputs[1:3]
		}

		return nil
	default:
		return step.Inputs
	}
}

func (p *metalPlan) walkDETRChainFloat32(
	producer []int,
	steps []operators.Step,
	constants []*graph.Constant,
	roots []int,
	maxDepth int,
	allowOp func(step operators.Step) bool,
	markLinearHead bool,
	markStepFloat32 func(step operators.Step),
) {
	if len(roots) == 0 || len(producer) == 0 {
		return
	}

	type queueItem struct {
		valIdx int
		depth  int
	}

	visited := make([]bool, len(producer))
	queue := make([]queueItem, 0, len(roots))
	for _, r := range roots {
		if r >= 0 && r < len(producer) && !visited[r] {
			visited[r] = true
			queue = append(queue, queueItem{valIdx: r, depth: 0})
		}
	}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]

		stepPos := producer[cur.valIdx]
		if stepPos < 0 {
			continue
		}

		step := steps[stepPos]
		if step.Operator == "Transpose" && p.fusedTransposeStep != nil {
			if _, fused := p.fusedTransposeStep[step.Index]; fused {
				continue
			}
		}

		if markLinearHead && p.isSmallLinearHeadStep(step, constants) {
			markStepFloat32(step)
			continue
		}

		if !allowOp(step) {
			continue
		}

		markStepFloat32(step)
		if cur.depth >= maxDepth {
			continue
		}

		for _, inIdx := range detrDataInputSlots(step) {
			if inIdx >= 0 && inIdx < len(producer) && !isConstantAt(constants, inIdx) && !visited[inIdx] {
				visited[inIdx] = true
				queue = append(queue, queueItem{valIdx: inIdx, depth: cur.depth + 1})
			}
		}
	}
}

// walkDETRProposalHeadFloat32 walks backward from pre-TopK proposal score and
// GatherElements initial-box roots through the bounded two-stage encoder
// proposal projection (enc_output + enc_output_norm), score head, and bbox MLP,
// stopping right after the first projection linear layer upstream of
// LayerNormalization so heavy backbone ViT blocks and Conv layers stay FP16.
func (p *metalPlan) walkDETRProposalHeadFloat32(
	producer []int,
	steps []operators.Step,
	constants []*graph.Constant,
	roots []int,
	maxDepth int,
	markStepFloat32 func(step operators.Step),
) {
	if len(roots) == 0 || len(producer) == 0 {
		return
	}

	type queueItem struct {
		valIdx      int
		depth       int
		crossedNorm bool
	}

	visited := make([]bool, len(producer))
	queue := make([]queueItem, 0, len(roots))
	for _, r := range roots {
		if r >= 0 && r < len(producer) && !visited[r] {
			visited[r] = true
			queue = append(queue, queueItem{valIdx: r, depth: 0})
		}
	}

	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]

		stepPos := producer[cur.valIdx]
		if stepPos < 0 {
			continue
		}

		step := steps[stepPos]
		if step.Operator == "Transpose" && p.fusedTransposeStep != nil {
			if _, fused := p.fusedTransposeStep[step.Index]; fused {
				continue
			}
		}

		if p.isSmallLinearHeadStep(step, constants) {
			markStepFloat32(step)
			if cur.crossedNorm || cur.depth >= maxDepth {
				continue
			}

			for _, inIdx := range detrDataInputSlots(step) {
				if inIdx >= 0 && inIdx < len(producer) && !isConstantAt(constants, inIdx) && !visited[inIdx] {
					visited[inIdx] = true
					queue = append(queue, queueItem{valIdx: inIdx, depth: cur.depth + 1, crossedNorm: cur.crossedNorm})
				}
			}

			continue
		}

		if step.Operator == "LayerNormalization" {
			markStepFloat32(step)
			if cur.depth >= maxDepth || len(step.Inputs) == 0 {
				continue
			}

			inIdx := step.Inputs[0]
			if inIdx >= 0 && inIdx < len(producer) && !isConstantAt(constants, inIdx) && !visited[inIdx] {
				visited[inIdx] = true
				queue = append(queue, queueItem{valIdx: inIdx, depth: cur.depth + 1, crossedNorm: true})
			}

			continue
		}

		if !isDETRProposalHeadOp(step) {
			continue
		}

		markStepFloat32(step)
		if cur.depth >= maxDepth {
			continue
		}

		for _, inIdx := range detrDataInputSlots(step) {
			if inIdx >= 0 && inIdx < len(producer) && !isConstantAt(constants, inIdx) && !visited[inIdx] {
				visited[inIdx] = true
				queue = append(queue, queueItem{valIdx: inIdx, depth: cur.depth + 1, crossedNorm: cur.crossedNorm})
			}
		}
	}
}

// markDETRPrecisionBridges keeps fine-grained detection coordinate transforms,
// GridSample grid chains, pre-TopK two-stage encoder proposal heads,
// inverse-sigmoid Log inputs, post-TopK query decoder subgraphs, and small
// terminal decode heads in FP32 while leaving the heavy backbone and encoder
// trunk projections in fast FP16.
func (p *metalPlan) markDETRPrecisionBridges(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	outputNames map[string]int,
	markStepFloat32 func(step operators.Step),
) {
	if len(steps) == 0 || len(values) == 0 {
		return
	}

	var (
		hasMarker       bool
		hasGridSample   bool
		gridRoots       []int
		topKRoots       []int
		topKOutRoots    []int
		gatherDataRoots []int
		logRoots        []int
	)

	for _, step := range steps {
		if !isDETRMarkerOp(step.Operator) {
			continue
		}

		hasMarker = true
		switch step.Operator {
		case "GridSample":
			hasGridSample = true
			if len(step.Inputs) >= 2 && step.Inputs[1] >= 0 {
				gridRoots = append(gridRoots, step.Inputs[1])
			}
		case "TopK":
			if len(step.Inputs) >= 1 && step.Inputs[0] >= 0 {
				topKRoots = append(topKRoots, step.Inputs[0])
			}

			for _, outIdx := range step.Outputs {
				if outIdx >= 0 && outIdx < len(values) {
					topKOutRoots = append(topKOutRoots, outIdx)
				}
			}
		case "GatherElements":
			if len(step.Inputs) >= 1 && step.Inputs[0] >= 0 {
				gatherDataRoots = append(gatherDataRoots, step.Inputs[0])
			}
		case "Log":
			if len(step.Inputs) >= 1 && step.Inputs[0] >= 0 {
				logRoots = append(logRoots, step.Inputs[0])
			}
		}
	}

	if !hasMarker {
		return
	}

	producer := make([]int, len(values))
	for i := range producer {
		producer[i] = -1
	}

	for stepPos, step := range steps {
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(producer) {
				producer[outIdx] = stepPos
			}
		}
	}

	p.walkDETRChainFloat32(producer, steps, constants, gridRoots, 20, isDETRCoordOp, true, markStepFloat32)
	p.walkDETRProposalHeadFloat32(producer, steps, constants, topKRoots, 16, markStepFloat32)
	if len(topKRoots) > 0 && len(gatherDataRoots) > 0 {
		p.walkDETRProposalHeadFloat32(producer, steps, constants, gatherDataRoots, 16, markStepFloat32)
	}

	p.walkDETRChainFloat32(producer, steps, constants, logRoots, 8, isDETRCoordOp, false, markStepFloat32)

	if hasGridSample && len(topKOutRoots) > 0 {
		p.walkDETRForwardDecoderFloat32(len(values), steps, topKOutRoots, markStepFloat32)
	}

	if len(outputNames) == 0 {
		return
	}

	outRoots := make([]int, 0, len(outputNames))
	for _, outIdx := range outputNames {
		if outIdx >= 0 && outIdx < len(producer) {
			outRoots = append(outRoots, outIdx)
		}
	}

	p.walkDETRChainFloat32(producer, steps, constants, outRoots, 12, isDETRDecodeTailOp, true, markStepFloat32)
}

func (p *metalPlan) markDETRWeightNeedsFloat32(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	outputNames map[string]int,
	needsFloat32 []bool,
) {
	markDETRLayerNormWeightsFloat32(steps, constants, needsFloat32)
	p.markDETRPrecisionBridges(values, steps, constants, outputNames, func(step operators.Step) {
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(needsFloat32) {
				needsFloat32[inIdx] = true
			}
		}

		if step.Operator == "MatMul" && p.fusedMatMulStep != nil {
			if trStepIdx, fused := p.fusedMatMulStep[step.Index]; fused {
				if trInfo, ok := p.fusedTransposeStep[trStepIdx]; ok && trInfo.inputIndex >= 0 && trInfo.inputIndex < len(needsFloat32) {
					needsFloat32[trInfo.inputIndex] = true
				}
			}
		}
	})
}

// markDynamicQuantProducersFloat32 avoids FP16 rounding right before
// DynamicQuantizeLinear, where small shifts flip discrete uint8 buckets.
func (p *metalPlan) markDynamicQuantProducersFloat32(
	values []operators.Value,
	steps []operators.Step,
	markStepFloat32 func(step operators.Step),
) {
	if len(steps) == 0 {
		return
	}

	dynQuantInput := make([]bool, len(values))
	hasDynQuant := false
	for _, step := range steps {
		if step.Operator == "DynamicQuantizeLinear" && len(step.Inputs) > 0 && step.Inputs[0] >= 0 && step.Inputs[0] < len(dynQuantInput) {
			dynQuantInput[step.Inputs[0]] = true
			hasDynQuant = true
		}
	}

	if !hasDynQuant {
		return
	}

	for _, step := range steps {
		if step.Operator != "LayerNormalization" {
			continue
		}

		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(dynQuantInput) && dynQuantInput[outIdx] {
				markStepFloat32(step)
				break
			}
		}
	}
}

func (p *metalPlan) propagateFloat32Bridge(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	outputNames map[string]int,
	stepNeeds *map[int]bool,
	markStepFloat32 func(step operators.Step),
) {
	f32Produced := make([]bool, len(values))
	for _, step := range steps {
		switch step.Operator {
		case "MatMulInteger", "ConvInteger":
			for _, outIdx := range step.Outputs {
				if outIdx >= 0 && outIdx < len(f32Produced) {
					f32Produced[outIdx] = true
				}
			}
		case "DynamicQuantizeLinear":
			if len(step.Outputs) > 1 && step.Outputs[1] >= 0 && step.Outputs[1] < len(f32Produced) {
				f32Produced[step.Outputs[1]] = true
			}
		default:
			if *stepNeeds != nil && (*stepNeeds)[step.Index] {
				for _, outIdx := range step.Outputs {
					if outIdx >= 0 && outIdx < len(f32Produced) {
						f32Produced[outIdx] = true
					}
				}

				continue
			}

			if !isFloat32BridgeStep(step, constants) {
				continue
			}

			if step.Operator == "BatchNormalization" {
				if _, folded := p.foldedBNStep[step.Index]; folded {
					continue
				}
			}

			hasF32Input := false
			for _, inIdx := range step.Inputs {
				if inIdx >= 0 && inIdx < len(f32Produced) && !isConstantAt(constants, inIdx) && f32Produced[inIdx] {
					hasF32Input = true
					break
				}
			}

			if hasF32Input {
				for _, outIdx := range step.Outputs {
					if outIdx >= 0 && outIdx < len(f32Produced) {
						f32Produced[outIdx] = true
					}
				}
			}
		}
	}

	f32Demanded := make([]bool, len(values))
	for _, outIdx := range outputNames {
		if outIdx >= 0 && outIdx < len(f32Demanded) {
			f32Demanded[outIdx] = true
		}
	}

	for _, step := range steps {
		if step.Operator == "DynamicQuantizeLinear" {
			if len(step.Inputs) > 0 && step.Inputs[0] >= 0 && step.Inputs[0] < len(f32Demanded) {
				f32Demanded[step.Inputs[0]] = true
			}

			continue
		}

		if *stepNeeds != nil && (*stepNeeds)[step.Index] {
			for _, inIdx := range step.Inputs {
				if inIdx >= 0 && inIdx < len(f32Demanded) && !isConstantAt(constants, inIdx) {
					f32Demanded[inIdx] = true
				}
			}
		}
	}

	for i := len(steps) - 1; i >= 0; i-- {
		step := steps[i]
		if !isFloat32BridgeStep(step, constants) {
			continue
		}

		if step.Operator == "BatchNormalization" {
			if _, folded := p.foldedBNStep[step.Index]; folded {
				continue
			}
		}

		demandsOutput := false
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(f32Demanded) && f32Demanded[outIdx] {
				demandsOutput = true
				break
			}
		}

		if !demandsOutput {
			continue
		}

		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(f32Demanded) && !isConstantAt(constants, inIdx) {
				f32Demanded[inIdx] = true
			}
		}
	}

	for _, step := range steps {
		if !isFloat32BridgeStep(step, constants) {
			continue
		}

		if step.Operator == "BatchNormalization" {
			if _, folded := p.foldedBNStep[step.Index]; folded {
				continue
			}
		}

		if step.Operator == "Transpose" {
			if _, fused := p.fusedTransposeStep[step.Index]; fused {
				continue
			}
		}

		hasF32Input := false
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(f32Produced) && !isConstantAt(constants, inIdx) && f32Produced[inIdx] {
				hasF32Input = true
				break
			}
		}

		if !hasF32Input {
			continue
		}

		demandsOutput := false
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 && outIdx < len(f32Demanded) && f32Demanded[outIdx] {
				demandsOutput = true
				break
			}
		}

		if demandsOutput {
			markStepFloat32(step)
		}
	}
}

func sameDeclaredShape(values []operators.Value, aIdx, bIdx int) (same bool) {
	if aIdx < 0 || bIdx < 0 || aIdx >= len(values) || bIdx >= len(values) {
		return false
	}

	aInfo, bInfo := values[aIdx].Info, values[bIdx].Info
	if !aInfo.ShapeKnown || !bInfo.ShapeKnown || len(aInfo.Dimensions) == 0 || len(aInfo.Dimensions) != len(bInfo.Dimensions) {
		return false
	}

	for i, da := range aInfo.Dimensions {
		db := bInfo.Dimensions[i]
		if da.Kind != db.Kind {
			return false
		}

		switch da.Kind {
		case graph.FixedDimension:
			if da.Value != db.Value {
				return false
			}
		case graph.SymbolicDimension:
			if da.Symbol != db.Symbol {
				return false
			}
		default:
			return false
		}
	}

	return true
}

func computeAllConsumersCPUOnly(
	values []operators.Value,
	steps []operators.Step,
	outputNames map[string]int,
) (cpuOnly []bool) {
	return computeAllConsumersCPUOnlyWithFusions(values, steps, outputNames, nil, nil)
}

func computeAllConsumersCPUOnlyWithFusions(
	values []operators.Value,
	steps []operators.Step,
	outputNames map[string]int,
	fusedQDQSkip map[int]fusedQDQInfo,
	dynQuantSteps map[int]bool,
) (cpuOnly []bool) {
	cpuOnly = make([]bool, len(values))
	consumers := make([]int, len(values))
	nonCPU := make([]bool, len(values))

	for _, outIdx := range outputNames {
		if outIdx >= 0 && outIdx < len(nonCPU) {
			nonCPU[outIdx] = true
		}
	}

	for _, step := range steps {
		if step.Operator == "Constant" {
			continue
		}

		for slot, inIdx := range step.Inputs {
			if inIdx < 0 || inIdx >= len(values) {
				continue
			}

			consumers[inIdx]++
			if !isGuaranteedCPUOnlyConsumerSlot(step, slot, values, fusedQDQSkip, dynQuantSteps) {
				nonCPU[inIdx] = true
			}
		}

		for _, capture := range step.ThenCaptures {
			if capture.ParentIndex >= 0 && capture.ParentIndex < len(values) {
				consumers[capture.ParentIndex]++
				nonCPU[capture.ParentIndex] = true
			}
		}

		for _, capture := range step.ElseCaptures {
			if capture.ParentIndex >= 0 && capture.ParentIndex < len(values) {
				consumers[capture.ParentIndex]++
				nonCPU[capture.ParentIndex] = true
			}
		}
	}

	for idx := range cpuOnly {
		cpuOnly[idx] = consumers[idx] > 0 && !nonCPU[idx]
	}

	return cpuOnly
}

func isGuaranteedCPUOnlyConsumerSlot(
	step operators.Step,
	slot int,
	values []operators.Value,
	fusedQDQSkip map[int]fusedQDQInfo,
	dynQuantSteps map[int]bool,
) (cpuOnly bool) {
	switch step.Operator {
	case "Identity":
		return false
	case "Cast":
		return step.CastTo != Float32 && step.CastTo != Bool && step.CastTo != Int64 && step.CastTo != Int32
	case "QuantizeLinear":
		if fusedQDQSkip != nil && slot == 0 {
			if _, fused := fusedQDQSkip[step.Index]; fused {
				return values[step.Inputs[0]].Info.DataType != Float32
			}
		}

		return true
	case "DynamicQuantizeLinear":
		if dynQuantSteps != nil && slot == 0 && dynQuantSteps[step.Index] {
			return values[step.Inputs[0]].Info.DataType != Float32
		}

		return true
	case "Reshape", "Squeeze", "Unsqueeze":
		if slot != 0 {
			return true
		}

		dt := values[step.Inputs[0]].Info.DataType
		return dt != Float32 && dt != Int64 && dt != Bool
	case "Expand":
		if slot != 0 {
			return true
		}

		dt := values[step.Inputs[0]].Info.DataType
		return dt != Float32 && dt != Int64
	case "Where":
		if slot == 0 {
			return values[step.Inputs[0]].Info.DataType != Bool
		}

		return values[step.Inputs[slot]].Info.DataType != Float32
	case "Gather", "Slice":
		if slot != 0 {
			return true
		}

		return values[step.Inputs[0]].Info.DataType != Float32
	case "ReduceSum":
		if slot != 0 {
			return true
		}

		dt := values[step.Inputs[0]].Info.DataType
		return dt != Float32 && dt != Int64 && dt != Int32 && dt != Bool
	case "Greater", "GreaterOrEqual", "Less", "LessOrEqual":
		dt := values[step.Inputs[slot]].Info.DataType
		return dt != Float32 && dt != Int64 && dt != Int32
	case "Equal":
		dt := values[step.Inputs[slot]].Info.DataType
		return dt != Float32 && dt != Int64 && dt != Int32 && dt != Bool
	case "And", "Or", "Not":
		return values[step.Inputs[slot]].Info.DataType != Bool
	case "Add", "Sub", "Mul", "Div",
		"MatMul", "Gemm",
		"Relu", "Sigmoid", "Tanh", "Gelu", "Silu", "Sqrt", "Abs", "Exp", "Erf", "Clip", "LeakyRelu",
		"Softmax", "Transpose", "Flatten", "Conv", "ConvTranspose",
		"BatchNormalization", "MaxPool", "AveragePool", "GlobalAveragePool",
		"Concat", "Split", "ReduceMean", "Pow", "Resize":
		return values[step.Inputs[slot]].Info.DataType != Float32
	case "LayerNormalization":
		if len(step.Outputs) > 1 && (step.Outputs[1] >= 0 || (len(step.Outputs) > 2 && step.Outputs[2] >= 0)) {
			return true
		}

		return values[step.Inputs[slot]].Info.DataType != Float32
	case "Shape":
		// Shape inspects metadata only when host-resident and never forces a GPU upload.
		return true
	default:
		return true
	}
}
