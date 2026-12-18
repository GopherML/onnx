package onnx

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

type fusedConvActInfo struct {
	actStepIndex int
	activation   gpu.Conv2DActivation
}

type fusedLNChFirstInfo struct {
	firstStepIndex int
	finalStepIndex int
	inputIndex     int
	channels       int64
	epsilon        float32
	weight         *gpu.Tensor
	bias           *gpu.Tensor
}

type fusedSDPAInfo struct {
	mm1StepIndex int
	mm2StepIndex int
	qIndex       int
	kIndex       int // input to use as K ([B,H,Sk,D] if kNeedsTranspose==false, else [B,H,D,Sk])
	kNeedsTrans  bool
	maskStepIdx  int // -1 if unmasked
	maskIndex    int // -1 if unmasked
	vIndex       int
	scale        float32
}

type fusedLNResult struct {
	tensor *gpu.Tensor
	root   *gpu.Tensor
	shape  []int64
}

type fusedSDPAHeld struct {
	q         *gpu.Tensor
	qRoot     *gpu.Tensor
	qTmpRoot  *gpu.Tensor
	k         *gpu.Tensor
	kRoot     *gpu.Tensor
	kTmpRoot  *gpu.Tensor
	mask      *gpu.Tensor
	maskRoot  *gpu.Tensor
	maskTmp   *gpu.Tensor
	target    gpu.DType
	qShape    []int64
	kShape    []int64
	maskShape []int64
}

type fusedQDQInfo struct {
	qStepIndex  int
	dqStepIndex int
	scale       float32
	zeroPoint   float32
	qMin        float32
	qMax        float32
}

func (p *metalPlan) detectFusedQDQ(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) (err error) {
	if lifetimes == nil {
		return nil
	}

	consumersByVal := make([][]operators.Step, len(values))
	for _, step := range steps {
		seen := make(map[int]struct{}, len(step.Inputs))
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(values) {
				if _, dup := seen[inIdx]; !dup {
					seen[inIdx] = struct{}{}
					consumersByVal[inIdx] = append(consumersByVal[inIdx], step)
				}
			}
		}
	}

	isInternal1 := func(valIdx int) bool {
		if valIdx < 0 || valIdx >= len(values) || valIdx >= len(lifetimes.consumers) {
			return false
		}

		if _, isOut := outputNames[values[valIdx].Name]; isOut {
			return false
		}

		return lifetimes.consumers[valIdx] == 1 && len(consumersByVal[valIdx]) == 1 &&
			lifetimes.owners[valIdx] == valIdx && !lifetimes.pinned[valIdx]
	}

	for _, qStep := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if qStep.Operator != "QuantizeLinear" || len(qStep.Inputs) < 2 || len(qStep.Inputs) > 3 || len(qStep.Outputs) != 1 {
			continue
		}

		var (
			xIdx      = qStep.Inputs[0]
			qScaleIdx = qStep.Inputs[1]
			qOutIdx   = qStep.Outputs[0]
		)

		if xIdx < 0 || qScaleIdx < 0 || !isInternal1(qOutIdx) {
			continue
		}

		xInfo := values[xIdx].Info
		if xInfo.DataType != Invalid && xInfo.DataType != Float32 && xInfo.DataType != Float16 {
			continue
		}

		dqStep := consumersByVal[qOutIdx][0]
		if dqStep.Operator != "DequantizeLinear" || len(dqStep.Inputs) < 2 || len(dqStep.Inputs) > 3 || len(dqStep.Outputs) != 1 {
			continue
		}

		if dqStep.Inputs[0] != qOutIdx || dqStep.Inputs[1] < 0 || dqStep.Outputs[0] < 0 {
			continue
		}

		var (
			dqScaleIdx   = dqStep.Inputs[1]
			qScaleConst  = constants[qScaleIdx]
			dqScaleConst = constants[dqScaleIdx]
		)

		if qScaleConst == nil || dqScaleConst == nil {
			continue
		}

		if qScaleConst.DataType() != dqScaleConst.DataType() {
			continue
		}

		if xInfo.DataType != Invalid && dqScaleConst.DataType() != xInfo.DataType {
			continue
		}

		var (
			qScale  float32
			dqScale float32
			ok      bool
		)

		if qScale, ok = scalarFloatConstant(qScaleConst); !ok {
			continue
		}

		if dqScale, ok = scalarFloatConstant(dqScaleConst); !ok {
			continue
		}

		if qScale != dqScale || !(qScale > 0 && qScale <= math.MaxFloat32) {
			continue
		}

		var (
			qZPIdx  = -1
			dqZPIdx = -1
		)

		if len(qStep.Inputs) > 2 {
			qZPIdx = qStep.Inputs[2]
		}

		if len(dqStep.Inputs) > 2 {
			dqZPIdx = dqStep.Inputs[2]
		}

		if (qZPIdx >= 0) != (dqZPIdx >= 0) {
			continue
		}

		var (
			qDType DataType
			zp     float32
			qMin   float32
			qMax   float32
		)

		if qZPIdx < 0 {
			switch qStep.QDQOutputDType {
			case 0, 2:
				qDType, qMin, qMax = Uint8, 0, 255
			case 3:
				qDType, qMin, qMax = Int8, -128, 127
			default:
				continue
			}
		} else {
			var (
				qZPConst  = constants[qZPIdx]
				dqZPConst = constants[dqZPIdx]
			)

			if qZPConst == nil || dqZPConst == nil {
				continue
			}

			if qZPConst.Rank() > 1 || qZPConst.Len() != 1 || dqZPConst.Rank() > 1 || dqZPConst.Len() != 1 {
				continue
			}

			qDType = qZPConst.DataType()
			if dqZPConst.DataType() != qDType {
				continue
			}

			if (qStep.QDQOutputDType == 2 && qDType != Uint8) || (qStep.QDQOutputDType == 3 && qDType != Int8) {
				continue
			}

			switch qDType {
			case Uint8:
				var (
					qVals  []uint8
					dqVals []uint8
				)

				if qVals, err = qZPConst.Uint8Values(); err != nil {
					return fmt.Errorf("read QuantizeLinear uint8 zero_point: %w", err)
				}

				if dqVals, err = dqZPConst.Uint8Values(); err != nil {
					return fmt.Errorf("read DequantizeLinear uint8 zero_point: %w", err)
				}

				if len(qVals) != 1 || len(dqVals) != 1 || qVals[0] != dqVals[0] {
					continue
				}

				zp, qMin, qMax = float32(qVals[0]), 0, 255
			case Int8:
				var (
					qVals  []int8
					dqVals []int8
				)

				if qVals, err = qZPConst.Int8Values(); err != nil {
					return fmt.Errorf("read QuantizeLinear int8 zero_point: %w", err)
				}

				if dqVals, err = dqZPConst.Int8Values(); err != nil {
					return fmt.Errorf("read DequantizeLinear int8 zero_point: %w", err)
				}

				if len(qVals) != 1 || len(dqVals) != 1 || qVals[0] != dqVals[0] {
					continue
				}

				zp, qMin, qMax = float32(qVals[0]), -128, 127
			default:
				continue
			}
		}

		qInfo := values[qOutIdx].Info
		if qInfo.DataType != Invalid && qInfo.DataType != qDType {
			continue
		}

		dqOutInfo := values[dqStep.Outputs[0]].Info
		if dqOutInfo.DataType != Invalid && dqOutInfo.DataType != dqScaleConst.DataType() {
			continue
		}

		info := fusedQDQInfo{
			qStepIndex:  qStep.Index,
			dqStepIndex: dqStep.Index,
			scale:       qScale,
			zeroPoint:   zp,
			qMin:        qMin,
			qMax:        qMax,
		}
		p.fusedQDQSkip[qStep.Index] = info
		p.fusedQDQFinal[dqStep.Index] = info
	}

	return nil
}

func scalarFloatConstant(c *graph.Constant) (val float32, ok bool) {
	if c == nil || c.Rank() > 1 || c.Len() != 1 {
		return 0, false
	}

	switch c.DataType() {
	case Float32:
		vals, err := c.Float32Values()
		if err != nil || len(vals) != 1 {
			return 0, false
		}

		return vals[0], true
	case Float16:
		bits, err := c.Float16Values()
		if err != nil || len(bits) != 1 {
			return 0, false
		}

		return float16ToFloat32(bits[0]), true
	default:
		return 0, false
	}
}

func (p *metalPlan) detectPhaseBFusions(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) (err error) {
	if lifetimes == nil {
		return nil
	}

	p.detectFusedConvActivation(values, steps, lifetimes, outputNames)
	if err = p.detectFusedLayerNormChannelFirst(ctx, values, steps, constants, lifetimes, outputNames); err != nil {
		return err
	}

	p.detectFusedSDPA(values, steps, lifetimes, outputNames)
	return nil
}

func (p *metalPlan) detectFusedConvActivation(
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) {
	// Map effective Conv output value -> convStepIndex (accounting for folded Conv+BN).
	convByOut := make(map[int]int)
	foldedBNByConv := make(map[int]operators.Step)
	for _, step := range steps {
		if convIdx, ok := p.foldedBNStep[step.Index]; ok {
			foldedBNByConv[convIdx] = step
		}
	}

	for _, step := range steps {
		if step.Operator != "Conv" || len(step.Outputs) != 1 || step.Outputs[0] < 0 {
			continue
		}

		outIdx := step.Outputs[0]
		if bnStep, ok := foldedBNByConv[step.Index]; ok && len(bnStep.Outputs) == 1 && bnStep.Outputs[0] >= 0 {
			outIdx = bnStep.Outputs[0]
		}

		convByOut[outIdx] = step.Index
	}

	if len(convByOut) == 0 {
		return
	}

	for _, step := range steps {
		var act gpu.Conv2DActivation
		switch step.Operator {
		case "Relu":
			act = gpu.Conv2DActivationReLU
		case "Silu":
			act = gpu.Conv2DActivationSiLU
		default:
			continue
		}

		if len(step.Inputs) != 1 || step.Inputs[0] < 0 || len(step.Outputs) != 1 || step.Outputs[0] < 0 {
			continue
		}

		inIdx := step.Inputs[0]
		convIdx, ok := convByOut[inIdx]
		if !ok {
			continue
		}

		if inIdx >= len(values) || inIdx >= len(lifetimes.consumers) {
			continue
		}

		if _, isOutput := outputNames[values[inIdx].Name]; isOutput {
			continue
		}

		if lifetimes.consumers[inIdx] != 1 || lifetimes.owners[inIdx] != inIdx || lifetimes.pinned[inIdx] {
			continue
		}

		p.fusedConvAct[convIdx] = fusedConvActInfo{
			actStepIndex: step.Index,
			activation:   act,
		}
		p.fusedConvActStep[step.Index] = convIdx
	}
}

func isChannelFirstConstParam(c *graph.Constant) (channels int64, ok bool) {
	if c == nil || c.DataType() != Float32 {
		return 0, false
	}

	shape := c.Borrow().Shape()
	switch len(shape) {
	case 3: // [C, 1, 1]
		if shape[0] > 0 && shape[1] == 1 && shape[2] == 1 {
			return shape[0], true
		}
	case 4: // [1, C, 1, 1]
		if shape[0] == 1 && shape[1] > 0 && shape[2] == 1 && shape[3] == 1 {
			return shape[1], true
		}
	}

	return 0, false
}

func isSingleChannelAxisReduceMean(step operators.Step) (ok bool) {
	if step.Operator != "ReduceMean" || len(step.Inputs) != 1 || step.Inputs[0] < 0 || len(step.Outputs) != 1 || step.Outputs[0] < 0 {
		return false
	}

	if !step.KeepDims || len(step.Axes) != 1 || step.Axes[0] != 1 {
		return false
	}

	return true
}

func (p *metalPlan) detectFusedLayerNormChannelFirst(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) (err error) {
	consumersByVal := make([][]operators.Step, len(values))
	for _, step := range steps {
		seen := make(map[int]struct{}, len(step.Inputs))
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(values) {
				if _, dup := seen[inIdx]; !dup {
					seen[inIdx] = struct{}{}
					consumersByVal[inIdx] = append(consumersByVal[inIdx], step)
				}
			}
		}
	}

	isInternal := func(valIdx int, wantConsumers int) bool {
		if valIdx < 0 || valIdx >= len(values) || valIdx >= len(lifetimes.consumers) {
			return false
		}

		if _, isOut := outputNames[values[valIdx].Name]; isOut {
			return false
		}

		return lifetimes.consumers[valIdx] == wantConsumers && len(consumersByVal[valIdx]) == wantConsumers
	}

	for _, s0 := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if !isSingleChannelAxisReduceMean(s0) {
			continue
		}

		xIdx := s0.Inputs[0]
		meanIdx := s0.Outputs[0]
		if !isInternal(meanIdx, 1) {
			continue
		}

		// s1: Sub(x, mean) -> diff
		s1 := consumersByVal[meanIdx][0]
		if s1.Operator != "Sub" || len(s1.Inputs) != 2 || s1.Inputs[0] != xIdx || s1.Inputs[1] != meanIdx || len(s1.Outputs) != 1 {
			continue
		}

		diffIdx := s1.Outputs[0]
		if !isInternal(diffIdx, 2) {
			continue
		}

		// Find s2: Pow(diff, 2.0) and s6: Div(diff, std) among diff's 2 consumers.
		var s2, s6 operators.Step
		c0, c1 := consumersByVal[diffIdx][0], consumersByVal[diffIdx][1]
		if c0.Operator == "Pow" && c1.Operator == "Div" {
			s2, s6 = c0, c1
		} else if c1.Operator == "Pow" && c0.Operator == "Div" {
			s2, s6 = c1, c0
		} else {
			continue
		}

		if len(s2.Inputs) != 2 || s2.Inputs[0] != diffIdx || len(s2.Outputs) != 1 {
			continue
		}

		if exp, ok := p.scalarFloat32Constants[s2.Inputs[1]]; !ok || exp != 2.0 {
			continue
		}

		sqIdx := s2.Outputs[0]
		if !isInternal(sqIdx, 1) {
			continue
		}

		// s3: ReduceMean(sq, axes=[1], keepdims=1) -> var
		s3 := consumersByVal[sqIdx][0]
		if !isSingleChannelAxisReduceMean(s3) || s3.Inputs[0] != sqIdx {
			continue
		}

		varIdx := s3.Outputs[0]
		if !isInternal(varIdx, 1) {
			continue
		}

		// s4: Add(var, eps) -> var_eps (commutative)
		s4 := consumersByVal[varIdx][0]
		if s4.Operator != "Add" || len(s4.Inputs) != 2 || len(s4.Outputs) != 1 {
			continue
		}

		var epsIdx int
		if s4.Inputs[0] == varIdx {
			epsIdx = s4.Inputs[1]
		} else if s4.Inputs[1] == varIdx {
			epsIdx = s4.Inputs[0]
		} else {
			continue
		}

		eps, ok := p.scalarFloat32Constants[epsIdx]
		if !ok || !(eps > 0 && eps <= math.MaxFloat32) {
			continue
		}

		varEpsIdx := s4.Outputs[0]
		if !isInternal(varEpsIdx, 1) {
			continue
		}

		// s5: Sqrt(var_eps) -> std
		s5 := consumersByVal[varEpsIdx][0]
		if s5.Operator != "Sqrt" || len(s5.Inputs) != 1 || s5.Inputs[0] != varEpsIdx || len(s5.Outputs) != 1 {
			continue
		}

		stdIdx := s5.Outputs[0]
		if !isInternal(stdIdx, 1) {
			continue
		}

		// Verify s6: Div(diff, std) -> norm
		if len(s6.Inputs) != 2 || s6.Inputs[0] != diffIdx || s6.Inputs[1] != stdIdx || len(s6.Outputs) != 1 {
			continue
		}

		normIdx := s6.Outputs[0]
		if !isInternal(normIdx, 1) {
			continue
		}

		// Optional identity Cast(Float32) between Div and Mul.
		skipSteps := []int{s1.Index, s2.Index, s3.Index, s4.Index, s5.Index, s6.Index}
		curVal := normIdx
		nextStep := consumersByVal[curVal][0]
		if nextStep.Operator == "Cast" && nextStep.CastTo == Float32 && len(nextStep.Outputs) == 1 && isInternal(nextStep.Outputs[0], 1) {
			skipSteps = append(skipSteps, nextStep.Index)
			curVal = nextStep.Outputs[0]
			nextStep = consumersByVal[curVal][0]
		}

		// s7: Mul(norm, constW) -> scaled (commutative)
		s7 := nextStep
		if s7.Operator != "Mul" || len(s7.Inputs) != 2 || len(s7.Outputs) != 1 {
			continue
		}

		var wIdx int
		if s7.Inputs[0] == curVal {
			wIdx = s7.Inputs[1]
		} else if s7.Inputs[1] == curVal {
			wIdx = s7.Inputs[0]
		} else {
			continue
		}

		if wIdx < 0 || wIdx >= len(constants) {
			continue
		}

		channels, wOK := isChannelFirstConstParam(constants[wIdx])
		if !wOK {
			continue
		}

		finalStep := s7
		biasIdx := -1
		scaledIdx := s7.Outputs[0]
		if isInternal(scaledIdx, 1) {
			s8 := consumersByVal[scaledIdx][0]
			if s8.Operator == "Add" && len(s8.Inputs) == 2 && len(s8.Outputs) == 1 {
				candB := -1
				if s8.Inputs[0] == scaledIdx {
					candB = s8.Inputs[1]
				} else if s8.Inputs[1] == scaledIdx {
					candB = s8.Inputs[0]
				}

				if candB >= 0 && candB < len(constants) {
					if bCh, bOK := isChannelFirstConstParam(constants[candB]); bOK && bCh == channels {
						skipSteps = append(skipSteps, s7.Index)
						finalStep = s8
						biasIdx = candB
					}
				}
			}
		}

		// Pre-upload 1D [C] weight and optional bias.
		wVals, wErr := constants[wIdx].Float32Values()
		if wErr != nil || int64(len(wVals)) != channels {
			continue
		}

		paramDType := p.options.WeightPrecision.gpuDType()
		wTensor, wErr := p.uploadTensor([]int64{channels}, paramDType, wVals)
		if wErr != nil {
			return fmt.Errorf("upload Metal fused channel-first LayerNorm weight: %w", wErr)
		}

		var bTensor *gpu.Tensor
		if biasIdx >= 0 {
			bVals, bErr := constants[biasIdx].Float32Values()
			if bErr != nil || int64(len(bVals)) != channels {
				_ = wTensor.Close()
				continue
			}

			if bTensor, bErr = p.uploadTensor([]int64{channels}, paramDType, bVals); bErr != nil {
				_ = wTensor.Close()
				return fmt.Errorf("upload Metal fused channel-first LayerNorm bias: %w", bErr)
			}
		}

		p.fusedLNChFirst[s0.Index] = fusedLNChFirstInfo{
			firstStepIndex: s0.Index,
			finalStepIndex: finalStep.Index,
			inputIndex:     xIdx,
			channels:       channels,
			epsilon:        eps,
			weight:         wTensor,
			bias:           bTensor,
		}
		for _, sk := range skipSteps {
			p.fusedLNChFirstSkip[sk] = s0.Index
		}

		p.fusedLNChFirstFinal[finalStep.Index] = s0.Index
	}

	return nil
}

func (p *metalPlan) detectFusedSDPA(
	values []operators.Value,
	steps []operators.Step,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) {
	consumersByVal := make([][]operators.Step, len(values))
	producerByVal := make(map[int]operators.Step, len(steps))
	for _, step := range steps {
		for _, outIdx := range step.Outputs {
			if outIdx >= 0 {
				producerByVal[outIdx] = step
			}
		}

		seen := make(map[int]struct{}, len(step.Inputs))
		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(values) {
				if _, dup := seen[inIdx]; !dup {
					seen[inIdx] = struct{}{}
					consumersByVal[inIdx] = append(consumersByVal[inIdx], step)
				}
			}
		}
	}

	isInternal1 := func(valIdx int) bool {
		if valIdx < 0 || valIdx >= len(values) || valIdx >= len(lifetimes.consumers) {
			return false
		}

		if _, isOut := outputNames[values[valIdx].Name]; isOut {
			return false
		}

		return lifetimes.consumers[valIdx] == 1 && len(consumersByVal[valIdx]) == 1
	}

	for _, sMM1 := range steps {
		if sMM1.Operator != "MatMul" || len(sMM1.Inputs) != 2 || len(sMM1.Outputs) != 1 {
			continue
		}

		qIdx, ktIdx := sMM1.Inputs[0], sMM1.Inputs[1]
		if qIdx < 0 || ktIdx < 0 || qIdx == ktIdx {
			continue
		}

		scoresIdx := sMM1.Outputs[0]
		if !isInternal1(scoresIdx) {
			continue
		}

		var (
			skipSteps   []int
			curVal      = scoresIdx
			scale       = float32(1.0)
			maskStepIdx = -1
			maskIndex   = -1
		)

		// Optional Div(scores, c) or Mul(scores, c)
		nextStep := consumersByVal[curVal][0]
		if nextStep.Operator == "Div" && len(nextStep.Inputs) == 2 && nextStep.Inputs[0] == curVal && len(nextStep.Outputs) == 1 {
			if c, ok := p.scalarFloat32Constants[nextStep.Inputs[1]]; ok && c != 0 && !math.IsNaN(float64(c)) && !math.IsInf(float64(c), 0) && isInternal1(nextStep.Outputs[0]) {
				scale = 1.0 / c
				skipSteps = append(skipSteps, nextStep.Index)
				curVal = nextStep.Outputs[0]
				nextStep = consumersByVal[curVal][0]
			}
		} else if nextStep.Operator == "Mul" && len(nextStep.Inputs) == 2 && len(nextStep.Outputs) == 1 {
			cIdx := -1
			if nextStep.Inputs[0] == curVal {
				cIdx = nextStep.Inputs[1]
			} else if nextStep.Inputs[1] == curVal {
				cIdx = nextStep.Inputs[0]
			}

			if c, ok := p.scalarFloat32Constants[cIdx]; ok && !math.IsNaN(float64(c)) && !math.IsInf(float64(c), 0) && isInternal1(nextStep.Outputs[0]) {
				scale = c
				skipSteps = append(skipSteps, nextStep.Index)
				curVal = nextStep.Outputs[0]
				nextStep = consumersByVal[curVal][0]
			}
		}

		// Optional Add(scaled, mask) (commutative)
		if nextStep.Operator == "Add" && len(nextStep.Inputs) == 2 && len(nextStep.Outputs) == 1 && isInternal1(nextStep.Outputs[0]) {
			candMask := -1
			if nextStep.Inputs[0] == curVal {
				candMask = nextStep.Inputs[1]
			} else if nextStep.Inputs[1] == curVal {
				candMask = nextStep.Inputs[0]
			}

			if candMask >= 0 && candMask != curVal {
				maskStepIdx = nextStep.Index
				maskIndex = candMask
				skipSteps = append(skipSteps, nextStep.Index)
				curVal = nextStep.Outputs[0]
				nextStep = consumersByVal[curVal][0]
			}
		}

		// Required Softmax(..., axis=-1 or 3)
		if nextStep.Operator != "Softmax" || len(nextStep.Inputs) != 1 || nextStep.Inputs[0] != curVal || len(nextStep.Outputs) != 1 {
			continue
		}

		if nextStep.Axis != -1 && nextStep.Axis != 3 {
			continue
		}

		probsIdx := nextStep.Outputs[0]
		if !isInternal1(probsIdx) {
			continue
		}

		skipSteps = append(skipSteps, nextStep.Index)

		// Required final MatMul(probs, V)
		sMM2 := consumersByVal[probsIdx][0]
		if sMM2.Operator != "MatMul" || len(sMM2.Inputs) != 2 || sMM2.Inputs[0] != probsIdx || sMM2.Inputs[1] < 0 || len(sMM2.Outputs) != 1 {
			continue
		}

		vIdx := sMM2.Inputs[1]
		if vIdx == probsIdx {
			continue
		}

		// Require rank-4 Q, K, V (when shape is known, or static rank-4 V) so we never
		// mis-match a 2D projection MatMul after Softmax.
		qInfo := values[qIdx].Info
		kInfo := values[ktIdx].Info
		vInfo := values[vIdx].Info
		if (qInfo.ShapeKnown && len(qInfo.Dimensions) != 4) ||
			(kInfo.ShapeKnown && len(kInfo.Dimensions) != 4) ||
			!vInfo.ShapeKnown || len(vInfo.Dimensions) != 4 {
			continue
		}

		// Check if ktIdx is produced by a single-consumer Transpose we can optimize.
		kIndex := ktIdx
		kNeedsTrans := true
		if trStep, hasTr := producerByVal[ktIdx]; hasTr && trStep.Operator == "Transpose" && trStep.PermutationSet && len(trStep.Inputs) == 1 && isInternal1(ktIdx) {
			if slices.Equal(trStep.Permutation, []int64{0, 1, 3, 2}) {
				// Alias rawK directly into ktIdx (skipping the GPU Transpose while preserving lifetime).
				// Only skip if qShape is statically known to satisfy seqQ <= 64 and headDim <= 256.
				rawKInfo := values[trStep.Inputs[0]].Info
				if rawKInfo.ShapeKnown && len(rawKInfo.Dimensions) == 4 &&
					rawKInfo.Dimensions[3].Kind == graph.FixedDimension &&
					rawKInfo.Dimensions[3].Value > 0 && rawKInfo.Dimensions[3].Value <= 256 &&
					qInfo.ShapeKnown && len(qInfo.Dimensions) == 4 &&
					qInfo.Dimensions[2].Kind == graph.FixedDimension &&
					qInfo.Dimensions[2].Value > 0 && qInfo.Dimensions[2].Value <= 64 {
					kNeedsTrans = false
					delete(p.fusedTransposeStep, trStep.Index)
					delete(p.fusedMatMulStep, sMM1.Index)
					p.fusedSDPATransposeSkip[trStep.Index] = sMM1.Index
				}
			} else if slices.Equal(trStep.Permutation, []int64{0, 2, 3, 1}) {
				// ViT-style pattern: rewrite Transpose(rawK, [0,2,3,1]) -> [0,2,1,3] only when
				// seqQ is statically known <= 64 (where non-tiled SDPA beats simdgroup BatchedMatMul).
				rawKInfo := values[trStep.Inputs[0]].Info
				if rawKInfo.ShapeKnown && len(rawKInfo.Dimensions) == 4 &&
					rawKInfo.Dimensions[3].Kind == graph.FixedDimension &&
					rawKInfo.Dimensions[3].Value > 0 && rawKInfo.Dimensions[3].Value <= 256 &&
					qInfo.ShapeKnown && len(qInfo.Dimensions) == 4 &&
					qInfo.Dimensions[2].Kind == graph.FixedDimension &&
					qInfo.Dimensions[2].Value > 0 && qInfo.Dimensions[2].Value <= 64 {
					p.fusedSDPATransposeRewrite[trStep.Index] = []int64{0, 2, 1, 3}
					kNeedsTrans = false
				}
			}
		}

		p.fusedSDPA[sMM1.Index] = fusedSDPAInfo{
			mm1StepIndex: sMM1.Index,
			mm2StepIndex: sMM2.Index,
			qIndex:       qIdx,
			kIndex:       kIndex,
			kNeedsTrans:  kNeedsTrans,
			maskStepIdx:  maskStepIdx,
			maskIndex:    maskIndex,
			vIndex:       vIdx,
			scale:        scale,
		}
		for _, sk := range skipSteps {
			p.fusedSDPASkip[sk] = sMM1.Index
		}

		p.fusedSDPAFinal[sMM2.Index] = sMM1.Index
	}
}

func (m *metalEvaluation) tryFusedLNChFirstStart(e *evaluation, step operators.Step, info fusedLNChFirstInfo) (handled bool, err error) {
	inType, inShape := m.valueMeta(e, info.inputIndex)
	if inType != Float32 || len(inShape) < 2 || inShape[1] != info.channels || !validGPUShape(inShape) {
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

	if input, err = m.ensureDeviceInput(e, info.inputIndex); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal fused channel-first LayerNorm destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.scope.LayerNormChannelFirst(input, info.weight, info.bias, dst, info.epsilon); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal fused channel-first LayerNorm: %w", err)
	}

	if m.fusedLNOut == nil {
		m.fusedLNOut = make(map[int]fusedLNResult, len(m.plan.fusedLNChFirst))
	}

	m.fusedLNOut[info.firstStepIndex] = fusedLNResult{
		tensor: dst,
		root:   dstRoot,
		shape:  slices.Clone(inShape),
	}
	return true, nil
}

func (m *metalEvaluation) tryFusedSDPAStart(e *evaluation, info fusedSDPAInfo) (handled bool, err error) {
	qType, qShape := m.valueMeta(e, info.qIndex)
	kType, kShape := m.valueMeta(e, info.kIndex)
	if qType != Float32 || kType != Float32 || len(qShape) != 4 || len(kShape) != 4 {
		return false, nil
	}

	if !validGPUShape(qShape) || !validGPUShape(kShape) {
		return false, nil
	}

	if info.maskIndex >= 0 {
		maskType, maskShape := m.valueMeta(e, info.maskIndex)
		if maskType != Invalid && (maskType != Float32 || len(maskShape) == 0 || len(maskShape) > 4 || !validGPUShape(maskShape)) {
			return false, nil
		}
	}

	vType, vShape := m.valueMeta(e, info.vIndex)
	if vType != Invalid && (vType != Float32 || len(vShape) != 4 || !validGPUShape(vShape)) {
		return false, nil
	}

	headDim := qShape[3]
	if headDim <= 0 || headDim > 256 || qShape[2] > 64 {
		return false, nil
	}

	var expectedKShape []int64
	if info.kNeedsTrans {
		if kShape[0] != qShape[0] || kShape[1] != qShape[1] || kShape[2] != headDim {
			return false, nil
		}

		expectedKShape = []int64{kShape[0], kShape[1], kShape[3], kShape[2]}
	} else {
		if kShape[0] != qShape[0] || kShape[1] != qShape[1] || kShape[3] != headDim {
			return false, nil
		}

		expectedKShape = kShape
	}

	var (
		target   = m.activationDType()
		q        *gpu.Tensor
		qTmpRoot *gpu.Tensor
		k        *gpu.Tensor
		kTmpRoot *gpu.Tensor
	)

	if q, err = m.ensureDeviceInput(e, info.qIndex); err != nil {
		return true, err
	}

	if q, qTmpRoot, err = m.ensureDType(q, target); err != nil {
		return true, err
	}

	if k, err = m.ensureDeviceInput(e, info.kIndex); err != nil {
		m.releaseBuffer(qTmpRoot)
		return true, err
	}

	if k, kTmpRoot, err = m.ensureDType(k, target); err != nil {
		m.releaseBuffer(qTmpRoot)
		return true, err
	}

	if info.kNeedsTrans {
		if err = m.ensureScope(); err != nil {
			m.releaseBuffer(qTmpRoot)
			m.releaseBuffer(kTmpRoot)
			return true, err
		}

		kTrans, kTransRoot, allocErr := m.acquireBufferForDType(target, expectedKShape)
		if allocErr != nil {
			m.releaseBuffer(qTmpRoot)
			m.releaseBuffer(kTmpRoot)
			return true, fmt.Errorf("allocate Metal SDPA K transpose buffer: %w", allocErr)
		}

		if err = m.scope.Transpose(k, kTrans, []int{0, 1, 3, 2}); err != nil {
			m.releaseBuffer(qTmpRoot)
			m.releaseBuffer(kTmpRoot)
			m.releaseBuffer(kTransRoot)
			return true, fmt.Errorf("encode Metal SDPA K transpose: %w", err)
		}

		m.releaseBuffer(kTmpRoot)
		k = kTrans
		kTmpRoot = kTransRoot
	}

	// Retain Q and K roots until sMM2 consumes them.
	qRoot := m.roots[info.qIndex]
	if qTmpRoot == nil && qRoot != nil {
		m.refs[qRoot]++
	} else {
		qRoot = nil
	}

	kRoot := m.roots[info.kIndex]
	if kTmpRoot == nil && kRoot != nil {
		m.refs[kRoot]++
	} else {
		kRoot = nil
	}

	if m.fusedSDPAHeld == nil {
		m.fusedSDPAHeld = make(map[int]*fusedSDPAHeld, len(m.plan.fusedSDPA))
	}

	m.fusedSDPAHeld[info.mm1StepIndex] = &fusedSDPAHeld{
		q:        q,
		qRoot:    qRoot,
		qTmpRoot: qTmpRoot,
		k:        k,
		kRoot:    kRoot,
		kTmpRoot: kTmpRoot,
		target:   target,
		qShape:   slices.Clone(qShape),
		kShape:   slices.Clone(expectedKShape),
	}
	return true, nil
}

func (m *metalEvaluation) holdFusedSDPAMask(e *evaluation, mm1StepIdx int, info fusedSDPAInfo) (err error) {
	held := m.fusedSDPAHeld[mm1StepIdx]
	if held == nil || info.maskIndex < 0 {
		return nil
	}

	maskType, maskShape := m.valueMeta(e, info.maskIndex)
	if maskType != Float32 || len(maskShape) == 0 || len(maskShape) > 4 || !validGPUShape(maskShape) {
		return fmt.Errorf("unsupported Metal SDPA mask shape %v", maskShape)
	}

	var (
		mask    *gpu.Tensor
		maskTmp *gpu.Tensor
	)

	if mask, err = m.ensureDeviceInput(e, info.maskIndex); err != nil {
		return err
	}

	if mask, maskTmp, err = m.ensureDType(mask, held.target); err != nil {
		return err
	}

	maskRoot := m.roots[info.maskIndex]
	if maskTmp == nil && maskRoot != nil {
		m.refs[maskRoot]++
	} else {
		maskRoot = nil
	}

	held.mask = mask
	held.maskRoot = maskRoot
	held.maskTmp = maskTmp
	held.maskShape = slices.Clone(maskShape)
	return nil
}

func (m *metalEvaluation) finishFusedSDPA(e *evaluation, step operators.Step, mm1StepIdx int, info fusedSDPAInfo) (err error) {
	held := m.fusedSDPAHeld[mm1StepIdx]
	delete(m.fusedSDPAHeld, mm1StepIdx)
	defer m.releaseFusedSDPAHeld(held)

	vType, vShape := m.valueMeta(e, info.vIndex)
	if vType != Float32 || len(vShape) != 4 || !validGPUShape(vShape) {
		return fmt.Errorf("invalid Metal SDPA V shape %v", vShape)
	}

	outShape := []int64{held.qShape[0], held.qShape[1], held.qShape[2], vShape[3]}
	if err = m.validateAndReserve(e, outShape); err != nil {
		return err
	}

	var (
		v        *gpu.Tensor
		vTmpRoot *gpu.Tensor
		dst      *gpu.Tensor
		dstRoot  *gpu.Tensor
	)

	if v, err = m.ensureDeviceInput(e, info.vIndex); err != nil {
		return err
	}

	if v, vTmpRoot, err = m.ensureDType(v, held.target); err != nil {
		return err
	}

	defer m.releaseBuffer(vTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(held.target, outShape); err != nil {
		return fmt.Errorf("allocate Metal SDPA destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return err
	}

	if err = m.scope.ScaledDotProductAttention(held.q, held.k, v, held.mask, dst, info.scale); err != nil {
		m.releaseBuffer(dstRoot)
		return fmt.Errorf("encode Metal ScaledDotProductAttention: %w", err)
	}

	return m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) releaseFusedSDPAHeld(held *fusedSDPAHeld) {
	if held == nil {
		return
	}

	if held.qRoot != nil {
		m.releaseBuffer(held.qRoot)
	}

	m.releaseBuffer(held.qTmpRoot)
	if held.kRoot != nil {
		m.releaseBuffer(held.kRoot)
	}

	m.releaseBuffer(held.kTmpRoot)
	if held.maskRoot != nil {
		m.releaseBuffer(held.maskRoot)
	}

	m.releaseBuffer(held.maskTmp)
}
