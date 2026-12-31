package onnx

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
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

type fusedSDPAMaskStep struct {
	stepIndex int
	maskIndex int
}

type fusedSDPAReshapeStep struct {
	stepIndex int
	shapeIdx  int
	allowZero bool
}

type fusedSDPAInfo struct {
	mm1StepIndex         int
	mm2StepIndex         int
	finalStepIndex       int
	rank                 int // 3 ([B*H, S, D]) or 4 ([B, H, S, D])
	qIndex               int
	kIndex               int // input to use as K ([...,Sk,D] if kNeedsTrans==false, else [...,D,Sk])
	kNeedsTrans          bool
	transposeOut         bool // true: emit ScaledDotProductAttentionTransposeOut
	transposeOutPerm2013 bool // true: output shape is [Sq, 1, H, Dv] (B==1)
	maskSteps            []fusedSDPAMaskStep
	reshapeSteps         []fusedSDPAReshapeStep
	vIndex               int
	scale                float32
}

type fusedLNResult struct {
	tensor *gpu.Tensor
	root   *gpu.Tensor
	shape  []int64
}

type fusedSDPAHeld struct {
	q             *gpu.Tensor
	qRoot         *gpu.Tensor
	qTmpRoot      *gpu.Tensor
	k             *gpu.Tensor
	kRoot         *gpu.Tensor
	kTmpRoot      *gpu.Tensor
	mask          *gpu.Tensor
	maskRoot      *gpu.Tensor
	maskTmp       *gpu.Tensor
	target        gpu.DType
	qShape        []int64
	kShape        []int64
	maskShape     []int64
	batch         int64
	heads         int64
	hasBatchHeads bool
}

type fusedQDQInfo struct {
	qStepIndex  int
	dqStepIndex int
	scale       float32
	zeroPoint   float32
	qMin        float32
	qMax        float32
}

type dynamicQuantGPUWeight struct {
	weight *gpu.Tensor
	shape  []int64
}

type fusedGatherDQInfo struct {
	gatherStepIndex int
	dqStepIndex     int
	table           *gpu.Tensor
	tableShape      []int64
}

type fusedGatherDQResult struct {
	tensor *gpu.Tensor
	root   *gpu.Tensor
	shape  []int64
}

type fusedLinearInfo struct {
	startStepIndex int
	addStepIndex   int
	actStepIndex   int
	finalStepIndex int
	biasIndex      int
	activation     gpu.MatMulActivation
}

type fusedAddLNInfo struct {
	addStepIndex int
	lnStepIndex  int
	weightIndex  int
	biasIndex    int
	lnAxis       int64
	epsilon      float32
	needResOut   bool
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
	if err = p.detectFusedLayerNormChannelFirstTranspose(ctx, values, steps, constants, lifetimes, outputNames); err != nil {
		return err
	}

	p.detectFusedSDPA(values, steps, lifetimes, outputNames)
	if err = p.detectFusedSplitQKV(ctx, values, steps, constants, lifetimes, outputNames); err != nil {
		return err
	}
	p.detectFusedGridSampleWeightedReduce(values, steps, constants, lifetimes, outputNames)
	p.detectFusedInverseSigmoidAddSigmoid(values, steps, constants, lifetimes, outputNames)
	p.detectFusedLinear(values, steps, constants, lifetimes, outputNames)
	p.detectFusedLayerScale(values, steps, constants, lifetimes, outputNames)
	p.detectFusedAddLayerNorm(values, steps, constants, lifetimes, outputNames)
	return nil
}

func matchMatMulActivation(step operators.Step) (act gpu.MatMulActivation, ok bool) {
	switch step.Operator {
	case "Relu":
		return gpu.MatMulActivationReLU, true
	case "Silu":
		return gpu.MatMulActivationSiLU, true
	case "Gelu":
		if step.Approximate == "tanh" {
			return gpu.MatMulActivationGELUTanh, true
		}

		return gpu.MatMulActivationGELU, true
	default:
		return gpu.MatMulActivationNone, false
	}
}

func (p *metalPlan) stepAlreadyClaimedByPhaseB(stepIdx int) bool {
	if _, ok := p.fusedSDPA[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedSDPASkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedSDPAFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedSDPAPreSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedLayerScale[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedLayerScaleSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedLayerScaleFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedSplitQKV[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedSplitQKVSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedSplitQKVFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedGridSample[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedGridSampleSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedGridSampleFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedGridSampleAffineSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedInvSigAddSig[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedInvSigAddSigSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedInvSigAddSigFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedLNChFirst[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedLNChFirstSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedLNChFirstFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedQDQSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedQDQFinal[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedGatherDQSkip[stepIdx]; ok {
		return true
	}

	if _, ok := p.fusedGatherDQFinal[stepIdx]; ok {
		return true
	}

	return p.dynQuantSteps[stepIdx]
}

type phaseBGraphIndex struct {
	values         []operators.Value
	constants      []*graph.Constant
	lifetimes      *valueLifetimes
	outputNames    map[string]int
	stepPos        map[int]int
	consumersByVal [][]operators.Step
}

func newPhaseBGraphIndex(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) phaseBGraphIndex {
	stepPos := make(map[int]int, len(steps))
	consumersByVal := make([][]operators.Step, len(values))
	for pos, step := range steps {
		stepPos[step.Index] = pos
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
	return phaseBGraphIndex{
		values:         values,
		constants:      constants,
		lifetimes:      lifetimes,
		outputNames:    outputNames,
		stepPos:        stepPos,
		consumersByVal: consumersByVal,
	}
}

func (g phaseBGraphIndex) isInternal1(valIdx int) bool {
	if valIdx < 0 || valIdx >= len(g.values) || valIdx >= len(g.lifetimes.consumers) {
		return false
	}
	if _, isOut := g.outputNames[g.values[valIdx].Name]; isOut {
		return false
	}
	return g.lifetimes.consumers[valIdx] == 1 && len(g.consumersByVal[valIdx]) == 1 &&
		g.lifetimes.owners[valIdx] == valIdx && !g.lifetimes.pinned[valIdx]
}

func (g phaseBGraphIndex) isAvailableBefore(valIdx, targetStepIdx int) bool {
	if valIdx < 0 || valIdx >= len(g.values) {
		return false
	}
	if g.constants[valIdx] != nil || g.values[valIdx].Input || g.values[valIdx].Producer < 0 {
		return true
	}
	prodPos, okProd := g.stepPos[g.values[valIdx].Producer]
	tgtPos, okTgt := g.stepPos[targetStepIdx]
	return okProd && okTgt && prodPos < tgtPos
}

func (p *metalPlan) detectFusedLinear(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) {
	if lifetimes == nil {
		return
	}

	g := newPhaseBGraphIndex(values, steps, constants, lifetimes, outputNames)
	samePrecision := func(a, b int) bool {
		return p.stepNeedsFloat32[a] == p.stepNeedsFloat32[b]
	}

	for _, startStep := range steps {
		if p.stepAlreadyClaimedByPhaseB(startStep.Index) {
			continue
		}

		switch startStep.Operator {
		case "MatMul":
			if len(startStep.Inputs) != 2 || startStep.Inputs[0] < 0 || startStep.Inputs[1] < 0 ||
				len(startStep.Outputs) != 1 || startStep.Outputs[0] < 0 {
				continue
			}

			// Skip statically batched MatMul (right rank > 2).
			rightIdx := startStep.Inputs[1]
			if c := constants[rightIdx]; c != nil && c.Rank() != 2 {
				continue
			}
			if values[rightIdx].Info.ShapeKnown && len(values[rightIdx].Info.Dimensions) != 2 {
				continue
			}

			mmOut := startStep.Outputs[0]
			if !g.isInternal1(mmOut) {
				continue
			}

			c1 := g.consumersByVal[mmOut][0]
			if p.stepAlreadyClaimedByPhaseB(c1.Index) || !samePrecision(startStep.Index, c1.Index) {
				continue
			}

			if c1.Operator == "Add" && len(c1.Inputs) == 2 && len(c1.Outputs) == 1 && c1.Outputs[0] >= 0 {
				biasIdx := c1.Inputs[0]
				if biasIdx == mmOut {
					biasIdx = c1.Inputs[1]
				}
				if biasIdx < 0 || biasIdx == mmOut || !g.isAvailableBefore(biasIdx, startStep.Index) {
					continue
				}

				is1D := (constants[biasIdx] != nil && constants[biasIdx].Rank() == 1) ||
					(values[biasIdx].Info.ShapeKnown && len(values[biasIdx].Info.Dimensions) == 1)
				if !is1D {
					continue
				}

				addOut := c1.Outputs[0]
				if g.isInternal1(addOut) {
					c2 := g.consumersByVal[addOut][0]
					if act, ok := matchMatMulActivation(c2); ok &&
						len(c2.Inputs) == 1 && c2.Inputs[0] == addOut &&
						len(c2.Outputs) == 1 && c2.Outputs[0] >= 0 &&
						!p.stepAlreadyClaimedByPhaseB(c2.Index) &&
						samePrecision(startStep.Index, c2.Index) {
						p.fusedLinear[startStep.Index] = fusedLinearInfo{
							startStepIndex: startStep.Index,
							addStepIndex:   c1.Index,
							actStepIndex:   c2.Index,
							finalStepIndex: c2.Index,
							biasIndex:      biasIdx,
							activation:     act,
						}
						p.fusedLinearSkip[c1.Index] = startStep.Index
						p.fusedLinearFinal[c2.Index] = startStep.Index
						continue
					}
				}

				p.fusedLinear[startStep.Index] = fusedLinearInfo{
					startStepIndex: startStep.Index,
					addStepIndex:   c1.Index,
					actStepIndex:   -1,
					finalStepIndex: c1.Index,
					biasIndex:      biasIdx,
					activation:     gpu.MatMulActivationNone,
				}
				p.fusedLinearFinal[c1.Index] = startStep.Index
			} else if act, ok := matchMatMulActivation(c1); ok &&
				len(c1.Inputs) == 1 && c1.Inputs[0] == mmOut &&
				len(c1.Outputs) == 1 && c1.Outputs[0] >= 0 {
				p.fusedLinear[startStep.Index] = fusedLinearInfo{
					startStepIndex: startStep.Index,
					addStepIndex:   -1,
					actStepIndex:   c1.Index,
					finalStepIndex: c1.Index,
					biasIndex:      -1,
					activation:     act,
				}
				p.fusedLinearFinal[c1.Index] = startStep.Index
			}

		case "Gemm":
			if len(startStep.Inputs) < 2 || startStep.Inputs[0] < 0 || startStep.Inputs[1] < 0 ||
				len(startStep.Outputs) != 1 || startStep.Outputs[0] < 0 ||
				startStep.Gemm.TransposeA || startStep.Gemm.Alpha != 1 {
				continue
			}

			hasBias := len(startStep.Inputs) > 2 && startStep.Inputs[2] >= 0
			if hasBias && startStep.Gemm.Beta != 1 && startStep.Gemm.Beta != 0 {
				continue
			}

			gemmOut := startStep.Outputs[0]
			if !g.isInternal1(gemmOut) {
				continue
			}

			c1 := g.consumersByVal[gemmOut][0]
			if act, ok := matchMatMulActivation(c1); ok &&
				len(c1.Inputs) == 1 && c1.Inputs[0] == gemmOut &&
				len(c1.Outputs) == 1 && c1.Outputs[0] >= 0 &&
				!p.stepAlreadyClaimedByPhaseB(c1.Index) &&
				samePrecision(startStep.Index, c1.Index) {
				biasIdx := -1
				if hasBias && startStep.Gemm.Beta == 1 {
					biasIdx = startStep.Inputs[2]
				}
				p.fusedLinear[startStep.Index] = fusedLinearInfo{
					startStepIndex: startStep.Index,
					addStepIndex:   -1,
					actStepIndex:   c1.Index,
					finalStepIndex: c1.Index,
					biasIndex:      biasIdx,
					activation:     act,
				}
				p.fusedLinearFinal[c1.Index] = startStep.Index
			}
		}
	}
}

func (p *metalPlan) detectFusedAddLayerNorm(
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) {
	if lifetimes == nil {
		return
	}

	g := newPhaseBGraphIndex(values, steps, constants, lifetimes, outputNames)

	for _, addStep := range steps {
		if addStep.Operator != "Add" || len(addStep.Inputs) != 2 || len(addStep.Outputs) != 1 ||
			addStep.Inputs[0] < 0 || addStep.Inputs[1] < 0 || addStep.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(addStep.Index) {
			continue
		}
		if _, ok := p.fusedLinearSkip[addStep.Index]; ok {
			continue
		}
		if _, ok := p.fusedLinearFinal[addStep.Index]; ok {
			continue
		}

		// Skip 1D bias adds; residual adds have matching tensor inputs.
		if (constants[addStep.Inputs[0]] != nil && constants[addStep.Inputs[0]].Rank() <= 1) ||
			(constants[addStep.Inputs[1]] != nil && constants[addStep.Inputs[1]].Rank() <= 1) {
			continue
		}

		sumIdx := addStep.Outputs[0]
		for _, cand := range g.consumersByVal[sumIdx] {
			if cand.Operator != "LayerNormalization" || len(cand.Inputs) < 2 || len(cand.Outputs) < 1 ||
				cand.Inputs[0] != sumIdx || cand.Inputs[1] < 0 || cand.Outputs[0] < 0 ||
				(len(cand.Outputs) > 1 && cand.Outputs[1] >= 0) || (len(cand.Outputs) > 2 && cand.Outputs[2] >= 0) ||
				!(cand.Epsilon > 0) || math.IsNaN(float64(cand.Epsilon)) || math.IsInf(float64(cand.Epsilon), 0) ||
				p.stepAlreadyClaimedByPhaseB(cand.Index) ||
				p.stepNeedsFloat32[addStep.Index] != p.stepNeedsFloat32[cand.Index] {
				continue
			}
			if _, ok := p.fusedAddLNFinal[cand.Index]; ok {
				continue
			}

			wIdx := cand.Inputs[1]
			bIdx := -1
			if len(cand.Inputs) > 2 && cand.Inputs[2] >= 0 {
				bIdx = cand.Inputs[2]
			}
			if !g.isAvailableBefore(wIdx, addStep.Index) || (bIdx >= 0 && !g.isAvailableBefore(bIdx, addStep.Index)) {
				continue
			}

			p.fusedAddLN[addStep.Index] = fusedAddLNInfo{
				addStepIndex: addStep.Index,
				lnStepIndex:  cand.Index,
				weightIndex:  wIdx,
				biasIndex:    bIdx,
				lnAxis:       cand.Axis,
				epsilon:      cand.Epsilon,
				needResOut:   !g.isInternal1(sumIdx),
			}
			p.fusedAddLNFinal[cand.Index] = addStep.Index
			break
		}
	}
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
		case "Gelu":
			if step.Approximate == "tanh" {
				continue
			}
			act = gpu.Conv2DActivationGELU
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
			skipSteps []int
			curVal    = scoresIdx
			scale     = float32(1.0)
		)

		// Optional Div(scores, c) or Mul(scores, c)
		nextStep := consumersByVal[curVal][0]
		if nextStep.Operator == "Div" && len(nextStep.Inputs) == 2 && nextStep.Inputs[0] == curVal && len(nextStep.Outputs) == 1 {
			if c, ok := p.scalarFloat32Constants[nextStep.Inputs[1]]; ok && c != 0 && !math.IsNaN(float64(c)) && !math.IsInf(float64(c), 0) && isInternal1(nextStep.Outputs[0]) {
				scale = 1.0 / c
				skipSteps = append(skipSteps, nextStep.Index)
				curVal = nextStep.Outputs[0]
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
			}
		}

		// Optional additive mask chain:
		// - 1+ direct Add(scores, mask)
		// - OR 1+ Reshape(3D->4D) -> Add(mask1) [-> Add(mask2)...] -> Reshape(4D->3D)
		var (
			maskSkip     []int
			maskSteps    []fusedSDPAMaskStep
			reshapeSteps []fusedSDPAReshapeStep
		)
		curVal, maskSkip, maskSteps, reshapeSteps = sdpaMatchMaskChain(values, consumersByVal, isInternal1, curVal)
		skipSteps = append(skipSteps, maskSkip...)

		// Required Softmax(..., axis=-1 or rank-1)
		nextStep = consumersByVal[curVal][0]
		if nextStep.Operator != "Softmax" || len(nextStep.Inputs) != 1 || nextStep.Inputs[0] != curVal || len(nextStep.Outputs) != 1 {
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

		// Require rank-3 [B*H, S, D] or rank-4 [B, H, S, D] Q, K, V (with static rank V)
		// so we never mis-match a 2D projection MatMul after Softmax.
		qInfo := values[qIdx].Info
		kInfo := values[ktIdx].Info
		vInfo := values[vIdx].Info
		if !vInfo.ShapeKnown {
			continue
		}

		rank := len(vInfo.Dimensions)
		if (rank != 3 && rank != 4) ||
			(qInfo.ShapeKnown && len(qInfo.Dimensions) != rank) ||
			(kInfo.ShapeKnown && len(kInfo.Dimensions) != rank) ||
			(nextStep.Axis != -1 && nextStep.Axis != int64(rank-1)) ||
			(len(reshapeSteps) > 0 && rank != 3) ||
			sdpaStaticDimsIncompatible(qInfo, vInfo, rank) ||
			!sdpaStaticMasksCompatible(values, maskSteps, rank, len(reshapeSteps) > 0) {
			continue
		}

		// Check if Q or K^T is produced by a single-consumer scalar Mul/Div pre-scaling
		// (e.g. PyTorch SDPA exports Mul(Q, scale^0.5) and Mul(K^T, scale^0.5)).
		// Absorb those into info.scale so we skip both Mul dispatches AND expose any
		// underlying K Transpose([0,2,3,1] / [0,1,3,2] / [0,2,1]) to zero-cost bypass/rewrite.
		var preSkipSteps []int
		unwrapPreScale := func(valIdx int) (unwrapped int, factor float32, skipIdx int) {
			skipIdx = -1
			factor = 1.0
			unwrapped = valIdx
			if !isInternal1(valIdx) {
				return unwrapped, factor, skipIdx
			}
			prod, ok := producerByVal[valIdx]
			if !ok || p.stepNeedsFloat32[prod.Index] != p.stepNeedsFloat32[sMM1.Index] {
				return unwrapped, factor, skipIdx
			}
			if prod.Operator == "Mul" && len(prod.Inputs) == 2 && len(prod.Outputs) == 1 {
				if c, okC := p.scalarFloat32Constants[prod.Inputs[1]]; okC && c != 0 && !math.IsNaN(float64(c)) && !math.IsInf(float64(c), 0) {
					return prod.Inputs[0], c, prod.Index
				}
				if c, okC := p.scalarFloat32Constants[prod.Inputs[0]]; okC && c != 0 && !math.IsNaN(float64(c)) && !math.IsInf(float64(c), 0) {
					return prod.Inputs[1], c, prod.Index
				}
			} else if prod.Operator == "Div" && len(prod.Inputs) == 2 && len(prod.Outputs) == 1 {
				if c, okC := p.scalarFloat32Constants[prod.Inputs[1]]; okC && c != 0 && !math.IsNaN(float64(c)) && !math.IsInf(float64(c), 0) {
					return prod.Inputs[0], 1.0 / c, prod.Index
				}
			}
			return unwrapped, factor, skipIdx
		}

		origQIdx, origKtIdx := qIdx, ktIdx
		if qInfo.ShapeKnown && kInfo.ShapeKnown && vInfo.ShapeKnown &&
			len(qInfo.Dimensions) == rank && len(kInfo.Dimensions) == rank &&
			sdpaStaticDimsReadyForPreScale(qInfo, vInfo, rank) {
			if rawQ, fq, skQ := unwrapPreScale(qIdx); skQ >= 0 {
				if rawQInfo := values[rawQ].Info; rawQInfo.ShapeKnown && len(rawQInfo.Dimensions) == rank {
					qInfo = rawQInfo
					scale *= fq
					preSkipSteps = append(preSkipSteps, skQ)
				}
			}
			if rawKt, fk, skK := unwrapPreScale(ktIdx); skK >= 0 {
				if rawKtInfo := values[rawKt].Info; rawKtInfo.ShapeKnown && len(rawKtInfo.Dimensions) == rank {
					ktIdx = rawKt
					kInfo = rawKtInfo
					scale *= fk
					preSkipSteps = append(preSkipSteps, skK)
				}
			}
		}

		// Check if ktIdx is produced by a single-consumer Transpose we can optimize.
		kIndex := origKtIdx
		kNeedsTrans := true
		if trStep, hasTr := producerByVal[ktIdx]; hasTr && trStep.Operator == "Transpose" && trStep.PermutationSet && len(trStep.Inputs) == 1 && isInternal1(ktIdx) {
			rawKInfo := values[trStep.Inputs[0]].Info
			if rank == 4 && slices.Equal(trStep.Permutation, []int64{0, 1, 3, 2}) {
				// Alias rawK directly into ktIdx (skipping the GPU Transpose while preserving lifetime)
				// when static shapes guarantee tryFusedSDPAStart will not fall back.
				if sdpaStaticCanBypassKTranspose(qInfo, rawKInfo, vInfo, 4, 1) {
					kNeedsTrans = false
					delete(p.fusedTransposeStep, trStep.Index)
					delete(p.fusedMatMulStep, sMM1.Index)
					p.fusedSDPATransposeSkip[trStep.Index] = sMM1.Index
				}
			} else if rank == 4 && slices.Equal(trStep.Permutation, []int64{0, 2, 3, 1}) {
				// ViT-style pattern: rewrite Transpose(rawK, [0,2,3,1]) -> [0,2,1,3] when
				// static shapes guarantee tryFusedSDPAStart will accept the fused SDPA path.
				if sdpaStaticCanBypassKTranspose(qInfo, rawKInfo, vInfo, 4, 2) {
					p.fusedSDPATransposeRewrite[trStep.Index] = []int64{0, 2, 1, 3}
					kNeedsTrans = false
				}
			} else if rank == 3 && slices.Equal(trStep.Permutation, []int64{0, 2, 1}) {
				// Rank-3 [B*H, Sk, D] -> [B*H, D, Sk]: alias rawK directly into ktIdx.
				if sdpaStaticCanBypassKTranspose(qInfo, rawKInfo, vInfo, 3, -1) {
					kNeedsTrans = false
					delete(p.fusedTransposeStep, trStep.Index)
					delete(p.fusedMatMulStep, sMM1.Index)
					p.fusedSDPATransposeSkip[trStep.Index] = sMM1.Index
				}
			}
		}

		// Optional post-SDPA single-consumer Transpose([0,2,1,3]) or Transpose([2,0,1,3]) (B==1)
		// fused directly into ScaledDotProductAttentionTransposeOut!
		finalStepIdx := sMM2.Index
		transposeOut := false
		transposeOutPerm2013 := false
		if rank == 4 && isInternal1(sMM2.Outputs[0]) {
			postTr := consumersByVal[sMM2.Outputs[0]][0]
			if postTr.Operator == "Transpose" && postTr.PermutationSet && len(postTr.Inputs) == 1 &&
				postTr.Inputs[0] == sMM2.Outputs[0] && len(postTr.Outputs) == 1 && postTr.Outputs[0] >= 0 &&
				p.stepNeedsFloat32[postTr.Index] == p.stepNeedsFloat32[sMM1.Index] {
				if slices.Equal(postTr.Permutation, []int64{0, 2, 1, 3}) {
					transposeOut = true
					skipSteps = append(skipSteps, sMM2.Index)
					finalStepIdx = postTr.Index
				} else if slices.Equal(postTr.Permutation, []int64{2, 0, 1, 3}) &&
					qInfo.ShapeKnown && len(qInfo.Dimensions) == 4 &&
					qInfo.Dimensions[0].Kind == graph.FixedDimension && qInfo.Dimensions[0].Value == 1 {
					transposeOut = true
					transposeOutPerm2013 = true
					skipSteps = append(skipSteps, sMM2.Index)
					finalStepIdx = postTr.Index
				}
			}
		}

		p.fusedSDPA[sMM1.Index] = fusedSDPAInfo{
			mm1StepIndex:         sMM1.Index,
			mm2StepIndex:         sMM2.Index,
			finalStepIndex:       finalStepIdx,
			rank:                 rank,
			qIndex:               origQIdx,
			kIndex:               kIndex,
			kNeedsTrans:          kNeedsTrans,
			transposeOut:         transposeOut,
			transposeOutPerm2013: transposeOutPerm2013,
			maskSteps:            maskSteps,
			reshapeSteps:         reshapeSteps,
			vIndex:               vIdx,
			scale:                scale,
		}
		for _, sk := range preSkipSteps {
			p.fusedSDPAPreSkip[sk] = sMM1.Index
		}
		for _, sk := range skipSteps {
			p.fusedSDPASkip[sk] = sMM1.Index
		}

		p.fusedSDPAFinal[finalStepIdx] = sMM1.Index
	}
}

func sdpaStaticDimsReadyForPreScale(qInfo, vInfo graph.ValueInfo, rank int) bool {
	if !qInfo.ShapeKnown || !vInfo.ShapeKnown || len(qInfo.Dimensions) != rank || len(vInfo.Dimensions) != rank {
		return false
	}
	dimAxis := rank - 1
	hd := qInfo.Dimensions[dimAxis]
	vd := vInfo.Dimensions[dimAxis]
	if hd.Kind != graph.FixedDimension || vd.Kind != graph.FixedDimension {
		return false
	}
	return hd.Value > 0 && hd.Value <= 128 && vd.Value > 0 && vd.Value <= 128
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
		target       = m.stepActivationDType(step.Index)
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

// sdpaSupportsDims reports whether Metal SDPA should handle the given
// dimensions. neuralnetwork v0.29.0's tiled FlashAttention-2 kernel handles
// arbitrary seqQ efficiently when headDim <= 128 and valDim <= 128; larger
// head/value dimensions fall back to the non-tiled kernel, which is only
// profitable for seqQ <= 64.
func sdpaSupportsDims(seqQ, headDim, valDim int64) bool {
	if seqQ <= 0 || headDim <= 0 || headDim > 256 || valDim <= 0 || valDim > 256 {
		return false
	}

	if headDim <= 128 && valDim <= 128 {
		return true
	}

	return seqQ <= 64
}

func sdpaMatchMaskChain(
	values []operators.Value,
	consumersByVal [][]operators.Step,
	isInternal1 func(int) bool,
	startVal int,
) (curVal int, skipSteps []int, maskSteps []fusedSDPAMaskStep, reshapeSteps []fusedSDPAReshapeStep) {
	curVal = startVal
	usedDirect := false
	usedReshaped := false

	const maxMaskStages = 4
	for stage := 0; stage < maxMaskStages; stage++ {
		if len(consumersByVal[curVal]) != 1 {
			break
		}

		nextStep := consumersByVal[curVal][0]
		if nextStep.Operator == "Add" && !usedReshaped &&
			len(nextStep.Inputs) == 2 && len(nextStep.Outputs) == 1 && isInternal1(nextStep.Outputs[0]) {
			candMask := -1
			if nextStep.Inputs[0] == curVal {
				candMask = nextStep.Inputs[1]
			} else if nextStep.Inputs[1] == curVal {
				candMask = nextStep.Inputs[0]
			}

			if candMask < 0 || candMask == curVal {
				break
			}

			usedDirect = true
			maskSteps = append(maskSteps, fusedSDPAMaskStep{
				stepIndex: nextStep.Index,
				maskIndex: candMask,
			})
			skipSteps = append(skipSteps, nextStep.Index)
			curVal = nextStep.Outputs[0]
			continue
		}

		if nextStep.Operator == "Reshape" && !usedDirect &&
			len(nextStep.Inputs) == 2 && nextStep.Inputs[0] == curVal && nextStep.Inputs[1] >= 0 &&
			len(nextStep.Outputs) == 1 && isInternal1(nextStep.Outputs[0]) {
			r4Out := nextStep.Outputs[0]
			if info := values[r4Out].Info; info.ShapeKnown && len(info.Dimensions) != 4 {
				break
			}

			innerVal := r4Out
			var blockSkips []int
			var blockMasks []fusedSDPAMaskStep
			blockSkips = append(blockSkips, nextStep.Index)
			for len(blockMasks) < maxMaskStages && len(consumersByVal[innerVal]) == 1 {
				addStep := consumersByVal[innerVal][0]
				if addStep.Operator != "Add" || len(addStep.Inputs) != 2 || len(addStep.Outputs) != 1 || !isInternal1(addStep.Outputs[0]) {
					break
				}

				candMask := -1
				if addStep.Inputs[0] == innerVal {
					candMask = addStep.Inputs[1]
				} else if addStep.Inputs[1] == innerVal {
					candMask = addStep.Inputs[0]
				}

				if candMask < 0 || candMask == innerVal {
					break
				}

				blockMasks = append(blockMasks, fusedSDPAMaskStep{
					stepIndex: addStep.Index,
					maskIndex: candMask,
				})
				blockSkips = append(blockSkips, addStep.Index)
				innerVal = addStep.Outputs[0]
			}

			if len(blockMasks) == 0 || len(consumersByVal[innerVal]) != 1 {
				break
			}

			r3Step := consumersByVal[innerVal][0]
			if r3Step.Operator != "Reshape" || len(r3Step.Inputs) != 2 || r3Step.Inputs[0] != innerVal || r3Step.Inputs[1] < 0 ||
				len(r3Step.Outputs) != 1 || !isInternal1(r3Step.Outputs[0]) {
				break
			}

			r3Out := r3Step.Outputs[0]
			if info := values[r3Out].Info; info.ShapeKnown && len(info.Dimensions) != 3 {
				break
			}

			usedReshaped = true
			reshapeSteps = append(reshapeSteps, fusedSDPAReshapeStep{
				stepIndex: nextStep.Index,
				shapeIdx:  nextStep.Inputs[1],
				allowZero: nextStep.AllowZero,
			})
			maskSteps = append(maskSteps, blockMasks...)
			skipSteps = append(skipSteps, blockSkips...)
			skipSteps = append(skipSteps, r3Step.Index)
			curVal = r3Out
			continue
		}

		break
	}

	return curVal, skipSteps, maskSteps, reshapeSteps
}

func sdpaStaticMasksCompatible(values []operators.Value, maskSteps []fusedSDPAMaskStep, rank int, has4DReshape bool) bool {
	maxMaskRank := rank
	if has4DReshape {
		maxMaskRank = 4
	}

	for _, ms := range maskSteps {
		mInfo := values[ms.maskIndex].Info
		if mInfo.DataType != Invalid && mInfo.DataType != Float32 {
			return false
		}

		if mInfo.ShapeKnown && (len(mInfo.Dimensions) == 0 || len(mInfo.Dimensions) > maxMaskRank) {
			return false
		}
	}

	return true
}

func sdpaStaticDimsIncompatible(qInfo, vInfo graph.ValueInfo, rank int) bool {
	if !qInfo.ShapeKnown || len(qInfo.Dimensions) != rank {
		return false
	}

	seqQAxis := rank - 2
	dimAxis := rank - 1

	headDimDim := qInfo.Dimensions[dimAxis]
	if headDimDim.Kind == graph.FixedDimension && (headDimDim.Value <= 0 || headDimDim.Value > 256) {
		return true
	}

	valDimDim := vInfo.Dimensions[dimAxis]
	if valDimDim.Kind == graph.FixedDimension && (valDimDim.Value <= 0 || valDimDim.Value > 256) {
		return true
	}

	seqQDim := qInfo.Dimensions[seqQAxis]
	if seqQDim.Kind == graph.FixedDimension && seqQDim.Value > 64 {
		if (headDimDim.Kind == graph.FixedDimension && headDimDim.Value > 128) ||
			(valDimDim.Kind == graph.FixedDimension && valDimDim.Value > 128) {
			return true
		}
	}

	return false
}

func sdpaStaticCanBypassKTranspose(qInfo, rawKInfo, vInfo graph.ValueInfo, rank, kHeadAxis int) bool {
	seqQAxis := rank - 2
	dimAxis := rank - 1
	if !rawKInfo.ShapeKnown || len(rawKInfo.Dimensions) != rank ||
		rawKInfo.Dimensions[dimAxis].Kind != graph.FixedDimension ||
		!vInfo.ShapeKnown || len(vInfo.Dimensions) != rank ||
		vInfo.Dimensions[dimAxis].Kind != graph.FixedDimension {
		return false
	}

	if qInfo.ShapeKnown && len(qInfo.Dimensions) == rank {
		if qInfo.Dimensions[0].Kind == graph.FixedDimension &&
			rawKInfo.Dimensions[0].Kind == graph.FixedDimension &&
			qInfo.Dimensions[0].Value != rawKInfo.Dimensions[0].Value {
			return false
		}

		if rank == 4 && kHeadAxis >= 0 &&
			qInfo.Dimensions[1].Kind == graph.FixedDimension &&
			rawKInfo.Dimensions[kHeadAxis].Kind == graph.FixedDimension &&
			qInfo.Dimensions[1].Value != rawKInfo.Dimensions[kHeadAxis].Value {
			return false
		}
	}

	headDim := rawKInfo.Dimensions[dimAxis].Value
	valDim := vInfo.Dimensions[dimAxis].Value
	if headDim <= 0 || headDim > 256 || valDim <= 0 || valDim > 256 {
		return false
	}

	if headDim <= 128 && valDim <= 128 {
		return true
	}

	return qInfo.ShapeKnown && len(qInfo.Dimensions) == rank &&
		qInfo.Dimensions[seqQAxis].Kind == graph.FixedDimension &&
		qInfo.Dimensions[seqQAxis].Value > 0 && qInfo.Dimensions[seqQAxis].Value <= 64
}

func sdpaValidateMaskShape(maskShape []int64, maxRank int) bool {
	return len(maskShape) > 0 && len(maskShape) <= maxRank && validGPUShape(maskShape)
}

func sdpaCombinedMaskShape(a, b []int64, maxRank int) ([]int64, bool) {
	combined, err := tensor.BroadcastShape(a, b)
	if err != nil || !sdpaValidateMaskShape(combined, maxRank) {
		return nil, false
	}

	return combined, true
}

func sdpaOutputShape(rank int, qShape, kShape, vShape []int64) ([]int64, bool) {
	if len(vShape) != rank || !validGPUShape(vShape) {
		return nil, false
	}

	if rank == 4 {
		return []int64{qShape[0], qShape[1], qShape[2], vShape[3]}, true
	}

	if vShape[0] != qShape[0] || vShape[1] != kShape[1] {
		return nil, false
	}

	return []int64{qShape[0], qShape[1], vShape[2]}, true
}

func sdpaValidateRuntimeShapes(rank int, kNeedsTrans bool, qShape, kShape []int64, hasV bool, vShape []int64) (expectedKShape []int64, ok bool) {
	if (rank != 3 && rank != 4) || len(qShape) != rank || len(kShape) != rank {
		return nil, false
	}

	if !validGPUShape(qShape) || !validGPUShape(kShape) {
		return nil, false
	}

	if hasV && (len(vShape) != rank || !validGPUShape(vShape)) {
		return nil, false
	}

	seqQAxis := rank - 2
	dimAxis := rank - 1
	headDim := qShape[dimAxis]
	if headDim <= 0 || headDim > 256 {
		return nil, false
	}

	for a := 0; a < seqQAxis; a++ {
		if kShape[a] != qShape[a] {
			return nil, false
		}
	}

	if kNeedsTrans {
		if kShape[seqQAxis] != headDim {
			return nil, false
		}

		expectedKShape = slices.Clone(kShape)
		expectedKShape[seqQAxis], expectedKShape[dimAxis] = kShape[dimAxis], kShape[seqQAxis]
	} else {
		if kShape[dimAxis] != headDim {
			return nil, false
		}

		expectedKShape = kShape
	}

	valDim := headDim
	if hasV {
		for a := 0; a < seqQAxis; a++ {
			if vShape[a] != qShape[a] {
				return nil, false
			}
		}

		if vShape[seqQAxis] != expectedKShape[seqQAxis] {
			return nil, false
		}

		valDim = vShape[dimAxis]
	}

	if !sdpaSupportsDims(qShape[seqQAxis], headDim, valDim) {
		return nil, false
	}

	return expectedKShape, true
}

func sdpaResolveReshapeBatchHeads(qShape, kShape, targetAxes []int64, allowZero bool, prevHasBH bool, prevB, prevH int64) (batch, heads int64, ok bool) {
	if len(qShape) != 3 || len(kShape) != 3 {
		return 0, 0, false
	}

	scoresShape := []int64{qShape[0], qShape[1], kShape[1]}
	shape4D, err := operators.ResolveReshapeMode(scoresShape, targetAxes, allowZero)
	if err != nil || len(shape4D) != 4 {
		return 0, 0, false
	}

	batch, heads = shape4D[0], shape4D[1]
	if batch <= 0 || heads <= 0 || batch*heads != qShape[0] || shape4D[2] != qShape[1] || shape4D[3] != kShape[1] {
		return 0, 0, false
	}

	if prevHasBH && (batch != prevB || heads != prevH) {
		return 0, 0, false
	}

	return batch, heads, true
}

func sdpaBatchHeads(rank int, qShape []int64, hasBatchHeads bool, batch, heads int64) (b, h int64) {
	if rank == 4 {
		return qShape[0], qShape[1]
	}

	if hasBatchHeads {
		return batch, heads
	}

	return 1, qShape[0]
}

func (m *metalEvaluation) tryFusedSDPAStart(e *evaluation, info fusedSDPAInfo) (handled bool, err error) {
	rank := info.rank
	if rank == 0 {
		rank = 4
	}

	qType, qShape := m.valueMeta(e, info.qIndex)
	kType, kShape := m.valueMeta(e, info.kIndex)
	if qType != Float32 || kType != Float32 {
		return false, nil
	}

	maxMaskRank := rank
	if len(info.reshapeSteps) > 0 {
		maxMaskRank = 4
	}

	for _, ms := range info.maskSteps {
		maskType, maskShape := m.valueMeta(e, ms.maskIndex)
		if maskType != Invalid && (maskType != Float32 || !sdpaValidateMaskShape(maskShape, maxMaskRank)) {
			return false, nil
		}
	}

	vType, vShape := m.valueMeta(e, info.vIndex)
	if vType != Invalid && vType != Float32 {
		return false, nil
	}

	expectedKShape, ok := sdpaValidateRuntimeShapes(rank, info.kNeedsTrans, qShape, kShape, vType != Invalid, vShape)
	if !ok {
		return false, nil
	}

	var (
		target   = m.stepActivationDType(info.mm1StepIndex)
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

		perm := []int{0, 1, 3, 2}
		if rank == 3 {
			perm = []int{0, 2, 1}
		}

		if err = m.scope.Transpose(k, kTrans, perm); err != nil {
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

func (m *metalEvaluation) handleFusedSDPASkipStep(e *evaluation, step operators.Step, mm1StepIdx int, info fusedSDPAInfo) (err error) {
	for _, r := range info.reshapeSteps {
		if r.stepIndex == step.Index {
			return m.recordFusedSDPAReshape(e, mm1StepIdx, r)
		}
	}

	for _, ms := range info.maskSteps {
		if ms.stepIndex == step.Index {
			maxMaskRank := info.rank
			if maxMaskRank == 0 {
				maxMaskRank = 4
			}

			if len(info.reshapeSteps) > 0 {
				maxMaskRank = 4
			}

			return m.holdFusedSDPAMask(e, mm1StepIdx, ms.maskIndex, maxMaskRank)
		}
	}

	return nil
}

func (m *metalEvaluation) recordFusedSDPAReshape(e *evaluation, mm1StepIdx int, r fusedSDPAReshapeStep) (err error) {
	held := m.fusedSDPAHeld[mm1StepIdx]
	if held == nil {
		return nil
	}

	shapeTensor := e.storage.values[r.shapeIdx]
	if shapeTensor == nil || shapeTensor.DataType() != Int64 || shapeTensor.Rank() != 1 {
		return fmt.Errorf("invalid Metal SDPA 4D reshape target tensor")
	}

	axes, err := shapeTensor.Int64Values()
	if err != nil {
		return err
	}

	batch, heads, ok := sdpaResolveReshapeBatchHeads(held.qShape, held.kShape, axes, r.allowZero, held.hasBatchHeads, held.batch, held.heads)
	if !ok {
		return fmt.Errorf("incompatible Metal SDPA 4D reshape %v for Q=%v K=%v", axes, held.qShape, held.kShape)
	}

	held.batch = batch
	held.heads = heads
	held.hasBatchHeads = true
	return nil
}

func (m *metalEvaluation) holdFusedSDPAMask(e *evaluation, mm1StepIdx, maskIndex, maxMaskRank int) (err error) {
	held := m.fusedSDPAHeld[mm1StepIdx]
	if held == nil || maskIndex < 0 {
		return nil
	}

	maskType, maskShape := m.valueMeta(e, maskIndex)
	if maskType != Float32 || !sdpaValidateMaskShape(maskShape, maxMaskRank) {
		return fmt.Errorf("unsupported Metal SDPA mask shape %v", maskShape)
	}

	var (
		mask    *gpu.Tensor
		maskTmp *gpu.Tensor
	)

	if mask, err = m.ensureDeviceInput(e, maskIndex); err != nil {
		return err
	}

	if mask, maskTmp, err = m.ensureDType(mask, held.target); err != nil {
		return err
	}

	if held.mask == nil {
		maskRoot := m.roots[maskIndex]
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

	defer m.releaseBuffer(maskTmp)
	combinedShape, ok := sdpaCombinedMaskShape(held.maskShape, maskShape, maxMaskRank)
	if !ok {
		return fmt.Errorf("incompatible Metal SDPA masks %v and %v", held.maskShape, maskShape)
	}

	combined, combinedRoot, err := m.acquireBufferForDType(held.target, combinedShape)
	if err != nil {
		return fmt.Errorf("allocate Metal SDPA combined mask: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(combinedRoot)
		return err
	}

	if slices.Equal(held.maskShape, maskShape) {
		err = m.scope.Add(held.mask, mask, combined)
	} else {
		err = m.scope.AddBroadcast(held.mask, mask, combined)
	}

	if err != nil {
		m.releaseBuffer(combinedRoot)
		return fmt.Errorf("encode Metal SDPA mask combine: %w", err)
	}

	if held.maskRoot != nil {
		m.releaseBuffer(held.maskRoot)
	}

	m.releaseBuffer(held.maskTmp)
	held.mask = combined
	held.maskRoot = nil
	held.maskTmp = combinedRoot
	held.maskShape = combinedShape
	return nil
}

func (m *metalEvaluation) finishFusedSDPA(e *evaluation, step operators.Step, mm1StepIdx int, info fusedSDPAInfo) (err error) {
	held := m.fusedSDPAHeld[mm1StepIdx]
	delete(m.fusedSDPAHeld, mm1StepIdx)
	defer m.releaseFusedSDPAHeld(held)

	rank := info.rank
	if rank == 0 {
		rank = 4
	}

	vType, vShape := m.valueMeta(e, info.vIndex)
	outShape, ok := sdpaOutputShape(rank, held.qShape, held.kShape, vShape)
	if vType != Float32 || !ok {
		return fmt.Errorf("invalid Metal SDPA V shape %v", vShape)
	}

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

	qIn, kIn, vIn, dstIn := held.q, held.k, v, dst
	if rank == 3 {
		batch, heads := sdpaBatchHeads(rank, held.qShape, held.hasBatchHeads, held.batch, held.heads)
		specs := [4]struct {
			dst   **gpu.Tensor
			src   *gpu.Tensor
			shape []int64
		}{
			{&qIn, held.q, []int64{batch, heads, held.qShape[1], held.qShape[2]}},
			{&kIn, held.k, []int64{batch, heads, held.kShape[1], held.qShape[2]}},
			{&vIn, v, []int64{batch, heads, held.kShape[1], vShape[2]}},
			{&dstIn, dst, []int64{batch, heads, held.qShape[1], vShape[2]}},
		}
		for _, spec := range specs {
			view, viewErr := m.scopeView(spec.src, spec.shape)
			if viewErr != nil {
				m.releaseBuffer(dstRoot)
				return fmt.Errorf("create Metal SDPA 4D view: %w", viewErr)
			}

			*spec.dst = view
		}
	}

	if err = m.scope.ScaledDotProductAttention(qIn, kIn, vIn, held.mask, dstIn, info.scale); err != nil {
		m.releaseBuffer(dstRoot)
		return fmt.Errorf("encode Metal ScaledDotProductAttention: %w", err)
	}

	return m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) runFusedSDPATransposeOut(e *evaluation, mm1StepIdx int, info fusedSDPAInfo) (err error) {
	held := m.fusedSDPAHeld[mm1StepIdx]
	delete(m.fusedSDPAHeld, mm1StepIdx)
	defer m.releaseFusedSDPAHeld(held)

	vType, vShape := m.valueMeta(e, info.vIndex)
	_, ok := sdpaOutputShape(4, held.qShape, held.kShape, vShape)
	if vType != Float32 || !ok {
		return fmt.Errorf("invalid Metal SDPA V shape %v", vShape)
	}
	var outShape []int64
	if info.transposeOutPerm2013 && held.qShape[0] == 1 {
		outShape = []int64{held.qShape[2], 1, held.qShape[1], vShape[3]}
	} else {
		outShape = []int64{held.qShape[0], held.qShape[2], held.qShape[1], vShape[3]}
	}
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
		return fmt.Errorf("allocate Metal SDPA TransposeOut destination: %w", err)
	}
	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return err
	}

	dstIn := dst
	if info.transposeOutPerm2013 && held.qShape[0] == 1 {
		view, viewErr := m.scopeView(dst, []int64{1, held.qShape[2], held.qShape[1], vShape[3]})
		if viewErr != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("create Metal SDPA TransposeOut 4D view: %w", viewErr)
		}
		dstIn = view
	}
	if err = m.scope.ScaledDotProductAttentionTransposeOut(held.q, held.k, v, held.mask, dstIn, info.scale); err != nil {
		m.releaseBuffer(dstRoot)
		return fmt.Errorf("encode Metal ScaledDotProductAttentionTransposeOut: %w", err)
	}
	if m.fusedSDPAOut == nil {
		m.fusedSDPAOut = make(map[int]fusedLNResult, len(m.plan.fusedSDPA))
	}
	m.fusedSDPAOut[mm1StepIdx] = fusedLNResult{
		tensor: dst,
		root:   dstRoot,
		shape:  outShape,
	}
	return nil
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

type valueConsumerSlot struct {
	step operators.Step
	slot int
}

func (p *metalPlan) detectDynamicQuantMetal(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	allConstants []*graph.Constant,
	outputNames map[string]int,
) (err error) {
	consumersByVal := make([][]valueConsumerSlot, len(values))
	capturedByIf := make([]bool, len(values))
	for _, step := range steps {
		if step.Operator == "Constant" {
			continue
		}

		for slot, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(values) {
				consumersByVal[inIdx] = append(consumersByVal[inIdx], valueConsumerSlot{step: step, slot: slot})
			}
		}

		for _, capture := range step.ThenCaptures {
			if capture.ParentIndex >= 0 && capture.ParentIndex < len(values) {
				capturedByIf[capture.ParentIndex] = true
			}
		}

		for _, capture := range step.ElseCaptures {
			if capture.ParentIndex >= 0 && capture.ParentIndex < len(values) {
				capturedByIf[capture.ParentIndex] = true
			}
		}
	}

	for _, dqlStep := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if dqlStep.Operator != "DynamicQuantizeLinear" || len(dqlStep.Inputs) != 1 || len(dqlStep.Outputs) != 3 {
			continue
		}

		var (
			xIdx     = dqlStep.Inputs[0]
			yIdx     = dqlStep.Outputs[0]
			scaleIdx = dqlStep.Outputs[1]
			zpIdx    = dqlStep.Outputs[2]
		)

		if xIdx < 0 || yIdx < 0 || scaleIdx < 0 || zpIdx < 0 {
			continue
		}

		xInfo := values[xIdx].Info
		if xInfo.DataType != Invalid && xInfo.DataType != Float32 {
			continue
		}

		if _, isOut := outputNames[values[yIdx].Name]; isOut || capturedByIf[yIdx] {
			continue
		}

		if _, isOut := outputNames[values[zpIdx].Name]; isOut || capturedByIf[zpIdx] {
			continue
		}

		yConsumers := consumersByVal[yIdx]
		zpConsumers := consumersByVal[zpIdx]
		if len(yConsumers) == 0 || len(zpConsumers) == 0 {
			continue
		}

		eligibleSteps := make(map[int]operators.Step, len(yConsumers))
		allEligible := true
		for _, c := range yConsumers {
			if c.slot != 0 || len(c.step.Inputs) < 3 || c.step.Inputs[2] != zpIdx || len(c.step.Outputs) != 1 || c.step.Outputs[0] < 0 {
				allEligible = false
				break
			}

			if !isDynamicQuantConsumerWeightEligible(c.step, allConstants) {
				allEligible = false
				break
			}

			eligibleSteps[c.step.Index] = c.step
		}

		if !allEligible {
			continue
		}

		for _, c := range zpConsumers {
			if c.slot != 2 {
				allEligible = false
				break
			}

			if _, ok := eligibleSteps[c.step.Index]; !ok {
				allEligible = false
				break
			}
		}

		if !allEligible {
			continue
		}

		uploaded := make([]int, 0, len(eligibleSteps))
		for _, c := range yConsumers {
			cStep := c.step
			if cStep.Operator == "MatMulInteger" {
				if _, exists := p.dynQuantMatMulWeights[cStep.Index]; exists {
					continue
				}

				var w dynamicQuantGPUWeight
				if w, err = p.uploadDynamicQuantMatMulWeight(values, cStep, allConstants); err != nil {
					return err
				}

				p.dynQuantMatMulWeights[cStep.Index] = w
				uploaded = append(uploaded, cStep.Index)
			} else if cStep.Operator == "ConvInteger" {
				if _, exists := p.dynQuantConvWeights[cStep.Index]; exists {
					continue
				}

				var w dynamicQuantGPUWeight
				if w, err = p.uploadDynamicQuantConvWeight(values, cStep, allConstants); err != nil {
					return err
				}

				p.dynQuantConvWeights[cStep.Index] = w
				uploaded = append(uploaded, cStep.Index)
			}
		}

		if len(uploaded) > 0 {
			p.dynQuantSteps[dqlStep.Index] = true
		}
	}

	return nil
}

func isDynamicQuantConsumerWeightEligible(step operators.Step, allConstants []*graph.Constant) (ok bool) {
	if len(step.Inputs) < 3 || step.Inputs[1] < 0 || step.Inputs[1] >= len(allConstants) {
		return false
	}

	wConst := allConstants[step.Inputs[1]]
	if wConst == nil {
		return false
	}

	wType := wConst.DataType()
	if wType != Uint8 && wType != Int8 {
		return false
	}

	wShape := wConst.Shape()
	if !validGPUShape(wShape) {
		return false
	}

	var perAxisDim int64
	switch step.Operator {
	case "MatMulInteger":
		if len(wShape) != 2 {
			return false
		}

		perAxisDim = wShape[1]
	case "ConvInteger":
		if len(wShape) != 3 && len(wShape) != 4 {
			return false
		}

		perAxisDim = wShape[0]
	default:
		return false
	}

	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		if step.Inputs[3] >= len(allConstants) {
			return false
		}

		zpConst := allConstants[step.Inputs[3]]
		if zpConst == nil || zpConst.DataType() != wType {
			return false
		}

		zpRank := zpConst.Rank()
		if zpRank > 1 {
			return false
		}

		zpLen := zpConst.Len()
		if zpLen != 1 && zpLen != perAxisDim {
			return false
		}
	}

	return true
}

func readConstantInt16Values(c *graph.Constant) (vals []int16, err error) {
	switch c.DataType() {
	case Uint8:
		var raw []uint8
		if raw, err = c.Uint8Values(); err != nil {
			return nil, err
		}

		vals = make([]int16, len(raw))
		for i, v := range raw {
			vals[i] = int16(v)
		}

		return vals, nil
	case Int8:
		var raw []int8
		if raw, err = c.Int8Values(); err != nil {
			return nil, err
		}

		vals = make([]int16, len(raw))
		for i, v := range raw {
			vals[i] = int16(v)
		}

		return vals, nil
	default:
		return nil, fmt.Errorf("%w: expected uint8 or int8 constant, got %v", ErrUnsupported, c.DataType())
	}
}

func (p *metalPlan) uploadDynamicQuantMatMulWeight(
	values []operators.Value,
	step operators.Step,
	allConstants []*graph.Constant,
) (out dynamicQuantGPUWeight, err error) {
	bIdx := step.Inputs[1]
	bConst := allConstants[bIdx]
	bShape := bConst.Shape()

	var (
		bVals   []int16
		bZPVals []int16
	)

	if bVals, err = readConstantInt16Values(bConst); err != nil {
		return out, fmt.Errorf("read MatMulInteger weight %q: %w", values[bIdx].Name, err)
	}

	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		if bZPVals, err = readConstantInt16Values(allConstants[step.Inputs[3]]); err != nil {
			return out, fmt.Errorf("read MatMulInteger weight zero_point %q: %w", values[step.Inputs[3]].Name, err)
		}
	}

	kDim := int(bShape[0])
	nDim := int(bShape[1])
	shifted := make([]float32, len(bVals))
	if len(bZPVals) == 0 {
		for i, v := range bVals {
			shifted[i] = float32(v)
		}
	} else if len(bZPVals) == 1 {
		zp := bZPVals[0]
		for i, v := range bVals {
			shifted[i] = float32(v - zp)
		}
	} else {
		for k := range kDim {
			base := k * nDim
			for n := range nDim {
				shifted[base+n] = float32(bVals[base+n] - bZPVals[n])
			}
		}
	}

	var gpuWeight *gpu.Tensor
	if gpuWeight, err = p.uploadTensor(bShape, gpu.Float16, shifted); err != nil {
		return out, fmt.Errorf("upload Metal MatMulInteger weight %q: %w", values[bIdx].Name, err)
	}

	p.recordWeight(gpuWeight, uint64(len(shifted))*4)
	return dynamicQuantGPUWeight{weight: gpuWeight, shape: bShape}, nil
}

func (p *metalPlan) uploadDynamicQuantConvWeight(
	values []operators.Value,
	step operators.Step,
	allConstants []*graph.Constant,
) (out dynamicQuantGPUWeight, err error) {
	wIdx := step.Inputs[1]
	wConst := allConstants[wIdx]
	wShape := wConst.Shape()

	var (
		wVals   []int16
		wZPVals []int16
	)

	if wVals, err = readConstantInt16Values(wConst); err != nil {
		return out, fmt.Errorf("read ConvInteger weight %q: %w", values[wIdx].Name, err)
	}

	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		if wZPVals, err = readConstantInt16Values(allConstants[step.Inputs[3]]); err != nil {
			return out, fmt.Errorf("read ConvInteger weight zero_point %q: %w", values[step.Inputs[3]].Name, err)
		}
	}

	outC := int(wShape[0])
	perChannel := len(wVals) / outC
	shifted := make([]float32, len(wVals))
	if len(wZPVals) == 0 {
		for i, v := range wVals {
			shifted[i] = float32(v)
		}
	} else if len(wZPVals) == 1 {
		zp := wZPVals[0]
		for i, v := range wVals {
			shifted[i] = float32(v - zp)
		}
	} else {
		for m := range outC {
			zp := wZPVals[m]
			base := m * perChannel
			for j := range perChannel {
				shifted[base+j] = float32(wVals[base+j] - zp)
			}
		}
	}

	var gpuWeight *gpu.Tensor
	if gpuWeight, err = p.uploadTensor(wShape, gpu.Float16, shifted); err != nil {
		return out, fmt.Errorf("upload Metal ConvInteger weight %q: %w", values[wIdx].Name, err)
	}

	p.recordWeight(gpuWeight, uint64(len(shifted))*4)
	return dynamicQuantGPUWeight{weight: gpuWeight, shape: wShape}, nil
}

func (p *metalPlan) detectFusedGatherDQ(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	allConstants []*graph.Constant,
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

	for _, gStep := range steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if gStep.Operator != "Gather" || len(gStep.Inputs) != 2 || len(gStep.Outputs) != 1 {
			continue
		}

		var (
			dataIdx    = gStep.Inputs[0]
			indicesIdx = gStep.Inputs[1]
			outIdx     = gStep.Outputs[0]
		)

		if dataIdx < 0 || indicesIdx < 0 || outIdx < 0 || dataIdx >= len(allConstants) {
			continue
		}

		dataConst := allConstants[dataIdx]
		if dataConst == nil {
			continue
		}

		dataType := dataConst.DataType()
		if dataType != Uint8 && dataType != Int8 {
			continue
		}

		dataShape := dataConst.Shape()
		if len(dataShape) == 0 || !validGPUShape(dataShape) {
			continue
		}

		if outIdx >= len(lifetimes.consumers) || lifetimes.consumers[outIdx] != 1 || len(consumersByVal[outIdx]) != 1 ||
			lifetimes.owners[outIdx] != outIdx || lifetimes.pinned[outIdx] {
			continue
		}

		if _, isOut := outputNames[values[outIdx].Name]; isOut {
			continue
		}

		dqStep := consumersByVal[outIdx][0]
		if dqStep.Operator != "DequantizeLinear" || len(dqStep.Inputs) < 2 || len(dqStep.Inputs) > 3 || len(dqStep.Outputs) != 1 {
			continue
		}

		if dqStep.Inputs[0] != outIdx || dqStep.Inputs[1] < 0 || dqStep.Outputs[0] < 0 {
			continue
		}

		scaleConst := allConstants[dqStep.Inputs[1]]
		if scaleConst == nil || scaleConst.DataType() != Float32 {
			continue
		}

		scale, ok := scalarFloatConstant(scaleConst)
		if !ok {
			continue
		}

		var zp int16
		if len(dqStep.Inputs) > 2 && dqStep.Inputs[2] >= 0 {
			zpConst := allConstants[dqStep.Inputs[2]]
			if zpConst == nil || zpConst.DataType() != dataType || zpConst.Rank() > 1 || zpConst.Len() != 1 {
				continue
			}

			var zpVals []int16
			if zpVals, err = readConstantInt16Values(zpConst); err != nil {
				return fmt.Errorf("read DequantizeLinear zero_point %q: %w", values[dqStep.Inputs[2]].Name, err)
			}

			zp = zpVals[0]
		}

		var qVals []int16
		if qVals, err = readConstantInt16Values(dataConst); err != nil {
			return fmt.Errorf("read Gather quantized table %q: %w", values[dataIdx].Name, err)
		}

		dequant := make([]float32, len(qVals))
		for i, q := range qVals {
			dequant[i] = float32(q-zp) * scale
		}

		tableShape := slices.Clone(dataShape)
		dtype := p.options.WeightPrecision.gpuDType()
		var gpuTable *gpu.Tensor
		if gpuTable, err = p.uploadTensor(tableShape, dtype, dequant); err != nil {
			return fmt.Errorf("upload Metal dequantized Gather table %q: %w", values[dataIdx].Name, err)
		}

		p.recordWeight(gpuTable, uint64(len(dequant))*4)
		info := fusedGatherDQInfo{
			gatherStepIndex: gStep.Index,
			dqStepIndex:     dqStep.Index,
			table:           gpuTable,
			tableShape:      tableShape,
		}
		p.fusedGatherDQSkip[gStep.Index] = info
		p.fusedGatherDQFinal[dqStep.Index] = info
	}

	return nil
}

func (m *metalEvaluation) tryFusedLinearStart(
	e *evaluation,
	step operators.Step,
	info fusedLinearInfo,
) (handled bool, err error) {
	var (
		leftIdx       = step.Inputs[0]
		rightIdx      = step.Inputs[1]
		leftType      DataType
		rightType     DataType
		leftShape     []int64
		rightShape    []int64
		outShape      []int64
		deferred      deferredTranspose
		isDeferred    bool
		preTransposed bool
		rightTransp   bool
	)

	leftType, leftShape = m.valueMeta(e, leftIdx)
	if step.Operator == "MatMul" && m.deferredTransposes != nil {
		deferred, isDeferred = m.deferredTransposes[rightIdx]
	}

	if isDeferred {
		rightType = Float32
		rightShape = m.shapes[rightIdx]
		if len(deferred.srcShape) != 2 {
			return false, nil
		}
	} else {
		rightType, rightShape = m.valueMeta(e, rightIdx)
	}

	if leftType != Float32 || rightType != Float32 || !validGPUShape(leftShape) || !validGPUShape(rightShape) {
		return false, nil
	}

	if step.Operator == "MatMul" {
		if len(leftShape) < 2 || len(leftShape) > 6 || len(rightShape) != 2 {
			return false, nil
		}

		if outShape, err = tensor.MatMulShape(leftShape, rightShape); err != nil || len(outShape) > 6 || !validGPUShape(outShape) {
			return false, nil
		}
	} else {
		// Gemm
		if len(leftShape) != 2 || len(rightShape) != 2 || step.Gemm.TransposeA || step.Gemm.Alpha != 1 {
			return false, nil
		}

		rows := leftShape[0]
		kDim := leftShape[1]
		var cols int64
		if step.Gemm.TransposeB {
			if rightShape[1] != kDim {
				return false, nil
			}
			cols = rightShape[0]
			rightTransp = true
		} else {
			if rightShape[0] != kDim {
				return false, nil
			}
			cols = rightShape[1]
		}

		outShape = []int64{rows, cols}
		if !validGPUShape(outShape) {
			return false, nil
		}
	}

	nDim := outShape[len(outShape)-1]
	if info.biasIndex >= 0 {
		biasType, biasShape := m.valueMeta(e, info.biasIndex)
		if biasType != Float32 || len(biasShape) != 1 || biasShape[0] != nDim {
			return false, nil
		}
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		left         *gpu.Tensor
		leftTmpRoot  *gpu.Tensor
		right        *gpu.Tensor
		rightTmpRoot *gpu.Tensor
		bias         *gpu.Tensor
		biasTmpRoot  *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	target := m.stepActivationDType(step.Index)
	if isDeferred {
		right = deferred.srcTensor
		rightTransp = true
	} else if !rightTransp {
		if weightT, ok := m.plan.transposedWeights[rightIdx]; ok {
			right = weightT
			preTransposed = true
			rightTransp = true
		} else if right, err = m.ensureDeviceInput(e, rightIdx); err != nil {
			return true, err
		}
	} else {
		if right, err = m.ensureDeviceInput(e, rightIdx); err != nil {
			return true, err
		}
	}

	_, rightIsWeight := m.plan.weights[rightIdx]
	if target == gpu.Float16 && (preTransposed || rightIsWeight) && right.DType() != gpu.Float16 {
		target = gpu.Float32
	}

	if left, err = m.ensureDeviceInput(e, leftIdx); err != nil {
		return true, err
	}

	if left, leftTmpRoot, err = m.ensureDType(left, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(leftTmpRoot)
	if isDeferred || (!preTransposed && !rightIsWeight) {
		if right, rightTmpRoot, err = m.ensureDType(right, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(rightTmpRoot)
	}

	if info.biasIndex >= 0 {
		if bias, err = m.ensureDeviceInput(e, info.biasIndex); err != nil {
			return true, err
		}

		if bias, biasTmpRoot, err = m.ensureDType(bias, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(biasTmpRoot)
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal fused linear destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	leftOp := left
	dstOp := dst
	if len(leftShape) > 2 {
		outerRows := int64(1)
		for _, dim := range leftShape[:len(leftShape)-1] {
			outerRows *= dim
		}
		kDim := leftShape[len(leftShape)-1]
		left2DShape := [2]int64{outerRows, kDim}
		dst2DShape := [2]int64{outerRows, nDim}
		if leftOp, err = m.scopeView(left, left2DShape[:]); err != nil {
			return true, fmt.Errorf("view Metal fused linear left: %w", err)
		}
		if dstOp, err = m.scopeView(dst, dst2DShape[:]); err != nil {
			return true, fmt.Errorf("view Metal fused linear dst: %w", err)
		}
	}

	if rightTransp {
		err = m.scope.MatMulRightTransposeBiasAct(leftOp, right, bias, dstOp, info.activation)
	} else {
		err = m.scope.MatMulBiasAct(leftOp, right, bias, dstOp, info.activation)
	}
	if err != nil {
		return true, fmt.Errorf("encode Metal fused linear: %w", err)
	}

	if m.fusedLinearOut == nil {
		m.fusedLinearOut = make(map[int]fusedLNResult)
	}
	m.fusedLinearOut[step.Index] = fusedLNResult{
		tensor: dst,
		root:   dstRoot,
		shape:  outShape,
	}
	return true, nil
}

func (m *metalEvaluation) tryFusedAddLayerNormStart(
	e *evaluation,
	step operators.Step,
	info fusedAddLNInfo,
) (handled bool, err error) {
	aIdx := step.Inputs[0]
	bIdx := step.Inputs[1]
	aType, aShape := m.valueMeta(e, aIdx)
	bType, bShape := m.valueMeta(e, bIdx)
	if aType != Float32 || bType != Float32 || !validGPUShape(aShape) || !slices.Equal(aShape, bShape) {
		return false, nil
	}

	axis, axisErr := tensor.NormalizeAxis(info.lnAxis, len(aShape))
	if axisErr != nil || axis != len(aShape)-1 {
		return false, nil
	}

	width := aShape[len(aShape)-1]
	wType, wShape := m.valueMeta(e, info.weightIndex)
	if wType != Float32 || len(wShape) != 1 || wShape[0] != width {
		return false, nil
	}

	if info.biasIndex >= 0 {
		biasType, biasShape := m.valueMeta(e, info.biasIndex)
		if biasType != Float32 || len(biasShape) != 1 || biasShape[0] != width {
			return false, nil
		}
	}

	if err = m.validateAndReserve(e, aShape); err != nil {
		return true, err
	}

	var (
		res         *gpu.Tensor
		resTmpRoot  *gpu.Tensor
		x           *gpu.Tensor
		xTmpRoot    *gpu.Tensor
		weight      *gpu.Tensor
		bias        *gpu.Tensor
		resOut      *gpu.Tensor
		resOutRoot  *gpu.Tensor
		normOut     *gpu.Tensor
		normOutRoot *gpu.Tensor
	)

	target := m.stepActivationDType(step.Index)
	if res, err = m.ensureDeviceInput(e, aIdx); err != nil {
		return true, err
	}
	if res, resTmpRoot, err = m.ensureDType(res, target); err != nil {
		return true, err
	}
	defer m.releaseBuffer(resTmpRoot)

	if x, err = m.ensureDeviceInput(e, bIdx); err != nil {
		return true, err
	}
	if x, xTmpRoot, err = m.ensureDType(x, target); err != nil {
		return true, err
	}
	defer m.releaseBuffer(xTmpRoot)

	if weight, err = m.ensureDeviceInput(e, info.weightIndex); err != nil {
		return true, err
	}
	if info.biasIndex >= 0 {
		if bias, err = m.ensureDeviceInput(e, info.biasIndex); err != nil {
			return true, err
		}
	}

	if info.needResOut {
		if resOut, resOutRoot, err = m.acquireBufferForDType(target, aShape); err != nil {
			return true, fmt.Errorf("allocate Metal AddLayerNorm residualOut: %w", err)
		}
	}
	if normOut, normOutRoot, err = m.acquireBufferForDType(target, aShape); err != nil {
		m.releaseBuffer(resOutRoot)
		return true, fmt.Errorf("allocate Metal AddLayerNorm normOut: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.AddLayerNorm(resOut, normOut, res, x, weight, bias, info.epsilon); err != nil {
		return true, fmt.Errorf("encode Metal AddLayerNorm: %w", err)
	}

	outShape := slices.Clone(aShape)
	if info.needResOut {
		if err = m.publishGPUValue(e, step.Outputs[0], resOut, resOutRoot, outShape); err != nil {
			return true, err
		}
	}

	if m.fusedAddLNOut == nil {
		m.fusedAddLNOut = make(map[int]fusedLNResult)
	}
	m.fusedAddLNOut[step.Index] = fusedLNResult{
		tensor: normOut,
		root:   normOutRoot,
		shape:  slices.Clone(aShape),
	}
	return true, nil
}
