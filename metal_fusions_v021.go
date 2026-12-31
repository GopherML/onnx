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

// fusedLayerScaleInfo represents DINOv2 LayerScale fusion:
// Mul(x, scale[D]) -> Add(residual, scaled) [-> LayerNormalization(axis=-1)].
type fusedLayerScaleInfo struct {
	mulStepIndex int
	addStepIndex int
	lnStepIndex  int // -1 when ChannelScaleResidualAdd only
	xIndex       int
	scaleIndex   int
	resIndex     int
	weightIndex  int // -1 when no LayerNorm
	biasIndex    int // -1 when no bias
	lnAxis       int64
	epsilon      float32
	needResOut   bool
}

// fusedSplitQKVInfo represents packed QKV unpack + optional bias + 4D transpose:
// Split(qkv [B, S, 3*H*D], axis=-1, 3 equal chunks)
// -> optional 3x Add(bias_i [H*D]) -> 3x Reshape([B, S, H, D]) -> 3x Transpose([0,2,1,3]).
type fusedSplitQKVInfo struct {
	splitStepIndex int
	heads          int
	headDim        int64
	bias           *gpu.Tensor // pre-concatenated [3*H*D] in default weight precision, or nil
	biasF32        *gpu.Tensor // pre-concatenated [3*H*D] in Float32 for FP32 activations, or nil
	firstFinalStep int         // step index that increments DeviceOps once
}

type fusedSplitQKVOut struct {
	splitStepIndex int
	branch         int // 0=Q, 1=K, 2=V
}

type fusedSplitQKVResult struct {
	tensors [3]*gpu.Tensor
	roots   [3]*gpu.Tensor
	shape   []int64
}

// fusedGridSampleInfo represents RF-DETR deformable cross-attention:
// [optional Mul(2)->Sub(1) pre-affine absorbed] + GridSample
// -> [optional Unsqueeze/Reshape] -> Mul(weights) -> ReduceSum(axis=-1)
// -> [optional Reshape([1, N*C, Q]) -> Transpose([0, 2, 1])].
type fusedGridSampleInfo struct {
	gsStepIndex    int
	mulStepIndex   int
	redStepIndex   int
	finalStepIndex int
	inputIndex     int
	gridIndex      int
	weightsIndex   int
	mode           gpu.GridSampleMode
	paddingMode    gpu.GridSamplePaddingMode
	alignCorners   bool
	gridScale      float32
	gridBias       float32
	transposeOut   bool
	outShape       []int64 // when transposeOut==true, e.g. [1, Q, N*C]
}

type fusedGridSampleHeld struct {
	input        *gpu.Tensor
	inputRoot    *gpu.Tensor
	inputTmpRoot *gpu.Tensor
	grid         *gpu.Tensor
	gridRoot     *gpu.Tensor
	gridTmpRoot  *gpu.Tensor
	inShape      []int64
	gridShape    []int64
	target       gpu.DType
}

// fusedInvSigAddSigInfo represents DETR iterative bbox refinement:
// Clip(ref, eps, 1-eps) -> Sub(1, c) -> Div(c, 1-c) -> Log -> Add(delta) -> Sigmoid.
type fusedInvSigAddSigInfo struct {
	clipStepIndex  int
	addStepIndex   int
	finalStepIndex int
	refIndex       int
	deltaIndex     int
	eps            float32
}

type fusedInvSigHeld struct {
	ref        *gpu.Tensor
	refRoot    *gpu.Tensor
	refTmpRoot *gpu.Tensor
	shape      []int64
	target     gpu.DType
}

// detectFusedLayerNormChannelFirstTranspose matches NCHW->NHWC->LN->NCHW triples:
// Transpose([0,2,3,1]) -> LayerNormalization(axis=-1) -> Transpose([0,3,1,2])
// and registers them in p.fusedLNChFirst* so they execute via Scope.LayerNormChannelFirst.
func (p *metalPlan) detectFusedLayerNormChannelFirstTranspose(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) error {
	g := newPhaseBGraphIndex(values, steps, constants, lifetimes, outputNames)
	for _, t1 := range steps {
		if err := ctx.Err(); err != nil {
			return err
		}
		if t1.Operator != "Transpose" || !t1.PermutationSet || !slices.Equal(t1.Permutation, []int64{0, 2, 3, 1}) ||
			len(t1.Inputs) != 1 || len(t1.Outputs) != 1 || t1.Inputs[0] < 0 || t1.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(t1.Index) {
			continue
		}
		t1Out := t1.Outputs[0]
		if !g.isInternal1(t1Out) {
			continue
		}
		ln := g.consumersByVal[t1Out][0]
		if ln.Operator != "LayerNormalization" || len(ln.Inputs) < 2 || len(ln.Outputs) < 1 ||
			ln.Inputs[0] != t1Out || ln.Inputs[1] < 0 || ln.Outputs[0] < 0 ||
			(len(ln.Outputs) > 1 && ln.Outputs[1] >= 0) || (len(ln.Outputs) > 2 && ln.Outputs[2] >= 0) ||
			(ln.Axis != -1 && ln.Axis != 3) || !(ln.Epsilon > 0 && ln.Epsilon <= math.MaxFloat32) ||
			p.stepAlreadyClaimedByPhaseB(ln.Index) ||
			p.stepNeedsFloat32[t1.Index] != p.stepNeedsFloat32[ln.Index] {
			continue
		}
		lnOut := ln.Outputs[0]
		if !g.isInternal1(lnOut) {
			continue
		}
		t2 := g.consumersByVal[lnOut][0]
		if t2.Operator != "Transpose" || !t2.PermutationSet || !slices.Equal(t2.Permutation, []int64{0, 3, 1, 2}) ||
			len(t2.Inputs) != 1 || t2.Inputs[0] != lnOut || len(t2.Outputs) != 1 || t2.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(t2.Index) ||
			p.stepNeedsFloat32[t1.Index] != p.stepNeedsFloat32[t2.Index] {
			continue
		}
		wIdx := ln.Inputs[1]
		if wIdx >= len(constants) || constants[wIdx] == nil || constants[wIdx].DataType() != Float32 || constants[wIdx].Rank() != 1 {
			continue
		}
		channels := constants[wIdx].Borrow().Shape()[0]
		if channels <= 0 {
			continue
		}
		wVals, wErr := constants[wIdx].Float32Values()
		if wErr != nil || int64(len(wVals)) != channels {
			continue
		}
		paramDType := p.options.WeightPrecision.gpuDType()
		if p.stepNeedsFloat32[t1.Index] || p.options.ActivationPrecision == ActivationFloat32 {
			paramDType = gpu.Float32
		}
		wTensor, wErr := p.uploadTensor([]int64{channels}, paramDType, wVals)
		if wErr != nil {
			return fmt.Errorf("upload Metal fused Transpose-LN-Transpose weight: %w", wErr)
		}
		var bTensor *gpu.Tensor
		if len(ln.Inputs) > 2 && ln.Inputs[2] >= 0 {
			bIdx := ln.Inputs[2]
			if bIdx >= len(constants) || constants[bIdx] == nil || constants[bIdx].DataType() != Float32 || constants[bIdx].Rank() != 1 || constants[bIdx].Borrow().Shape()[0] != channels {
				_ = wTensor.Close()
				continue
			}
			bVals, bErr := constants[bIdx].Float32Values()
			if bErr != nil || int64(len(bVals)) != channels {
				_ = wTensor.Close()
				continue
			}
			if bTensor, bErr = p.uploadTensor([]int64{channels}, paramDType, bVals); bErr != nil {
				_ = wTensor.Close()
				return fmt.Errorf("upload Metal fused Transpose-LN-Transpose bias: %w", bErr)
			}
		}

		p.fusedLNChFirst[t1.Index] = fusedLNChFirstInfo{
			firstStepIndex: t1.Index,
			finalStepIndex: t2.Index,
			inputIndex:     t1.Inputs[0],
			channels:       channels,
			epsilon:        ln.Epsilon,
			weight:         wTensor,
			bias:           bTensor,
		}
		p.fusedLNChFirstSkip[ln.Index] = t1.Index
		p.fusedLNChFirstFinal[t2.Index] = t1.Index
	}
	return nil
}

// detectFusedSplitQKV matches DINOv2 / ViT packed QKV unpack subgraphs:
// Split(qkv [B, S, 3*H*D], axis=-1, 3 equal chunks)
// -> [optional 3x Add(1D bias_i [H*D])] -> 3x Reshape([B, S, H, D]) -> 3x Transpose([0,2,1,3]).
// Must run AFTER detectFusedSDPA so fusedSDPATransposeRewrite is already populated.
func (p *metalPlan) detectFusedSplitQKV(
	ctx context.Context,
	values []operators.Value,
	steps []operators.Step,
	constants []*graph.Constant,
	lifetimes *valueLifetimes,
	outputNames map[string]int,
) error {
	if lifetimes == nil {
		return nil
	}
	g := newPhaseBGraphIndex(values, steps, constants, lifetimes, outputNames)
	samePrec := func(a, b int) bool { return p.stepNeedsFloat32[a] == p.stepNeedsFloat32[b] }

	for _, splitStep := range steps {
		if err := ctx.Err(); err != nil {
			return err
		}
		if splitStep.Operator != "Split" || len(splitStep.Inputs) < 1 || splitStep.Inputs[0] < 0 ||
			len(splitStep.Outputs) != 3 || p.stepAlreadyClaimedByPhaseB(splitStep.Index) {
			continue
		}
		qkvIdx := splitStep.Inputs[0]
		qkvInfo := values[qkvIdx].Info
		if !qkvInfo.ShapeKnown || (len(qkvInfo.Dimensions) != 2 && len(qkvInfo.Dimensions) != 3) {
			continue
		}
		rank := len(qkvInfo.Dimensions)
		axis := splitStep.Axis
		if axis < 0 {
			axis += int64(rank)
		}
		if axis != int64(rank-1) {
			continue
		}
		lastDim := qkvInfo.Dimensions[rank-1]
		if lastDim.Kind != graph.FixedDimension || lastDim.Value <= 0 || lastDim.Value%3 != 0 {
			continue
		}
		chunkWidth := lastDim.Value / 3

		// Verify split sizes are [chunkWidth, chunkWidth, chunkWidth] if specified.
		if len(splitStep.Inputs) > 1 && splitStep.Inputs[1] >= 0 {
			spConst := constants[splitStep.Inputs[1]]
			if spConst == nil {
				// Look up non-float constant from values default/producer if needed; check shape of outputs instead.
			} else if vals, sErr := spConst.Int64Values(); sErr == nil {
				if len(vals) != 3 || vals[0] != chunkWidth || vals[1] != chunkWidth || vals[2] != chunkWidth {
					continue
				}
			}
		}

		// Trace each of the 3 branches: optional Add(1D const bias) -> Reshape([..., H, D]) -> Transpose([0,2,1,3]).
		var (
			biasIndices [3]int
			hasBias     = false
			skipSteps   []int
			finalSteps  [3]int
			heads       int64
			headDim     int64
			valid       = true
		)
		for b := range 3 {
			biasIndices[b] = -1
			curVal := splitStep.Outputs[b]
			if !g.isInternal1(curVal) {
				valid = false
				break
			}
			// Check static output chunk width if known.
			if cInfo := values[curVal].Info; cInfo.ShapeKnown && len(cInfo.Dimensions) == rank {
				d := cInfo.Dimensions[rank-1]
				if d.Kind == graph.FixedDimension && d.Value != chunkWidth {
					valid = false
					break
				}
			}
			next := g.consumersByVal[curVal][0]
			if p.stepAlreadyClaimedByPhaseB(next.Index) || !samePrec(splitStep.Index, next.Index) {
				valid = false
				break
			}
			// Optional Add(1D bias)
			if next.Operator == "Add" && len(next.Inputs) == 2 && len(next.Outputs) == 1 && next.Outputs[0] >= 0 {
				bIdx := next.Inputs[0]
				if bIdx == curVal {
					bIdx = next.Inputs[1]
				}
				if bIdx < 0 || bIdx >= len(constants) || constants[bIdx] == nil || constants[bIdx].DataType() != Float32 ||
					constants[bIdx].Rank() != 1 || constants[bIdx].Borrow().Shape()[0] != chunkWidth {
					valid = false
					break
				}
				biasIndices[b] = bIdx
				hasBias = true
				skipSteps = append(skipSteps, next.Index)
				curVal = next.Outputs[0]
				if !g.isInternal1(curVal) {
					valid = false
					break
				}
				next = g.consumersByVal[curVal][0]
				if p.stepAlreadyClaimedByPhaseB(next.Index) || !samePrec(splitStep.Index, next.Index) {
					valid = false
					break
				}
			}
			// Required Reshape -> 4D [B, S, H, D]
			if next.Operator != "Reshape" || len(next.Inputs) != 2 || next.Inputs[0] != curVal ||
				len(next.Outputs) != 1 || next.Outputs[0] < 0 {
				valid = false
				break
			}
			rOut := next.Outputs[0]
			rInfo := values[rOut].Info
			if !g.isInternal1(rOut) || !rInfo.ShapeKnown || len(rInfo.Dimensions) != 4 ||
				rInfo.Dimensions[2].Kind != graph.FixedDimension || rInfo.Dimensions[3].Kind != graph.FixedDimension {
				valid = false
				break
			}
			bh, bd := rInfo.Dimensions[2].Value, rInfo.Dimensions[3].Value
			if bh <= 0 || bd <= 0 || bh*bd != chunkWidth {
				valid = false
				break
			}
			if b == 0 {
				heads, headDim = bh, bd
			} else if bh != heads || bd != headDim {
				valid = false
				break
			}
			skipSteps = append(skipSteps, next.Index)
			// Required Transpose -> [0, 2, 1, 3] (taking fusedSDPATransposeRewrite into account!)
			trStep := g.consumersByVal[rOut][0]
			if trStep.Operator != "Transpose" || len(trStep.Inputs) != 1 || trStep.Inputs[0] != rOut ||
				len(trStep.Outputs) != 1 || trStep.Outputs[0] < 0 ||
				p.stepAlreadyClaimedByPhaseB(trStep.Index) || !samePrec(splitStep.Index, trStep.Index) {
				valid = false
				break
			}
			effPerm := trStep.Permutation
			if rewrite, ok := p.fusedSDPATransposeRewrite[trStep.Index]; ok {
				effPerm = rewrite
			} else if !trStep.PermutationSet {
				valid = false
				break
			}
			if !slices.Equal(effPerm, []int64{0, 2, 1, 3}) {
				valid = false
				break
			}
			finalSteps[b] = trStep.Index
		}
		if !valid {
			continue
		}
		// Require either all 3 branches have bias or none do.
		if hasBias && (biasIndices[0] < 0 || biasIndices[1] < 0 || biasIndices[2] < 0) {
			continue
		}

		var biasTensor, biasF32Tensor *gpu.Tensor
		if hasBias {
			concat := make([]float32, 3*chunkWidth)
			readOK := true
			for b := range 3 {
				vals, rErr := constants[biasIndices[b]].Float32Values()
				if rErr != nil || int64(len(vals)) != chunkWidth {
					readOK = false
					break
				}
				copy(concat[int64(b)*chunkWidth:], vals)
			}
			if !readOK {
				continue
			}
			var uErr error
			if biasF32Tensor, uErr = p.uploadTensor([]int64{3 * chunkWidth}, gpu.Float32, concat); uErr != nil {
				return fmt.Errorf("upload Metal SplitQKVTranspose4D FP32 bias: %w", uErr)
			}
			if p.options.ActivationPrecision == ActivationFloat16 && !p.stepNeedsFloat32[splitStep.Index] {
				if biasTensor, uErr = p.uploadTensor([]int64{3 * chunkWidth}, gpu.Float16, concat); uErr != nil {
					_ = biasF32Tensor.Close()
					return fmt.Errorf("upload Metal SplitQKVTranspose4D FP16 bias: %w", uErr)
				}
			} else {
				biasTensor = biasF32Tensor
			}
		}

		// Determine which final step runs first in topological order so DeviceOps++ happens once.
		firstFinal := finalSteps[0]
		for b := 1; b < 3; b++ {
			if g.stepPos[finalSteps[b]] < g.stepPos[firstFinal] {
				firstFinal = finalSteps[b]
			}
		}

		p.fusedSplitQKV[splitStep.Index] = fusedSplitQKVInfo{
			splitStepIndex: splitStep.Index,
			heads:          int(heads),
			headDim:        headDim,
			bias:           biasTensor,
			biasF32:        biasF32Tensor,
			firstFinalStep: firstFinal,
		}
		for _, sk := range skipSteps {
			p.fusedSplitQKVSkip[sk] = splitStep.Index
		}
		for b := range 3 {
			p.fusedSplitQKVFinal[finalSteps[b]] = fusedSplitQKVOut{
				splitStepIndex: splitStep.Index,
				branch:         b,
			}
		}
	}
	return nil
}

func (m *metalEvaluation) tryFusedSplitQKVStart(e *evaluation, step operators.Step, info fusedSplitQKVInfo) (handled bool, err error) {
	inIdx := step.Inputs[0]
	inType, inShape := m.valueMeta(e, inIdx)
	if inType != Float32 || (len(inShape) != 2 && len(inShape) != 3) || !validGPUShape(inShape) {
		return false, nil
	}
	var batch, seqLen, width int64
	if len(inShape) == 2 {
		batch, seqLen, width = 1, inShape[0], inShape[1]
	} else {
		batch, seqLen, width = inShape[0], inShape[1], inShape[2]
	}
	if width != int64(3*info.heads)*info.headDim {
		return false, nil
	}
	outShape := []int64{batch, int64(info.heads), seqLen, info.headDim}
	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	qkv, err := m.ensureDeviceInput(e, inIdx)
	if err != nil {
		return true, err
	}
	qkv, qkvTmpRoot, err := m.ensureDType(qkv, target)
	if err != nil {
		return true, err
	}
	defer m.releaseBuffer(qkvTmpRoot)

	var (
		tensors [3]*gpu.Tensor
		roots   [3]*gpu.Tensor
	)
	for b := range 3 {
		tensors[b], roots[b], err = m.acquireBufferForDType(target, outShape)
		if err != nil {
			for prev := range b {
				m.releaseBuffer(roots[prev])
			}
			return true, fmt.Errorf("allocate Metal SplitQKVTranspose4D output %d: %w", b, err)
		}
	}
	if err = m.ensureScope(); err != nil {
		for b := range 3 {
			m.releaseBuffer(roots[b])
		}
		return true, err
	}

	bias := info.biasF32
	if target == gpu.Float16 && info.bias != nil {
		bias = info.bias
	}
	if err = m.scope.SplitQKVTranspose4D(qkv, bias, tensors[0], tensors[1], tensors[2], info.heads); err != nil {
		for b := range 3 {
			m.releaseBuffer(roots[b])
		}
		return true, fmt.Errorf("encode Metal SplitQKVTranspose4D: %w", err)
	}

	if m.fusedSplitQKVOut == nil {
		m.fusedSplitQKVOut = make(map[int]*fusedSplitQKVResult, len(m.plan.fusedSplitQKV))
	}
	m.fusedSplitQKVOut[step.Index] = &fusedSplitQKVResult{
		tensors: tensors,
		roots:   roots,
		shape:   outShape,
	}
	return true, nil
}

// detectFusedLayerScale matches DINOv2 LayerScale:
// Mul(x, scale[D]) -> Add(residual, scaled) [-> LayerNormalization(axis=-1)].
// Must run BEFORE detectFusedAddLayerNorm so LayerScale+Add+LN claims all 3 ops.
func (p *metalPlan) detectFusedLayerScale(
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
	samePrec := func(a, b int) bool { return p.stepNeedsFloat32[a] == p.stepNeedsFloat32[b] }

	for _, mulStep := range steps {
		if mulStep.Operator != "Mul" || len(mulStep.Inputs) != 2 || len(mulStep.Outputs) != 1 ||
			mulStep.Inputs[0] < 0 || mulStep.Inputs[1] < 0 || mulStep.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(mulStep.Index) {
			continue
		}
		scaledIdx := mulStep.Outputs[0]
		if !g.isInternal1(scaledIdx) {
			continue
		}
		// Identify 1D scale[D] and >=2D x[..., D]
		var xIdx, scaleIdx int
		is1DScale := func(idx int) (int64, bool) {
			if c := constants[idx]; c != nil && c.DataType() == Float32 && c.Rank() == 1 && c.Len() > 1 {
				return c.Borrow().Shape()[0], true
			}
			if info := values[idx].Info; info.ShapeKnown && info.DataType == Float32 && len(info.Dimensions) == 1 &&
				info.Dimensions[0].Kind == graph.FixedDimension && info.Dimensions[0].Value > 1 {
				return info.Dimensions[0].Value, true
			}
			return 0, false
		}
		isTensorWithLastDim := func(idx int, d int64) bool {
			info := values[idx].Info
			if !info.ShapeKnown || len(info.Dimensions) < 2 {
				return false
			}
			last := info.Dimensions[len(info.Dimensions)-1]
			return last.Kind == graph.FixedDimension && last.Value == d
		}
		if d, ok := is1DScale(mulStep.Inputs[1]); ok && isTensorWithLastDim(mulStep.Inputs[0], d) {
			xIdx, scaleIdx = mulStep.Inputs[0], mulStep.Inputs[1]
		} else if d, ok := is1DScale(mulStep.Inputs[0]); ok && isTensorWithLastDim(mulStep.Inputs[1], d) {
			xIdx, scaleIdx = mulStep.Inputs[1], mulStep.Inputs[0]
		} else {
			continue
		}

		addStep := g.consumersByVal[scaledIdx][0]
		if addStep.Operator != "Add" || len(addStep.Inputs) != 2 || len(addStep.Outputs) != 1 ||
			addStep.Inputs[0] < 0 || addStep.Inputs[1] < 0 || addStep.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(addStep.Index) || !samePrec(mulStep.Index, addStep.Index) {
			continue
		}
		resIdx := addStep.Inputs[0]
		if resIdx == scaledIdx {
			resIdx = addStep.Inputs[1]
		}
		if resIdx == scaledIdx || (constants[resIdx] != nil && constants[resIdx].Rank() <= 1) {
			continue
		}
		if !g.isAvailableBefore(resIdx, mulStep.Index) {
			continue
		}
		// Require matching rank between residual and x if statically known.
		resInfo := values[resIdx].Info
		xInfo := values[xIdx].Info
		if resInfo.ShapeKnown && len(resInfo.Dimensions) != len(xInfo.Dimensions) {
			continue
		}

		sumIdx := addStep.Outputs[0]
		// Check if sumIdx feeds a LayerNormalization(axis=-1).
		lnIdx := -1
		wIdx, bIdx := -1, -1
		var lnAxis int64
		var eps float32
		for _, cand := range g.consumersByVal[sumIdx] {
			if cand.Operator != "LayerNormalization" || len(cand.Inputs) < 2 || len(cand.Outputs) < 1 ||
				cand.Inputs[0] != sumIdx || cand.Inputs[1] < 0 || cand.Outputs[0] < 0 ||
				(len(cand.Outputs) > 1 && cand.Outputs[1] >= 0) || (len(cand.Outputs) > 2 && cand.Outputs[2] >= 0) ||
				!(cand.Epsilon > 0 && cand.Epsilon <= math.MaxFloat32) ||
				p.stepAlreadyClaimedByPhaseB(cand.Index) || !samePrec(mulStep.Index, cand.Index) {
				continue
			}
			cw := cand.Inputs[1]
			cb := -1
			if len(cand.Inputs) > 2 && cand.Inputs[2] >= 0 {
				cb = cand.Inputs[2]
			}
			if !g.isAvailableBefore(cw, mulStep.Index) || (cb >= 0 && !g.isAvailableBefore(cb, mulStep.Index)) {
				continue
			}
			lnIdx = cand.Index
			wIdx = cw
			bIdx = cb
			lnAxis = cand.Axis
			eps = cand.Epsilon
			break
		}

		if lnIdx >= 0 {
			p.fusedLayerScale[mulStep.Index] = fusedLayerScaleInfo{
				mulStepIndex: mulStep.Index,
				addStepIndex: addStep.Index,
				lnStepIndex:  lnIdx,
				xIndex:       xIdx,
				scaleIndex:   scaleIdx,
				resIndex:     resIdx,
				weightIndex:  wIdx,
				biasIndex:    bIdx,
				lnAxis:       lnAxis,
				epsilon:      eps,
				needResOut:   !g.isInternal1(sumIdx),
			}
			p.fusedLayerScaleSkip[addStep.Index] = mulStep.Index
			p.fusedLayerScaleFinal[lnIdx] = mulStep.Index
		} else {
			p.fusedLayerScale[mulStep.Index] = fusedLayerScaleInfo{
				mulStepIndex: mulStep.Index,
				addStepIndex: addStep.Index,
				lnStepIndex:  -1,
				xIndex:       xIdx,
				scaleIndex:   scaleIdx,
				resIndex:     resIdx,
				weightIndex:  -1,
				biasIndex:    -1,
			}
			p.fusedLayerScaleFinal[addStep.Index] = mulStep.Index
		}
	}
}

func (m *metalEvaluation) tryFusedLayerScaleStart(e *evaluation, step operators.Step, info fusedLayerScaleInfo) (handled bool, err error) {
	xType, xShape := m.valueMeta(e, info.xIndex)
	resType, resShape := m.valueMeta(e, info.resIndex)
	scType, scShape := m.valueMeta(e, info.scaleIndex)
	if xType != Float32 || resType != Float32 || scType != Float32 ||
		!validGPUShape(xShape) || !slices.Equal(xShape, resShape) || len(xShape) < 2 ||
		len(scShape) != 1 || scShape[0] != xShape[len(xShape)-1] {
		return false, nil
	}
	width := xShape[len(xShape)-1]
	if info.lnStepIndex >= 0 {
		ax := info.lnAxis
		if ax < 0 {
			ax += int64(len(xShape))
		}
		if ax != int64(len(xShape)-1) {
			return false, nil
		}
		wType, wShape := m.valueMeta(e, info.weightIndex)
		if wType != Float32 || len(wShape) != 1 || wShape[0] != width {
			return false, nil
		}
		if info.biasIndex >= 0 {
			bType, bShape := m.valueMeta(e, info.biasIndex)
			if bType != Float32 || len(bShape) != 1 || bShape[0] != width {
				return false, nil
			}
		}
	}

	if err = m.validateAndReserve(e, xShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	res, err := m.ensureDeviceInput(e, info.resIndex)
	if err != nil {
		return true, err
	}
	res, resTmpRoot, err := m.ensureDType(res, target)
	if err != nil {
		return true, err
	}
	defer m.releaseBuffer(resTmpRoot)

	x, err := m.ensureDeviceInput(e, info.xIndex)
	if err != nil {
		return true, err
	}
	x, xTmpRoot, err := m.ensureDType(x, target)
	if err != nil {
		return true, err
	}
	defer m.releaseBuffer(xTmpRoot)

	scale, err := m.ensureDeviceInput(e, info.scaleIndex)
	if err != nil {
		return true, err
	}

	if info.lnStepIndex < 0 {
		dst, dstRoot, allocErr := m.acquireBufferForDType(target, xShape)
		if allocErr != nil {
			return true, fmt.Errorf("allocate Metal ChannelScaleResidualAdd dst: %w", allocErr)
		}
		if err = m.ensureScope(); err != nil {
			m.releaseBuffer(dstRoot)
			return true, err
		}
		if err = m.scope.ChannelScaleResidualAdd(res, x, scale, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal ChannelScaleResidualAdd: %w", err)
		}
		if m.fusedLayerScaleOut == nil {
			m.fusedLayerScaleOut = make(map[int]fusedLNResult, len(m.plan.fusedLayerScale))
		}
		m.fusedLayerScaleOut[step.Index] = fusedLNResult{
			tensor: dst,
			root:   dstRoot,
			shape:  slices.Clone(xShape),
		}
		return true, nil
	}

	weight, err := m.ensureDeviceInput(e, info.weightIndex)
	if err != nil {
		return true, err
	}
	var bias *gpu.Tensor
	if info.biasIndex >= 0 {
		if bias, err = m.ensureDeviceInput(e, info.biasIndex); err != nil {
			return true, err
		}
	}

	var (
		resOut      *gpu.Tensor
		resOutRoot  *gpu.Tensor
		normOut     *gpu.Tensor
		normOutRoot *gpu.Tensor
	)
	if info.needResOut {
		if resOut, resOutRoot, err = m.acquireBufferForDType(target, xShape); err != nil {
			return true, fmt.Errorf("allocate Metal ChannelScaleAddLayerNorm resOut: %w", err)
		}
	}
	if normOut, normOutRoot, err = m.acquireBufferForDType(target, xShape); err != nil {
		m.releaseBuffer(resOutRoot)
		return true, fmt.Errorf("allocate Metal ChannelScaleAddLayerNorm normOut: %w", err)
	}
	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(resOutRoot)
		m.releaseBuffer(normOutRoot)
		return true, err
	}
	if err = m.scope.ChannelScaleAddLayerNorm(resOut, normOut, res, x, scale, weight, bias, info.epsilon); err != nil {
		m.releaseBuffer(resOutRoot)
		m.releaseBuffer(normOutRoot)
		return true, fmt.Errorf("encode Metal ChannelScaleAddLayerNorm: %w", err)
	}

	if info.needResOut {
		if m.fusedLayerScaleResOut == nil {
			m.fusedLayerScaleResOut = make(map[int]fusedLNResult, len(m.plan.fusedLayerScale))
		}
		m.fusedLayerScaleResOut[step.Index] = fusedLNResult{
			tensor: resOut,
			root:   resOutRoot,
			shape:  slices.Clone(xShape),
		}
	}
	if m.fusedLayerScaleOut == nil {
		m.fusedLayerScaleOut = make(map[int]fusedLNResult, len(m.plan.fusedLayerScale))
	}
	m.fusedLayerScaleOut[step.Index] = fusedLNResult{
		tensor: normOut,
		root:   normOutRoot,
		shape:  slices.Clone(xShape),
	}
	return true, nil
}

// detectFusedGridSampleWeightedReduce matches RF-DETR deformable cross-attention:
// [optional Mul(2.0)->Sub(1.0) upstream of pure layout ops] + GridSample
// -> [optional Unsqueeze/Reshape] -> Mul(weights [N, 1, Q, P]) -> ReduceSum(axis=-1, keepdims=false)
// -> [optional Reshape([1, N*C, Q]) -> Transpose([0, 2, 1])].
func (p *metalPlan) detectFusedGridSampleWeightedReduce(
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
	producerByVal := make(map[int]operators.Step, len(steps))
	for _, s := range steps {
		for _, o := range s.Outputs {
			if o >= 0 {
				producerByVal[o] = s
			}
		}
	}
	samePrec := func(a, b int) bool { return p.stepNeedsFloat32[a] == p.stepNeedsFloat32[b] }

	for _, gs := range steps {
		if gs.Operator != "GridSample" || len(gs.Inputs) != 2 || len(gs.Outputs) != 1 ||
			gs.Inputs[0] < 0 || gs.Inputs[1] < 0 || gs.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(gs.Index) {
			continue
		}
		var mode gpu.GridSampleMode
		switch gs.GridSampleMode {
		case "", "linear", "bilinear":
			mode = gpu.GridSampleBilinear
		case "nearest":
			mode = gpu.GridSampleNearest
		default:
			continue
		}
		var padMode gpu.GridSamplePaddingMode
		switch gs.GridSamplePaddingMode {
		case "", "zeros":
			padMode = gpu.GridSamplePadZeros
		case "border":
			padMode = gpu.GridSamplePadBorder
		case "reflection":
			padMode = gpu.GridSamplePadReflection
		default:
			continue
		}

		curVal := gs.Outputs[0]
		var skipSteps []int
		// Skip optional single-consumer Unsqueeze / Reshape between GridSample and Mul.
		for range 3 {
			if !g.isInternal1(curVal) {
				break
			}
			cand := g.consumersByVal[curVal][0]
			if (cand.Operator == "Unsqueeze" || cand.Operator == "Reshape") &&
				len(cand.Inputs) >= 1 && cand.Inputs[0] == curVal && len(cand.Outputs) == 1 && cand.Outputs[0] >= 0 &&
				!p.stepAlreadyClaimedByPhaseB(cand.Index) && samePrec(gs.Index, cand.Index) {
				skipSteps = append(skipSteps, cand.Index)
				curVal = cand.Outputs[0]
				continue
			}
			break
		}
		if !g.isInternal1(curVal) {
			continue
		}
		mulStep := g.consumersByVal[curVal][0]
		if mulStep.Operator != "Mul" || len(mulStep.Inputs) != 2 || len(mulStep.Outputs) != 1 || mulStep.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(mulStep.Index) || !samePrec(gs.Index, mulStep.Index) {
			continue
		}
		wIdx := mulStep.Inputs[0]
		if wIdx == curVal {
			wIdx = mulStep.Inputs[1]
		}
		if wIdx < 0 || wIdx == curVal {
			continue
		}
		mulOut := mulStep.Outputs[0]
		if !g.isInternal1(mulOut) {
			continue
		}
		redStep := g.consumersByVal[mulOut][0]
		if redStep.Operator != "ReduceSum" || len(redStep.Inputs) < 1 || redStep.Inputs[0] != mulOut ||
			len(redStep.Outputs) != 1 || redStep.Outputs[0] < 0 || redStep.KeepDims ||
			p.stepAlreadyClaimedByPhaseB(redStep.Index) || !samePrec(gs.Index, redStep.Index) {
			continue
		}
		// Check ReduceSum axis == -1 or 3.
		axisOK := false
		if len(redStep.Axes) == 1 && (redStep.Axes[0] == -1 || redStep.Axes[0] == 3) {
			axisOK = true
		} else if len(redStep.Inputs) > 1 && redStep.Inputs[1] >= 0 {
			if c := values[redStep.Inputs[1]].Default; c != nil && c.DataType() == Int64 {
				if axVals, aErr := c.Int64Values(); aErr == nil && len(axVals) == 1 && (axVals[0] == -1 || axVals[0] == 3) {
					axisOK = true
				}
			}
			if !axisOK {
				if prod, ok := producerByVal[redStep.Inputs[1]]; ok && prod.Operator == "Constant" && prod.Constant != nil && prod.Constant.DataType() == Int64 {
					if axVals, aErr := prod.Constant.Int64Values(); aErr == nil && len(axVals) == 1 && (axVals[0] == -1 || axVals[0] == 3) {
						axisOK = true
					}
				}
			}
		}
		if !axisOK {
			continue
		}

		// Optional trailing Reshape([1, N*C, Q]) -> Transpose([0, 2, 1]) => transposeOut=true!
		finalStep := redStep
		transposeOut := false
		var outShape []int64
		redOut := redStep.Outputs[0]
		if g.isInternal1(redOut) {
			rStep := g.consumersByVal[redOut][0]
			if rStep.Operator == "Reshape" && len(rStep.Inputs) == 2 && rStep.Inputs[0] == redOut && len(rStep.Outputs) == 1 &&
				!p.stepAlreadyClaimedByPhaseB(rStep.Index) && samePrec(gs.Index, rStep.Index) && g.isInternal1(rStep.Outputs[0]) {
				rOut := rStep.Outputs[0]
				trStep := g.consumersByVal[rOut][0]
				if trStep.Operator == "Transpose" && trStep.PermutationSet && slices.Equal(trStep.Permutation, []int64{0, 2, 1}) &&
					len(trStep.Inputs) == 1 && trStep.Inputs[0] == rOut && len(trStep.Outputs) == 1 && trStep.Outputs[0] >= 0 &&
					!p.stepAlreadyClaimedByPhaseB(trStep.Index) && samePrec(gs.Index, trStep.Index) {
					if rShape, rOK := concreteFixedShape(values[rOut].Info); rOK && len(rShape) == 3 && rShape[0] == 1 {
						skipSteps = append(skipSteps, mulStep.Index, redStep.Index, rStep.Index)
						finalStep = trStep
						transposeOut = true
						outShape = []int64{1, rShape[2], rShape[1]}
					}
				}
			}
		}
		if !transposeOut {
			skipSteps = append(skipSteps, mulStep.Index)
		}

		// Check if grid input has an upstream single-consumer Mul(2.0) -> Sub(1.0) affine
		// (possibly separated by pure layout ops Reshape/Transpose/Gather(size-1) which commute with elementwise!).
		// Only absorb upstream affine when static input & grid shapes guarantee tryFusedGridSampleStart will not fall back.
		gridScale := float32(1.0)
		gridBias := float32(0.0)
		inInfo := values[gs.Inputs[0]].Info
		gInfo := values[gs.Inputs[1]].Info
		staticGSReady := inInfo.ShapeKnown && len(inInfo.Dimensions) == 4 &&
			gInfo.ShapeKnown && len(gInfo.Dimensions) == 4 &&
			gInfo.Dimensions[3].Kind == graph.FixedDimension && gInfo.Dimensions[3].Value == 2
		traceVal := gs.Inputs[1]
		for range 4 {
			if !staticGSReady || !g.isInternal1(traceVal) {
				break
			}
			prod, ok := producerByVal[traceVal]
			if !ok || p.stepAlreadyClaimedByPhaseB(prod.Index) || !samePrec(gs.Index, prod.Index) {
				break
			}
			if prod.Operator == "Reshape" || prod.Operator == "Transpose" || prod.Operator == "Gather" {
				traceVal = prod.Inputs[0]
				continue
			}
			// Match Sub(Mul(raw, scale), subVal)
			if prod.Operator == "Sub" && len(prod.Inputs) == 2 && prod.Inputs[0] >= 0 && prod.Inputs[1] >= 0 {
				if subC, okC := p.scalarFloat32Constants[prod.Inputs[1]]; okC && g.isInternal1(prod.Inputs[0]) {
					mulProd, okM := producerByVal[prod.Inputs[0]]
					if okM && mulProd.Operator == "Mul" && len(mulProd.Inputs) == 2 &&
						!p.stepAlreadyClaimedByPhaseB(mulProd.Index) && samePrec(gs.Index, mulProd.Index) {
						scVal := float32(0)
						scOK := false
						if c0, ok0 := p.scalarFloat32Constants[mulProd.Inputs[0]]; ok0 {
							scVal, scOK = c0, true
						} else if c1, ok1 := p.scalarFloat32Constants[mulProd.Inputs[1]]; ok1 {
							scVal, scOK = c1, true
						}
						if scOK && scVal != 0 {
							gridScale = scVal
							gridBias = -subC
							p.fusedGridSampleAffineSkip[mulProd.Index] = gs.Index
							p.fusedGridSampleAffineSkip[prod.Index] = gs.Index
						}
					}
				}
			}
			break
		}

		p.fusedGridSample[gs.Index] = fusedGridSampleInfo{
			gsStepIndex:    gs.Index,
			mulStepIndex:   mulStep.Index,
			redStepIndex:   redStep.Index,
			finalStepIndex: finalStep.Index,
			inputIndex:     gs.Inputs[0],
			gridIndex:      gs.Inputs[1],
			weightsIndex:   wIdx,
			mode:           mode,
			paddingMode:    padMode,
			alignCorners:   gs.GridSampleAlignCorners,
			gridScale:      gridScale,
			gridBias:       gridBias,
			transposeOut:   transposeOut,
			outShape:       outShape,
		}
		for _, sk := range skipSteps {
			p.fusedGridSampleSkip[sk] = gs.Index
		}
		p.fusedGridSampleFinal[finalStep.Index] = gs.Index
	}
}

func (m *metalEvaluation) tryFusedGridSampleStart(e *evaluation, step operators.Step, info fusedGridSampleInfo) (handled bool, err error) {
	inType, inShape := m.valueMeta(e, info.inputIndex)
	gType, gShape := m.valueMeta(e, info.gridIndex)
	if inType != Float32 || gType != Float32 || len(inShape) != 4 || len(gShape) != 4 ||
		!validGPUShape(inShape) || !validGPUShape(gShape) || gShape[0] != inShape[0] || gShape[3] != 2 {
		return false, nil
	}
	target := m.stepActivationDType(step.Index)
	inT, err := m.ensureDeviceInput(e, info.inputIndex)
	if err != nil {
		return true, err
	}
	inT, inTmpRoot, err := m.ensureDType(inT, target)
	if err != nil {
		return true, err
	}
	gridT, err := m.ensureDeviceInput(e, info.gridIndex)
	if err != nil {
		m.releaseBuffer(inTmpRoot)
		return true, err
	}
	gridT, gridTmpRoot, err := m.ensureDType(gridT, target)
	if err != nil {
		m.releaseBuffer(inTmpRoot)
		return true, err
	}

	inRoot := m.roots[info.inputIndex]
	if inTmpRoot == nil && inRoot != nil {
		m.refs[inRoot]++
	} else {
		inRoot = nil
	}
	gridRoot := m.roots[info.gridIndex]
	if gridTmpRoot == nil && gridRoot != nil {
		m.refs[gridRoot]++
	} else {
		gridRoot = nil
	}

	if m.fusedGridSampleHeld == nil {
		m.fusedGridSampleHeld = make(map[int]*fusedGridSampleHeld, len(m.plan.fusedGridSample))
	}
	m.fusedGridSampleHeld[step.Index] = &fusedGridSampleHeld{
		input:        inT,
		inputRoot:    inRoot,
		inputTmpRoot: inTmpRoot,
		grid:         gridT,
		gridRoot:     gridRoot,
		gridTmpRoot:  gridTmpRoot,
		inShape:      slices.Clone(inShape),
		gridShape:    slices.Clone(gShape),
		target:       target,
	}
	return true, nil
}

func (m *metalEvaluation) runFusedGridSample(e *evaluation, gsIdx int, info fusedGridSampleInfo) error {
	held := m.fusedGridSampleHeld[gsIdx]
	delete(m.fusedGridSampleHeld, gsIdx)
	defer m.releaseFusedGridSampleHeld(held)

	wType, wShape := m.valueMeta(e, info.weightsIndex)
	N, C := held.inShape[0], held.inShape[1]
	Q, P := held.gridShape[1], held.gridShape[2]
	if wType != Float32 || !validGPUShape(wShape) {
		return fmt.Errorf("invalid GridSample2DWeightedReduce weights shape %v", wShape)
	}
	wOK := (len(wShape) == 4 && wShape[0] == N && wShape[1] == 1 && wShape[2] == Q && wShape[3] == P) ||
		(len(wShape) == 3 && wShape[0] == N && wShape[1] == Q && wShape[2] == P)
	if !wOK {
		return fmt.Errorf("incompatible GridSample2DWeightedReduce weights shape %v for N=%d Q=%d P=%d", wShape, N, Q, P)
	}

	outShape := []int64{N, C, Q}
	if info.transposeOut {
		outShape = []int64{1, Q, N * C}
		if len(info.outShape) == 3 && info.outShape[0] == 1 && info.outShape[1] == Q && info.outShape[2] == N*C {
			outShape = slices.Clone(info.outShape)
		}
	}
	if err := m.validateAndReserve(e, outShape); err != nil {
		return err
	}

	wT, err := m.ensureDeviceInput(e, info.weightsIndex)
	if err != nil {
		return err
	}
	wT, wTmpRoot, err := m.ensureDType(wT, held.target)
	if err != nil {
		return err
	}
	defer m.releaseBuffer(wTmpRoot)

	dst, dstRoot, err := m.acquireBufferForDType(held.target, outShape)
	if err != nil {
		return fmt.Errorf("allocate Metal GridSample2DWeightedReduce dst: %w", err)
	}
	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return err
	}
	if err = m.scope.GridSample2DWeightedReduce(
		held.input, held.grid, wT, dst,
		info.mode, info.paddingMode, info.alignCorners,
		info.gridScale, info.gridBias, info.transposeOut,
	); err != nil {
		m.releaseBuffer(dstRoot)
		return fmt.Errorf("encode Metal GridSample2DWeightedReduce: %w", err)
	}
	if m.fusedGridSampleOut == nil {
		m.fusedGridSampleOut = make(map[int]fusedLNResult, len(m.plan.fusedGridSample))
	}
	m.fusedGridSampleOut[gsIdx] = fusedLNResult{
		tensor: dst,
		root:   dstRoot,
		shape:  outShape,
	}
	return nil
}

func (m *metalEvaluation) releaseFusedGridSampleHeld(held *fusedGridSampleHeld) {
	if held == nil {
		return
	}
	if held.inputRoot != nil {
		m.releaseBuffer(held.inputRoot)
	}
	m.releaseBuffer(held.inputTmpRoot)
	if held.gridRoot != nil {
		m.releaseBuffer(held.gridRoot)
	}
	m.releaseBuffer(held.gridTmpRoot)
}

// detectFusedInverseSigmoidAddSigmoid matches DETR iterative bounding-box refinement:
// Clip(ref, eps, 1-eps) -> Sub(1.0, c) -> Div(c, 1-c) -> Log -> Add(delta) -> Sigmoid.
func (p *metalPlan) detectFusedInverseSigmoidAddSigmoid(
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
	samePrec := func(a, b int) bool { return p.stepNeedsFloat32[a] == p.stepNeedsFloat32[b] }

	for _, clip := range steps {
		if clip.Operator != "Clip" || len(clip.Inputs) < 3 || clip.Inputs[0] < 0 ||
			clip.Inputs[1] < 0 || clip.Inputs[2] < 0 || len(clip.Outputs) != 1 || clip.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(clip.Index) {
			continue
		}
		minV, okMin := p.scalarFloat32Constants[clip.Inputs[1]]
		maxV, okMax := p.scalarFloat32Constants[clip.Inputs[2]]
		if !okMin || !okMax || !(minV > 0 && minV < 0.5) || math.Abs(float64(maxV-(1.0-minV))) > 1e-4 {
			continue
		}
		cIdx := clip.Outputs[0]
		if cIdx < 0 || cIdx >= len(lifetimes.consumers) || lifetimes.consumers[cIdx] != 2 || len(g.consumersByVal[cIdx]) != 2 {
			continue
		}
		if _, isOut := outputNames[values[cIdx].Name]; isOut {
			continue
		}
		// Consumers of cIdx must be Sub(1.0, c) and Div(c, 1-c).
		c0, c1 := g.consumersByVal[cIdx][0], g.consumersByVal[cIdx][1]
		var subStep, divStep operators.Step
		if c0.Operator == "Sub" && c1.Operator == "Div" {
			subStep, divStep = c0, c1
		} else if c1.Operator == "Sub" && c0.Operator == "Div" {
			subStep, divStep = c1, c0
		} else {
			continue
		}
		if len(subStep.Inputs) != 2 || subStep.Inputs[1] != cIdx || len(subStep.Outputs) != 1 ||
			p.stepAlreadyClaimedByPhaseB(subStep.Index) || !samePrec(clip.Index, subStep.Index) {
			continue
		}
		oneV, okOne := p.scalarFloat32Constants[subStep.Inputs[0]]
		if !okOne || math.Abs(float64(oneV-1.0)) > 1e-6 {
			continue
		}
		oneMinusC := subStep.Outputs[0]
		if !g.isInternal1(oneMinusC) {
			continue
		}
		if len(divStep.Inputs) != 2 || divStep.Inputs[0] != cIdx || divStep.Inputs[1] != oneMinusC ||
			len(divStep.Outputs) != 1 || p.stepAlreadyClaimedByPhaseB(divStep.Index) || !samePrec(clip.Index, divStep.Index) {
			continue
		}
		ratioIdx := divStep.Outputs[0]
		if !g.isInternal1(ratioIdx) {
			continue
		}
		logStep := g.consumersByVal[ratioIdx][0]
		if logStep.Operator != "Log" || len(logStep.Inputs) != 1 || logStep.Inputs[0] != ratioIdx ||
			len(logStep.Outputs) != 1 || p.stepAlreadyClaimedByPhaseB(logStep.Index) || !samePrec(clip.Index, logStep.Index) {
			continue
		}
		logitIdx := logStep.Outputs[0]
		if !g.isInternal1(logitIdx) {
			continue
		}
		addStep := g.consumersByVal[logitIdx][0]
		if addStep.Operator != "Add" || len(addStep.Inputs) != 2 || len(addStep.Outputs) != 1 ||
			p.stepAlreadyClaimedByPhaseB(addStep.Index) || !samePrec(clip.Index, addStep.Index) {
			continue
		}
		deltaIdx := addStep.Inputs[0]
		if deltaIdx == logitIdx {
			deltaIdx = addStep.Inputs[1]
		}
		if deltaIdx < 0 || deltaIdx == logitIdx {
			continue
		}
		sumIdx := addStep.Outputs[0]
		if !g.isInternal1(sumIdx) {
			continue
		}
		sigStep := g.consumersByVal[sumIdx][0]
		if sigStep.Operator != "Sigmoid" || len(sigStep.Inputs) != 1 || sigStep.Inputs[0] != sumIdx ||
			len(sigStep.Outputs) != 1 || sigStep.Outputs[0] < 0 ||
			p.stepAlreadyClaimedByPhaseB(sigStep.Index) || !samePrec(clip.Index, sigStep.Index) {
			continue
		}

		p.fusedInvSigAddSig[clip.Index] = fusedInvSigAddSigInfo{
			clipStepIndex:  clip.Index,
			addStepIndex:   addStep.Index,
			finalStepIndex: sigStep.Index,
			refIndex:       clip.Inputs[0],
			deltaIndex:     deltaIdx,
			eps:            minV,
		}
		p.fusedInvSigAddSigSkip[subStep.Index] = clip.Index
		p.fusedInvSigAddSigSkip[divStep.Index] = clip.Index
		p.fusedInvSigAddSigSkip[logStep.Index] = clip.Index
		p.fusedInvSigAddSigSkip[addStep.Index] = clip.Index
		p.fusedInvSigAddSigFinal[sigStep.Index] = clip.Index
	}
}

func (m *metalEvaluation) tryFusedInvSigStart(e *evaluation, step operators.Step, info fusedInvSigAddSigInfo) (handled bool, err error) {
	refType, refShape := m.valueMeta(e, info.refIndex)
	if refType != Float32 || !validGPUShape(refShape) {
		return false, nil
	}
	target := m.stepActivationDType(step.Index)
	refT, err := m.ensureDeviceInput(e, info.refIndex)
	if err != nil {
		return true, err
	}
	refT, refTmpRoot, err := m.ensureDType(refT, target)
	if err != nil {
		return true, err
	}
	refRoot := m.roots[info.refIndex]
	if refTmpRoot == nil && refRoot != nil {
		m.refs[refRoot]++
	} else {
		refRoot = nil
	}
	if m.fusedInvSigHeld == nil {
		m.fusedInvSigHeld = make(map[int]*fusedInvSigHeld, len(m.plan.fusedInvSigAddSig))
	}
	m.fusedInvSigHeld[step.Index] = &fusedInvSigHeld{
		ref:        refT,
		refRoot:    refRoot,
		refTmpRoot: refTmpRoot,
		shape:      slices.Clone(refShape),
		target:     target,
	}
	return true, nil
}

func (m *metalEvaluation) runFusedInvSig(e *evaluation, clipIdx int, info fusedInvSigAddSigInfo) error {
	held := m.fusedInvSigHeld[clipIdx]
	delete(m.fusedInvSigHeld, clipIdx)
	defer m.releaseFusedInvSigHeld(held)

	dType, dShape := m.valueMeta(e, info.deltaIndex)
	if dType != Float32 || !slices.Equal(dShape, held.shape) {
		return fmt.Errorf("incompatible InverseSigmoidAddSigmoid delta shape %v vs ref %v", dShape, held.shape)
	}
	if err := m.validateAndReserve(e, held.shape); err != nil {
		return err
	}
	deltaT, err := m.ensureDeviceInput(e, info.deltaIndex)
	if err != nil {
		return err
	}
	deltaT, deltaTmpRoot, err := m.ensureDType(deltaT, held.target)
	if err != nil {
		return err
	}
	defer m.releaseBuffer(deltaTmpRoot)

	dst, dstRoot, err := m.acquireBufferForDType(held.target, held.shape)
	if err != nil {
		return fmt.Errorf("allocate Metal InverseSigmoidAddSigmoid dst: %w", err)
	}
	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return err
	}
	if err = m.scope.InverseSigmoidAddSigmoid(held.ref, deltaT, dst, info.eps); err != nil {
		m.releaseBuffer(dstRoot)
		return fmt.Errorf("encode Metal InverseSigmoidAddSigmoid: %w", err)
	}
	if m.fusedInvSigOut == nil {
		m.fusedInvSigOut = make(map[int]fusedLNResult, len(m.plan.fusedInvSigAddSig))
	}
	m.fusedInvSigOut[clipIdx] = fusedLNResult{
		tensor: dst,
		root:   dstRoot,
		shape:  held.shape,
	}
	return nil
}

func (m *metalEvaluation) releaseFusedInvSigHeld(held *fusedInvSigHeld) {
	if held == nil {
		return
	}
	if held.refRoot != nil {
		m.releaseBuffer(held.refRoot)
	}
	m.releaseBuffer(held.refTmpRoot)
}

// isIdentityTransposeForShape reports whether permuting inShape by perm
// preserves the relative order of all axes with size > 1 (meaning memory layout
// is bit-identical and only a zero-copy view is needed).
func isIdentityTransposeForShape(inShape, perm []int64) bool {
	if len(inShape) != len(perm) || len(inShape) == 0 {
		return false
	}
	lastNonOne := int64(-1)
	for _, ax := range perm {
		if ax < 0 || int(ax) >= len(inShape) {
			return false
		}
		if inShape[ax] > 1 {
			if ax < lastNonOne {
				return false
			}
			lastNonOne = ax
		}
	}
	return true
}

func (m *metalEvaluation) releasePendingV021Fusions(src *metalEvaluation) {
	for idx, res := range src.fusedLayerScaleOut {
		m.releaseBuffer(res.root)
		delete(src.fusedLayerScaleOut, idx)
	}
	for idx, res := range src.fusedLayerScaleResOut {
		m.releaseBuffer(res.root)
		delete(src.fusedLayerScaleResOut, idx)
	}
	for idx, res := range src.fusedSplitQKVOut {
		if res != nil {
			for b := range 3 {
				m.releaseBuffer(res.roots[b])
			}
		}
		delete(src.fusedSplitQKVOut, idx)
	}
	for idx, held := range src.fusedGridSampleHeld {
		m.releaseFusedGridSampleHeld(held)
		delete(src.fusedGridSampleHeld, idx)
	}
	for idx, res := range src.fusedGridSampleOut {
		m.releaseBuffer(res.root)
		delete(src.fusedGridSampleOut, idx)
	}
	for idx, held := range src.fusedInvSigHeld {
		m.releaseFusedInvSigHeld(held)
		delete(src.fusedInvSigHeld, idx)
	}
	for idx, res := range src.fusedInvSigOut {
		m.releaseBuffer(res.root)
		delete(src.fusedInvSigOut, idx)
	}
}
