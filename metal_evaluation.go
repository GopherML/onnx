package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newMetalEvaluation(ctx context.Context, plan *metalPlan, cache *metalCache, valueCount int) (out *metalEvaluation) {
	var m metalEvaluation
	m.reset(ctx, plan, cache, valueCount)
	return &m
}

func (m *metalEvaluation) reset(ctx context.Context, plan *metalPlan, cache *metalCache, valueCount int) {
	m.ctx = ctx
	m.plan = plan
	m.cache = cache
	m.scope = nil
	if len(m.values) == valueCount {
		clear(m.values)
		clear(m.roots)
		clear(m.shapes)
		clear(m.int32AsFloat32)
		clear(m.int32AsInt32)
		clear(m.int64AsFloat32)
		clear(m.int64AsInt32)
		clear(m.boolAsFloat32)
		clear(m.boolAsInt32)
		clear(m.dynQuantShifted)
	} else {
		m.values = make([]*gpu.Tensor, valueCount)
		m.roots = make([]*gpu.Tensor, valueCount)
		m.shapes = make([][]int64, valueCount)
		m.int32AsFloat32 = make([]bool, valueCount)
		m.int32AsInt32 = make([]bool, valueCount)
		m.int64AsFloat32 = make([]bool, valueCount)
		m.int64AsInt32 = make([]bool, valueCount)
		m.boolAsFloat32 = make([]bool, valueCount)
		m.boolAsInt32 = make([]bool, valueCount)
		m.dynQuantShifted = make([]bool, valueCount)
	}
	if m.refs == nil {
		m.refs = make(map[*gpu.Tensor]int)
	} else {
		clear(m.refs)
	}
	if m.scopeLeased == nil {
		m.scopeLeased = make(map[*gpu.Tensor]bool)
	} else {
		clear(m.scopeLeased)
	}
	clear(m.views)
	m.views = m.views[:0]
	clear(m.scopeOwnedViews)
	m.parent = nil
	clear(m.foldedConvRan)
	clear(m.fusedConvActRan)
	clear(m.fusedLNOut)
	clear(m.fusedSDPAHeld)
	clear(m.fusedSDPAOut)
	clear(m.fusedQDQActive)
	clear(m.fusedGatherDQOut)
	clear(m.fusedLinearOut)
	clear(m.fusedAddLNOut)
	clear(m.fusedLayerScaleOut)
	clear(m.fusedLayerScaleResOut)
	clear(m.fusedSplitQKVOut)
	clear(m.fusedGridSampleHeld)
	clear(m.fusedGridSampleOut)
	clear(m.fusedInvSigHeld)
	clear(m.fusedInvSigOut)
	clear(m.deferredTransposes)
	m.shapeMemoCache = nil
	m.shapeMemoKey = ""
	m.shapeMemoHit = false
	m.shapeMemoRecording = false
	m.shapeMemoPending = nil
	m.stepPosition = -1
	m.stats = SessionGPUStats{Active: true}
	m.testOps = nil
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
	ctx                   context.Context
	plan                  *metalPlan
	cache                 *metalCache
	scope                 *gpu.Scope
	values                []*gpu.Tensor
	roots                 []*gpu.Tensor
	shapes                [][]int64
	int32AsFloat32        []bool
	int32AsInt32          []bool
	int64AsFloat32        []bool
	int64AsInt32          []bool
	boolAsFloat32         []bool
	boolAsInt32           []bool
	dynQuantShifted       []bool
	refs                  map[*gpu.Tensor]int
	scopeLeased           map[*gpu.Tensor]bool
	views                 []*gpu.Tensor
	scopeOwnedViews       map[*gpu.Tensor]struct{}
	parent                *metalEvaluation
	foldedConvRan         map[int]bool
	fusedConvActRan       map[int]bool
	fusedLNOut            map[int]fusedLNResult
	fusedSDPAHeld         map[int]*fusedSDPAHeld
	fusedSDPAOut          map[int]fusedLNResult
	fusedQDQActive        map[int]bool
	fusedGatherDQOut      map[int]fusedGatherDQResult
	fusedLinearOut        map[int]fusedLNResult
	fusedAddLNOut         map[int]fusedLNResult
	fusedLayerScaleOut    map[int]fusedLNResult
	fusedLayerScaleResOut map[int]fusedLNResult
	fusedSplitQKVOut      map[int]*fusedSplitQKVResult
	fusedGridSampleHeld   map[int]*fusedGridSampleHeld
	fusedGridSampleOut    map[int]fusedLNResult
	fusedInvSigHeld       map[int]*fusedInvSigHeld
	fusedInvSigOut        map[int]fusedLNResult
	deferredTransposes    map[int]deferredTranspose
	shapeMemoCache        *shapeMemoCache
	shapeMemoKey          string
	shapeMemoHit          bool
	shapeMemoRecording    bool
	shapeMemoPending      *shapeMemoEntry
	stepPosition          int
	stats                 SessionGPUStats
	testOps               *metalTestOps
}

// metalTestOps is an optional package-internal seam used only by non-Metal
// unit tests to exercise orchestration paths that otherwise require a live
// Metal device. It is always nil in production.
type metalTestOps struct {
	acquireBuffer   func(dtype gpu.DType, shape []int64) (*gpu.Tensor, *gpu.Tensor, error)
	uploadBuffer    func(dtype gpu.DType, shape []int64, values []float32) (*gpu.Tensor, *gpu.Tensor, error)
	uploadInt32     func(shape []int64, values []int32) (*gpu.Tensor, *gpu.Tensor, error)
	ensureDevice    func(valueIndex int) (*gpu.Tensor, error)
	ensureScope     func() error
	ensureDType     func(val *gpu.Tensor, target gpu.DType) (*gpu.Tensor, *gpu.Tensor, error)
	fill            func(dst *gpu.Tensor, value float32) error
	where           func(cond, x, y, dst *gpu.Tensor) error
	encodeInt32Op   func(op string, inputs []*gpu.Tensor, dst *gpu.Tensor, axis int) error
	downloadFloat32 func(src *gpu.Tensor, shape []int64, opName string) (*tensor.Tensor, error)
}

func (m *metalEvaluation) acquireOpBuffer(dtype gpu.DType, shape []int64) (*gpu.Tensor, *gpu.Tensor, error) {
	if m.testOps != nil && m.testOps.acquireBuffer != nil {
		return m.testOps.acquireBuffer(dtype, shape)
	}
	return m.acquireBufferForDType(dtype, shape)
}

func (m *metalEvaluation) ensureOpDevice(e *evaluation, valueIndex int) (*gpu.Tensor, error) {
	if m.testOps != nil && m.testOps.ensureDevice != nil {
		return m.testOps.ensureDevice(valueIndex)
	}
	return m.ensureDeviceInput(e, valueIndex)
}

func (m *metalEvaluation) ensureOpScope() error {
	if m.testOps != nil && m.testOps.ensureScope != nil {
		return m.testOps.ensureScope()
	}
	return m.ensureScope()
}

func (m *metalEvaluation) ensureOpDType(val *gpu.Tensor, target gpu.DType) (*gpu.Tensor, *gpu.Tensor, error) {
	if m.testOps != nil && m.testOps.ensureDType != nil {
		return m.testOps.ensureDType(val, target)
	}
	return m.ensureDType(val, target)
}

func (m *metalEvaluation) opFill(dst *gpu.Tensor, value float32) error {
	if m.testOps != nil && m.testOps.fill != nil {
		return m.testOps.fill(dst, value)
	}
	return m.scope.Fill(dst, value)
}

func (m *metalEvaluation) opWhere(cond, x, y, dst *gpu.Tensor) error {
	if m.testOps != nil && m.testOps.where != nil {
		return m.testOps.where(cond, x, y, dst)
	}
	return m.scope.Where(cond, x, y, dst)
}

func (m *metalEvaluation) downloadOpFloat32(src *gpu.Tensor, shape []int64, opName string) (*tensor.Tensor, error) {
	if m.testOps != nil && m.testOps.downloadFloat32 != nil {
		return m.testOps.downloadFloat32(src, shape, opName)
	}
	return m.downloadFloat32(src, shape, opName)
}

func (m *metalEvaluation) beginShapeMemo(e *evaluation) {
	if m == nil || m.shapeMemoCache == nil || !m.plan.shapeMemo.active {
		return
	}

	key := encodeInputShapeKeyWithGPU(&e.storage, m.shapes, m.plan.shapeMemo.inputIndices)
	m.shapeMemoKey = key
	if entry, ok := m.shapeMemoCache.lookup(key); ok && entry != nil {
		// Check live budget headroom for all cached boundary values before
		// committing to a hit; fall back to normal execution if tight.
		if err := e.storage.reserve(entry.bytes, 0); err != nil {
			return
		}

		for valIdx, bv := range entry.values {
			if bv.tensor != nil {
				e.storage.values[valIdx] = bv.tensor
			} else if !bv.ext.isZero() {
				e.storage.setExt(valIdx, bv.ext)
			}

			e.storage.markShared(valIdx)
		}

		m.shapeMemoHit = true
		return
	}

	m.shapeMemoRecording = true
	m.shapeMemoPending = &shapeMemoEntry{
		values: make(map[int]shapeMemoValue, len(m.plan.shapeMemo.boundaryValues)),
	}
}

func (m *metalEvaluation) captureShapeMemoBoundaries(e *evaluation, step operators.Step) {
	if !m.shapeMemoRecording || m.shapeMemoPending == nil || !m.plan.shapeMemo.isStepMemoized(m.stepPosition) {
		return
	}

	for _, outIdx := range step.Outputs {
		if !m.plan.shapeMemo.isBoundary(outIdx) {
			continue
		}

		// If the boundary value stayed GPU-only (not materialized on host),
		// abort memo recording for this shape signature so we never serve nil.
		var bv shapeMemoValue
		if e.storage.values[outIdx] != nil {
			bv.tensor = e.storage.values[outIdx]
			bv.bytes = bv.tensor.ByteSize()
		} else if e.storage.ext != nil && !e.storage.ext[outIdx].isZero() {
			bv.ext = e.storage.ext[outIdx]
			bv.bytes = bv.ext.byteSize()
		} else {
			m.shapeMemoRecording = false
			m.shapeMemoPending = nil
			return
		}

		if m.shapeMemoPending.bytes+bv.bytes > shapeMemoMaxBytes {
			m.shapeMemoRecording = false
			m.shapeMemoPending = nil
			return
		}

		e.storage.markShared(outIdx)
		m.shapeMemoPending.values[outIdx] = bv
		m.shapeMemoPending.bytes += bv.bytes
	}
}

func (m *metalEvaluation) commitShapeMemo() {
	if !m.shapeMemoRecording || m.shapeMemoPending == nil || m.shapeMemoCache == nil {
		return
	}

	if len(m.shapeMemoPending.values) == len(m.plan.shapeMemo.boundaryValues) {
		m.shapeMemoCache.store(m.shapeMemoKey, m.shapeMemoPending)
	}

	m.shapeMemoRecording = false
	m.shapeMemoPending = nil
}

func (m *metalEvaluation) tryStep(e *evaluation, step operators.Step) (handled bool, err error) {
	if m.shapeMemoHit && m.plan.shapeMemo.isStepMemoized(m.stepPosition) {
		return true, nil
	}

	// Phase B fused channel-first LayerNorm dispatch.
	if info, ok := m.plan.fusedLNChFirst[step.Index]; ok {
		if handled, err = m.tryFusedLNChFirstStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}

	if firstIdx, ok := m.plan.fusedLNChFirstSkip[step.Index]; ok {
		if _, ran := m.fusedLNOut[firstIdx]; ran {
			return true, nil
		}
	}

	if firstIdx, ok := m.plan.fusedLNChFirstFinal[step.Index]; ok {
		if res, ran := m.fusedLNOut[firstIdx]; ran {
			delete(m.fusedLNOut, firstIdx)
			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	// Phase B fused ScaledDotProductAttention dispatch.
	if _, ok := m.plan.fusedSDPAPreSkip[step.Index]; ok {
		inIdx := step.Inputs[0]
		if _, isScalar := m.plan.scalarFloat32Constants[inIdx]; isScalar && len(step.Inputs) > 1 {
			inIdx = step.Inputs[1]
		}
		outIdx := step.Outputs[0]
		inType, inShape := m.valueMeta(e, inIdx)
		if inType == Float32 && (len(inShape) == 3 || len(inShape) == 4) && validGPUShape(inShape) {
			var src *gpu.Tensor
			if src, err = m.ensureDeviceInput(e, inIdx); err != nil {
				return true, err
			}
			root := m.roots[inIdx]
			if root != nil {
				m.refs[root]++
			}
			m.values[outIdx] = src
			m.roots[outIdx] = root
			m.shapes[outIdx] = slices.Clone(inShape)
			return true, nil
		}
	}

	if _, ok := m.plan.fusedSDPATransposeSkip[step.Index]; ok {
		inIdx := step.Inputs[0]
		outIdx := step.Outputs[0]
		inType, inShape := m.valueMeta(e, inIdx)
		if inType == Float32 && (len(inShape) == 3 || len(inShape) == 4) && validGPUShape(inShape) {
			var src *gpu.Tensor
			if src, err = m.ensureDeviceInput(e, inIdx); err != nil {
				return true, err
			}

			root := m.roots[inIdx]
			if root != nil {
				m.refs[root]++
			}

			m.values[outIdx] = src
			m.roots[outIdx] = root
			m.shapes[outIdx] = slices.Clone(inShape)
			return true, nil
		}
	}

	if info, ok := m.plan.fusedSDPA[step.Index]; ok {
		if handled, err = m.tryFusedSDPAStart(e, info); handled || err != nil {
			return handled, err
		}
	}

	if mm1Idx, ok := m.plan.fusedSDPASkip[step.Index]; ok {
		if m.fusedSDPAHeld != nil && m.fusedSDPAHeld[mm1Idx] != nil {
			info := m.plan.fusedSDPA[mm1Idx]
			if info.transposeOut && step.Index == info.mm2StepIndex {
				if err = m.runFusedSDPATransposeOut(e, mm1Idx, info); err != nil {
					return true, err
				}
				return true, nil
			}
			if err = m.handleFusedSDPASkipStep(e, step, mm1Idx, info); err != nil {
				return true, err
			}

			return true, nil
		}
	}

	if mm1Idx, ok := m.plan.fusedSDPAFinal[step.Index]; ok {
		if m.fusedSDPAOut != nil {
			if res, ran := m.fusedSDPAOut[mm1Idx]; ran {
				delete(m.fusedSDPAOut, mm1Idx)
				return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
			}
		}
		if m.fusedSDPAHeld != nil && m.fusedSDPAHeld[mm1Idx] != nil {
			return true, m.finishFusedSDPA(e, step, mm1Idx, m.plan.fusedSDPA[mm1Idx])
		}
	}

	if info, ok := m.plan.fusedQDQSkip[step.Index]; ok {
		if handled, err = m.tryFusedQDQSkip(e, step, info); handled || err != nil {
			return handled, err
		}
	}

	if info, ok := m.plan.fusedQDQFinal[step.Index]; ok {
		if m.fusedQDQActive != nil && m.fusedQDQActive[step.Index] {
			delete(m.fusedQDQActive, step.Index)
			return m.tryFusedQDQFinish(e, step, info)
		}
	}

	if info, ok := m.plan.fusedGatherDQSkip[step.Index]; ok {
		if handled, err = m.tryFusedGatherDQStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}

	if _, ok := m.plan.fusedGatherDQFinal[step.Index]; ok {
		if res, ran := m.fusedGatherDQOut[step.Index]; ran {
			delete(m.fusedGatherDQOut, step.Index)
			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	// Phase B fused Linear (MatMul/Gemm + 1D row bias + optional GELU/ReLU) dispatch.
	if info, ok := m.plan.fusedLinear[step.Index]; ok {
		if handled, err = m.tryFusedLinearStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}

	if startIdx, ok := m.plan.fusedLinearSkip[step.Index]; ok {
		if _, ran := m.fusedLinearOut[startIdx]; ran {
			return true, nil
		}
	}

	if startIdx, ok := m.plan.fusedLinearFinal[step.Index]; ok {
		if res, ran := m.fusedLinearOut[startIdx]; ran {
			delete(m.fusedLinearOut, startIdx)
			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	// Phase B fused Residual Add + LayerNormalization dispatch.
	if info, ok := m.plan.fusedAddLN[step.Index]; ok {
		if handled, err = m.tryFusedAddLayerNormStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}

	if addIdx, ok := m.plan.fusedAddLNFinal[step.Index]; ok {
		if res, ran := m.fusedAddLNOut[addIdx]; ran {
			delete(m.fusedAddLNOut, addIdx)
			if m.plan.fusedAddLN[addIdx].needResOut {
				return true, m.publishGPUValueRecord(e, step.Outputs[0], res.tensor, res.root, res.shape)
			}

			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	// Phase B v0.21.0 fused SplitQKVTranspose4D dispatch.
	if info, ok := m.plan.fusedSplitQKV[step.Index]; ok {
		if handled, err = m.tryFusedSplitQKVStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}
	if splitIdx, ok := m.plan.fusedSplitQKVSkip[step.Index]; ok {
		if m.fusedSplitQKVOut != nil && m.fusedSplitQKVOut[splitIdx] != nil {
			return true, nil
		}
	}
	if outInfo, ok := m.plan.fusedSplitQKVFinal[step.Index]; ok {
		if res := m.fusedSplitQKVOut[outInfo.splitStepIndex]; res != nil {
			b := outInfo.branch
			ten, root := res.tensors[b], res.roots[b]
			res.tensors[b], res.roots[b] = nil, nil
			if res.tensors[0] == nil && res.tensors[1] == nil && res.tensors[2] == nil {
				delete(m.fusedSplitQKVOut, outInfo.splitStepIndex)
			}
			outShape := slices.Clone(res.shape)
			if _, isSDPARewrite := m.plan.fusedSDPATransposeRewrite[step.Index]; isSDPARewrite {
				outIdx := step.Outputs[0]
				m.values[outIdx] = ten
				m.roots[outIdx] = root
				m.shapes[outIdx] = outShape
				if step.Index == m.plan.fusedSplitQKV[outInfo.splitStepIndex].firstFinalStep {
					m.stats.DeviceOps++
				}
				return true, nil
			}
			if step.Index == m.plan.fusedSplitQKV[outInfo.splitStepIndex].firstFinalStep {
				return true, m.publishGPUValue(e, step.Outputs[0], ten, root, outShape)
			}
			return true, m.publishGPUValueRecord(e, step.Outputs[0], ten, root, outShape)
		}
	}

	// Phase B v0.21.0 fused LayerScale (ChannelScaleResidualAdd / ChannelScaleAddLayerNorm) dispatch.
	if info, ok := m.plan.fusedLayerScale[step.Index]; ok {
		if handled, err = m.tryFusedLayerScaleStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}
	if mulIdx, ok := m.plan.fusedLayerScaleSkip[step.Index]; ok {
		if _, ran := m.fusedLayerScaleOut[mulIdx]; ran {
			if resOut, hasRes := m.fusedLayerScaleResOut[mulIdx]; hasRes {
				delete(m.fusedLayerScaleResOut, mulIdx)
				return true, m.publishGPUValueRecord(e, step.Outputs[0], resOut.tensor, resOut.root, resOut.shape)
			}
			return true, nil
		}
	}
	if mulIdx, ok := m.plan.fusedLayerScaleFinal[step.Index]; ok {
		if res, ran := m.fusedLayerScaleOut[mulIdx]; ran {
			delete(m.fusedLayerScaleOut, mulIdx)
			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	// Phase B v0.21.0 fused GridSample2DWeightedReduce dispatch.
	if _, ok := m.plan.fusedGridSampleAffineSkip[step.Index]; ok {
		inIdx := step.Inputs[0]
		if _, isScalar := m.plan.scalarFloat32Constants[inIdx]; isScalar && len(step.Inputs) > 1 {
			inIdx = step.Inputs[1]
		}
		outIdx := step.Outputs[0]
		inType, inShape := m.valueMeta(e, inIdx)
		if inType == Float32 && validGPUShape(inShape) {
			var src *gpu.Tensor
			if src, err = m.ensureDeviceInput(e, inIdx); err != nil {
				return true, err
			}
			root := m.roots[inIdx]
			if root != nil {
				m.refs[root]++
			}
			m.values[outIdx] = src
			m.roots[outIdx] = root
			m.shapes[outIdx] = slices.Clone(inShape)
			return true, nil
		}
	}
	if info, ok := m.plan.fusedGridSample[step.Index]; ok {
		if handled, err = m.tryFusedGridSampleStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}
	if gsIdx, ok := m.plan.fusedGridSampleSkip[step.Index]; ok {
		if m.fusedGridSampleHeld != nil && m.fusedGridSampleHeld[gsIdx] != nil {
			info := m.plan.fusedGridSample[gsIdx]
			if step.Index == info.mulStepIndex {
				if err = m.runFusedGridSample(e, gsIdx, info); err != nil {
					return true, err
				}
			}
			return true, nil
		}
		if _, ran := m.fusedGridSampleOut[gsIdx]; ran {
			return true, nil
		}
	}
	if gsIdx, ok := m.plan.fusedGridSampleFinal[step.Index]; ok {
		if res, ran := m.fusedGridSampleOut[gsIdx]; ran {
			delete(m.fusedGridSampleOut, gsIdx)
			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	// Phase B v0.21.0 fused InverseSigmoidAddSigmoid dispatch.
	if info, ok := m.plan.fusedInvSigAddSig[step.Index]; ok {
		if handled, err = m.tryFusedInvSigStart(e, step, info); handled || err != nil {
			return handled, err
		}
	}
	if clipIdx, ok := m.plan.fusedInvSigAddSigSkip[step.Index]; ok {
		if m.fusedInvSigHeld != nil && m.fusedInvSigHeld[clipIdx] != nil {
			info := m.plan.fusedInvSigAddSig[clipIdx]
			if step.Index == info.addStepIndex {
				if err = m.runFusedInvSig(e, clipIdx, info); err != nil {
					return true, err
				}
			}
			return true, nil
		}
		if _, ran := m.fusedInvSigOut[clipIdx]; ran {
			return true, nil
		}
	}
	if clipIdx, ok := m.plan.fusedInvSigAddSigFinal[step.Index]; ok {
		if res, ran := m.fusedInvSigOut[clipIdx]; ran {
			delete(m.fusedInvSigOut, clipIdx)
			return true, m.publishGPUValue(e, step.Outputs[0], res.tensor, res.root, res.shape)
		}
	}

	switch step.Operator {
	case "Identity":
		return m.tryIdentity(e, step)
	case "MatMul":
		return m.tryMatMul(e, step)
	case "DynamicQuantizeLinear":
		return m.tryDynamicQuantizeLinear(e, step)
	case "MatMulInteger":
		return m.tryMatMulInteger(e, step)
	case "ConvInteger":
		return m.tryConvInteger(e, step)
	case "Gemm":
		return m.tryGemm(e, step)
	case "Add", "Sub", "Mul", "Div":
		return m.tryElementwise(e, step)
	case "Relu", "Sigmoid", "Tanh", "Gelu", "Silu", "Sqrt", "Abs", "Exp", "Erf", "Neg", "Sin", "Cos":
		return m.tryActivation(e, step)
	case "Reciprocal":
		return m.tryReciprocal(e, step)
	case "HardSigmoid":
		return m.tryHardSigmoid(e, step)
	case "HardSwish":
		return m.tryHardSwish(e, step)
	case "Pad":
		return m.tryPad(e, step)
	case "Tile":
		return m.tryTile(e, step)
	case "Einsum":
		return m.tryEinsum(e, step)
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
	case "Shape":
		return m.tryShape(e, step)
	case "Reshape", "Flatten", "Squeeze", "Unsqueeze":
		return m.tryShapeView(e, step)
	case "Gather":
		return m.tryGather(e, step)
	case "Conv":
		return m.tryConv(e, step)
	case "ConvTranspose":
		return m.tryConvTranspose(e, step)
	case "BatchNormalization":
		return m.tryBatchNorm(e, step)
	case "MaxPool", "AveragePool", "GlobalAveragePool":
		return m.tryPool2D(e, step)
	case "Concat":
		return m.tryConcat(e, step)
	case "Expand":
		return m.tryExpand(e, step)
	case "Split":
		return m.trySplit(e, step)
	case "ReduceMean":
		return m.tryReduceMean(e, step)
	case "ReduceSum", "ReduceMax", "ReduceMin":
		return m.tryReduceSum(e, step)
	case "GridSample":
		return m.tryGridSample(e, step)
	case "TopK":
		return m.tryTopK(e, step)
	case "GatherElements":
		return m.tryGatherElements(e, step)
	case "Pow":
		return m.tryPow(e, step)
	case "Resize":
		return m.tryResize(e, step)
	case "Slice":
		return m.trySlice(e, step)
	case "Where":
		return m.tryWhere(e, step)
	case "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "Equal":
		return m.tryCompare(e, step)
	case "And", "Or", "Not":
		return m.tryLogical(e, step)
	case "ConstantOfShape":
		return m.tryConstantOfShape(e, step)
	case "If":
		return m.tryIf(e, step)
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
	if err = m.publishLogicalAlias(e, outIdx, inIdx, m.values[inIdx], m.logicalDTypeOf(inIdx), shape); err != nil {
		return true, err
	}

	e.storage.values[outIdx] = e.storage.values[inIdx]
	return true, nil
}

func (m *metalEvaluation) tryActivation(e *evaluation, step operators.Step) (handled bool, err error) {
	if convStepIdx, fused := m.plan.fusedConvActStep[step.Index]; fused && m.fusedConvActRan[convStepIdx] {
		inIdx := step.Inputs[0]
		if m.values[inIdx] != nil {
			outIdx := step.Outputs[0]
			shape := m.shapes[inIdx]
			if err = e.checkValueShape(e.plan.values[outIdx], Float32, shape, ErrInvalidModel); err != nil {
				return true, operationError("run", err, e.plan.values[outIdx].Name)
			}

			root := m.roots[inIdx]
			if root != nil {
				m.refs[root]++
			}

			return true, m.publishGPUValue(e, outIdx, m.values[inIdx], root, shape)
		}
	}

	var (
		inIdx   = step.Inputs[0]
		inShape []int64
		ok      bool
	)

	if inShape, ok = m.float32InputShape(e, inIdx); !ok {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	gpuOutShape := nonEmptyGPUShape(inShape)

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
	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, fmt.Errorf("allocate Metal %s destination: %w", step.Operator, err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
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
	case "Silu":
		err = m.scope.SiLU(input, dst)
	case "Sqrt":
		err = m.scope.Sqrt(input, dst)
	case "Abs":
		err = m.scope.Abs(input, dst)
	case "Exp":
		err = m.scope.Exp(input, dst)
	case "Erf":
		err = m.scope.Erf(input, dst)
	case "Sin":
		err = m.scope.Sin(input, dst)
	case "Cos":
		err = m.scope.Cos(input, dst)
	case "Neg":
		err = m.scope.Scale(input, dst, -1)
	}

	if err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryReciprocal(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx := step.Inputs[0]
	inShape, ok := m.float32InputShape(e, inIdx)
	if !ok || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	gpuOutShape := nonEmptyGPUShape(inShape)

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		ones         *gpu.Tensor
		onesRoot     *gpu.Tensor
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
	if ones, onesRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, fmt.Errorf("allocate Metal Reciprocal ones: %w", err)
	}

	defer m.releaseBuffer(onesRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, fmt.Errorf("allocate Metal Reciprocal destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.scope.Fill(ones, 1); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Reciprocal fill: %w", err)
	}

	if err = m.scope.Div(ones, input, dst); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Reciprocal div: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryHardSigmoid(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx := step.Inputs[0]
	inShape, ok := m.float32InputShape(e, inIdx)
	if !ok || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	alpha := step.Alpha
	beta := step.Beta
	target := m.stepActivationDType(step.Index)
	gpuOutShape := nonEmptyGPUShape(inShape)

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		scaled       *gpu.Tensor
		scaledRoot   *gpu.Tensor
		betaBuf      *gpu.Tensor
		betaRoot     *gpu.Tensor
		sumBuf       *gpu.Tensor
		sumRoot      *gpu.Tensor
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
	if scaled, scaledRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(scaledRoot)
	if betaBuf, betaRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(betaRoot)
	if sumBuf, sumRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(sumRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.scope.Scale(input, scaled, alpha); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSigmoid scale: %w", err)
	}

	if err = m.scope.Fill(betaBuf, beta); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSigmoid beta fill: %w", err)
	}

	if err = m.scope.Add(scaled, betaBuf, sumBuf); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSigmoid add: %w", err)
	}

	if err = m.scope.Clip(sumBuf, dst, 0, 1); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSigmoid clip: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryHardSwish(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx := step.Inputs[0]
	inShape, ok := m.float32InputShape(e, inIdx)
	if !ok || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	gpuOutShape := nonEmptyGPUShape(inShape)

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		scaled       *gpu.Tensor
		scaledRoot   *gpu.Tensor
		halfBuf      *gpu.Tensor
		halfRoot     *gpu.Tensor
		sumBuf       *gpu.Tensor
		sumRoot      *gpu.Tensor
		clipped      *gpu.Tensor
		clippedRoot  *gpu.Tensor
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
	if scaled, scaledRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(scaledRoot)
	if halfBuf, halfRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(halfRoot)
	if sumBuf, sumRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(sumRoot)
	if clipped, clippedRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	defer m.releaseBuffer(clippedRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, err
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.scope.Scale(input, scaled, float32(1.0/6.0)); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSwish scale: %w", err)
	}

	if err = m.scope.Fill(halfBuf, 0.5); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSwish fill: %w", err)
	}

	if err = m.scope.Add(scaled, halfBuf, sumBuf); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSwish add: %w", err)
	}

	if err = m.scope.Clip(sumBuf, clipped, 0, 1); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSwish clip: %w", err)
	}

	if err = m.scope.Mul(input, clipped, dst); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal HardSwish mul: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryPad(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	inIdx := step.Inputs[0]
	inType, inShape := m.valueMeta(e, inIdx)
	if (inType != Float32 && inType != Float16) || len(inShape) == 0 || len(inShape) > 6 || !validGPUShape(inShape) {
		return false, nil
	}

	padsTensor := e.storage.values[step.Inputs[1]]
	if padsTensor == nil || padsTensor.DataType() != Int64 || padsTensor.Rank() != 1 {
		return false, nil
	}

	var rawPads []int64
	if rawPads, err = padsTensor.Int64Values(); err != nil {
		return false, nil
	}

	var (
		axes    []int64
		hasAxes bool
	)

	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		axesTensor := e.storage.values[step.Inputs[3]]
		if axesTensor == nil || axesTensor.DataType() != Int64 || axesTensor.Rank() != 1 {
			return false, nil
		}

		if axes, err = axesTensor.Int64Values(); err != nil {
			return false, nil
		}

		hasAxes = true
	}

	var begins, ends []int64
	if begins, ends, err = operators.ResolvePadAxesAndAmounts(len(inShape), rawPads, axes, hasAxes); err != nil {
		return false, nil
	}

	var mode gpu.PadMode
	padModeName := step.PadMode
	if padModeName == "" {
		padModeName = "constant"
	}

	switch padModeName {
	case "constant":
		mode = gpu.PadModeConstant
	case "reflect":
		mode = gpu.PadModeReflect
	case "edge":
		mode = gpu.PadModeEdge
	default:
		return false, nil
	}

	var constVal float32
	if mode == gpu.PadModeConstant && len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
		if cvTensor := e.storage.values[step.Inputs[2]]; cvTensor != nil && cvTensor.DataType() == Float32 && cvTensor.Len() == 1 {
			vals, cvErr := cvTensor.Float32Values()
			if cvErr != nil {
				return false, nil
			}

			constVal = vals[0]
		} else if ext := extAt(e.storage.ext, step.Inputs[2]); !ext.isZero() && ext.dataType() == Float16 && len(ext.float16s.values) == 1 {
			constVal = float16ToFloat32(ext.float16s.values[0])
		} else {
			return false, nil
		}
	}

	rank := len(inShape)
	fullPads := make([]int64, rank*2)
	outShape := make([]int64, rank)
	for axis := 0; axis < rank; axis++ {
		outDim, axisErr := operators.ResolvePadAxis(inShape[axis], begins[axis], ends[axis], padModeName)
		if axisErr != nil {
			return false, nil
		}

		fullPads[axis] = begins[axis]
		fullPads[rank+axis] = ends[axis]
		outShape[axis] = outDim
	}

	if !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	if inType == Float16 {
		target = gpu.Float16
	}

	var (
		src        *gpu.Tensor
		srcTmpRoot *gpu.Tensor
		dst        *gpu.Tensor
		dstRoot    *gpu.Tensor
	)

	if src, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if src, srcTmpRoot, err = m.ensureDType(src, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(srcTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Pad destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.scope.Pad(dst, src, fullPads, mode, constVal); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Pad: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryTile(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	inIdx := step.Inputs[0]
	inType, inShape := m.valueMeta(e, inIdx)
	isGPUInt32 := m.values[inIdx] != nil && m.int64AsInt32[inIdx]
	outShape, repeats, ok := planTileGPU(inType, inShape, e.storage.values[step.Inputs[1]], isGPUInt32)
	if !ok {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var src *gpu.Tensor
	if isGPUInt32 {
		src = m.values[inIdx]
	} else if src, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if allRepeatsOne(repeats) {
		if isGPUInt32 {
			return true, m.publishInt64AsInt32Alias(e, step.Outputs[0], inIdx, src, outShape)
		}

		root := m.roots[inIdx]
		if root != nil {
			m.refs[root]++
		}

		return true, m.publishGPUValue(e, step.Outputs[0], src, root, outShape)
	}

	if !isGPUInt32 {
		return m.execTypedScopeOp(e, step.Index, step.Outputs[0], outShape, step.Inputs[:1], false, "Tile", func(in []*gpu.Tensor, dst *gpu.Tensor) error {
			return m.scope.Tile(in[0], dst, repeats)
		})
	}
	return m.execTypedScopeOp(e, step.Index, step.Outputs[0], outShape, nil, true, "Tile", func(_ []*gpu.Tensor, dst *gpu.Tensor) error {
		return m.scope.Tile(src, dst, repeats)
	})
}

func (m *metalEvaluation) recordViews(views ...*gpu.Tensor) {
	for _, v := range views {
		if v != nil {
			m.views = append(m.views, v)
		}
	}
}

func planEinsumMatMulShapes(bProd, mProd, nProd, kProd int64) (aShape, bShape, cShape []int64, batched bool) {
	if bProd == 1 {
		return []int64{mProd, kProd}, []int64{kProd, nProd}, []int64{mProd, nProd}, false
	}
	return []int64{bProd, mProd, kProd}, []int64{bProd, kProd, nProd}, []int64{bProd, mProd, nProd}, true
}

func (m *metalEvaluation) tryEinsum(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) != 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	aIdx := step.Inputs[0]
	bIdx := step.Inputs[1]
	aType, aShape := m.valueMeta(e, aIdx)
	bType, bShape := m.valueMeta(e, bIdx)
	if aType != Float32 || bType != Float32 || !validGPUShape(aShape) || !validGPUShape(bShape) {
		return false, nil
	}

	var resolved operators.ResolvedEinsum
	if resolved, err = operators.ResolveEinsum(step.EinsumEquation, [][]int64{aShape, bShape}); err != nil {
		return false, nil
	}

	if !validGPUShape(resolved.OutShape) {
		return false, nil
	}

	aLabels := resolved.Inputs[0]
	bLabels := resolved.Inputs[1]
	outLabels := resolved.Output
	numLabels := len(resolved.Sizes)

	aPos := make([]int, numLabels)
	bPos := make([]int, numLabels)
	oPos := make([]int, numLabels)
	for i := range aPos {
		aPos[i] = -1
		bPos[i] = -1
		oPos[i] = -1
	}

	for i, l := range aLabels {
		if aPos[l] >= 0 {
			return false, nil
		}

		aPos[l] = i
	}

	for i, l := range bLabels {
		if bPos[l] >= 0 {
			return false, nil
		}

		bPos[l] = i
	}

	for i, l := range outLabels {
		oPos[l] = i
	}

	var batchLabels, mLabels, nLabels, kLabels []int
	for l := 0; l < numLabels; l++ {
		inA := aPos[l] >= 0
		inB := bPos[l] >= 0
		inO := oPos[l] >= 0
		switch {
		case inA && inB && inO:
			batchLabels = append(batchLabels, l)
		case inA && !inB && inO:
			mLabels = append(mLabels, l)
		case !inA && inB && inO:
			nLabels = append(nLabels, l)
		case inA && inB && !inO:
			kLabels = append(kLabels, l)
		default:
			return false, nil
		}
	}

	if len(kLabels) == 0 || len(mLabels) == 0 || len(nLabels) == 0 {
		return false, nil
	}

	aTarget := make([]int, 0, len(aLabels))
	aTarget = append(aTarget, batchLabels...)
	aTarget = append(aTarget, mLabels...)
	aTarget = append(aTarget, kLabels...)
	aPerm := make([]int, len(aTarget))
	aPermShape := make([]int64, len(aTarget))
	for i, l := range aTarget {
		aPerm[i] = aPos[l]
		aPermShape[i] = resolved.Sizes[l]
	}

	bTarget := make([]int, 0, len(bLabels))
	bTarget = append(bTarget, batchLabels...)
	bTarget = append(bTarget, kLabels...)
	bTarget = append(bTarget, nLabels...)
	bPerm := make([]int, len(bTarget))
	bPermShape := make([]int64, len(bTarget))
	for i, l := range bTarget {
		bPerm[i] = bPos[l]
		bPermShape[i] = resolved.Sizes[l]
	}

	cLabels := make([]int, 0, len(outLabels))
	cLabels = append(cLabels, batchLabels...)
	cLabels = append(cLabels, mLabels...)
	cLabels = append(cLabels, nLabels...)
	cPos := make([]int, numLabels)
	cShape := make([]int64, len(cLabels))
	for i, l := range cLabels {
		cPos[l] = i
		cShape[i] = resolved.Sizes[l]
	}

	outPerm := make([]int, len(outLabels))
	for i, l := range outLabels {
		outPerm[i] = cPos[l]
	}

	isIdentityPerm := func(perm []int) bool {
		for i, p := range perm {
			if p != i {
				return false
			}
		}

		return true
	}

	bProd := int64(1)
	for _, l := range batchLabels {
		bProd *= resolved.Sizes[l]
	}

	mProd := int64(1)
	for _, l := range mLabels {
		mProd *= resolved.Sizes[l]
	}

	nProd := int64(1)
	for _, l := range nLabels {
		nProd *= resolved.Sizes[l]
	}

	kProd := int64(1)
	for _, l := range kLabels {
		kProd *= resolved.Sizes[l]
	}

	if err = m.validateAndReserve(e, resolved.OutShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	var (
		aDev     *gpu.Tensor
		aTmpRoot *gpu.Tensor
		bDev     *gpu.Tensor
		bTmpRoot *gpu.Tensor
	)

	if aDev, err = m.ensureDeviceInput(e, aIdx); err != nil {
		return true, err
	}

	if bDev, err = m.ensureDeviceInput(e, bIdx); err != nil {
		return true, err
	}

	if aDev, aTmpRoot, err = m.ensureDType(aDev, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(aTmpRoot)
	if bDev, bTmpRoot, err = m.ensureDType(bDev, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(bTmpRoot)
	if err = m.ensureScope(); err != nil {
		return true, err
	}

	var (
		aReady     = aDev
		aReadyRoot *gpu.Tensor
		bReady     = bDev
		bReadyRoot *gpu.Tensor
	)

	if !isIdentityPerm(aPerm) {
		if aReady, aReadyRoot, err = m.acquireBufferForDType(target, aPermShape); err != nil {
			return true, err
		}

		defer m.releaseBuffer(aReadyRoot)
		if err = m.scope.Transpose(aDev, aReady, aPerm); err != nil {
			return true, fmt.Errorf("encode Metal Einsum transpose A: %w", err)
		}
	}

	if !isIdentityPerm(bPerm) {
		if bReady, bReadyRoot, err = m.acquireBufferForDType(target, bPermShape); err != nil {
			return true, err
		}

		defer m.releaseBuffer(bReadyRoot)
		if err = m.scope.Transpose(bDev, bReady, bPerm); err != nil {
			return true, fmt.Errorf("encode Metal Einsum transpose B: %w", err)
		}
	}

	var (
		aView, bView, cView *gpu.Tensor
		cBuf                *gpu.Tensor
		cRoot               *gpu.Tensor
		vErr                error
	)

	aMatShape, bMatShape, cMatShape, batched := planEinsumMatMulShapes(bProd, mProd, nProd, kProd)
	if aView, vErr = m.scopeView(aReady, aMatShape); vErr != nil {
		return true, vErr
	}
	if bView, vErr = m.scopeView(bReady, bMatShape); vErr != nil {
		return true, vErr
	}
	if cBuf, cRoot, err = m.acquireBufferForDType(target, cMatShape); err != nil {
		return true, err
	}
	if batched {
		if err = m.scope.BatchedMatMul(aView, bView, cBuf); err != nil {
			m.releaseBuffer(cRoot)
			return true, fmt.Errorf("encode Metal Einsum BatchedMatMul: %w", err)
		}
	} else {
		if err = m.scope.MatMul(aView, bView, cBuf); err != nil {
			m.releaseBuffer(cRoot)
			return true, fmt.Errorf("encode Metal Einsum MatMul: %w", err)
		}
	}
	if isIdentityPerm(outPerm) {
		if cView, vErr = m.scopeValueView(cBuf, cShape); vErr != nil {
			m.releaseBuffer(cRoot)
			return true, vErr
		}

		return true, m.publishGPUValue(e, step.Outputs[0], cView, cRoot, resolved.OutShape)
	}
	if cView, vErr = m.scopeView(cBuf, cShape); vErr != nil {
		m.releaseBuffer(cRoot)
		return true, vErr
	}

	defer m.releaseBuffer(cRoot)
	var (
		outBuf  *gpu.Tensor
		outRoot *gpu.Tensor
	)

	if outBuf, outRoot, err = m.acquireBufferForDType(target, resolved.OutShape); err != nil {
		return true, err
	}

	if err = m.scope.Transpose(cView, outBuf, outPerm); err != nil {
		m.releaseBuffer(outRoot)
		return true, fmt.Errorf("encode Metal Einsum transpose out: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], outBuf, outRoot, resolved.OutShape)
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
		target       = m.stepActivationDType(step.Index)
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
		target       = m.stepActivationDType(step.Index)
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
	if m.skipForShapeMemo() {
		return false, nil
	}

	if len(step.Inputs) > 0 && step.Inputs[0] >= 0 && len(step.Outputs) > 0 && step.Outputs[0] >= 0 {
		if _, inShape := m.valueMeta(e, step.Inputs[0]); isZeroElementShape(inShape) && isSupportedEmptyHostDType(step.CastTo) {
			return true, m.publishEmptyHostValue(e, step.Outputs[0], step.CastTo, inShape)
		}
	}

	if step.CastTo == Bool {
		return m.tryCastToBool(e, step)
	}

	if handled, err = m.tryCastGPUInt32(e, step); handled || err != nil {
		return handled, err
	}

	if step.CastTo != Float32 {
		return false, nil
	}

	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	if (m.int32AsFloat32[inIdx] || m.int64AsFloat32[inIdx] || m.boolAsFloat32[inIdx]) && m.values[inIdx] != nil {
		return true, m.publishLogicalAlias(e, step.Outputs[0], inIdx, m.values[inIdx], Float32, m.shapes[inIdx])
	}

	inType, inShape = m.valueMeta(e, inIdx)
	if (inType == Int64 || inType == Bool) && validGPUShape(inShape) {
		var ok bool
		if inType == Int64 {
			_, ok, err = m.ensureInt64AsFloat32(e, inIdx)
		} else {
			_, ok, err = m.ensureBoolAsFloat32(e, inIdx)
		}

		if err != nil {
			return true, err
		}

		if ok {
			return true, m.publishLogicalAlias(e, step.Outputs[0], inIdx, m.values[inIdx], Float32, inShape)
		}

		return false, nil
	}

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

	target := metalCastTargetDType(input.DType())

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

func (m *metalEvaluation) tryCastToBool(e *evaluation, step operators.Step) (handled bool, err error) {
	inIdx := step.Inputs[0]
	outIdx := step.Outputs[0]
	if (m.boolAsFloat32[inIdx] || m.boolAsInt32[inIdx]) && m.values[inIdx] != nil {
		return true, m.publishLogicalAlias(e, outIdx, inIdx, m.values[inIdx], Bool, m.shapes[inIdx])
	}

	inType, inShape := m.valueMeta(e, inIdx)
	if inType != Float32 || len(inShape) == 0 || len(inShape) > 6 || !validGPUShape(inShape) {
		return false, nil
	}

	if m.values[inIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[outIdx] {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	var (
		input    *gpu.Tensor
		ones     *gpu.Tensor
		onesRoot *gpu.Tensor
		zeros    *gpu.Tensor
		zeroRoot *gpu.Tensor
		dst      *gpu.Tensor
		dstRoot  *gpu.Tensor
	)

	if input, err = m.ensureOpDevice(e, inIdx); err != nil {
		return true, err
	}

	target := metalCastTargetDType(input.DType())
	var inputTmpRoot *gpu.Tensor
	if input, inputTmpRoot, err = m.ensureOpDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if ones, onesRoot, err = m.acquireOpBuffer(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal Cast->Bool ones buffer: %w", err)
	}

	defer m.releaseBuffer(onesRoot)
	if zeros, zeroRoot, err = m.acquireOpBuffer(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal Cast->Bool zeros buffer: %w", err)
	}

	defer m.releaseBuffer(zeroRoot)
	if dst, dstRoot, err = m.acquireOpBuffer(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal Cast->Bool destination: %w", err)
	}

	if err = m.ensureOpScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.opFill(ones, 1.0); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Cast->Bool ones fill: %w", err)
	}

	if err = m.opFill(zeros, 0.0); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Cast->Bool zeros fill: %w", err)
	}

	if err = m.opWhere(input, ones, zeros, dst); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Cast->Bool where: %w", err)
	}

	if err = e.checkValueShape(e.plan.values[outIdx], Bool, inShape, ErrInvalidModel); err != nil {
		m.releaseBuffer(dstRoot)
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = dst
	m.roots[outIdx] = dstRoot
	m.shapes[outIdx] = inShape
	m.boolAsFloat32[outIdx] = true
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return true, nil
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

	if step.SchemaVersion < 13 && axis < len(inShape)-1 {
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

	target := m.stepActivationDType(step.Index)
	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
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

	target := m.stepActivationDType(step.Index)
	if isDeferred {
		right = deferred.srcTensor
	} else if len(rightShape) == 2 {
		if weightT, ok := m.plan.transposedWeights[rightIdx]; ok {
			right = weightT
			preTransposed = true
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

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal MatMul destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if isDeferred {
		if len(leftShape) == 2 && len(deferred.srcShape) == 2 {
			err = m.scope.MatMulRightTranspose(left, right, dst)
		} else if len(leftShape) > 2 && len(deferred.srcShape) == 2 {
			err = m.encodeFlattenedMatMulRightTranspose(left, leftShape, right, dst, outShape)
		} else {
			err = m.scope.BatchedMatMulRightTranspose(left, right, dst)
		}
	} else if preTransposed {
		if len(leftShape) == 2 {
			err = m.scope.MatMulRightTranspose(left, right, dst)
		} else {
			err = m.encodeFlattenedMatMulRightTranspose(left, leftShape, right, dst, outShape)
		}
	} else if len(leftShape) == 2 && len(rightShape) == 2 {
		err = m.scope.MatMul(left, right, dst)
	} else if len(leftShape) > 2 && len(rightShape) == 2 {
		err = m.encodeFlattenedMatMul(left, leftShape, right, dst, outShape)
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
		left2D      *gpu.Tensor
		dst2D       *gpu.Tensor
		left2DShape = [2]int64{outerRows, kDim}
		dst2DShape  = [2]int64{outerRows, nDim}
	)

	if left2D, err = m.scopeView(left, left2DShape[:]); err != nil {
		return err
	}

	if dst2D, err = m.scopeView(dst, dst2DShape[:]); err != nil {
		return err
	}

	return m.scope.MatMulRightTranspose(left2D, right, dst2D)
}

func (m *metalEvaluation) encodeFlattenedMatMul(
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
		left2D      *gpu.Tensor
		dst2D       *gpu.Tensor
		left2DShape = [2]int64{outerRows, kDim}
		dst2DShape  = [2]int64{outerRows, nDim}
	)

	if left2D, err = m.scopeView(left, left2DShape[:]); err != nil {
		return err
	}

	if dst2D, err = m.scopeView(dst, dst2DShape[:]); err != nil {
		return err
	}

	return m.scope.MatMul(left2D, right, dst2D)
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

	target := m.stepActivationDType(step.Index)
	if step.Gemm.TransposeA && !step.Gemm.TransposeB {
		target = gpu.Float32
	}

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
	if !preTransposed && !rightIsWeight {
		if right, rightTmpRoot, err = m.ensureDType(right, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(rightTmpRoot)
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Gemm destination: %w", err)
	}

	needAlpha := step.Gemm.Alpha != 1
	inPlaceRowBias := useBias && len(biasShape) == 1 && biasShape[0] == cols
	prodDst := dst
	var prodRoot *gpu.Tensor
	if needAlpha || (useBias && !inPlaceRowBias) {
		if prodDst, prodRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
			return true, fmt.Errorf("allocate Metal Gemm product buffer: %w", err)
		}
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	// Fast-path: fuse Gemm (Alpha=1, Beta=1, !TransposeA, 1D row bias) into one MatMulBiasAct dispatch.
	if !step.Gemm.TransposeA && !needAlpha && inPlaceRowBias && step.Gemm.Beta == 1 {
		var (
			bias        *gpu.Tensor
			biasTmpRoot *gpu.Tensor
		)

		if bias, err = m.ensureDeviceInput(e, biasIdx); err != nil {
			return true, err
		}

		if bias, biasTmpRoot, err = m.ensureDType(bias, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(biasTmpRoot)
		if step.Gemm.TransposeB || preTransposed {
			err = m.scope.MatMulRightTransposeBiasAct(left, right, bias, dst, gpu.MatMulActivationNone)
		} else {
			err = m.scope.MatMulBiasAct(left, right, bias, dst, gpu.MatMulActivationNone)
		}

		if err != nil {
			return true, fmt.Errorf("encode Metal Gemm fused bias: %w", err)
		}

		return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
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

		if leftT, leftTRoot, err = m.acquireBufferForDType(target, []int64{rows, kDim}); err != nil {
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
		if useBias && !inPlaceRowBias {
			if scaleDst, scaleRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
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

		if bias, biasTmpRoot, err = m.ensureDType(bias, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(biasTmpRoot)

		var (
			biasOperand    = bias
			scaledBias     *gpu.Tensor
			scaledBiasRoot *gpu.Tensor
		)

		if step.Gemm.Beta != 1 {
			if scaledBias, scaledBiasRoot, err = m.acquireBufferForDType(target, bias.Shape()); err != nil {
				return true, fmt.Errorf("allocate Metal Gemm beta buffer: %w", err)
			}

			if err = m.scope.Scale(bias, scaledBias, step.Gemm.Beta); err != nil {
				return true, fmt.Errorf("encode Metal Gemm beta scale: %w", err)
			}

			biasOperand = scaledBias
		}

		if inPlaceRowBias {
			err = m.scope.AddRowVector(dst, biasOperand)
		} else if slices.Equal(biasShape, outShape) {
			err = m.scope.Add(current, biasOperand, dst)
		} else {
			err = m.scope.AddBroadcast(current, biasOperand, dst)
		}

		if !inPlaceRowBias {
			m.releaseBuffer(currentRoot)
		}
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

	if m.values[leftIdx] == nil && m.values[rightIdx] == nil &&
		e.storage.values[leftIdx] != nil && e.storage.values[rightIdx] != nil &&
		m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[step.Outputs[0]] {
		return false, nil
	}

	if (len(leftShape) > 0 && !validGPUShape(leftShape)) || (len(rightShape) > 0 && !validGPUShape(rightShape)) {
		return false, nil
	}

	if outShape, err = tensor.BroadcastShape(leftShape, rightShape); err != nil || len(outShape) > 6 || (len(outShape) > 0 && !validGPUShape(outShape)) {
		return false, nil
	}

	if len(outShape) == 0 && m.values[leftIdx] == nil && m.values[rightIdx] == nil {
		return false, nil
	}

	gpuOutShape := outShape
	if len(gpuOutShape) == 0 {
		gpuOutShape = []int64{1}
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	if step.Operator == "Mul" {
		if scale, isLeftScalar := m.plan.scalarFloat32Constants[leftIdx]; isLeftScalar && slices.Equal(rightShape, outShape) {
			return m.encodeMetalScale(e, rightIdx, step.Outputs[0], outShape, scale, target)
		}

		if scale, isRightScalar := m.plan.scalarFloat32Constants[rightIdx]; isRightScalar && slices.Equal(leftShape, outShape) {
			return m.encodeMetalScale(e, leftIdx, step.Outputs[0], outShape, scale, target)
		}
	} else if step.Operator == "Div" {
		if denom, isRightScalar := m.plan.scalarFloat32Constants[rightIdx]; isRightScalar && slices.Equal(leftShape, outShape) {
			if inv, ok := exactReciprocalPowerOfTwo(denom); ok {
				return m.encodeMetalScale(e, leftIdx, step.Outputs[0], outShape, inv, target)
			}
		}
	} else if step.Operator == "Add" && leftIdx != rightIdx && len(outShape) > 0 {
		if handled, err = m.tryInPlaceAddRowVector(e, leftIdx, rightIdx, leftShape, rightShape, step.Outputs[0], outShape); handled || err != nil {
			return handled, err
		}

		if handled, err = m.tryInPlaceAddRowVector(e, rightIdx, leftIdx, rightShape, leftShape, step.Outputs[0], outShape); handled || err != nil {
			return handled, err
		}
	}

	var (
		sameShape    = slices.Equal(leftShape, rightShape)
		left         *gpu.Tensor
		leftTmpRoot  *gpu.Tensor
		right        *gpu.Tensor
		rightTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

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
	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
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

func (m *metalEvaluation) encodeMetalScale(
	e *evaluation,
	inputIdx int,
	outputIdx int,
	outShape []int64,
	scale float32,
	target gpu.DType,
) (handled bool, err error) {
	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inputIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	gpuOutShape := outShape
	if len(gpuOutShape) == 0 {
		gpuOutShape = []int64{1}
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, fmt.Errorf("allocate Metal Mul scale destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.Scale(input, dst, scale); err != nil {
		return true, fmt.Errorf("encode Metal Mul scale: %w", err)
	}

	return true, m.publishGPUValue(e, outputIdx, dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryInPlaceAddRowVector(
	e *evaluation,
	valIdx int,
	biasIdx int,
	valShape []int64,
	biasShape []int64,
	outputIdx int,
	outShape []int64,
) (handled bool, err error) {
	if len(valShape) < 2 || len(biasShape) != 1 || biasShape[0] != valShape[len(valShape)-1] || !slices.Equal(valShape, outShape) {
		return false, nil
	}

	if m.stepPosition < 0 || e.plan.lifetimes == nil || m.stepPosition >= len(e.plan.lifetimes.retire) {
		return false, nil
	}

	val := m.values[valIdx]
	root := m.roots[valIdx]
	if val == nil || root == nil || (val.DType() != gpu.Float32 && val.DType() != gpu.Float16) || m.refs[root] != 1 {
		return false, nil
	}

	owner := e.plan.lifetimes.owners[valIdx]
	if e.plan.lifetimes.pinned[owner] || !slices.Contains(e.plan.lifetimes.retire[m.stepPosition], owner) {
		return false, nil
	}

	var (
		bias        *gpu.Tensor
		biasTmpRoot *gpu.Tensor
	)

	if bias, err = m.ensureDeviceInput(e, biasIdx); err != nil {
		return true, err
	}

	if bias, biasTmpRoot, err = m.ensureDType(bias, val.DType()); err != nil {
		return true, err
	}

	defer m.releaseBuffer(biasTmpRoot)
	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if err = m.scope.AddRowVector(val, bias); err != nil {
		return true, fmt.Errorf("encode Metal Add row vector: %w", err)
	}

	// Transfer ownership of the retired buffer directly to outputIdx.
	m.values[valIdx] = nil
	m.roots[valIdx] = nil
	return true, m.publishGPUValue(e, outputIdx, val, root, outShape)
}

func exactReciprocalPowerOfTwo(v float32) (inv float32, ok bool) {
	bits := math.Float32bits(v)
	exp := (bits >> 23) & 0xff
	mant := bits & 0x7fffff
	if exp == 0 || exp == 0xff || mant != 0 {
		return 0, false
	}

	inv = 1 / v
	invBits := math.Float32bits(inv)
	invExp := (invBits >> 23) & 0xff
	if invExp == 0 || invExp == 0xff {
		return 0, false
	}

	return inv, true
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

	target := m.stepActivationDType(step.Index)
	if input, err = m.ensureDeviceInput(e, xIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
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

	if dst, dstRoot, err = m.acquireBufferForDType(target, xShape); err != nil {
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
	isInt64AsInt32 := inType == Int64 && m.values[inIdx] != nil && m.int64AsInt32[inIdx]
	isZeroIn := isZeroElementShape(inShape)
	if isZeroIn {
		if !isSupportedEmptyHostDType(inType) || len(inShape) == 0 {
			return false, nil
		}
	} else if (inType != Float32 && !isInt64AsInt32) || len(inShape) == 0 || len(inShape) > 6 || !validGPUShape(inShape) {
		return false, nil
	}

	rawPerm := step.Permutation
	isSDPARewrite := false
	if rewritePerm, ok := m.plan.fusedSDPATransposeRewrite[step.Index]; ok {
		rawPerm = rewritePerm
		isSDPARewrite = true
	} else if !step.PermutationSet {
		rawPerm = operators.ReversePermutation(len(inShape))
	}

	if err = operators.ValidatePermutation(rawPerm, len(inShape)); err != nil {
		return false, nil
	}

	if outShape, err = tensor.TransposeShape(inShape, rawPerm); err != nil {
		return false, nil
	}

	if isZeroElementShape(outShape) {
		return true, m.publishEmptyHostValue(e, step.Outputs[0], inType, outShape)
	}

	if !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	// Zero-copy view when Transpose only permutes size-1 axes on an already GPU-resident tensor.
	if !isSDPARewrite && !isInt64AsInt32 && m.values[inIdx] != nil && isIdentityTransposeForShape(inShape, rawPerm) {
		var view *gpu.Tensor
		if slices.Equal(m.values[inIdx].Shape(), outShape) {
			view = m.values[inIdx]
		} else if view, err = m.scopeValueView(m.values[inIdx], outShape); err != nil {
			return true, fmt.Errorf("create Metal identity Transpose view: %w", err)
		}
		m.bindAlias(step.Outputs[0], inIdx)
		return true, m.publishGPUValueRecord(e, step.Outputs[0], view, m.roots[step.Outputs[0]], outShape)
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

	if isSDPARewrite {
		outIdx := step.Outputs[0]
		m.values[outIdx] = dst
		m.roots[outIdx] = dstRoot
		m.shapes[outIdx] = outShape
		m.stats.DeviceOps++
		return true, nil
	}

	if isInt64AsInt32 {
		return true, m.publishInt64AsInt32(e, step.Outputs[0], dst, dstRoot, outShape)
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

func (m *metalEvaluation) tryShape(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) != 1 || step.Inputs[0] < 0 || len(step.Outputs) != 1 || step.Outputs[0] < 0 {
		return false, nil
	}

	var (
		inIdx      = step.Inputs[0]
		outIdx     = step.Outputs[0]
		isDeferred bool
	)

	if m.deferredTransposes != nil {
		_, isDeferred = m.deferredTransposes[inIdx]
	}

	if m.values[inIdx] == nil && !isDeferred {
		return false, nil
	}

	inShape := m.shapes[inIdx]
	if len(inShape) > e.plan.limits.MaxRank {
		return false, nil
	}

	start, end := operators.ShapeRange(step, len(inShape))
	outShape := []int64{int64(end - start)}
	outValues := inShape[start:end]

	var bytes int64
	if _, bytes, err = tensor.ValidateShape(outShape, Int64); err != nil {
		return true, fmt.Errorf("%w: Shape output: %w", ErrLimit, err)
	}

	if bytes > e.plan.limits.MaxTensorBytes {
		return true, fmt.Errorf("%w: Shape output bytes %d exceeds limit %d", ErrLimit, bytes, e.plan.limits.MaxTensorBytes)
	}

	if err = e.storage.reserve(bytes, 0); err != nil {
		return true, err
	}

	var (
		outTensor *tensor.Tensor
		cached    bool
	)
	if outTensor, cached, err = e.shapeCache.getOrCreate(outValues); err != nil {
		return true, fmt.Errorf("construct Metal metadata Shape destination: %w", err)
	}

	if err = e.checkValue(e.plan.values[outIdx], outTensor, ErrInvalidModel); err != nil {
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	e.storage.values[outIdx] = outTensor
	if cached {
		e.storage.markShared(outIdx)
	}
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
	isInt64 := inType == Int64
	isBool := inType == Bool
	isZeroIn := isZeroElementShape(inShape)
	if !isSupportedEmptyHostDType(inType) {
		return false, nil
	}

	if !isZeroIn && inType == Int32 {
		return false, nil
	}

	if (isInt64 || isBool) && !isZeroIn && m.values[inIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[step.Outputs[0]] {
		return false, nil
	}

	if (isInt64 || isBool) && m.shapeMemoRecording && m.plan.shapeMemo.isStepMemoized(m.stepPosition) {
		return false, nil
	}

	if isBool && !isZeroIn && m.values[inIdx] == nil {
		return false, nil
	}

	if len(inShape) == 0 {
		if step.Operator != "Reshape" && step.Operator != "Unsqueeze" {
			return false, nil
		}
	} else if !isZeroIn && !validGPUShape(inShape) {
		return false, nil
	}

	var axes []int64
	if step.SchemaVersion < 13 && (step.Operator == "Squeeze" || step.Operator == "Unsqueeze") && step.AxesSet {
		count := int64(len(step.Axes))
		if count > int64(e.plan.limits.MaxRank) ||
			(step.Operator == "Squeeze" && count > int64(len(inShape))) ||
			(step.Operator == "Unsqueeze" && count > int64(e.plan.limits.MaxRank-len(inShape))) {
			return false, nil
		}

		axes = step.Axes
	} else if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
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
		omitted := (step.SchemaVersion >= 13 && (len(step.Inputs) == 1 || step.Inputs[1] < 0)) || (step.SchemaVersion < 13 && !step.AxesSet)
		if omitted {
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

	if err != nil {
		return false, nil
	}

	if isZeroElementShape(outShape) {
		return true, m.publishEmptyHostValue(e, step.Outputs[0], inType, outShape)
	}

	if !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		input *gpu.Tensor
		view  *gpu.Tensor
	)

	isGPUInt32 := m.values[inIdx] != nil && m.int64AsInt32[inIdx]
	if isGPUInt32 {
		input = m.values[inIdx]
	} else if isInt64 {
		var ok bool
		if input, ok, err = m.ensureInt64AsFloat32(e, inIdx); err != nil {
			return true, err
		}

		if !ok {
			return false, nil
		}
	} else if isBool {
		if (!m.boolAsFloat32[inIdx] && !m.boolAsInt32[inIdx]) || m.values[inIdx] == nil {
			return false, nil
		}

		input = m.values[inIdx]
	} else if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if view, err = m.scopeValueView(input, outShape); err != nil {
		return true, fmt.Errorf("create Metal %s view: %w", step.Operator, err)
	}

	if isGPUInt32 {
		return true, m.publishInt64AsInt32Alias(e, step.Outputs[0], inIdx, view, outShape)
	}

	if isInt64 || isBool {
		return true, m.publishLogicalAlias(e, step.Outputs[0], inIdx, view, inType, outShape)
	}

	return true, m.publishGPUView(e, step.Outputs[0], inIdx, view, outShape)
}

func (m *metalEvaluation) tryGather(e *evaluation, step operators.Step) (handled bool, err error) {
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
	isDataInt32 := dataType == Int64 && m.values[dataIdx] != nil && m.int64AsInt32[dataIdx]
	if (dataType != Float32 && !isDataInt32) || indicesType != Int64 {
		return false, nil
	}

	if len(dataShape) == 0 || !validGPUShape(dataShape) {
		return false, nil
	}

	if len(indicesShape) > 0 && !validGPUShape(indicesShape) {
		return false, nil
	}

	indicesTensor := e.storage.values[indicesIdx]
	idxIsGPUInt32 := indicesTensor == nil && m.values[indicesIdx] != nil && m.int64AsInt32[indicesIdx]
	if indicesTensor == nil && !idxIsGPUInt32 {
		return false, nil
	}

	var axis int
	if axis, err = tensor.NormalizeAxis(step.Axis, len(dataShape)); err != nil {
		return false, nil
	}

	var outShape []int64
	if outShape, err = tensor.GatherShape(dataShape, indicesShape, step.Axis); err != nil {
		return false, nil
	}

	if len(outShape) == 0 || len(outShape) > e.plan.limits.MaxRank || !validGPUShape(outShape) {
		return false, nil
	}

	var (
		outer   int64 = 1
		axisDim       = dataShape[axis]
		inner   int64 = 1
	)

	for _, dim := range dataShape[:axis] {
		outer *= dim
	}

	for _, dim := range dataShape[axis+1:] {
		inner *= dim
	}

	if outer <= 0 || axisDim <= 0 || inner <= 0 {
		return false, nil
	}

	if idxIsGPUInt32 {
		numIndices := metalShapeElements(indicesShape)
		if outer != 1 || numIndices <= 0 || axisDim > math.MaxInt32 || numIndices*inner > math.MaxInt32 {
			return false, nil
		}

		if err = m.validateAndReserve(e, outShape); err != nil {
			return true, err
		}

		var (
			data    *gpu.Tensor
			data2D  *gpu.Tensor
			idxSrc  = m.values[indicesIdx]
			idxCol  *gpu.Tensor
			idx2D   *gpu.Tensor
			idxRoot *gpu.Tensor
			dst     *gpu.Tensor
			dstRoot *gpu.Tensor
			dst2D   *gpu.Tensor
		)

		if data, err = m.ensureDeviceInput(e, dataIdx); err != nil {
			return true, err
		}

		dstDType := gpu.Float32
		if isDataInt32 {
			dstDType = gpu.Int32
		} else if m.activationDType() == gpu.Float16 && data.DType() == gpu.Float16 {
			dstDType = gpu.Float16
		}

		if dst, dstRoot, err = m.acquireBufferForDType(dstDType, outShape); err != nil {
			return true, fmt.Errorf("allocate Metal Gather destination: %w", err)
		}

		if err = m.ensureScope(); err != nil {
			m.releaseBuffer(dstRoot)
			return true, err
		}

		data2DShape := []int64{axisDim, inner}
		if slices.Equal(data.Shape(), data2DShape) {
			data2D = data
		} else {
			if data2D, err = m.scopeView(data, data2DShape); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("create Metal Gather data view: %w", err)
			}
		}

		idxColShape := []int64{numIndices, 1}
		if slices.Equal(idxSrc.Shape(), idxColShape) {
			idxCol = idxSrc
		} else {
			if idxCol, err = m.scopeView(idxSrc, idxColShape); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("create Metal Gather index view: %w", err)
			}
		}

		dst2DShape := []int64{numIndices, inner}
		if slices.Equal(dst.Shape(), dst2DShape) {
			dst2D = dst
		} else {
			if dst2D, err = m.scopeView(dst, dst2DShape); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("create Metal Gather destination view: %w", err)
			}
		}

		if inner == 1 {
			idx2D = idxCol
		} else {
			if idx2D, idxRoot, err = m.acquireBufferForDType(gpu.Int32, dst2DShape); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("allocate Metal Gather tiled indices: %w", err)
			}

			defer m.releaseBuffer(idxRoot)
			if err = m.scope.Tile(idxCol, idx2D, []int64{1, inner}); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("encode Metal Gather index tile: %w", err)
			}
		}

		if err = m.scope.GatherElements(data2D, idx2D, dst2D, 0); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Gather GatherElements: %w", err)
		}

		if isDataInt32 {
			return true, m.publishInt64AsInt32(e, step.Outputs[0], dst, dstRoot, outShape)
		}

		return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
	}

	var rawIndices []int64
	if rawIndices, err = indicesTensor.Int64Values(); err != nil {
		return true, err
	}

	numIndices := int64(len(rawIndices))
	if numIndices == 0 {
		return false, nil
	}

	if outer > math.MaxInt64/axisDim || outer > math.MaxInt64/numIndices || outer*numIndices > math.MaxInt32 {
		return false, nil
	}

	normIndices := make([]int64, numIndices)
	for index, row := range rawIndices {
		if row < 0 {
			row += axisDim
		}

		if row < 0 || row >= axisDim {
			return true, fmt.Errorf("%w: Gather index %d out of bounds for axis length %d", ErrInvalidModel, rawIndices[index], axisDim)
		}

		normIndices[index] = row
	}

	var rows []int64
	if outer == 1 {
		rows = normIndices
	} else {
		rows = make([]int64, outer*numIndices)
		pos := 0
		for o := int64(0); o < outer; o++ {
			base := o * axisDim
			for _, idx := range normIndices {
				rows[pos] = base + idx
				pos++
			}
		}
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	// Zero-copy squeeze view when Gathering scalar index 0 on a size-1 axis of a GPU-resident tensor.
	if axisDim == 1 && len(normIndices) == 1 && normIndices[0] == 0 && !isDataInt32 && m.values[dataIdx] != nil {
		var view *gpu.Tensor
		if slices.Equal(m.values[dataIdx].Shape(), outShape) {
			view = m.values[dataIdx]
		} else if view, err = m.scopeValueView(m.values[dataIdx], outShape); err != nil {
			return true, fmt.Errorf("create Metal size-1 Gather view: %w", err)
		}
		m.bindAlias(step.Outputs[0], dataIdx)
		return true, m.publishGPUValueRecord(e, step.Outputs[0], view, m.roots[step.Outputs[0]], outShape)
	}

	var (
		data    *gpu.Tensor
		data2D  *gpu.Tensor
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
		dst2D   *gpu.Tensor
	)

	if data, err = m.ensureDeviceInput(e, dataIdx); err != nil {
		return true, err
	}

	dstDType := gpu.Float32
	if isDataInt32 {
		dstDType = gpu.Int32
	} else if m.activationDType() == gpu.Float16 && data.DType() == gpu.Float16 {
		dstDType = gpu.Float16
	}

	if dst, dstRoot, err = m.acquireBufferForDType(dstDType, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Gather destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		return true, err
	}

	data2DShape := []int64{outer * axisDim, inner}
	if slices.Equal(data.Shape(), data2DShape) {
		data2D = data
	} else {
		if data2D, err = m.scopeView(data, data2DShape); err != nil {
			return true, fmt.Errorf("create Metal Gather data view: %w", err)
		}
	}

	dst2DShape := []int64{outer * numIndices, inner}
	if slices.Equal(dst.Shape(), dst2DShape) {
		dst2D = dst
	} else {
		if dst2D, err = m.scopeView(dst, dst2DShape); err != nil {
			return true, fmt.Errorf("create Metal Gather destination view: %w", err)
		}
	}

	if err = m.scope.GatherRows(data2D, rows, dst2D); err != nil {
		return true, fmt.Errorf("encode Metal GatherRows: %w", err)
	}

	if isDataInt32 {
		return true, m.publishInt64AsInt32(e, step.Outputs[0], dst, dstRoot, outShape)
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

	fusedAct, hasFusedAct := m.plan.fusedConvAct[step.Index]
	if hasFusedAct {
		gpuCfg.Activation = fusedAct.activation
	}

	x2DShape := xShape
	w2DShape := wShape
	out2DShape := outShape
	if len(xShape) == 3 {
		x2DShape = []int64{xShape[0], xShape[1], 1, xShape[2]}
		w2DShape = []int64{wShape[0], wShape[1], 1, wShape[2]}
		out2DShape = []int64{outShape[0], outShape[1], 1, outShape[2]}
	}

	if _, err = gpu.Conv2DShape(x2DShape, w2DShape, gpuCfg); err != nil {
		return false, nil
	}

	if !conv2DGeometryFitsInt32(x2DShape, w2DShape, out2DShape, gpuCfg) {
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

	convInput := input
	convWeights := weights
	convDst := dst
	if len(xShape) == 3 {
		if convInput, err = m.scopeView(input, x2DShape); err != nil {
			return true, fmt.Errorf("create Metal Conv1D input view: %w", err)
		}

		if convWeights, err = m.scopeView(weights, w2DShape); err != nil {
			return true, fmt.Errorf("create Metal Conv1D weights view: %w", err)
		}

		if convDst, err = m.scopeView(dst, out2DShape); err != nil {
			return true, fmt.Errorf("create Metal Conv1D output view: %w", err)
		}
	}

	if err = m.scope.Conv2D(convInput, convWeights, bias, convDst, gpuCfg); err != nil {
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

	if hasFusedAct {
		if m.fusedConvActRan == nil {
			m.fusedConvActRan = make(map[int]bool, len(m.plan.fusedConvAct))
		}

		m.fusedConvActRan[step.Index] = true
	}

	return true, nil
}

func (m *metalEvaluation) tryFusedQDQSkip(e *evaluation, step operators.Step, info fusedQDQInfo) (handled bool, err error) {
	var (
		inIdx   = step.Inputs[0]
		outIdx  = step.Outputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || !validGPUShape(inShape) {
		return false, nil
	}

	var src *gpu.Tensor
	if src, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	root := m.roots[inIdx]
	if root != nil {
		m.refs[root]++
	}

	m.values[outIdx] = src
	m.roots[outIdx] = root
	m.shapes[outIdx] = slices.Clone(inShape)
	if m.fusedQDQActive == nil {
		m.fusedQDQActive = make(map[int]bool, len(m.plan.fusedQDQFinal))
	}

	m.fusedQDQActive[info.dqStepIndex] = true
	return true, nil
}

func (m *metalEvaluation) tryFusedQDQFinish(e *evaluation, step operators.Step, info fusedQDQInfo) (handled bool, err error) {
	var (
		inIdx   = step.Inputs[0]
		outIdx  = step.Outputs[0]
		inGPU   = m.values[inIdx]
		inShape = m.shapes[inIdx]
	)

	if inGPU == nil || !validGPUShape(inShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, inShape); err != nil {
		return true, err
	}

	var (
		target       = m.activationDType()
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if inGPU, inputTmpRoot, err = m.ensureDType(inGPU, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, inShape); err != nil {
		return true, fmt.Errorf("allocate Metal QuantizeDequantize destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.scope.QuantizeDequantize(dst, inGPU, info.scale, info.zeroPoint, info.qMin, info.qMax); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal QuantizeDequantize: %w", err)
	}

	return true, m.publishGPUValue(e, outIdx, dst, dstRoot, inShape)
}

func (m *metalEvaluation) tryDynamicQuantizeLinear(e *evaluation, step operators.Step) (handled bool, err error) {
	if !m.plan.dynQuantSteps[step.Index] {
		return false, nil
	}

	var (
		xIdx     = step.Inputs[0]
		yIdx     = step.Outputs[0]
		scaleIdx = step.Outputs[1]
		zpIdx    = step.Outputs[2]
		xType    DataType
		xShape   []int64
	)

	xType, xShape = m.valueMeta(e, xIdx)
	if xType != Float32 || !validGPUShape(xShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, xShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		shiftedF16   *gpu.Tensor
		shiftedRoot  *gpu.Tensor
		scaleF32     *gpu.Tensor
		scaleRoot    *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, xIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, gpu.Float32); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if shiftedF16, shiftedRoot, err = m.acquireBufferForDType(gpu.Float16, xShape); err != nil {
		return true, fmt.Errorf("allocate Metal DynamicQuantizeLinear shifted buffer: %w", err)
	}

	if scaleF32, scaleRoot, err = m.acquireBufferForDType(gpu.Float32, []int64{1}); err != nil {
		m.releaseBuffer(shiftedRoot)
		return true, fmt.Errorf("allocate Metal DynamicQuantizeLinear scale buffer: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(shiftedRoot)
		m.releaseBuffer(scaleRoot)
		return true, err
	}

	if err = m.scope.DynamicQuantize(input, shiftedF16, scaleF32); err != nil {
		m.releaseBuffer(shiftedRoot)
		m.releaseBuffer(scaleRoot)
		return true, fmt.Errorf("encode Metal DynamicQuantize: %w", err)
	}

	outShape := slices.Clone(xShape)
	if err = e.checkValueShape(e.plan.values[yIdx], Uint8, outShape, ErrInvalidModel); err != nil {
		m.releaseBuffer(shiftedRoot)
		m.releaseBuffer(scaleRoot)
		return true, operationError("run", err, e.plan.values[yIdx].Name)
	}

	if err = e.checkValueShape(e.plan.values[scaleIdx], Float32, nil, ErrInvalidModel); err != nil {
		m.releaseBuffer(shiftedRoot)
		m.releaseBuffer(scaleRoot)
		return true, operationError("run", err, e.plan.values[scaleIdx].Name)
	}

	if err = e.checkValueShape(e.plan.values[zpIdx], Uint8, nil, ErrInvalidModel); err != nil {
		m.releaseBuffer(shiftedRoot)
		m.releaseBuffer(scaleRoot)
		return true, operationError("run", err, e.plan.values[zpIdx].Name)
	}

	m.values[yIdx] = shiftedF16
	m.roots[yIdx] = shiftedRoot
	m.shapes[yIdx] = outShape
	m.dynQuantShifted[yIdx] = true
	e.storage.values[yIdx] = nil

	m.values[scaleIdx] = scaleF32
	m.roots[scaleIdx] = scaleRoot
	m.shapes[scaleIdx] = nil
	e.storage.values[scaleIdx] = nil

	e.storage.values[zpIdx] = nil
	m.stats.DeviceOps++
	return true, nil
}

func (m *metalEvaluation) tryMatMulInteger(e *evaluation, step operators.Step) (handled bool, err error) {
	wInfo, ok := m.plan.dynQuantMatMulWeights[step.Index]
	if !ok {
		return false, nil
	}

	aIdx := step.Inputs[0]
	if !m.dynQuantShifted[aIdx] || m.values[aIdx] == nil {
		return false, nil
	}

	aShape := m.shapes[aIdx]
	bShape := wInfo.shape
	if len(aShape) < 2 || len(aShape) > 6 || !validGPUShape(aShape) {
		return false, nil
	}

	var outShape []int64
	if outShape, err = tensor.MatMulShape(aShape, bShape); err != nil || len(outShape) > 6 || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if dst, dstRoot, err = m.acquireBufferForDType(gpu.Float32, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal MatMulInteger destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	left := m.values[aIdx]
	if len(aShape) == 2 {
		err = m.scope.MatMul(left, wInfo.weight, dst)
	} else {
		err = m.encodeFlattenedMatMul(left, aShape, wInfo.weight, dst, outShape)
	}

	if err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal MatMulInteger: %w", err)
	}

	outIdx := step.Outputs[0]
	if err = e.checkValueShape(e.plan.values[outIdx], Int32, outShape, ErrInvalidModel); err != nil {
		m.releaseBuffer(dstRoot)
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = dst
	m.roots[outIdx] = dstRoot
	m.shapes[outIdx] = outShape
	m.int32AsFloat32[outIdx] = true
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return true, nil
}

func (m *metalEvaluation) tryConvInteger(e *evaluation, step operators.Step) (handled bool, err error) {
	wInfo, ok := m.plan.dynQuantConvWeights[step.Index]
	if !ok {
		return false, nil
	}

	xIdx := step.Inputs[0]
	if !m.dynQuantShifted[xIdx] || m.values[xIdx] == nil {
		return false, nil
	}

	xShape := m.shapes[xIdx]
	wShape := wInfo.shape
	if !validGPUShape(xShape) {
		return false, nil
	}

	var (
		outShape []int64
		convCfg  tensor.Conv2DConfig
	)

	if outShape, convCfg, _, err = step.CNN.Shape("ConvInteger", [][]int64{xShape, wShape}); err != nil || !validGPUShape(outShape) {
		return false, nil
	}

	gpuCfg := gpu.Conv2DConfig{
		Strides:   convCfg.Strides,
		Pads:      convCfg.Pads,
		Dilations: convCfg.Dilations,
		Groups:    convCfg.Groups,
	}

	x2DShape := xShape
	w2DShape := wShape
	out2DShape := outShape
	if len(xShape) == 3 {
		x2DShape = []int64{xShape[0], xShape[1], 1, xShape[2]}
		w2DShape = []int64{wShape[0], wShape[1], 1, wShape[2]}
		out2DShape = []int64{outShape[0], outShape[1], 1, outShape[2]}
	}

	if _, err = gpu.Conv2DShape(x2DShape, w2DShape, gpuCfg); err != nil {
		return false, nil
	}

	if !conv2DGeometryFitsInt32(x2DShape, w2DShape, out2DShape, gpuCfg) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if dst, dstRoot, err = m.acquireBufferForDType(gpu.Float32, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal ConvInteger destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	convInput := m.values[xIdx]
	convWeights := wInfo.weight
	convDst := dst
	if len(xShape) == 3 {
		if convInput, err = m.scopeView(convInput, x2DShape); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal ConvInteger 1D input view: %w", err)
		}

		if convWeights, err = m.scopeView(convWeights, w2DShape); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal ConvInteger 1D weights view: %w", err)
		}

		if convDst, err = m.scopeView(dst, out2DShape); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal ConvInteger 1D output view: %w", err)
		}
	}

	if err = m.scope.Conv2D(convInput, convWeights, nil, convDst, gpuCfg); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal ConvInteger: %w", err)
	}

	outIdx := step.Outputs[0]
	if err = e.checkValueShape(e.plan.values[outIdx], Int32, outShape, ErrInvalidModel); err != nil {
		m.releaseBuffer(dstRoot)
		return true, operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = dst
	m.roots[outIdx] = dstRoot
	m.shapes[outIdx] = outShape
	m.int32AsFloat32[outIdx] = true
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return true, nil
}

func (m *metalEvaluation) tryFusedGatherDQStart(e *evaluation, step operators.Step, info fusedGatherDQInfo) (handled bool, err error) {
	var (
		indicesIdx   = step.Inputs[1]
		indicesType  DataType
		indicesShape []int64
	)

	indicesType, indicesShape = m.valueMeta(e, indicesIdx)
	if indicesType != Int64 {
		return false, nil
	}

	if len(indicesShape) > 0 && !validGPUShape(indicesShape) {
		return false, nil
	}

	indicesTensor := e.storage.values[indicesIdx]
	if indicesTensor == nil {
		return false, nil
	}

	dataShape := info.tableShape
	var axis int
	if axis, err = tensor.NormalizeAxis(step.Axis, len(dataShape)); err != nil {
		return false, nil
	}

	var outShape []int64
	if outShape, err = tensor.GatherShape(dataShape, indicesShape, step.Axis); err != nil {
		return false, nil
	}

	if len(outShape) == 0 || len(outShape) > e.plan.limits.MaxRank || !validGPUShape(outShape) {
		return false, nil
	}

	var (
		outer   int64 = 1
		axisDim       = dataShape[axis]
		inner   int64 = 1
	)

	for _, dim := range dataShape[:axis] {
		outer *= dim
	}

	for _, dim := range dataShape[axis+1:] {
		inner *= dim
	}

	if outer <= 0 || axisDim <= 0 || inner <= 0 {
		return false, nil
	}

	var rawIndices []int64
	if rawIndices, err = indicesTensor.Int64Values(); err != nil {
		return true, err
	}

	numIndices := int64(len(rawIndices))
	if numIndices == 0 {
		return false, nil
	}

	if outer > math.MaxInt64/axisDim || outer > math.MaxInt64/numIndices || outer*numIndices > math.MaxInt32 {
		return false, nil
	}

	normIndices := make([]int64, numIndices)
	for index, row := range rawIndices {
		if row < 0 {
			row += axisDim
		}

		if row < 0 || row >= axisDim {
			return true, fmt.Errorf("%w: Gather index %d out of bounds for axis length %d", ErrInvalidModel, rawIndices[index], axisDim)
		}

		normIndices[index] = row
	}

	var rows []int64
	if outer == 1 {
		rows = normIndices
	} else {
		rows = make([]int64, outer*numIndices)
		pos := 0
		for o := int64(0); o < outer; o++ {
			base := o * axisDim
			for _, idx := range normIndices {
				rows[pos] = base + idx
				pos++
			}
		}
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		data    = info.table
		data2D  *gpu.Tensor
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
		dst2D   *gpu.Tensor
	)

	dstDType := gpu.Float32
	if m.activationDType() == gpu.Float16 && data.DType() == gpu.Float16 {
		dstDType = gpu.Float16
	}

	if dst, dstRoot, err = m.acquireBufferForDType(dstDType, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal fused Gather+Dequantize destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	data2DShape := []int64{outer * axisDim, inner}
	if slices.Equal(data.Shape(), data2DShape) {
		data2D = data
	} else {
		if data2D, err = m.scopeView(data, data2DShape); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal fused Gather+Dequantize data view: %w", err)
		}
	}

	dst2DShape := []int64{outer * numIndices, inner}
	if slices.Equal(dst.Shape(), dst2DShape) {
		dst2D = dst
	} else {
		if dst2D, err = m.scopeView(dst, dst2DShape); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal fused Gather+Dequantize destination view: %w", err)
		}
	}

	if err = m.scope.GatherRows(data2D, rows, dst2D); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal fused Gather+Dequantize GatherRows: %w", err)
	}

	if m.fusedGatherDQOut == nil {
		m.fusedGatherDQOut = make(map[int]fusedGatherDQResult, len(m.plan.fusedGatherDQFinal))
	}

	m.fusedGatherDQOut[info.dqStepIndex] = fusedGatherDQResult{
		tensor: dst,
		root:   dstRoot,
		shape:  outShape,
	}
	return true, nil
}

func (m *metalEvaluation) tryConvTranspose(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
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
		bShape  []int64
	)

	xType, xShape = m.valueMeta(e, xIdx)
	wType, wShape = m.valueMeta(e, wIdx)
	if xType != Float32 || wType != Float32 || len(xShape) != 4 || len(wShape) != 4 || !validGPUShape(xShape) || !validGPUShape(wShape) {
		return false, nil
	}

	bIdx := -1
	if hasBias {
		bIdx = step.Inputs[2]
		var bType DataType
		bType, bShape = m.valueMeta(e, bIdx)
		if bType != Float32 || len(bShape) != 1 || !validGPUShape(bShape) {
			return false, nil
		}
	}

	shapes := [][]int64{xShape, wShape}
	if hasBias {
		shapes = append(shapes, bShape)
	}

	var (
		outShape []int64
		pads     [4]int64
	)

	if outShape, pads, err = step.ConvTranspose.Shape(shapes, e.plan.limits.MaxDimension); err != nil || len(outShape) != 4 || !validGPUShape(outShape) {
		return false, nil
	}

	if !convTranspose2DGeometryFitsInt32(xShape, wShape, outShape, step.ConvTranspose, pads) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		weights      *gpu.Tensor
		wTmpRoot     *gpu.Tensor
		bias         *gpu.Tensor
		bTmpRoot     *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, xIdx); err != nil {
		return true, err
	}

	if weights, err = m.ensureDeviceInput(e, wIdx); err != nil {
		return true, err
	}

	if hasBias {
		if bias, err = m.ensureDeviceInput(e, bIdx); err != nil {
			return true, err
		}
	}

	target := gpu.Float32
	if m.plan.options.ActivationPrecision == ActivationFloat16 &&
		weights.DType() == gpu.Float16 &&
		(bias == nil || bias.DType() == gpu.Float16) {
		target = gpu.Float16
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if weights, wTmpRoot, err = m.ensureDType(weights, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(wTmpRoot)
	if bias != nil {
		if bias, bTmpRoot, err = m.ensureDType(bias, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(bTmpRoot)
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal ConvTranspose destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	gpuCfg := gpu.ConvTranspose2DConfig{
		StrideH:   int(step.ConvTranspose.Strides[0]),
		StrideW:   int(step.ConvTranspose.Strides[1]),
		PadTop:    int(pads[0]),
		PadBottom: int(pads[2]),
		PadLeft:   int(pads[1]),
		PadRight:  int(pads[3]),
		DilationH: int(step.ConvTranspose.Dilations[0]),
		DilationW: int(step.ConvTranspose.Dilations[1]),
		Group:     int(step.ConvTranspose.Groups),
	}
	if err = m.scope.ConvTranspose2D(dst, input, weights, bias, gpuCfg); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal ConvTranspose: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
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
		target    = m.stepActivationDType(step.Index)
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
		target       = m.stepActivationDType(step.Index)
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
		rank           int
		axis           int
		outShape       []int64
		nonEmptyIdxs   []int
		concatType     DataType
		isInt64AsInt32 bool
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
		if slot == 0 {
			concatType = inType
			isInt64AsInt32 = inType == Int64
		}

		if inType != concatType || !isSupportedEmptyHostDType(inType) || len(inShape) == 0 || len(inShape) > 6 {
			return false, nil
		}

		if slot == 0 {
			rank = len(inShape)
			if axis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
				return false, nil
			}

			outShape = slices.Clone(inShape)
		} else {
			if len(inShape) != rank {
				return false, nil
			}

			for dim := range rank {
				if dim != axis && inShape[dim] != outShape[dim] {
					return false, nil
				}
			}

			if inShape[axis] < 0 || inShape[axis] > math.MaxInt64-outShape[axis] {
				return false, nil
			}

			outShape[axis] += inShape[axis]
		}

		if !isZeroElementShape(inShape) {
			if !validGPUShape(inShape) {
				return false, nil
			}

			if concatType != Float32 && !isInt64AsInt32 {
				return false, nil
			}

			if isInt64AsInt32 && (m.values[idx] == nil || !m.int64AsInt32[idx]) {
				return false, nil
			}

			nonEmptyIdxs = append(nonEmptyIdxs, idx)
		}
	}

	if isZeroElementShape(outShape) {
		return true, m.publishEmptyHostValue(e, step.Outputs[0], concatType, outShape)
	}

	if !validGPUShape(outShape) || len(nonEmptyIdxs) == 0 {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	inputs := make([]*gpu.Tensor, len(nonEmptyIdxs))
	for slot, idx := range nonEmptyIdxs {
		if inputs[slot], err = m.ensureDeviceInput(e, idx); err != nil {
			return true, err
		}
	}

	target := inputs[0].DType()
	if isInt64AsInt32 {
		target = gpu.Int32
	} else {
		if m.stepActivationDType(step.Index) == gpu.Float32 || (target != gpu.Float16 && target != gpu.Float32) {
			target = gpu.Float32
		}

		for _, in := range inputs[1:] {
			if in.DType() != target {
				target = gpu.Float32
				break
			}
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
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if len(inputs) == 1 {
		err = m.scope.Copy(inputs[0], dst)
	} else {
		err = m.scope.Concat(inputs, dst, axis)
	}

	if err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Concat: %w", err)
	}

	if isInt64AsInt32 {
		return true, m.publishInt64AsInt32(e, step.Outputs[0], dst, dstRoot, outShape)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryExpand(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	var (
		dataIdx   = step.Inputs[0]
		shapeIdx  = step.Inputs[1]
		dataType  DataType
		dataShape []int64
	)

	dataType, dataShape = m.valueMeta(e, dataIdx)
	isInt64 := dataType == Int64
	isZeroIn := isZeroElementShape(dataShape)
	if !isSupportedEmptyHostDType(dataType) || len(dataShape) == 0 || len(dataShape) > 6 || (!isZeroIn && !validGPUShape(dataShape)) {
		return false, nil
	}

	if isInt64 && !isZeroIn && m.values[dataIdx] == nil && m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[step.Outputs[0]] {
		return false, nil
	}

	shapeTensor := e.storage.values[shapeIdx]
	if shapeTensor == nil || shapeTensor.DataType() != Int64 || shapeTensor.Rank() != 1 || shapeTensor.Len() > 6 {
		return false, nil
	}

	var (
		targetShape []int64
		outShape    []int64
	)

	if targetShape, err = shapeTensor.Int64Values(); err != nil {
		return false, nil
	}

	if outShape, err = operators.ResolveExpandShape(dataShape, targetShape); err != nil {
		return false, nil
	}

	if isZeroElementShape(outShape) {
		return true, m.publishEmptyHostValue(e, step.Outputs[0], dataType, outShape)
	}

	if (dataType != Float32 && !isInt64) || len(outShape) == 0 || len(outShape) > 6 || !validGPUShape(outShape) {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	if isInt64 && m.values[dataIdx] != nil && m.int64AsInt32[dataIdx] {
		src := m.values[dataIdx]
		paddedShape := make([]int64, len(outShape))
		pad := len(outShape) - len(dataShape)
		for i := range pad {
			paddedShape[i] = 1
		}
		copy(paddedShape[pad:], dataShape)

		repeats := make([]int64, len(outShape))
		for d := range outShape {
			repeats[d] = outShape[d] / paddedShape[d]
		}

		dst, dstRoot, err := m.acquireBufferForDType(gpu.Int32, outShape)
		if err != nil {
			return true, fmt.Errorf("allocate Metal Expand int32 destination: %w", err)
		}
		if err = m.ensureScope(); err != nil {
			m.releaseBuffer(dstRoot)
			return true, err
		}

		srcView := src
		if !slices.Equal(src.Shape(), paddedShape) {
			if srcView, err = m.scopeView(src, paddedShape); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("create Metal Expand int32 view: %w", err)
			}
		}
		if allRepeatsOne(repeats) {
			err = m.scope.Copy(srcView, dst)
		} else {
			err = m.scope.Tile(srcView, dst, repeats)
		}
		if err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Expand int32: %w", err)
		}
		return true, m.publishInt64AsInt32(e, step.Outputs[0], dst, dstRoot, outShape)
	}

	var (
		data        *gpu.Tensor
		dataTmpRoot *gpu.Tensor
		dst         *gpu.Tensor
		dstRoot     *gpu.Tensor
	)

	target := m.stepActivationDType(step.Index)
	if isInt64 {
		target = gpu.Float32
		var ok bool
		if data, ok, err = m.ensureInt64AsFloat32(e, dataIdx); err != nil {
			return true, err
		}

		if !ok {
			return false, nil
		}
	} else if data, err = m.ensureDeviceInput(e, dataIdx); err != nil {
		return true, err
	}

	if data, dataTmpRoot, err = m.ensureDType(data, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(dataTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Expand destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if slices.Equal(data.Shape(), outShape) {
		if err = m.scope.Copy(data, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Expand copy: %w", err)
		}
	} else {
		var (
			onesBuf  *gpu.Tensor
			onesRoot *gpu.Tensor
		)

		if onesBuf, onesRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("allocate Metal Expand ones buffer: %w", err)
		}

		defer m.releaseBuffer(onesRoot)
		if err = m.scope.Fill(onesBuf, 1.0); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Expand fill: %w", err)
		}

		if err = m.scope.MulBroadcast(onesBuf, data, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Expand mul broadcast: %w", err)
		}
	}

	if isInt64 {
		outIdx := step.Outputs[0]
		if err = e.checkValueShape(e.plan.values[outIdx], Int64, outShape, ErrInvalidModel); err != nil {
			m.releaseBuffer(dstRoot)
			return true, operationError("run", err, e.plan.values[outIdx].Name)
		}

		m.values[outIdx] = dst
		m.roots[outIdx] = dstRoot
		m.shapes[outIdx] = outShape
		m.int64AsFloat32[outIdx] = true
		e.storage.values[outIdx] = nil
		m.stats.DeviceOps++
		return true, nil
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryWhere(e *evaluation, step operators.Step) (handled bool, err error) {
	if m.skipForShapeMemo() {
		return false, nil
	}

	if len(step.Inputs) < 3 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || step.Inputs[2] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	var (
		condIdx   = step.Inputs[0]
		xIdx      = step.Inputs[1]
		yIdx      = step.Inputs[2]
		outIdx    = step.Outputs[0]
		condType  DataType
		condShape []int64
		xType     DataType
		xShape    []int64
		yType     DataType
		yShape    []int64
	)

	condType, condShape = m.valueMeta(e, condIdx)
	xType, xShape = m.valueMeta(e, xIdx)
	yType, yShape = m.valueMeta(e, yIdx)
	if condType != Bool || xType != Float32 || yType != Float32 {
		return false, nil
	}

	if (len(condShape) > 0 && !validGPUShape(condShape)) ||
		(len(xShape) > 0 && !validGPUShape(xShape)) ||
		(len(yShape) > 0 && !validGPUShape(yShape)) {
		return false, nil
	}

	outShape, gpuOutShape, ok := resolveWhereBroadcastShape(condShape, xShape, yShape)
	if !ok {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		cond        *gpu.Tensor
		condOk      bool
		condTmpRoot *gpu.Tensor
		x           *gpu.Tensor
		xTmpRoot    *gpu.Tensor
		y           *gpu.Tensor
		yTmpRoot    *gpu.Tensor
		dst         *gpu.Tensor
		dstRoot     *gpu.Tensor
	)

	condIsInt32 := m.values[condIdx] != nil && m.boolAsInt32[condIdx]
	if condIsInt32 {
		cond = m.values[condIdx]
	} else {
		if cond, condOk, err = m.ensureBoolAsFloat32(e, condIdx); err != nil {
			return true, err
		}

		if !condOk {
			return false, nil
		}
	}

	if x, err = m.ensureOpDevice(e, xIdx); err != nil {
		return true, err
	}

	if y, err = m.ensureOpDevice(e, yIdx); err != nil {
		return true, err
	}

	target := metalWhereTargetDType(m.stepActivationDType(step.Index), cond.DType(), x.DType(), y.DType())

	if !condIsInt32 {
		if cond, condTmpRoot, err = m.ensureOpDType(cond, target); err != nil {
			return true, err
		}

		defer m.releaseBuffer(condTmpRoot)
	}
	if x, xTmpRoot, err = m.ensureOpDType(x, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(xTmpRoot)
	if y, yTmpRoot, err = m.ensureOpDType(y, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(yTmpRoot)
	if dst, dstRoot, err = m.acquireOpBuffer(target, gpuOutShape); err != nil {
		return true, fmt.Errorf("allocate Metal Where destination: %w", err)
	}

	if err = m.ensureOpScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.opWhere(cond, x, y, dst); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Where: %w", err)
	}

	return true, m.publishGPUValue(e, outIdx, dst, dstRoot, outShape)
}

func (m *metalEvaluation) tryConstantOfShape(e *evaluation, step operators.Step) (handled bool, err error) {
	if step.FillType != Float32 || len(step.Inputs) == 0 || step.Inputs[0] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	shapeIdx := step.Inputs[0]
	outIdx := step.Outputs[0]
	if m.plan.allConsumersCPUOnly != nil && m.plan.allConsumersCPUOnly[outIdx] {
		return false, nil
	}

	if m.shapeMemoRecording && m.plan.shapeMemo.isStepMemoized(m.stepPosition) {
		return false, nil
	}

	outShape, ok := resolveConstantOfShapeTarget(e.storage.values[shapeIdx])
	if !ok {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	target := metalConstantOfShapeTargetDType(m.stepActivationDType(step.Index), step.FillFloat32)

	var (
		dst     *gpu.Tensor
		dstRoot *gpu.Tensor
	)

	if dst, dstRoot, err = m.acquireOpBuffer(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal ConstantOfShape destination: %w", err)
	}

	if err = m.ensureOpScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if err = m.opFill(dst, step.FillFloat32); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal ConstantOfShape fill: %w", err)
	}

	return true, m.publishGPUValue(e, outIdx, dst, dstRoot, outShape)
}

func (m *metalEvaluation) trySplit(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) == 0 || step.Inputs[0] < 0 || len(step.Outputs) == 0 {
		return false, nil
	}

	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || len(inShape) == 0 || !validGPUShape(inShape) {
		return false, nil
	}

	axis, splits, outShapes, ok := resolveMetalSplitMeta(e, step, inShape)
	if !ok {
		return false, nil
	}

	outer := metalShapeElements(inShape[:axis])
	axisLen := inShape[axis]
	inner := metalShapeElements(inShape[axis+1:])
	if outer > 1 && !allInt64Equal(splits) {
		return false, nil
	}

	for slot, outShape := range outShapes {
		if err = m.validateAndReserve(e, outShape); err != nil {
			return true, err
		}

		if outIdx := step.Outputs[slot]; outIdx >= 0 {
			if err = e.checkValueShape(e.plan.values[outIdx], Float32, outShape, ErrInvalidModel); err != nil {
				return true, operationError("run", err, e.plan.values[outIdx].Name)
			}
		}
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
	)

	target := m.stepActivationDType(step.Index)
	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if err = m.ensureScope(); err != nil {
		return true, err
	}

	if outer == 1 {
		if err = m.encodeSplitOuterOne(e, step, input, axisLen, inner, splits, outShapes); err != nil {
			return true, err
		}
	} else {
		if err = m.encodeSplitEqualOuterMany(e, step, input, outer, inner, splits, outShapes); err != nil {
			return true, err
		}
	}

	m.stats.DeviceOps++
	return true, nil
}

func resolveMetalSplitMeta(e *evaluation, step operators.Step, inShape []int64) (axis int, splits []int64, outShapes [][]int64, ok bool) {
	var err error
	if axis, err = tensor.NormalizeAxis(step.Axis, len(inShape)); err != nil {
		return 0, nil, nil, false
	}

	var (
		numOutputs = len(step.Outputs)
		hasSplit   bool
		explicit   []int64
	)

	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		hasSplit = true
		if step.SchemaVersion == 18 && step.NumOutputsSet {
			return 0, nil, nil, false
		}

		splitTensor := e.storage.values[step.Inputs[1]]
		if splitTensor == nil || splitTensor.DataType() != Int64 || splitTensor.Rank() != 1 || splitTensor.Len() != int64(numOutputs) {
			return 0, nil, nil, false
		}

		if explicit, err = splitTensor.Int64Values(); err != nil {
			return 0, nil, nil, false
		}
	} else if step.SchemaVersion < 13 && step.SplitSet {
		hasSplit = true
		explicit = step.Split
	} else if step.SchemaVersion == 18 && step.NumOutputsSet {
		if step.NumOutputs <= 0 || step.NumOutputs != int64(numOutputs) {
			return 0, nil, nil, false
		}
	}

	if splits, err = operators.ResolveSplitSizes(inShape[axis], numOutputs, step.SchemaVersion, explicit, hasSplit); err != nil {
		return 0, nil, nil, false
	}

	outShapes = make([][]int64, numOutputs)
	for slot, size := range splits {
		if size <= 0 {
			return 0, nil, nil, false
		}

		outShape := slices.Clone(inShape)
		outShape[axis] = size
		if !validGPUShape(outShape) {
			return 0, nil, nil, false
		}

		outShapes[slot] = outShape
	}

	return axis, splits, outShapes, true
}

func allInt64Equal(values []int64) (equal bool) {
	if len(values) <= 1 {
		return true
	}

	first := values[0]
	for _, value := range values[1:] {
		if value != first {
			return false
		}
	}

	return true
}

func (m *metalEvaluation) encodeSplitOuterOne(
	e *evaluation,
	step operators.Step,
	input *gpu.Tensor,
	axisLen int64,
	inner int64,
	splits []int64,
	outShapes [][]int64,
) (err error) {
	if len(splits) == 1 {
		outIdx := step.Outputs[0]
		if outIdx < 0 {
			return nil
		}

		var (
			dst     *gpu.Tensor
			dstRoot *gpu.Tensor
		)

		if dst, dstRoot, err = m.acquireBufferForDType(input.DType(), outShapes[0]); err != nil {
			return fmt.Errorf("allocate Metal Split destination: %w", err)
		}

		if err = m.scope.Copy(input, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("encode Metal Split copy: %w", err)
		}

		return m.publishGPUValueRecord(e, outIdx, dst, dstRoot, outShapes[0])
	}

	var (
		inView      *gpu.Tensor
		inViewShape = [2]int64{axisLen, inner}
	)
	if inView, err = m.scopeView(input, inViewShape[:]); err != nil {
		return fmt.Errorf("create Metal Split input view: %w", err)
	}

	offset := int64(0)
	for slot, size := range splits {
		outIdx := step.Outputs[slot]
		if outIdx < 0 {
			offset += size
			continue
		}

		rows := make([]int64, size)
		for j := range rows {
			rows[j] = offset + int64(j)
		}

		var (
			dst          *gpu.Tensor
			dstRoot      *gpu.Tensor
			outView      *gpu.Tensor
			outViewShape = [2]int64{size, inner}
		)

		if dst, dstRoot, err = m.acquireBufferForDType(input.DType(), outShapes[slot]); err != nil {
			return fmt.Errorf("allocate Metal Split destination %d: %w", slot, err)
		}

		if outView, err = m.scopeView(dst, outViewShape[:]); err != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("create Metal Split output view %d: %w", slot, err)
		}

		if err = m.scope.GatherRows(inView, rows, outView); err != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("encode Metal Split GatherRows %d: %w", slot, err)
		}

		if err = m.publishGPUValueRecord(e, outIdx, dst, dstRoot, outShapes[slot]); err != nil {
			m.releaseBuffer(dstRoot)
			return err
		}

		offset += size
	}

	return nil
}

func (m *metalEvaluation) encodeSplitEqualOuterMany(
	e *evaluation,
	step operators.Step,
	input *gpu.Tensor,
	outer int64,
	inner int64,
	splits []int64,
	outShapes [][]int64,
) (err error) {
	numOutputs := len(splits)
	if numOutputs == 1 {
		outIdx := step.Outputs[0]
		if outIdx < 0 {
			return nil
		}

		var (
			dst     *gpu.Tensor
			dstRoot *gpu.Tensor
		)

		if dst, dstRoot, err = m.acquireBufferForDType(input.DType(), outShapes[0]); err != nil {
			return fmt.Errorf("allocate Metal Split destination: %w", err)
		}

		if err = m.scope.Copy(input, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("encode Metal Split copy: %w", err)
		}

		return m.publishGPUValueRecord(e, outIdx, dst, dstRoot, outShapes[0])
	}

	chunk := splits[0]
	chunkInner := chunk * inner
	totalOutElems := outer * chunkInner

	var (
		inView       *gpu.Tensor
		tmp          *gpu.Tensor
		tmpRoot      *gpu.Tensor
		tmpView      *gpu.Tensor
		inViewShape  = [3]int64{outer, int64(numOutputs), chunkInner}
		tmpViewShape = [2]int64{int64(numOutputs), totalOutElems}
	)

	if inView, err = m.scopeView(input, inViewShape[:]); err != nil {
		return fmt.Errorf("create Metal Split input view: %w", err)
	}

	if tmp, tmpRoot, err = m.acquireBufferForDType(input.DType(), []int64{int64(numOutputs), outer, chunkInner}); err != nil {
		return fmt.Errorf("allocate Metal Split transpose scratch: %w", err)
	}

	defer m.releaseBuffer(tmpRoot)
	if err = m.scope.Transpose(inView, tmp, []int{1, 0, 2}); err != nil {
		return fmt.Errorf("encode Metal Split Transpose: %w", err)
	}

	if tmpView, err = m.scopeView(tmp, tmpViewShape[:]); err != nil {
		return fmt.Errorf("create Metal Split transpose view: %w", err)
	}

	var row [1]int64
	for slot := range numOutputs {
		outIdx := step.Outputs[slot]
		if outIdx < 0 {
			continue
		}

		var (
			dst          *gpu.Tensor
			dstRoot      *gpu.Tensor
			outView      *gpu.Tensor
			outViewShape = [2]int64{1, totalOutElems}
		)

		if dst, dstRoot, err = m.acquireBufferForDType(input.DType(), outShapes[slot]); err != nil {
			return fmt.Errorf("allocate Metal Split destination %d: %w", slot, err)
		}

		if outView, err = m.scopeView(dst, outViewShape[:]); err != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("create Metal Split output view %d: %w", slot, err)
		}

		row[0] = int64(slot)
		if err = m.scope.GatherRows(tmpView, row[:], outView); err != nil {
			m.releaseBuffer(dstRoot)
			return fmt.Errorf("encode Metal Split GatherRows %d: %w", slot, err)
		}

		if err = m.publishGPUValueRecord(e, outIdx, dst, dstRoot, outShapes[slot]); err != nil {
			m.releaseBuffer(dstRoot)
			return err
		}
	}

	return nil
}

func (m *metalEvaluation) tryReduceMean(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) == 0 || step.Inputs[0] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || len(inShape) == 0 || !validGPUShape(inShape) {
		return false, nil
	}

	firstAxis, lastAxis, ok := resolveContiguousReduceMeanAxes(e, step, len(inShape))
	if !ok {
		return false, nil
	}

	var (
		outer        = metalShapeElements(inShape[:firstAxis])
		axisLen      = metalShapeElements(inShape[firstAxis : lastAxis+1])
		inner        = metalShapeElements(inShape[lastAxis+1:])
		inPoolShape  = []int64{outer, 1, axisLen, inner}
		outPoolShape = []int64{outer, 1, 1, inner}
		gpuCfg       = gpu.Pool2DConfig{
			Kernel:    [2]int64{axisLen, 1},
			Strides:   [2]int64{1, 1},
			Dilations: [2]int64{1, 1},
		}
	)

	if _, err = gpu.Pool2DShape(inPoolShape, gpuCfg); err != nil {
		return false, nil
	}

	if !pool2DGeometryFitsInt32(inPoolShape, outPoolShape, gpuCfg) {
		return false, nil
	}

	outShape := make([]int64, 0, len(inShape))
	for axis, size := range inShape {
		if axis >= firstAxis && axis <= lastAxis {
			if step.KeepDims {
				outShape = append(outShape, 1)
			}
		} else {
			outShape = append(outShape, size)
		}
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	bufShape := outShape
	if len(bufShape) == 0 {
		bufShape = []int64{1}
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		inView       *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
		outView      *gpu.Tensor
	)

	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, bufShape); err != nil {
		return true, fmt.Errorf("allocate Metal ReduceMean destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	if inView, err = m.scopeView(input, inPoolShape); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("create Metal ReduceMean input view: %w", err)
	}

	if outView, err = m.scopeView(dst, outPoolShape); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("create Metal ReduceMean output view: %w", err)
	}

	if err = m.scope.AvgPool2D(inView, outView, gpuCfg); err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal ReduceMean: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

func resolveContiguousReduceMeanAxes(e *evaluation, step operators.Step, rank int) (firstAxis, lastAxis int, ok bool) {
	var (
		axes []int64
		err  error
	)

	if step.SchemaVersion == 18 && len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		axesTensor := e.storage.values[step.Inputs[1]]
		if axesTensor == nil || axesTensor.DataType() != Int64 || axesTensor.Rank() != 1 {
			return 0, 0, false
		}

		if axes, err = axesTensor.Int64Values(); err != nil {
			return 0, 0, false
		}
	} else {
		axes = step.Axes
	}

	var reduced []bool
	if reduced, err = operators.ResolveReduceAxes(rank, axes, step.NoopWithEmptyAxes); err != nil {
		return 0, 0, false
	}

	firstAxis = -1
	count := 0
	for candidate, isReduced := range reduced {
		if isReduced {
			if firstAxis < 0 {
				firstAxis = candidate
			}
			lastAxis = candidate
			count++
		}
	}

	return firstAxis, lastAxis, count > 0 && lastAxis-firstAxis+1 == count
}

func (m *metalEvaluation) tryReduceSum(e *evaluation, step operators.Step) (handled bool, err error) {
	if m.skipForShapeMemo() {
		return false, nil
	}

	if len(step.Inputs) == 0 || step.Inputs[0] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	inIdx := step.Inputs[0]
	if m.isGPUInt32Value(inIdx) {
		return m.tryReduceSumInt32(e, step)
	}
	inShape, ok := m.float32InputShape(e, inIdx)
	if !ok {
		return false, nil
	}

	outShape, reduceSteps, ok := planReduceSum(e, step, inShape)
	if !ok {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	target := m.stepActivationDType(step.Index)
	input, err := m.ensureDeviceInput(e, inIdx)
	if err != nil {
		return true, err
	}

	input, inputTmpRoot, err := m.ensureDType(input, target)
	if err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if err = m.ensureScope(); err != nil {
		return true, err
	}

	cur := input
	var curRoot *gpu.Tensor
	for _, rs := range reduceSteps {
		next, nextRoot, err := m.acquireBufferForDType(target, rs.nextShape)
		if err != nil {
			m.releaseBuffer(curRoot)
			return true, fmt.Errorf("allocate Metal ReduceSum destination: %w", err)
		}

		if rs.axis < 0 {
			err = m.scope.Copy(cur, next)
		} else {
			switch step.Operator {
			case "ReduceMax":
				err = m.scope.ReduceMax(cur, next, rs.axis)
			case "ReduceMin":
				err = m.scope.ReduceMin(cur, next, rs.axis)
			default:
				err = m.scope.ReduceSum(cur, next, rs.axis)
			}
		}

		if err != nil {
			m.releaseBuffer(curRoot)
			m.releaseBuffer(nextRoot)
			return true, fmt.Errorf("encode Metal %s: %w", step.Operator, err)
		}

		m.releaseBuffer(curRoot)
		cur, curRoot = next, nextRoot
	}

	return true, m.publishGPUValue(e, step.Outputs[0], cur, curRoot, outShape)
}

type reduceSumStep struct {
	axis      int
	nextShape []int64
}

func planReduceSum(
	e *evaluation,
	step operators.Step,
	inShape []int64,
) (outShape []int64, reduceSteps []reduceSumStep, ok bool) {
	axes, axesOK := resolveReduceSumAxes(e, step)
	if !axesOK {
		return nil, nil, false
	}

	reduced, err := operators.ResolveReduceAxes(len(inShape), axes, step.NoopWithEmptyAxes)
	if err != nil {
		return nil, nil, false
	}

	outShape = make([]int64, 0, len(inShape))
	var axesToReduce []int
	for axis, size := range inShape {
		if reduced[axis] {
			axesToReduce = append(axesToReduce, axis)
			if step.KeepDims {
				outShape = append(outShape, 1)
			}
		} else {
			outShape = append(outShape, size)
		}
	}

	if len(axesToReduce) == 0 {
		return outShape, []reduceSumStep{{axis: -1, nextShape: nonEmptyGPUShape(outShape)}}, true
	}

	reduceSteps = make([]reduceSumStep, 0, len(axesToReduce))
	curShape := slices.Clone(inShape)
	// Reduce in descending axis order so removing squeezed dimensions never
	// shifts the indices of remaining earlier axes.
	for i := len(axesToReduce) - 1; i >= 0; i-- {
		ax := axesToReduce[i]
		curShape = reducedStepShape(curShape, ax, step.KeepDims)
		reduceSteps = append(reduceSteps, reduceSumStep{
			axis:      ax,
			nextShape: curShape,
		})
	}

	return outShape, reduceSteps, true
}

func resolveReduceSumAxes(e *evaluation, step operators.Step) (axes []int64, ok bool) {
	if operators.IsAxesInputReduce(step.Operator, step.SchemaVersion) {
		if len(step.Inputs) <= 1 || step.Inputs[1] < 0 {
			return nil, true
		}

		axesTensor := e.storage.values[step.Inputs[1]]
		if axesTensor == nil || axesTensor.DataType() != Int64 || axesTensor.Rank() != 1 {
			return nil, false
		}

		var err error
		if axes, err = axesTensor.Int64Values(); err != nil {
			return nil, false
		}

		return axes, true
	}

	return step.Axes, true
}

func reducedStepShape(shape []int64, axis int, keepDims bool) (out []int64) {
	if keepDims || len(shape) == 1 {
		out = slices.Clone(shape)
		out[axis] = 1
		return out
	}

	out = make([]int64, 0, len(shape)-1)
	for i, dim := range shape {
		if i != axis {
			out = append(out, dim)
		}
	}

	return out
}

func (m *metalEvaluation) float32InputShape(e *evaluation, valueIndex int) (shape []int64, ok bool) {
	inType, inShape := m.valueMeta(e, valueIndex)
	if inType != Float32 {
		return nil, false
	}

	if len(inShape) == 0 {
		if m.values[valueIndex] == nil {
			return nil, false
		}
	} else if !validGPUShape(inShape) {
		return nil, false
	}

	return inShape, true
}

func nonEmptyGPUShape(shape []int64) (out []int64) {
	if len(shape) == 0 {
		return []int64{1}
	}

	return shape
}

func (m *metalEvaluation) tryPow(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 2 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	var (
		baseIdx = step.Inputs[0]
		expIdx  = step.Inputs[1]
		inShape []int64
		ok      bool
	)

	if inShape, ok = m.float32InputShape(e, baseIdx); !ok {
		return false, nil
	}

	exp, ok := m.resolveSupportedPowExponent(e, expIdx, len(inShape))
	if !ok {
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

	target := m.stepActivationDType(step.Index)
	gpuOutShape := nonEmptyGPUShape(inShape)

	if input, err = m.ensureDeviceInput(e, baseIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, gpuOutShape); err != nil {
		return true, fmt.Errorf("allocate Metal Pow destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	switch exp {
	case 2.0:
		err = m.scope.Mul(input, input, dst)
	case 0.5:
		err = m.scope.Sqrt(input, dst)
	default:
		err = m.scope.Copy(input, dst)
	}

	if err != nil {
		m.releaseBuffer(dstRoot)
		return true, fmt.Errorf("encode Metal Pow: %w", err)
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, inShape)
}

func (m *metalEvaluation) resolveSupportedPowExponent(e *evaluation, expIdx, inRank int) (exp float32, ok bool) {
	exp, isScalar := m.plan.scalarFloat32Constants[expIdx]
	if !isScalar && inRank > 0 {
		if expT := e.storage.values[expIdx]; expT != nil && expT.DataType() == Float32 && expT.Rank() == 1 && expT.Len() == 1 {
			if vals, err := expT.Float32Values(); err == nil && len(vals) == 1 {
				exp = vals[0]
				isScalar = true
			}
		}
	}

	if !isScalar || (exp != 2.0 && exp != 1.0 && exp != 0.5) {
		return 0, false
	}

	return exp, true
}

func (m *metalEvaluation) tryResize(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 3 || step.Inputs[0] < 0 || len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	var alignCorners bool
	switch step.ResizeMode {
	case "nearest":
		if step.ResizeCoordMode != "asymmetric" || step.ResizeNearestMode != "floor" {
			return false, nil
		}
	case "linear":
		if step.ResizeCoordMode != "half_pixel" && step.ResizeCoordMode != "align_corners" {
			return false, nil
		}

		alignCorners = step.ResizeCoordMode == "align_corners"
	case "cubic":
		if step.ResizeCoordMode != "half_pixel" && step.ResizeCoordMode != "align_corners" {
			return false, nil
		}

		if math.IsNaN(float64(step.ResizeCubicCoeffA)) || math.IsInf(float64(step.ResizeCubicCoeffA), 0) {
			return false, nil
		}

		alignCorners = step.ResizeCoordMode == "align_corners"
	default:
		return false, nil
	}

	var (
		inIdx   = step.Inputs[0]
		inType  DataType
		inShape []int64
	)

	inType, inShape = m.valueMeta(e, inIdx)
	if inType != Float32 || len(inShape) != 4 || !validGPUShape(inShape) {
		return false, nil
	}

	if step.Inputs[1] >= 0 {
		roiTensor := e.storage.values[step.Inputs[1]]
		if roiTensor == nil || roiTensor.DataType() != Float32 || roiTensor.Rank() != 1 || roiTensor.Len() > 0 {
			return false, nil
		}
	}

	var (
		scales    []float32
		hasScales bool
		sizes     []int64
		hasSizes  bool
	)

	if step.Inputs[2] >= 0 {
		scalesTensor := e.storage.values[step.Inputs[2]]
		if scalesTensor == nil || scalesTensor.DataType() != Float32 || scalesTensor.Rank() != 1 {
			return false, nil
		}

		if scales, err = scalesTensor.Float32Values(); err != nil {
			return false, nil
		}

		hasScales = len(scales) > 0
	}

	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		sizesTensor := e.storage.values[step.Inputs[3]]
		if sizesTensor == nil || sizesTensor.DataType() != Int64 || sizesTensor.Rank() != 1 {
			return false, nil
		}

		if sizes, err = sizesTensor.Int64Values(); err != nil {
			return false, nil
		}

		hasSizes = len(sizes) > 0
	}

	geo, geoErr := operators.ResolveResizeGeometry(inShape, step, scales, hasScales, sizes, hasSizes, e.plan.limits.MaxDimension)
	if geoErr != nil || len(geo.OutputShape) != 4 || !validGPUShape(geo.OutputShape) {
		return false, nil
	}

	outShape := geo.OutputShape
	if outShape[0] != inShape[0] || outShape[1] != inShape[1] {
		return false, nil
	}

	inH, inW := inShape[2], inShape[3]
	outH, outW := outShape[2], outShape[3]
	if step.ResizeMode == "nearest" {
		if (outH%inH != 0 && inH%outH != 0) || (outW%inW != 0 && inW%outW != 0) {
			return false, nil
		}
	} else {
		outer := inShape[0] * inShape[1]
		if outer > math.MaxUint32 || inH > math.MaxInt32 || inW > math.MaxInt32 || outH > math.MaxInt32 || outW > math.MaxInt32 {
			return false, nil
		}

		if !alignCorners {
			if (geo.Resized[2] && math.Abs(geo.Scales[2]-float64(outH)/float64(inH)) > 1e-6) ||
				(geo.Resized[3] && math.Abs(geo.Scales[3]-float64(outW)/float64(inW)) > 1e-6) {
				return false, nil
			}
		}
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	target := m.stepActivationDType(step.Index)
	if input, err = m.ensureDeviceInput(e, inIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)
	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Resize destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	switch step.ResizeMode {
	case "nearest":
		if err = m.scope.ResizeNearest2D(input, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal ResizeNearest2D: %w", err)
		}
	case "linear":
		if err = m.scope.ResizeBilinear2D(dst, input, alignCorners); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal ResizeBilinear2D: %w", err)
		}
	case "cubic":
		if err = m.scope.ResizeBicubic2D(dst, input, alignCorners, step.ResizeCubicCoeffA, false); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal ResizeBicubic2D: %w", err)
		}
	}

	return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
}

type sliceAxisPlan struct {
	axis   int
	start  int64
	step   int64
	outDim int64
}

func isZeroElementShape(shape []int64) (empty bool) {
	for _, dim := range shape {
		if dim < 0 {
			return false
		}

		if dim == 0 {
			empty = true
		}
	}

	return empty
}

func isSupportedEmptyHostDType(dataType DataType) (ok bool) {
	return dataType == Float32 || dataType == Int64 || dataType == Bool || dataType == Int32
}

func (m *metalEvaluation) publishEmptyHostValue(e *evaluation, outIdx int, dataType DataType, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], dataType, shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[outIdx].Name)
	}

	outShape := slices.Clone(shape)
	m.values[outIdx] = nil
	m.roots[outIdx] = nil
	m.shapes[outIdx] = nil
	m.int32AsFloat32[outIdx] = false
	m.int32AsInt32[outIdx] = false
	m.int64AsFloat32[outIdx] = false
	m.int64AsInt32[outIdx] = false
	m.boolAsFloat32[outIdx] = false
	m.boolAsInt32[outIdx] = false
	m.dynQuantShifted[outIdx] = false

	switch dataType {
	case Float32, Int64:
		var empty *tensor.Tensor
		if empty, err = tensor.New(dataType, outShape); err != nil {
			return operationError("run", err, e.plan.values[outIdx].Name)
		}

		e.storage.values[outIdx] = empty
	case Bool:
		var bt *boolTensor
		if bt, err = newZeroBoolTensor(outShape); err != nil {
			return operationError("run", err, e.plan.values[outIdx].Name)
		}

		e.storage.values[outIdx] = nil
		e.storage.setExt(outIdx, extValue{bools: bt})
	case Int32:
		var st *scalarTensor[int32]
		if st, err = newZeroScalarTensor[int32](Int32, outShape); err != nil {
			return operationError("run", err, e.plan.values[outIdx].Name)
		}

		e.storage.values[outIdx] = nil
		e.storage.setExt(outIdx, extValue{int32s: st})
	default:
		return fmt.Errorf("unsupported empty tensor dtype %v", dataType)
	}

	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) publishInt64AsFloat32(e *evaluation, outIdx int, dst, root *gpu.Tensor, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], Int64, shape, ErrInvalidModel); err != nil {
		m.releaseBuffer(root)
		return operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = dst
	m.roots[outIdx] = root
	m.shapes[outIdx] = shape
	m.int32AsFloat32[outIdx] = false
	m.int32AsInt32[outIdx] = false
	m.int64AsFloat32[outIdx] = true
	m.int64AsInt32[outIdx] = false
	m.boolAsFloat32[outIdx] = false
	m.boolAsInt32[outIdx] = false
	m.dynQuantShifted[outIdx] = false
	e.storage.values[outIdx] = nil
	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) trySlice(e *evaluation, step operators.Step) (handled bool, err error) {
	if len(step.Inputs) < 3 || step.Inputs[0] < 0 || step.Inputs[1] < 0 || step.Inputs[2] < 0 ||
		len(step.Outputs) == 0 || step.Outputs[0] < 0 {
		return false, nil
	}

	var (
		dataIdx  = step.Inputs[0]
		dataType DataType
		inShape  []int64
	)

	dataType, inShape = m.valueMeta(e, dataIdx)
	if !isSupportedEmptyHostDType(dataType) || len(inShape) == 0 || (!validGPUShape(inShape) && !isZeroElementShape(inShape)) {
		return false, nil
	}

	outShape, activeAxes, isZeroElem, ok := resolveMultiAxisSlicePlan(e, step, inShape)
	if !ok {
		return false, nil
	}

	if isZeroElem {
		return true, m.publishEmptyHostValue(e, step.Outputs[0], dataType, outShape)
	}

	isInt64AsInt32 := dataType == Int64 && m.values[dataIdx] != nil && m.int64AsInt32[dataIdx]
	isBoolAsInt32 := dataType == Bool && m.values[dataIdx] != nil && m.boolAsInt32[dataIdx]
	isInt64AsFloat32 := dataType == Int64 && m.values[dataIdx] != nil && m.int64AsFloat32[dataIdx]
	if dataType != Float32 && !isInt64AsInt32 && !isBoolAsInt32 && !isInt64AsFloat32 {
		return false, nil
	}

	if err = m.validateAndReserve(e, outShape); err != nil {
		return true, err
	}

	var (
		input        *gpu.Tensor
		inputTmpRoot *gpu.Tensor
		dst          *gpu.Tensor
		dstRoot      *gpu.Tensor
	)

	target := m.stepActivationDType(step.Index)
	switch {
	case isInt64AsInt32 || isBoolAsInt32:
		target = gpu.Int32
	case isInt64AsFloat32:
		target = gpu.Float32
	}

	wasAlreadyResident := m.values[dataIdx] != nil
	if input, err = m.ensureDeviceInput(e, dataIdx); err != nil {
		return true, err
	}

	if input, inputTmpRoot, err = m.ensureDType(input, target); err != nil {
		return true, err
	}

	defer m.releaseBuffer(inputTmpRoot)

	// Zero-copy alias for identity Slice (full extent, step=1) when already GPU-resident with matching dtype.
	if len(activeAxes) == 0 && wasAlreadyResident && inputTmpRoot == nil &&
		!isInt64AsInt32 && !isBoolAsInt32 && !isInt64AsFloat32 {
		m.bindAlias(step.Outputs[0], dataIdx)
		return true, m.publishGPUValueRecord(e, step.Outputs[0], input, m.roots[step.Outputs[0]], outShape)
	}

	if dst, dstRoot, err = m.acquireBufferForDType(target, outShape); err != nil {
		return true, fmt.Errorf("allocate Metal Slice destination: %w", err)
	}

	if err = m.ensureScope(); err != nil {
		m.releaseBuffer(dstRoot)
		return true, err
	}

	publish := func() (bool, error) {
		switch {
		case isInt64AsInt32:
			return true, m.publishInt64AsInt32(e, step.Outputs[0], dst, dstRoot, outShape)
		case isBoolAsInt32:
			return true, m.publishInt32Logical(e, step.Outputs[0], Bool, dst, dstRoot, outShape)
		case isInt64AsFloat32:
			return true, m.publishInt64AsFloat32(e, step.Outputs[0], dst, dstRoot, outShape)
		default:
			return true, m.publishGPUValue(e, step.Outputs[0], dst, dstRoot, outShape)
		}
	}

	if len(activeAxes) == 0 {
		if err = m.scope.Copy(input, dst); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Slice copy: %w", err)
		}

		return publish()
	}

	if len(activeAxes) == 1 {
		plan := activeAxes[0]
		if canUseMetalSliceAxis(len(inShape), plan.start, plan.step) {
			if err = m.scope.SliceAxis(input, dst, plan.axis, int(plan.start), int(plan.step)); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("encode Metal SliceAxis: %w", err)
			}

			return publish()
		}

		var (
			axisLen      = inShape[plan.axis]
			inner        = metalShapeElements(inShape[plan.axis+1:])
			inView       *gpu.Tensor
			outView      *gpu.Tensor
			inViewShape  = [2]int64{axisLen, inner}
			outViewShape = [2]int64{outShape[plan.axis], inner}
		)

		if inView, err = m.scopeView(input, inViewShape[:]); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal Slice input view: %w", err)
		}

		if outView, err = m.scopeView(dst, outViewShape[:]); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("create Metal Slice output view: %w", err)
		}

		rows := make([]int64, outShape[plan.axis])
		for j := range rows {
			rows[j] = plan.start + int64(j)*plan.step
		}

		if err = m.scope.GatherRows(inView, rows, outView); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal Slice GatherRows: %w", err)
		}

		return publish()
	}

	var (
		curSrc   = input
		curShape = slices.Clone(inShape)
		tmpRoots = make([]*gpu.Tensor, 0, len(activeAxes)-1)
	)
	defer func() {
		for _, root := range tmpRoots {
			m.releaseBuffer(root)
		}
	}()

	for i, plan := range activeAxes {
		nextShape := slices.Clone(curShape)
		nextShape[plan.axis] = plan.outDim

		stepDst := dst
		if i < len(activeAxes)-1 {
			var (
				tmp     *gpu.Tensor
				tmpRoot *gpu.Tensor
			)

			if tmp, tmpRoot, err = m.acquireBufferForDType(target, nextShape); err != nil {
				m.releaseBuffer(dstRoot)
				return true, fmt.Errorf("allocate Metal Slice intermediate: %w", err)
			}

			tmpRoots = append(tmpRoots, tmpRoot)
			stepDst = tmp
		}

		if err = m.scope.SliceAxis(curSrc, stepDst, plan.axis, int(plan.start), int(plan.step)); err != nil {
			m.releaseBuffer(dstRoot)
			return true, fmt.Errorf("encode Metal SliceAxis: %w", err)
		}

		curSrc = stepDst
		curShape = nextShape
	}

	return publish()
}

func resolveMultiAxisSlicePlan(
	e *evaluation,
	step operators.Step,
	inShape []int64,
) (outShape []int64, activeAxes []sliceAxisPlan, isZeroElem, ok bool) {
	rank := len(inShape)
	startsTensor := e.storage.values[step.Inputs[1]]
	endsTensor := e.storage.values[step.Inputs[2]]
	if startsTensor == nil || endsTensor == nil ||
		startsTensor.DataType() != Int64 || endsTensor.DataType() != Int64 ||
		startsTensor.Rank() != 1 || endsTensor.Rank() != 1 {
		return nil, nil, false, false
	}

	k := startsTensor.Len()
	if endsTensor.Len() != k || k > int64(rank) {
		return nil, nil, false, false
	}

	var (
		hasAxes  = len(step.Inputs) > 3 && step.Inputs[3] >= 0
		hasSteps = len(step.Inputs) > 4 && step.Inputs[4] >= 0
		axesT    *tensor.Tensor
		stepsT   *tensor.Tensor
	)

	if hasAxes {
		axesT = e.storage.values[step.Inputs[3]]
		if axesT == nil || axesT.DataType() != Int64 || axesT.Rank() != 1 || axesT.Len() != k {
			return nil, nil, false, false
		}
	}

	if hasSteps {
		stepsT = e.storage.values[step.Inputs[4]]
		if stepsT == nil || stepsT.DataType() != Int64 || stepsT.Rank() != 1 || stepsT.Len() != k {
			return nil, nil, false, false
		}
	}

	var (
		starts []int64
		ends   []int64
		axes   []int64
		steps  []int64
		err    error
	)

	if starts, err = startsTensor.Int64Values(); err != nil {
		return nil, nil, false, false
	}

	if ends, err = endsTensor.Int64Values(); err != nil {
		return nil, nil, false, false
	}

	if hasAxes {
		if axes, err = axesT.Int64Values(); err != nil {
			return nil, nil, false, false
		}
	}

	if hasSteps {
		if steps, err = stepsT.Int64Values(); err != nil {
			return nil, nil, false, false
		}
	}

	var normAxes []int
	if hasAxes {
		if normAxes, err = operators.NormalizeAxes(axes, rank); err != nil {
			return nil, nil, false, false
		}
	} else {
		normAxes = make([]int, k)
		for index := range normAxes {
			normAxes[index] = index
		}
	}

	outShape = slices.Clone(inShape)
	axisStart := make([]int64, rank)
	axisStep := make([]int64, rank)
	for axis := range axisStep {
		axisStep[axis] = 1
	}

	for index, axis := range normAxes {
		sVal := int64(1)
		if hasSteps {
			sVal = steps[index]
			if sVal == 0 {
				return nil, nil, false, false
			}
		}

		outDim, clampedStart := operators.ResolveSliceAxis(inShape[axis], starts[index], ends[index], sVal)
		outShape[axis] = outDim
		axisStart[axis] = clampedStart
		axisStep[axis] = sVal
	}

	if isZeroElementShape(outShape) {
		return outShape, nil, true, true
	}

	if !validGPUShape(outShape) {
		return nil, nil, false, false
	}

	for axis := range inShape {
		if outShape[axis] != inShape[axis] || axisStart[axis] != 0 || axisStep[axis] != 1 {
			activeAxes = append(activeAxes, sliceAxisPlan{
				axis:   axis,
				start:  axisStart[axis],
				step:   axisStep[axis],
				outDim: outShape[axis],
			})
		}
	}

	if len(activeAxes) == 0 {
		return outShape, nil, false, true
	}

	if len(activeAxes) == 1 {
		plan := activeAxes[0]
		if !canUseMetalSliceAxis(rank, plan.start, plan.step) && metalShapeElements(inShape[:plan.axis]) != 1 {
			return nil, nil, false, false
		}

		return outShape, activeAxes, false, true
	}

	for _, plan := range activeAxes {
		if !canUseMetalSliceAxis(rank, plan.start, plan.step) {
			return nil, nil, false, false
		}
	}

	return outShape, activeAxes, false, true
}

func canUseMetalSliceAxis(rank int, start, step int64) (ok bool) {
	return rank <= 6 && start >= math.MinInt32 && start <= math.MaxInt32 && step >= math.MinInt32 && step <= math.MaxInt32
}

func convTranspose2DGeometryFitsInt32(
	xShape, wShape, outShape []int64,
	cfg operators.ConvTransposeConfig,
	pads [4]int64,
) (ok bool) {
	if cfg.Strides[0] < 1 || cfg.Strides[1] < 1 ||
		cfg.Dilations[0] < 1 || cfg.Dilations[1] < 1 ||
		cfg.Groups < 1 ||
		pads[0] < 0 || pads[1] < 0 || pads[2] < 0 || pads[3] < 0 {
		return false
	}

	return xShape[2] <= math.MaxInt32 && xShape[3] <= math.MaxInt32 &&
		outShape[2] <= math.MaxInt32 && outShape[3] <= math.MaxInt32 &&
		wShape[2] <= math.MaxInt32 && wShape[3] <= math.MaxInt32 &&
		cfg.Strides[0] <= math.MaxInt32 && cfg.Strides[1] <= math.MaxInt32 &&
		pads[0] <= math.MaxInt32 && pads[1] <= math.MaxInt32 &&
		cfg.Dilations[0] <= math.MaxInt32 && cfg.Dilations[1] <= math.MaxInt32 &&
		cfg.Groups <= math.MaxInt32 &&
		outShape[2]+pads[0] <= math.MaxInt32 && outShape[3]+pads[1] <= math.MaxInt32 &&
		(wShape[2]-1)*cfg.Dilations[0] <= math.MaxInt32 &&
		(wShape[3]-1)*cfg.Dilations[1] <= math.MaxInt32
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
	if err = m.publishGPUValueRecord(e, outIdx, dst, root, shape); err != nil {
		return err
	}

	m.stats.DeviceOps++
	return nil
}

func (m *metalEvaluation) publishGPUValueRecord(e *evaluation, outIdx int, dst, root *gpu.Tensor, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], Float32, shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[outIdx].Name)
	}

	m.values[outIdx] = dst
	m.roots[outIdx] = root
	m.shapes[outIdx] = shape
	e.storage.values[outIdx] = nil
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

func (m *metalEvaluation) stepActivationDType(stepIndex int) (dtype gpu.DType) {
	if m.plan.stepNeedsFloat32 != nil && m.plan.stepNeedsFloat32[stepIndex] {
		return gpu.Float32
	}

	return m.activationDType()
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

func (m *metalEvaluation) acquireBufferForDType(dtype gpu.DType, shape []int64) (out, root *gpu.Tensor, err error) {
	if root, err = m.cache.acquireDType(dtype, shape); err != nil {
		return nil, nil, err
	}

	m.refs[root]++
	if slices.Equal(m.cache.rootShape(root), shape) {
		return root, root, nil
	}

	if out, err = m.scopeValueView(root, shape); err != nil {
		return nil, nil, err
	}

	return out, root, nil
}

// scopeView creates a zero-alloc scope-owned view when an active GPU scope is
// open, falling back to a standalone tracked view when m.scope is nil.
// Returned handles must only be used within the current scope before m.flush().
func (m *metalEvaluation) scopeView(src *gpu.Tensor, shape []int64) (view *gpu.Tensor, err error) {
	if m.scope != nil {
		return m.scope.View(src, shape)
	}

	if view, err = src.View(shape); err != nil {
		return nil, err
	}

	m.views = append(m.views, view)
	return view, nil
}

// scopeValueView creates a zero-alloc scope-owned view that may be published
// into m.values or held across steps; m.flush() promotes any still-live
// scope-owned views to standalone views before closing the scope.
func (m *metalEvaluation) scopeValueView(src *gpu.Tensor, shape []int64) (view *gpu.Tensor, err error) {
	if m.scope != nil {
		if view, err = m.scope.View(src, shape); err != nil {
			return nil, err
		}

		if m.scopeOwnedViews == nil {
			m.scopeOwnedViews = make(map[*gpu.Tensor]struct{})
		}

		m.scopeOwnedViews[view] = struct{}{}
		return view, nil
	}

	if view, err = src.View(shape); err != nil {
		return nil, err
	}

	m.views = append(m.views, view)
	return view, nil
}

func (m *metalEvaluation) promoteScopeView(t *gpu.Tensor) (out *gpu.Tensor, err error) {
	if t == nil {
		return nil, nil
	}

	if _, ok := m.scopeOwnedViews[t]; !ok {
		return t, nil
	}

	if out, err = t.View(t.Shape()); err != nil {
		return nil, err
	}

	m.views = append(m.views, out)
	return out, nil
}

func (m *metalEvaluation) promoteScopeViews() (err error) {
	if len(m.scopeOwnedViews) == 0 {
		return nil
	}

	for cur := m; cur != nil; cur = cur.parent {
		for i, v := range cur.values {
			if v != nil {
				if cur.values[i], err = m.promoteScopeView(v); err != nil {
					return err
				}
			}
		}

		for idx, res := range cur.fusedLNOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}

			cur.fusedLNOut[idx] = res
		}

		for idx, held := range cur.fusedSDPAHeld {
			if held == nil {
				continue
			}

			if held.q, err = m.promoteScopeView(held.q); err != nil {
				return err
			}

			if held.k, err = m.promoteScopeView(held.k); err != nil {
				return err
			}

			if held.mask, err = m.promoteScopeView(held.mask); err != nil {
				return err
			}

			cur.fusedSDPAHeld[idx] = held
		}

		for idx, res := range cur.fusedGatherDQOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}

			cur.fusedGatherDQOut[idx] = res
		}

		for idx, res := range cur.fusedLinearOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}

			cur.fusedLinearOut[idx] = res
		}

		for idx, res := range cur.fusedAddLNOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}

			cur.fusedAddLNOut[idx] = res
		}

		for idx, res := range cur.fusedSDPAOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}
			cur.fusedSDPAOut[idx] = res
		}

		for idx, res := range cur.fusedLayerScaleOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}
			cur.fusedLayerScaleOut[idx] = res
		}
		for idx, res := range cur.fusedLayerScaleResOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}
			cur.fusedLayerScaleResOut[idx] = res
		}
		for idx, res := range cur.fusedSplitQKVOut {
			if res == nil {
				continue
			}
			for b := range 3 {
				if res.tensors[b] != nil {
					if res.tensors[b], err = m.promoteScopeView(res.tensors[b]); err != nil {
						return err
					}
				}
			}
			cur.fusedSplitQKVOut[idx] = res
		}
		for idx, held := range cur.fusedGridSampleHeld {
			if held == nil {
				continue
			}
			if held.input, err = m.promoteScopeView(held.input); err != nil {
				return err
			}
			if held.grid, err = m.promoteScopeView(held.grid); err != nil {
				return err
			}
			cur.fusedGridSampleHeld[idx] = held
		}
		for idx, held := range cur.fusedInvSigHeld {
			if held == nil {
				continue
			}
			if held.ref, err = m.promoteScopeView(held.ref); err != nil {
				return err
			}
			cur.fusedInvSigHeld[idx] = held
		}
		for idx, res := range cur.fusedGridSampleOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}
			cur.fusedGridSampleOut[idx] = res
		}
		for idx, res := range cur.fusedInvSigOut {
			if res.tensor, err = m.promoteScopeView(res.tensor); err != nil {
				return err
			}
			cur.fusedInvSigOut[idx] = res
		}

		for idx, dt := range cur.deferredTransposes {
			if dt.srcTensor, err = m.promoteScopeView(dt.srcTensor); err != nil {
				return err
			}

			cur.deferredTransposes[idx] = dt
		}
	}

	clear(m.scopeOwnedViews)
	return nil
}

func (m *metalEvaluation) acquireUploadBufferForDType(dtype gpu.DType, shape []int64) (out, root *gpu.Tensor, err error) {
	if root, err = m.cache.acquireDTypeForUpload(dtype, shape, m.scopeLeased); err != nil {
		return nil, nil, err
	}

	m.refs[root]++
	if slices.Equal(m.cache.rootShape(root), shape) {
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
	m.int32AsFloat32[index] = false
	m.int32AsInt32[index] = false
	m.int64AsFloat32[index] = false
	m.int64AsInt32[index] = false
	m.boolAsFloat32[index] = false
	m.boolAsInt32[index] = false
	m.dynQuantShifted[index] = false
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

const maxExactFloat32Int = 1 << 24

func int64ValuesAsFloat32(values []int64) (out []float32, ok bool) {
	out = make([]float32, len(values))
	for i, v := range values {
		if v < -maxExactFloat32Int || v > maxExactFloat32Int {
			return nil, false
		}

		out[i] = float32(v)
	}

	return out, true
}

func boolSliceAsFloat32(values []bool) (out []float32) {
	out = make([]float32, len(values))
	for i, v := range values {
		if v {
			out[i] = 1.0
		}
	}

	return out
}

func (m *metalEvaluation) logicalDTypeOf(valueIndex int) DataType {
	if m.int32AsFloat32[valueIndex] || m.int32AsInt32[valueIndex] {
		return Int32
	}

	if m.int64AsFloat32[valueIndex] || m.int64AsInt32[valueIndex] {
		return Int64
	}

	if m.boolAsFloat32[valueIndex] || m.boolAsInt32[valueIndex] {
		return Bool
	}

	if m.dynQuantShifted[valueIndex] {
		return Uint8
	}

	return Float32
}

func (m *metalEvaluation) publishLogicalAlias(e *evaluation, outIdx, inIdx int, tensorVal *gpu.Tensor, logicalType DataType, shape []int64) (err error) {
	if err = e.checkValueShape(e.plan.values[outIdx], logicalType, shape, ErrInvalidModel); err != nil {
		return operationError("run", err, e.plan.values[outIdx].Name)
	}

	isSrcInt32 := m.int32AsInt32[inIdx] || m.int64AsInt32[inIdx] || m.boolAsInt32[inIdx]
	m.values[outIdx] = tensorVal
	m.shapes[outIdx] = shape
	m.int32AsInt32[outIdx] = logicalType == Int32 && isSrcInt32
	m.int32AsFloat32[outIdx] = logicalType == Int32 && !isSrcInt32
	m.int64AsInt32[outIdx] = logicalType == Int64 && isSrcInt32
	m.int64AsFloat32[outIdx] = logicalType == Int64 && !isSrcInt32
	m.boolAsInt32[outIdx] = logicalType == Bool && m.boolAsInt32[inIdx]
	m.boolAsFloat32[outIdx] = logicalType == Bool && !m.boolAsInt32[inIdx]
	m.dynQuantShifted[outIdx] = logicalType == Uint8
	e.storage.values[outIdx] = nil
	m.bindAlias(outIdx, inIdx)
	m.stats.DeviceOps++
	return nil
}

func normalizeUploadShape(shape []int64) []int64 {
	if len(shape) == 0 {
		return []int64{1}
	}

	return shape
}

func metalCastTargetDType(inputDType gpu.DType) gpu.DType {
	if inputDType == gpu.Float16 {
		return gpu.Float16
	}

	return gpu.Float32
}

func metalWhereTargetDType(stepTarget, condDType, xDType, yDType gpu.DType) gpu.DType {
	if condDType == gpu.Float32 || xDType == gpu.Float32 || yDType == gpu.Float32 {
		return gpu.Float32
	}

	return stepTarget
}

func metalConstantOfShapeTargetDType(stepTarget gpu.DType, fill float32) gpu.DType {
	if isFloat16OverflowFinite(fill) {
		return gpu.Float32
	}

	return stepTarget
}

func resolveWhereBroadcastShape(condShape, xShape, yShape []int64) (outShape, gpuOutShape []int64, ok bool) {
	if (len(condShape) > 0 && !validGPUShape(condShape)) ||
		(len(xShape) > 0 && !validGPUShape(xShape)) ||
		(len(yShape) > 0 && !validGPUShape(yShape)) {
		return nil, nil, false
	}

	tmpShape, err := tensor.BroadcastShape(condShape, xShape)
	if err != nil {
		return nil, nil, false
	}

	outShape, err = tensor.BroadcastShape(tmpShape, yShape)
	if err != nil || len(outShape) > 6 || (len(outShape) > 0 && !validGPUShape(outShape)) {
		return nil, nil, false
	}

	return outShape, normalizeUploadShape(outShape), true
}

func resolveConstantOfShapeTarget(shapeTensor *tensor.Tensor) (outShape []int64, ok bool) {
	if shapeTensor == nil || shapeTensor.DataType() != Int64 || shapeTensor.Rank() != 1 || shapeTensor.Len() == 0 {
		return nil, false
	}

	var err error
	if outShape, err = shapeTensor.Int64Values(); err != nil || len(outShape) > 6 || !validGPUShape(outShape) {
		return nil, false
	}

	return outShape, true
}

func float32ToInt64Slice(values []float32) (out []int64) {
	out = make([]int64, len(values))
	for i, v := range values {
		out[i] = int64(v)
	}

	return out
}

func float32ToBoolSlice(values []float32) (out []bool) {
	out = make([]bool, len(values))
	for i, v := range values {
		out[i] = v != 0
	}

	return out
}

func (m *metalEvaluation) uploadFloat32Flagged(valueIndex int, shape []int64, f32Vals []float32, label string) (out *gpu.Tensor, err error) {
	uploadShape := normalizeUploadShape(shape)

	var root *gpu.Tensor
	if m.testOps != nil && m.testOps.uploadBuffer != nil {
		if out, root, err = m.testOps.uploadBuffer(gpu.Float32, uploadShape, f32Vals); err != nil {
			return nil, fmt.Errorf("upload host %s input to Metal: %w", label, err)
		}
	} else {
		if out, root, err = m.acquireUploadBufferForDType(gpu.Float32, uploadShape); err != nil {
			return nil, fmt.Errorf("allocate Metal %s input buffer: %w", label, err)
		}

		if err = out.UploadFloat32As(f32Vals); err != nil {
			m.releaseBuffer(root)
			return nil, fmt.Errorf("upload host %s input to Metal: %w", label, err)
		}
	}

	m.values[valueIndex] = out
	m.roots[valueIndex] = root
	m.shapes[valueIndex] = shape
	m.stats.HostUploads++
	return out, nil
}

func (m *metalEvaluation) ensureInt64AsFloat32(e *evaluation, valueIndex int) (out *gpu.Tensor, ok bool, err error) {
	if m.values[valueIndex] != nil {
		return m.values[valueIndex], m.int64AsFloat32[valueIndex], nil
	}

	host := e.storage.values[valueIndex]
	if host == nil || host.DataType() != Int64 {
		return nil, false, nil
	}

	var i64Vals []int64
	if i64Vals, err = host.Int64Values(); err != nil {
		return nil, false, nil
	}

	var f32Vals []float32
	if f32Vals, ok = int64ValuesAsFloat32(i64Vals); !ok {
		return nil, false, nil
	}

	shape := host.Shape()
	if len(shape) > 0 && !validGPUShape(shape) {
		return nil, false, nil
	}

	if out, err = m.uploadFloat32Flagged(valueIndex, shape, f32Vals, "int64"); err != nil {
		return nil, false, err
	}

	m.int64AsFloat32[valueIndex] = true
	return out, true, nil
}

func (m *metalEvaluation) ensureBoolAsFloat32(e *evaluation, valueIndex int) (out *gpu.Tensor, ok bool, err error) {
	if m.values[valueIndex] != nil {
		return m.values[valueIndex], m.boolAsFloat32[valueIndex], nil
	}

	if e.storage.ext == nil || e.storage.ext[valueIndex].bools == nil {
		return nil, false, nil
	}

	bt := e.storage.ext[valueIndex].bools
	shape := bt.shapeCopy()
	if len(shape) > 0 && !validGPUShape(shape) {
		return nil, false, nil
	}

	if out, err = m.uploadFloat32Flagged(valueIndex, shape, boolSliceAsFloat32(bt.values), "bool"); err != nil {
		return nil, false, err
	}

	m.boolAsFloat32[valueIndex] = true
	return out, true, nil
}

func (m *metalEvaluation) ensureDeviceInput(e *evaluation, valueIndex int) (out *gpu.Tensor, err error) {
	if m.values[valueIndex] != nil {
		return m.values[valueIndex], nil
	}

	if weight, ok := m.plan.weights[valueIndex]; ok {
		return weight, nil
	}

	var (
		values []float32
		shape  []int64
	)
	if e.storage.borrowedF32 != nil && e.storage.borrowedF32[valueIndex] != nil {
		b := e.storage.borrowedF32[valueIndex]
		values = b.values
		shape = b.shapeSlice()
	} else {
		host := e.storage.values[valueIndex]
		if host == nil {
			return nil, fmt.Errorf("%w: missing value %d for Metal upload", ErrInvalidModel, valueIndex)
		}

		if values, err = host.Float32Values(); err != nil {
			return nil, fmt.Errorf("read host input for Metal upload: %w", err)
		}

		shape = host.Shape()
	}
	uploadShape := shape
	if len(uploadShape) == 0 {
		uploadShape = []int64{1}
	}

	if !validGPUShape(uploadShape) {
		return nil, fmt.Errorf("%w: cannot upload non-positive Metal shape %v", ErrInvalidModel, shape)
	}

	target := gpu.Float32
	if m.plan.options.ActivationPrecision == ActivationFloat16 &&
		valueIndex >= 0 &&
		valueIndex < len(m.plan.activationNeedsFloat32) &&
		!m.plan.activationNeedsFloat32[valueIndex] {
		target = gpu.Float16
	}

	var root *gpu.Tensor
	if out, root, err = m.acquireUploadBufferForDType(target, uploadShape); err != nil {
		return nil, fmt.Errorf("allocate Metal input buffer: %w", err)
	}

	if target == gpu.Float32 {
		err = out.Upload(values)
	} else {
		err = out.UploadFloat32As(values)
	}
	if err != nil {
		m.releaseBuffer(root)
		return nil, fmt.Errorf("upload host input to Metal: %w", err)
	}

	m.values[valueIndex] = out
	m.roots[valueIndex] = root
	m.shapes[valueIndex] = shape
	m.stats.HostUploads++
	return out, nil
}

func (m *metalEvaluation) prepareOutputsForDownload(e *evaluation, indices []int) (err error) {
	for _, valueIndex := range indices {
		if valueIndex < 0 || e.storage.values[valueIndex] != nil {
			continue
		}

		if e.storage.ext != nil && !e.storage.ext[valueIndex].isZero() {
			continue
		}

		resident := m.values[valueIndex]
		if resident == nil || resident.DType() == gpu.Float32 || resident.DType() == gpu.Int32 || resident.DType().IsQuantized() {
			continue
		}

		if err = m.ensureScope(); err != nil {
			return err
		}

		var (
			f32Dst  *gpu.Tensor
			f32Root *gpu.Tensor
		)

		if f32Dst, f32Root, err = m.acquireBufferForDType(gpu.Float32, resident.Shape()); err != nil {
			return fmt.Errorf("allocate Metal output cast buffer: %w", err)
		}

		if err = m.scope.Cast(resident, f32Dst); err != nil {
			m.releaseBuffer(f32Root)
			return fmt.Errorf("encode Metal %s->float32 output cast: %w", resident.DType(), err)
		}

		oldRoot := m.roots[valueIndex]
		m.values[valueIndex] = f32Dst
		m.roots[valueIndex] = f32Root
		m.releaseBuffer(oldRoot)
	}

	return nil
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

	if m.int32AsFloat32[valueIndex] {
		var f32Host *tensor.Tensor
		if f32Host, err = m.downloadFloat32(resident, m.shapes[valueIndex], "Metal int32 tensor"); err != nil {
			return nil, err
		}

		var f32Vals []float32
		if f32Vals, err = f32Host.Float32Values(); err != nil {
			return nil, err
		}

		i32Vals := make([]int32, len(f32Vals))
		for i, v := range f32Vals {
			i32Vals[i] = int32(v)
		}

		var st *scalarTensor[int32]
		if st, err = newScalarTensor(Int32, m.shapes[valueIndex], i32Vals); err != nil {
			return nil, err
		}

		e.storage.setExt(valueIndex, extValue{int32s: st})
		m.stats.HostDownloads++
		return nil, nil
	}

	if m.int64AsInt32[valueIndex] || m.boolAsInt32[valueIndex] || m.int32AsInt32[valueIndex] {
		if err = m.flush(); err != nil {
			return nil, err
		}

		resident = m.values[valueIndex]
		elements, _, err := tensor.ValidateShape(m.shapes[valueIndex], Float32)
		if err != nil {
			return nil, fmt.Errorf("validate Metal int32 tensor shape: %w", err)
		}

		i32Vals := make([]int32, elements)
		if err = resident.DownloadInt32Into(i32Vals); err != nil {
			return nil, fmt.Errorf("download Metal int32 tensor: %w", err)
		}

		if m.boolAsInt32[valueIndex] {
			return nil, m.finishBoolInt32Download(e, valueIndex, m.shapes[valueIndex], i32Vals)
		}
		if m.int32AsInt32[valueIndex] {
			return nil, m.finishInt32DirectDownload(e, valueIndex, m.shapes[valueIndex], i32Vals)
		}
		return m.finishInt32IndexDownload(e, valueIndex, m.shapes[valueIndex], i32Vals)
	}

	if m.int64AsFloat32[valueIndex] {
		var f32Host *tensor.Tensor
		if f32Host, err = m.downloadOpFloat32(resident, m.shapes[valueIndex], "Metal int64 tensor"); err != nil {
			return nil, err
		}

		var f32Vals []float32
		if f32Vals, err = f32Host.Float32Values(); err != nil {
			return nil, err
		}

		if out, err = tensor.FromInt64(m.shapes[valueIndex], float32ToInt64Slice(f32Vals)); err != nil {
			return nil, err
		}

		e.storage.values[valueIndex] = out
		m.stats.HostDownloads++
		return out, nil
	}

	if m.boolAsFloat32[valueIndex] {
		var f32Host *tensor.Tensor
		if f32Host, err = m.downloadOpFloat32(resident, m.shapes[valueIndex], "Metal bool tensor"); err != nil {
			return nil, err
		}

		var f32Vals []float32
		if f32Vals, err = f32Host.Float32Values(); err != nil {
			return nil, err
		}

		var bt *boolTensor
		if bt, err = newBoolTensor(m.shapes[valueIndex], float32ToBoolSlice(f32Vals)); err != nil {
			return nil, err
		}

		e.storage.setExt(valueIndex, extValue{bools: bt})
		m.stats.HostDownloads++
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
		if valueIndex < 0 || e.storage.values[valueIndex] != nil || (e.storage.ext != nil && !e.storage.ext[valueIndex].isZero()) {
			continue
		}

		if e.storage.borrowedF32 != nil && e.storage.borrowedF32[valueIndex] != nil {
			if _, err = e.ensureHostTensor(valueIndex); err != nil {
				return err
			}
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

		downloadTensor = f32Root
	} else if downloadTensor, err = m.promoteScopeView(downloadTensor); err != nil {
		return nil, err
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

	if err = m.promoteScopeViews(); err != nil {
		_ = m.scope.Close()
		m.scope = nil
		return err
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
		if m.int32AsFloat32[valueIndex] || m.int32AsInt32[valueIndex] {
			return Int32, m.shapes[valueIndex]
		}

		if m.int64AsFloat32[valueIndex] || m.int64AsInt32[valueIndex] {
			return Int64, m.shapes[valueIndex]
		}

		if m.boolAsFloat32[valueIndex] || m.boolAsInt32[valueIndex] {
			return Bool, m.shapes[valueIndex]
		}

		if m.dynQuantShifted[valueIndex] {
			return Uint8, m.shapes[valueIndex]
		}

		return Float32, m.shapes[valueIndex]
	}

	if e.storage.values[valueIndex] != nil {
		return e.storage.values[valueIndex].DataType(), e.storage.values[valueIndex].Shape()
	}

	if e.storage.borrowedF32 != nil && e.storage.borrowedF32[valueIndex] != nil {
		return Float32, e.storage.borrowedF32[valueIndex].shapeSlice()
	}

	if e.storage.ext != nil && !e.storage.ext[valueIndex].isZero() {
		return e.storage.ext[valueIndex].dataType(), e.storage.ext[valueIndex].shapeCopy()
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

	clear(m.scopeOwnedViews)
	for _, view := range m.views {
		if view != nil {
			err = errors.Join(err, view.Close())
		}
	}

	clear(m.views)
	m.views = m.views[:0]
	m.parent = nil
	for idx, res := range m.fusedLNOut {
		m.releaseBuffer(res.root)
		delete(m.fusedLNOut, idx)
	}

	for idx, held := range m.fusedSDPAHeld {
		m.releaseFusedSDPAHeld(held)
		delete(m.fusedSDPAHeld, idx)
	}
	for idx, res := range m.fusedSDPAOut {
		m.releaseBuffer(res.root)
		delete(m.fusedSDPAOut, idx)
	}

	for idx, res := range m.fusedGatherDQOut {
		m.releaseBuffer(res.root)
		delete(m.fusedGatherDQOut, idx)
	}

	m.releasePendingV021Fusions(m)

	for buf := range m.refs {
		delete(m.refs, buf)
		m.cache.release(buf)
	}

	return err
}

func (m *metalEvaluation) tryIf(e *evaluation, step operators.Step) (handled bool, err error) {
	var cond bool
	if cond, err = e.readIfCondition(step.Inputs[0]); err != nil {
		return true, err
	}

	position := m.stepPosition
	if position < 0 || position >= len(e.plan.ifPlans) || e.plan.ifPlans[position] == nil {
		return false, nil
	}

	branch := e.plan.ifPlans[position]
	branchPlan := branch.elsePlan
	captures := step.ElseCaptures
	if cond {
		branchPlan = branch.thenPlan
		captures = step.ThenCaptures
	}

	if branchPlan.metal == nil {
		return false, nil
	}

	var subEval evaluation
	subEval.ctx = e.ctx
	subEval.plan = branchPlan
	subEval.budget = e.budget
	subEval.storage = newRunStorage(branchPlan.lifetimes, e.budget)
	subEval.shapeCache = e.shapeCache
	subEval.symbols = make(map[string]int64)

	var subMetal metalEvaluation
	subMetal.ctx = m.ctx
	subMetal.plan = branchPlan.metal
	subMetal.cache = m.cache
	subMetal.shapeMemoCache = m.shapeMemoCache.child(branchPlan.metal)
	subMetal.scope = m.scope
	m.scope = nil
	subMetal.values = make([]*gpu.Tensor, len(branchPlan.values))
	subMetal.roots = make([]*gpu.Tensor, len(branchPlan.values))
	subMetal.shapes = make([][]int64, len(branchPlan.values))
	subMetal.int32AsFloat32 = make([]bool, len(branchPlan.values))
	subMetal.int32AsInt32 = make([]bool, len(branchPlan.values))
	subMetal.int64AsFloat32 = make([]bool, len(branchPlan.values))
	subMetal.int64AsInt32 = make([]bool, len(branchPlan.values))
	subMetal.boolAsFloat32 = make([]bool, len(branchPlan.values))
	subMetal.boolAsInt32 = make([]bool, len(branchPlan.values))
	subMetal.dynQuantShifted = make([]bool, len(branchPlan.values))
	subMetal.refs = m.refs
	subMetal.scopeLeased = m.scopeLeased
	if m.scopeOwnedViews == nil {
		m.scopeOwnedViews = make(map[*gpu.Tensor]struct{})
	}
	subMetal.scopeOwnedViews = m.scopeOwnedViews
	subMetal.parent = m
	subMetal.stepPosition = -1
	subMetal.stats.Active = true
	subEval.metal = &subMetal

	defer func() {
		m.scope = subMetal.scope
		subMetal.scope = nil
		m.views = append(m.views, subMetal.views...)
		subMetal.views = nil
		m.stats.DeviceOps += subMetal.stats.DeviceOps
		m.stats.HostFallbackOps += subMetal.stats.HostFallbackOps
		m.stats.ScopeSubmits += subMetal.stats.ScopeSubmits
		m.stats.HostUploads += subMetal.stats.HostUploads
		m.stats.HostDownloads += subMetal.stats.HostDownloads

		for idx, res := range subMetal.fusedLNOut {
			m.releaseBuffer(res.root)
			delete(subMetal.fusedLNOut, idx)
		}

		for idx, held := range subMetal.fusedSDPAHeld {
			m.releaseFusedSDPAHeld(held)
			delete(subMetal.fusedSDPAHeld, idx)
		}
		for idx, res := range subMetal.fusedSDPAOut {
			m.releaseBuffer(res.root)
			delete(subMetal.fusedSDPAOut, idx)
		}

		for idx, res := range subMetal.fusedGatherDQOut {
			m.releaseBuffer(res.root)
			delete(subMetal.fusedGatherDQOut, idx)
		}

		m.releasePendingV021Fusions(&subMetal)

		for idx, root := range subMetal.roots {
			if root != nil {
				m.releaseBuffer(root)
				subMetal.roots[idx] = nil
			}

			subMetal.values[idx] = nil
		}
	}()

	if err = subEval.bind(nil); err != nil {
		return true, err
	}

	for _, capture := range captures {
		if m.deferredTransposes != nil {
			if dt, ok := m.deferredTransposes[capture.ParentIndex]; ok {
				if _, err = m.materializeDeferredTranspose(e, capture.ParentIndex, dt); err != nil {
					return true, err
				}
			}
		}

		if m.values[capture.ParentIndex] != nil {
			subMetal.values[capture.SubgraphIndex] = m.values[capture.ParentIndex]
			subMetal.roots[capture.SubgraphIndex] = m.roots[capture.ParentIndex]
			if m.roots[capture.ParentIndex] != nil {
				m.refs[m.roots[capture.ParentIndex]]++
			}

			subMetal.shapes[capture.SubgraphIndex] = slices.Clone(m.shapes[capture.ParentIndex])
			subMetal.int32AsFloat32[capture.SubgraphIndex] = m.int32AsFloat32[capture.ParentIndex]
			subMetal.int32AsInt32[capture.SubgraphIndex] = m.int32AsInt32[capture.ParentIndex]
			subMetal.int64AsFloat32[capture.SubgraphIndex] = m.int64AsFloat32[capture.ParentIndex]
			subMetal.int64AsInt32[capture.SubgraphIndex] = m.int64AsInt32[capture.ParentIndex]
			subMetal.boolAsFloat32[capture.SubgraphIndex] = m.boolAsFloat32[capture.ParentIndex]
			subMetal.boolAsInt32[capture.SubgraphIndex] = m.boolAsInt32[capture.ParentIndex]
			subMetal.dynQuantShifted[capture.SubgraphIndex] = m.dynQuantShifted[capture.ParentIndex]
		}

		if e.storage.ext != nil && !e.storage.ext[capture.ParentIndex].isZero() {
			subEval.storage.setExt(capture.SubgraphIndex, e.storage.ext[capture.ParentIndex])
		} else if e.storage.values[capture.ParentIndex] != nil {
			subEval.storage.values[capture.SubgraphIndex] = e.storage.values[capture.ParentIndex]
			subEval.storage.markShared(capture.SubgraphIndex)
		}
	}

	subMetal.beginShapeMemo(&subEval)

	for subPos, subStep := range branchPlan.steps {
		if err = e.ctx.Err(); err != nil {
			return true, subEval.nodeError(subStep, err)
		}

		if err = subEval.execute(subPos, subStep); err != nil {
			return true, subEval.nodeError(subStep, err)
		}

		if subMetal.shapeMemoRecording {
			subMetal.captureShapeMemoBoundaries(&subEval, subStep)
		}

		if err = e.ctx.Err(); err != nil {
			return true, subEval.nodeError(subStep, err)
		}

		subEval.storage.after(subPos)
		subMetal.after(subPos, branchPlan.lifetimes)
	}

	if subMetal.shapeMemoRecording {
		subMetal.commitShapeMemo()
	}

	subEval.storage.trim()

	for slot, parentOutIdx := range step.Outputs {
		if parentOutIdx < 0 {
			continue
		}

		subOutIdx := branchPlan.outputIndices[slot]
		if subMetal.deferredTransposes != nil {
			if dt, ok := subMetal.deferredTransposes[subOutIdx]; ok {
				if _, err = subMetal.materializeDeferredTranspose(&subEval, subOutIdx, dt); err != nil {
					return true, err
				}
			}
		}

		if subMetal.values[subOutIdx] != nil {
			outTensor := subMetal.values[subOutIdx]
			outRoot := subMetal.roots[subOutIdx]
			outShape := slices.Clone(subMetal.shapes[subOutIdx])
			if outRoot != nil {
				m.refs[outRoot]++
			}

			if subMetal.int32AsFloat32[subOutIdx] || subMetal.int32AsInt32[subOutIdx] || subMetal.int64AsFloat32[subOutIdx] || subMetal.int64AsInt32[subOutIdx] || subMetal.boolAsFloat32[subOutIdx] || subMetal.boolAsInt32[subOutIdx] || subMetal.dynQuantShifted[subOutIdx] {
				expectedType := Uint8
				if subMetal.int32AsFloat32[subOutIdx] || subMetal.int32AsInt32[subOutIdx] {
					expectedType = Int32
				} else if subMetal.int64AsFloat32[subOutIdx] || subMetal.int64AsInt32[subOutIdx] {
					expectedType = Int64
				} else if subMetal.boolAsFloat32[subOutIdx] || subMetal.boolAsInt32[subOutIdx] {
					expectedType = Bool
				}

				if err = e.checkValueShape(e.plan.values[parentOutIdx], expectedType, outShape, ErrInvalidModel); err != nil {
					m.releaseBuffer(outRoot)
					return true, operationError("run", err, e.plan.values[parentOutIdx].Name)
				}

				m.values[parentOutIdx] = outTensor
				m.roots[parentOutIdx] = outRoot
				m.shapes[parentOutIdx] = outShape
				m.int32AsFloat32[parentOutIdx] = subMetal.int32AsFloat32[subOutIdx]
				m.int32AsInt32[parentOutIdx] = subMetal.int32AsInt32[subOutIdx]
				m.int64AsFloat32[parentOutIdx] = subMetal.int64AsFloat32[subOutIdx]
				m.int64AsInt32[parentOutIdx] = subMetal.int64AsInt32[subOutIdx]
				m.boolAsFloat32[parentOutIdx] = subMetal.boolAsFloat32[subOutIdx]
				m.boolAsInt32[parentOutIdx] = subMetal.boolAsInt32[subOutIdx]
				m.dynQuantShifted[parentOutIdx] = subMetal.dynQuantShifted[subOutIdx]
				e.storage.values[parentOutIdx] = nil
				continue
			}

			if err = m.publishGPUValueRecord(e, parentOutIdx, outTensor, outRoot, outShape); err != nil {
				m.releaseBuffer(outRoot)
				return true, err
			}

			continue
		}

		if subEval.storage.ext != nil && !subEval.storage.ext[subOutIdx].isZero() {
			extOut := subEval.storage.ext[subOutIdx]
			if err = e.checkValueShape(e.plan.values[parentOutIdx], extOut.dataType(), extOut.shape(), ErrInvalidModel); err != nil {
				return true, operationError("run", err, e.plan.values[parentOutIdx].Name)
			}

			e.storage.setExt(parentOutIdx, extOut)
			continue
		}

		if subEval.storage.values[subOutIdx] != nil {
			outVal := subEval.storage.values[subOutIdx]
			if err = e.checkValue(e.plan.values[parentOutIdx], outVal, ErrInvalidModel); err != nil {
				return true, operationError("run", err, e.plan.values[parentOutIdx].Name)
			}

			e.storage.values[parentOutIdx] = outVal
			if (subEval.storage.shared != nil && subEval.storage.shared[subOutIdx]) || branchPlan.values[subOutIdx].Producer < 0 {
				e.storage.markShared(parentOutIdx)
			}

			continue
		}

		return true, fmt.Errorf("%w: If branch output %q missing", ErrInvalidModel, branchPlan.outputs[slot].Name)
	}

	return true, nil
}
