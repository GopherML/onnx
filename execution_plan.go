package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

func newExecutionPlan(ctx context.Context, compiled *operators.Plan, limits Limits, execution ExecutionOptions) (out *executionPlan, err error) {
	return newExecutionPlanWithOptimize(ctx, compiled, limits, execution, true)
}

func newExecutionPlanWithOptimize(ctx context.Context, compiled *operators.Plan, limits Limits, execution ExecutionOptions, optimize bool) (out *executionPlan, err error) {
	return newExecutionPlanInternal(ctx, compiled, limits, execution, optimize, nil, nil)
}

func newExecutionPlanInternal(
	ctx context.Context,
	compiled *operators.Plan,
	limits Limits,
	execution ExecutionOptions,
	optimize bool,
	sharedDevice *gpu.Device,
	sharedWeights map[sharedWeightKey]*gpu.Tensor,
) (out *executionPlan, err error) {
	var p executionPlan
	p.refs = 1
	p.limits = limits
	p.loadBytes, p.residentBytes = compiled.Usage()
	// Count copied metadata rather than multiplying prior load reservations:
	// neither constant storage nor immutable string data is copied here.
	var snapshotBytes int64
	if snapshotBytes, err = compiled.SnapshotBytes(ctx); err != nil {
		return nil, err
	}

	if p.loadBytes > limits.MaxLoadBytes || snapshotBytes > limits.MaxLoadBytes-p.loadBytes {
		return nil, fmt.Errorf("%w: executable plan snapshots", ErrLimit)
	}

	p.loadBytes += snapshotBytes
	description := compiled.Metadata()
	p.inputs, p.outputs = compiled.Inputs(), compiled.Outputs()
	p.values, p.steps = compiled.Values(), compiled.Steps()
	p.metadata = Metadata{Name: description.Name, Producer: description.Producer, IRVersion: description.IRVersion, Opset: description.Opset}
	if p.metadata.Inputs, err = publicInfos(ctx, p.inputs); err != nil {
		return nil, err
	}

	if p.metadata.Outputs, err = publicInfos(ctx, p.outputs); err != nil {
		return nil, err
	}

	p.indices, p.inputIndices, p.outputNames = make(map[string]int), make(map[string]int), make(map[string]int)
	for index, value := range p.values {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		p.indices[value.Name] = index
		if value.Input {
			p.inputIndices[value.Name] = index
		}
	}
	for _, output := range p.outputs {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		p.outputIndices = append(p.outputIndices, p.indices[output.Name])
		p.outputNames[output.Name] = p.indices[output.Name]
	}
	// Exact-capacity storage uses at most five int arrays plus pinned flags
	// per value (41 bytes), and one temporary int counter per step (8 bytes).
	// This includes construction work; Go slice headers/objects are not payload.
	available := limits.MaxLoadBytes - p.loadBytes
	if int64(len(p.values)) > available/41 {
		return nil, fmt.Errorf("%w: value lifetime metadata", ErrLimit)
	}

	lifetimeBytes := int64(len(p.values)) * 41
	if int64(len(p.steps)) > (available-lifetimeBytes)/8 {
		return nil, fmt.Errorf("%w: lifetime retirement counters", ErrLimit)
	}

	p.loadBytes += lifetimeBytes + int64(len(p.steps))*8
	if optimize {
		if err = newGraphOptimizer(ctx, &p).optimize(); err != nil {
			return nil, err
		}
	}

	if err = p.prepareCalls(ctx, execution.Device != DeviceMetal); err != nil {
		return nil, err
	}

	if p.lifetimes, err = newValueLifetimes(ctx, &p); err != nil {
		return nil, err
	}

	if execution.Device != DeviceMetal {
		if err = p.detectCPUFusedTransposeMatMul(ctx); err != nil {
			return nil, err
		}

		if err = p.detectCPUQuantEpilogue(ctx); err != nil {
			return nil, err
		}
	}

	p.destinationLimit = p.destinationBudget(ctx)
	if execution.Device == DeviceMetal {
		if sharedDevice != nil {
			p.metal, err = newMetalPlanWithDevice(ctx, sharedDevice, false, sharedWeights, p.values, p.steps, p.lifetimes, p.outputNames, execution)
		} else {
			p.metal, err = newMetalPlan(ctx, p.values, p.steps, p.lifetimes, p.outputNames, execution)
		}

		if err != nil {
			return nil, err
		}
	}

	if err = p.prepareIfBranches(ctx, execution, optimize); err != nil {
		_ = closeIfPlans(p.ifPlans)
		if p.metal != nil {
			_ = p.metal.close()
		}

		return nil, err
	}

	return &p, nil
}

type ifBranchPlan struct {
	thenPlan *executionPlan
	elsePlan *executionPlan
}

type executionPlan struct {
	mu                   sync.Mutex
	refs                 int
	sessions             int
	limits               Limits
	loadBytes            int64
	residentBytes        int64
	metadata             Metadata
	inputs               []graph.ValueInfo
	outputs              []graph.ValueInfo
	values               []operators.Value
	steps                []operators.Step
	indices              map[string]int
	inputIndices         map[string]int
	outputIndices        []int
	outputNames          map[string]int
	lifetimes            *valueLifetimes
	calls                []*preparedCall
	ifPlans              []*ifBranchPlan
	preparedWeights      []*tensor.PreparedRightTranspose
	preparedQuantWeights []*preparedQuantWeight
	cpuFusedTranspose    map[int]cpuFusedTransposeInfo
	cpuFusedMatMul       map[int]int
	cpuQuantEpilogueSkip map[int]bool
	cpuQuantEpilogueRun  map[int]*cpuQuantEpilogueInfo
	callBytes            int64
	destinationLimit     int64
	destinationMinimum   int64
	metal                *metalPlan
}

func (p *executionPlan) prepareIfBranches(ctx context.Context, execution ExecutionOptions, optimize bool) (err error) {
	var (
		sharedDevice  *gpu.Device
		sharedWeights map[sharedWeightKey]*gpu.Tensor
	)

	if p.metal != nil {
		sharedDevice = p.metal.device
		sharedWeights = p.metal.sharedWeights
	}

	for position, step := range p.steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if step.Operator != "If" {
			continue
		}

		if p.ifPlans == nil {
			p.ifPlans = make([]*ifBranchPlan, len(p.steps))
		}

		var branch ifBranchPlan
		if branch.thenPlan, err = newExecutionPlanInternal(ctx, step.ThenBranch, p.limits, execution, optimize, sharedDevice, sharedWeights); err != nil {
			return fmt.Errorf("compile If then_branch: %w", err)
		}

		if branch.elsePlan, err = newExecutionPlanInternal(ctx, step.ElseBranch, p.limits, execution, optimize, sharedDevice, sharedWeights); err != nil {
			_ = closeExecutionPlanTree(branch.thenPlan)
			return fmt.Errorf("compile If else_branch: %w", err)
		}

		if p.metal != nil {
			for _, branchDef := range []struct {
				sub      *executionPlan
				captures []operators.CaptureBinding
			}{
				{sub: branch.thenPlan, captures: step.ThenCaptures},
				{sub: branch.elsePlan, captures: step.ElseCaptures},
			} {
				sub := branchDef.sub
				if sub.metal != nil {
					extraInputs := make([]int, 0, len(branchDef.captures))
					for _, cap := range branchDef.captures {
						extraInputs = append(extraInputs, cap.SubgraphIndex)
					}
					sub.metal.shapeMemo = computeShapeMemoPlanWithInputs(sub.values, sub.steps, sub.outputNames, sub.metal.fusedGatherDQSkip, extraInputs)

					p.metal.stats.WeightTensors += sub.metal.stats.WeightTensors
					p.metal.stats.WeightBytes += sub.metal.stats.WeightBytes
					p.metal.stats.FP32EquivalentWeightBytes += sub.metal.stats.FP32EquivalentWeightBytes
					p.metal.stats.ReducedPrecisionTensors += sub.metal.stats.ReducedPrecisionTensors
				}
			}
		}

		p.ifPlans[position] = &branch
	}

	return nil
}

func closeIfPlans(ifPlans []*ifBranchPlan) (err error) {
	for _, branch := range ifPlans {
		if branch == nil {
			continue
		}

		err = errors.Join(err, closeExecutionPlanTree(branch.thenPlan))
		err = errors.Join(err, closeExecutionPlanTree(branch.elsePlan))
	}

	return err
}

func closeExecutionPlanTree(plan *executionPlan) (err error) {
	if plan == nil {
		return nil
	}

	err = errors.Join(err, closeIfPlans(plan.ifPlans))
	plan.ifPlans = nil
	if plan.metal != nil {
		err = errors.Join(err, plan.metal.close())
		plan.metal = nil
	}

	return err
}

func (p *executionPlan) prepareCalls(ctx context.Context, packCPUWeights bool) (err error) {
	var constants []*graph.Constant
	for position, step := range p.steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if !operators.IsCNNOperator(step.Operator) && !preparedNumericalOperator(step.Operator) && step.Operator != "Reshape" {
			continue
		}

		// Bound copied scalar metadata/configs (512 bytes), all input shapes,
		// output shape and Reshape target before allocating preparation state.
		bytes, available := int64(512), p.limits.MaxLoadBytes-p.loadBytes
		if available < bytes || int64(p.limits.MaxRank) > (available-bytes)/16 {
			continue
		}

		bytes += int64(p.limits.MaxRank) * 16
		for _, index := range step.Inputs {
			if index >= 0 {
				rank := int64(len(p.values[index].Info.Dimensions))
				if rank > (available-bytes)/8 {
					bytes = available + 1
					break
				}

				bytes += rank * 8
			}
		}
		if bytes > available {
			continue
		}

		var target *graph.Constant
		if step.Operator == "Reshape" {
			if constants == nil {
				if constants, err = preparedCallConstants(ctx, p.values, p.steps); err != nil {
					return err
				}
			}

			target = constants[step.Inputs[1]]
		}

		call := newPreparedCall(ctx, step, p.values, target, p.limits)
		if call == nil {
			continue
		}

		if p.calls == nil {
			p.calls = make([]*preparedCall, len(p.steps))
		}

		p.calls[position] = call
		p.loadBytes += bytes
		p.callBytes += bytes
	}

	if packCPUWeights {
		if constants, err = p.prepareCPUWeights(ctx, constants); err != nil {
			return err
		}

		if constants, err = p.prepareCPUQuantWeights(ctx, constants); err != nil {
			return err
		}
	}

	return p.prepareReshapes(ctx, constants)
}

type preparedWeightKey struct {
	valueIndex int
	transpose  bool
}

func (p *executionPlan) prepareCPUWeights(ctx context.Context, constants []*graph.Constant) (out []*graph.Constant, err error) {
	var byKey map[preparedWeightKey]*tensor.PreparedRightTranspose
	for position, step := range p.steps {
		if err = ctx.Err(); err != nil {
			return constants, err
		}

		if len(step.Inputs) < 2 || step.Inputs[1] < 0 {
			continue
		}

		var needTranspose bool
		switch step.Operator {
		case "MatMul":
			needTranspose = true
		case "Gemm":
			if step.Gemm.TransposeA {
				continue
			}

			needTranspose = !step.Gemm.TransposeB
		default:
			continue
		}

		if constants == nil {
			if constants, err = preparedCallConstants(ctx, p.values, p.steps); err != nil {
				return nil, err
			}
		}

		rightIdx := step.Inputs[1]
		rightConst := constants[rightIdx]
		if rightConst == nil || rightConst.DataType() != Float32 || rightConst.Rank() != 2 {
			continue
		}

		shape := rightConst.Shape()
		if shape[0] <= 0 || shape[1] <= 0 {
			continue
		}

		key := preparedWeightKey{valueIndex: rightIdx, transpose: needTranspose}
		var prepared *tensor.PreparedRightTranspose
		if byKey != nil {
			prepared = byKey[key]
		}

		if prepared == nil {
			outRows, outCols := shape[0], shape[1]
			if needTranspose {
				outRows, outCols = shape[1], shape[0]
			}

			if outRows > math.MaxInt64-7 {
				continue
			}

			packedRows := ((outRows + 7) / 8) * 8
			available := p.limits.MaxLoadBytes - p.loadBytes
			if outCols > available/4 || packedRows > available/(outCols*4) {
				continue
			}

			packedBytes := packedRows * outCols * 4
			var values []float32
			if values, err = rightConst.Float32Values(); err != nil {
				err = nil
				continue
			}

			if needTranspose {
				values = transposeFloat32Matrix(values, shape[0], shape[1])
			}

			var prepErr error
			if prepared, prepErr = tensor.PrepareRightTranspose([]int64{outRows, outCols}, values); prepErr != nil {
				continue
			}

			if byKey == nil {
				byKey = make(map[preparedWeightKey]*tensor.PreparedRightTranspose)
			}

			byKey[key] = prepared
			p.loadBytes += packedBytes
			p.callBytes += packedBytes
		}

		if p.preparedWeights == nil {
			p.preparedWeights = make([]*tensor.PreparedRightTranspose, len(p.steps))
		}

		p.preparedWeights[position] = prepared
		if position < len(p.calls) && p.calls[position] != nil && p.calls[position].numerical != nil {
			p.calls[position].numerical.preparedWeight = prepared
		}
	}

	return constants, nil
}

type cpuFusedTransposeInfo struct {
	matMulPosition int
	inputIndex     int
	outputIndex    int
	requiresRank2  bool
}

func (p *executionPlan) detectCPUFusedTransposeMatMul(ctx context.Context) (err error) {
	if p.lifetimes == nil {
		return nil
	}

	transposePosByOutput := make(map[int]int)
	for pos, step := range p.steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if step.Operator == "Transpose" && len(step.Inputs) == 1 && step.Inputs[0] >= 0 && len(step.Outputs) == 1 && step.Outputs[0] >= 0 {
			transposePosByOutput[step.Outputs[0]] = pos
		}
	}

	if len(transposePosByOutput) == 0 {
		return nil
	}

	for mmPos, mmStep := range p.steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if mmStep.Operator != "MatMul" || len(mmStep.Inputs) != 2 || mmStep.Inputs[0] < 0 || mmStep.Inputs[1] < 0 {
			continue
		}

		if p.preparedWeight(mmPos) != nil {
			continue
		}

		leftIdx, btIdx := mmStep.Inputs[0], mmStep.Inputs[1]
		if leftIdx == btIdx || btIdx >= len(p.values) || btIdx >= len(p.lifetimes.consumers) {
			continue
		}

		trPos, hasTr := transposePosByOutput[btIdx]
		if !hasTr {
			continue
		}

		if _, isOutput := p.outputNames[p.values[btIdx].Name]; isOutput {
			continue
		}

		if p.lifetimes.consumers[btIdx] != 1 || p.lifetimes.owners[btIdx] != btIdx || p.lifetimes.pinned[btIdx] {
			continue
		}

		trStep := p.steps[trPos]
		bIdx := trStep.Inputs[0]
		if bIdx < 0 || bIdx >= len(p.values) || leftIdx >= len(p.values) {
			continue
		}

		leftInfo := p.values[leftIdx].Info
		if leftInfo.DataType != Invalid && leftInfo.DataType != Float32 {
			continue
		}

		if leftInfo.ShapeKnown && len(leftInfo.Dimensions) < 2 {
			continue
		}

		bInfo := p.values[bIdx].Info
		if bInfo.DataType != Invalid && bInfo.DataType != Float32 {
			continue
		}

		if bInfo.ShapeKnown && len(bInfo.Dimensions) < 2 {
			continue
		}

		var requiresRank2 bool
		if trStep.PermutationSet {
			if !isLastTwoAxesSwap(trStep.Permutation) {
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

		if p.cpuFusedTranspose == nil {
			p.cpuFusedTranspose = make(map[int]cpuFusedTransposeInfo)
			p.cpuFusedMatMul = make(map[int]int)
		}

		p.cpuFusedTranspose[trPos] = cpuFusedTransposeInfo{
			matMulPosition: mmPos,
			inputIndex:     bIdx,
			outputIndex:    btIdx,
			requiresRank2:  requiresRank2,
		}
		p.cpuFusedMatMul[mmPos] = trPos
		p.lifetimes.extendLifetime(bIdx, mmPos)
	}

	return nil
}

type cpuQuantEpilogueInfo struct {
	quantPos int
	castPos  int
	mulPos   int
	addPos   int
	reluPos  int
	finalPos int
	scaleIdx int
	biasIdx  int
	hasRelu  bool
	finalOut int
}

func (p *executionPlan) detectCPUQuantEpilogue(ctx context.Context) (err error) {
	if p.lifetimes == nil || len(p.steps) == 0 {
		return nil
	}

	consumerPos := make([]int, len(p.values))
	for i := range consumerPos {
		consumerPos[i] = -1
	}

	for pos, step := range p.steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		for _, inIdx := range step.Inputs {
			if inIdx >= 0 && inIdx < len(consumerPos) {
				if consumerPos[inIdx] == -1 {
					consumerPos[inIdx] = pos
				} else {
					consumerPos[inIdx] = -2
				}
			}
		}
	}

	singleConsumerStep := func(valIdx int) (nextPos int, ok bool) {
		if valIdx < 0 || valIdx >= len(p.values) || valIdx >= len(p.lifetimes.consumers) {
			return -1, false
		}

		if _, isOut := p.outputNames[p.values[valIdx].Name]; isOut {
			return -1, false
		}

		if p.lifetimes.consumers[valIdx] != 1 || p.lifetimes.owners[valIdx] != valIdx || p.lifetimes.pinned[valIdx] {
			return -1, false
		}

		nextPos = consumerPos[valIdx]
		if nextPos < 0 {
			return -1, false
		}

		return nextPos, true
	}

	for quantPos, quantStep := range p.steps {
		if err = ctx.Err(); err != nil {
			return err
		}

		if quantStep.Operator != "ConvInteger" && quantStep.Operator != "MatMulInteger" {
			continue
		}

		if len(quantStep.Inputs) < 2 || len(quantStep.Outputs) != 1 || quantStep.Outputs[0] < 0 {
			continue
		}

		qOutIdx := quantStep.Outputs[0]
		castPos, hasCast := singleConsumerStep(qOutIdx)
		if !hasCast || castPos <= quantPos {
			continue
		}

		castStep := p.steps[castPos]
		if castStep.Operator != "Cast" || castStep.CastTo != Float32 {
			continue
		}

		if len(castStep.Inputs) != 1 || castStep.Inputs[0] != qOutIdx || len(castStep.Outputs) != 1 || castStep.Outputs[0] < 0 {
			continue
		}

		castOutIdx := castStep.Outputs[0]
		mulPos, hasMul := singleConsumerStep(castOutIdx)
		if !hasMul || mulPos <= castPos {
			continue
		}

		mulStep := p.steps[mulPos]
		if mulStep.Operator != "Mul" || len(mulStep.Inputs) != 2 || mulStep.Inputs[0] < 0 || mulStep.Inputs[1] < 0 || mulStep.Inputs[0] == mulStep.Inputs[1] {
			continue
		}

		if len(mulStep.Outputs) != 1 || mulStep.Outputs[0] < 0 {
			continue
		}

		scaleIdx := mulStep.Inputs[1]
		if scaleIdx == castOutIdx {
			scaleIdx = mulStep.Inputs[0]
		}

		if scaleIdx < 0 || scaleIdx >= len(p.values) {
			continue
		}

		scaleInfo := p.values[scaleIdx].Info
		if scaleInfo.DataType != Invalid && scaleInfo.DataType != Float32 {
			continue
		}

		if scaleShape, known := p.staticValueFixedShape(scaleIdx); known {
			if !p.isStaticQuantEpilogueParamShape(quantStep, scaleShape) {
				continue
			}
		}

		addPos := -1
		biasIdx := -1
		reluPos := -1
		hasRelu := false
		finalPos := mulPos
		finalOut := mulStep.Outputs[0]

		if nextPos, hasNext := singleConsumerStep(mulStep.Outputs[0]); hasNext && nextPos > mulPos {
			nextStep := p.steps[nextPos]
			if nextStep.Operator == "Add" && len(nextStep.Inputs) == 2 && nextStep.Inputs[0] >= 0 && nextStep.Inputs[1] >= 0 && nextStep.Inputs[0] != nextStep.Inputs[1] && len(nextStep.Outputs) == 1 && nextStep.Outputs[0] >= 0 {
				candBias := nextStep.Inputs[1]
				if candBias == mulStep.Outputs[0] {
					candBias = nextStep.Inputs[0]
				}

				if candBias >= 0 && candBias < len(p.values) {
					biasInfo := p.values[candBias].Info
					biasTypeOK := biasInfo.DataType == Invalid || biasInfo.DataType == Float32
					if biasShape, known := p.staticValueFixedShape(candBias); biasTypeOK && known && p.isStaticQuantEpilogueParamShape(quantStep, biasShape) {
						addPos = nextPos
						biasIdx = candBias
						finalPos = addPos
						finalOut = nextStep.Outputs[0]

						if rPos, hasR := singleConsumerStep(nextStep.Outputs[0]); hasR && rPos > addPos {
							rStep := p.steps[rPos]
							if rStep.Operator == "Relu" && len(rStep.Inputs) == 1 && rStep.Inputs[0] == nextStep.Outputs[0] && len(rStep.Outputs) == 1 && rStep.Outputs[0] >= 0 {
								reluPos = rPos
								hasRelu = true
								finalPos = reluPos
								finalOut = rStep.Outputs[0]
							}
						}
					}
				}
			} else if nextStep.Operator == "Relu" && len(nextStep.Inputs) == 1 && nextStep.Inputs[0] == mulStep.Outputs[0] && len(nextStep.Outputs) == 1 && nextStep.Outputs[0] >= 0 {
				reluPos = nextPos
				hasRelu = true
				finalPos = reluPos
				finalOut = nextStep.Outputs[0]
			}
		}

		if p.cpuQuantEpilogueSkip == nil {
			p.cpuQuantEpilogueSkip = make(map[int]bool)
			p.cpuQuantEpilogueRun = make(map[int]*cpuQuantEpilogueInfo)
		}

		info := &cpuQuantEpilogueInfo{
			quantPos: quantPos,
			castPos:  castPos,
			mulPos:   mulPos,
			addPos:   addPos,
			reluPos:  reluPos,
			finalPos: finalPos,
			scaleIdx: scaleIdx,
			biasIdx:  biasIdx,
			hasRelu:  hasRelu,
			finalOut: finalOut,
		}

		p.cpuQuantEpilogueSkip[quantPos] = true
		p.cpuQuantEpilogueSkip[castPos] = true
		if finalPos != mulPos {
			p.cpuQuantEpilogueSkip[mulPos] = true
		}

		if addPos >= 0 && finalPos != addPos {
			p.cpuQuantEpilogueSkip[addPos] = true
		}

		p.cpuQuantEpilogueRun[finalPos] = info

		for _, inIdx := range quantStep.Inputs {
			if inIdx >= 0 {
				p.lifetimes.extendLifetime(inIdx, finalPos)
			}
		}

		p.lifetimes.extendLifetime(scaleIdx, finalPos)
		if biasIdx >= 0 {
			p.lifetimes.extendLifetime(biasIdx, finalPos)
		}
	}

	return nil
}

func (p *executionPlan) staticValueFixedShape(valIdx int) (shape []int64, ok bool) {
	if valIdx < 0 || valIdx >= len(p.values) {
		return nil, false
	}

	val := p.values[valIdx]
	if val.Default != nil {
		return val.Default.Shape(), true
	}

	if val.Producer >= 0 && val.Producer < len(p.steps) {
		prod := p.steps[val.Producer]
		if prod.Operator == "Constant" && prod.Constant != nil {
			return prod.Constant.Shape(), true
		}
	}

	return concreteFixedShape(val.Info)
}

func (p *executionPlan) isStaticQuantEpilogueParamShape(quantStep operators.Step, paramShape []int64) (ok bool) {
	allOnes := true
	for _, dim := range paramShape {
		if dim <= 0 {
			return false
		}

		if dim != 1 {
			allOnes = false
		}
	}

	if allOnes {
		return len(paramShape) <= 4
	}

	wShape, wKnown := p.staticValueFixedShape(quantStep.Inputs[1])
	if quantStep.Operator == "ConvInteger" {
		if !wKnown || (len(wShape) != 3 && len(wShape) != 4) {
			return false
		}

		outC := wShape[0]
		if len(wShape) == 4 {
			if len(paramShape) == 4 && paramShape[0] == 1 && paramShape[1] == outC && paramShape[2] == 1 && paramShape[3] == 1 {
				return true
			}

			return len(paramShape) == 3 && paramShape[0] == outC && paramShape[1] == 1 && paramShape[2] == 1
		}

		if len(paramShape) == 3 && paramShape[0] == 1 && paramShape[1] == outC && paramShape[2] == 1 {
			return true
		}

		return len(paramShape) == 2 && paramShape[0] == outC && paramShape[1] == 1
	}

	if len(paramShape) == 0 {
		return false
	}

	for i := 0; i < len(paramShape)-1; i++ {
		if paramShape[i] != 1 {
			return false
		}
	}

	if wKnown {
		if len(wShape) < 2 {
			return false
		}

		return paramShape[len(paramShape)-1] == wShape[len(wShape)-1]
	}

	return true
}

func (p *executionPlan) preparedWeight(position int) (weight *tensor.PreparedRightTranspose) {
	if position < 0 || position >= len(p.preparedWeights) {
		return nil
	}

	return p.preparedWeights[position]
}

type preparedQuantWeightKey struct {
	operator  string
	weightIdx int
	zpIdx     int
	groups    int64
}

func (p *executionPlan) prepareCPUQuantWeights(ctx context.Context, constants []*graph.Constant) (out []*graph.Constant, err error) {
	var byKey map[preparedQuantWeightKey]*preparedQuantWeight
	for position, step := range p.steps {
		if err = ctx.Err(); err != nil {
			return constants, err
		}

		if step.Operator != "MatMulInteger" && step.Operator != "ConvInteger" {
			continue
		}

		if len(step.Inputs) < 2 || step.Inputs[1] < 0 {
			continue
		}

		if constants == nil {
			if constants, err = preparedCallConstants(ctx, p.values, p.steps); err != nil {
				return nil, err
			}
		}

		weightIdx := step.Inputs[1]
		weightConst := constants[weightIdx]
		if weightConst == nil {
			continue
		}

		wType := weightConst.DataType()
		if wType != Uint8 && wType != Int8 {
			continue
		}

		zpIdx := -1
		var zpConst *graph.Constant
		if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
			zpIdx = step.Inputs[3]
			zpConst = constants[zpIdx]
			if zpConst == nil {
				continue
			}
		}

		var groups int64
		if step.Operator == "ConvInteger" {
			groups = step.CNN.Conv.Groups
		}

		key := preparedQuantWeightKey{
			operator:  step.Operator,
			weightIdx: weightIdx,
			zpIdx:     zpIdx,
			groups:    groups,
		}

		var prepared *preparedQuantWeight
		if byKey != nil {
			prepared = byKey[key]
		}

		if prepared == nil {
			wShape := weightConst.Shape()
			var (
				elems int64
				nDim  int64
				ok    bool
			)

			if step.Operator == "MatMulInteger" {
				elems, nDim, ok = quantMatMulPackedElems(wShape)
				if !ok || !validateMatMulConstantZP(wType, wShape, nDim, zpConst) {
					continue
				}
			} else {
				elems, ok = quantConvPackedElems(step, wShape)
				if !ok || !validateConvConstantZP(wType, wShape, zpConst) {
					continue
				}
			}

			available := p.limits.MaxLoadBytes - p.loadBytes
			if elems > available/2 {
				continue
			}

			u8Vals, i8Vals, readErr := readConstantInt8OrUint8(weightConst)
			if readErr != nil {
				continue
			}

			zpVals, zpErr := readConstantZeroPointsInt16(zpConst)
			if zpErr != nil {
				continue
			}

			if step.Operator == "MatMulInteger" {
				prepared = newPreparedMatMulQuantWeight(wType, wShape, u8Vals, i8Vals, zpVals)
			} else {
				prepared = newPreparedConvQuantWeight(wType, wShape, int(groups), u8Vals, i8Vals, zpVals)
			}

			if byKey == nil {
				byKey = make(map[preparedQuantWeightKey]*preparedQuantWeight)
			}

			byKey[key] = prepared
			packedBytes := elems * 2
			p.loadBytes += packedBytes
			p.callBytes += packedBytes
		}

		if p.preparedQuantWeights == nil {
			p.preparedQuantWeights = make([]*preparedQuantWeight, len(p.steps))
		}

		p.preparedQuantWeights[position] = prepared
	}

	return constants, nil
}

func (p *executionPlan) preparedQuantWeight(position int) (weight *preparedQuantWeight) {
	if position < 0 || position >= len(p.preparedQuantWeights) {
		return nil
	}

	return p.preparedQuantWeights[position]
}

func transposeFloat32Matrix(values []float32, rows, cols int64) (out []float32) {
	out = make([]float32, len(values))
	rCount := int(rows)
	cCount := int(cols)
	for r := range rCount {
		srcRow := values[r*cCount : (r+1)*cCount]
		for c, v := range srcRow {
			out[c*rCount+r] = v
		}
	}

	return out
}

func (p *executionPlan) prepareReshapes(ctx context.Context, constants []*graph.Constant) (err error) {
	if constants == nil {
		return ctx.Err()
	}

	var liveBudget int64 = -1
	for position, call := range p.calls {
		if err = ctx.Err(); err != nil {
			return err
		}

		if call == nil || call.shape == nil {
			continue
		}

		source := constants[p.steps[position].Inputs[0]]
		if source == nil {
			continue
		}

		if liveBudget < 0 {
			liveBudget = p.preparedLiveBudget(ctx)
		}

		liveBudget -= p.prepareReshape(ctx, call, source, liveBudget)
	}
	return ctx.Err()
}

// preparedLiveBudget bounds all value slots and publication copies together,
// even when their actual lifetimes do not overlap. Unknown signatures decline
// optional payload preparation. This preserves previous tight Run limits without
// adding a runtime fallback or discounting physically resident prepared payload.
func (p *executionPlan) preparedLiveBudget(ctx context.Context) (available int64) {
	for _, step := range p.steps {
		// Normalization also reserves optional, unpublished statistics tensors.
		// Their storage is not represented by the named value slots below.
		if ctx.Err() != nil || step.Operator == "LayerNormalization" {
			return 0
		}
	}
	available = p.limits.MaxLiveBytes - p.residentBytes
	if available < p.limits.MaxWorkspaceBytes {
		return 0
	}

	available -= p.limits.MaxWorkspaceBytes
	for _, value := range p.values {
		if ctx.Err() != nil || !value.Info.ShapeKnown || value.Info.DataType == Invalid {
			return 0
		}

		_, bytes, shapeErr := validateShape(nil, value.Info.DataType)
		if shapeErr != nil {
			return 0
		}

		for _, dimension := range value.Info.Dimensions {
			if ctx.Err() != nil || dimension.Kind != graph.FixedDimension || dimension.Value < 0 {
				return 0
			}

			if dimension.Value != 0 && bytes > available/dimension.Value {
				return 0
			}

			bytes *= dimension.Value
		}
		// Binding reserves a supplied/defaulted input before checking its
		// declaration. Cover invalid signatures too, preserving error priority.
		if value.Input {
			bytes = p.limits.MaxTensorBytes
		}

		if bytes > available {
			return 0
		}

		available -= bytes
		if _, output := p.outputNames[value.Name]; output {
			if bytes > available {
				return 0
			}

			available -= bytes
		}
	}
	return available
}

func (p *executionPlan) prepareReshape(ctx context.Context, call *preparedCall, source *graph.Constant, liveBudget int64) (retainedBytes int64) {
	shape := *call.shape
	bytes := shape.bytes
	// Charge the owned shape and the backend's temporary resolved-shape copy
	// as load work, as well as the persistent numerical payload.
	metadata := int64(len(shape.shape)) * 16
	available := p.limits.MaxLoadBytes - p.loadBytes
	if bytes > liveBudget || bytes > p.limits.MaxTensorBytes || shape.workspace > p.limits.MaxWorkspaceBytes || metadata > available || bytes > available-metadata {
		return 0
	}

	shape.inputs = []*tensor.Tensor{source.Borrow()}
	var (
		retained *tensor.Tensor
		err      error
	)

	if retained, err = shape.run(ctx, nil); err != nil {
		return 0
	}

	call.retained = retained
	p.loadBytes += bytes + metadata
	p.residentBytes += bytes
	return bytes
}

func (p *executionPlan) acquire() (err error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.sessions >= p.limits.MaxSessions {
		return fmt.Errorf("%w: live sessions %d", ErrLimit, p.sessions)
	}

	p.sessions++
	p.refs++
	return nil
}

func (p *executionPlan) release() (err error) {
	var (
		metal   *metalPlan
		ifPlans []*ifBranchPlan
	)

	p.mu.Lock()
	p.sessions--
	p.refs--
	if p.refs == 0 {
		metal, p.metal = p.metal, nil
		ifPlans, p.ifPlans = p.ifPlans, nil
	}

	p.mu.Unlock()
	err = errors.Join(err, closeIfPlans(ifPlans))
	if metal != nil {
		err = errors.Join(err, metal.close())
	}

	return err
}

func (p *executionPlan) releaseModel() (err error) {
	var (
		metal   *metalPlan
		ifPlans []*ifBranchPlan
	)

	p.mu.Lock()
	p.refs--
	if p.refs == 0 {
		metal, p.metal = p.metal, nil
		ifPlans, p.ifPlans = p.ifPlans, nil
	}

	p.mu.Unlock()
	err = errors.Join(err, closeIfPlans(ifPlans))
	if metal != nil {
		err = errors.Join(err, metal.close())
	}

	return err
}

func publicInfos(ctx context.Context, infos []graph.ValueInfo) (out []ValueInfo, err error) {
	out = make([]ValueInfo, len(infos))
	for index, info := range infos {
		if err = ctx.Err(); err != nil {
			return nil, err
		}

		out[index] = ValueInfo{Name: info.Name, DataType: info.DataType, ShapeKnown: info.ShapeKnown, Defaulted: info.Defaulted}
		out[index].Dimensions = make([]Dimension, len(info.Dimensions))
		for axis, dimension := range info.Dimensions {
			if err = ctx.Err(); err != nil {
				return nil, err
			}

			out[index].Dimensions[axis] = Dimension{Kind: DimensionKind(dimension.Kind), Value: dimension.Value, Symbol: dimension.Symbol}
		}
	}
	return out, nil
}

// destinationBudget declines retention unless all allocation geometry is static
// and its extra residency fits beside a conservative complete-Run reservation.
func (p *executionPlan) destinationBudget(ctx context.Context) (bytes int64) {
	available := p.preparedLiveBudget(ctx)
	for position, step := range p.steps {
		if ctx.Err() != nil {
			return 0
		}

		if step.Operator == "Identity" || step.Operator == "Constant" {
			continue
		}

		if position >= len(p.calls) || p.calls[position] == nil {
			return 0
		}

		call := p.calls[position]
		var (
			shape    []int64
			dataType = Float32
			size     int64
		)

		switch step.Operator {
		case "Conv", "MaxPool":
			if call.cnn == nil {
				return 0
			}

			shape, size = call.cnn.shape, call.cnn.bytes
		case "Add", "Relu", "MatMul", "Gemm":
			if call.numerical == nil {
				return 0
			}

			shape, size = call.numerical.shape, call.numerical.bytes
		case "Reshape":
			if call.shape == nil {
				return 0
			}

			shape, size, dataType = call.shape.shape, call.shape.bytes, call.shape.dataType
		default:
			return 0
		}
		// Check actual prepared geometry before using declared sizes as a bound.
		info := p.values[step.Outputs[0]].Info
		if !info.ShapeKnown || info.DataType != dataType || len(info.Dimensions) != len(shape) {
			return 0
		}

		for axis, dimension := range info.Dimensions {
			if dimension.Kind != graph.FixedDimension || dimension.Value != shape[axis] {
				return 0
			}
		}
		if call.retained != nil {
			continue
		}

		if size > p.limits.MaxTensorBytes || size > available-bytes {
			return 0
		}

		bytes += size
	}
	if bytes > 0 {
		p.destinationMinimum = p.limits.MaxLiveBytes - available + bytes
	}

	return bytes
}
