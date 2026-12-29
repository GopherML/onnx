package operators

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/capability"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/profile"
	"github.com/GopherML/onnx/internal/runtimeerror"
)

func newCompiler(ctx context.Context, source *graph.Graph, registry *Registry, limits Limits, destination *Plan) (out *compiler, err error) {
	var c compiler
	if ctx == nil || source == nil || registry == nil {
		return nil, wrapError(fmt.Errorf("%w: context, graph or registry required", runtimeerror.ErrInvalidArgument))
	}

	if c.limits, err = limits.normalized(); err != nil {
		return nil, wrapError(err)
	}

	c.ctx = ctx
	c.registry = registry
	c.plan = destination
	c.loadBytes, c.plan.initializerBytes = source.Usage()
	if err = c.reserve(0); err != nil {
		return nil, wrapError(err)
	}

	c.plan.indices = make(map[string]int)
	c.constants = make(map[int]*graph.Constant)
	return &c, nil
}

type outerBinding struct {
	info     graph.ValueInfo
	constant *graph.Constant
}

type compiler struct {
	ctx        context.Context
	limits     Limits
	registry   *Registry
	plan       *Plan
	loadBytes  int64
	constants  map[int]*graph.Constant
	outerScope map[string]outerBinding
}

func (c *compiler) compile(source *graph.Graph) (err error) {
	// Graph accessors (Metadata, Inputs, Outputs, Values, Nodes) clone structural
	// slices while sharing immutable *graph.Constant numerical storage. Reserve
	// the structural snapshot bound rather than re-charging immutable weights 5x.
	if err = c.reserve(source.SnapshotBytes()); err != nil {
		return wrapError(err)
	}

	c.plan.metadata = source.Metadata()
	if !profile.Accepts(c.plan.metadata.IRVersion, "", c.plan.metadata.Opset) {
		return wrapError(fmt.Errorf("%w: graph must be a successful tested-profile build", runtimeerror.ErrInvalidArgument))
	}

	c.plan.inputs = source.Inputs()
	c.plan.outputs = source.Outputs()
	values := source.Values()
	nodes := source.Nodes()
	for _, value := range values {
		if err = c.addValue(value); err != nil {
			diagnostic := wrapError(err)
			diagnostic.Value = value.Name
			return diagnostic
		}
	}

	for _, node := range nodes {
		if err = c.node(node); err != nil {
			return c.nodeError(node, err)
		}
	}

	if err = c.ctx.Err(); err != nil {
		return wrapError(err)
	}

	return nil
}

func (c *compiler) reserve(bytes int64) (err error) {
	if err = c.ctx.Err(); err != nil {
		return fmt.Errorf("reserve compilation payload: %w", err)
	}

	if bytes < 0 || c.loadBytes > c.limits.MaxLoadBytes || bytes > c.limits.MaxLoadBytes-c.loadBytes {
		return fmt.Errorf("%w: compilation snapshot payload", graph.ErrLimit)
	}

	c.loadBytes += bytes
	return nil
}

func (c *compiler) addValue(source graph.Value) (err error) {
	var value Value
	value.Name = source.Name
	value.Producer = source.Producer
	value.Input = source.Input
	value.Outer = source.Outer
	value.Default = source.Default
	value.Declarations = source.Declarations
	value.Info.Name = source.Name
	for _, declaration := range source.Declarations {
		if value.Info, err = c.merge(value.Info, declaration); err != nil {
			return err
		}
	}

	if source.Outer {
		binding, exists := c.outerScope[source.Name]
		if !exists {
			return fmt.Errorf("%w: outer value %q not found in enclosing scope", graph.ErrInvalidModel, source.Name)
		}

		if binding.constant != nil {
			// Pure immutable constants from an enclosing scope are shared
			// directly so subgraphs get full constant folding, weight packing,
			// and GPU pre-upload without per-run capture overhead.
			value.Default = binding.constant
			value.Outer = false
			source.Default = binding.constant
		} else {
			outerInfo := cloneInfo(binding.info)
			outerInfo.Name = source.Name
			if value.Info, err = c.merge(outerInfo, value.Info); err != nil {
				return err
			}
		}
	}

	if source.Default != nil && source.Default.ByteSize() > c.limits.MaxTensorBytes {
		return fmt.Errorf("%w: default tensor bytes %d", graph.ErrLimit, source.Default.ByteSize())
	}

	if source.Default != nil {
		var info graph.ValueInfo
		if info, err = c.constantInfo(source.Name, source.Default); err != nil {
			return err
		}

		if err = c.checkInfo(info); err != nil {
			return err
		}

		if !source.Input {
			if value.Info, err = c.merge(info, value.Info); err != nil {
				return err
			}
		}
	}

	value.Deferred = !concrete(value.Info)
	if err = c.checkInfo(value.Info); err != nil {
		return err
	}

	c.plan.indices[value.Name] = len(c.plan.values)
	c.plan.values = append(c.plan.values, value)
	if source.Default != nil && !source.Input {
		c.constants[len(c.plan.values)-1] = source.Default
	}

	return nil
}

func (c *compiler) node(node graph.Node) (err error) {
	if err = c.ctx.Err(); err != nil {
		return err
	}

	var record capability.Record
	if record, err = c.registry.Resolve(node.Domain, node.Operator, c.plan.metadata.Opset); err != nil {
		return err
	}

	if record.Status != "implemented" {
		return fmt.Errorf("%w: %s-%d is planned for %s", graph.ErrUnsupported, node.Operator, record.SchemaVersion, record.Task)
	}

	if err = validateNode(node, record); err != nil {
		return err
	}

	var step Step
	step.Index, step.Name = node.Index, node.Name
	step.Domain, step.Operator = node.Domain, node.Operator
	step.Opset, step.SchemaVersion = c.plan.metadata.Opset, record.SchemaVersion
	step.DocString, step.Metadata = node.DocString, node.Metadata
	for slot, name := range node.Inputs {
		index := c.plan.indices[name]
		if name == "" {
			index = -1
		} else if !acceptsInputType(node.Operator, record.SchemaVersion, slot, record.DataTypes, c.plan.values[index].Info.DataType) {
			return fmt.Errorf("%w: input value %q type %v", graph.ErrUnsupported, name, c.plan.values[index].Info.DataType)
		}

		step.Inputs = append(step.Inputs, index)
	}
	for _, name := range node.Outputs {
		index := c.plan.indices[name]
		if name == "" {
			index = -1
		}

		step.Outputs = append(step.Outputs, index)
	}

	var inferredOutputs []graph.ValueInfo
	if inferredOutputs, step.Constant, err = c.infer(node, &step); err != nil {
		return err
	}

	if node.Operator == "If" || node.Operator == "TopK" {
		for _, outInfo := range inferredOutputs {
			if !acceptsOutputType(node.Operator, record.DataTypes, outInfo.DataType) {
				return fmt.Errorf("%w: output type %v", graph.ErrUnsupported, outInfo.DataType)
			}
		}
	} else if !acceptsOutputType(node.Operator, record.DataTypes, inferredOutputs[0].DataType) {
		return fmt.Errorf("%w: output type %v", graph.ErrUnsupported, inferredOutputs[0].DataType)
	}

	for slot, index := range step.Outputs {
		if index < 0 {
			continue
		}

		outputInfo := inferredOutputs[slot]
		value := &c.plan.values[index]
		outputInfo.Name = value.Name
		if value.Info, err = c.merge(outputInfo, value.Info); err != nil {
			return fmt.Errorf("output value %q: %w", value.Name, err)
		}

		value.Deferred = !concrete(value.Info)
		if err = c.checkInfo(value.Info); err != nil {
			return fmt.Errorf("output value %q: %w", value.Name, err)
		}
	}
	if step.Constant != nil {
		c.constants[step.Outputs[0]] = step.Constant
	} else if step.Operator == "Identity" {
		c.constants[step.Outputs[0]] = c.constants[step.Inputs[0]]
	}

	c.plan.steps = append(c.plan.steps, step)
	return nil
}

func (c *compiler) infer(node graph.Node, step *Step) (outputs []graph.ValueInfo, constant *graph.Constant, err error) {
	if (len(step.Outputs) != 1 && node.Operator != "MaxPool" && node.Operator != "LayerNormalization" && node.Operator != "Split" && node.Operator != "DynamicQuantizeLinear" && node.Operator != "If" && node.Operator != "TopK") || step.Outputs[0] < 0 {
		return nil, nil, fmt.Errorf("%w: planner requires one named output", graph.ErrUnsupported)
	}

	var info graph.ValueInfo
	if node.Operator == "Identity" {
		if len(step.Inputs) != 1 || step.Inputs[0] < 0 || len(node.Attributes) != 0 {
			return nil, nil, fmt.Errorf("%w: Identity requires one input and no attributes", graph.ErrUnsupported)
		}

		input := c.plan.values[step.Inputs[0]].Info
		info.DataType, info.ShapeKnown, info.Dimensions = input.DataType, input.ShapeKnown, input.Dimensions
		return []graph.ValueInfo{info}, nil, nil
	}

	if node.Operator != "Constant" {
		if err = c.reserve(fixedStepBytes); err != nil {
			return nil, nil, err
		}

		for _, index := range step.Inputs {
			if index < 0 {
				continue
			}

			for range c.plan.values[index].Info.Dimensions {
				if err = c.reserve(64); err != nil {
					return nil, nil, err
				}
			}
		}

		inputs := make([]graph.ValueInfo, len(step.Inputs))
		for slot, index := range step.Inputs {
			if index >= 0 {
				inputs[slot] = c.plan.values[index].Info
			}
		}

		switch {
		case node.Operator == "If":
			return c.planIf(node, step, inputs)
		case node.Operator == "LayerNormalization":
			if info, err = inferNormalization(node, step, inputs); err != nil {
				return nil, nil, err
			}

			outputs = make([]graph.ValueInfo, len(step.Outputs))
			outputs[0] = info
			for slot := 1; slot < len(step.Outputs); slot++ {
				if step.Outputs[slot] < 0 {
					continue
				}

				if err = c.reserve(int64(len(info.Dimensions)) * 64); err != nil {
					return nil, nil, err
				}

				outputs[slot] = normalizationStatistics(info, step.Axis)
			}

			return outputs, nil, nil
		case node.Operator == "Split":
			outputs, err = c.inferSplit(node, step, inputs)
			return outputs, nil, err
		case node.Operator == "ReduceMean" || node.Operator == "ReduceSum" || node.Operator == "ReduceMax" || node.Operator == "ReduceMin":
			info, err = c.inferReduce(node, step, inputs)
		case node.Operator == "Range":
			info, err = c.inferRange(step, inputs)
		case node.Operator == "Resize":
			info, err = c.inferResize(node, step, inputs)
		case node.Operator == "QuantizeLinear" || node.Operator == "DequantizeLinear":
			info, err = inferQDQ(node, step, inputs)
		case node.Operator == "DynamicQuantizeLinear":
			outputs, err = inferDynamicQuantizeLinear(inputs)
			return outputs, nil, err
		case node.Operator == "MatMulInteger":
			info, err = inferMatMulInteger(step, inputs)
		case node.Operator == "ConvInteger":
			info, err = inferConvInteger(node, step, inputs)
		case node.Operator == "ArgMax":
			info, err = inferArgMax(node, step, inputs)
		case node.Operator == "TopK":
			var (
				kValues []int64
				kKnown  bool
			)
			if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
				if constantInput := c.constants[step.Inputs[1]]; constantInput != nil && constantInput.DataType() == tensor.Int64 {
					if kValues, err = constantInput.Int64Values(); err != nil {
						return nil, nil, err
					}

					kKnown = true
				}
			}

			outputs, err = inferTopK(node, step, inputs, kValues, kKnown)
			return outputs, nil, err
		case node.Operator == "GatherElements":
			info, err = inferGatherElements(node, step, inputs)
		case node.Operator == "GridSample":
			info, err = inferGridSample(node, step, inputs)
		case node.Operator == "Einsum":
			info, err = inferEinsum(node, step, inputs)
		case node.Operator == "ConvTranspose":
			info, err = inferConvTranspose(node, step, inputs, c.limits.MaxDimension)
		case IsCNNOperator(node.Operator):
			info, err = inferCNN(node, step, inputs)
		case IsShapeOperator(node.Operator):
			info, err = c.inferShape(node, step, inputs)
		default:
			info, err = inferNumerical(node, step, inputs)
		}

		if err != nil {
			return nil, nil, err
		}

		return []graph.ValueInfo{info}, nil, nil
	}

	if len(step.Inputs) != 0 || len(node.Attributes) != 1 || node.Attributes[0].Tensor == nil {
		return nil, nil, fmt.Errorf("%w: Constant requires exactly one supported dense tensor/scalar/list attribute", graph.ErrInvalidModel)
	}

	constant = node.Attributes[0].Tensor
	info, err = c.constantInfo(node.Outputs[0], constant)
	if err != nil {
		return nil, nil, err
	}

	return []graph.ValueInfo{info}, constant, nil
}

func (c *compiler) inferShape(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if node.Operator == "Slice" {
		return c.inferSlice(node, step, inputs)
	}

	if node.Operator == "ConstantOfShape" {
		return c.inferConstantOfShape(node, step, inputs)
	}

	if node.Operator == "Pad" {
		return c.inferPad(node, step, inputs)
	}

	for _, attribute := range node.Attributes {
		if attribute.Name == "perm" {
			if len(attribute.Ints) > c.limits.MaxRank {
				return info, fmt.Errorf("%w: permutation rank", graph.ErrLimit)
			}

			if err = c.reserve(int64(len(attribute.Ints)) * 8); err != nil {
				return info, err
			}
		}

		if attribute.Name == "axes" {
			count := int64(len(attribute.Ints))
			if count > c.limits.MaxLoadBytes/128 {
				return info, fmt.Errorf("%w: shape metadata payload", graph.ErrLimit)
			}

			if err = c.reserve(count * 128); err != nil {
				return info, err
			}

			if count > int64(c.limits.MaxRank) || node.Operator == "Unsqueeze" && inputs[0].ShapeKnown && count > int64(c.limits.MaxRank-len(inputs[0].Dimensions)) {
				return info, fmt.Errorf("%w: shape or axes length exceeds rank limit", graph.ErrLimit)
			}

			if node.Operator == "Squeeze" && inputs[0].ShapeKnown && count > int64(len(inputs[0].Dimensions)) {
				return info, fmt.Errorf("%w: Squeeze axes exceed input rank", graph.ErrInvalidModel)
			}
		}
	}
	if len(inputs) > 1 && step.Inputs[1] >= 0 && node.Operator != "Gather" && node.Operator != "Concat" && node.Operator != "Trilu" && inputs[1].ShapeKnown && len(inputs[1].Dimensions) == 1 && inputs[1].Dimensions[0].Kind == graph.FixedDimension {
		count := inputs[1].Dimensions[0].Value
		// Shape/axis vector lengths can exceed the data rank. Account
		// for output dimension records and local metadata copies too.
		if count > c.limits.MaxLoadBytes/128 {
			return info, fmt.Errorf("%w: shape metadata payload", graph.ErrLimit)
		}

		if err = c.reserve(count * 128); err != nil {
			return info, err
		}

		if count > int64(c.limits.MaxRank) || node.Operator == "Unsqueeze" && inputs[0].ShapeKnown && count > int64(c.limits.MaxRank-len(inputs[0].Dimensions)) {
			return info, fmt.Errorf("%w: shape or axes length exceeds rank limit", graph.ErrLimit)
		}

		if node.Operator == "Squeeze" && inputs[0].ShapeKnown && count > int64(len(inputs[0].Dimensions)) {
			return info, fmt.Errorf("%w: Squeeze axes exceed input rank", graph.ErrInvalidModel)
		}
	}

	var (
		values []int64
		known  bool
	)

	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 && node.Operator != "Concat" && node.Operator != "Trilu" {
		constantInput := c.constants[step.Inputs[1]]
		if constantInput != nil && constantInput.DataType() == tensor.Int64 {
			if node.Operator == "Expand" && constantInput.Rank() != 1 {
				return info, fmt.Errorf("%w: Expand shape input must have rank one", graph.ErrInvalidModel)
			}

			if err = c.reserve(constantInput.ByteSize()); err != nil {
				return info, err
			}

			if values, err = constantInput.Int64Values(); err != nil {
				return info, err
			}

			known = true
		}
	}

	planner := newShapePlanner(c.ctx, step, inputs, values, known)
	return planner.infer(node)
}

func (c *compiler) inferPad(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	planner := newShapePlanner(c.ctx, step, inputs, nil, false)
	hasAxes := len(step.Inputs) > 3 && step.Inputs[3] >= 0

	if inputs[1].ShapeKnown && len(inputs[1].Dimensions) == 1 && inputs[1].Dimensions[0].Kind == graph.FixedDimension {
		count := inputs[1].Dimensions[0].Value
		if count > c.limits.MaxLoadBytes/128 {
			return info, fmt.Errorf("%w: Pad pads metadata payload", graph.ErrLimit)
		}

		if err = c.reserve(count * 128); err != nil {
			return info, err
		}

		if count%2 != 0 {
			return info, fmt.Errorf("%w: Pad pads length %d must be even", graph.ErrInvalidModel, count)
		}

		if !hasAxes && inputs[0].ShapeKnown && count != 2*int64(len(inputs[0].Dimensions)) {
			return info, fmt.Errorf("%w: Pad pads length %d differs from 2*rank %d", graph.ErrInvalidModel, count, 2*len(inputs[0].Dimensions))
		}

		if count/2 > int64(c.limits.MaxRank) {
			if inputs[0].ShapeKnown && count/2 > int64(len(inputs[0].Dimensions)) {
				return info, fmt.Errorf("%w: Pad axis count %d exceeds data rank %d", graph.ErrInvalidModel, count/2, len(inputs[0].Dimensions))
			}

			return info, fmt.Errorf("%w: Pad pads length exceeds rank limit", graph.ErrLimit)
		}
	}

	if constantPads := c.constants[step.Inputs[1]]; constantPads != nil && constantPads.DataType() == tensor.Int64 {
		if constantPads.Rank() != 1 {
			return info, fmt.Errorf("%w: Pad pads input must have rank one", graph.ErrInvalidModel)
		}

		if constantPads.Len()%2 != 0 {
			return info, fmt.Errorf("%w: Pad pads length %d must be even", graph.ErrInvalidModel, constantPads.Len())
		}

		if err = c.reserve(constantPads.ByteSize()); err != nil {
			return info, err
		}

		var padVals []int64
		if padVals, err = constantPads.Int64Values(); err != nil {
			return info, err
		}

		planner.padPads = sliceControl{values: padVals, known: true}
	}

	if hasAxes {
		if inputs[3].ShapeKnown && len(inputs[3].Dimensions) == 1 && inputs[3].Dimensions[0].Kind == graph.FixedDimension {
			count := inputs[3].Dimensions[0].Value
			if count > c.limits.MaxLoadBytes/128 {
				return info, fmt.Errorf("%w: Pad axes metadata payload", graph.ErrLimit)
			}

			if err = c.reserve(count * 128); err != nil {
				return info, err
			}

			if count > int64(c.limits.MaxRank) {
				if inputs[0].ShapeKnown && count > int64(len(inputs[0].Dimensions)) {
					return info, fmt.Errorf("%w: Pad axes count %d exceeds data rank %d", graph.ErrInvalidModel, count, len(inputs[0].Dimensions))
				}

				return info, fmt.Errorf("%w: Pad axes length exceeds rank limit", graph.ErrLimit)
			}
		}

		if constantAxes := c.constants[step.Inputs[3]]; constantAxes != nil && constantAxes.DataType() == tensor.Int64 {
			if constantAxes.Rank() != 1 {
				return info, fmt.Errorf("%w: Pad axes input must have rank one", graph.ErrInvalidModel)
			}

			if err = c.reserve(constantAxes.ByteSize()); err != nil {
				return info, err
			}

			var axisVals []int64
			if axisVals, err = constantAxes.Int64Values(); err != nil {
				return info, err
			}

			planner.padAxes = sliceControl{values: axisVals, known: true}
		}
	}

	return planner.infer(node)
}

func (c *compiler) inferConstantOfShape(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if inputs[0].ShapeKnown && len(inputs[0].Dimensions) == 1 && inputs[0].Dimensions[0].Kind == graph.FixedDimension {
		count := inputs[0].Dimensions[0].Value
		if count > c.limits.MaxLoadBytes/128 {
			return info, fmt.Errorf("%w: ConstantOfShape metadata payload", graph.ErrLimit)
		}

		if count < 0 {
			return info, fmt.Errorf("%w: ConstantOfShape shape length %d must be nonnegative", graph.ErrInvalidModel, count)
		}

		if err = c.reserve(count * 128); err != nil {
			return info, err
		}

		if count > int64(c.limits.MaxRank) {
			return info, fmt.Errorf("%w: ConstantOfShape output rank %d exceeds limit %d", graph.ErrLimit, count, c.limits.MaxRank)
		}
	}

	var (
		values []int64
		known  bool
	)

	constantInput := c.constants[step.Inputs[0]]
	if constantInput != nil && constantInput.DataType() == tensor.Int64 {
		if constantInput.Rank() != 1 {
			return info, fmt.Errorf("%w: ConstantOfShape input must have rank one", graph.ErrInvalidModel)
		}

		if constantInput.Len() > int64(c.limits.MaxRank) {
			return info, fmt.Errorf("%w: ConstantOfShape output rank %d exceeds limit %d", graph.ErrLimit, constantInput.Len(), c.limits.MaxRank)
		}

		if err = c.reserve(constantInput.ByteSize()); err != nil {
			return info, err
		}

		if values, err = constantInput.Int64Values(); err != nil {
			return info, err
		}

		known = true
	}

	planner := newShapePlanner(c.ctx, step, inputs, values, known)
	return planner.infer(node)
}

func (c *compiler) inferSlice(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	planner := newShapePlanner(c.ctx, step, inputs, nil, false)
	for slot := 1; slot < len(step.Inputs); slot++ {
		if step.Inputs[slot] < 0 {
			continue
		}

		if inputs[slot].ShapeKnown && len(inputs[slot].Dimensions) == 1 && inputs[slot].Dimensions[0].Kind == graph.FixedDimension {
			count := inputs[slot].Dimensions[0].Value
			if count > c.limits.MaxLoadBytes/128 {
				return info, fmt.Errorf("%w: Slice metadata payload", graph.ErrLimit)
			}

			if err = c.reserve(count * 128); err != nil {
				return info, err
			}

			if count > int64(c.limits.MaxRank) {
				if inputs[0].ShapeKnown && count > int64(len(inputs[0].Dimensions)) {
					return info, fmt.Errorf("%w: Slice slice count %d exceeds data rank %d", graph.ErrInvalidModel, count, len(inputs[0].Dimensions))
				}

				return info, fmt.Errorf("%w: Slice control input length exceeds rank limit", graph.ErrLimit)
			}
		}

		constantInput := c.constants[step.Inputs[slot]]
		if constantInput != nil && constantInput.DataType() == tensor.Int64 {
			if constantInput.Rank() != 1 {
				return info, fmt.Errorf("%w: Slice input %d must have rank one", graph.ErrInvalidModel, slot)
			}

			if err = c.reserve(constantInput.ByteSize()); err != nil {
				return info, err
			}

			var ctrlValues []int64
			if ctrlValues, err = constantInput.Int64Values(); err != nil {
				return info, err
			}

			planner.sliceInputs[slot-1] = sliceControl{values: ctrlValues, known: true}
		}
	}

	return planner.infer(node)
}

func (c *compiler) inferSplit(node graph.Node, step *Step, inputs []graph.ValueInfo) (outputs []graph.ValueInfo, err error) {
	numOutputs := int64(len(step.Outputs))
	if numOutputs > c.limits.MaxLoadBytes/64 {
		return nil, fmt.Errorf("%w: Split output metadata payload", graph.ErrLimit)
	}

	if err = c.reserve(numOutputs * 64); err != nil {
		return nil, err
	}

	if inputs[0].ShapeKnown {
		if int64(len(inputs[0].Dimensions)) > c.limits.MaxLoadBytes/(numOutputs*16+1) {
			return nil, fmt.Errorf("%w: Split output dimensions payload", graph.ErrLimit)
		}

		if err = c.reserve(int64(len(inputs[0].Dimensions)) * numOutputs * 16); err != nil {
			return nil, err
		}
	}

	var (
		splitValues []int64
		splitKnown  bool
	)

	for _, attribute := range node.Attributes {
		if attribute.Name == "split" {
			count := int64(len(attribute.Ints))
			if count != numOutputs {
				return nil, fmt.Errorf("%w: Split split length %d differs from outputs %d", graph.ErrInvalidModel, count, numOutputs)
			}

			if err = c.reserve(count * 8); err != nil {
				return nil, err
			}
		}
	}

	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		if inputs[1].ShapeKnown && len(inputs[1].Dimensions) == 1 && inputs[1].Dimensions[0].Kind == graph.FixedDimension {
			count := inputs[1].Dimensions[0].Value
			if count != numOutputs {
				return nil, fmt.Errorf("%w: Split split length %d differs from outputs %d", graph.ErrInvalidModel, count, numOutputs)
			}

			if err = c.reserve(count * 8); err != nil {
				return nil, err
			}
		}

		constantInput := c.constants[step.Inputs[1]]
		if constantInput != nil && constantInput.DataType() == tensor.Int64 {
			if constantInput.Rank() != 1 {
				return nil, fmt.Errorf("%w: Split split input must have rank one", graph.ErrInvalidModel)
			}

			if constantInput.Len() != numOutputs {
				return nil, fmt.Errorf("%w: Split split length %d differs from outputs %d", graph.ErrInvalidModel, constantInput.Len(), numOutputs)
			}

			if err = c.reserve(constantInput.ByteSize()); err != nil {
				return nil, err
			}

			if splitValues, err = constantInput.Int64Values(); err != nil {
				return nil, err
			}

			splitKnown = true
		}
	}

	return inferSplit(node, step, inputs, splitValues, splitKnown)
}

func (c *compiler) inferReduce(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	for _, attribute := range node.Attributes {
		if attribute.Name == "axes" {
			if len(attribute.Ints) > c.limits.MaxRank {
				return info, fmt.Errorf("%w: %s axes length exceeds rank limit", graph.ErrLimit, node.Operator)
			}

			if err = c.reserve(int64(len(attribute.Ints)) * 8); err != nil {
				return info, err
			}
		}
	}

	var (
		axesValues []int64
		axesKnown  bool
	)

	if IsAxesInputReduce(node.Operator, step.SchemaVersion) && len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		if inputs[1].ShapeKnown && len(inputs[1].Dimensions) == 1 && inputs[1].Dimensions[0].Kind == graph.FixedDimension {
			count := inputs[1].Dimensions[0].Value
			if count > int64(c.limits.MaxRank) {
				return info, fmt.Errorf("%w: %s axes length exceeds rank limit", graph.ErrLimit, node.Operator)
			}

			if err = c.reserve(count * 8); err != nil {
				return info, err
			}
		}

		constantInput := c.constants[step.Inputs[1]]
		if constantInput != nil && constantInput.DataType() == tensor.Int64 {
			if constantInput.Rank() != 1 {
				return info, fmt.Errorf("%w: %s axes input must be rank 1", graph.ErrInvalidModel, node.Operator)
			}

			if err = c.reserve(constantInput.ByteSize()); err != nil {
				return info, err
			}

			if axesValues, err = constantInput.Int64Values(); err != nil {
				return info, err
			}

			axesKnown = true
		}
	}

	return inferReduce(node, step, inputs, axesValues, axesKnown)
}

func (c *compiler) inferRange(step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	var resolved tensor.DataType
	for slot, input := range inputs {
		if input.DataType != tensor.Invalid {
			if resolved == tensor.Invalid {
				resolved = input.DataType
			} else if input.DataType != resolved {
				return info, fmt.Errorf("%w: Range input types differ (%v vs %v)", graph.ErrInvalidModel, resolved, input.DataType)
			}
		}

		if input.ShapeKnown && len(input.Dimensions) != 0 {
			return info, fmt.Errorf("%w: Range input %d must be rank-0 scalar", graph.ErrInvalidModel, slot)
		}
	}

	info.DataType = resolved
	info.ShapeKnown = true
	info.Dimensions = []graph.Dimension{{}}

	c0, c1, c2 := c.constants[step.Inputs[0]], c.constants[step.Inputs[1]], c.constants[step.Inputs[2]]
	if c0 == nil || c1 == nil || c2 == nil {
		return info, nil
	}

	if c0.Rank() != 0 || c1.Rank() != 0 || c2.Rank() != 0 {
		return info, fmt.Errorf("%w: Range inputs must be rank-0 scalars", graph.ErrInvalidModel)
	}

	if c0.DataType() != c1.DataType() || c0.DataType() != c2.DataType() {
		return info, fmt.Errorf("%w: Range input types differ", graph.ErrInvalidModel)
	}

	var count int64
	if c0.DataType() == tensor.Float32 {
		var (
			start []float32
			limit []float32
			delta []float32
		)

		if start, err = c0.Float32Values(); err != nil {
			return info, err
		}

		if limit, err = c1.Float32Values(); err != nil {
			return info, err
		}

		if delta, err = c2.Float32Values(); err != nil {
			return info, err
		}

		if count, err = ResolveRangeFloat32(start[0], limit[0], delta[0], c.limits.MaxDimension); err != nil {
			return info, err
		}
	} else {
		var (
			start []int64
			limit []int64
			delta []int64
		)

		if start, err = c0.Int64Values(); err != nil {
			return info, err
		}

		if limit, err = c1.Int64Values(); err != nil {
			return info, err
		}

		if delta, err = c2.Int64Values(); err != nil {
			return info, err
		}

		if count, err = ResolveRangeInt64(start[0], limit[0], delta[0], c.limits.MaxDimension); err != nil {
			return info, err
		}
	}

	info.Dimensions[0] = fixed(count)
	return info, nil
}

func (c *compiler) inferResize(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	for _, attribute := range node.Attributes {
		if attribute.Name == "axes" {
			if len(attribute.Ints) > c.limits.MaxRank {
				return info, fmt.Errorf("%w: Resize axes length exceeds rank limit", graph.ErrLimit)
			}

			if err = c.reserve(int64(len(attribute.Ints)) * 8); err != nil {
				return info, err
			}
		}
	}

	var ctrl resizeControlInfo
	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		ctrl.roiProvided = true
		roiInfo := inputs[1]
		if roiInfo.DataType != tensor.Invalid && roiInfo.DataType != tensor.Float32 {
			return info, fmt.Errorf("%w: Resize roi input must be float32", graph.ErrInvalidModel)
		}

		if roiInfo.ShapeKnown {
			if len(roiInfo.Dimensions) != 1 {
				return info, fmt.Errorf("%w: Resize roi input must have rank 1", graph.ErrInvalidModel)
			}

			if roiInfo.Dimensions[0].Kind == graph.FixedDimension {
				ctrl.roiNonEmptyKnown = true
				ctrl.roiLen = roiInfo.Dimensions[0].Value
			}
		}

		if constROI := c.constants[step.Inputs[1]]; constROI != nil {
			if constROI.Rank() != 1 {
				return info, fmt.Errorf("%w: Resize roi input must have rank 1", graph.ErrInvalidModel)
			}

			if constROI.DataType() != tensor.Float32 {
				return info, fmt.Errorf("%w: Resize roi input must be float32", graph.ErrInvalidModel)
			}

			ctrl.roiNonEmptyKnown = true
			ctrl.roiLen = constROI.Len()
		}
	}

	if len(step.Inputs) > 2 && step.Inputs[2] >= 0 {
		ctrl.scalesProvided = true
		scalesInfo := inputs[2]
		if scalesInfo.DataType != tensor.Invalid && scalesInfo.DataType != tensor.Float32 {
			return info, fmt.Errorf("%w: Resize scales input must be float32", graph.ErrInvalidModel)
		}

		if scalesInfo.ShapeKnown {
			if len(scalesInfo.Dimensions) != 1 {
				return info, fmt.Errorf("%w: Resize scales input must have rank 1", graph.ErrInvalidModel)
			}

			if scalesInfo.Dimensions[0].Kind == graph.FixedDimension {
				count := scalesInfo.Dimensions[0].Value
				if count > int64(c.limits.MaxRank) {
					return info, fmt.Errorf("%w: Resize scales length %d exceeds rank limit %d", graph.ErrLimit, count, c.limits.MaxRank)
				}

				if err = c.reserve(count * 8); err != nil {
					return info, err
				}

				ctrl.scalesLenKnown = true
				ctrl.scalesLen = count
			}
		}

		if constScales := c.constants[step.Inputs[2]]; constScales != nil {
			if constScales.Rank() != 1 {
				return info, fmt.Errorf("%w: Resize scales input must have rank 1", graph.ErrInvalidModel)
			}

			if constScales.DataType() != tensor.Float32 {
				return info, fmt.Errorf("%w: Resize scales input must be float32", graph.ErrInvalidModel)
			}

			if constScales.Len() > int64(c.limits.MaxRank) {
				return info, fmt.Errorf("%w: Resize scales length %d exceeds rank limit %d", graph.ErrLimit, constScales.Len(), c.limits.MaxRank)
			}

			if err = c.reserve(constScales.ByteSize()); err != nil {
				return info, err
			}

			if ctrl.scalesVals, err = constScales.Float32Values(); err != nil {
				return info, err
			}

			ctrl.scalesLenKnown = true
			ctrl.scalesLen = int64(len(ctrl.scalesVals))
			ctrl.scalesKnown = true
		}
	}

	if len(step.Inputs) > 3 && step.Inputs[3] >= 0 {
		ctrl.sizesProvided = true
		sizesInfo := inputs[3]
		if sizesInfo.DataType != tensor.Invalid && sizesInfo.DataType != tensor.Int64 {
			return info, fmt.Errorf("%w: Resize sizes input must be int64", graph.ErrInvalidModel)
		}

		if sizesInfo.ShapeKnown {
			if len(sizesInfo.Dimensions) != 1 {
				return info, fmt.Errorf("%w: Resize sizes input must have rank 1", graph.ErrInvalidModel)
			}

			if sizesInfo.Dimensions[0].Kind == graph.FixedDimension {
				count := sizesInfo.Dimensions[0].Value
				if count > int64(c.limits.MaxRank) {
					return info, fmt.Errorf("%w: Resize sizes length %d exceeds rank limit %d", graph.ErrLimit, count, c.limits.MaxRank)
				}

				if err = c.reserve(count * 8); err != nil {
					return info, err
				}

				ctrl.sizesLenKnown = true
				ctrl.sizesLen = count
			}
		}

		if constSizes := c.constants[step.Inputs[3]]; constSizes != nil {
			if constSizes.Rank() != 1 {
				return info, fmt.Errorf("%w: Resize sizes input must have rank 1", graph.ErrInvalidModel)
			}

			if constSizes.DataType() != tensor.Int64 {
				return info, fmt.Errorf("%w: Resize sizes input must be int64", graph.ErrInvalidModel)
			}

			if constSizes.Len() > int64(c.limits.MaxRank) {
				return info, fmt.Errorf("%w: Resize sizes length %d exceeds rank limit %d", graph.ErrLimit, constSizes.Len(), c.limits.MaxRank)
			}

			if err = c.reserve(constSizes.ByteSize()); err != nil {
				return info, err
			}

			if ctrl.sizesVals, err = constSizes.Int64Values(); err != nil {
				return info, err
			}

			ctrl.sizesLenKnown = true
			ctrl.sizesLen = int64(len(ctrl.sizesVals))
			ctrl.sizesKnown = true
		}
	}

	return inferResize(node, step, inputs, ctrl, c.limits.MaxDimension)
}

func (c *compiler) constantInfo(name string, constant *graph.Constant) (info graph.ValueInfo, err error) {
	// Reserve copied sizes and dimension records before requesting Shape.
	if err = c.reserve(int64(constant.Rank()) * 16); err != nil {
		return info, err
	}

	shape := constant.Shape()
	info.Name, info.DataType, info.ShapeKnown = name, constant.DataType(), true
	info.Dimensions = make([]graph.Dimension, len(shape))
	for axis, size := range shape {
		info.Dimensions[axis] = graph.Dimension{Kind: graph.FixedDimension, Value: size}
	}
	return info, nil
}

func (c *compiler) merge(inferred, declared graph.ValueInfo) (info graph.ValueInfo, err error) {
	info = inferred
	if info.Name == "" {
		info.Name = declared.Name
	}

	if info.DataType == tensor.Invalid {
		info.DataType = declared.DataType
	} else if declared.DataType != tensor.Invalid && info.DataType != declared.DataType {
		return info, fmt.Errorf("%w: inferred type %v contradicts declared %v", graph.ErrInvalidModel, info.DataType, declared.DataType)
	}

	if !declared.ShapeKnown {
		return info, nil
	}

	if !info.ShapeKnown {
		info.ShapeKnown, info.Dimensions = true, declared.Dimensions
		return info, nil
	}

	if len(info.Dimensions) != len(declared.Dimensions) {
		return info, fmt.Errorf("%w: inferred rank %d contradicts declared %d", graph.ErrInvalidModel, len(info.Dimensions), len(declared.Dimensions))
	}

	if err = c.reserve(int64(len(info.Dimensions)) * 8); err != nil {
		return info, err
	}

	info.Dimensions = slices.Clone(info.Dimensions)
	for axis, dimension := range declared.Dimensions {
		current := info.Dimensions[axis]
		if current.Kind == graph.FixedDimension && dimension.Kind == graph.FixedDimension && current.Value != dimension.Value {
			return info, fmt.Errorf("%w: inferred axis %d size %d contradicts declared %d", graph.ErrInvalidModel, axis, current.Value, dimension.Value)
		}

		if dimension.Kind == graph.FixedDimension || current.Kind == graph.UnknownDimension {
			info.Dimensions[axis] = dimension
		}
	}
	return info, nil
}

func (c *compiler) nodeError(node graph.Node, cause error) (err error) {
	diagnostic := wrapError(cause)
	diagnostic.NodeIndex, diagnostic.NodeName = node.Index, node.Name
	diagnostic.Domain, diagnostic.Operator, diagnostic.Opset = node.Domain, node.Operator, c.plan.metadata.Opset
	for _, name := range node.Inputs {
		var shape []int64
		if index, exists := c.plan.indices[name]; exists {
			info := c.plan.values[index].Info
			// Error reporting must also respect the quota. Missing diagnostic
			// shapes never replace or discard the original failure cause.
			if concrete(info) && c.reserve(int64(len(info.Dimensions))*8) == nil {
				shape = make([]int64, len(info.Dimensions))
				for axis, dimension := range info.Dimensions {
					shape[axis] = dimension.Value
				}
			}
		}

		diagnostic.Shapes = append(diagnostic.Shapes, shape)
	}
	return diagnostic
}

func (c *compiler) checkInfo(info graph.ValueInfo) (err error) {
	if !info.ShapeKnown {
		return nil
	}

	if len(info.Dimensions) > c.limits.MaxRank {
		return fmt.Errorf("%w: planned rank %d", graph.ErrLimit, len(info.Dimensions))
	}

	for axis, dimension := range info.Dimensions {
		if dimension.Kind == graph.FixedDimension && dimension.Value > c.limits.MaxDimension {
			return fmt.Errorf("%w: planned axis %d size %d", graph.ErrLimit, axis, dimension.Value)
		}
	}

	if !concrete(info) || info.DataType == tensor.Invalid {
		return nil
	}

	if err = c.reserve(int64(len(info.Dimensions)) * 8); err != nil {
		return err
	}

	shape := make([]int64, len(info.Dimensions))
	for axis, dimension := range info.Dimensions {
		shape[axis] = dimension.Value
	}

	var bytes int64
	if _, bytes, err = ValidateShape(shape, info.DataType); err != nil {
		return fmt.Errorf("%w: planned shape: %w", graph.ErrLimit, err)
	}

	if bytes > c.limits.MaxTensorBytes {
		return fmt.Errorf("%w: planned tensor bytes %d", graph.ErrLimit, bytes)
	}

	return nil
}

func concrete(info graph.ValueInfo) (known bool) {
	if !info.ShapeKnown {
		return false
	}

	for _, dimension := range info.Dimensions {
		if dimension.Kind != graph.FixedDimension {
			return false
		}
	}
	return true
}

func acceptsInputType(operator string, schemaVersion int64, slot int, names []string, dataType tensor.DataType) (accepted bool) {
	if IsAxesInputReduce(operator, schemaVersion) && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "Trilu" && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "Slice" && slot > 0 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "Split" && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "ConstantOfShape" && slot == 0 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "Pad" && (slot == 1 || slot == 3) {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "Expand" && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "Tile" && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "TopK" && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "GatherElements" && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64 || dataType == Int32
	}

	if (operator == "Reshape" || operator == "Squeeze" || operator == "Unsqueeze" || operator == "Gather") && slot == 1 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "If" && slot == 0 {
		return dataType == tensor.Invalid || dataType == Bool
	}

	if operator == "Where" && slot == 0 {
		return dataType == tensor.Invalid || dataType == Bool
	}

	if operator == "Resize" && slot == 3 {
		return dataType == tensor.Invalid || dataType == tensor.Int64
	}

	if operator == "QuantizeLinear" {
		switch slot {
		case 0:
			return dataType == tensor.Invalid || dataType == tensor.Float32 || dataType == Float16 || dataType == Int32
		case 1:
			return dataType == tensor.Invalid || dataType == tensor.Float32 || dataType == Float16
		case 2:
			return dataType == tensor.Invalid || dataType == Uint8 || dataType == Int8
		}
	}

	if operator == "DequantizeLinear" {
		switch slot {
		case 0:
			return dataType == tensor.Invalid || dataType == Uint8 || dataType == Int8 || dataType == Int32
		case 1:
			return dataType == tensor.Invalid || dataType == tensor.Float32 || dataType == Float16
		case 2:
			return dataType == tensor.Invalid || dataType == Uint8 || dataType == Int8 || dataType == Int32
		}
	}

	if operator == "DynamicQuantizeLinear" {
		return dataType == tensor.Invalid || dataType == tensor.Float32
	}

	if operator == "MatMulInteger" || operator == "ConvInteger" {
		return dataType == tensor.Invalid || dataType == Uint8 || dataType == Int8
	}

	return acceptsType(names, dataType)
}

func acceptsOutputType(operator string, names []string, dataType tensor.DataType) (accepted bool) {
	switch operator {
	case "Less", "LessOrEqual", "Greater", "GreaterOrEqual":
		return dataType == tensor.Invalid || dataType == Bool
	case "QuantizeLinear", "DynamicQuantizeLinear":
		return dataType == tensor.Invalid || dataType == Uint8 || dataType == Int8
	case "DequantizeLinear":
		return dataType == tensor.Invalid || dataType == tensor.Float32 || dataType == Float16
	case "MatMulInteger", "ConvInteger":
		return dataType == tensor.Invalid || dataType == Int32
	case "ArgMax":
		return dataType == tensor.Invalid || dataType == tensor.Int64
	case "TopK":
		return acceptsType(names, dataType) || dataType == tensor.Int64
	}

	return acceptsType(names, dataType)
}

func acceptsType(names []string, dataType tensor.DataType) (accepted bool) {
	if dataType == tensor.Invalid {
		return true
	}

	var name string
	switch dataType {
	case tensor.Float32:
		name = "float32"
	case tensor.Int64:
		name = "int64"
	case Bool:
		name = "bool"
	case Int32:
		name = "int32"
	case Float16:
		name = "float16"
	case Int8:
		name = "int8"
	case Uint8:
		name = "uint8"
	default:
		return false
	}

	return slices.Contains(names, name)
}

func wrapError(cause error) (out *runtimeerror.Error) {
	var diagnostic runtimeerror.Error
	diagnostic.NodeIndex = -1
	diagnostic.Cause = cause
	for _, kind := range []error{runtimeerror.ErrInvalidArgument, graph.ErrInvalidModel, graph.ErrUnsupported, graph.ErrLimit} {
		if errors.Is(cause, kind) {
			diagnostic.Kind = kind
			break
		}
	}
	return &diagnostic
}

func (c *compiler) planIf(node graph.Node, step *Step, inputs []graph.ValueInfo) (outputs []graph.ValueInfo, constant *graph.Constant, err error) {
	condInfo := inputs[0]
	if condInfo.ShapeKnown {
		if len(condInfo.Dimensions) > 1 {
			return nil, nil, fmt.Errorf("%w: If condition must be scalar or 1-element 1D tensor, got rank %d", graph.ErrInvalidModel, len(condInfo.Dimensions))
		}

		if len(condInfo.Dimensions) == 1 && condInfo.Dimensions[0].Kind == graph.FixedDimension && condInfo.Dimensions[0].Value != 1 {
			return nil, nil, fmt.Errorf("%w: If condition must have 1 element, got %d", graph.ErrInvalidModel, condInfo.Dimensions[0].Value)
		}
	}

	var (
		thenGraph *graph.Graph
		elseGraph *graph.Graph
	)

	for _, attr := range node.Attributes {
		if attr.Kind != graph.GraphAttribute || attr.Graph == nil {
			continue
		}

		switch attr.Name {
		case "then_branch":
			thenGraph = attr.Graph
		case "else_branch":
			elseGraph = attr.Graph
		}
	}

	if thenGraph == nil || elseGraph == nil {
		return nil, nil, fmt.Errorf("%w: If requires then_branch and else_branch subgraphs", graph.ErrInvalidModel)
	}

	if len(thenGraph.Inputs()) != 0 || len(elseGraph.Inputs()) != 0 {
		return nil, nil, fmt.Errorf("%w: If branch subgraphs must not declare graph inputs", graph.ErrInvalidModel)
	}

	if len(thenGraph.Outputs()) != len(step.Outputs) || len(elseGraph.Outputs()) != len(step.Outputs) {
		return nil, nil, fmt.Errorf("%w: If branch output count (%d, %d) must match node output count (%d)", graph.ErrInvalidModel, len(thenGraph.Outputs()), len(elseGraph.Outputs()), len(step.Outputs))
	}

	outer := make(map[string]outerBinding, len(c.plan.values))
	for idx, value := range c.plan.values {
		outer[value.Name] = outerBinding{
			info:     value.Info,
			constant: c.constants[idx],
		}
	}

	var (
		thenPlan     *Plan
		elsePlan     *Plan
		thenCaptures []CaptureBinding
		elseCaptures []CaptureBinding
	)

	if thenPlan, thenCaptures, err = c.compileSubgraph(thenGraph, outer); err != nil {
		return nil, nil, fmt.Errorf("then_branch: %w", err)
	}

	if elsePlan, elseCaptures, err = c.compileSubgraph(elseGraph, outer); err != nil {
		return nil, nil, fmt.Errorf("else_branch: %w", err)
	}

	step.ThenBranch = thenPlan
	step.ElseBranch = elsePlan
	step.ThenCaptures = thenCaptures
	step.ElseCaptures = elseCaptures

	outputs = make([]graph.ValueInfo, len(step.Outputs))
	for slot := range step.Outputs {
		thenOutIdx := thenPlan.indices[thenPlan.outputs[slot].Name]
		elseOutIdx := elsePlan.indices[elsePlan.outputs[slot].Name]
		var merged graph.ValueInfo
		if merged, err = mergeBranchOutputInfo(thenPlan.values[thenOutIdx].Info, elsePlan.values[elseOutIdx].Info); err != nil {
			return nil, nil, fmt.Errorf("output[%d]: %w", slot, err)
		}

		outputs[slot] = merged
	}

	return outputs, nil, nil
}

func (c *compiler) compileSubgraph(source *graph.Graph, outer map[string]outerBinding) (out *Plan, captures []CaptureBinding, err error) {
	var (
		subPlan Plan
		sub     compiler
	)

	sub.ctx = c.ctx
	sub.limits = c.limits
	sub.registry = c.registry
	sub.plan = &subPlan
	sub.loadBytes = c.loadBytes
	sub.constants = make(map[int]*graph.Constant)
	sub.outerScope = outer
	subPlan.indices = make(map[string]int)

	if err = sub.compile(source); err != nil {
		return nil, nil, err
	}

	delta := sub.loadBytes - c.loadBytes
	c.loadBytes = sub.loadBytes
	subPlan.loadBytes = delta
	subPlan.initializerBytes = 0

	for subIdx, value := range subPlan.values {
		if !value.Outer {
			continue
		}

		parentIdx, exists := c.plan.indices[value.Name]
		if !exists {
			return nil, nil, fmt.Errorf("%w: captured outer value %q missing from parent plan", graph.ErrInvalidModel, value.Name)
		}

		captures = append(captures, CaptureBinding{
			ParentIndex:   parentIdx,
			SubgraphIndex: subIdx,
		})
	}

	return &subPlan, captures, nil
}

func mergeBranchOutputInfo(thenInfo, elseInfo graph.ValueInfo) (out graph.ValueInfo, err error) {
	if thenInfo.DataType != tensor.Invalid && elseInfo.DataType != tensor.Invalid && thenInfo.DataType != elseInfo.DataType {
		return out, fmt.Errorf("%w: If branch output types differ (%v vs %v)", graph.ErrInvalidModel, thenInfo.DataType, elseInfo.DataType)
	}

	if thenInfo.DataType != tensor.Invalid {
		out.DataType = thenInfo.DataType
	} else {
		out.DataType = elseInfo.DataType
	}

	if !thenInfo.ShapeKnown || !elseInfo.ShapeKnown || len(thenInfo.Dimensions) != len(elseInfo.Dimensions) {
		return out, nil
	}

	out.ShapeKnown = true
	out.Dimensions = make([]graph.Dimension, len(thenInfo.Dimensions))
	for axis := range thenInfo.Dimensions {
		left := thenInfo.Dimensions[axis]
		right := elseInfo.Dimensions[axis]
		if left.Kind == graph.FixedDimension && right.Kind == graph.FixedDimension && left.Value == right.Value {
			out.Dimensions[axis] = left
		} else {
			out.Dimensions[axis] = graph.Dimension{Kind: graph.UnknownDimension}
		}
	}

	return out, nil
}
