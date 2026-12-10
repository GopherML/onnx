package operators

import (
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
)

func inferNumerical(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	step.Gemm = tensor.GemmConfig{Alpha: 1, Beta: 1}
	step.Axis = -1
	if node.Operator == "Softmax" && step.SchemaVersion < 13 {
		step.Axis = 1
	}

	if node.Operator == "Gelu" {
		step.Approximate = "none"
	}

	if node.Operator == "LeakyRelu" {
		step.Alpha = 0.01
	}

	if node.Operator == "HardSigmoid" {
		step.Alpha = 0.2
		step.Beta = 0.5
	}

	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "alpha":
			if node.Operator == "LeakyRelu" || node.Operator == "HardSigmoid" {
				step.Alpha = attribute.Float
			} else {
				step.Gemm.Alpha = attribute.Float
			}
		case "beta":
			if node.Operator == "HardSigmoid" {
				step.Beta = attribute.Float
			} else {
				step.Gemm.Beta = attribute.Float
			}
		case "axis":
			step.Axis = attribute.Int
		case "approximate":
			step.Approximate = string(attribute.String)
			if step.Approximate != "none" && step.Approximate != "tanh" {
				return info, fmt.Errorf("%w: Gelu approximate %q must be \"none\" or \"tanh\"", graph.ErrInvalidModel, step.Approximate)
			}
		case "transA", "transB":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: %s must be 0 or 1", graph.ErrInvalidModel, attribute.Name)
			}

			if attribute.Name == "transA" {
				step.Gemm.TransposeA = attribute.Int == 1
			} else {
				step.Gemm.TransposeB = attribute.Int == 1
			}
		}
	}
	info.DataType = tensor.Float32
	switch node.Operator {
	case "Relu", "Sigmoid", "Tanh", "Gelu", "LeakyRelu", "Erf", "Sqrt", "Softmax",
		"Reciprocal", "Exp", "Log", "Floor", "Sin", "Cos", "HardSigmoid", "HardSwish":
		info.ShapeKnown, info.Dimensions = inputs[0].ShapeKnown, inputs[0].Dimensions
		if node.Operator == "Softmax" && info.ShapeKnown {
			if _, err = tensor.NormalizeAxis(step.Axis, len(info.Dimensions)); err != nil {
				return info, fmt.Errorf("%w: Softmax axis: %w", graph.ErrInvalidModel, err)
			}
		}

		return info, nil
	case "Neg", "Abs":
		info.DataType = inputs[0].DataType
		info.ShapeKnown, info.Dimensions = inputs[0].ShapeKnown, inputs[0].Dimensions
		return info, nil
	case "Clip":
		for slot := 1; slot < len(inputs); slot++ {
			if step.Inputs[slot] >= 0 && inputs[slot].ShapeKnown && len(inputs[slot].Dimensions) != 0 {
				return info, fmt.Errorf("%w: Clip bound input %d must be scalar", graph.ErrInvalidModel, slot)
			}
		}

		info.ShapeKnown, info.Dimensions = inputs[0].ShapeKnown, inputs[0].Dimensions
		return info, nil
	case "Add", "Sub", "Mul", "Div":
		if inputs[0].DataType != tensor.Invalid && inputs[1].DataType != tensor.Invalid && inputs[0].DataType != inputs[1].DataType {
			return info, fmt.Errorf("%w: %s input types differ (%v vs %v)", graph.ErrInvalidModel, node.Operator, inputs[0].DataType, inputs[1].DataType)
		}

		info.DataType = inputs[0].DataType
		if info.DataType == tensor.Invalid {
			info.DataType = inputs[1].DataType
		}

		if !inputs[0].ShapeKnown || !inputs[1].ShapeKnown {
			return info, nil
		}

		info.ShapeKnown = true
		info.Dimensions, err = broadcastDimensions(inputs[0].Dimensions, inputs[1].Dimensions)
		return info, err
	case "Min", "Max":
		return inferVariadicMinMax(node.Operator, inputs)
	case "Pow":
		if !inputs[0].ShapeKnown || !inputs[1].ShapeKnown {
			return info, nil
		}

		info.ShapeKnown = true
		info.Dimensions, err = broadcastDimensions(inputs[0].Dimensions, inputs[1].Dimensions)
		return info, err
	case "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual":
		return inferComparison(node.Operator, inputs)
	case "Not":
		return inferNot(inputs)
	case "And", "Or":
		return inferBinaryBool(node.Operator, inputs)
	case "Where":
		return inferWhere(inputs)
	case "MatMul", "Gemm":
		return inferProduct(*step, inputs)
	default:
		return info, fmt.Errorf("%w: no numerical inference handler", graph.ErrUnsupported)
	}
}

func inferVariadicMinMax(operator string, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if len(inputs) == 0 {
		return info, fmt.Errorf("%w: %s requires at least one input", graph.ErrInvalidModel, operator)
	}

	var resolved tensor.DataType
	allKnown := true
	var broadcast []graph.Dimension
	hasKnown := false

	for _, in := range inputs {
		if in.DataType != tensor.Invalid {
			if resolved == tensor.Invalid {
				resolved = in.DataType
			} else if in.DataType != resolved {
				return info, fmt.Errorf("%w: %s input types differ (%v vs %v)", graph.ErrInvalidModel, operator, resolved, in.DataType)
			}
		}

		if !in.ShapeKnown {
			allKnown = false
			continue
		}

		if !hasKnown {
			broadcast = slices.Clone(in.Dimensions)
			hasKnown = true
			continue
		}

		if broadcast, err = broadcastDimensions(broadcast, in.Dimensions); err != nil {
			return info, err
		}
	}

	info.DataType = resolved
	if allKnown && hasKnown {
		info.ShapeKnown = true
		info.Dimensions = broadcast
	}

	return info, nil
}

func inferComparison(operator string, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if operator != "Equal" {
		for slot := 0; slot < 2; slot++ {
			if inputs[slot].DataType == Bool {
				return info, fmt.Errorf("%w: %s does not support bool input", graph.ErrUnsupported, operator)
			}
		}
	}

	if inputs[0].DataType != tensor.Invalid && inputs[1].DataType != tensor.Invalid && inputs[0].DataType != inputs[1].DataType {
		return info, fmt.Errorf("%w: %s input types differ (%v vs %v)", graph.ErrInvalidModel, operator, inputs[0].DataType, inputs[1].DataType)
	}

	info.DataType = Bool
	if !inputs[0].ShapeKnown || !inputs[1].ShapeKnown {
		return info, nil
	}

	info.ShapeKnown = true
	info.Dimensions, err = broadcastDimensions(inputs[0].Dimensions, inputs[1].Dimensions)
	return info, err
}

func inferNot(inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if inputs[0].DataType != tensor.Invalid && inputs[0].DataType != Bool {
		return info, fmt.Errorf("%w: Not input must be bool", graph.ErrInvalidModel)
	}

	info.DataType = Bool
	info.ShapeKnown, info.Dimensions = inputs[0].ShapeKnown, inputs[0].Dimensions
	return info, nil
}

func inferBinaryBool(operator string, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	for slot := 0; slot < 2; slot++ {
		if inputs[slot].DataType != tensor.Invalid && inputs[slot].DataType != Bool {
			return info, fmt.Errorf("%w: %s input %d must be bool", graph.ErrInvalidModel, operator, slot)
		}
	}

	info.DataType = Bool
	if !inputs[0].ShapeKnown || !inputs[1].ShapeKnown {
		return info, nil
	}

	info.ShapeKnown = true
	info.Dimensions, err = broadcastDimensions(inputs[0].Dimensions, inputs[1].Dimensions)
	return info, err
}

func inferWhere(inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if inputs[0].DataType != tensor.Invalid && inputs[0].DataType != Bool {
		return info, fmt.Errorf("%w: Where condition input must be bool", graph.ErrInvalidModel)
	}

	if inputs[1].DataType != tensor.Invalid && inputs[2].DataType != tensor.Invalid && inputs[1].DataType != inputs[2].DataType {
		return info, fmt.Errorf("%w: Where X and Y input types differ (%v vs %v)", graph.ErrInvalidModel, inputs[1].DataType, inputs[2].DataType)
	}

	info.DataType = inputs[1].DataType
	if info.DataType == tensor.Invalid {
		info.DataType = inputs[2].DataType
	}

	if inputs[0].ShapeKnown && inputs[1].ShapeKnown {
		var ab []graph.Dimension
		if ab, err = broadcastDimensions(inputs[0].Dimensions, inputs[1].Dimensions); err != nil {
			return info, err
		}

		if inputs[2].ShapeKnown {
			info.ShapeKnown = true
			info.Dimensions, err = broadcastDimensions(ab, inputs[2].Dimensions)
			return info, err
		}
	}

	if inputs[0].ShapeKnown && inputs[2].ShapeKnown {
		if _, err = broadcastDimensions(inputs[0].Dimensions, inputs[2].Dimensions); err != nil {
			return info, err
		}
	}

	if inputs[1].ShapeKnown && inputs[2].ShapeKnown {
		if _, err = broadcastDimensions(inputs[1].Dimensions, inputs[2].Dimensions); err != nil {
			return info, err
		}
	}

	return info, nil
}

func inferReduce(node graph.Node, step *Step, inputs []graph.ValueInfo, axesValues []int64, axesKnown bool) (info graph.ValueInfo, err error) {
	step.KeepDims = true
	step.NoopWithEmptyAxes = false
	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "axes":
			step.Axes = slices.Clone(attribute.Ints)
		case "keepdims":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: %s keepdims must be 0 or 1", graph.ErrInvalidModel, node.Operator)
			}

			step.KeepDims = attribute.Int == 1
		case "noop_with_empty_axes":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: %s noop_with_empty_axes must be 0 or 1", graph.ErrInvalidModel, node.Operator)
			}

			step.NoopWithEmptyAxes = attribute.Int == 1
		}
	}

	if node.Operator == "ReduceMean" {
		info.DataType = tensor.Float32
	} else {
		info.DataType = inputs[0].DataType
	}

	hasAxesInput := IsAxesInputReduce(node.Operator, step.SchemaVersion)
	if hasAxesInput && len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		if inputs[1].DataType != tensor.Invalid && inputs[1].DataType != tensor.Int64 {
			return info, fmt.Errorf("%w: %s axes input must be int64", graph.ErrInvalidModel, node.Operator)
		}

		if inputs[1].ShapeKnown && len(inputs[1].Dimensions) != 1 {
			return info, fmt.Errorf("%w: %s axes input must be rank 1", graph.ErrInvalidModel, node.Operator)
		}
	}

	var (
		axes        []int64
		hasAxesPlan bool
	)

	if hasAxesInput {
		if len(step.Inputs) == 1 || step.Inputs[1] < 0 {
			hasAxesPlan = true
		} else if axesKnown {
			axes = axesValues
			hasAxesPlan = true
		}
	} else {
		axes = step.Axes
		hasAxesPlan = true
	}

	if !hasAxesPlan || !inputs[0].ShapeKnown {
		return info, nil
	}

	var reduced []bool
	if reduced, err = ResolveReduceAxes(len(inputs[0].Dimensions), axes, step.NoopWithEmptyAxes); err != nil {
		return info, err
	}

	info.ShapeKnown = true
	info.Dimensions = make([]graph.Dimension, 0, len(inputs[0].Dimensions))
	for axis, dim := range inputs[0].Dimensions {
		if reduced[axis] {
			if step.KeepDims {
				info.Dimensions = append(info.Dimensions, graph.Dimension{Kind: graph.FixedDimension, Value: 1})
			}
		} else {
			info.Dimensions = append(info.Dimensions, dim)
		}
	}

	return info, nil
}

// ResolveReduceAxes validates and normalizes reduction axes for a tensor of the
// given rank. Empty or omitted axes reduce all axes unless noopWithEmpty is true.
func ResolveReduceAxes(rank int, axes []int64, noopWithEmpty bool) (reduced []bool, err error) {
	reduced = make([]bool, rank)
	if len(axes) == 0 {
		if noopWithEmpty {
			return reduced, nil
		}

		for axis := range reduced {
			reduced[axis] = true
		}

		return reduced, nil
	}

	for _, raw := range axes {
		var normalized int
		if normalized, err = tensor.NormalizeAxis(raw, rank); err != nil {
			return nil, fmt.Errorf("%w: ReduceMean axis %d out of range for rank %d", graph.ErrInvalidModel, raw, rank)
		}

		if reduced[normalized] {
			return nil, fmt.Errorf("%w: duplicate ReduceMean axis %d", graph.ErrInvalidModel, normalized)
		}

		reduced[normalized] = true
	}

	return reduced, nil
}

func broadcastDimensions(left, right []graph.Dimension) (dimensions []graph.Dimension, err error) {
	dimensions = make([]graph.Dimension, max(len(left), len(right)))
	for offset := 1; offset <= len(dimensions); offset++ {
		a, b := graph.Dimension{Kind: graph.FixedDimension, Value: 1}, graph.Dimension{Kind: graph.FixedDimension, Value: 1}
		if offset <= len(left) {
			a = left[len(left)-offset]
		}

		if offset <= len(right) {
			b = right[len(right)-offset]
		}

		switch {
		case a.Kind == graph.FixedDimension && a.Value == 1:
			dimensions[len(dimensions)-offset] = b
		case b.Kind == graph.FixedDimension && b.Value == 1:
			dimensions[len(dimensions)-offset] = a
		case a.Kind == graph.FixedDimension && b.Kind == graph.FixedDimension:
			if a.Value != b.Value {
				return nil, fmt.Errorf("%w: incompatible broadcast dimensions %d and %d", graph.ErrInvalidModel, a.Value, b.Value)
			}

			dimensions[len(dimensions)-offset] = a
		case a.Kind == graph.FixedDimension:
			dimensions[len(dimensions)-offset] = a
		case b.Kind == graph.FixedDimension:
			dimensions[len(dimensions)-offset] = b
		case a.Kind == graph.SymbolicDimension && b.Kind == graph.SymbolicDimension && a.Symbol == b.Symbol:
			dimensions[len(dimensions)-offset] = a
		}
	}
	return dimensions, nil
}

func inferProduct(step Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	info.DataType = tensor.Float32
	for slot := 0; slot < 2; slot++ {
		if !inputs[slot].ShapeKnown {
			continue
		}

		rank := len(inputs[slot].Dimensions)
		if rank == 0 || step.Operator == "Gemm" && rank != 2 {
			return info, fmt.Errorf("%w: %s input %d rank %d", graph.ErrInvalidModel, step.Operator, slot, rank)
		}
	}
	if step.Operator == "Gemm" && len(inputs) > 2 && inputs[2].ShapeKnown && len(inputs[2].Dimensions) > 2 {
		return info, fmt.Errorf("%w: Gemm bias rank exceeds two", graph.ErrInvalidModel)
	}

	if !inputs[0].ShapeKnown || !inputs[1].ShapeKnown {
		return info, nil
	}

	left, right := slices.Clone(inputs[0].Dimensions), slices.Clone(inputs[1].Dimensions)
	leftVector, rightVector := len(left) == 1, len(right) == 1
	if leftVector {
		left = append([]graph.Dimension{{Kind: graph.FixedDimension, Value: 1}}, left...)
	}

	if rightVector {
		right = append(right, graph.Dimension{Kind: graph.FixedDimension, Value: 1})
	}

	if step.Gemm.TransposeA {
		left[0], left[1] = left[1], left[0]
	}

	if step.Gemm.TransposeB {
		right[0], right[1] = right[1], right[0]
	}

	a, b := left[len(left)-1], right[len(right)-2]
	if a.Kind == graph.FixedDimension && b.Kind == graph.FixedDimension && a.Value != b.Value {
		return info, fmt.Errorf("%w: contraction dimensions %d and %d", graph.ErrInvalidModel, a.Value, b.Value)
	}

	if info.Dimensions, err = broadcastDimensions(left[:len(left)-2], right[:len(right)-2]); err != nil {
		return info, err
	}

	if !leftVector {
		info.Dimensions = append(info.Dimensions, left[len(left)-2])
	}

	if !rightVector {
		info.Dimensions = append(info.Dimensions, right[len(right)-1])
	}

	info.ShapeKnown = true
	if step.Operator == "Gemm" && len(inputs) > 2 && inputs[2].ShapeKnown {
		if err = validateBiasDimensions(inputs[2].Dimensions, info.Dimensions); err != nil {
			return info, err
		}
	}

	return info, nil
}

func validateBiasDimensions(bias, output []graph.Dimension) (err error) {
	if len(bias) > len(output) {
		return fmt.Errorf("%w: Gemm bias rank", graph.ErrInvalidModel)
	}

	for axis, size := range bias {
		target := output[axis+len(output)-len(bias)]
		if size.Kind == graph.FixedDimension && target.Kind == graph.FixedDimension && size.Value != 1 && size.Value != target.Value {
			return fmt.Errorf("%w: Gemm bias dimension %d cannot broadcast to %d", graph.ErrInvalidModel, size.Value, target.Value)
		}
	}
	return nil
}

func inferSplit(node graph.Node, step *Step, inputs []graph.ValueInfo, splitValues []int64, splitKnown bool) (outputs []graph.ValueInfo, err error) {
	step.Axis = 0
	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "axis":
			step.Axis = attribute.Int
		case "num_outputs":
			step.NumOutputs, step.NumOutputsSet = attribute.Int, true
		case "split":
			step.Split, step.SplitSet = slices.Clone(attribute.Ints), true
		}
	}

	numOutputs := len(step.Outputs)
	hasSplit := len(step.Inputs) > 1 && step.Inputs[1] >= 0
	if step.SchemaVersion < 13 && step.SplitSet {
		hasSplit = true
		splitValues = step.Split
		splitKnown = true
	}

	if step.SchemaVersion == 18 {
		if hasSplit && step.NumOutputsSet {
			return nil, fmt.Errorf("%w: Split-18 forbids setting both split input and num_outputs attribute", graph.ErrInvalidModel)
		}

		if step.NumOutputsSet && (step.NumOutputs <= 0 || step.NumOutputs != int64(numOutputs)) {
			return nil, fmt.Errorf("%w: Split-18 num_outputs %d must be positive and equal output count %d", graph.ErrInvalidModel, step.NumOutputs, numOutputs)
		}
	}

	if len(step.Inputs) > 1 && step.Inputs[1] >= 0 {
		if inputs[1].DataType != tensor.Invalid && inputs[1].DataType != tensor.Int64 {
			return nil, fmt.Errorf("%w: Split split input must be int64", graph.ErrInvalidModel)
		}

		if inputs[1].ShapeKnown {
			if len(inputs[1].Dimensions) != 1 {
				return nil, fmt.Errorf("%w: Split split input must have rank one", graph.ErrInvalidModel)
			}

			if inputs[1].Dimensions[0].Kind == graph.FixedDimension && inputs[1].Dimensions[0].Value != int64(numOutputs) {
				return nil, fmt.Errorf("%w: Split split length %d differs from outputs %d", graph.ErrInvalidModel, inputs[1].Dimensions[0].Value, numOutputs)
			}
		}
	}

	var splitSum int64
	if hasSplit && splitKnown {
		if len(splitValues) != numOutputs {
			return nil, fmt.Errorf("%w: Split split length %d differs from outputs %d", graph.ErrInvalidModel, len(splitValues), numOutputs)
		}

		for _, value := range splitValues {
			if value < 0 {
				return nil, fmt.Errorf("%w: Split size %d must be nonnegative", graph.ErrInvalidModel, value)
			}

			if value > math.MaxInt64-splitSum {
				return nil, fmt.Errorf("%w: Split sizes overflow int64", graph.ErrInvalidModel)
			}

			splitSum += value
		}
	}

	outputs = make([]graph.ValueInfo, numOutputs)
	if !inputs[0].ShapeKnown {
		for index := range outputs {
			outputs[index] = graph.ValueInfo{DataType: inputs[0].DataType}
		}

		return outputs, nil
	}

	rank := len(inputs[0].Dimensions)
	if rank == 0 {
		return nil, fmt.Errorf("%w: Split input rank must be at least 1", graph.ErrInvalidModel)
	}

	var axis int
	if axis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
		return nil, fmt.Errorf("%w: Split axis: %w", graph.ErrInvalidModel, err)
	}

	axisDims := make([]graph.Dimension, numOutputs)
	inAxisDim := inputs[0].Dimensions[axis]
	if hasSplit {
		if splitKnown {
			if inAxisDim.Kind == graph.FixedDimension && splitSum != inAxisDim.Value {
				return nil, fmt.Errorf("%w: Split sizes sum %d differs from axis size %d", graph.ErrInvalidModel, splitSum, inAxisDim.Value)
			}

			for index, value := range splitValues {
				axisDims[index] = fixed(value)
			}
		}
	} else if inAxisDim.Kind == graph.FixedDimension {
		var sizes []int64
		if sizes, err = ResolveSplitSizes(inAxisDim.Value, numOutputs, step.SchemaVersion, nil, false); err != nil {
			return nil, err
		}

		for index, size := range sizes {
			axisDims[index] = fixed(size)
		}
	}

	for index := range outputs {
		dims := slices.Clone(inputs[0].Dimensions)
		dims[axis] = axisDims[index]
		outputs[index] = graph.ValueInfo{
			DataType:   inputs[0].DataType,
			ShapeKnown: true,
			Dimensions: dims,
		}
	}

	return outputs, nil
}
