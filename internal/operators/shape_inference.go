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

type resizeControlInfo struct {
	roiProvided      bool
	roiNonEmptyKnown bool
	roiLen           int64
	scalesProvided   bool
	scalesLenKnown   bool
	scalesLen        int64
	scalesKnown      bool
	scalesVals       []float32
	sizesProvided    bool
	sizesLenKnown    bool
	sizesLen         int64
	sizesKnown       bool
	sizesVals        []int64
}

func inferResize(node graph.Node, step *Step, inputs []graph.ValueInfo, ctrl resizeControlInfo, maxDim int64) (info graph.ValueInfo, err error) {
	if err = parseResizeAttributes(node, step); err != nil {
		return info, err
	}

	if ctrl.roiNonEmptyKnown && ctrl.roiLen > 0 {
		return info, fmt.Errorf("%w: Resize non-empty roi is only valid with tf_crop_and_resize", graph.ErrInvalidModel)
	}

	scalesEmpty := !ctrl.scalesProvided || (ctrl.scalesLenKnown && ctrl.scalesLen == 0)
	sizesEmpty := !ctrl.sizesProvided || (ctrl.sizesLenKnown && ctrl.sizesLen == 0)
	scalesActive := ctrl.scalesProvided && ctrl.scalesLenKnown && ctrl.scalesLen > 0
	sizesActive := ctrl.sizesProvided && ctrl.sizesLenKnown && ctrl.sizesLen > 0
	if scalesEmpty && sizesEmpty {
		return info, fmt.Errorf("%w: Resize requires exactly one non-empty scales or sizes input", graph.ErrInvalidModel)
	}

	if scalesActive && sizesActive {
		return info, fmt.Errorf("%w: Resize forbids setting both non-empty scales and sizes", graph.ErrInvalidModel)
	}

	if ctrl.scalesKnown && len(ctrl.scalesVals) > 0 {
		for index, s := range ctrl.scalesVals {
			if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) || s <= 0 {
				return info, fmt.Errorf("%w: Resize scale[%d]=%v must be finite and positive", graph.ErrInvalidModel, index, s)
			}
		}
	}

	if ctrl.sizesKnown && len(ctrl.sizesVals) > 0 {
		for index, sz := range ctrl.sizesVals {
			if sz < 0 {
				return info, fmt.Errorf("%w: Resize size[%d]=%d must be nonnegative", graph.ErrInvalidModel, index, sz)
			}

			if sz > maxDim {
				return info, fmt.Errorf("%w: Resize size[%d]=%d exceeds limit %d", graph.ErrLimit, index, sz, maxDim)
			}
		}
	}

	if step.AxesSet {
		if scalesActive && ctrl.scalesLen != int64(len(step.Axes)) {
			return info, fmt.Errorf("%w: Resize scales length %d differs from axes count %d", graph.ErrInvalidModel, ctrl.scalesLen, len(step.Axes))
		}

		if sizesActive && ctrl.sizesLen != int64(len(step.Axes)) {
			return info, fmt.Errorf("%w: Resize sizes length %d differs from axes count %d", graph.ErrInvalidModel, ctrl.sizesLen, len(step.Axes))
		}
	}

	info.DataType = tensor.Float32
	if !inputs[0].ShapeKnown {
		return info, nil
	}

	rank := len(inputs[0].Dimensions)
	var normAxes []int
	if normAxes, err = ResolveResizeAxes(rank, *step); err != nil {
		return info, err
	}

	if scalesActive && ctrl.scalesLen != int64(len(normAxes)) {
		return info, fmt.Errorf("%w: Resize scales length %d differs from target axis count %d", graph.ErrInvalidModel, ctrl.scalesLen, len(normAxes))
	}

	if sizesActive && ctrl.sizesLen != int64(len(normAxes)) {
		return info, fmt.Errorf("%w: Resize sizes length %d differs from target axis count %d", graph.ErrInvalidModel, ctrl.sizesLen, len(normAxes))
	}

	info.ShapeKnown = true
	info.Dimensions = make([]graph.Dimension, rank)
	resized := make([]bool, rank)
	for _, axis := range normAxes {
		resized[axis] = true
	}

	for axis := range info.Dimensions {
		if !resized[axis] {
			info.Dimensions[axis] = inputs[0].Dimensions[axis]
		}
	}

	if scalesActive && ctrl.scalesKnown && sizesEmpty {
		for index, axis := range normAxes {
			inDim := inputs[0].Dimensions[axis]
			if inDim.Kind == graph.FixedDimension {
				scaled := math.Floor(float64(inDim.Value) * float64(ctrl.scalesVals[index]))
				if math.IsNaN(scaled) || scaled < 0 {
					return info, fmt.Errorf("%w: Resize output dimension invalid", graph.ErrInvalidModel)
				}

				if math.IsInf(scaled, 0) || scaled > float64(maxDim) {
					return info, fmt.Errorf("%w: Resize output dimension exceeds limit %d", graph.ErrLimit, maxDim)
				}

				info.Dimensions[axis] = fixed(int64(scaled))
			} else if ctrl.scalesVals[index] == 1.0 {
				info.Dimensions[axis] = inDim
			}
		}

		return info, nil
	}

	if sizesActive && ctrl.sizesKnown && scalesEmpty {
		if step.ResizeKeepAspectRatio == "stretch" {
			for index, axis := range normAxes {
				inDim := inputs[0].Dimensions[axis]
				if inDim.Kind == graph.FixedDimension && inDim.Value == 0 && ctrl.sizesVals[index] > 0 {
					return info, fmt.Errorf("%w: Resize cannot resize zero-length axis %d to %d", graph.ErrInvalidModel, axis, ctrl.sizesVals[index])
				}

				info.Dimensions[axis] = fixed(ctrl.sizesVals[index])
			}

			return info, nil
		}

		synthShape := make([]int64, rank)
		for axis := range synthShape {
			synthShape[axis] = 1
		}

		for _, axis := range normAxes {
			inDim := inputs[0].Dimensions[axis]
			if inDim.Kind != graph.FixedDimension {
				return info, nil
			}

			synthShape[axis] = inDim.Value
		}

		var geo ResizeGeometry
		if geo, err = ResolveResizeGeometry(synthShape, *step, nil, false, ctrl.sizesVals, true, maxDim); err != nil {
			return info, err
		}

		for _, axis := range normAxes {
			info.Dimensions[axis] = fixed(geo.OutputShape[axis])
		}
	}

	return info, nil
}

func parseResizeAttributes(node graph.Node, step *Step) (err error) {
	step.ResizeMode = "nearest"
	step.ResizeCoordMode = "half_pixel"
	step.ResizeNearestMode = "round_prefer_floor"
	step.ResizeKeepAspectRatio = "stretch"
	step.ResizeCubicCoeffA = -0.75
	step.ResizeExtrapolationValue = 0.0

	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "mode":
			mode := string(attribute.String)
			switch mode {
			case "nearest", "linear", "cubic":
				step.ResizeMode = mode
			default:
				return fmt.Errorf("%w: invalid Resize mode %q", graph.ErrInvalidModel, mode)
			}
		case "coordinate_transformation_mode":
			coordMode := string(attribute.String)
			switch coordMode {
			case "half_pixel", "asymmetric", "align_corners", "pytorch_half_pixel", "half_pixel_symmetric", "tf_half_pixel_for_nn":
				step.ResizeCoordMode = coordMode
			case "tf_crop_and_resize":
				return fmt.Errorf("%w: Resize coordinate_transformation_mode %q unsupported", graph.ErrUnsupported, coordMode)
			default:
				return fmt.Errorf("%w: invalid Resize coordinate_transformation_mode %q", graph.ErrInvalidModel, coordMode)
			}
		case "nearest_mode":
			nearestMode := string(attribute.String)
			switch nearestMode {
			case "round_prefer_floor", "round_prefer_ceil", "floor", "ceil":
				step.ResizeNearestMode = nearestMode
			default:
				return fmt.Errorf("%w: invalid Resize nearest_mode %q", graph.ErrInvalidModel, nearestMode)
			}
		case "antialias":
			if attribute.Int != 0 && attribute.Int != 1 {
				return fmt.Errorf("%w: Resize antialias must be 0 or 1", graph.ErrInvalidModel)
			}

			if attribute.Int != 0 {
				return fmt.Errorf("%w: Resize antialias=%d unsupported", graph.ErrUnsupported, attribute.Int)
			}
		case "exclude_outside":
			if attribute.Int != 0 && attribute.Int != 1 {
				return fmt.Errorf("%w: Resize exclude_outside must be 0 or 1", graph.ErrInvalidModel)
			}

			if attribute.Int != 0 {
				return fmt.Errorf("%w: Resize exclude_outside=%d unsupported", graph.ErrUnsupported, attribute.Int)
			}
		case "axes":
			if len(attribute.Ints) == 0 {
				return fmt.Errorf("%w: Resize axes attribute must not be empty", graph.ErrInvalidModel)
			}

			if err = validateRawAxes(attribute.Ints); err != nil {
				return err
			}

			step.Axes = slices.Clone(attribute.Ints)
			step.AxesSet = true
		case "keep_aspect_ratio_policy":
			policy := string(attribute.String)
			switch policy {
			case "stretch", "not_larger", "not_smaller":
				step.ResizeKeepAspectRatio = policy
			default:
				return fmt.Errorf("%w: invalid Resize keep_aspect_ratio_policy %q", graph.ErrInvalidModel, policy)
			}
		case "cubic_coeff_a":
			step.ResizeCubicCoeffA = attribute.Float
		case "extrapolation_value":
			step.ResizeExtrapolationValue = attribute.Float
		}
	}

	return nil
}

func inferQDQ(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if err = parseQDQAttributes(node, step); err != nil {
		return info, err
	}

	scaleInfo := inputs[1]
	if scaleInfo.DataType != tensor.Invalid && scaleInfo.DataType != tensor.Float32 && scaleInfo.DataType != Float16 {
		return info, fmt.Errorf("%w: %s scale must be float32 or float16", graph.ErrUnsupported, node.Operator)
	}

	if scaleInfo.ShapeKnown && len(scaleInfo.Dimensions) > 1 {
		return info, fmt.Errorf("%w: %s scale must be scalar or rank 1", graph.ErrInvalidModel, node.Operator)
	}

	hasZP := len(inputs) > 2 && step.Inputs[2] >= 0
	if hasZP {
		zpInfo := inputs[2]
		if zpInfo.ShapeKnown && len(zpInfo.Dimensions) > 1 {
			return info, fmt.Errorf("%w: %s zero_point must be scalar or rank 1", graph.ErrInvalidModel, node.Operator)
		}

		if scaleInfo.ShapeKnown && zpInfo.ShapeKnown {
			if len(scaleInfo.Dimensions) != len(zpInfo.Dimensions) {
				return info, fmt.Errorf("%w: %s scale and zero_point ranks differ", graph.ErrInvalidModel, node.Operator)
			}

			if len(scaleInfo.Dimensions) == 1 && scaleInfo.Dimensions[0].Kind == graph.FixedDimension && zpInfo.Dimensions[0].Kind == graph.FixedDimension &&
				scaleInfo.Dimensions[0].Value != zpInfo.Dimensions[0].Value {
				return info, fmt.Errorf("%w: %s scale and zero_point shapes differ", graph.ErrInvalidModel, node.Operator)
			}
		}
	}

	if node.Operator == "QuantizeLinear" {
		if inputs[0].DataType != tensor.Invalid && inputs[0].DataType != tensor.Float32 && inputs[0].DataType != Float16 && inputs[0].DataType != Int32 {
			return info, fmt.Errorf("%w: QuantizeLinear x dtype %v unsupported", graph.ErrUnsupported, inputs[0].DataType)
		}

		if hasZP {
			zpType := inputs[2].DataType
			if zpType != tensor.Invalid {
				if zpType != Uint8 && zpType != Int8 {
					return info, fmt.Errorf("%w: QuantizeLinear y_zero_point dtype %v unsupported", graph.ErrUnsupported, zpType)
				}

				if (step.QDQOutputDType == 2 && zpType != Uint8) || (step.QDQOutputDType == 3 && zpType != Int8) {
					return info, fmt.Errorf("%w: QuantizeLinear output_dtype %d contradicts y_zero_point dtype %v", graph.ErrInvalidModel, step.QDQOutputDType, zpType)
				}

				info.DataType = zpType
			} else if step.QDQOutputDType == 2 {
				info.DataType = Uint8
			} else if step.QDQOutputDType == 3 {
				info.DataType = Int8
			}
		} else if step.QDQOutputDType == 3 {
			info.DataType = Int8
		} else {
			info.DataType = Uint8
		}
	} else {
		if inputs[0].DataType != tensor.Invalid && inputs[0].DataType != Uint8 && inputs[0].DataType != Int8 && inputs[0].DataType != Int32 {
			return info, fmt.Errorf("%w: DequantizeLinear x dtype %v unsupported", graph.ErrUnsupported, inputs[0].DataType)
		}

		if hasZP && inputs[2].DataType != tensor.Invalid && inputs[0].DataType != tensor.Invalid && inputs[2].DataType != inputs[0].DataType {
			return info, fmt.Errorf("%w: DequantizeLinear x and x_zero_point types differ (%v vs %v)", graph.ErrInvalidModel, inputs[0].DataType, inputs[2].DataType)
		}

		info.DataType = scaleInfo.DataType
	}

	if scaleInfo.ShapeKnown && len(scaleInfo.Dimensions) == 1 && scaleInfo.Dimensions[0].Kind == graph.FixedDimension && scaleInfo.Dimensions[0].Value != 1 {
		if step.SchemaVersion < 13 {
			return info, fmt.Errorf("%w: %s-%d supports scalar scale only", graph.ErrInvalidModel, node.Operator, step.SchemaVersion)
		}

		if inputs[0].ShapeKnown {
			rank := len(inputs[0].Dimensions)
			if rank == 0 {
				return info, fmt.Errorf("%w: %s per-axis requires input rank >= 1", graph.ErrInvalidModel, node.Operator)
			}

			var axis int
			if axis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
				return info, fmt.Errorf("%w: %s axis: %w", graph.ErrInvalidModel, node.Operator, err)
			}

			xDim := inputs[0].Dimensions[axis]
			if xDim.Kind == graph.FixedDimension && xDim.Value != scaleInfo.Dimensions[0].Value {
				return info, fmt.Errorf("%w: %s scale length %d differs from axis %d dimension %d", graph.ErrInvalidModel, node.Operator, scaleInfo.Dimensions[0].Value, axis, xDim.Value)
			}
		}
	}

	info.ShapeKnown, info.Dimensions = inputs[0].ShapeKnown, slices.Clone(inputs[0].Dimensions)
	return info, nil
}

func parseQDQAttributes(node graph.Node, step *Step) (err error) {
	step.Axis = 1
	step.QDQOutputDType = 0
	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "axis":
			step.Axis = attribute.Int
		case "saturate":
			if attribute.Int == 0 {
				return fmt.Errorf("%w: QuantizeLinear saturate=0 unsupported", graph.ErrUnsupported)
			}

			if attribute.Int != 1 {
				return fmt.Errorf("%w: QuantizeLinear saturate must be 0 or 1", graph.ErrInvalidModel)
			}
		case "block_size":
			if attribute.Int < 0 {
				return fmt.Errorf("%w: %s block_size must be nonnegative", graph.ErrInvalidModel, node.Operator)
			}

			if attribute.Int > 0 {
				return fmt.Errorf("%w: %s block_size=%d unsupported", graph.ErrUnsupported, node.Operator, attribute.Int)
			}
		case "output_dtype":
			step.QDQOutputDType = attribute.Int
			if attribute.Int < 0 {
				return fmt.Errorf("%w: QuantizeLinear output_dtype %d invalid", graph.ErrInvalidModel, attribute.Int)
			}

			if attribute.Int != 0 && attribute.Int != 2 && attribute.Int != 3 {
				return fmt.Errorf("%w: QuantizeLinear output_dtype %d unsupported", graph.ErrUnsupported, attribute.Int)
			}
		}
	}

	return nil
}

func inferConvTranspose(node graph.Node, step *Step, inputs []graph.ValueInfo, maxDim int64) (info graph.ValueInfo, err error) {
	if err = step.ConvTranspose.parse(node); err != nil {
		return info, err
	}

	expectedType := tensor.Invalid
	for slot, input := range inputs {
		if slot > 0 && step.Inputs[slot] < 0 {
			continue
		}

		if input.DataType != tensor.Invalid {
			if expectedType == tensor.Invalid {
				expectedType = input.DataType
			} else if expectedType != input.DataType {
				return info, fmt.Errorf("%w: ConvTranspose input dtypes must match", graph.ErrInvalidModel)
			}
		}

		if !input.ShapeKnown {
			continue
		}

		rank := len(input.Dimensions)
		switch slot {
		case 0:
			if rank != 4 {
				return info, fmt.Errorf("%w: ConvTranspose input rank %d", graph.ErrUnsupported, rank)
			}
		case 1:
			if rank != 4 {
				return info, fmt.Errorf("%w: ConvTranspose weights rank %d", graph.ErrInvalidModel, rank)
			}
		case 2:
			if rank != 1 {
				return info, fmt.Errorf("%w: ConvTranspose bias rank %d", graph.ErrInvalidModel, rank)
			}
		}
	}

	if expectedType == tensor.Invalid {
		expectedType = tensor.Float32
	}

	info.DataType = expectedType
	if inputs[0].ShapeKnown {
		channels := inputs[0].Dimensions[1]
		if channels.Kind == graph.FixedDimension && (channels.Value <= 0 || channels.Value%step.ConvTranspose.Groups != 0) {
			return info, fmt.Errorf("%w: ConvTranspose input channels/group", graph.ErrInvalidModel)
		}
	}

	var outChannels graph.Dimension
	if inputs[1].ShapeKnown {
		weights := inputs[1].Dimensions
		for _, dim := range weights {
			if dim.Kind == graph.FixedDimension && dim.Value <= 0 {
				return info, fmt.Errorf("%w: ConvTranspose weights must be positive", graph.ErrInvalidModel)
			}
		}

		if inputs[0].ShapeKnown && inputs[0].Dimensions[1].Kind == graph.FixedDimension && weights[0].Kind == graph.FixedDimension && inputs[0].Dimensions[1].Value != weights[0].Value {
			return info, fmt.Errorf("%w: ConvTranspose input/weight channels mismatch", graph.ErrInvalidModel)
		}

		for axis := 0; axis < 2; axis++ {
			if step.ConvTranspose.KernelSet && weights[axis+2].Kind == graph.FixedDimension && weights[axis+2].Value != step.ConvTranspose.Kernel[axis] {
				return info, fmt.Errorf("%w: kernel_shape differs from weights", graph.ErrInvalidModel)
			}
		}

		if weights[1].Kind == graph.FixedDimension {
			if weights[1].Value > math.MaxInt64/step.ConvTranspose.Groups {
				return info, fmt.Errorf("%w: ConvTranspose output channels overflow", graph.ErrInvalidModel)
			}

			oc := weights[1].Value * step.ConvTranspose.Groups
			if oc > maxDim {
				return info, fmt.Errorf("%w: ConvTranspose output channels %d exceeds limit %d", graph.ErrLimit, oc, maxDim)
			}

			outChannels = fixed(oc)
			if len(inputs) > 2 && step.Inputs[2] >= 0 && inputs[2].ShapeKnown && inputs[2].Dimensions[0].Kind == graph.FixedDimension && inputs[2].Dimensions[0].Value != oc {
				return info, fmt.Errorf("%w: ConvTranspose bias must be [C_out]", graph.ErrInvalidModel)
			}
		}
	}

	for axis := 0; axis < 2; axis++ {
		kernel := step.ConvTranspose.Kernel[axis]
		if !step.ConvTranspose.KernelSet && inputs[1].ShapeKnown && inputs[1].Dimensions[axis+2].Kind == graph.FixedDimension {
			kernel = inputs[1].Dimensions[axis+2].Value
		}

		if kernel > 0 && kernel-1 > (math.MaxInt64-1)/step.ConvTranspose.Dilations[axis] {
			return info, fmt.Errorf("%w: effective kernel overflow", graph.ErrInvalidModel)
		}
	}

	if !inputs[0].ShapeKnown {
		return info, nil
	}

	info.ShapeKnown = true
	info.Dimensions = []graph.Dimension{inputs[0].Dimensions[0], outChannels, {}, {}}

	for axis := 0; axis < 2; axis++ {
		inDim := inputs[0].Dimensions[axis+2]
		var kernelDim graph.Dimension
		if inputs[1].ShapeKnown {
			kernelDim = inputs[1].Dimensions[axis+2]
		} else if step.ConvTranspose.KernelSet {
			kernelDim = fixed(step.ConvTranspose.Kernel[axis])
		}

		if inDim.Kind != graph.FixedDimension || kernelDim.Kind != graph.FixedDimension {
			continue
		}

		outDim, _, _, axisErr := step.ConvTranspose.axisGeometry(axis, inDim.Value, kernelDim.Value, maxDim)
		if axisErr != nil {
			return info, axisErr
		}

		info.Dimensions[axis+2] = fixed(outDim)
	}

	return info, nil
}

func inferDynamicQuantizeLinear(inputs []graph.ValueInfo) (outputs []graph.ValueInfo, err error) {
	if inputs[0].DataType != tensor.Invalid && inputs[0].DataType != tensor.Float32 {
		return nil, fmt.Errorf("%w: DynamicQuantizeLinear x dtype %v unsupported", graph.ErrUnsupported, inputs[0].DataType)
	}

	y := graph.ValueInfo{
		DataType:   Uint8,
		ShapeKnown: inputs[0].ShapeKnown,
		Dimensions: slices.Clone(inputs[0].Dimensions),
	}
	yScale := graph.ValueInfo{
		DataType:   tensor.Float32,
		ShapeKnown: true,
	}
	yZeroPoint := graph.ValueInfo{
		DataType:   Uint8,
		ShapeKnown: true,
	}
	return []graph.ValueInfo{y, yScale, yZeroPoint}, nil
}

func inferMatMulInteger(step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	for slot := 0; slot < 2; slot++ {
		if inputs[slot].DataType != tensor.Invalid && inputs[slot].DataType != Uint8 && inputs[slot].DataType != Int8 {
			return info, fmt.Errorf("%w: MatMulInteger input %d dtype %v unsupported", graph.ErrUnsupported, slot, inputs[slot].DataType)
		}
	}

	if len(inputs) > 2 && step.Inputs[2] >= 0 {
		if err = validateMatMulIntegerZeroPoint("a_zero_point", inputs[0], inputs[2], true); err != nil {
			return info, err
		}
	}

	if len(inputs) > 3 && step.Inputs[3] >= 0 {
		if err = validateMatMulIntegerZeroPoint("b_zero_point", inputs[1], inputs[3], false); err != nil {
			return info, err
		}
	}

	if info, err = inferProduct(*step, inputs[:2]); err != nil {
		return info, err
	}

	info.DataType = Int32
	return info, nil
}

func validateMatMulIntegerZeroPoint(name string, data, zp graph.ValueInfo, isRow bool) (err error) {
	if zp.DataType != tensor.Invalid && zp.DataType != Uint8 && zp.DataType != Int8 {
		return fmt.Errorf("%w: MatMulInteger %s dtype %v unsupported", graph.ErrUnsupported, name, zp.DataType)
	}

	if zp.DataType != tensor.Invalid && data.DataType != tensor.Invalid && zp.DataType != data.DataType {
		return fmt.Errorf("%w: MatMulInteger %s dtype %v differs from input dtype %v", graph.ErrInvalidModel, name, zp.DataType, data.DataType)
	}

	if !zp.ShapeKnown {
		return nil
	}

	if len(zp.Dimensions) > 1 {
		return fmt.Errorf("%w: MatMulInteger %s must be scalar or 1D", graph.ErrInvalidModel, name)
	}

	if len(zp.Dimensions) == 1 && zp.Dimensions[0].Kind == graph.FixedDimension && zp.Dimensions[0].Value != 1 {
		zpLen := zp.Dimensions[0].Value
		if data.ShapeKnown {
			if len(data.Dimensions) < 2 {
				return fmt.Errorf("%w: MatMulInteger %s length %d incompatible with 1D input", graph.ErrInvalidModel, name, zpLen)
			}

			targetIdx := len(data.Dimensions) - 1
			if isRow {
				targetIdx = len(data.Dimensions) - 2
			}

			targetDim := data.Dimensions[targetIdx]
			if targetDim.Kind == graph.FixedDimension && targetDim.Value != zpLen {
				return fmt.Errorf("%w: MatMulInteger %s length %d differs from dimension %d", graph.ErrInvalidModel, name, zpLen, targetDim.Value)
			}
		}
	}

	return nil
}

func inferConvInteger(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	for slot := 0; slot < 2; slot++ {
		if inputs[slot].DataType != tensor.Invalid && inputs[slot].DataType != Uint8 && inputs[slot].DataType != Int8 {
			return info, fmt.Errorf("%w: ConvInteger input %d dtype %v unsupported", graph.ErrUnsupported, slot, inputs[slot].DataType)
		}
	}

	if len(inputs) > 2 && step.Inputs[2] >= 0 {
		xzp := inputs[2]
		if xzp.DataType != tensor.Invalid && xzp.DataType != Uint8 && xzp.DataType != Int8 {
			return info, fmt.Errorf("%w: ConvInteger x_zero_point dtype %v unsupported", graph.ErrUnsupported, xzp.DataType)
		}

		if xzp.DataType != tensor.Invalid && inputs[0].DataType != tensor.Invalid && xzp.DataType != inputs[0].DataType {
			return info, fmt.Errorf("%w: ConvInteger x_zero_point dtype %v differs from x dtype %v", graph.ErrInvalidModel, xzp.DataType, inputs[0].DataType)
		}

		if xzp.ShapeKnown && (len(xzp.Dimensions) > 1 || (len(xzp.Dimensions) == 1 && xzp.Dimensions[0].Kind == graph.FixedDimension && xzp.Dimensions[0].Value != 1)) {
			return info, fmt.Errorf("%w: ConvInteger x_zero_point must be scalar", graph.ErrInvalidModel)
		}
	}

	if len(inputs) > 3 && step.Inputs[3] >= 0 {
		wzp := inputs[3]
		if wzp.DataType != tensor.Invalid && wzp.DataType != Uint8 && wzp.DataType != Int8 {
			return info, fmt.Errorf("%w: ConvInteger w_zero_point dtype %v unsupported", graph.ErrUnsupported, wzp.DataType)
		}

		if wzp.DataType != tensor.Invalid && inputs[1].DataType != tensor.Invalid && wzp.DataType != inputs[1].DataType {
			return info, fmt.Errorf("%w: ConvInteger w_zero_point dtype %v differs from w dtype %v", graph.ErrInvalidModel, wzp.DataType, inputs[1].DataType)
		}

		if wzp.ShapeKnown {
			if len(wzp.Dimensions) > 1 {
				return info, fmt.Errorf("%w: ConvInteger w_zero_point must be scalar or 1D", graph.ErrInvalidModel)
			}

			if len(wzp.Dimensions) == 1 && wzp.Dimensions[0].Kind == graph.FixedDimension && wzp.Dimensions[0].Value != 1 {
				if inputs[1].ShapeKnown && len(inputs[1].Dimensions) > 0 && inputs[1].Dimensions[0].Kind == graph.FixedDimension && wzp.Dimensions[0].Value != inputs[1].Dimensions[0].Value {
					return info, fmt.Errorf("%w: ConvInteger w_zero_point length %d differs from output channels %d", graph.ErrInvalidModel, wzp.Dimensions[0].Value, inputs[1].Dimensions[0].Value)
				}
			}
		}
	}

	if info, err = inferCNN(node, step, inputs[:2]); err != nil {
		return info, err
	}

	info.DataType = Int32
	return info, nil
}

func inferArgMax(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	step.Axis = 0
	step.KeepDims = true
	step.SelectLastIndex = false
	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "axis":
			step.Axis = attribute.Int
		case "keepdims":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: ArgMax keepdims must be 0 or 1", graph.ErrInvalidModel)
			}

			step.KeepDims = attribute.Int == 1
		case "select_last_index":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: ArgMax select_last_index must be 0 or 1", graph.ErrInvalidModel)
			}

			step.SelectLastIndex = attribute.Int == 1
		}
	}

	info.DataType = tensor.Int64
	if !inputs[0].ShapeKnown {
		return info, nil
	}

	rank := len(inputs[0].Dimensions)
	if rank < 1 {
		return info, fmt.Errorf("%w: ArgMax input rank must be at least 1", graph.ErrInvalidModel)
	}

	var normAxis int
	if normAxis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
		return info, fmt.Errorf("%w: ArgMax axis: %w", graph.ErrInvalidModel, err)
	}

	axisDim := inputs[0].Dimensions[normAxis]
	if axisDim.Kind == graph.FixedDimension && axisDim.Value == 0 {
		return info, fmt.Errorf("%w: ArgMax cannot reduce zero-length axis %d", graph.ErrInvalidModel, normAxis)
	}

	info.ShapeKnown = true
	info.Dimensions = make([]graph.Dimension, 0, rank)
	for idx, dim := range inputs[0].Dimensions {
		if idx == normAxis {
			if step.KeepDims {
				info.Dimensions = append(info.Dimensions, fixed(1))
			}

			continue
		}

		info.Dimensions = append(info.Dimensions, dim)
	}

	return info, nil
}

func inferTopK(node graph.Node, step *Step, inputs []graph.ValueInfo, kValues []int64, kKnown bool) (outputs []graph.ValueInfo, err error) {
	if len(inputs) != 2 || len(step.Outputs) != 2 || step.Outputs[0] < 0 || step.Outputs[1] < 0 {
		return nil, fmt.Errorf("%w: TopK requires two inputs and two named outputs", graph.ErrInvalidModel)
	}

	step.Axis = -1
	step.TopKLargest = true
	step.TopKSorted = true
	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "axis":
			step.Axis = attribute.Int
		case "largest":
			if attribute.Int != 0 && attribute.Int != 1 {
				return nil, fmt.Errorf("%w: TopK largest must be 0 or 1", graph.ErrInvalidModel)
			}

			step.TopKLargest = attribute.Int == 1
		case "sorted":
			if attribute.Int != 0 && attribute.Int != 1 {
				return nil, fmt.Errorf("%w: TopK sorted must be 0 or 1", graph.ErrInvalidModel)
			}

			step.TopKSorted = attribute.Int == 1
		}
	}

	if inputs[1].ShapeKnown {
		if len(inputs[1].Dimensions) > 1 {
			return nil, fmt.Errorf("%w: TopK k input must be scalar or 1D, got rank %d", graph.ErrInvalidModel, len(inputs[1].Dimensions))
		}

		if len(inputs[1].Dimensions) == 1 && inputs[1].Dimensions[0].Kind == graph.FixedDimension && inputs[1].Dimensions[0].Value != 1 {
			return nil, fmt.Errorf("%w: TopK k input must have 1 element, got %d", graph.ErrInvalidModel, inputs[1].Dimensions[0].Value)
		}
	}

	var valInfo, idxInfo graph.ValueInfo
	valInfo.DataType = inputs[0].DataType
	idxInfo.DataType = tensor.Int64
	if !inputs[0].ShapeKnown {
		return []graph.ValueInfo{valInfo, idxInfo}, nil
	}

	rank := len(inputs[0].Dimensions)
	if rank < 1 {
		return nil, fmt.Errorf("%w: TopK input rank must be at least 1", graph.ErrInvalidModel)
	}

	var normAxis int
	if normAxis, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
		return nil, fmt.Errorf("%w: TopK axis: %w", graph.ErrInvalidModel, err)
	}

	valInfo.ShapeKnown = true
	idxInfo.ShapeKnown = true
	valInfo.Dimensions = slices.Clone(inputs[0].Dimensions)
	idxInfo.Dimensions = slices.Clone(inputs[0].Dimensions)
	if kKnown {
		if len(kValues) != 1 {
			return nil, fmt.Errorf("%w: TopK k must have 1 element, got %d", graph.ErrInvalidModel, len(kValues))
		}

		k := kValues[0]
		if k < 0 {
			return nil, fmt.Errorf("%w: TopK k=%d must be nonnegative", graph.ErrInvalidModel, k)
		}

		if dim := inputs[0].Dimensions[normAxis]; dim.Kind == graph.FixedDimension && k > dim.Value {
			return nil, fmt.Errorf("%w: TopK k=%d exceeds axis size %d", graph.ErrInvalidModel, k, dim.Value)
		}

		valInfo.Dimensions[normAxis] = fixed(k)
		idxInfo.Dimensions[normAxis] = fixed(k)
	} else {
		valInfo.Dimensions[normAxis] = graph.Dimension{Kind: graph.UnknownDimension}
		idxInfo.Dimensions[normAxis] = graph.Dimension{Kind: graph.UnknownDimension}
	}

	return []graph.ValueInfo{valInfo, idxInfo}, nil
}

func inferGatherElements(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if len(inputs) != 2 {
		return info, fmt.Errorf("%w: GatherElements requires data and indices inputs", graph.ErrInvalidModel)
	}

	step.Axis = 0
	for _, attribute := range node.Attributes {
		if attribute.Name == "axis" {
			step.Axis = attribute.Int
		}
	}

	info.DataType = inputs[0].DataType
	if inputs[0].ShapeKnown {
		rank := len(inputs[0].Dimensions)
		if rank < 1 {
			return info, fmt.Errorf("%w: GatherElements data rank must be at least 1", graph.ErrInvalidModel)
		}

		if _, err = tensor.NormalizeAxis(step.Axis, rank); err != nil {
			return info, fmt.Errorf("%w: GatherElements axis: %w", graph.ErrInvalidModel, err)
		}

		if inputs[1].ShapeKnown && len(inputs[1].Dimensions) != rank {
			return info, fmt.Errorf("%w: GatherElements data rank %d differs from indices rank %d", graph.ErrInvalidModel, rank, len(inputs[1].Dimensions))
		}
	}

	if inputs[1].ShapeKnown {
		info.ShapeKnown = true
		info.Dimensions = slices.Clone(inputs[1].Dimensions)
	}

	return info, nil
}

func inferGridSample(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if len(inputs) != 2 {
		return info, fmt.Errorf("%w: GridSample requires X and grid inputs", graph.ErrInvalidModel)
	}

	step.GridSampleAlignCorners = false
	step.GridSamplePaddingMode = "zeros"
	if step.SchemaVersion >= 20 {
		step.GridSampleMode = "linear"
	} else {
		step.GridSampleMode = "bilinear"
	}

	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "align_corners":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: GridSample align_corners must be 0 or 1", graph.ErrInvalidModel)
			}

			step.GridSampleAlignCorners = attribute.Int == 1
		case "mode":
			step.GridSampleMode = string(attribute.String)
		case "padding_mode":
			step.GridSamplePaddingMode = string(attribute.String)
		}
	}

	switch step.GridSampleMode {
	case "bilinear", "linear", "nearest", "bicubic":
	default:
		return info, fmt.Errorf("%w: GridSample unsupported mode %q", graph.ErrInvalidModel, step.GridSampleMode)
	}

	switch step.GridSamplePaddingMode {
	case "zeros", "border", "reflection":
	default:
		return info, fmt.Errorf("%w: GridSample unsupported padding_mode %q", graph.ErrInvalidModel, step.GridSamplePaddingMode)
	}

	info.DataType = inputs[0].DataType
	if inputs[0].ShapeKnown && len(inputs[0].Dimensions) != 4 {
		return info, fmt.Errorf("%w: GridSample input must be 4D", graph.ErrInvalidModel)
	}

	if inputs[1].ShapeKnown {
		if len(inputs[1].Dimensions) != 4 {
			return info, fmt.Errorf("%w: GridSample grid must be 4D", graph.ErrInvalidModel)
		}

		if last := inputs[1].Dimensions[3]; last.Kind == graph.FixedDimension && last.Value != 2 {
			return info, fmt.Errorf("%w: GridSample grid last dimension must be 2, got %d", graph.ErrInvalidModel, last.Value)
		}
	}

	if inputs[0].ShapeKnown && inputs[1].ShapeKnown {
		info.ShapeKnown = true
		info.Dimensions = []graph.Dimension{
			inputs[0].Dimensions[0],
			inputs[0].Dimensions[1],
			inputs[1].Dimensions[1],
			inputs[1].Dimensions[2],
		}
	}

	return info, nil
}

func inferEinsum(node graph.Node, step *Step, inputs []graph.ValueInfo) (info graph.ValueInfo, err error) {
	if len(inputs) < 1 {
		return info, fmt.Errorf("%w: Einsum requires at least one input", graph.ErrInvalidModel)
	}

	equationFound := false
	for _, attribute := range node.Attributes {
		if attribute.Name == "equation" {
			step.EinsumEquation = string(attribute.String)
			equationFound = true
		}
	}

	if !equationFound {
		return info, fmt.Errorf("%w: Einsum requires equation attribute", graph.ErrInvalidModel)
	}

	var spec EinsumSpec
	if spec, err = ParseEinsumEquation(step.EinsumEquation); err != nil {
		return info, err
	}

	if len(spec.Inputs) != len(inputs) {
		return info, fmt.Errorf("%w: Einsum equation expects %d inputs, got %d", graph.ErrInvalidModel, len(spec.Inputs), len(inputs))
	}

	for _, in := range inputs {
		if in.DataType != tensor.Invalid {
			if info.DataType == tensor.Invalid {
				info.DataType = in.DataType
			} else if info.DataType != in.DataType {
				return info, fmt.Errorf("%w: Einsum input dtypes differ (%v vs %v)", graph.ErrInvalidModel, info.DataType, in.DataType)
			}
		}
	}

	// Only resolve concrete output shape when every input shape is fully fixed.
	shapes := make([][]int64, len(inputs))
	allFixed := true
	for i, in := range inputs {
		if !in.ShapeKnown {
			allFixed = false
			break
		}

		shape := make([]int64, len(in.Dimensions))
		for j, dim := range in.Dimensions {
			if dim.Kind != graph.FixedDimension {
				allFixed = false
				break
			}

			shape[j] = dim.Value
		}

		if !allFixed {
			break
		}

		shapes[i] = shape
	}

	if allFixed {
		var resolved ResolvedEinsum
		if resolved, err = ResolveEinsum(step.EinsumEquation, shapes); err != nil {
			return info, err
		}

		info.ShapeKnown = true
		info.Dimensions = make([]graph.Dimension, len(resolved.OutShape))
		for i, dim := range resolved.OutShape {
			info.Dimensions[i] = fixed(dim)
		}
	}

	return info, nil
}
