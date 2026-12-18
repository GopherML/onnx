package operators

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
)

func newShapePlanner(ctx context.Context, step *Step, inputs []graph.ValueInfo, values []int64, known bool) (out *shapePlanner) {
	var p shapePlanner
	p.ctx, p.step, p.inputs, p.values, p.known = ctx, step, inputs, values, known
	return &p
}

type sliceControl struct {
	values []int64
	known  bool
}

// shapePlanner infers metadata only. Known constants are inspected without
// evaluating nodes or constructing numerical output tensors at load time.
type shapePlanner struct {
	ctx         context.Context
	step        *Step
	inputs      []graph.ValueInfo
	values      []int64
	known       bool
	sliceInputs [4]sliceControl
	padPads     sliceControl
	padAxes     sliceControl
}

func (p *shapePlanner) infer(node graph.Node) (info graph.ValueInfo, err error) {
	if err = p.ctx.Err(); err != nil {
		return info, err
	}

	if node.Operator == "ConstantOfShape" {
		return p.constantOfShape(node)
	}

	if node.Operator == "Cast" {
		return p.cast(node)
	}

	if node.Operator == "Size" {
		info.DataType = tensor.Int64
		info.ShapeKnown = true
		return info, nil
	}

	if node.Operator == "Trilu" {
		return p.trilu(node)
	}

	p.step.Axis = 0
	if node.Operator == "Flatten" {
		p.step.Axis = 1
	}

	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "axis":
			p.step.Axis = attribute.Int
		case "allowzero":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: allowzero must be 0 or 1", graph.ErrInvalidModel)
			}

			p.step.AllowZero = attribute.Int == 1
		case "start":
			p.step.ShapeStart = attribute.Int
		case "end":
			p.step.ShapeEnd, p.step.ShapeEndSet = attribute.Int, true
		case "perm":
			p.step.Permutation, p.step.PermutationSet = slices.Clone(attribute.Ints), true
		case "axes":
			p.step.Axes, p.step.AxesSet = slices.Clone(attribute.Ints), true
		}
	}
	info.DataType = p.inputs[0].DataType
	if node.Operator == "Shape" {
		info.DataType, info.ShapeKnown = tensor.Int64, true
		info.Dimensions = []graph.Dimension{{}}
		if p.inputs[0].ShapeKnown {
			start, end := ShapeRange(*p.step, len(p.inputs[0].Dimensions))
			info.Dimensions[0] = fixed(int64(end - start))
		}

		return info, nil
	}

	if len(p.inputs) > 1 && node.Operator != "Concat" && node.Operator != "Slice" && node.Operator != "Trilu" && p.step.Inputs[1] >= 0 {
		index := p.inputs[1]
		if index.DataType != tensor.Invalid && index.DataType != tensor.Int64 {
			return info, fmt.Errorf("%w: %s input 1 must be int64", graph.ErrUnsupported, node.Operator)
		}

		if node.Operator != "Gather" && index.ShapeKnown && len(index.Dimensions) != 1 {
			return info, fmt.Errorf("%w: %s input 1 must have rank one", graph.ErrInvalidModel, node.Operator)
		}
	}

	switch node.Operator {
	case "Flatten":
		return p.flatten(info)
	case "Transpose":
		return p.transpose(info)
	case "Reshape":
		return p.reshape(info)
	case "Squeeze", "Unsqueeze":
		return p.squeeze(info)
	case "Gather":
		return p.gather(info)
	case "Concat":
		return p.concat(info)
	case "Slice":
		return p.slice(info)
	case "Pad":
		return p.pad(node, info)
	case "Expand":
		return p.expand(info)
	case "Tile":
		return p.tile(info)
	}
	return info, fmt.Errorf("%w: missing shape inference", graph.ErrUnsupported)
}

func (p *shapePlanner) flatten(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	info.ShapeKnown, info.Dimensions = true, make([]graph.Dimension, 2)
	if !p.inputs[0].ShapeKnown {
		return info, nil
	}

	rank, axis := int64(len(p.inputs[0].Dimensions)), p.step.Axis
	if axis < -rank || axis > rank {
		return info, fmt.Errorf("%w: Flatten split axis %d rank %d", graph.ErrInvalidModel, axis, rank)
	}

	if axis < 0 {
		axis += rank
	}

	if info.Dimensions[0], err = dimensionProduct(p.inputs[0].Dimensions[:int(axis)]); err != nil {
		return info, err
	}

	info.Dimensions[1], err = dimensionProduct(p.inputs[0].Dimensions[int(axis):])
	return info, err
}

func (p *shapePlanner) transpose(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	permutation := p.step.Permutation
	// Even without a known input rank an explicit permutation must be complete
	// and unique for the rank implied by its own length.
	if p.step.PermutationSet {
		if err = ValidatePermutation(permutation, len(permutation)); err != nil {
			return info, err
		}
	}

	if !p.inputs[0].ShapeKnown {
		if p.step.PermutationSet {
			info.ShapeKnown, info.Dimensions = true, make([]graph.Dimension, len(permutation))
		}

		return info, nil
	}

	rank := len(p.inputs[0].Dimensions)
	if !p.step.PermutationSet {
		permutation = ReversePermutation(rank)
	}

	if err = ValidatePermutation(permutation, rank); err != nil {
		return info, err
	}

	info.ShapeKnown, info.Dimensions = true, make([]graph.Dimension, rank)
	for axis, source := range permutation {
		info.Dimensions[axis] = p.inputs[0].Dimensions[int(source)]
	}
	return info, nil
}

func (p *shapePlanner) reshape(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	if !p.known {
		shape := p.inputs[1]
		if shape.ShapeKnown && len(shape.Dimensions) == 1 && shape.Dimensions[0].Kind == graph.FixedDimension {
			info.ShapeKnown, info.Dimensions = true, make([]graph.Dimension, int(shape.Dimensions[0].Value))
		}

		return info, nil
	}

	info.ShapeKnown, info.Dimensions = true, make([]graph.Dimension, len(p.values))
	inferred := -1
	for axis, value := range p.values {
		switch {
		case value < -1:
			return info, fmt.Errorf("%w: Reshape dimension %d", graph.ErrInvalidModel, value)
		case value == -1:
			if inferred >= 0 {
				return info, fmt.Errorf("%w: multiple inferred Reshape dimensions", graph.ErrInvalidModel)
			}

			inferred = axis
		case value == 0:
			if p.step.AllowZero {
				info.Dimensions[axis] = fixed(0)
				continue
			}

			if p.inputs[0].ShapeKnown {
				if axis >= len(p.inputs[0].Dimensions) {
					return info, fmt.Errorf("%w: Reshape zero axis exceeds input rank", graph.ErrInvalidModel)
				}

				info.Dimensions[axis] = p.inputs[0].Dimensions[axis]
			}
		default:
			info.Dimensions[axis] = fixed(value)
		}
	}
	if p.step.AllowZero && inferred >= 0 {
		for _, value := range p.values {
			if value == 0 {
				return info, fmt.Errorf("%w: allowzero=1 forbids zero with an inferred dimension", graph.ErrInvalidModel)
			}
		}
	}

	productDimensions := slices.Clone(info.Dimensions)
	if inferred >= 0 {
		productDimensions[inferred] = fixed(1)
	}

	var product graph.Dimension
	if product, err = dimensionProduct(productDimensions); err != nil {
		return info, err
	}

	if inferred >= 0 && product.Kind == graph.FixedDimension && product.Value == 0 {
		return info, fmt.Errorf("%w: ambiguous zero-product Reshape inference", graph.ErrInvalidModel)
	}

	if !p.inputs[0].ShapeKnown {
		return info, nil
	}

	var count graph.Dimension
	if count, err = dimensionProduct(p.inputs[0].Dimensions); err != nil {
		return info, err
	}

	if count.Kind != graph.FixedDimension || product.Kind != graph.FixedDimension {
		return info, nil
	}

	if inferred >= 0 {
		if count.Value%product.Value != 0 {
			return info, fmt.Errorf("%w: Reshape inferred count is not integral", graph.ErrInvalidModel)
		}

		info.Dimensions[inferred] = fixed(count.Value / product.Value)
	} else if count.Value != product.Value {
		return info, fmt.Errorf("%w: Reshape element counts differ", graph.ErrInvalidModel)
	}

	return info, nil
}

func (p *shapePlanner) squeeze(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	omitted := len(p.step.Inputs) == 1 || p.step.Inputs[1] < 0
	axesValues := p.values
	axesKnown := p.known
	if p.step.SchemaVersion < 13 {
		omitted = !p.step.AxesSet
		axesValues = p.step.Axes
		axesKnown = p.step.AxesSet
	}

	if !p.inputs[0].ShapeKnown {
		if axesKnown {
			if err = validateRawAxes(axesValues); err != nil {
				return info, err
			}
		}

		return info, nil
	}

	dimensions := p.inputs[0].Dimensions
	if omitted {
		for _, dimension := range dimensions {
			if dimension.Kind != graph.FixedDimension {
				return info, nil
			}

			if dimension.Value != 1 {
				info.Dimensions = append(info.Dimensions, dimension)
			}
		}
		info.ShapeKnown = true
		return info, nil
	}

	if !axesKnown {
		return info, nil
	}

	rank := len(dimensions)
	if p.step.Operator == "Unsqueeze" {
		rank += len(axesValues)
	}

	var axes []int
	if axes, err = NormalizeAxes(axesValues, rank); err != nil {
		return info, err
	}

	selected := make([]bool, rank)
	for _, axis := range axes {
		selected[axis] = true
		if p.step.Operator == "Squeeze" && dimensions[axis].Kind == graph.FixedDimension && dimensions[axis].Value != 1 {
			return info, fmt.Errorf("%w: Squeeze selected nonunit axis %d", graph.ErrInvalidModel, axis)
		}
	}
	inputAxis := 0
	for axis := 0; axis < rank; axis++ {
		if p.step.Operator == "Unsqueeze" && selected[axis] {
			info.Dimensions = append(info.Dimensions, fixed(1))
			continue
		}

		if p.step.Operator == "Unsqueeze" || !selected[axis] {
			info.Dimensions = append(info.Dimensions, dimensions[inputAxis])
		}

		inputAxis++
	}
	info.ShapeKnown = true
	return info, nil
}

func (p *shapePlanner) gather(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	if !p.inputs[0].ShapeKnown {
		return info, nil
	}

	var axis int
	if axis, err = tensor.NormalizeAxis(p.step.Axis, len(p.inputs[0].Dimensions)); err != nil {
		return info, fmt.Errorf("%w: Gather axis: %w", graph.ErrInvalidModel, err)
	}

	dimension := p.inputs[0].Dimensions[axis]
	if p.known && dimension.Kind == graph.FixedDimension {
		for position, index := range p.values {
			if position%1024 == 0 {
				if err = p.ctx.Err(); err != nil {
					return info, err
				}
			}

			if index < -dimension.Value || index >= dimension.Value {
				return info, fmt.Errorf("%w: Gather index %d dimension %d", graph.ErrInvalidModel, index, dimension.Value)
			}
		}
	}

	if !p.inputs[1].ShapeKnown {
		return info, nil
	}

	info.ShapeKnown = true
	info.Dimensions = append(info.Dimensions, p.inputs[0].Dimensions[:axis]...)
	info.Dimensions = append(info.Dimensions, p.inputs[1].Dimensions...)
	info.Dimensions = append(info.Dimensions, p.inputs[0].Dimensions[axis+1:]...)
	return info, nil
}

func (p *shapePlanner) concat(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	var reference *graph.ValueInfo
	for index := range p.inputs {
		if err = p.ctx.Err(); err != nil {
			return info, err
		}

		input := &p.inputs[index]
		if input.DataType != tensor.Invalid {
			if info.DataType != tensor.Invalid && info.DataType != input.DataType {
				return info, fmt.Errorf("%w: Concat input types differ", graph.ErrInvalidModel)
			}

			info.DataType = input.DataType
		}

		if input.ShapeKnown && reference == nil {
			reference = input
		}
	}
	if reference == nil {
		return info, nil
	}

	var axis int
	if axis, err = tensor.NormalizeAxis(p.step.Axis, len(reference.Dimensions)); err != nil {
		return info, fmt.Errorf("%w: Concat axis: %w", graph.ErrInvalidModel, err)
	}

	info.ShapeKnown, info.Dimensions = true, slices.Clone(reference.Dimensions)
	info.Dimensions[axis] = fixed(0)
	for _, input := range p.inputs {
		if err = p.ctx.Err(); err != nil {
			return info, err
		}

		if !input.ShapeKnown {
			info.Dimensions[axis] = graph.Dimension{}
			continue
		}

		if len(input.Dimensions) != len(info.Dimensions) {
			return info, fmt.Errorf("%w: Concat ranks differ", graph.ErrInvalidModel)
		}

		for position, dimension := range input.Dimensions {
			current := info.Dimensions[position]
			if position != axis {
				if current.Kind == graph.FixedDimension && dimension.Kind == graph.FixedDimension && current.Value != dimension.Value {
					return info, fmt.Errorf("%w: Concat non-axis dimensions differ", graph.ErrInvalidModel)
				}

				if dimension.Kind == graph.FixedDimension {
					info.Dimensions[position] = dimension
				}

				continue
			}

			if current.Kind != graph.FixedDimension || dimension.Kind != graph.FixedDimension {
				info.Dimensions[position] = graph.Dimension{}
				continue
			}

			if dimension.Value > math.MaxInt64-current.Value {
				return info, fmt.Errorf("%w: Concat axis sum overflow", graph.ErrInvalidModel)
			}

			info.Dimensions[position] = fixed(current.Value + dimension.Value)
		}
	}
	return info, nil
}

func (p *shapePlanner) constantOfShape(node graph.Node) (out graph.ValueInfo, err error) {
	p.step.FillType = tensor.Float32
	p.step.FillFloat32 = 0
	p.step.FillInt64 = 0
	p.step.FillBool = false
	p.step.FillInt32 = 0
	p.step.FillFloat16 = 0
	for _, attribute := range node.Attributes {
		if attribute.Name != "value" {
			continue
		}

		if attribute.Tensor == nil {
			return out, fmt.Errorf("%w: ConstantOfShape value requires dense tensor", graph.ErrInvalidModel)
		}

		dt := attribute.Tensor.DataType()
		if dt != tensor.Float32 && dt != tensor.Int64 && dt != Bool && dt != Int32 && dt != Float16 {
			return out, fmt.Errorf("%w: ConstantOfShape value type %v unsupported", graph.ErrInvalidModel, dt)
		}

		if attribute.Tensor.Len() != 1 {
			return out, fmt.Errorf("%w: ConstantOfShape value tensor must have length 1", graph.ErrInvalidModel)
		}

		p.step.FillType = dt
		switch dt {
		case tensor.Float32:
			var vals []float32
			if vals, err = attribute.Tensor.Float32Values(); err != nil {
				return out, err
			}

			p.step.FillFloat32 = vals[0]
		case tensor.Int64:
			var vals []int64
			if vals, err = attribute.Tensor.Int64Values(); err != nil {
				return out, err
			}

			p.step.FillInt64 = vals[0]
		case Bool:
			var vals []bool
			if vals, err = attribute.Tensor.BoolValues(); err != nil {
				return out, err
			}

			p.step.FillBool = vals[0]
		case Int32:
			var vals []int32
			if vals, err = attribute.Tensor.Int32Values(); err != nil {
				return out, err
			}

			p.step.FillInt32 = vals[0]
		case Float16:
			var vals []uint16
			if vals, err = attribute.Tensor.Float16Values(); err != nil {
				return out, err
			}

			p.step.FillFloat16 = vals[0]
		}
	}

	out.DataType = p.step.FillType
	if p.inputs[0].DataType != tensor.Invalid && p.inputs[0].DataType != tensor.Int64 {
		return out, fmt.Errorf("%w: ConstantOfShape input must be int64", graph.ErrInvalidModel)
	}

	if p.inputs[0].ShapeKnown && len(p.inputs[0].Dimensions) != 1 {
		return out, fmt.Errorf("%w: ConstantOfShape input must have rank one", graph.ErrInvalidModel)
	}

	if !p.known {
		if p.inputs[0].ShapeKnown && p.inputs[0].Dimensions[0].Kind == graph.FixedDimension {
			count := p.inputs[0].Dimensions[0].Value
			if count < 0 {
				return out, fmt.Errorf("%w: ConstantOfShape shape length %d must be nonnegative", graph.ErrInvalidModel, count)
			}

			out.ShapeKnown = true
			out.Dimensions = make([]graph.Dimension, int(count))
		}

		return out, nil
	}

	out.ShapeKnown = true
	out.Dimensions = make([]graph.Dimension, len(p.values))
	for axis, size := range p.values {
		if size < 0 {
			return out, fmt.Errorf("%w: ConstantOfShape dimension %d must be nonnegative", graph.ErrInvalidModel, size)
		}

		out.Dimensions[axis] = fixed(size)
	}

	return out, nil
}

func (p *shapePlanner) slice(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	if p.inputs[0].ShapeKnown && len(p.inputs[0].Dimensions) == 0 {
		return info, fmt.Errorf("%w: Slice data rank must be at least 1", graph.ErrInvalidModel)
	}

	var (
		k      int64
		kKnown bool
	)

	for slot := 1; slot < len(p.inputs); slot++ {
		if p.step.Inputs[slot] < 0 {
			continue
		}

		ctrl := p.inputs[slot]
		if ctrl.DataType != tensor.Invalid && ctrl.DataType != tensor.Int64 {
			return info, fmt.Errorf("%w: Slice input %d must be int64", graph.ErrInvalidModel, slot)
		}

		if ctrl.ShapeKnown {
			if len(ctrl.Dimensions) != 1 {
				return info, fmt.Errorf("%w: Slice input %d must have rank one", graph.ErrInvalidModel, slot)
			}

			if ctrl.Dimensions[0].Kind == graph.FixedDimension {
				length := ctrl.Dimensions[0].Value
				if kKnown && length != k {
					return info, fmt.Errorf("%w: Slice control input lengths differ (%d vs %d)", graph.ErrInvalidModel, length, k)
				}

				k, kKnown = length, true
			}
		}

		sc := p.sliceInputs[slot-1]
		if sc.known {
			length := int64(len(sc.values))
			if kKnown && length != k {
				return info, fmt.Errorf("%w: Slice control input lengths differ (%d vs %d)", graph.ErrInvalidModel, length, k)
			}

			k, kKnown = length, true
		}
	}

	hasAxes := len(p.step.Inputs) > 3 && p.step.Inputs[3] >= 0
	hasSteps := len(p.step.Inputs) > 4 && p.step.Inputs[4] >= 0
	starts := p.sliceInputs[0]
	ends := p.sliceInputs[1]
	axes := p.sliceInputs[2]
	steps := p.sliceInputs[3]

	if hasSteps && steps.known {
		for _, s := range steps.values {
			if s == 0 {
				return info, fmt.Errorf("%w: Slice step must be nonzero", graph.ErrInvalidModel)
			}
		}
	}

	if !p.inputs[0].ShapeKnown {
		if hasAxes && axes.known {
			if err = validateRawAxes(axes.values); err != nil {
				return info, err
			}
		}

		return info, nil
	}

	rank := len(p.inputs[0].Dimensions)
	info.ShapeKnown = true
	info.Dimensions = make([]graph.Dimension, rank)

	if kKnown && k > int64(rank) {
		return info, fmt.Errorf("%w: Slice slice count %d exceeds data rank %d", graph.ErrInvalidModel, k, rank)
	}

	var normAxes []int
	if !hasAxes {
		if !kKnown {
			return info, nil
		}

		normAxes = make([]int, int(k))
		for i := range normAxes {
			normAxes[i] = i
		}
	} else if axes.known {
		if normAxes, err = NormalizeAxes(axes.values, rank); err != nil {
			return info, err
		}
	} else {
		return info, nil
	}

	sliced := make([]bool, rank)
	for _, axis := range normAxes {
		sliced[axis] = true
	}

	for axis := 0; axis < rank; axis++ {
		if !sliced[axis] {
			info.Dimensions[axis] = p.inputs[0].Dimensions[axis]
		}
	}

	if !starts.known || !ends.known || (hasSteps && !steps.known) {
		return info, nil
	}

	for i, axis := range normAxes {
		inDim := p.inputs[0].Dimensions[axis]
		if inDim.Kind != graph.FixedDimension {
			continue
		}

		stepVal := int64(1)
		if hasSteps {
			stepVal = steps.values[i]
		}

		outDim, _ := ResolveSliceAxis(inDim.Value, starts.values[i], ends.values[i], stepVal)
		info.Dimensions[axis] = fixed(outDim)
	}

	return info, nil
}

func (p *shapePlanner) cast(node graph.Node) (info graph.ValueInfo, err error) {
	var (
		to    int64
		toSet bool
	)

	p.step.CastSaturate = true
	for _, attribute := range node.Attributes {
		switch attribute.Name {
		case "to":
			to, toSet = attribute.Int, true
		case "saturate":
			if attribute.Int != 0 && attribute.Int != 1 {
				return info, fmt.Errorf("%w: Cast saturate must be 0 or 1", graph.ErrInvalidModel)
			}

			p.step.CastSaturate = attribute.Int == 1
		}
	}

	if !toSet {
		return info, fmt.Errorf("%w: Cast requires to attribute", graph.ErrInvalidModel)
	}

	switch to {
	case 1:
		p.step.CastTo = tensor.Float32
	case 2:
		p.step.CastTo = Uint8
	case 3:
		p.step.CastTo = Int8
	case 6:
		p.step.CastTo = Int32
	case 7:
		p.step.CastTo = tensor.Int64
	case 9:
		p.step.CastTo = Bool
	case 10:
		p.step.CastTo = Float16
	default:
		if to <= 0 {
			return info, fmt.Errorf("%w: Cast to %d must be positive TensorProto.DataType", graph.ErrInvalidModel, to)
		}

		return info, fmt.Errorf("%w: Cast target type %d unsupported", graph.ErrUnsupported, to)
	}

	info.DataType = p.step.CastTo
	info.ShapeKnown = p.inputs[0].ShapeKnown
	info.Dimensions = slices.Clone(p.inputs[0].Dimensions)
	return info, nil
}

func (p *shapePlanner) pad(node graph.Node, info graph.ValueInfo) (out graph.ValueInfo, err error) {
	p.step.PadMode = "constant"
	for _, attribute := range node.Attributes {
		if attribute.Name != "mode" {
			continue
		}

		mode := string(attribute.String)
		switch mode {
		case "constant", "reflect", "edge":
			p.step.PadMode = mode
		case "wrap":
			return info, fmt.Errorf("%w: Pad mode %q unsupported", graph.ErrUnsupported, mode)
		default:
			return info, fmt.Errorf("%w: invalid Pad mode %q", graph.ErrInvalidModel, mode)
		}
	}

	if len(p.inputs) > 2 && p.step.Inputs[2] >= 0 {
		cv := p.inputs[2]
		if cv.DataType != tensor.Invalid && info.DataType != tensor.Invalid && cv.DataType != info.DataType {
			return info, fmt.Errorf("%w: Pad constant_value type %v differs from data type %v", graph.ErrInvalidModel, cv.DataType, info.DataType)
		}

		if cv.ShapeKnown && len(cv.Dimensions) != 0 {
			return info, fmt.Errorf("%w: Pad constant_value must be rank-0 scalar", graph.ErrInvalidModel)
		}
	}

	hasAxes := len(p.inputs) > 3 && p.step.Inputs[3] >= 0
	if hasAxes {
		ax := p.inputs[3]
		if ax.DataType != tensor.Invalid && ax.DataType != tensor.Int64 {
			return info, fmt.Errorf("%w: Pad axes input must be int64", graph.ErrUnsupported)
		}

		if ax.ShapeKnown && len(ax.Dimensions) != 1 {
			return info, fmt.Errorf("%w: Pad axes input must have rank one", graph.ErrInvalidModel)
		}
	}

	var (
		padsLen      int64
		padsLenKnown bool
		axesLen      int64
		axesLenKnown bool
	)

	if p.inputs[1].ShapeKnown && len(p.inputs[1].Dimensions) == 1 && p.inputs[1].Dimensions[0].Kind == graph.FixedDimension {
		padsLen, padsLenKnown = p.inputs[1].Dimensions[0].Value, true
	} else if p.padPads.known {
		padsLen, padsLenKnown = int64(len(p.padPads.values)), true
	}

	if padsLenKnown && padsLen%2 != 0 {
		return info, fmt.Errorf("%w: Pad pads length %d must be even", graph.ErrInvalidModel, padsLen)
	}

	if hasAxes {
		if p.inputs[3].ShapeKnown && len(p.inputs[3].Dimensions) == 1 && p.inputs[3].Dimensions[0].Kind == graph.FixedDimension {
			axesLen, axesLenKnown = p.inputs[3].Dimensions[0].Value, true
		} else if p.padAxes.known {
			axesLen, axesLenKnown = int64(len(p.padAxes.values)), true
		}

		if padsLenKnown && axesLenKnown && padsLen != 2*axesLen {
			return info, fmt.Errorf("%w: Pad pads length %d differs from 2*len(axes) %d", graph.ErrInvalidModel, padsLen, 2*axesLen)
		}
	}

	if !p.inputs[0].ShapeKnown {
		if hasAxes && p.padAxes.known {
			if err = validateRawAxes(p.padAxes.values); err != nil {
				return info, err
			}
		}

		return info, nil
	}

	rank := len(p.inputs[0].Dimensions)
	info.ShapeKnown = true
	info.Dimensions = make([]graph.Dimension, rank)

	if !hasAxes && padsLenKnown && padsLen != 2*int64(rank) {
		return info, fmt.Errorf("%w: Pad pads length %d differs from 2*rank %d", graph.ErrInvalidModel, padsLen, 2*rank)
	}

	if hasAxes && p.padAxes.known {
		var normAxes []int
		if normAxes, err = NormalizeAxes(p.padAxes.values, rank); err != nil {
			return info, err
		}

		if !p.padPads.known {
			padded := make([]bool, rank)
			for _, axis := range normAxes {
				padded[axis] = true
			}

			for axis := 0; axis < rank; axis++ {
				if !padded[axis] {
					info.Dimensions[axis] = p.inputs[0].Dimensions[axis]
				}
			}

			return info, nil
		}
	}

	if !p.padPads.known || (hasAxes && !p.padAxes.known) {
		return info, nil
	}

	var (
		begins []int64
		ends   []int64
	)

	if begins, ends, err = ResolvePadAxesAndAmounts(rank, p.padPads.values, p.padAxes.values, hasAxes); err != nil {
		return info, err
	}

	for axis := 0; axis < rank; axis++ {
		inDim := p.inputs[0].Dimensions[axis]
		if inDim.Kind == graph.FixedDimension {
			var outDim int64
			if outDim, err = ResolvePadAxis(inDim.Value, begins[axis], ends[axis], p.step.PadMode); err != nil {
				return info, err
			}

			info.Dimensions[axis] = fixed(outDim)
		} else if begins[axis] == 0 && ends[axis] == 0 {
			info.Dimensions[axis] = inDim
		}
	}

	return info, nil
}

func (p *shapePlanner) expand(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	if p.known {
		for _, value := range p.values {
			if value < 0 {
				return info, fmt.Errorf("%w: Expand shape dimension %d must be nonnegative", graph.ErrInvalidModel, value)
			}
		}

		if !p.inputs[0].ShapeKnown {
			return info, nil
		}

		target := make([]graph.Dimension, len(p.values))
		for axis, value := range p.values {
			target[axis] = fixed(value)
		}

		info.ShapeKnown = true
		info.Dimensions, err = broadcastDimensions(p.inputs[0].Dimensions, target)
		return info, err
	}

	if p.inputs[0].ShapeKnown && p.inputs[1].ShapeKnown && len(p.inputs[1].Dimensions) == 1 && p.inputs[1].Dimensions[0].Kind == graph.FixedDimension {
		targetRank := int(p.inputs[1].Dimensions[0].Value)
		info.ShapeKnown = true
		info.Dimensions = make([]graph.Dimension, max(len(p.inputs[0].Dimensions), targetRank))
	}

	return info, nil
}

func (p *shapePlanner) tile(info graph.ValueInfo) (out graph.ValueInfo, err error) {
	if p.known {
		for axis, rep := range p.values {
			if rep < 0 {
				return info, fmt.Errorf("%w: Tile repeat %d at axis %d must be nonnegative", graph.ErrInvalidModel, rep, axis)
			}
		}

		if p.inputs[0].ShapeKnown && len(p.values) != len(p.inputs[0].Dimensions) {
			return info, fmt.Errorf("%w: Tile repeats length %d differs from input rank %d", graph.ErrInvalidModel, len(p.values), len(p.inputs[0].Dimensions))
		}

		info.ShapeKnown = true
		info.Dimensions = make([]graph.Dimension, len(p.values))
		for axis, rep := range p.values {
			if rep == 0 {
				info.Dimensions[axis] = fixed(0)
				continue
			}

			if !p.inputs[0].ShapeKnown {
				continue
			}

			inDim := p.inputs[0].Dimensions[axis]
			if inDim.Kind == graph.FixedDimension {
				if inDim.Value == 0 {
					info.Dimensions[axis] = fixed(0)
					continue
				}

				if rep > math.MaxInt64/inDim.Value {
					return info, fmt.Errorf("%w: Tile output dimension overflows int64 at axis %d", graph.ErrInvalidModel, axis)
				}

				info.Dimensions[axis] = fixed(inDim.Value * rep)
			} else if rep == 1 {
				info.Dimensions[axis] = inDim
			}
		}

		return info, nil
	}

	if p.inputs[0].ShapeKnown {
		if p.inputs[1].ShapeKnown && len(p.inputs[1].Dimensions) == 1 && p.inputs[1].Dimensions[0].Kind == graph.FixedDimension {
			if p.inputs[1].Dimensions[0].Value != int64(len(p.inputs[0].Dimensions)) {
				return info, fmt.Errorf("%w: Tile repeats length %d differs from input rank %d", graph.ErrInvalidModel, p.inputs[1].Dimensions[0].Value, len(p.inputs[0].Dimensions))
			}
		}

		info.ShapeKnown = true
		info.Dimensions = make([]graph.Dimension, len(p.inputs[0].Dimensions))
		for axis, dim := range p.inputs[0].Dimensions {
			if dim.Kind == graph.FixedDimension && dim.Value == 0 {
				info.Dimensions[axis] = fixed(0)
			}
		}

		return info, nil
	}

	if p.inputs[1].ShapeKnown && len(p.inputs[1].Dimensions) == 1 && p.inputs[1].Dimensions[0].Kind == graph.FixedDimension {
		info.ShapeKnown = true
		info.Dimensions = make([]graph.Dimension, int(p.inputs[1].Dimensions[0].Value))
	}

	return info, nil
}

func (p *shapePlanner) trilu(node graph.Node) (info graph.ValueInfo, err error) {
	p.step.TriluUpper = true
	for _, attribute := range node.Attributes {
		if attribute.Name != "upper" {
			continue
		}

		if attribute.Int != 0 && attribute.Int != 1 {
			return info, fmt.Errorf("%w: Trilu upper must be 0 or 1", graph.ErrInvalidModel)
		}

		p.step.TriluUpper = attribute.Int == 1
	}

	if p.inputs[0].ShapeKnown && len(p.inputs[0].Dimensions) < 2 {
		return info, fmt.Errorf("%w: Trilu input rank %d must be at least 2", graph.ErrInvalidModel, len(p.inputs[0].Dimensions))
	}

	if len(p.inputs) > 1 && p.step.Inputs[1] >= 0 {
		kInfo := p.inputs[1]
		if kInfo.DataType != tensor.Invalid && kInfo.DataType != tensor.Int64 {
			return info, fmt.Errorf("%w: Trilu k input must be int64", graph.ErrInvalidModel)
		}

		if kInfo.ShapeKnown && len(kInfo.Dimensions) != 0 {
			return info, fmt.Errorf("%w: Trilu k input must be rank-0 scalar", graph.ErrInvalidModel)
		}
	}

	info.DataType = p.inputs[0].DataType
	info.ShapeKnown = p.inputs[0].ShapeKnown
	info.Dimensions = slices.Clone(p.inputs[0].Dimensions)
	return info, nil
}
