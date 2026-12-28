package operators

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
)

// IsShapeOperator identifies the implemented shape and indexing handlers.
func IsShapeOperator(operator string) (shape bool) {
	switch operator {
	case "Shape", "Size", "Flatten", "Transpose", "Reshape", "Squeeze", "Unsqueeze", "Gather", "Concat", "Slice", "ConstantOfShape", "Cast", "Pad", "Expand", "Trilu", "Tile":
		return true
	}
	return false
}

// IsAxesInputReduce reports whether the reduction schema receives axes via
// optional input[1] instead of an axes attribute.
func IsAxesInputReduce(operator string, schemaVersion int64) (axesInput bool) {
	switch operator {
	case "ReduceSum":
		return schemaVersion >= 13
	case "ReduceMean", "ReduceMax", "ReduceMin":
		return schemaVersion >= 18
	}
	return false
}

// ReversePermutation resolves Transpose's omitted permutation.
func ReversePermutation(rank int) (permutation []int64) {
	permutation = make([]int64, rank)
	for axis := range permutation {
		permutation[axis] = int64(rank - axis - 1)
	}
	return permutation
}

// ValidatePermutation checks ONNX's full nonnegative permutation.
func ValidatePermutation(permutation []int64, rank int) (err error) {
	if len(permutation) != rank {
		return fmt.Errorf("%w: permutation length differs from rank", graph.ErrInvalidModel)
	}

	seen := make([]bool, rank)
	for _, axis := range permutation {
		if axis < 0 || axis >= int64(rank) || seen[int(axis)] {
			return fmt.Errorf("%w: invalid or duplicate permutation axis %d", graph.ErrInvalidModel, axis)
		}

		seen[int(axis)] = true
	}
	return nil
}

// NormalizeAxes checks duplicates after normalizing against the applicable rank.
func NormalizeAxes(axes []int64, rank int) (normalized []int, err error) {
	normalized = make([]int, len(axes))
	seen := make([]bool, rank)
	for index, axis := range axes {
		if normalized[index], err = tensor.NormalizeAxis(axis, rank); err != nil {
			return nil, fmt.Errorf("%w: axes: %w", graph.ErrInvalidModel, err)
		}

		if seen[normalized[index]] {
			return nil, fmt.Errorf("%w: duplicate normalized axis", graph.ErrInvalidModel)
		}

		seen[normalized[index]] = true
	}
	return normalized, nil
}

// ResolveReshape applies the original zero-copy and inferred-dimension rules.
func ResolveReshape(input, target []int64) (shape []int64, err error) {
	return ResolveReshapeMode(input, target, false)
}

// ResolveReshapeMode also applies the schema-14 literal-zero mode.
func ResolveReshapeMode(input, target []int64, allowZero bool) (shape []int64, err error) {
	inputs := []graph.ValueInfo{{ShapeKnown: true, Dimensions: make([]graph.Dimension, len(input))}, {}}
	for axis, value := range input {
		inputs[0].Dimensions[axis] = fixed(value)
	}
	step := Step{Operator: "Reshape", AllowZero: allowZero}
	planner := newShapePlanner(context.Background(), &step, inputs, target, true)
	var info graph.ValueInfo
	if info, err = planner.reshape(graph.ValueInfo{}); err != nil {
		return nil, err
	}

	shape = make([]int64, len(info.Dimensions))
	for axis, dimension := range info.Dimensions {
		shape[axis] = dimension.Value
	}
	return shape, nil
}

func fixed(value int64) (dimension graph.Dimension) {
	return graph.Dimension{Kind: graph.FixedDimension, Value: value}
}

func dimensionProduct(dimensions []graph.Dimension) (product graph.Dimension, err error) {
	product = fixed(1)
	// A known zero determines the count even with other unknown dimensions.
	for _, dimension := range dimensions {
		if dimension.Kind == graph.FixedDimension && dimension.Value == 0 {
			return fixed(0), nil
		}
	}
	for _, dimension := range dimensions {
		if dimension.Kind != graph.FixedDimension {
			return graph.Dimension{}, nil
		}

		if dimension.Value > math.MaxInt64/product.Value {
			return product, fmt.Errorf("%w: shape product overflow", graph.ErrInvalidModel)
		}

		product.Value *= dimension.Value
	}
	return product, nil
}

func validateRawAxes(axes []int64) (err error) {
	seen := make(map[int64]bool)
	for _, axis := range axes {
		if seen[axis] {
			return fmt.Errorf("%w: duplicate axis", graph.ErrInvalidModel)
		}

		seen[axis] = true
	}
	return nil
}

// ShapeRange resolves schema-15 slicing with clamping and overflow-safe indexing.
func ShapeRange(step Step, rank int) (start, end int) {
	limit := int64(rank)
	left, right := step.ShapeStart, step.ShapeEnd
	if !step.ShapeEndSet {
		right = limit
	}

	if left < 0 {
		left += limit
	}

	if right < 0 {
		right += limit
	}

	left, right = min(max(left, 0), limit), min(max(right, 0), limit)
	return int(left), int(max(left, right))
}

// ResolveSliceAxis resolves a single Slice-13 axis with overflow-safe clamping
// for math.MinInt64/math.MaxInt64 sentinels and negative-step reversal.
func ResolveSliceAxis(dim, start, end, step int64) (outDim, clampedStart int64) {
	if start < 0 {
		start += dim
	}

	if end < 0 {
		end += dim
	}

	if step > 0 {
		start = min(max(start, 0), dim)
		end = min(max(end, 0), dim)
		if start >= end {
			return 0, start
		}

		return 1 + (end-start-1)/step, start
	}

	if dim == 0 {
		return 0, 0
	}

	start = min(max(start, -1), dim-1)
	end = min(max(end, -1), dim-1)
	if start <= end {
		return 0, start
	}

	if step == math.MinInt64 {
		return 1, start
	}

	return 1 + (start-end-1)/(-step), start
}

// ResolveSplitSizes validates and resolves per-output axis extents for
// Split-13 (even division) and Split-18 (ceiling chunking with remainder).
func ResolveSplitSizes(dim int64, outputs int, schemaVersion int64, explicit []int64, hasSplit bool) (sizes []int64, err error) {
	if outputs <= 0 {
		return nil, fmt.Errorf("%w: Split requires at least one output", graph.ErrInvalidModel)
	}

	if hasSplit {
		if len(explicit) != outputs {
			return nil, fmt.Errorf("%w: Split input length %d differs from outputs %d", graph.ErrInvalidModel, len(explicit), outputs)
		}

		var sum int64
		sizes = make([]int64, outputs)
		for index, value := range explicit {
			if value < 0 {
				return nil, fmt.Errorf("%w: Split size %d must be nonnegative", graph.ErrInvalidModel, value)
			}

			if value > math.MaxInt64-sum {
				return nil, fmt.Errorf("%w: Split sizes overflow int64", graph.ErrInvalidModel)
			}

			sum += value
			sizes[index] = value
		}

		if sum != dim {
			return nil, fmt.Errorf("%w: Split sizes sum %d differs from axis size %d", graph.ErrInvalidModel, sum, dim)
		}

		return sizes, nil
	}

	numOutputs := int64(outputs)
	sizes = make([]int64, outputs)
	if schemaVersion < 18 {
		if dim%numOutputs != 0 {
			return nil, fmt.Errorf("%w: Split-13 axis size %d not divisible by %d", graph.ErrInvalidModel, dim, outputs)
		}

		chunk := dim / numOutputs
		for index := range sizes {
			sizes[index] = chunk
		}

		return sizes, nil
	}

	if dim == 0 {
		return sizes, nil
	}

	chunk := 1 + (dim-1)/numOutputs
	remaining := dim
	for index := range sizes {
		take := min(chunk, remaining)
		sizes[index] = take
		remaining -= take
	}

	return sizes, nil
}

// ResolvePadAxesAndAmounts validates pads/axes lengths and normalizes per-axis
// begin and end padding amounts for a tensor of the given rank.
func ResolvePadAxesAndAmounts(rank int, pads, axes []int64, hasAxes bool) (begins, ends []int64, err error) {
	if len(pads)%2 != 0 {
		return nil, nil, fmt.Errorf("%w: Pad pads length %d must be even", graph.ErrInvalidModel, len(pads))
	}

	begins = make([]int64, rank)
	ends = make([]int64, rank)
	if !hasAxes {
		if len(pads) != 2*rank {
			return nil, nil, fmt.Errorf("%w: Pad pads length %d differs from 2*rank %d", graph.ErrInvalidModel, len(pads), 2*rank)
		}

		copy(begins, pads[:rank])
		copy(ends, pads[rank:])
		return begins, ends, nil
	}

	k := len(axes)
	if len(pads) != 2*k {
		return nil, nil, fmt.Errorf("%w: Pad pads length %d differs from 2*len(axes) %d", graph.ErrInvalidModel, len(pads), 2*k)
	}

	var normAxes []int
	if normAxes, err = NormalizeAxes(axes, rank); err != nil {
		return nil, nil, err
	}

	for index, axis := range normAxes {
		begins[axis] = pads[index]
		ends[axis] = pads[k+index]
	}

	return begins, ends, nil
}

// ResolvePadAxis validates padding mode constraints and computes the output
// dimension dim + padBegin + padEnd with signed int64 overflow checking.
func ResolvePadAxis(dim, padBegin, padEnd int64, mode string) (outDim int64, err error) {
	if padBegin > 0 || padEnd > 0 {
		if mode == "edge" && dim == 0 {
			return 0, fmt.Errorf("%w: Pad edge mode requires nonzero dimension when padding", graph.ErrInvalidModel)
		}

		if mode == "reflect" && dim < 2 {
			return 0, fmt.Errorf("%w: Pad reflect mode requires dimension >= 2 when padding", graph.ErrInvalidModel)
		}
	}

	var (
		netPad int64
		ok     bool
	)

	if (padBegin >= 0 && padEnd < 0) || (padBegin < 0 && padEnd >= 0) {
		netPad = padBegin + padEnd
	} else {
		if netPad, ok = addInt64Checked(padBegin, padEnd); !ok {
			if padBegin < 0 {
				return 0, fmt.Errorf("%w: Pad output dimension must be nonnegative", graph.ErrInvalidModel)
			}

			return 0, fmt.Errorf("%w: Pad output dimension overflows int64", graph.ErrInvalidModel)
		}
	}

	if outDim, ok = addInt64Checked(dim, netPad); !ok {
		if netPad < 0 {
			return 0, fmt.Errorf("%w: Pad output dimension must be nonnegative", graph.ErrInvalidModel)
		}

		return 0, fmt.Errorf("%w: Pad output dimension overflows int64", graph.ErrInvalidModel)
	}

	if outDim < 0 {
		return 0, fmt.Errorf("%w: Pad output dimension %d must be nonnegative", graph.ErrInvalidModel, outDim)
	}

	return outDim, nil
}

// ResolveExpandShape computes NumPy-style multidirectional broadcast shape for Expand.
func ResolveExpandShape(left, target []int64) (shape []int64, err error) {
	for _, dim := range target {
		if dim < 0 {
			return nil, fmt.Errorf("%w: Expand shape dimension %d must be nonnegative", graph.ErrInvalidModel, dim)
		}
	}

	rank := max(len(left), len(target))
	shape = make([]int64, rank)
	for offset := 1; offset <= rank; offset++ {
		var (
			a int64 = 1
			b int64 = 1
		)

		if offset <= len(left) {
			a = left[len(left)-offset]
		}

		if offset <= len(target) {
			b = target[len(target)-offset]
		}

		switch {
		case a == b:
			shape[rank-offset] = a
		case a == 1:
			shape[rank-offset] = b
		case b == 1:
			shape[rank-offset] = a
		default:
			return nil, fmt.Errorf("%w: Expand incompatible broadcast dimensions %d and %d", graph.ErrInvalidModel, a, b)
		}
	}

	return shape, nil
}

// ResolveBroadcastShape computes NumPy-style multidirectional broadcast shape across all inputs.
func ResolveBroadcastShape(shapes ...[]int64) (shape []int64, err error) {
	rank := 0
	for _, s := range shapes {
		for _, dim := range s {
			if dim < 0 {
				return nil, fmt.Errorf("%w: negative shape dimension %d", graph.ErrInvalidModel, dim)
			}
		}

		if len(s) > rank {
			rank = len(s)
		}
	}

	shape = make([]int64, rank)
	for offset := 1; offset <= rank; offset++ {
		dim := int64(1)
		for _, s := range shapes {
			if offset > len(s) {
				continue
			}

			d := s[len(s)-offset]
			if d == 1 {
				continue
			}

			if dim == 1 {
				dim = d
			} else if dim != d {
				return nil, fmt.Errorf("%w: incompatible broadcast dimensions %d and %d", graph.ErrInvalidModel, dim, d)
			}
		}

		shape[rank-offset] = dim
	}

	return shape, nil
}

// ResolveRangeFloat32 computes and bounds the element count of a float32 Range.
func ResolveRangeFloat32(start, limit, delta float32, maxDim int64) (count int64, err error) {
	if math.IsNaN(float64(start)) || math.IsNaN(float64(limit)) || math.IsNaN(float64(delta)) {
		return 0, fmt.Errorf("%w: Range arguments must not be NaN", graph.ErrInvalidModel)
	}

	if delta == 0 {
		return 0, fmt.Errorf("%w: Range delta must be nonzero", graph.ErrInvalidModel)
	}

	if math.IsInf(float64(start), 0) || math.IsInf(float64(limit), 0) {
		return 0, fmt.Errorf("%w: Range start and limit must be finite", graph.ErrInvalidModel)
	}

	q := (float64(limit) - float64(start)) / float64(delta)
	if math.IsNaN(q) {
		return 0, fmt.Errorf("%w: Range element count is undefined", graph.ErrInvalidModel)
	}

	if q <= 0 {
		return 0, nil
	}

	if math.IsInf(q, 1) {
		return 0, fmt.Errorf("%w: Range output length overflows limit", graph.ErrLimit)
	}

	ceiled := math.Ceil(q)
	if ceiled > float64(maxDim) {
		return 0, fmt.Errorf("%w: Range output length exceeds limit %d", graph.ErrLimit, maxDim)
	}

	return int64(ceiled), nil
}

// ResolveRangeInt64 computes and bounds the exact element count of an int64 Range.
func ResolveRangeInt64(start, limit, delta int64, maxDim int64) (count int64, err error) {
	if delta == 0 {
		return 0, fmt.Errorf("%w: Range delta must be nonzero", graph.ErrInvalidModel)
	}

	var (
		diff uint64
		step uint64
	)

	if delta > 0 {
		if limit <= start {
			return 0, nil
		}

		diff = uint64(limit) - uint64(start)
		step = uint64(delta)
	} else {
		if limit >= start {
			return 0, nil
		}

		diff = uint64(start) - uint64(limit)
		step = uint64(-delta)
	}

	n := (diff-1)/step + 1
	if maxDim < 0 || n > uint64(maxDim) {
		return 0, fmt.Errorf("%w: Range output length %d exceeds limit %d", graph.ErrLimit, n, maxDim)
	}

	return int64(n), nil
}

func addInt64Checked(a, b int64) (sum int64, ok bool) {
	if b > 0 && a > math.MaxInt64-b {
		return 0, false
	}

	if b < 0 && a < math.MinInt64-b {
		return 0, false
	}

	return a + b, true
}

// ResizeGeometry holds resolved output dimensions, per-axis scales, and resized axis flags.
type ResizeGeometry struct {
	OutputShape []int64
	Scales      []float64
	Resized     []bool
}

// ResolveResizeAxes returns the normalized target axes for a Resize tensor of rank.
func ResolveResizeAxes(rank int, step Step) (axes []int, err error) {
	if rank < 1 {
		return nil, fmt.Errorf("%w: Resize input X must have rank >= 1", graph.ErrInvalidModel)
	}

	if !step.AxesSet {
		axes = make([]int, rank)
		for index := range axes {
			axes[index] = index
		}

		return axes, nil
	}

	if len(step.Axes) == 0 {
		return nil, fmt.Errorf("%w: Resize axes attribute must not be empty", graph.ErrInvalidModel)
	}

	return NormalizeAxes(step.Axes, rank)
}

// ResolveResizeGeometry validates Resize scales/sizes and computes the output shape
// and per-axis effective coordinate scales for a concrete input shape.
func ResolveResizeGeometry(
	inputShape []int64,
	step Step,
	scales []float32,
	hasScales bool,
	sizes []int64,
	hasSizes bool,
	maxDim int64,
) (geo ResizeGeometry, err error) {
	rank := len(inputShape)
	if rank < 1 {
		return geo, fmt.Errorf("%w: Resize input X must have rank >= 1", graph.ErrInvalidModel)
	}

	if hasScales == hasSizes {
		return geo, fmt.Errorf("%w: Resize requires exactly one non-empty scales or sizes input", graph.ErrInvalidModel)
	}

	var normAxes []int
	if normAxes, err = ResolveResizeAxes(rank, step); err != nil {
		return geo, err
	}

	geo.OutputShape = slices.Clone(inputShape)
	geo.Scales = make([]float64, rank)
	geo.Resized = make([]bool, rank)
	for axis := range geo.Scales {
		geo.Scales[axis] = 1.0
	}

	for _, axis := range normAxes {
		geo.Resized[axis] = true
	}

	if hasScales {
		if len(scales) != len(normAxes) {
			return geo, fmt.Errorf("%w: Resize scales length %d differs from target axis count %d", graph.ErrInvalidModel, len(scales), len(normAxes))
		}

		for index, axis := range normAxes {
			s := float64(scales[index])
			if math.IsNaN(s) || math.IsInf(s, 0) || s <= 0 {
				return geo, fmt.Errorf("%w: Resize scale[%d]=%v must be finite and positive", graph.ErrInvalidModel, index, scales[index])
			}

			scaled := math.Floor(float64(inputShape[axis]) * s)
			if math.IsNaN(scaled) || scaled < 0 {
				return geo, fmt.Errorf("%w: Resize output dimension invalid", graph.ErrInvalidModel)
			}

			if math.IsInf(scaled, 0) || scaled > float64(maxDim) {
				return geo, fmt.Errorf("%w: Resize output dimension exceeds limit %d", graph.ErrLimit, maxDim)
			}

			geo.OutputShape[axis] = int64(scaled)
			geo.Scales[axis] = s
		}

		return geo, nil
	}

	if len(sizes) != len(normAxes) {
		return geo, fmt.Errorf("%w: Resize sizes length %d differs from target axis count %d", graph.ErrInvalidModel, len(sizes), len(normAxes))
	}

	for index, axis := range normAxes {
		if sizes[index] < 0 {
			return geo, fmt.Errorf("%w: Resize size[%d]=%d must be nonnegative", graph.ErrInvalidModel, index, sizes[index])
		}

		if sizes[index] > maxDim {
			return geo, fmt.Errorf("%w: Resize size[%d]=%d exceeds limit %d", graph.ErrLimit, index, sizes[index], maxDim)
		}

		if inputShape[axis] == 0 && sizes[index] > 0 {
			return geo, fmt.Errorf("%w: Resize cannot resize zero-length axis %d to %d", graph.ErrInvalidModel, axis, sizes[index])
		}
	}

	policy := step.ResizeKeepAspectRatio
	if policy == "" || policy == "stretch" {
		for index, axis := range normAxes {
			geo.OutputShape[axis] = sizes[index]
			if inputShape[axis] > 0 {
				geo.Scales[axis] = float64(sizes[index]) / float64(inputShape[axis])
			}
		}

		return geo, nil
	}

	if policy != "not_larger" && policy != "not_smaller" {
		return geo, fmt.Errorf("%w: invalid Resize keep_aspect_ratio_policy %q", graph.ErrInvalidModel, policy)
	}

	var (
		hasRatio    bool
		commonScale float64
	)

	for index, axis := range normAxes {
		if inputShape[axis] == 0 {
			continue
		}

		ratio := float64(sizes[index]) / float64(inputShape[axis])
		if !hasRatio {
			commonScale = ratio
			hasRatio = true
		} else if policy == "not_larger" {
			commonScale = min(commonScale, ratio)
		} else {
			commonScale = max(commonScale, ratio)
		}
	}

	if !hasRatio {
		for _, axis := range normAxes {
			geo.OutputShape[axis] = 0
		}

		return geo, nil
	}

	for _, axis := range normAxes {
		if inputShape[axis] == 0 {
			geo.OutputShape[axis] = 0
			continue
		}

		outFloat := math.Round(commonScale * float64(inputShape[axis]))
		if outFloat > float64(maxDim) {
			return geo, fmt.Errorf("%w: Resize output dimension exceeds limit %d", graph.ErrLimit, maxDim)
		}

		geo.OutputShape[axis] = int64(outFloat)
		geo.Scales[axis] = commonScale
	}

	return geo, nil
}

// ResolveQDQAxis validates QuantizeLinear / DequantizeLinear scale shape against
// xShape and returns whether per-axis mode is active along with the normalized axis.
func ResolveQDQAxis(xShape, scaleShape []int64, step Step) (perAxis bool, axis int, err error) {
	if len(scaleShape) > 1 {
		return false, 0, fmt.Errorf("%w: %s scale must be scalar or rank 1", graph.ErrInvalidModel, step.Operator)
	}

	if len(scaleShape) == 0 || scaleShape[0] == 1 {
		return false, 0, nil
	}

	if step.SchemaVersion < 13 {
		return false, 0, fmt.Errorf("%w: %s-%d supports scalar scale only", graph.ErrInvalidModel, step.Operator, step.SchemaVersion)
	}

	if len(xShape) == 0 {
		return false, 0, fmt.Errorf("%w: %s per-axis requires input rank >= 1", graph.ErrInvalidModel, step.Operator)
	}

	if axis, err = tensor.NormalizeAxis(step.Axis, len(xShape)); err != nil {
		return false, 0, fmt.Errorf("%w: %s axis: %w", graph.ErrInvalidModel, step.Operator, err)
	}

	if scaleShape[0] != xShape[axis] {
		return false, 0, fmt.Errorf("%w: %s scale length %d differs from axis %d dimension %d", graph.ErrInvalidModel, step.Operator, scaleShape[0], axis, xShape[axis])
	}

	return true, axis, nil
}

// ResolveTileShape validates repeats against input and computes the tiled output shape.
func ResolveTileShape(input, repeats []int64) (shape []int64, err error) {
	if len(repeats) != len(input) {
		return nil, fmt.Errorf("%w: Tile repeats length %d differs from input rank %d", graph.ErrInvalidModel, len(repeats), len(input))
	}

	shape = make([]int64, len(input))
	for axis, dim := range input {
		rep := repeats[axis]
		if rep < 0 {
			return nil, fmt.Errorf("%w: Tile repeat %d at axis %d must be nonnegative", graph.ErrInvalidModel, rep, axis)
		}

		if rep == 0 || dim == 0 {
			shape[axis] = 0
			continue
		}

		if dim > math.MaxInt64/rep {
			return nil, fmt.Errorf("%w: Tile output dimension overflows int64 at axis %d", graph.ErrInvalidModel, axis)
		}

		shape[axis] = dim * rep
	}

	return shape, nil
}

// ResolveArgMaxShape validates axis and computes the ArgMax output shape and normalized axis.
func ResolveArgMaxShape(input []int64, axis int64, keepDims bool) (shape []int64, normAxis int, err error) {
	if len(input) < 1 {
		return nil, 0, fmt.Errorf("%w: ArgMax input rank must be at least 1", graph.ErrInvalidModel)
	}

	if normAxis, err = tensor.NormalizeAxis(axis, len(input)); err != nil {
		return nil, 0, fmt.Errorf("%w: ArgMax axis: %w", graph.ErrInvalidModel, err)
	}

	if input[normAxis] == 0 {
		return nil, 0, fmt.Errorf("%w: ArgMax cannot reduce zero-length axis %d", graph.ErrInvalidModel, normAxis)
	}

	shape = make([]int64, 0, len(input))
	for idx, dim := range input {
		if idx == normAxis {
			if keepDims {
				shape = append(shape, 1)
			}

			continue
		}

		shape = append(shape, dim)
	}

	return shape, normAxis, nil
}

// ResolveTopKShape validates axis and k and computes the TopK output shape and normalized axis.
func ResolveTopKShape(input []int64, axis int64, k int64) (shape []int64, normAxis int, err error) {
	if len(input) < 1 {
		return nil, 0, fmt.Errorf("%w: TopK input rank must be at least 1", graph.ErrInvalidModel)
	}

	if normAxis, err = tensor.NormalizeAxis(axis, len(input)); err != nil {
		return nil, 0, fmt.Errorf("%w: TopK axis: %w", graph.ErrInvalidModel, err)
	}

	if k < 0 || k > input[normAxis] {
		return nil, 0, fmt.Errorf("%w: TopK k=%d out of range [0, %d]", graph.ErrInvalidModel, k, input[normAxis])
	}

	shape = slices.Clone(input)
	shape[normAxis] = k
	return shape, normAxis, nil
}

// ResolveGatherElementsShape validates ranks and axis for GatherElements.
func ResolveGatherElementsShape(dataShape, indicesShape []int64, axis int64) (outShape []int64, normAxis int, err error) {
	if len(dataShape) < 1 {
		return nil, 0, fmt.Errorf("%w: GatherElements data rank must be at least 1", graph.ErrInvalidModel)
	}

	if len(dataShape) != len(indicesShape) {
		return nil, 0, fmt.Errorf("%w: GatherElements data rank %d differs from indices rank %d", graph.ErrInvalidModel, len(dataShape), len(indicesShape))
	}

	if normAxis, err = tensor.NormalizeAxis(axis, len(dataShape)); err != nil {
		return nil, 0, fmt.Errorf("%w: GatherElements axis: %w", graph.ErrInvalidModel, err)
	}

	return slices.Clone(indicesShape), normAxis, nil
}

// ResolveGridSampleShape validates 4D input and grid shapes for GridSample.
func ResolveGridSampleShape(xShape, gridShape []int64) (outShape []int64, err error) {
	if len(xShape) != 4 {
		return nil, fmt.Errorf("%w: GridSample input must be 4D [N, C, H_in, W_in], got rank %d", graph.ErrInvalidModel, len(xShape))
	}

	if len(gridShape) != 4 || gridShape[3] != 2 {
		return nil, fmt.Errorf("%w: GridSample grid must be 4D [N, H_out, W_out, 2], got %v", graph.ErrInvalidModel, gridShape)
	}

	if xShape[0] != gridShape[0] {
		return nil, fmt.Errorf("%w: GridSample batch mismatch (%d vs %d)", graph.ErrInvalidModel, xShape[0], gridShape[0])
	}

	return []int64{xShape[0], xShape[1], gridShape[1], gridShape[2]}, nil
}
