package onnx

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newResizeCall(step operators.Step, inputs []*tensor.Tensor, limits Limits) (out *resizeCall, err error) {
	if len(inputs) == 0 || inputs[0] == nil {
		return nil, fmt.Errorf("%w: Resize requires input X", ErrInvalidModel)
	}

	if inputs[0].DataType() != Float32 {
		return nil, fmt.Errorf("%w: Resize input X must be float32", ErrInvalidModel)
	}

	inShape := inputs[0].Shape()
	if len(inShape) == 0 {
		return nil, fmt.Errorf("%w: Resize input X must have rank >= 1", ErrInvalidModel)
	}

	if len(inputs) > 1 && inputs[1] != nil {
		if inputs[1].DataType() != Float32 {
			return nil, fmt.Errorf("%w: Resize roi input must be float32", ErrInvalidModel)
		}

		if inputs[1].Rank() != 1 {
			return nil, fmt.Errorf("%w: Resize roi input must have rank 1", ErrInvalidModel)
		}

		if inputs[1].Len() > 0 && step.ResizeCoordMode != "tf_crop_and_resize" {
			return nil, fmt.Errorf("%w: Resize non-empty roi is only valid with tf_crop_and_resize", ErrInvalidModel)
		}
	}

	var (
		hasScales  bool
		scalesVals []float32
		hasSizes   bool
		sizesVals  []int64
	)

	if len(inputs) > 2 && inputs[2] != nil {
		if inputs[2].DataType() != Float32 {
			return nil, fmt.Errorf("%w: Resize scales input must be float32", ErrInvalidModel)
		}

		if inputs[2].Rank() != 1 {
			return nil, fmt.Errorf("%w: Resize scales input must have rank 1", ErrInvalidModel)
		}

		if inputs[2].Len() > 0 {
			if inputs[2].ByteSize() > limits.MaxTensorBytes {
				return nil, fmt.Errorf("%w: Resize scales bytes %d exceeds limit %d", ErrLimit, inputs[2].ByteSize(), limits.MaxTensorBytes)
			}

			if scalesVals, err = inputs[2].Float32Values(); err != nil {
				return nil, fmt.Errorf("%w: read Resize scales input: %w", ErrInvalidModel, err)
			}

			hasScales = true
		}
	}

	if len(inputs) > 3 && inputs[3] != nil {
		if inputs[3].DataType() != Int64 {
			return nil, fmt.Errorf("%w: Resize sizes input must be int64", ErrInvalidModel)
		}

		if inputs[3].Rank() != 1 {
			return nil, fmt.Errorf("%w: Resize sizes input must have rank 1", ErrInvalidModel)
		}

		if inputs[3].Len() > 0 {
			if inputs[3].ByteSize() > limits.MaxTensorBytes {
				return nil, fmt.Errorf("%w: Resize sizes bytes %d exceeds limit %d", ErrLimit, inputs[3].ByteSize(), limits.MaxTensorBytes)
			}

			if sizesVals, err = inputs[3].Int64Values(); err != nil {
				return nil, fmt.Errorf("%w: read Resize sizes input: %w", ErrInvalidModel, err)
			}

			hasSizes = true
		}
	}

	var geo operators.ResizeGeometry
	if geo, err = operators.ResolveResizeGeometry(inShape, step, scalesVals, hasScales, sizesVals, hasSizes, limits.MaxDimension); err != nil {
		return nil, err
	}

	if len(geo.OutputShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: Resize output rank %d exceeds limit %d", ErrLimit, len(geo.OutputShape), limits.MaxRank)
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(geo.OutputShape, Float32); err != nil {
		return nil, fmt.Errorf("%w: Resize output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: Resize output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var workspace int64
	if elements > 0 {
		for _, in := range inputs {
			if in != nil && in.ByteSize() > 0 {
				if workspace, err = sumScratch(workspace, in.ByteSize()); err != nil {
					return nil, err
				}
			}
		}
	}

	var c resizeCall
	c.step = step
	c.inputs = inputs
	c.inShape = inShape
	c.shape = geo.OutputShape
	c.scales = geo.Scales
	c.resized = geo.Resized
	c.elements = elements
	c.bytes = bytes
	c.workspace = workspace
	return &c, nil
}

type resizeCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	inShape   []int64
	shape     []int64
	scales    []float64
	resized   []bool
	elements  int64
	bytes     int64
	workspace int64
}

func (c *resizeCall) run(ctx context.Context) (out *tensor.Tensor, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if c.elements == 0 {
		if out, err = tensor.New(Float32, c.shape); err != nil {
			return nil, fmt.Errorf("allocate Resize destination: %w", err)
		}

		return out, ctx.Err()
	}

	var inVals []float32
	if inVals, err = c.inputs[0].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: read Resize float32 input: %w", ErrInvalidModel, err)
	}

	outLen := int(c.elements)
	var outVals []float32
	switch c.step.ResizeMode {
	case "nearest":
		outVals, err = resizeNearest(ctx, inVals, c.inShape, c.shape, c.scales, c.resized, c.step.ResizeCoordMode, c.step.ResizeNearestMode, outLen)
	case "linear":
		outVals, err = resizeLinear(ctx, inVals, c.inShape, c.shape, c.scales, c.resized, c.step.ResizeCoordMode, outLen)
	case "cubic":
		outVals, err = resizeCubic(ctx, inVals, c.inShape, c.shape, c.scales, c.resized, c.step.ResizeCoordMode, float64(c.step.ResizeCubicCoeffA), false, outLen)
	default:
		return nil, fmt.Errorf("%w: Resize mode %q unsupported", ErrUnsupported, c.step.ResizeMode)
	}

	if err != nil {
		return nil, err
	}

	if out, err = tensor.FromFloat32(c.shape, outVals); err != nil {
		return nil, fmt.Errorf("construct Resize float32 destination: %w", err)
	}

	return out, ctx.Err()
}

type linearAxisEntry struct {
	off0 int
	off1 int
	w0   float64
	w1   float64
}

type cubicAxisEntry struct {
	offs [4]int
	w    [4]float64
}

func resizeNearest(
	ctx context.Context,
	inVals []float32,
	inShape []int64,
	outShape []int64,
	scales []float64,
	resized []bool,
	coordMode string,
	nearestMode string,
	outLen int,
) (outVals []float32, err error) {
	rank := len(outShape)
	inStrides := computeElementStrides(inShape)
	axisOffsets := make([][]int, rank)
	srcOffset := 0

	for axis := 0; axis < rank; axis++ {
		outDim := int(outShape[axis])
		table := make([]int, outDim)
		for y := 0; y < outDim; y++ {
			var src int64
			if !resized[axis] {
				src = int64(y)
			} else {
				coord := transformResizeCoord(int64(y), scales[axis], inShape[axis], outShape[axis], coordMode)
				src = roundNearestCoord(coord, inShape[axis], nearestMode)
			}

			table[y] = int(src) * inStrides[axis]
		}

		axisOffsets[axis] = table
		srcOffset += table[0]
	}

	outVals = make([]float32, outLen)
	coords := make([]int64, rank)

	for idx := 0; idx < outLen; idx++ {
		if idx&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		outVals[idx] = inVals[srcOffset]
		for axis := rank - 1; axis >= 0; axis-- {
			prev := coords[axis]
			next := prev + 1
			if next < outShape[axis] {
				coords[axis] = next
				srcOffset += axisOffsets[axis][next] - axisOffsets[axis][prev]
				break
			}

			coords[axis] = 0
			srcOffset += axisOffsets[axis][0] - axisOffsets[axis][prev]
		}
	}

	return outVals, ctx.Err()
}

func resizeLinear(
	ctx context.Context,
	inVals []float32,
	inShape []int64,
	outShape []int64,
	scales []float64,
	resized []bool,
	coordMode string,
	outLen int,
) (outVals []float32, err error) {
	rank := len(outShape)
	inStrides := computeElementStrides(inShape)
	tables := make([][]linearAxisEntry, rank)
	interpAxes := make([]int, 0, rank)
	fixedAxes := make([]int, 0, rank)
	baseOffset := 0

	for axis := 0; axis < rank; axis++ {
		outDim := int(outShape[axis])
		inDim := inShape[axis]
		table := make([]linearAxisEntry, outDim)
		hasInterp := false

		for y := 0; y < outDim; y++ {
			if !resized[axis] || inDim == 1 {
				src := int64(y)
				if inDim == 1 {
					src = 0
				}

				off := int(src) * inStrides[axis]
				table[y] = linearAxisEntry{off0: off, off1: off, w0: 1.0, w1: 0.0}
				continue
			}

			coord := transformResizeCoord(int64(y), scales[axis], inDim, outShape[axis], coordMode)
			if coord < 0 {
				coord = 0
			} else if maxCoord := float64(inDim - 1); coord > maxCoord {
				coord = maxCoord
			}

			x0 := int64(math.Floor(coord))
			x1 := x0 + 1
			if x1 >= inDim {
				x1 = inDim - 1
			}

			w1 := coord - float64(x0)
			if w1 != 0 {
				hasInterp = true
			}

			table[y] = linearAxisEntry{
				off0: int(x0) * inStrides[axis],
				off1: int(x1) * inStrides[axis],
				w0:   1.0 - w1,
				w1:   w1,
			}
		}

		tables[axis] = table
		if hasInterp {
			interpAxes = append(interpAxes, axis)
		} else {
			fixedAxes = append(fixedAxes, axis)
			baseOffset += table[0].off0
		}
	}

	if len(interpAxes) > 12 {
		return resizeLinearSeparable(ctx, inVals, inShape, outShape, scales, resized, coordMode, interpAxes)
	}

	outVals = make([]float32, outLen)
	coords := make([]int64, rank)
	isFixed := make([]bool, rank)
	for _, axis := range fixedAxes {
		isFixed[axis] = true
	}

	for idx := 0; idx < outLen; idx++ {
		if idx&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		switch len(interpAxes) {
		case 0:
			outVals[idx] = inVals[baseOffset]
		case 1:
			ax0 := interpAxes[0]
			e0 := tables[ax0][coords[ax0]]
			if e0.w1 == 0 {
				outVals[idx] = inVals[baseOffset+e0.off0]
			} else {
				outVals[idx] = float32(e0.w0*float64(inVals[baseOffset+e0.off0]) + e0.w1*float64(inVals[baseOffset+e0.off1]))
			}
		case 2:
			ax0, ax1 := interpAxes[0], interpAxes[1]
			e0, e1 := tables[ax0][coords[ax0]], tables[ax1][coords[ax1]]
			sum := e0.w0 * e1.w0 * float64(inVals[baseOffset+e0.off0+e1.off0])
			if e1.w1 != 0 {
				sum += e0.w0 * e1.w1 * float64(inVals[baseOffset+e0.off0+e1.off1])
			}

			if e0.w1 != 0 {
				sum += e0.w1 * e1.w0 * float64(inVals[baseOffset+e0.off1+e1.off0])
				if e1.w1 != 0 {
					sum += e0.w1 * e1.w1 * float64(inVals[baseOffset+e0.off1+e1.off1])
				}
			}

			outVals[idx] = float32(sum)
		default:
			outVals[idx] = float32(evalLinearCorners(inVals, tables, interpAxes, coords, 0, baseOffset, 1.0))
		}

		for axis := rank - 1; axis >= 0; axis-- {
			prev := coords[axis]
			next := prev + 1
			if next < outShape[axis] {
				coords[axis] = next
				if isFixed[axis] {
					baseOffset += tables[axis][next].off0 - tables[axis][prev].off0
				}

				break
			}

			coords[axis] = 0
			if isFixed[axis] {
				baseOffset += tables[axis][0].off0 - tables[axis][prev].off0
			}
		}
	}

	return outVals, ctx.Err()
}

func resizeLinearSeparable(
	ctx context.Context,
	inVals []float32,
	inShape []int64,
	outShape []int64,
	scales []float64,
	resized []bool,
	coordMode string,
	interpAxes []int,
) (outVals []float32, err error) {
	curVals := inVals
	curShape := slices.Clone(inShape)

	for _, axis := range interpAxes {
		nextShape := slices.Clone(curShape)
		nextShape[axis] = outShape[axis]
		nextLen := 1
		for _, dim := range nextShape {
			nextLen *= int(dim)
		}

		singleResized := make([]bool, len(curShape))
		singleResized[axis] = resized[axis]
		if curVals, err = resizeLinear(ctx, curVals, curShape, nextShape, scales, singleResized, coordMode, nextLen); err != nil {
			return nil, err
		}

		curShape = nextShape
	}

	return curVals, ctx.Err()
}

func evalLinearCorners(
	inVals []float32,
	tables [][]linearAxisEntry,
	interpAxes []int,
	coords []int64,
	depth int,
	offset int,
	weight float64,
) (sum float64) {
	if depth == len(interpAxes) {
		return weight * float64(inVals[offset])
	}

	ax := interpAxes[depth]
	entry := tables[ax][coords[ax]]
	sum = evalLinearCorners(inVals, tables, interpAxes, coords, depth+1, offset+entry.off0, weight*entry.w0)
	if entry.w1 != 0 {
		sum += evalLinearCorners(inVals, tables, interpAxes, coords, depth+1, offset+entry.off1, weight*entry.w1)
	}

	return sum
}

func resizeCubic(
	ctx context.Context,
	inVals []float32,
	inShape []int64,
	outShape []int64,
	scales []float64,
	resized []bool,
	coordMode string,
	coeffA float64,
	excludeOutside bool,
	outLen int,
) (outVals []float32, err error) {
	rank := len(outShape)
	inStrides := computeElementStrides(inShape)
	tables := make([][]cubicAxisEntry, rank)
	interpAxes := make([]int, 0, rank)
	fixedAxes := make([]int, 0, rank)
	baseOffset := 0

	for axis := 0; axis < rank; axis++ {
		outDim := int(outShape[axis])
		inDim := inShape[axis]
		table := make([]cubicAxisEntry, outDim)
		hasInterp := false

		for y := 0; y < outDim; y++ {
			if !resized[axis] || (inDim == 1 && !excludeOutside) {
				src := int64(y)
				if inDim == 1 {
					src = 0
				}

				off := int(src) * inStrides[axis]
				table[y] = cubicAxisEntry{offs: [4]int{off, off, off, off}, w: [4]float64{1, 0, 0, 0}}
				continue
			}

			hasInterp = true
			coord := transformResizeCoord(int64(y), scales[axis], inDim, outShape[axis], coordMode)
			xInt := int64(math.Floor(coord))
			s := coord - float64(xInt)
			weights := cubicKeysWeights(s, coeffA)

			var (
				offs      [4]int
				weightSum float64
			)

			for j := 0; j < 4; j++ {
				k := xInt - 1 + int64(j)
				if excludeOutside {
					if k < 0 || k >= inDim {
						weights[j] = 0
						offs[j] = 0
					} else {
						offs[j] = int(k) * inStrides[axis]
						weightSum += weights[j]
					}
				} else {
					if k < 0 {
						k = 0
					} else if k >= inDim {
						k = inDim - 1
					}

					offs[j] = int(k) * inStrides[axis]
				}
			}

			if excludeOutside && weightSum != 0 {
				for j := 0; j < 4; j++ {
					weights[j] /= weightSum
				}
			}

			table[y] = cubicAxisEntry{offs: offs, w: weights}
		}

		tables[axis] = table
		if hasInterp {
			interpAxes = append(interpAxes, axis)
		} else {
			fixedAxes = append(fixedAxes, axis)
			baseOffset += table[0].offs[0]
		}
	}

	if len(interpAxes) > 6 {
		return resizeCubicSeparable(ctx, inVals, inShape, outShape, scales, coordMode, coeffA, excludeOutside, interpAxes)
	}

	outVals = make([]float32, outLen)
	coords := make([]int64, rank)
	isFixed := make([]bool, rank)
	for _, axis := range fixedAxes {
		isFixed[axis] = true
	}

	for idx := 0; idx < outLen; idx++ {
		if idx&65535 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		switch len(interpAxes) {
		case 0:
			outVals[idx] = inVals[baseOffset]
		case 1:
			ax0 := interpAxes[0]
			e0 := tables[ax0][coords[ax0]]
			outVals[idx] = float32(
				e0.w[0]*float64(inVals[baseOffset+e0.offs[0]]) +
					e0.w[1]*float64(inVals[baseOffset+e0.offs[1]]) +
					e0.w[2]*float64(inVals[baseOffset+e0.offs[2]]) +
					e0.w[3]*float64(inVals[baseOffset+e0.offs[3]]),
			)
		case 2:
			ax0, ax1 := interpAxes[0], interpAxes[1]
			e0, e1 := tables[ax0][coords[ax0]], tables[ax1][coords[ax1]]
			var sum float64
			for i := 0; i < 4; i++ {
				if e0.w[i] == 0 {
					continue
				}

				rowBase := baseOffset + e0.offs[i]
				rowSum := e1.w[0]*float64(inVals[rowBase+e1.offs[0]]) +
					e1.w[1]*float64(inVals[rowBase+e1.offs[1]]) +
					e1.w[2]*float64(inVals[rowBase+e1.offs[2]]) +
					e1.w[3]*float64(inVals[rowBase+e1.offs[3]])
				sum += e0.w[i] * rowSum
			}

			outVals[idx] = float32(sum)
		default:
			outVals[idx] = float32(evalCubicCorners(inVals, tables, interpAxes, coords, 0, baseOffset, 1.0))
		}

		for axis := rank - 1; axis >= 0; axis-- {
			prev := coords[axis]
			next := prev + 1
			if next < outShape[axis] {
				coords[axis] = next
				if isFixed[axis] {
					baseOffset += tables[axis][next].offs[0] - tables[axis][prev].offs[0]
				}

				break
			}

			coords[axis] = 0
			if isFixed[axis] {
				baseOffset += tables[axis][0].offs[0] - tables[axis][prev].offs[0]
			}
		}
	}

	return outVals, ctx.Err()
}

func resizeCubicSeparable(
	ctx context.Context,
	inVals []float32,
	inShape []int64,
	outShape []int64,
	scales []float64,
	coordMode string,
	coeffA float64,
	excludeOutside bool,
	interpAxes []int,
) (outVals []float32, err error) {
	curVals := inVals
	curShape := slices.Clone(inShape)

	for _, axis := range interpAxes {
		nextShape := slices.Clone(curShape)
		nextShape[axis] = outShape[axis]
		nextLen := 1
		for _, dim := range nextShape {
			nextLen *= int(dim)
		}

		singleResized := make([]bool, len(curShape))
		singleResized[axis] = true
		if curVals, err = resizeCubic(ctx, curVals, curShape, nextShape, scales, singleResized, coordMode, coeffA, excludeOutside, nextLen); err != nil {
			return nil, err
		}

		curShape = nextShape
	}

	return curVals, ctx.Err()
}

func evalCubicCorners(
	inVals []float32,
	tables [][]cubicAxisEntry,
	interpAxes []int,
	coords []int64,
	depth int,
	offset int,
	weight float64,
) (sum float64) {
	if depth == len(interpAxes) {
		return weight * float64(inVals[offset])
	}

	ax := interpAxes[depth]
	entry := tables[ax][coords[ax]]
	for j := 0; j < 4; j++ {
		if entry.w[j] == 0 {
			continue
		}

		sum += evalCubicCorners(inVals, tables, interpAxes, coords, depth+1, offset+entry.offs[j], weight*entry.w[j])
	}

	return sum
}

func cubicKeysWeights(s, a float64) (weights [4]float64) {
	t0 := s + 1.0
	weights[0] = ((a*t0-5.0*a)*t0+8.0*a)*t0 - 4.0*a
	weights[1] = ((a+2.0)*s-(a+3.0))*s*s + 1.0
	t2 := 1.0 - s
	weights[2] = ((a+2.0)*t2-(a+3.0))*t2*t2 + 1.0
	t3 := 2.0 - s
	weights[3] = ((a*t3-5.0*a)*t3+8.0*a)*t3 - 4.0*a
	return weights
}

func computeElementStrides(shape []int64) (strides []int) {
	strides = make([]int, len(shape))
	stride := 1
	for axis := len(shape) - 1; axis >= 0; axis-- {
		strides[axis] = stride
		if shape[axis] > 0 {
			stride *= int(shape[axis])
		}
	}

	return strides
}

func transformResizeCoord(xResized int64, scale float64, inLen, outLen int64, mode string) (coord float64) {
	xr := float64(xResized)
	switch mode {
	case "half_pixel":
		return (xr+0.5)/scale - 0.5
	case "pytorch_half_pixel":
		if outLen > 1 {
			return (xr+0.5)/scale - 0.5
		}

		return 0.0
	case "asymmetric":
		return xr / scale
	case "align_corners":
		if outLen == 1 {
			return 0.0
		}

		return xr * float64(inLen-1) / float64(outLen-1)
	case "tf_half_pixel_for_nn":
		return (xr + 0.5) / scale
	case "half_pixel_symmetric":
		outWidth := scale * float64(inLen)
		adjustment := float64(outLen) / outWidth
		center := float64(inLen) / 2.0
		offset := center * (1.0 - adjustment)
		return offset + (xr+0.5)/scale - 0.5
	default:
		return (xr+0.5)/scale - 0.5
	}
}

func roundNearestCoord(coord float64, inLen int64, nearestMode string) (idx int64) {
	var rounded float64
	switch nearestMode {
	case "round_prefer_floor":
		f := math.Floor(coord)
		if coord-f > 0.5 {
			rounded = f + 1.0
		} else {
			rounded = f
		}
	case "round_prefer_ceil":
		rounded = math.Floor(coord + 0.5)
	case "floor":
		rounded = math.Floor(coord)
	case "ceil":
		rounded = math.Ceil(coord)
	default:
		f := math.Floor(coord)
		if coord-f > 0.5 {
			rounded = f + 1.0
		} else {
			rounded = f
		}
	}

	idx = int64(rounded)
	if idx < 0 {
		return 0
	}

	if idx >= inLen {
		return inLen - 1
	}

	return idx
}
