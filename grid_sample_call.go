package onnx

import (
	"context"
	"fmt"
	"math"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newGridSampleCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *gridSampleCall, err error) {
	if len(inputs) != 2 || (inputs[0] == nil && extAt(extInputs, 0).isZero()) || (inputs[1] == nil && extAt(extInputs, 1).isZero()) {
		return nil, fmt.Errorf("%w: GridSample requires X and grid tensors", ErrInvalidModel)
	}

	dt, xShape, xBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if dt != Float32 && dt != Float16 {
		return nil, fmt.Errorf("%w: GridSample input dtype %v unsupported", ErrInvalidModel, dt)
	}

	gridDT, gridShape, gridBytes := valueSlotMeta(inputs[1], extAt(extInputs, 1))
	if gridDT != dt {
		return nil, fmt.Errorf("%w: GridSample grid dtype %v differs from input dtype %v", ErrInvalidModel, gridDT, dt)
	}

	var outShape []int64
	if outShape, err = operators.ResolveGridSampleShape(xShape, gridShape); err != nil {
		return nil, err
	}

	for axis, size := range outShape {
		if size > limits.MaxDimension {
			return nil, fmt.Errorf("%w: GridSample output axis %d size %d exceeds limit %d", ErrLimit, axis, size, limits.MaxDimension)
		}
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(outShape, dt); err != nil {
		return nil, fmt.Errorf("%w: GridSample output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: GridSample output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var workspace int64
	if bytes > 0 {
		if workspace, err = sumScratch(xBytes, gridBytes); err != nil {
			return nil, err
		}
	}

	var c gridSampleCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dt
	c.xShape = xShape
	c.shape = outShape
	c.elements = elements
	c.bytes = bytes
	c.workspace = workspace
	return &c, nil
}

type gridSampleCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	xShape    []int64
	shape     []int64
	elements  int64
	bytes     int64
	workspace int64
}

func (c *gridSampleCall) run(ctx context.Context) (numeric *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.elements == 0 {
		if c.dataType == Float16 {
			if extOut, err = allocateTileExtZero(Float16, c.shape); err != nil {
				return nil, extOut, fmt.Errorf("allocate GridSample destination: %w", err)
			}

			return nil, extOut, ctx.Err()
		}

		if numeric, err = tensor.New(Float32, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate GridSample destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	}

	var (
		xF32    []float32
		gridF32 []float32
	)

	if c.dataType == Float32 {
		if xF32, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read GridSample float32 X: %w", ErrInvalidModel, err)
		}

		if gridF32, err = c.inputs[1].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read GridSample float32 grid: %w", ErrInvalidModel, err)
		}
	} else {
		xBits := c.extInputs[0].float16s.values
		gridBits := c.extInputs[1].float16s.values
		xF32 = make([]float32, len(xBits))
		for i, b := range xBits {
			xF32[i] = float16ToFloat32(b)
		}

		gridF32 = make([]float32, len(gridBits))
		for i, b := range gridBits {
			gridF32[i] = float16ToFloat32(b)
		}
	}

	var outF32 []float32
	if outF32, err = gridSampleFloat32(
		ctx,
		xF32,
		gridF32,
		int(c.xShape[0]),
		int(c.xShape[1]),
		int(c.xShape[2]),
		int(c.xShape[3]),
		int(c.shape[2]),
		int(c.shape[3]),
		c.step.GridSampleMode,
		c.step.GridSamplePaddingMode,
		c.step.GridSampleAlignCorners,
	); err != nil {
		return nil, extOut, err
	}

	if c.dataType == Float16 {
		outBits := make([]uint16, len(outF32))
		for i, v := range outF32 {
			outBits[i] = float32ToFloat16(v)
		}

		extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outBits)
		return nil, extOut, ctx.Err()
	}

	if numeric, err = tensor.FromFloat32(c.shape, outF32); err != nil {
		return nil, extOut, fmt.Errorf("construct GridSample float32 output: %w", err)
	}

	return numeric, extOut, ctx.Err()
}

func gridSampleFloat32(
	ctx context.Context,
	x []float32,
	grid []float32,
	nBatch int,
	channels int,
	hIn int,
	wIn int,
	hOut int,
	wOut int,
	mode string,
	paddingMode string,
	alignCorners bool,
) (out []float32, err error) {
	out = make([]float32, nBatch*channels*hOut*wOut)
	inPlane := hIn * wIn
	outPlane := hOut * wOut
	inBatchStride := channels * inPlane
	outBatchStride := channels * outPlane

	for n := 0; n < nBatch; n++ {
		gridBatchBase := n * hOut * wOut * 2
		inBatchBase := n * inBatchStride
		outBatchBase := n * outBatchStride

		for oh := 0; oh < hOut; oh++ {
			if err = ctx.Err(); err != nil {
				return nil, err
			}

			for ow := 0; ow < wOut; ow++ {
				gIdx := gridBatchBase + (oh*wOut+ow)*2
				gx := float64(grid[gIdx])   // x -> W
				gy := float64(grid[gIdx+1]) // y -> H

				ix := gsDenormalize(gx, wIn, alignCorners)
				iy := gsDenormalize(gy, hIn, alignCorners)
				outSpatial := oh*wOut + ow

				switch mode {
				case "nearest":
					px := gsPadCoord(math.RoundToEven(ix), wIn, paddingMode, alignCorners)
					py := gsPadCoord(math.RoundToEven(iy), hIn, paddingMode, alignCorners)
					nx := int(math.RoundToEven(px))
					ny := int(math.RoundToEven(py))
					inBounds := nx >= 0 && nx < wIn && ny >= 0 && ny < hIn
					if paddingMode != "zeros" {
						nx = gsClampInt(nx, 0, wIn-1)
						ny = gsClampInt(ny, 0, hIn-1)
						inBounds = true
					}

					if inBounds {
						inSpatial := ny*wIn + nx
						for c := 0; c < channels; c++ {
							out[outBatchBase+c*outPlane+outSpatial] = x[inBatchBase+c*inPlane+inSpatial]
						}
					}
				case "bilinear", "linear":
					x0f := math.Floor(ix)
					y0f := math.Floor(iy)
					x1f := x0f + 1
					y1f := y0f + 1

					wNW := (x1f - ix) * (y1f - iy)
					wNE := (ix - x0f) * (y1f - iy)
					wSW := (x1f - ix) * (iy - y0f)
					wSE := (ix - x0f) * (iy - y0f)

					x0 := int(x0f)
					y0 := int(y0f)
					x1 := x0 + 1
					y1 := y0 + 1

					if paddingMode == "zeros" {
						nwOK := x0 >= 0 && x0 < wIn && y0 >= 0 && y0 < hIn
						neOK := x1 >= 0 && x1 < wIn && y0 >= 0 && y0 < hIn
						swOK := x0 >= 0 && x0 < wIn && y1 >= 0 && y1 < hIn
						seOK := x1 >= 0 && x1 < wIn && y1 >= 0 && y1 < hIn

						if !nwOK && !neOK && !swOK && !seOK {
							continue
						}

						offNW := y0*wIn + x0
						offNE := y0*wIn + x1
						offSW := y1*wIn + x0
						offSE := y1*wIn + x1

						for c := 0; c < channels; c++ {
							base := inBatchBase + c*inPlane
							var acc float64
							if nwOK {
								acc += wNW * float64(x[base+offNW])
							}

							if neOK {
								acc += wNE * float64(x[base+offNE])
							}

							if swOK {
								acc += wSW * float64(x[base+offSW])
							}

							if seOK {
								acc += wSE * float64(x[base+offSE])
							}

							out[outBatchBase+c*outPlane+outSpatial] = float32(acc)
						}
					} else {
						px0 := int(gsClampFloat(gsPadCoord(x0f, wIn, paddingMode, alignCorners), 0, float64(wIn-1)))
						px1 := int(gsClampFloat(gsPadCoord(x1f, wIn, paddingMode, alignCorners), 0, float64(wIn-1)))
						py0 := int(gsClampFloat(gsPadCoord(y0f, hIn, paddingMode, alignCorners), 0, float64(hIn-1)))
						py1 := int(gsClampFloat(gsPadCoord(y1f, hIn, paddingMode, alignCorners), 0, float64(hIn-1)))

						offNW := py0*wIn + px0
						offNE := py0*wIn + px1
						offSW := py1*wIn + px0
						offSE := py1*wIn + px1

						for c := 0; c < channels; c++ {
							base := inBatchBase + c*inPlane
							acc := wNW*float64(x[base+offNW]) +
								wNE*float64(x[base+offNE]) +
								wSW*float64(x[base+offSW]) +
								wSE*float64(x[base+offSE])
							out[outBatchBase+c*outPlane+outSpatial] = float32(acc)
						}
					}
				case "bicubic":
					x0 := math.Floor(ix)
					y0 := math.Floor(iy)
					dx := ix - x0
					dy := iy - y0

					wx := gsCubicWeights(dx)
					wy := gsCubicWeights(dy)

					var sx [4]int
					var sy [4]int
					var vx [4]bool
					var vy [4]bool
					for j := 0; j < 4; j++ {
						xf := x0 + float64(j-1)
						yf := y0 + float64(j-1)
						if paddingMode == "zeros" {
							xi := int(xf)
							yi := int(yf)
							sx[j] = xi
							sy[j] = yi
							vx[j] = xi >= 0 && xi < wIn
							vy[j] = yi >= 0 && yi < hIn
						} else {
							sx[j] = int(gsClampFloat(gsPadCoord(xf, wIn, paddingMode, alignCorners), 0, float64(wIn-1)))
							sy[j] = int(gsClampFloat(gsPadCoord(yf, hIn, paddingMode, alignCorners), 0, float64(hIn-1)))
							vx[j] = true
							vy[j] = true
						}
					}

					for c := 0; c < channels; c++ {
						base := inBatchBase + c*inPlane
						var acc float64
						for r := 0; r < 4; r++ {
							if !vy[r] {
								continue
							}

							rowOff := base + sy[r]*wIn
							var rowAcc float64
							for col := 0; col < 4; col++ {
								if !vx[col] {
									continue
								}

								rowAcc += wx[col] * float64(x[rowOff+sx[col]])
							}

							acc += wy[r] * rowAcc
						}

						out[outBatchBase+c*outPlane+outSpatial] = float32(acc)
					}
				}
			}
		}
	}

	return out, ctx.Err()
}

func gsDenormalize(coord float64, size int, alignCorners bool) float64 {
	if alignCorners {
		return ((coord + 1) * 0.5) * float64(size-1)
	}

	return ((coord+1)*float64(size) - 1) * 0.5
}

func gsPadCoord(coord float64, size int, paddingMode string, alignCorners bool) float64 {
	switch paddingMode {
	case "border":
		return gsClampFloat(coord, 0, float64(size-1))
	case "reflection":
		if size <= 1 {
			return 0
		}

		if alignCorners {
			return gsReflect(coord, 0, float64(size-1))
		}

		return gsReflect(coord, -0.5, float64(size)-0.5)
	default:
		return coord
	}
}

func gsReflect(coord, minVal, maxVal float64) float64 {
	span := maxVal - minVal
	if span <= 0 {
		return minVal
	}

	period := 2 * span
	shifted := math.Mod(coord-minVal, period)
	if shifted < 0 {
		shifted += period
	}

	if shifted > span {
		shifted = period - shifted
	}

	return minVal + shifted
}

func gsClampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}

	if v > hi {
		return hi
	}

	return v
}

func gsClampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}

	if v > hi {
		return hi
	}

	return v
}

func gsCubicWeights(t float64) [4]float64 {
	const a = -0.75
	cubic := func(x float64) float64 {
		ax := math.Abs(x)
		if ax <= 1 {
			return ((a+2)*ax-(a+3))*ax*ax + 1
		}

		if ax < 2 {
			return (((a*ax-5*a)*ax + 8*a) * ax) - 4*a
		}

		return 0
	}

	return [4]float64{
		cubic(t + 1),
		cubic(t),
		cubic(1 - t),
		cubic(2 - t),
	}
}
