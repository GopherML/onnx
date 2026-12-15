package onnx

import (
	"context"
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newConvTransposeCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *convTransposeCall, err error) {
	if len(inputs) < 2 {
		return nil, fmt.Errorf("%w: ConvTranspose requires X and W inputs", ErrInvalidModel)
	}

	var (
		dataType = Invalid
		shapes   = make([][]int64, len(inputs))
	)

	for slot := range inputs {
		var (
			dt    DataType
			shape []int64
			has   bool
		)

		if slot < len(extInputs) && !extInputs[slot].isZero() {
			dt, shape, has = extInputs[slot].dataType(), extInputs[slot].shape(), true
		} else if inputs[slot] != nil {
			dt, shape, has = inputs[slot].DataType(), inputs[slot].Shape(), true
		}

		if !has {
			if slot < 2 {
				return nil, fmt.Errorf("%w: ConvTranspose requires X and W inputs", ErrInvalidModel)
			}

			continue
		}

		if dt != Float32 && dt != Float16 {
			return nil, fmt.Errorf("%w: ConvTranspose supports float32 and float16, got %v", ErrInvalidModel, dt)
		}

		if dataType == Invalid {
			dataType = dt
		} else if dataType != dt {
			return nil, fmt.Errorf("%w: ConvTranspose input dtypes must match", ErrInvalidModel)
		}

		shapes[slot] = shape
	}

	var (
		outShape []int64
		pads     [4]int64
	)

	if outShape, pads, err = step.ConvTranspose.Shape(shapes, limits.MaxDimension); err != nil {
		return nil, fmt.Errorf("%w: ConvTranspose shape: %w", ErrInvalidModel, err)
	}

	if len(outShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: ConvTranspose output rank %d exceeds limit %d", ErrLimit, len(outShape), limits.MaxRank)
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(outShape, dataType); err != nil {
		return nil, fmt.Errorf("%w: ConvTranspose output: %w", ErrLimit, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: ConvTranspose output bytes %d exceeds limit %d", ErrLimit, bytes, limits.MaxTensorBytes)
	}

	var workspace int64
	if elements > 0 {
		for slot := range inputs {
			var inBytes int64
			if slot < len(extInputs) && !extInputs[slot].isZero() {
				inBytes = extInputs[slot].byteSize()
			} else if inputs[slot] != nil {
				inBytes = inputs[slot].ByteSize()
			}

			if dataType == Float16 {
				inBytes *= 2
			}

			if workspace, err = sumScratch(workspace, inBytes); err != nil {
				return nil, err
			}
		}

		if dataType == Float16 {
			if workspace, err = sumScratch(workspace, elements*4); err != nil {
				return nil, err
			}
		}
	}

	var c convTransposeCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.dataType = dataType
	c.xShape = shapes[0]
	c.wShape = shapes[1]
	c.shape = outShape
	c.pads = pads
	c.elements = elements
	c.bytes = bytes
	c.workspace = workspace
	return &c, nil
}

type convTransposeCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	dataType  DataType
	xShape    []int64
	wShape    []int64
	shape     []int64
	pads      [4]int64
	elements  int64
	bytes     int64
	workspace int64
}

func (c *convTransposeCall) run(ctx context.Context) (outNumeric *tensor.Tensor, outExt extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, outExt, err
	}

	if c.elements == 0 {
		if c.dataType == Float16 {
			var f16 *scalarTensor[uint16]
			if f16, err = newScalarTensor(Float16, c.shape, []uint16{}); err != nil {
				return nil, outExt, err
			}

			outExt.float16s = f16
			return nil, outExt, ctx.Err()
		}

		if outNumeric, err = tensor.New(Float32, c.shape); err != nil {
			return nil, outExt, fmt.Errorf("allocate ConvTranspose destination: %w", err)
		}

		return outNumeric, outExt, ctx.Err()
	}

	var (
		xVals []float32
		wVals []float32
		bVals []float32
	)

	if xVals, err = c.readSlotFloat32(0); err != nil {
		return nil, outExt, err
	}

	if wVals, err = c.readSlotFloat32(1); err != nil {
		return nil, outExt, err
	}

	if len(c.inputs) > 2 && ((len(c.extInputs) > 2 && !c.extInputs[2].isZero()) || c.inputs[2] != nil) {
		if bVals, err = c.readSlotFloat32(2); err != nil {
			return nil, outExt, err
		}
	}

	var outVals []float32
	if outVals, err = convTranspose2DFloat32(ctx, xVals, wVals, bVals, c.xShape, c.wShape, c.shape, c.step.ConvTranspose, c.pads, int(c.elements)); err != nil {
		return nil, outExt, err
	}

	if c.dataType == Float16 {
		outBits := make([]uint16, len(outVals))
		for i, v := range outVals {
			outBits[i] = float32ToFloat16(v)
		}

		var f16 *scalarTensor[uint16]
		if f16, err = newScalarTensor(Float16, c.shape, outBits); err != nil {
			return nil, outExt, err
		}

		outExt.float16s = f16
		return nil, outExt, ctx.Err()
	}

	if outNumeric, err = tensor.FromFloat32(c.shape, outVals); err != nil {
		return nil, outExt, fmt.Errorf("construct ConvTranspose float32 destination: %w", err)
	}

	return outNumeric, outExt, ctx.Err()
}

func (c *convTransposeCall) readSlotFloat32(slot int) (vals []float32, err error) {
	if c.dataType == Float16 {
		bits := c.extInputs[slot].float16s.valuesCopy()
		vals = make([]float32, len(bits))
		for i, b := range bits {
			vals[i] = float16ToFloat32(b)
		}

		return vals, nil
	}

	if vals, err = c.inputs[slot].Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: read ConvTranspose float32 input %d: %w", ErrInvalidModel, slot, err)
	}

	return vals, nil
}

func convTranspose2DFloat32(
	ctx context.Context,
	xVals []float32,
	wVals []float32,
	bVals []float32,
	xShape []int64,
	wShape []int64,
	outShape []int64,
	cfg operators.ConvTransposeConfig,
	pads [4]int64,
	outLen int,
) (outVals []float32, err error) {
	var (
		batch       = xShape[0]
		inChannels  = xShape[1]
		inH         = xShape[2]
		inW         = xShape[3]
		outChannels = outShape[1]
		outH        = outShape[2]
		outW        = outShape[3]
		kH          = wShape[2]
		kW          = wShape[3]
		groups      = cfg.Groups
		inPerGroup  = inChannels / groups
		outPerGroup = outChannels / groups
		strideH     = cfg.Strides[0]
		strideW     = cfg.Strides[1]
		dilH        = cfg.Dilations[0]
		dilW        = cfg.Dilations[1]
		padTop      = pads[0]
		padLeft     = pads[1]
		hasBias     = len(bVals) > 0
		inPlaneSize = inH * inW
		outPlaneSz  = outH * outW
		kSize       = kH * kW
	)

	outVals = make([]float32, outLen)
	for n := int64(0); n < batch; n++ {
		for g := int64(0); g < groups; g++ {
			for oc := int64(0); oc < outPerGroup; oc++ {
				if err = ctx.Err(); err != nil {
					return nil, err
				}

				outC := g*outPerGroup + oc
				outOffset := (n*outChannels + outC) * outPlaneSz
				outPlane := outVals[outOffset : outOffset+outPlaneSz]
				if hasBias {
					bias := bVals[outC]
					for i := range outPlane {
						outPlane[i] = bias
					}
				}

				for ic := int64(0); ic < inPerGroup; ic++ {
					inC := g*inPerGroup + ic
					inOffset := (n*inChannels + inC) * inPlaneSize
					inPlane := xVals[inOffset : inOffset+inPlaneSize]
					wBase := (inC*outPerGroup + oc) * kSize

					for ih := int64(0); ih < inH; ih++ {
						inRow := inPlane[ih*inW : (ih+1)*inW]
						for kh := int64(0); kh < kH; kh++ {
							oh := ih*strideH + kh*dilH - padTop
							if oh < 0 || oh >= outH {
								continue
							}

							outRow := outPlane[oh*outW : (oh+1)*outW]
							for kw := int64(0); kw < kW; kw++ {
								wVal := wVals[wBase+kh*kW+kw]
								kOff := kw*dilW - padLeft

								iwStart := int64(0)
								if kOff < 0 {
									iwStart = (-kOff + strideW - 1) / strideW
								}

								var iwEnd int64
								if outW-kOff > 0 {
									iwEnd = (outW - kOff + strideW - 1) / strideW
									if iwEnd > inW {
										iwEnd = inW
									}
								}

								for iw := iwStart; iw < iwEnd; iw++ {
									outRow[iw*strideW+kOff] += inRow[iw] * wVal
								}
							}
						}
					}
				}
			}
		}
	}

	return outVals, ctx.Err()
}
