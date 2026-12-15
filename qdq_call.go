package onnx

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func newQDQCall(step operators.Step, inputs []*tensor.Tensor, extInputs []extValue, limits Limits) (out *qdqCall, err error) {
	if len(inputs) < 2 || len(inputs) > 3 {
		return nil, fmt.Errorf("%w: %s requires 2 or 3 inputs", ErrInvalidModel, step.Operator)
	}

	xType, xShape, xBytes := valueSlotMeta(inputs[0], extAt(extInputs, 0))
	if xType == Invalid {
		return nil, fmt.Errorf("%w: %s requires input x", ErrInvalidModel, step.Operator)
	}

	sType, sShape, sBytes := valueSlotMeta(inputs[1], extAt(extInputs, 1))
	if sType != Float32 && sType != Float16 {
		return nil, fmt.Errorf("%w: %s scale must be float32 or float16", ErrUnsupported, step.Operator)
	}

	hasZP := len(inputs) > 2 && (inputs[2] != nil || !extAt(extInputs, 2).isZero())
	var (
		zpType  DataType
		zpShape []int64
		zpBytes int64
	)

	if hasZP {
		zpType, zpShape, zpBytes = valueSlotMeta(inputs[2], extAt(extInputs, 2))
		if zpType == Invalid {
			return nil, fmt.Errorf("%w: %s zero_point is invalid", ErrInvalidModel, step.Operator)
		}

		if !slices.Equal(zpShape, sShape) {
			return nil, fmt.Errorf("%w: %s zero_point shape %v differs from scale shape %v", ErrInvalidModel, step.Operator, zpShape, sShape)
		}
	}

	var outType DataType
	if step.Operator == "QuantizeLinear" {
		if xType != Float32 && xType != Float16 && xType != Int32 {
			return nil, fmt.Errorf("%w: QuantizeLinear x dtype %v unsupported", ErrUnsupported, xType)
		}

		if step.QDQOutputDType < 0 {
			return nil, fmt.Errorf("%w: QuantizeLinear output_dtype %d invalid", ErrInvalidModel, step.QDQOutputDType)
		}

		if step.QDQOutputDType != 0 && step.QDQOutputDType != 2 && step.QDQOutputDType != 3 {
			return nil, fmt.Errorf("%w: QuantizeLinear output_dtype %d unsupported", ErrUnsupported, step.QDQOutputDType)
		}

		if hasZP {
			if zpType != Uint8 && zpType != Int8 {
				return nil, fmt.Errorf("%w: QuantizeLinear y_zero_point dtype %v unsupported", ErrUnsupported, zpType)
			}

			if (step.QDQOutputDType == 2 && zpType != Uint8) || (step.QDQOutputDType == 3 && zpType != Int8) {
				return nil, fmt.Errorf("%w: QuantizeLinear output_dtype %d contradicts y_zero_point dtype %v", ErrInvalidModel, step.QDQOutputDType, zpType)
			}

			outType = zpType
		} else if step.QDQOutputDType == 3 {
			outType = Int8
		} else {
			outType = Uint8
		}
	} else {
		if xType != Uint8 && xType != Int8 && xType != Int32 {
			return nil, fmt.Errorf("%w: DequantizeLinear x dtype %v unsupported", ErrUnsupported, xType)
		}

		if hasZP {
			if zpType != xType {
				return nil, fmt.Errorf("%w: DequantizeLinear x and x_zero_point types differ (%v vs %v)", ErrInvalidModel, xType, zpType)
			}

			if xType == Int32 {
				for _, zp := range extAt(extInputs, 2).int32s.values {
					if zp != 0 {
						return nil, fmt.Errorf("%w: DequantizeLinear int32 zero_point must be 0", ErrInvalidModel)
					}
				}
			}
		}

		outType = sType
	}

	var (
		perAxis bool
		axis    int
	)

	if perAxis, axis, err = operators.ResolveQDQAxis(xShape, sShape, step); err != nil {
		return nil, err
	}

	if len(xShape) > limits.MaxRank {
		return nil, fmt.Errorf("%w: %s output rank %d exceeds limit %d", ErrLimit, step.Operator, len(xShape), limits.MaxRank)
	}

	for _, dim := range xShape {
		if dim > limits.MaxDimension {
			return nil, fmt.Errorf("%w: %s output dimension %d exceeds limit %d", ErrLimit, step.Operator, dim, limits.MaxDimension)
		}
	}

	var (
		elements int64
		bytes    int64
	)

	if elements, bytes, err = validateShape(xShape, outType); err != nil {
		return nil, fmt.Errorf("%w: %s output: %w", ErrLimit, step.Operator, err)
	}

	if bytes > limits.MaxTensorBytes {
		return nil, fmt.Errorf("%w: %s output bytes %d exceeds limit %d", ErrLimit, step.Operator, bytes, limits.MaxTensorBytes)
	}

	var workspace int64
	if elements > 0 {
		if workspace, err = sumScratch(xBytes, sBytes, zpBytes); err != nil {
			return nil, err
		}
	}

	var c qdqCall
	c.step = step
	c.inputs = inputs
	c.extInputs = extInputs
	c.xType = xType
	c.sType = sType
	c.zpType = zpType
	c.hasZP = hasZP
	c.xShape = xShape
	c.shape = slices.Clone(xShape)
	c.dataType = outType
	c.perAxis = perAxis
	c.axis = axis
	c.elements = elements
	c.bytes = bytes
	c.workspace = workspace
	return &c, nil
}

type qdqCall struct {
	step      operators.Step
	inputs    []*tensor.Tensor
	extInputs []extValue
	xType     DataType
	sType     DataType
	zpType    DataType
	hasZP     bool
	xShape    []int64
	shape     []int64
	dataType  DataType
	perAxis   bool
	axis      int
	elements  int64
	bytes     int64
	workspace int64
}

func (c *qdqCall) run(ctx context.Context) (numeric *tensor.Tensor, extOut extValue, err error) {
	if err = ctx.Err(); err != nil {
		return nil, extOut, err
	}

	if c.elements == 0 {
		if isExtDataType(c.dataType) {
			switch c.dataType {
			case Float16:
				extOut.float16s, err = newZeroScalarTensor[uint16](Float16, c.shape)
			case Int8:
				extOut.int8s, err = newZeroScalarTensor[int8](Int8, c.shape)
			case Uint8:
				extOut.uint8s, err = newZeroScalarTensor[uint8](Uint8, c.shape)
			}

			if err != nil {
				return nil, extOut, fmt.Errorf("allocate %s destination: %w", c.step.Operator, err)
			}

			return nil, extOut, ctx.Err()
		}

		if numeric, err = tensor.New(c.dataType, c.shape); err != nil {
			return nil, extOut, fmt.Errorf("allocate %s destination: %w", c.step.Operator, err)
		}

		return numeric, extOut, ctx.Err()
	}

	var (
		scaleF32 []float32
		scaleF16 []uint16
		zpU8     []uint8
		zpI8     []int8
	)

	if c.sType == Float32 {
		if scaleF32, err = c.inputs[1].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read %s scale: %w", ErrInvalidModel, c.step.Operator, err)
		}
	} else {
		scaleF16 = extAt(c.extInputs, 1).float16s.values
	}

	if c.hasZP {
		switch c.zpType {
		case Uint8:
			zpU8 = extAt(c.extInputs, 2).uint8s.values
		case Int8:
			zpI8 = extAt(c.extInputs, 2).int8s.values
		}
	}

	outer, axisDim, inner := 1, 1, int(c.elements)
	if c.perAxis {
		outer = 1
		for a := 0; a < c.axis; a++ {
			outer *= int(c.xShape[a])
		}

		axisDim = int(c.xShape[c.axis])
		inner = 1
		for a := c.axis + 1; a < len(c.xShape); a++ {
			inner *= int(c.xShape[a])
		}
	}

	if c.step.Operator == "QuantizeLinear" {
		return c.runQuantize(ctx, outer, axisDim, inner, scaleF32, scaleF16, zpU8, zpI8)
	}

	return c.runDequantize(ctx, outer, axisDim, inner, scaleF32, scaleF16, zpU8, zpI8)
}

func (c *qdqCall) runQuantize(
	ctx context.Context,
	outer, axisDim, inner int,
	scaleF32 []float32,
	scaleF16 []uint16,
	zpU8 []uint8,
	zpI8 []int8,
) (numeric *tensor.Tensor, extOut extValue, err error) {
	var (
		xF32 []float32
		xF16 []uint16
		xI32 []int32
	)

	switch c.xType {
	case Float32:
		if xF32, err = c.inputs[0].Float32Values(); err != nil {
			return nil, extOut, fmt.Errorf("%w: read QuantizeLinear x: %w", ErrInvalidModel, err)
		}
	case Float16:
		xF16 = extAt(c.extInputs, 0).float16s.values
	case Int32:
		xI32 = extAt(c.extInputs, 0).int32s.values
	}

	total := int(c.elements)
	var (
		outU8 []uint8
		outI8 []int8
	)

	if c.dataType == Uint8 {
		outU8 = make([]uint8, total)
	} else {
		outI8 = make([]int8, total)
	}

	idx := 0
	for o := 0; o < outer; o++ {
		for a := 0; a < axisDim; a++ {
			scale := qdqScaleAt(a, scaleF32, scaleF16)
			zp := qdqZPAt(a, c.hasZP, c.zpType, zpU8, zpI8)
			for j := 0; j < inner; j++ {
				if idx&65535 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, extOut, err
					}
				}

				var xVal float64
				switch c.xType {
				case Float32:
					xVal = float64(xF32[idx])
				case Float16:
					xVal = float64(float16ToFloat32(xF16[idx]))
				case Int32:
					xVal = float64(xI32[idx])
				}

				q := math.RoundToEven(xVal/scale) + zp
				if c.dataType == Uint8 {
					outU8[idx] = saturateUint8(q)
				} else {
					outI8[idx] = saturateInt8(q)
				}

				idx++
			}
		}
	}

	if c.dataType == Uint8 {
		extOut.uint8s = newOwnedScalarTensor(Uint8, c.shape, outU8)
	} else {
		extOut.int8s = newOwnedScalarTensor(Int8, c.shape, outI8)
	}

	return nil, extOut, ctx.Err()
}

func (c *qdqCall) runDequantize(
	ctx context.Context,
	outer, axisDim, inner int,
	scaleF32 []float32,
	scaleF16 []uint16,
	zpU8 []uint8,
	zpI8 []int8,
) (numeric *tensor.Tensor, extOut extValue, err error) {
	var (
		xU8  []uint8
		xI8  []int8
		xI32 []int32
	)

	switch c.xType {
	case Uint8:
		xU8 = extAt(c.extInputs, 0).uint8s.values
	case Int8:
		xI8 = extAt(c.extInputs, 0).int8s.values
	case Int32:
		xI32 = extAt(c.extInputs, 0).int32s.values
	}

	total := int(c.elements)
	var (
		outF32 []float32
		outF16 []uint16
	)

	if c.dataType == Float32 {
		outF32 = make([]float32, total)
	} else {
		outF16 = make([]uint16, total)
	}

	idx := 0
	for o := 0; o < outer; o++ {
		for a := 0; a < axisDim; a++ {
			scale := qdqScaleAt(a, scaleF32, scaleF16)
			zp := qdqZPAt(a, c.hasZP, c.zpType, zpU8, zpI8)
			for j := 0; j < inner; j++ {
				if idx&65535 == 0 {
					if err = ctx.Err(); err != nil {
						return nil, extOut, err
					}
				}

				var xVal float64
				switch c.xType {
				case Uint8:
					xVal = float64(xU8[idx])
				case Int8:
					xVal = float64(xI8[idx])
				case Int32:
					xVal = float64(xI32[idx])
				}

				val := float32((xVal - zp) * scale)
				if c.dataType == Float32 {
					outF32[idx] = val
				} else {
					outF16[idx] = float32ToFloat16(val)
				}

				idx++
			}
		}
	}

	if c.dataType == Float32 {
		if numeric, err = tensor.FromFloat32(c.shape, outF32); err != nil {
			return nil, extOut, fmt.Errorf("construct DequantizeLinear float32 destination: %w", err)
		}

		return numeric, extOut, ctx.Err()
	}

	extOut.float16s = newOwnedScalarTensor(Float16, c.shape, outF16)
	return nil, extOut, ctx.Err()
}

func qdqScaleAt(idx int, scaleF32 []float32, scaleF16 []uint16) (val float64) {
	if scaleF32 != nil {
		return float64(scaleF32[idx])
	}

	return float64(float16ToFloat32(scaleF16[idx]))
}

func qdqZPAt(idx int, hasZP bool, zpType DataType, zpU8 []uint8, zpI8 []int8) (val float64) {
	if !hasZP {
		return 0
	}

	switch zpType {
	case Uint8:
		return float64(zpU8[idx])
	case Int8:
		return float64(zpI8[idx])
	default:
		return 0
	}
}

func saturateUint8(q float64) (out uint8) {
	if math.IsNaN(q) || q <= 0 {
		return 0
	}

	if q >= 255 {
		return 255
	}

	return uint8(q)
}

func saturateInt8(q float64) (out int8) {
	if math.IsNaN(q) {
		return 0
	}

	if q <= -128 {
		return -128
	}

	if q >= 127 {
		return 127
	}

	return int8(q)
}
