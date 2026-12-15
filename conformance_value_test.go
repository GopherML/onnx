package onnx

import (
	"context"
	"fmt"

	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/onnxpb"
)

type conformanceValue struct {
	Name   string              `json:"name"`
	Tensor conformanceArtifact `json:"tensor"`
}

func (v conformanceValue) read() (out NamedTensor, err error) {
	var (
		data    []byte
		wire    *onnxpb.TensorProto
		decoder *decode.TensorDecoder
		value   Tensor
	)

	if data, err = v.Tensor.read(); err != nil {
		return out, fmt.Errorf("value %q: %w", v.Name, err)
	}

	if wire, err = decode.ParseTensor(context.Background(), data, decode.Limits{}); err != nil {
		return out, fmt.Errorf("parse value %q: %w", v.Name, err)
	}

	if v.Name == "" || wire.GetName() != v.Name {
		return out, fmt.Errorf("value name %q, TensorProto name %q", v.Name, wire.GetName())
	}

	if decoder, err = decode.NewTensorDecoder(context.Background(), wire, int64(len(data)), decode.TensorLimits{}); err != nil {
		return out, fmt.Errorf("prepare value %q: %w", v.Name, err)
	}

	var decoded decode.DecodedTensor
	if decoded, err = decoder.DecodeTensor(context.Background(), wire); err != nil {
		return out, fmt.Errorf("decode value %q: %w", v.Name, err)
	}

	value.value = decoded.Numeric
	switch decoded.DataType {
	case Bool:
		if value.bools, err = newBoolTensor(decoded.Shape, decoded.Bools); err != nil {
			return out, fmt.Errorf("decode bool value %q: %w", v.Name, err)
		}
	case Int32:
		if value.int32s, err = newScalarTensor(Int32, decoded.Shape, decoded.Int32s); err != nil {
			return out, fmt.Errorf("decode int32 value %q: %w", v.Name, err)
		}
	case Float16:
		if value.float16s, err = newScalarTensor(Float16, decoded.Shape, decoded.Float16s); err != nil {
			return out, fmt.Errorf("decode float16 value %q: %w", v.Name, err)
		}
	case Int8:
		if value.int8s, err = newScalarTensor(Int8, decoded.Shape, decoded.Int8s); err != nil {
			return out, fmt.Errorf("decode int8 value %q: %w", v.Name, err)
		}
	case Uint8:
		if value.uint8s, err = newScalarTensor(Uint8, decoded.Shape, decoded.Uint8s); err != nil {
			return out, fmt.Errorf("decode uint8 value %q: %w", v.Name, err)
		}
	}

	return NamedTensor{Name: v.Name, Tensor: &value}, nil
}
