package onnx

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
)

func isExtDataType(dataType DataType) (ext bool) {
	return dataType == Bool || dataType == Int32 || dataType == Float16 || dataType == Int8 || dataType == Uint8
}

// extValue wraps non-neuralnetwork backend tensor storage (Bool, Int32, Float16, Int8, Uint8)
// uniformly across runtime evaluation, storage retirement, and operators.
type extValue struct {
	bools    *boolTensor
	int32s   *scalarTensor[int32]
	float16s *scalarTensor[uint16]
	int8s    *scalarTensor[int8]
	uint8s   *scalarTensor[uint8]
}

func (v extValue) isZero() (zero bool) {
	return v.bools == nil && v.int32s == nil && v.float16s == nil && v.int8s == nil && v.uint8s == nil
}

func (v extValue) dataType() (dataType DataType) {
	switch {
	case v.bools != nil:
		return Bool
	case v.int32s != nil:
		return Int32
	case v.float16s != nil:
		return Float16
	case v.int8s != nil:
		return Int8
	case v.uint8s != nil:
		return Uint8
	default:
		return Invalid
	}
}

func (v extValue) shape() (shape []int64) {
	switch {
	case v.bools != nil:
		return v.bools.shape
	case v.int32s != nil:
		return v.int32s.shape
	case v.float16s != nil:
		return v.float16s.shape
	case v.int8s != nil:
		return v.int8s.shape
	case v.uint8s != nil:
		return v.uint8s.shape
	default:
		return nil
	}
}

func (v extValue) shapeCopy() (shape []int64) {
	switch {
	case v.bools != nil:
		return v.bools.shapeCopy()
	case v.int32s != nil:
		return v.int32s.shapeCopy()
	case v.float16s != nil:
		return v.float16s.shapeCopy()
	case v.int8s != nil:
		return v.int8s.shapeCopy()
	case v.uint8s != nil:
		return v.uint8s.shapeCopy()
	default:
		return nil
	}
}

func (v extValue) byteSize() (bytes int64) {
	switch {
	case v.bools != nil:
		return v.bools.byteSize()
	case v.int32s != nil:
		return v.int32s.byteSize()
	case v.float16s != nil:
		return v.float16s.byteSize()
	case v.int8s != nil:
		return v.int8s.byteSize()
	case v.uint8s != nil:
		return v.uint8s.byteSize()
	default:
		return 0
	}
}

func (v extValue) cloneTensor() (out *Tensor, err error) {
	var t Tensor
	switch {
	case v.bools != nil:
		if t.bools, err = v.bools.clone(); err != nil {
			return nil, fmt.Errorf("clone requested bool output: %w", err)
		}
	case v.int32s != nil:
		if t.int32s, err = v.int32s.clone(); err != nil {
			return nil, fmt.Errorf("clone requested int32 output: %w", err)
		}
	case v.float16s != nil:
		if t.float16s, err = v.float16s.clone(); err != nil {
			return nil, fmt.Errorf("clone requested float16 output: %w", err)
		}
	case v.int8s != nil:
		if t.int8s, err = v.int8s.clone(); err != nil {
			return nil, fmt.Errorf("clone requested int8 output: %w", err)
		}
	case v.uint8s != nil:
		if t.uint8s, err = v.uint8s.clone(); err != nil {
			return nil, fmt.Errorf("clone requested uint8 output: %w", err)
		}
	default:
		return nil, fmt.Errorf("%w: clone empty extended output", ErrInvalidModel)
	}

	return &t, nil
}

func (v extValue) recycle() {
	if v.int32s != nil && v.int32s.pooled {
		v.int32s.pooled = false
		releaseInt32ScratchSlice(v.int32s.values)
		v.int32s.values = nil
	}

	if v.uint8s != nil && v.uint8s.pooled {
		v.uint8s.pooled = false
		releaseUint8ScratchSlice(v.uint8s.values)
		v.uint8s.values = nil
	}
}

func (v extValue) toConstant(name string) (out *graph.Constant) {
	switch {
	case v.bools != nil:
		return graph.NewBoolConstant(name, v.bools.shape, v.bools.values)
	case v.int32s != nil:
		return graph.NewInt32Constant(name, v.int32s.shape, v.int32s.values)
	case v.float16s != nil:
		return graph.NewFloat16Constant(name, v.float16s.shape, v.float16s.values)
	case v.int8s != nil:
		return graph.NewInt8Constant(name, v.int8s.shape, v.int8s.values)
	case v.uint8s != nil:
		return graph.NewUint8Constant(name, v.uint8s.shape, v.uint8s.values)
	default:
		return nil
	}
}

func valueSlotMeta(numeric *tensor.Tensor, ext extValue) (dataType DataType, shape []int64, byteSize int64) {
	if !ext.isZero() {
		return ext.dataType(), ext.shape(), ext.byteSize()
	}

	if numeric != nil {
		return numeric.DataType(), numeric.Shape(), numeric.ByteSize()
	}

	return Invalid, nil, 0
}

func extAt(extInputs []extValue, slot int) (out extValue) {
	if slot < 0 || slot >= len(extInputs) {
		return extValue{}
	}

	return extInputs[slot]
}
