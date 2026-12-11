package onnx

import (
	"fmt"
	"slices"

	"github.com/GopherML/onnx/internal/decode"
)

func newBoolTensor(shape []int64, values []bool) (out *boolTensor, err error) {
	var elements int64
	if elements, _, err = validateShape(shape, Bool); err != nil {
		return nil, err
	}

	if int64(len(values)) != elements {
		return nil, fmt.Errorf("bool values length mismatch: got %d, want %d", len(values), elements)
	}

	var b boolTensor
	b.shape = make([]int64, len(shape))
	copy(b.shape, shape)
	b.values = make([]bool, len(values))
	copy(b.values, values)
	b.identity = new(byte)
	return &b, nil
}

func newZeroBoolTensor(shape []int64) (out *boolTensor, err error) {
	var elements int64
	if elements, _, err = validateShape(shape, Bool); err != nil {
		return nil, err
	}

	var b boolTensor
	b.shape = make([]int64, len(shape))
	copy(b.shape, shape)
	b.values = make([]bool, int(elements))
	b.identity = new(byte)
	return &b, nil
}

// newOwnedBoolTensor wraps caller-allocated shape and values without copying.
// The caller must have validated shape and length and must not mutate either slice.
func newOwnedBoolTensor(shape []int64, values []bool) (out *boolTensor) {
	var b boolTensor
	b.shape = make([]int64, len(shape))
	copy(b.shape, shape)
	b.values = values
	b.identity = new(byte)
	return &b
}

// boolTensor owns contiguous row-major boolean storage and a concrete shape.
type boolTensor struct {
	shape    []int64
	values   []bool
	identity *byte
}

func (b *boolTensor) validate() (err error) {
	if b == nil || b.identity == nil {
		return fmt.Errorf("bool tensor is uninitialized")
	}

	var elements int64
	if elements, _, err = validateShape(b.shape, Bool); err != nil {
		return err
	}

	if int64(len(b.values)) != elements {
		return fmt.Errorf("bool storage length %d does not match shape elements %d", len(b.values), elements)
	}

	return nil
}

func (b *boolTensor) shapeCopy() (shape []int64) {
	shape = make([]int64, len(b.shape))
	copy(shape, b.shape)
	return shape
}

func (b *boolTensor) rank() (rank int) {
	return len(b.shape)
}

func (b *boolTensor) len() (elements int64) {
	return int64(len(b.values))
}

func (b *boolTensor) byteSize() (bytes int64) {
	return int64(len(b.values))
}

func (b *boolTensor) boolValues() (values []bool) {
	return slices.Clone(b.values)
}

func (b *boolTensor) clone() (out *boolTensor, err error) {
	if err = b.validate(); err != nil {
		return nil, err
	}

	return newBoolTensor(b.shape, b.values)
}

func validateShape(shape []int64, dataType DataType) (elements, bytes int64, err error) {
	return decode.ValidateShape(shape, dataType)
}
