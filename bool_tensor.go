package onnx

import (
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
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
	if dataType != Bool {
		return tensor.ValidateShape(shape, dataType)
	}

	maxHostIndex := int64(int(^uint(0) >> 1))
	empty := false
	for axis, dimension := range shape {
		if dimension < 0 || dimension > maxHostIndex {
			return 0, 0, fmt.Errorf("tensor: dimension cannot be a host index: axis=%d dimension=%d", axis, dimension)
		}

		if dimension == 0 {
			empty = true
		}
	}

	if empty {
		return 0, 0, nil
	}

	elements = 1
	for axis, dimension := range shape {
		if dimension != 0 && elements > maxHostIndex/dimension {
			return 0, 0, fmt.Errorf("tensor: dimension product is invalid at axis %d", axis)
		}

		elements *= dimension
	}

	return elements, elements, nil
}
