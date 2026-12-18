package onnx

import (
	"fmt"
	"slices"
)

func newScalarTensor[T int32 | uint16 | int8 | uint8](dataType DataType, shape []int64, values []T) (out *scalarTensor[T], err error) {
	var elements int64
	if elements, _, err = validateShape(shape, dataType); err != nil {
		return nil, err
	}

	if int64(len(values)) != elements {
		return nil, fmt.Errorf("scalar values length mismatch: got %d, want %d", len(values), elements)
	}

	var s scalarTensor[T]
	s.dataType = dataType
	s.shape = make([]int64, len(shape))
	copy(s.shape, shape)
	s.values = make([]T, len(values))
	copy(s.values, values)
	s.identity = new(byte)
	return &s, nil
}

func newZeroScalarTensor[T int32 | uint16 | int8 | uint8](dataType DataType, shape []int64) (out *scalarTensor[T], err error) {
	var elements int64
	if elements, _, err = validateShape(shape, dataType); err != nil {
		return nil, err
	}

	var s scalarTensor[T]
	s.dataType = dataType
	s.shape = make([]int64, len(shape))
	copy(s.shape, shape)
	s.values = make([]T, int(elements))
	s.identity = new(byte)
	return &s, nil
}

// newOwnedScalarTensor wraps caller-allocated shape and values without copying.
// The caller must have validated shape and length and must not mutate either slice.
func newOwnedScalarTensor[T int32 | uint16 | int8 | uint8](dataType DataType, shape []int64, values []T) (out *scalarTensor[T]) {
	var s scalarTensor[T]
	s.dataType = dataType
	s.shape = make([]int64, len(shape))
	copy(s.shape, shape)
	s.values = values
	s.identity = new(byte)
	return &s
}

func newOwnedPooledScalarTensor[T int32 | uint16 | int8 | uint8](dataType DataType, shape []int64, values []T) (out *scalarTensor[T]) {
	var s scalarTensor[T]
	s.dataType = dataType
	s.shape = make([]int64, len(shape))
	copy(s.shape, shape)
	s.values = values
	s.identity = new(byte)
	s.pooled = true
	return &s
}

// scalarTensor owns contiguous row-major scalar storage for extended dtypes (Int32, Float16, Int8, Uint8).
type scalarTensor[T int32 | uint16 | int8 | uint8] struct {
	dataType DataType
	shape    []int64
	values   []T
	identity *byte
	pooled   bool
}

func (s *scalarTensor[T]) validate() (err error) {
	if s == nil || s.identity == nil {
		return fmt.Errorf("scalar tensor is uninitialized")
	}

	var elements int64
	if elements, _, err = validateShape(s.shape, s.dataType); err != nil {
		return err
	}

	if int64(len(s.values)) != elements {
		return fmt.Errorf("scalar storage length %d does not match shape elements %d", len(s.values), elements)
	}

	return nil
}

func (s *scalarTensor[T]) shapeCopy() (shape []int64) {
	shape = make([]int64, len(s.shape))
	copy(shape, s.shape)
	return shape
}

func (s *scalarTensor[T]) rank() (rank int) {
	return len(s.shape)
}

func (s *scalarTensor[T]) len() (elements int64) {
	return int64(len(s.values))
}

func (s *scalarTensor[T]) byteSize() (bytes int64) {
	switch s.dataType {
	case Int32:
		return int64(len(s.values)) * 4
	case Float16:
		return int64(len(s.values)) * 2
	default:
		return int64(len(s.values))
	}
}

func (s *scalarTensor[T]) valuesCopy() (values []T) {
	return slices.Clone(s.values)
}

func (s *scalarTensor[T]) clone() (out *scalarTensor[T], err error) {
	if err = s.validate(); err != nil {
		return nil, err
	}

	return newScalarTensor(s.dataType, s.shape, s.values)
}
