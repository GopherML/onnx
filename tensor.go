package onnx

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
)

// NewTensor constructs a zero-filled Tensor with an owned concrete shape.
// Scalar shapes have one element; a zero dimension produces an empty tensor.
// Size validation checks representability, rather than imposing a memory quota.
func NewTensor(dataType DataType, shape []int64) (out *Tensor, err error) {
	var t Tensor
	if dataType == Bool {
		if t.bools, err = newZeroBoolTensor(shape); err != nil {
			return nil, fmt.Errorf("%w: create tensor: %w", ErrInvalidArgument, err)
		}

		return &t, nil
	}

	if t.value, err = tensor.New(dataType, shape); err != nil {
		return nil, fmt.Errorf("%w: create tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewFloat32 constructs a Tensor by copying shape and row-major values.
// The value count must exactly match the concrete shape, including empty shapes.
func NewFloat32(shape []int64, values []float32) (out *Tensor, err error) {
	var t Tensor
	if t.value, err = tensor.FromFloat32(shape, values); err != nil {
		return nil, fmt.Errorf("%w: create float32 tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewInt64 constructs a Tensor by copying shape and exact signed integer values.
// Integer payloads never pass through floating-point storage.
func NewInt64(shape []int64, values []int64) (out *Tensor, err error) {
	var t Tensor
	if t.value, err = tensor.FromInt64(shape, values); err != nil {
		return nil, fmt.Errorf("%w: create int64 tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewBool constructs a Tensor by copying shape and row-major boolean values.
// The value count must exactly match the concrete shape, including empty shapes.
func NewBool(shape []int64, values []bool) (out *Tensor, err error) {
	var t Tensor
	if t.bools, err = newBoolTensor(shape, values); err != nil {
		return nil, fmt.Errorf("%w: create bool tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// Tensor is an immutable facade over owned, contiguous backend tensor storage.
// Constructors, shape/value accessors, and Clone copy their arguments or results.
// Values may be shared across sessions and concurrent readers. Runtime outputs
// remain valid after subsequent runs or closure; no method exposes a writable
// backend destination. Nil and zero Tensor values are invalid, not scalar values.
type Tensor struct {
	value *tensor.Tensor
	bools *boolTensor
}

// Validate reports invalid receivers or backend storage.
func (t *Tensor) Validate() (err error) {
	if t == nil {
		return ErrInvalidArgument
	}

	if t.value != nil && t.bools != nil {
		return ErrInvalidArgument
	}

	if t.bools != nil {
		if err = t.bools.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	}

	if t.value == nil {
		return ErrInvalidArgument
	}

	if err = t.value.Validate(); err != nil {
		return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
	}

	return nil
}

// DataType returns Invalid for a nil or invalid receiver.
func (t *Tensor) DataType() (dataType DataType) {
	if t == nil || (t.value != nil && t.bools != nil) {
		return Invalid
	}

	if t.bools != nil {
		if t.bools.validate() != nil {
			return Invalid
		}

		return Bool
	}

	return t.value.DataType()
}

// Shape returns an owned copy, or nil for a nil or invalid receiver.
func (t *Tensor) Shape() (shape []int64) {
	if t == nil || (t.value != nil && t.bools != nil) {
		return nil
	}

	if t.bools != nil {
		if t.bools.validate() != nil {
			return nil
		}

		return t.bools.shapeCopy()
	}

	return t.value.Shape()
}

// Rank returns the dimension count, or zero for a nil or invalid receiver.
func (t *Tensor) Rank() (rank int) {
	if t == nil || (t.value != nil && t.bools != nil) {
		return 0
	}

	if t.bools != nil {
		if t.bools.validate() != nil {
			return 0
		}

		return t.bools.rank()
	}

	return t.value.Rank()
}

// Len returns the element count, or zero for a nil or invalid receiver.
func (t *Tensor) Len() (elements int64) {
	if t == nil || (t.value != nil && t.bools != nil) {
		return 0
	}

	if t.bools != nil {
		if t.bools.validate() != nil {
			return 0
		}

		return t.bools.len()
	}

	return t.value.Len()
}

// ByteSize returns numeric payload bytes, excluding shape/allocation overhead.
// A nil or invalid receiver has zero payload bytes.
func (t *Tensor) ByteSize() (bytes int64) {
	if t == nil || (t.value != nil && t.bools != nil) {
		return 0
	}

	if t.bools != nil {
		if t.bools.validate() != nil {
			return 0
		}

		return t.bools.byteSize()
	}

	return t.value.ByteSize()
}

// Float32Values returns an owned copy, rejecting invalid or non-float32 tensors.
func (t *Tensor) Float32Values() (values []float32, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.bools != nil {
		return nil, fmt.Errorf("%w: read float32 tensor: tensor has data type %d", ErrInvalidArgument, Bool)
	}

	if values, err = t.value.Float32Values(); err != nil {
		return nil, fmt.Errorf("%w: read float32 tensor: %w", ErrInvalidArgument, err)
	}

	return values, nil
}

// Int64Values returns an owned exact copy, rejecting invalid or non-int64 tensors.
func (t *Tensor) Int64Values() (values []int64, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.bools != nil {
		return nil, fmt.Errorf("%w: read int64 tensor: tensor has data type %d", ErrInvalidArgument, Bool)
	}

	if values, err = t.value.Int64Values(); err != nil {
		return nil, fmt.Errorf("%w: read int64 tensor: %w", ErrInvalidArgument, err)
	}

	return values, nil
}

// BoolValues returns an owned copy, rejecting invalid or non-bool tensors.
func (t *Tensor) BoolValues() (values []bool, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.bools == nil {
		return nil, fmt.Errorf("%w: read bool tensor: tensor has data type %d", ErrInvalidArgument, t.value.DataType())
	}

	return t.bools.boolValues(), nil
}

// Clone returns independent copies of the shape and numeric storage.
func (t *Tensor) Clone() (out *Tensor, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	var cloned Tensor
	if t.bools != nil {
		if cloned.bools, err = t.bools.clone(); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	}

	if cloned.value, err = t.value.Clone(); err != nil {
		return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
	}

	return &cloned, nil
}
