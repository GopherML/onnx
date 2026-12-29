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
	switch dataType {
	case Bool:
		if t.bools, err = newZeroBoolTensor(shape); err != nil {
			return nil, fmt.Errorf("%w: create tensor: %w", ErrInvalidArgument, err)
		}

		return &t, nil
	case Int32:
		if t.int32s, err = newZeroScalarTensor[int32](Int32, shape); err != nil {
			return nil, fmt.Errorf("%w: create tensor: %w", ErrInvalidArgument, err)
		}

		return &t, nil
	case Float16:
		if t.float16s, err = newZeroScalarTensor[uint16](Float16, shape); err != nil {
			return nil, fmt.Errorf("%w: create tensor: %w", ErrInvalidArgument, err)
		}

		return &t, nil
	case Int8:
		if t.int8s, err = newZeroScalarTensor[int8](Int8, shape); err != nil {
			return nil, fmt.Errorf("%w: create tensor: %w", ErrInvalidArgument, err)
		}

		return &t, nil
	case Uint8:
		if t.uint8s, err = newZeroScalarTensor[uint8](Uint8, shape); err != nil {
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

// NewFloat32Borrowed constructs a Float32 Tensor that borrows values without
// allocating or copying the payload slice. Shape is copied (without heap
// allocation for rank <= 8) so the caller may mutate shape after construction.
// The value count must exactly match the concrete shape, including empty shapes.
//
// The caller retains ownership of values and must not mutate values while the
// Tensor is passed to Session.Run or shared concurrently. Float32Values and
// Clone still return owned defensive copies.
func NewFloat32Borrowed(shape []int64, values []float32) (out *Tensor, err error) {
	var elements int64
	if elements, _, err = tensor.ValidateShape(shape, Float32); err != nil {
		return nil, fmt.Errorf("%w: create borrowed float32 tensor: %w", ErrInvalidArgument, err)
	}

	if int64(len(values)) != elements {
		return nil, fmt.Errorf("%w: create borrowed float32 tensor: values length %d does not match shape elements %d", ErrInvalidArgument, len(values), elements)
	}

	b := &borrowedFloat32{
		values:      values,
		rankLen:     len(shape),
		initialized: true,
	}
	if len(shape) <= len(b.inlineShape) {
		copy(b.inlineShape[:], shape)
	} else {
		b.extraShape = make([]int64, len(shape))
		copy(b.extraShape, shape)
	}

	return &Tensor{float32s: b}, nil
}

type borrowedFloat32 struct {
	values      []float32
	inlineShape [8]int64
	extraShape  []int64
	rankLen     int
	initialized bool
}

func (b *borrowedFloat32) shapeSlice() []int64 {
	if b.extraShape != nil {
		return b.extraShape
	}

	return b.inlineShape[:b.rankLen]
}

func (b *borrowedFloat32) shapeCopy() []int64 {
	src := b.shapeSlice()
	out := make([]int64, len(src))
	copy(out, src)
	return out
}

func (b *borrowedFloat32) validate() error {
	if b == nil || !b.initialized {
		return fmt.Errorf("borrowed float32 tensor is uninitialized")
	}

	elements, _, err := tensor.ValidateShape(b.shapeSlice(), Float32)
	if err != nil {
		return err
	}

	if int64(len(b.values)) != elements {
		return fmt.Errorf("borrowed float32 storage length %d does not match shape elements %d", len(b.values), elements)
	}

	return nil
}

func (b *borrowedFloat32) byteSize() int64 {
	return int64(len(b.values)) * 4
}

func (b *borrowedFloat32) valuesCopy() []float32 {
	out := make([]float32, len(b.values))
	copy(out, b.values)
	return out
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

// NewInt32 constructs a Tensor by copying shape and exact signed 32-bit integer values.
// The value count must exactly match the concrete shape, including empty shapes.
func NewInt32(shape []int64, values []int32) (out *Tensor, err error) {
	var t Tensor
	if t.int32s, err = newScalarTensor(Int32, shape, values); err != nil {
		return nil, fmt.Errorf("%w: create int32 tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewFloat16 constructs a Tensor by copying shape and IEEE 754 binary16 bit patterns.
// The bit count must exactly match the concrete shape, including empty shapes.
func NewFloat16(shape []int64, bits []uint16) (out *Tensor, err error) {
	var t Tensor
	if t.float16s, err = newScalarTensor(Float16, shape, bits); err != nil {
		return nil, fmt.Errorf("%w: create float16 tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewInt8 constructs a Tensor by copying shape and exact signed 8-bit integer values.
// The value count must exactly match the concrete shape, including empty shapes.
func NewInt8(shape []int64, values []int8) (out *Tensor, err error) {
	var t Tensor
	if t.int8s, err = newScalarTensor(Int8, shape, values); err != nil {
		return nil, fmt.Errorf("%w: create int8 tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewUint8 constructs a Tensor by copying shape and exact unsigned 8-bit integer values.
// The value count must exactly match the concrete shape, including empty shapes.
func NewUint8(shape []int64, values []uint8) (out *Tensor, err error) {
	var t Tensor
	if t.uint8s, err = newScalarTensor(Uint8, shape, values); err != nil {
		return nil, fmt.Errorf("%w: create uint8 tensor: %w", ErrInvalidArgument, err)
	}

	return &t, nil
}

// NewUint8Borrowed constructs a Uint8 Tensor that borrows values without
// allocating or copying the payload slice. Shape is copied so the caller may
// mutate shape after construction. The value count must exactly match the
// concrete shape, including empty shapes.
//
// The caller retains ownership of values and must not mutate values while the
// Tensor is passed to Session.Run or shared concurrently. Uint8Values and
// Clone still return owned defensive copies.
func NewUint8Borrowed(shape []int64, values []uint8) (out *Tensor, err error) {
	elements, _, err := validateShape(shape, Uint8)
	if err != nil {
		return nil, fmt.Errorf("%w: create borrowed uint8 tensor: %w", ErrInvalidArgument, err)
	}

	if int64(len(values)) != elements {
		return nil, fmt.Errorf("%w: create borrowed uint8 tensor: values length %d does not match shape elements %d", ErrInvalidArgument, len(values), elements)
	}

	return &Tensor{uint8s: newOwnedScalarTensor(Uint8, shape, values)}, nil
}

// Tensor is an immutable facade over owned, contiguous backend tensor storage.
// Constructors, shape/value accessors, and Clone copy their arguments or results.
// Values may be shared across sessions and concurrent readers. Runtime outputs
// remain valid after subsequent runs or closure; no method exposes a writable
// backend destination. Nil and zero Tensor values are invalid, not scalar values.
type Tensor struct {
	value    *tensor.Tensor
	float32s *borrowedFloat32
	bools    *boolTensor
	int32s   *scalarTensor[int32]
	float16s *scalarTensor[uint16]
	int8s    *scalarTensor[int8]
	uint8s   *scalarTensor[uint8]
}

func (t *Tensor) storageCount() (count int) {
	if t.value != nil {
		count++
	}

	if t.float32s != nil {
		count++
	}

	if t.bools != nil {
		count++
	}

	if t.int32s != nil {
		count++
	}

	if t.float16s != nil {
		count++
	}

	if t.int8s != nil {
		count++
	}

	if t.uint8s != nil {
		count++
	}

	return count
}

// Validate reports invalid receivers or backend storage.
func (t *Tensor) Validate() (err error) {
	if t == nil || t.storageCount() != 1 {
		return ErrInvalidArgument
	}

	switch {
	case t.float32s != nil:
		if err = t.float32s.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	case t.bools != nil:
		if err = t.bools.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	case t.int32s != nil:
		if err = t.int32s.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	case t.float16s != nil:
		if err = t.float16s.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	case t.int8s != nil:
		if err = t.int8s.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	case t.uint8s != nil:
		if err = t.uint8s.validate(); err != nil {
			return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
		}

		return nil
	}

	if err = t.value.Validate(); err != nil {
		return fmt.Errorf("%w: validate tensor: %w", ErrInvalidArgument, err)
	}

	return nil
}

// DataType returns Invalid for a nil or invalid receiver.
func (t *Tensor) DataType() (dataType DataType) {
	if t == nil || t.storageCount() != 1 {
		return Invalid
	}

	switch {
	case t.float32s != nil:
		if t.float32s.validate() != nil {
			return Invalid
		}

		return Float32
	case t.bools != nil:
		if t.bools.validate() != nil {
			return Invalid
		}

		return Bool
	case t.int32s != nil:
		if t.int32s.validate() != nil {
			return Invalid
		}

		return Int32
	case t.float16s != nil:
		if t.float16s.validate() != nil {
			return Invalid
		}

		return Float16
	case t.int8s != nil:
		if t.int8s.validate() != nil {
			return Invalid
		}

		return Int8
	case t.uint8s != nil:
		if t.uint8s.validate() != nil {
			return Invalid
		}

		return Uint8
	}

	return t.value.DataType()
}

// Shape returns an owned copy, or nil for a nil or invalid receiver.
func (t *Tensor) Shape() (shape []int64) {
	if t == nil || t.storageCount() != 1 {
		return nil
	}

	switch {
	case t.float32s != nil:
		if t.float32s.validate() != nil {
			return nil
		}

		return t.float32s.shapeCopy()
	case t.bools != nil:
		if t.bools.validate() != nil {
			return nil
		}

		return t.bools.shapeCopy()
	case t.int32s != nil:
		if t.int32s.validate() != nil {
			return nil
		}

		return t.int32s.shapeCopy()
	case t.float16s != nil:
		if t.float16s.validate() != nil {
			return nil
		}

		return t.float16s.shapeCopy()
	case t.int8s != nil:
		if t.int8s.validate() != nil {
			return nil
		}

		return t.int8s.shapeCopy()
	case t.uint8s != nil:
		if t.uint8s.validate() != nil {
			return nil
		}

		return t.uint8s.shapeCopy()
	}

	return t.value.Shape()
}

// Rank returns the dimension count, or zero for a nil or invalid receiver.
func (t *Tensor) Rank() (rank int) {
	if t == nil || t.storageCount() != 1 {
		return 0
	}

	switch {
	case t.float32s != nil:
		if t.float32s.validate() != nil {
			return 0
		}

		return t.float32s.rankLen
	case t.bools != nil:
		if t.bools.validate() != nil {
			return 0
		}

		return t.bools.rank()
	case t.int32s != nil:
		if t.int32s.validate() != nil {
			return 0
		}

		return t.int32s.rank()
	case t.float16s != nil:
		if t.float16s.validate() != nil {
			return 0
		}

		return t.float16s.rank()
	case t.int8s != nil:
		if t.int8s.validate() != nil {
			return 0
		}

		return t.int8s.rank()
	case t.uint8s != nil:
		if t.uint8s.validate() != nil {
			return 0
		}

		return t.uint8s.rank()
	}

	return t.value.Rank()
}

// Len returns the element count, or zero for a nil or invalid receiver.
func (t *Tensor) Len() (elements int64) {
	if t == nil || t.storageCount() != 1 {
		return 0
	}

	switch {
	case t.float32s != nil:
		if t.float32s.validate() != nil {
			return 0
		}

		return int64(len(t.float32s.values))
	case t.bools != nil:
		if t.bools.validate() != nil {
			return 0
		}

		return t.bools.len()
	case t.int32s != nil:
		if t.int32s.validate() != nil {
			return 0
		}

		return t.int32s.len()
	case t.float16s != nil:
		if t.float16s.validate() != nil {
			return 0
		}

		return t.float16s.len()
	case t.int8s != nil:
		if t.int8s.validate() != nil {
			return 0
		}

		return t.int8s.len()
	case t.uint8s != nil:
		if t.uint8s.validate() != nil {
			return 0
		}

		return t.uint8s.len()
	}

	return t.value.Len()
}

// ByteSize returns numeric payload bytes, excluding shape/allocation overhead.
// A nil or invalid receiver has zero payload bytes.
func (t *Tensor) ByteSize() (bytes int64) {
	if t == nil || t.storageCount() != 1 {
		return 0
	}

	switch {
	case t.float32s != nil:
		if t.float32s.validate() != nil {
			return 0
		}

		return t.float32s.byteSize()
	case t.bools != nil:
		if t.bools.validate() != nil {
			return 0
		}

		return t.bools.byteSize()
	case t.int32s != nil:
		if t.int32s.validate() != nil {
			return 0
		}

		return t.int32s.byteSize()
	case t.float16s != nil:
		if t.float16s.validate() != nil {
			return 0
		}

		return t.float16s.byteSize()
	case t.int8s != nil:
		if t.int8s.validate() != nil {
			return 0
		}

		return t.int8s.byteSize()
	case t.uint8s != nil:
		if t.uint8s.validate() != nil {
			return 0
		}

		return t.uint8s.byteSize()
	}

	return t.value.ByteSize()
}

// Float32Values returns an owned copy, rejecting invalid or non-float32 tensors.
func (t *Tensor) Float32Values() (values []float32, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.float32s != nil {
		return t.float32s.valuesCopy(), nil
	}

	if t.value == nil {
		return nil, fmt.Errorf("%w: read float32 tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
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

	if t.value == nil {
		return nil, fmt.Errorf("%w: read int64 tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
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
		return nil, fmt.Errorf("%w: read bool tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
	}

	return t.bools.boolValues(), nil
}

// Int32Values returns an owned exact copy, rejecting invalid or non-int32 tensors.
func (t *Tensor) Int32Values() (values []int32, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.int32s == nil {
		return nil, fmt.Errorf("%w: read int32 tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
	}

	return t.int32s.valuesCopy(), nil
}

// Float16Values returns an owned copy of the binary16 bits, rejecting invalid or non-float16 tensors.
func (t *Tensor) Float16Values() (bits []uint16, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.float16s == nil {
		return nil, fmt.Errorf("%w: read float16 tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
	}

	return t.float16s.valuesCopy(), nil
}

// Int8Values returns an owned exact copy, rejecting invalid or non-int8 tensors.
func (t *Tensor) Int8Values() (values []int8, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.int8s == nil {
		return nil, fmt.Errorf("%w: read int8 tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
	}

	return t.int8s.valuesCopy(), nil
}

// Uint8Values returns an owned exact copy, rejecting invalid or non-uint8 tensors.
func (t *Tensor) Uint8Values() (values []uint8, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	if t.uint8s == nil {
		return nil, fmt.Errorf("%w: read uint8 tensor: tensor has data type %d", ErrInvalidArgument, t.DataType())
	}

	return t.uint8s.valuesCopy(), nil
}

// Clone returns independent copies of the shape and numeric storage.
func (t *Tensor) Clone() (out *Tensor, err error) {
	if err = t.Validate(); err != nil {
		return nil, err
	}

	var cloned Tensor
	switch {
	case t.float32s != nil:
		if cloned.value, err = tensor.FromFloat32(t.float32s.shapeSlice(), t.float32s.values); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	case t.bools != nil:
		if cloned.bools, err = t.bools.clone(); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	case t.int32s != nil:
		if cloned.int32s, err = t.int32s.clone(); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	case t.float16s != nil:
		if cloned.float16s, err = t.float16s.clone(); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	case t.int8s != nil:
		if cloned.int8s, err = t.int8s.clone(); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	case t.uint8s != nil:
		if cloned.uint8s, err = t.uint8s.clone(); err != nil {
			return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
		}

		return &cloned, nil
	}

	if cloned.value, err = t.value.Clone(); err != nil {
		return nil, fmt.Errorf("%w: clone tensor: %w", ErrInvalidArgument, err)
	}

	return &cloned, nil
}
