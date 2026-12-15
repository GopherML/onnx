package graph

import (
	"context"
	"fmt"
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/onnxpb"
)

func newConstant(ctx context.Context, decoder *decode.TensorDecoder, wire *onnxpb.TensorProto) (out *Constant, err error) {
	var c Constant
	if c.metadata, err = properties(wire.GetMetadataProps()); err != nil {
		return nil, err
	}

	var decoded decode.DecodedTensor
	if decoded, err = decoder.DecodeTensor(ctx, wire); err != nil {
		return nil, err
	}

	c.value = decoded.Numeric
	if c.value == nil {
		c.dataType = decoded.DataType
		c.extShape = decoded.Shape
		c.bools = decoded.Bools
		c.int32s = decoded.Int32s
		c.float16s = decoded.Float16s
		c.int8s = decoded.Int8s
		c.uint8s = decoded.Uint8s
	}

	c.name = wire.GetName()
	c.docString = wire.GetDocString()
	return &c, nil
}

func newAttributeConstant(ctx context.Context, decoder *decode.TensorDecoder, attribute Attribute) (out *Constant, err error) {
	var (
		c        Constant
		shape    []int64
		floats   []float32
		integers []int64
		dataType tensor.DataType
	)

	switch attribute.Name {
	case "value_float":
		dataType, floats = tensor.Float32, []float32{attribute.Float}
	case "value_floats":
		dataType, floats, shape = tensor.Float32, attribute.Floats, []int64{int64(len(attribute.Floats))}
	case "value_int":
		dataType, integers = tensor.Int64, []int64{attribute.Int}
	case "value_ints":
		dataType, integers, shape = tensor.Int64, attribute.Ints, []int64{int64(len(attribute.Ints))}
	}
	if c.value, err = decoder.Materialize(ctx, shape, floats, integers, dataType); err != nil {
		return nil, err
	}

	return &c, nil
}

// NewConstant wraps an owned immutable tensor as a Constant.
func NewConstant(name string, value *tensor.Tensor) (out *Constant) {
	var c Constant
	c.name = name
	c.value = value
	return &c
}

// NewBoolConstant wraps owned boolean shape and values as an immutable Constant.
func NewBoolConstant(name string, shape []int64, values []bool) (out *Constant) {
	var c Constant
	c.name = name
	c.dataType = Bool
	c.extShape = make([]int64, len(shape))
	copy(c.extShape, shape)
	c.bools = slices.Clone(values)
	return &c
}

// NewInt32Constant wraps owned int32 shape and values as an immutable Constant.
func NewInt32Constant(name string, shape []int64, values []int32) (out *Constant) {
	var c Constant
	c.name = name
	c.dataType = Int32
	c.extShape = make([]int64, len(shape))
	copy(c.extShape, shape)
	c.int32s = slices.Clone(values)
	return &c
}

// NewFloat16Constant wraps owned binary16 shape and bit patterns as an immutable Constant.
func NewFloat16Constant(name string, shape []int64, bits []uint16) (out *Constant) {
	var c Constant
	c.name = name
	c.dataType = Float16
	c.extShape = make([]int64, len(shape))
	copy(c.extShape, shape)
	c.float16s = slices.Clone(bits)
	return &c
}

// NewInt8Constant wraps owned int8 shape and values as an immutable Constant.
func NewInt8Constant(name string, shape []int64, values []int8) (out *Constant) {
	var c Constant
	c.name = name
	c.dataType = Int8
	c.extShape = make([]int64, len(shape))
	copy(c.extShape, shape)
	c.int8s = slices.Clone(values)
	return &c
}

// NewUint8Constant wraps owned uint8 shape and values as an immutable Constant.
func NewUint8Constant(name string, shape []int64, values []uint8) (out *Constant) {
	var c Constant
	c.name = name
	c.dataType = Uint8
	c.extShape = make([]int64, len(shape))
	copy(c.extShape, shape)
	c.uint8s = slices.Clone(values)
	return &c
}

// Constant owns an immutable decoded tensor. Execution may borrow it only as a
// read-only source; writable consumers must Clone and budget the copy first.
// Typed accessors also copy and require budgeted snapshots.
type Constant struct {
	name      string
	docString string
	metadata  []Property
	value     *tensor.Tensor
	dataType  tensor.DataType
	extShape  []int64
	bools     []bool
	int32s    []int32
	float16s  []uint16
	int8s     []int8
	uint8s    []uint8
}

// Name returns the initializer or optional attribute tensor label.
func (c *Constant) Name() (name string) { return c.name }

// DocString returns preserved tensor documentation.
func (c *Constant) DocString() (doc string) { return c.docString }

// Metadata returns an independent metadata snapshot.
func (c *Constant) Metadata() (metadata []Property) { return slices.Clone(c.metadata) }

// DataType returns the exact numerical storage type.
func (c *Constant) DataType() (dataType tensor.DataType) {
	if c.value != nil {
		return c.value.DataType()
	}

	return c.dataType
}

// Rank returns the concrete rank without allocating a shape snapshot.
func (c *Constant) Rank() (rank int) {
	if c.value != nil {
		return c.value.Rank()
	}

	return len(c.extShape)
}

// Len returns the element count without allocating a shape snapshot.
func (c *Constant) Len() (elements int64) {
	if c.value != nil {
		return c.value.Len()
	}

	switch c.dataType {
	case Bool:
		return int64(len(c.bools))
	case Int32:
		return int64(len(c.int32s))
	case Float16:
		return int64(len(c.float16s))
	case Int8:
		return int64(len(c.int8s))
	case Uint8:
		return int64(len(c.uint8s))
	default:
		return 0
	}
}

// Shape returns an independent concrete shape.
func (c *Constant) Shape() (shape []int64) {
	if c.value != nil {
		return c.value.Shape()
	}

	shape = make([]int64, len(c.extShape))
	copy(shape, c.extShape)
	return shape
}

// ByteSize returns owned numerical bytes, excluding metadata.
func (c *Constant) ByteSize() (bytes int64) {
	if c.value != nil {
		return c.value.ByteSize()
	}

	switch c.dataType {
	case Bool:
		return int64(len(c.bools))
	case Int32:
		return int64(len(c.int32s)) * 4
	case Float16:
		return int64(len(c.float16s)) * 2
	case Int8:
		return int64(len(c.int8s))
	case Uint8:
		return int64(len(c.uint8s))
	default:
		return 0
	}
}

// Float32Values returns an owned float32 snapshot, preserving float bits.
func (c *Constant) Float32Values() (values []float32, err error) {
	if c.value == nil {
		return nil, fmt.Errorf("tensor: float32 values requested from data type %d", c.dataType)
	}

	return c.value.Float32Values()
}

// Int64Values returns an owned int64 snapshot without floating conversion.
func (c *Constant) Int64Values() (values []int64, err error) {
	if c.value == nil {
		return nil, fmt.Errorf("tensor: int64 values requested from data type %d", c.dataType)
	}

	return c.value.Int64Values()
}

// BoolValues returns an owned bool snapshot.
func (c *Constant) BoolValues() (values []bool, err error) {
	if c.dataType != Bool {
		return nil, fmt.Errorf("tensor: bool values requested from data type %d", c.DataType())
	}

	return slices.Clone(c.bools), nil
}

// Int32Values returns an owned int32 snapshot.
func (c *Constant) Int32Values() (values []int32, err error) {
	if c.dataType != Int32 {
		return nil, fmt.Errorf("tensor: int32 values requested from data type %d", c.DataType())
	}

	return slices.Clone(c.int32s), nil
}

// Float16Values returns an owned binary16 snapshot.
func (c *Constant) Float16Values() (bits []uint16, err error) {
	if c.dataType != Float16 {
		return nil, fmt.Errorf("tensor: float16 values requested from data type %d", c.DataType())
	}

	return slices.Clone(c.float16s), nil
}

// Int8Values returns an owned int8 snapshot.
func (c *Constant) Int8Values() (values []int8, err error) {
	if c.dataType != Int8 {
		return nil, fmt.Errorf("tensor: int8 values requested from data type %d", c.DataType())
	}

	return slices.Clone(c.int8s), nil
}

// Uint8Values returns an owned uint8 snapshot.
func (c *Constant) Uint8Values() (values []uint8, err error) {
	if c.dataType != Uint8 {
		return nil, fmt.Errorf("tensor: uint8 values requested from data type %d", c.DataType())
	}

	return slices.Clone(c.uint8s), nil
}

// Clone returns independent backend storage for a budgeted consumer.
func (c *Constant) Clone() (out *tensor.Tensor, err error) {
	if c.value == nil {
		return nil, fmt.Errorf("tensor: numeric clone requested from data type %d constant", c.dataType)
	}

	return c.value.Clone()
}

// Borrow returns the retained tensor for read-only execution. Consumers must
// never write to it, use it as a destination, or place it in reusable storage.
// Keeping the returned pointer retains its storage independently of the graph.
// Returns nil for extended constants (bool, int32, float16, int8, uint8).
func (c *Constant) Borrow() (out *tensor.Tensor) { return c.value }
