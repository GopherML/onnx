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

	var (
		shape []int64
		bools []bool
	)

	if c.value, shape, bools, err = decoder.DecodeValue(ctx, wire); err != nil {
		return nil, err
	}

	if c.value == nil {
		c.boolShape = shape
		c.bools = bools
		c.isBool = true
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
	c.boolShape = make([]int64, len(shape))
	copy(c.boolShape, shape)
	c.bools = slices.Clone(values)
	c.isBool = true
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
	boolShape []int64
	bools     []bool
	isBool    bool
}

// Name returns the initializer or optional attribute tensor label.
func (c *Constant) Name() (name string) { return c.name }

// DocString returns preserved tensor documentation.
func (c *Constant) DocString() (doc string) { return c.docString }

// Metadata returns an independent metadata snapshot.
func (c *Constant) Metadata() (metadata []Property) { return slices.Clone(c.metadata) }

// DataType returns the exact numerical storage type.
func (c *Constant) DataType() (dataType tensor.DataType) {
	if c.isBool {
		return Bool
	}

	return c.value.DataType()
}

// Rank returns the concrete rank without allocating a shape snapshot.
func (c *Constant) Rank() (rank int) {
	if c.isBool {
		return len(c.boolShape)
	}

	return c.value.Rank()
}

// Len returns the element count without allocating a shape snapshot.
func (c *Constant) Len() (elements int64) {
	if c.isBool {
		return int64(len(c.bools))
	}

	return c.value.Len()
}

// Shape returns an independent concrete shape.
func (c *Constant) Shape() (shape []int64) {
	if c.isBool {
		shape = make([]int64, len(c.boolShape))
		copy(shape, c.boolShape)
		return shape
	}

	return c.value.Shape()
}

// ByteSize returns owned numerical bytes, excluding metadata.
func (c *Constant) ByteSize() (bytes int64) {
	if c.isBool {
		return int64(len(c.bools))
	}

	return c.value.ByteSize()
}

// Float32Values returns an owned float32 snapshot, preserving float bits.
func (c *Constant) Float32Values() (values []float32, err error) {
	if c.isBool {
		return nil, fmt.Errorf("tensor: float32 values requested from data type %d", Bool)
	}

	return c.value.Float32Values()
}

// Int64Values returns an owned int64 snapshot without floating conversion.
func (c *Constant) Int64Values() (values []int64, err error) {
	if c.isBool {
		return nil, fmt.Errorf("tensor: int64 values requested from data type %d", Bool)
	}

	return c.value.Int64Values()
}

// BoolValues returns an owned bool snapshot.
func (c *Constant) BoolValues() (values []bool, err error) {
	if !c.isBool {
		return nil, fmt.Errorf("tensor: bool values requested from data type %d", c.DataType())
	}

	return slices.Clone(c.bools), nil
}

// Clone returns independent backend storage for a budgeted consumer.
func (c *Constant) Clone() (out *tensor.Tensor, err error) {
	if c.isBool {
		return nil, fmt.Errorf("tensor: numeric clone requested from bool constant")
	}

	return c.value.Clone()
}

// Borrow returns the retained tensor for read-only execution. Consumers must
// never write to it, use it as a destination, or place it in reusable storage.
// Keeping the returned pointer retains its storage independently of the graph.
// Returns nil for bool constants.
func (c *Constant) Borrow() (out *tensor.Tensor) { return c.value }
