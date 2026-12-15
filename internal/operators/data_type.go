package operators

import (
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/graph"
)

const (
	// Bool identifies boolean tensor storage alongside float32 and int64 types.
	Bool = graph.Bool
	// Int32 identifies signed 32-bit integer tensor storage.
	Int32 = graph.Int32
	// Float16 identifies IEEE 754 binary16 floating-point tensor storage.
	Float16 = graph.Float16
	// Int8 identifies signed 8-bit integer tensor storage.
	Int8 = graph.Int8
	// Uint8 identifies unsigned 8-bit integer tensor storage.
	Uint8 = graph.Uint8
)

// ValidateShape checks concrete dimensions and returns element and byte counts
// for float32, int64, bool, int32, float16, int8, and uint8 tensors.
func ValidateShape(shape []int64, dataType tensor.DataType) (elements, bytes int64, err error) {
	return decode.ValidateShape(shape, dataType)
}
