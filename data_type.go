package onnx

import "github.com/GopherML/neuralnetwork/tensor"

// DataType identifies the concrete numeric storage of a Tensor.
type DataType = tensor.DataType

const (
	// Invalid identifies an uninitialized or unsupported tensor type.
	Invalid = tensor.Invalid
	// Float32 stores IEEE 754 binary32 values without conversion.
	Float32 = tensor.Float32
	// Int64 stores signed 64-bit integers without conversion.
	Int64 = tensor.Int64
	// Bool stores boolean values without numeric conversion.
	Bool DataType = 3
	// Int32 stores signed 32-bit integers without conversion.
	Int32 DataType = 4
	// Float16 stores IEEE 754 binary16 bit patterns as uint16 values.
	Float16 DataType = 5
)
