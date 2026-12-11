package graph

import "github.com/GopherML/onnx/internal/decode"

const (
	// Bool identifies boolean tensor storage alongside float32 and int64 types.
	Bool = decode.Bool
	// Int32 identifies signed 32-bit integer tensor storage.
	Int32 = decode.Int32
	// Float16 identifies IEEE 754 binary16 floating-point tensor storage.
	Float16 = decode.Float16
)
