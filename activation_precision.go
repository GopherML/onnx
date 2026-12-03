package onnx

import "github.com/itsmontoya/neuralnetwork/gpu"

// ActivationPrecision selects the device activation residency precision for
// eligible CNN operators when executing on Metal. The zero value selects Float32.
type ActivationPrecision uint8

const (
	// ActivationFloat32 keeps Metal activation buffers in IEEE-754 binary32.
	ActivationFloat32 ActivationPrecision = iota
	// ActivationFloat16 keeps eligible CNN activation buffers in IEEE-754 binary16
	// on Metal with FP32 accumulation on device. Requires WeightFloat16.
	ActivationFloat16
)

// Valid reports whether p is a recognized activation residency precision.
func (p ActivationPrecision) Valid() (ok bool) {
	return p == ActivationFloat32 || p == ActivationFloat16
}

// String returns the canonical lowercase name of p.
func (p ActivationPrecision) String() (name string) {
	switch p {
	case ActivationFloat32:
		return "float32"
	case ActivationFloat16:
		return "float16"
	default:
		return "invalid"
	}
}

func (p ActivationPrecision) gpuDType() (dtype gpu.DType) {
	switch p {
	case ActivationFloat16:
		return gpu.Float16
	default:
		return gpu.Float32
	}
}
