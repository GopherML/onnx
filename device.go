package onnx

// Device selects the execution backend for a loaded Model.
// The zero value selects CPU execution.
type Device uint8

const (
	// DeviceCPU executes graphs on the host CPU (default).
	DeviceCPU Device = iota
	// DeviceMetal opts into Metal GPU execution through neuralnetwork/gpu.
	// Loading fails with ErrUnavailable when Metal cannot be opened.
	DeviceMetal
	// DeviceGPU opts into the default GPU backend through neuralnetwork/gpu
	// (Metal on macOS with -tags=metal, Vulkan with -tags=vulkan).
	// Loading fails with ErrUnavailable when no GPU backend can be opened.
	DeviceGPU
	// DeviceVulkan opts into Vulkan GPU execution through neuralnetwork/gpu.
	// Loading fails with ErrUnavailable when Vulkan cannot be opened.
	DeviceVulkan
)

// Valid reports whether d is a recognized execution device.
func (d Device) Valid() (ok bool) {
	return d == DeviceCPU || d == DeviceMetal || d == DeviceGPU || d == DeviceVulkan
}

// isGPU reports whether d selects a GPU execution backend.
func (d Device) isGPU() (ok bool) {
	return d == DeviceMetal || d == DeviceGPU || d == DeviceVulkan
}

// String returns the canonical lowercase name of d.
func (d Device) String() (name string) {
	switch d {
	case DeviceCPU:
		return "cpu"
	case DeviceMetal:
		return "metal"
	case DeviceGPU:
		return "gpu"
	case DeviceVulkan:
		return "vulkan"
	default:
		return "invalid"
	}
}
