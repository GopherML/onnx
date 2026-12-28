package onnx

import "fmt"

// ExecutionOptions selects the execution backend, device weight precision,
// and device activation residency precision.
// Its zero value selects default CPU execution with no behavioral change.
type ExecutionOptions struct {
	Device              Device
	WeightPrecision     WeightPrecision
	ActivationPrecision ActivationPrecision
}

func (o ExecutionOptions) normalized() (out ExecutionOptions, err error) {
	if !o.Device.Valid() {
		return out, fmt.Errorf("%w: execution device %d", ErrInvalidArgument, o.Device)
	}

	if !o.WeightPrecision.Valid() {
		return out, fmt.Errorf("%w: weight precision %d", ErrInvalidArgument, o.WeightPrecision)
	}

	if !o.ActivationPrecision.Valid() {
		return out, fmt.Errorf("%w: activation precision %d", ErrInvalidArgument, o.ActivationPrecision)
	}

	if o.Device == DeviceCPU && o.WeightPrecision != WeightFloat32 {
		return out, fmt.Errorf("%w: weight precision %s requires a GPU device", ErrInvalidArgument, o.WeightPrecision)
	}

	if o.Device == DeviceCPU && o.ActivationPrecision != ActivationFloat32 {
		return out, fmt.Errorf("%w: activation precision %s requires a GPU device", ErrInvalidArgument, o.ActivationPrecision)
	}

	if o.ActivationPrecision == ActivationFloat16 && o.WeightPrecision != WeightFloat16 {
		return out, fmt.Errorf("%w: activation precision %s requires WeightFloat16", ErrInvalidArgument, o.ActivationPrecision)
	}

	return o, nil
}
