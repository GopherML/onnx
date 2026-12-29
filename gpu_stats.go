package onnx

import "github.com/GopherML/neuralnetwork/gpu"

// GPUStats reports immutable model-level GPU residency and hardware telemetry
// established at load time. CPU models return the zero value.
type GPUStats struct {
	Active                    bool
	Backend                   string
	DeviceName                string
	DriverInfo                string
	UMA                       bool
	CoopMatFP16Enabled        bool
	CoopMatM                  uint32
	CoopMatN                  uint32
	CoopMatK                  uint32
	WeightPrecision           WeightPrecision
	ActivationPrecision       ActivationPrecision
	WeightTensors             int
	ReducedPrecisionTensors   int
	WeightBytes               uint64
	FP32EquivalentWeightBytes uint64
}

// DeviceDescription returns a concise human-readable hardware summary suitable
// for telemetry logs (for example "vulkan: NVIDIA Tesla T4 (CoopMat FP16 16x16x16)"
// or "vulkan: Apple M3 [UMA]"). Inactive GPUStats return the empty string.
func (s GPUStats) DeviceDescription() string {
	if !s.Active {
		return ""
	}

	return gpu.DeviceInfo{
		Backend:            s.Backend,
		DeviceName:         s.DeviceName,
		DriverInfo:         s.DriverInfo,
		UMA:                s.UMA,
		CoopMatFP16Enabled: s.CoopMatFP16Enabled,
		CoopMatM:           s.CoopMatM,
		CoopMatN:           s.CoopMatN,
		CoopMatK:           s.CoopMatK,
	}.String()
}

func gpuStatsWithDeviceInfo(base GPUStats, info gpu.DeviceInfo) GPUStats {
	base.Backend = info.Backend
	base.DeviceName = info.DeviceName
	base.DriverInfo = info.DriverInfo
	base.UMA = info.UMA
	base.CoopMatFP16Enabled = info.CoopMatFP16Enabled
	base.CoopMatM = info.CoopMatM
	base.CoopMatN = info.CoopMatN
	base.CoopMatK = info.CoopMatK
	return base
}
