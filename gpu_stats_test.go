package onnx

import (
	"context"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
)

func TestGPUStatsDeviceDescription(t *testing.T) {
	t.Run("inactive", func(t *testing.T) {
		var stats GPUStats
		if got := stats.DeviceDescription(); got != "" {
			t.Fatalf("inactive DeviceDescription() = %q, want empty", got)
		}
	})

	t.Run("nvidia_t4_coopmat_vram", func(t *testing.T) {
		stats := gpuStatsWithDeviceInfo(GPUStats{Active: true}, gpu.DeviceInfo{
			Backend:            "vulkan",
			DeviceName:         "NVIDIA Tesla T4",
			DriverInfo:         "Vulkan 1.3.280 (driver 0x89840000)",
			UMA:                false,
			CoopMatFP16Enabled: true,
			CoopMatM:           16,
			CoopMatN:           16,
			CoopMatK:           16,
		})

		want := "vulkan: NVIDIA Tesla T4 (CoopMat FP16 16x16x16)"
		if got := stats.DeviceDescription(); got != want {
			t.Fatalf("DeviceDescription() = %q, want %q", got, want)
		}
		if stats.Backend != "vulkan" || stats.DeviceName != "NVIDIA Tesla T4" || stats.DriverInfo != "Vulkan 1.3.280 (driver 0x89840000)" {
			t.Fatalf("unexpected metadata fields: %+v", stats)
		}
		if stats.UMA || !stats.CoopMatFP16Enabled || stats.CoopMatM != 16 || stats.CoopMatN != 16 || stats.CoopMatK != 16 {
			t.Fatalf("unexpected capability fields: %+v", stats)
		}
	})

	t.Run("apple_m3_uma_without_coopmat", func(t *testing.T) {
		stats := gpuStatsWithDeviceInfo(GPUStats{Active: true}, gpu.DeviceInfo{
			Backend:    "vulkan",
			DeviceName: "Apple M3",
			DriverInfo: "Vulkan 1.2.311 (driver 0x2084)",
			UMA:        true,
		})

		want := "vulkan: Apple M3 [UMA]"
		if got := stats.DeviceDescription(); got != want {
			t.Fatalf("DeviceDescription() = %q, want %q", got, want)
		}
	})

	t.Run("model_device_description_cpu_nil_and_zero", func(t *testing.T) {
		var nilModel *Model
		if got := nilModel.DeviceDescription(); got != "" {
			t.Fatalf("nil Model.DeviceDescription() = %q, want empty", got)
		}

		var zeroModel Model
		if got := zeroModel.DeviceDescription(); got != "" {
			t.Fatalf("zero Model.DeviceDescription() = %q, want empty", got)
		}

		raw := buildSyntheticAddMatMulReluModel(t)
		cpuModel, err := LoadBytes(context.Background(), raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
		if err != nil {
			t.Fatalf("LoadBytes(CPU) err = %v", err)
		}
		if got := cpuModel.DeviceDescription(); got != "" {
			t.Fatalf("CPU Model.DeviceDescription() = %q, want empty", got)
		}
		if err := cpuModel.Close(); err != nil {
			t.Fatalf("Close() err = %v", err)
		}
		if got := cpuModel.DeviceDescription(); got != "" {
			t.Fatalf("closed CPU Model.DeviceDescription() = %q, want empty", got)
		}
	})

	t.Run("model_device_description_retains_after_close", func(t *testing.T) {
		m := &Model{
			initialized: true,
			gpuStats: gpuStatsWithDeviceInfo(GPUStats{Active: true}, gpu.DeviceInfo{
				Backend:            "vulkan",
				DeviceName:         "NVIDIA Tesla T4",
				CoopMatFP16Enabled: true,
				CoopMatM:           16,
				CoopMatN:           16,
				CoopMatK:           16,
			}),
		}

		want := "vulkan: NVIDIA Tesla T4 (CoopMat FP16 16x16x16)"
		if got := m.DeviceDescription(); got != want {
			t.Fatalf("Model.DeviceDescription() = %q, want %q", got, want)
		}
		if err := m.Close(); err != nil {
			t.Fatalf("Close() err = %v", err)
		}
		if got := m.DeviceDescription(); got != want {
			t.Fatalf("closed Model.DeviceDescription() = %q, want %q", got, want)
		}
	})
}
