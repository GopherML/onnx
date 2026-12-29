package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "onnxdiag: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) (err error) {
	flags := flag.NewFlagSet("onnxdiag", flag.ContinueOnError)
	flags.SetOutput(stderr)

	var (
		modelPath     string
		goldenPath    string
		deviceName    string
		precisionName string
		warmup        int
		iters         int
	)

	flags.StringVar(&modelPath, "model", "", "path to ONNX model file")
	flags.StringVar(&goldenPath, "golden", "", "optional path to golden reference JSON file")
	flags.StringVar(&deviceName, "device", "cpu", "execution device: auto, cpu, metal, vulkan, or gpu")
	flags.StringVar(&precisionName, "precision", "fp32", "weight and activation precision: fp32 or fp16")
	flags.IntVar(&warmup, "warmup", 0, "number of untimed warmup iterations before benchmarking")
	flags.IntVar(&iters, "iters", 1, "number of timed benchmark iterations")
	if err = flags.Parse(args); err != nil {
		return err
	}

	if modelPath == "" {
		return fmt.Errorf("-model flag is required")
	}

	if warmup < 0 {
		return fmt.Errorf("-warmup must be >= 0 (got %d)", warmup)
	}

	if iters < 1 {
		return fmt.Errorf("-iters must be >= 1 (got %d)", iters)
	}

	var device onnx.Device
	if device, err = parseDevice(deviceName); err != nil {
		return err
	}

	var (
		wp        onnx.WeightPrecision
		ap        onnx.ActivationPrecision
		precLabel string
	)
	if wp, ap, precLabel, err = parsePrecision(precisionName); err != nil {
		return err
	}

	// When -device auto falls back to CPU, keep precision at fp32 so the
	// fallback remains runnable without failing ExecutionOptions validation.
	if strings.EqualFold(strings.TrimSpace(deviceName), "auto") && device == onnx.DeviceCPU {
		wp = onnx.WeightFloat32
		ap = onnx.ActivationFloat32
		precLabel = "fp32"
	}

	var analyzer *Analyzer
	if analyzer, err = NewAnalyzer(); err != nil {
		return err
	}

	opts := AnalyzeOptions{
		Device:              device,
		WeightPrecision:     wp,
		ActivationPrecision: ap,
		PrecisionLabel:      precLabel,
		Warmup:              warmup,
		Iters:               iters,
	}

	var report *Report
	if report, err = analyzer.AnalyzeFileWithOptions(context.Background(), modelPath, goldenPath, opts); err != nil {
		return err
	}

	return report.Render(stdout)
}

func parseDevice(name string) (device onnx.Device, err error) {
	return resolveDevice(name, probeDefaultGPU)
}

func resolveDevice(name string, probe func() (onnx.Device, bool)) (device onnx.Device, err error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "cpu":
		return onnx.DeviceCPU, nil
	case "auto":
		if probe != nil {
			if dev, ok := probe(); ok {
				return dev, nil
			}
		}

		return onnx.DeviceCPU, nil
	case "metal":
		return onnx.DeviceMetal, nil
	case "vulkan":
		return onnx.DeviceVulkan, nil
	case "gpu":
		return onnx.DeviceGPU, nil
	default:
		return device, fmt.Errorf("unsupported -device %q (expected auto, cpu, metal, vulkan, or gpu)", name)
	}
}

func parsePrecision(name string) (wp onnx.WeightPrecision, ap onnx.ActivationPrecision, label string, err error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "fp32":
		return onnx.WeightFloat32, onnx.ActivationFloat32, "fp32", nil
	case "fp16":
		return onnx.WeightFloat16, onnx.ActivationFloat16, "fp16", nil
	default:
		return wp, ap, "", fmt.Errorf("unsupported -precision %q (expected fp32 or fp16)", name)
	}
}

func probeDefaultGPU() (device onnx.Device, ok bool) {
	if dev, err := gpu.OpenDefault(); err == nil {
		_ = dev.Close()
		return onnx.DeviceGPU, true
	}

	if dev, err := gpu.OpenVulkan(); err == nil {
		_ = dev.Close()
		return onnx.DeviceVulkan, true
	}

	return onnx.DeviceCPU, false
}
