package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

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
		modelPath  string
		goldenPath string
		deviceName string
	)

	flags.StringVar(&modelPath, "model", "", "path to ONNX model file")
	flags.StringVar(&goldenPath, "golden", "", "optional path to golden reference JSON file")
	flags.StringVar(&deviceName, "device", "cpu", "execution device: cpu or metal")
	if err = flags.Parse(args); err != nil {
		return err
	}

	if modelPath == "" {
		return fmt.Errorf("-model flag is required")
	}

	var device onnx.Device
	if device, err = parseDevice(deviceName); err != nil {
		return err
	}

	var analyzer *Analyzer
	if analyzer, err = NewAnalyzer(); err != nil {
		return err
	}

	var report *Report
	if report, err = analyzer.AnalyzeFileWithDevice(context.Background(), modelPath, goldenPath, device); err != nil {
		return err
	}

	return report.Render(stdout)
}

func parseDevice(name string) (device onnx.Device, err error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "cpu":
		return onnx.DeviceCPU, nil
	case "metal":
		return onnx.DeviceMetal, nil
	default:
		return device, fmt.Errorf("unsupported -device %q (expected cpu or metal)", name)
	}
}
