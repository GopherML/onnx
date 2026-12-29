package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"
	"time"
)

type errWriter struct{}

func (errWriter) Write([]byte) (int, error) {
	return 0, errors.New("write failed")
}

func Test_Report_Render(t *testing.T) {
	t.Run("nil_report", func(t *testing.T) {
		var rep *Report
		if err := rep.Render(&bytes.Buffer{}); err == nil {
			t.Fatalf("expected error for nil report")
		}
	})

	t.Run("writer_error", func(t *testing.T) {
		rep := &Report{ModelPath: "m.onnx"}
		if err := rep.Render(errWriter{}); err == nil || !strings.Contains(err.Error(), "write report") {
			t.Fatalf("expected write report error, got %v", err)
		}
	})

	t.Run("full_sections_and_formatting", func(t *testing.T) {
		rep := &Report{
			ModelPath:                "model.onnx",
			Device:                   "cpu",
			FileBytes:                2048,
			IRVersion:                8,
			PrimaryOpset:             15,
			ProfileAccepted:          false,
			UnsupportedModelFeatures: []string{"local_functions: 1 function(s)"},
			OpsetImports:             []OpsetImportSummary{{Domain: "", Version: 15, ProfileAccepted: true}},
			Inputs: []ValueContract{
				{
					Name:           "x_unk",
					DataType:       "float64",
					SupportedDType: false,
					ShapeKnown:     false,
					Defaulted:      true,
				},
				{
					Name:                  "x_dyn",
					DataType:              "float32",
					SupportedDType:        true,
					ShapeKnown:            true,
					NonLeadingDynamicAxes: []int{1, 2},
					Dimensions: []DimensionSummary{
						{Kind: "fixed", Value: 2},
						{Kind: "symbolic", Symbol: "H"},
						{Kind: "unknown"},
					},
				},
			},
			Outputs: []ValueContract{
				{Name: "y", DataType: "float32", SupportedDType: true, ShapeKnown: true, Dimensions: []DimensionSummary{{Kind: "fixed", Value: 2}}},
			},
			InitializerCount: 1,
			InitializerBytes: 16,
			InitializerByDType: []InitializerSummary{
				{DataType: "float64", Count: 1, Bytes: 16, Supported: false},
			},
			NodeCount: 1,
			Operators: []OperatorSummary{
				{
					Domain:         "",
					OpType:         "Cast",
					NodeCount:      1,
					InputDTypes:    []string{"in0:float64"},
					OutputDTypes:   []string{"out0:float32"},
					Attributes:     []string{"to:INT=1(float32)"},
					Classification: ClassUnsupportedDType,
					NearestSchemas: []string{"s13@opset13"},
					Reasons:        []string{"input[0] dtype float64 unsupported"},
				},
			},
			BlockingGaps: []BlockingGap{
				{Category: "INITIALIZER_DTYPE", Detail: "float64 unsupported"},
			},
			DefaultLoadError:  "too large",
			ExpandedLoadError: "still unsupported",
			Parity: &ParityReport{
				CasePath: "g.json",
				CaseName: "err_case",
				LoadMode: "default",
				Device:   "cpu",
				Error:    "boom",
			},
		}

		var buf bytes.Buffer
		if err := rep.Render(&buf); err != nil {
			t.Fatalf("Render() err = %v", err)
		}

		out := buf.String()
		for _, sub := range []string{
			"Unsupported Model Features:",
			"local_functions: 1 function(s)",
			"[defaulted, UNSUPPORTED_DTYPE, UNKNOWN_RANK]",
			"[NON_LEADING_DYNAMIC_AXES=[1 2]]",
			"<unknown-rank>",
			"[2, H(sym), ?(unk)]",
			"[UNSUPPORTED_DTYPE]",
			"expanded_limits: ERROR: still unsupported",
			"status: ERROR: boom",
		} {
			if !strings.Contains(out, sub) {
				t.Fatalf("rendered output missing %q:\n%s", sub, out)
			}
		}

		// Expanded load success branch
		rep.ExpandedLoadError = ""
		rep.ExpandedLoadSucceeded = true
		rep.Parity = &ParityReport{
			CasePath:    "g.json",
			CaseName:    "ok_case",
			LoadMode:    "expanded",
			Device:      "cpu",
			RunDuration: 5 * time.Millisecond,
			Matched:     true,
		}
		buf.Reset()
		if err := rep.Render(&buf); err != nil {
			t.Fatalf("Render() err = %v", err)
		}

		if !strings.Contains(buf.String(), "expanded_limits: SUCCESS") {
			t.Fatalf("missing expanded_limits: SUCCESS")
		}
	})

	t.Run("precision_benchmark_and_gpu_telemetry", func(t *testing.T) {
		rep := &Report{
			ModelPath: "rfdetr.onnx",
			Device:    "vulkan",
			Precision: "fp16",
			Benchmark: &ParityReport{
				LoadMode:    "expanded",
				Device:      "vulkan",
				Precision:   "fp16",
				Warmup:      2,
				Iters:       5,
				RunDuration: 12 * time.Millisecond,
				P50Duration: 11 * time.Millisecond,
				P95Duration: 15 * time.Millisecond,
				GPUStats: &GPUTelemetry{
					Active:             true,
					Backend:            "vulkan",
					DeviceDescription:  "vulkan: NVIDIA Tesla T4 (CoopMat FP16 16x16x16)",
					DriverInfo:         "Vulkan 1.3.280 (driver 0x89840000)",
					UMA:                false,
					CoopMatFP16Enabled: true,
					CoopMatM:           16,
					CoopMatN:           16,
					CoopMatK:           16,
					ScopeSubmits:       1,
					DeviceOps:          42,
					HostFallbackOps:    0,
					HostUploads:        1,
					HostDownloads:      2,
				},
			},
		}

		var buf bytes.Buffer
		if err := rep.Render(&buf); err != nil {
			t.Fatalf("Render() err = %v", err)
		}

		out := buf.String()
		for _, sub := range []string{
			"device=vulkan, precision=fp16",
			"--- Synthetic Benchmark (mode=expanded, device=vulkan, precision=fp16) ---",
			"benchmark: warmup=2 iters=5 p50=11ms p95=15ms",
			"gpu_device: vulkan: NVIDIA Tesla T4 (CoopMat FP16 16x16x16)",
			"gpu_driver: Vulkan 1.3.280 (driver 0x89840000) | memory=VRAM | coopmat_fp16=active (16x16x16)",
			"gpu_backend: vulkan (active=true)",
			"gpu_stats: scope_submits=1 device_ops=42 host_fallback_ops=0 uploads=1 downloads=2",
		} {
			if !strings.Contains(out, sub) {
				t.Fatalf("rendered output missing %q:\n%s", sub, out)
			}
		}

		// UMA + inactive CoopMat + empty driver fallback formatting.
		var umaBuf strings.Builder
		writeGPUTelemetry(&umaBuf, &GPUTelemetry{
			Active:            true,
			Backend:           "vulkan",
			DeviceDescription: "vulkan: Apple M3 [UMA]",
			UMA:               true,
			ScopeSubmits:      1,
			DeviceOps:         10,
		})
		for _, sub := range []string{
			"gpu_device: vulkan: Apple M3 [UMA]",
			"gpu_driver: unknown | memory=UMA | coopmat_fp16=inactive",
			"gpu_backend: vulkan (active=true)",
		} {
			if !strings.Contains(umaBuf.String(), sub) {
				t.Fatalf("UMA telemetry missing %q:\n%s", sub, umaBuf.String())
			}
		}

		// Benchmark error branch.
		rep.Benchmark = &ParityReport{LoadMode: "default", Device: "cpu", Precision: "fp32", Error: "bad input"}
		buf.Reset()
		if err := rep.Render(&buf); err != nil {
			t.Fatalf("Render() err = %v", err)
		}

		if !strings.Contains(buf.String(), "status: ERROR: bad input") {
			t.Fatalf("missing benchmark error status")
		}

		// Inactive GPU telemetry is omitted.
		buf.Reset()
		var sb strings.Builder
		writeGPUTelemetry(&sb, &GPUTelemetry{Active: false})
		if sb.Len() != 0 {
			t.Fatalf("expected inactive GPU telemetry to be omitted, got %q", sb.String())
		}

		writeBenchmarkMetrics(&sb, &ParityReport{Warmup: 0, Iters: 1})
		if sb.Len() != 0 {
			t.Fatalf("expected single-iter benchmark metrics to be omitted, got %q", sb.String())
		}
	})
}
