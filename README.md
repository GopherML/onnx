# ONNX &emsp; [![GoDoc][GoDoc Badge]][GoDoc URL] [![Coverage][Coverage Badge]][Coverage URL] [![CI][CI Badge]][CI URL] [![Go Version][Go Version Badge]][Go Version URL] [![MIT licensed][License Badge]][License URL]

[GoDoc Badge]: https://pkg.go.dev/badge/github.com/GopherML/onnx
[GoDoc URL]: https://pkg.go.dev/github.com/GopherML/onnx
[Coverage Badge]: https://codecov.io/gh/GopherML/onnx/branch/main/graph/badge.svg
[Coverage URL]: https://codecov.io/gh/GopherML/onnx
[CI Badge]: https://github.com/GopherML/onnx/actions/workflows/ci.yml/badge.svg
[CI URL]: https://github.com/GopherML/onnx/actions/workflows/ci.yml
[Go Version Badge]: https://img.shields.io/badge/Go-1.27.3+-00ADD8?logo=go&logoColor=white
[Go Version URL]: go.mod
[License Badge]: https://img.shields.io/badge/license-MIT-blue.svg
[License URL]: LICENSE

![ONNX billboard](billboard.webp)

GopherML's Go-native ONNX inference runtime and graph compiler, powered by [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork).

## Highlights

- **Pure-Go, zero-Python ONNX runtime**: Load `.onnx` models, supply named `Float32`, `Float16`, `Int64`, `Int32`, `Int8`, `Uint8`, or `Bool` tensors, and read named outputs on CPU without Python, `cgo`, or native C++ runtime libraries.
- **Load-time graph compiler & optimizer**: Performs budget-bounded constant folding (including partial fixed-axis `Shape` folding and static QDQ constant weight folding), redundant node elimination (`Identity`, no-op `Transpose`/`Reshape`), pattern fusions (`LayerNormalization`, `Gelu`, `SiLU`, `MatMul + Add` to `Gemm`, `Pad + Conv`, `Conv + BatchNormalization`, `Transpose + MatMul`, and single-`Scope` Metal fused `Q → DQ`), per-session `Shape` vector caching, and lifetime-aware Metal activation buffer pooling.
- **Powered by `GopherML/neuralnetwork v0.25.0`**: Combines vectorized CPU execution (ARM64 NEON / x86-64 SIMD) with opt-in resident Apple Silicon Metal GPU execution (`DeviceMetal`) supporting single-`Scope` residency (`ScopeSubmits = 1`) across transformers, vision, audio ASR (`Whisper-tiny` encoder via 1D `Conv`), dense monocular depth (`DepthAnything-v2-Small` via `ConvTranspose` + bicubic `Resize`), semantic segmentation (`SegFormer-B0`), and ONNX Model Zoo INT8 QDQ vision (`MobileNetV2`, `EfficientNet-Lite4`, `ResNet-50`)—including fused `Conv2D + Bias + ReLU/SiLU` epilogues, channel-first `LayerNorm` fusion, fused `ScaledDotProductAttention`, fused `Q → DQ`, Metal `Sqrt`/`ResizeNearest2D`/`ResizeBilinear2D`/`ResizeBicubic2D`, `WeightFloat32`/`WeightFloat16`/`WeightBFloat16`, and full end-to-end `ActivationFloat16` residency.
- **Quantized ONNX & audited conformance**: Supports **73 operators** (158 audited records in [CAPABILITIES.md](CAPABILITIES.md)) across ONNX IR **4–10**, standard-domain opsets **11–21**, and **7 DTypes** (`Float32`, `Float16`, `Int64`, `Int32`, `Int8`, `Uint8`, `Bool`). Includes both **static QDQ** (`QuantizeLinear` / `DequantizeLinear` with load-time constant weight folding & Metal fused `Q → DQ`) and **Hugging Face dynamic quantization** (`DynamicQuantizeLinear`, `MatMulInteger`, `ConvInteger`—verified against ORT on `Xenova/all-MiniLM-L6-v2` and `Xenova/resnet-50` quantized models), dynamic non-leading input dimensions (`[batch, seq_len]`, `[batch, C, H, W]`), finite resource budgets (`Options.Limits`), explicit `ExternalDataResolver` authorization, and `context.Context` cancellation.
- **Safe concurrent inference**: `Model` shares immutable compiled plans and resident weights across goroutines, while each `Session` isolates per-run state, rejects overlapping `Run`/`Close` with `ErrBusy`, and returns independent owned output copies.

**Scope & execution boundaries:** `onnx` is an embedded Go inference runtime and static graph compiler—not a training engine, dynamic autograd runtime, or model server. Execution accepts bounded models matching the audited capability manifest ([CAPABILITIES.md](CAPABILITIES.md)), requires explicit `Options.ExternalData` authorization for external weights, and fails explicitly at load time with `ErrUnavailable` if `DeviceMetal` is requested on non-Metal builds or hosts without Metal.

## Install & Build Modes

Requires **Go 1.27.3+** ([go.mod](go.mod)).

```sh
go get github.com/GopherML/onnx
```

```sh
# Default build (ARM64 NEON + amd64/arm64 SIMD where supported, pure-Go fallback elsewhere)
go build ./...

# Portable pure-Go build (disables assembly, external SIMD wrappers, and Metal)
CGO_ENABLED=0 go build -tags=purego ./...

# Apple Silicon Metal GPU build (macOS arm64 with cgo)
CGO_ENABLED=1 go build -tags=metal ./...
```

## Quickstart

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"log"

	"github.com/GopherML/onnx"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() (err error) {
	var (
		ctx     = context.Background()
		model   *onnx.Model
		session *onnx.Session
		input   *onnx.Tensor
		outputs []onnx.NamedTensor
		values  []float32
	)

	if model, err = onnx.LoadFile(ctx, "testdata/inference/models/mlp.onnx", onnx.Options{}); err != nil {
		return fmt.Errorf("load model: %w", err)
	}

	defer func() { err = errors.Join(err, model.Close()) }()
	if session, err = model.NewSession(); err != nil {
		return fmt.Errorf("create session: %w", err)
	}

	defer func() { err = errors.Join(err, session.Close()) }()
	if input, err = onnx.NewFloat32([]int64{1, 2}, []float32{1, 2}); err != nil {
		return fmt.Errorf("create input: %w", err)
	}

	if outputs, err = session.Run(ctx, map[string]*onnx.Tensor{"features": input}, onnx.RunOptions{}); err != nil {
		return fmt.Errorf("run inference: %w", err)
	}

	if values, err = outputs[0].Tensor.Float32Values(); err != nil {
		return fmt.Errorf("read probabilities: %w", err)
	}

	fmt.Printf("%s %v = %.6f\n", outputs[0].Name, outputs[0].Tensor.Shape(), values)
	return nil
}
```

Output:

```text
probabilities [1 2] = [0.968477 0.031523]
```

Or run the checked-in CLI example directly from the repository root (models and reference fixtures run offline after module download):

```sh
CGO_ENABLED=0 go run ./examples/inference -graph mlp -batch 1
```

## Package & Documentation Map

### Packages & Binaries

| Import Path | Role & Key Surface |
| :--- | :--- |
| `.` (`github.com/GopherML/onnx`) | Public runtime API: `Load`, `LoadBytes`, `LoadFile`, `Model`, `Session`, `Tensor`, `Options`, `ExecutionOptions`, `Limits`, `NewDirectoryResolver`, and `Capabilities` |
| `./cmd/onnxdiag` | Diagnostic CLI (`-model`, `-golden`, `-device cpu\|metal`) for model analysis, Metal residency reporting, and golden-output parity checks ([cmd/onnxdiag/main.go](cmd/onnxdiag/main.go)) |
| `./examples/inference` | Checked-in inference CLI covering MLP, branching, shape-subgraph, CNN, and PyTorch-exported models ([examples/inference/main.go](examples/inference/main.go)) |
| `./examples/external` | Explicit `NewDirectoryResolver` external-weights example ([examples/external/main.go](examples/external/main.go)) |
| `./examples/normalization` | Upstream opset-17 `LayerNormalization` example ([examples/normalization/main.go](examples/normalization/main.go)) |

### Capability & Reference Guides

- **Operator & profile contract**: [CAPABILITIES.md](CAPABILITIES.md) (generated table of 158 audited capability records across 73 operators, IR 4–10, opsets 11–21, and 7 DTypes) and canonical embedded manifest [capabilities.json](capabilities.json).
- **Metal GPU & ORT benchmark report**: [GPU_ONNX_REPORT.md](GPU_ONNX_REPORT.md) (complete operator mapping, single-scope residency diagnostics, precision error distributions, and live ORT 1.22.2 parity/benchmark logs).
- **Coding agents & conventions**: [AGENTS.md](AGENTS.md), [STYLEGUIDE.md](STYLEGUIDE.md), and the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
- **Third-party notices**: [third_party/README.md](third_party/README.md) (upstream artifacts and dependency licenses).

## Architecture & Backend Matrix

| Backend | Build Mode | Target | Precision / Capabilities |
| :--- | :--- | :--- | :--- |
| **Portable purego** | `CGO_ENABLED=0 -tags=purego` | Any Go OS/Arch | Portable `Float32`/`Float16`/`Int64`/`Int32`/`Int8`/`Uint8`/`Bool` CPU reference kernels across all 73 operators and opsets 11–21; zero `cgo` or assembly |
| **CPU NEON (ARM64)** | `CGO_ENABLED=0` (default) | Apple Silicon & ARM64 (`GOARM64`) | Vectorized `Float32`/`Float16`/`Int64`/`Int32`/`Int8`/`Uint8`/`Bool` CPU execution via `GopherML/neuralnetwork v0.25.0` with zero `cgo` (`amd64` uses `tphakala/simd` + Go fallbacks; portable fallback elsewhere) |
| **Metal GPU (Apple Silicon)** | `CGO_ENABLED=1 -tags=metal` | `darwin/arm64` (Apple Silicon) | Opt-in `DeviceMetal` single-`Scope` resident execution (`ScopeSubmits = 1`) via `GopherML/neuralnetwork v0.25.0` with `metalCache` pooling, fused `Conv2D+ReLU/SiLU`, fused channel-first `LayerNorm`, fused `SDPA`, fused `Q → DQ`, 1D `Conv`, `ConvTranspose2D`, `Resize` (`nearest`/`bilinear`/`bicubic`), 2D-flattened `MatMul`, in-place `AddRowVector` bias, `WeightFloat32`/`WeightFloat16`/`WeightBFloat16` weights, full end-to-end `ActivationFloat16` residency, and seamless CPU fallback for host-only ops |

## Apple Silicon Benchmarks

Verified measurements captured on **Apple M3** (`darwin/arm64`) with `GopherML/neuralnetwork` (`v0.24.0` for the baseline suite; `v0.25.0` for the single-`Scope` residency suite) against live ONNX Runtime (`CPUExecutionProvider`):

### Full Real-World Models (End-to-End Parity Verified vs. ONNX Runtime)

| Model | Workload / Input Shape | Nodes | Go CPU NEON | Go Metal FP32 | Go Metal FP16 (`ActFP16`) | ORT CPU | Best Metal vs. ORT CPU | Parity vs. ORT (FP32) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`all-MiniLM-L6-v2`** | BERT/MiniLM encoder (`[1, 8]`) | 780 | 4.54 ms | **3.24 ms** (`min 2.94 ms`) | **3.19 ms** (`0.1 MB` act) | 0.97 ms | `ScopeSubmits=1` | `max_abs = 3.34e-6` |
| **`vit-base-patch16-224`** | Vision Transformer (`[1, 3, 224, 224]`) | 1,242 | 419.56 ms | 29.64 ms (`min 29.41 ms`) | **29.12 ms** (`6.7 MB` act) | 90.67 ms | **3.11× ORT CPU** (`ScopeSubmits=1`) | `max_abs = 5.42e-6` |
| **`yolov8n`** | Object Detector (`[1, 3, 640, 640]`) | 233 | 89.46 ms | 16.34 ms (`min 16.13 ms`) | **15.24 ms** (`40.3 MB` act) | 32.14 ms | **2.11× ORT CPU** (`ScopeSubmits=1`) | `mean_abs = 1.55e-6` |
| **`convnext-tiny-224`** | Modern ConvNet (`[1, 3, 224, 224]`) | 573 | 192.79 ms | 12.79 ms (`min 12.68 ms`) | **12.11 ms** (`11.0 MB` act, `max_abs = 1.14e-3`) | 34.08 ms | **2.81× ORT CPU** (`ScopeSubmits=1`) | `max_abs = 5.29e-6` |

### Single-`Scope` Metal Residency (`ScopeSubmits = 1`, `v0.25.0`)

| Model | Workload | Go CPU NEON | Go Metal FP32 | Go Metal FP16 | Best Metal vs. CPU | Residency & Parity vs. ORT |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **`whisper-tiny-encoder`** | Audio ASR (1D `Conv`) | 548.14 ms | **34.27 ms** | — | **16.0× CPU** | `ScopeSubmits=1`, `max_abs = 1.18e-4` |
| **`depth-anything-v2-small`** | Monocular Depth (`ConvTranspose` + bicubic `Resize`) | 243.14 ms | 24.97 ms (`max_abs = 4.29e-6`) | **24.76 ms** | **9.8× CPU** | `ScopeSubmits=1`, `max_abs = 3.58e-3` (FP16) |
| **`segformer-b0-ade`** | Semantic Segmentation (1,508 nodes) | 527.18 ms | 31.72 ms (`max_abs = 3.24e-5`) | **27.45 ms** | **19.2× CPU** | `ScopeSubmits=1` |
| **`mobilenetv2-12-qdq`** | INT8 QDQ Vision | 49.27 ms | 3.51 ms | **3.18 ms** | **15.5× CPU** | `ScopeSubmits=1` |
| **`efficientnet-lite4-11-qdq`** | INT8 QDQ Vision | 109.51 ms | 9.00 ms | **8.45 ms** | **13.0× CPU** | `ScopeSubmits=1` |
| **`resnet50-v1-12-qdq`** | INT8 QDQ Vision | 149.47 ms | 12.89 ms | **11.10 ms** | **13.5× CPU** | `ScopeSubmits=1` |

- **MNIST CNN (CPU NEON vs. ORT 1.19.2, graph optimizations disabled):** **50.917 µs** (Go `CGO_ENABLED=0`, `GOMAXPROCS=1`) vs. **44.667 µs** (ORT `CPUExecutionProvider`, 1T) — **1.14× ORT latency**, down from an initial `1,187.81 µs` baseline (**23.3×** speedup).
- **Production-style Metal GPU vs. CPU NEON & live ORT 1.22.2 (`ORT_ENABLE_ALL`, [GPU_ONNX_REPORT.md](GPU_ONNX_REPORT.md) `ONNX-20` / `ONNX-19`):**

| Workload (Apple M3) | Go CPU 1T | Go CPU MT (8c) | ORT 1.22.2 1T | ORT 1.22.2 MT | Go Metal (Best Mode) | Metal vs. ORT 1T (vs. ORT MT) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `MiniLMEncoder_B4_S32` (51-op Opset 20) | 16.784 ms | 9.304 ms | 4.744 ms | 1.425 ms | **1.434 ms** (`BF16`, 1 submit) | **3.31× faster** (0.99× vs. MT) |
| `TransformerBlock_B4_S32` (29-op Opset 17) | 21.407 ms | 8.694 ms | 7.589 ms | 2.333 ms | **1.870 ms** (`FP16`, 1 submit) | **4.06× faster** (**1.25× faster** vs. MT) |
| `MobileNetV2Stage_B16` (100% GPU-resident) | 22.482 ms | 15.738 ms | 3.851 ms | 2.809 ms | **1.930 ms** (`FP16`, `ONNX-20`) / **1.196 ms** (`FP16 ActFP16`, `ONNX-19`) | **2.00×–3.25× faster** (**1.46×–2.27× faster** vs. MT) |
| `ResNetBottleneck_B16` (`Conv+BN` folded) | 16.604 ms | 10.210 ms | 6.135 ms | 1.781 ms | **1.834 ms** (`FP32`, 1 submit) | **3.35× faster** (0.97× vs. MT) |

Tiny graphs and small `batch=1` MLPs remain faster on CPU NEON (`mlp.onnx`: `3.4 µs` CPU NEON vs. `186–242 µs` Metal) because a Metal command-buffer submit/wait costs ~180–240 µs on M3. See [GPU_ONNX_REPORT.md](GPU_ONNX_REPORT.md) for the complete parity tables, memory savings, and methodology.

### Performance vs. ONNX Runtime (MNIST CPU)

The archived [Pass 20 measurements](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS20.md) compare the same pinned pretrained MNIST CNN and named inputs on **Apple M3, macOS arm64, Go 1.27.2**, using `neuralnetwork` v0.10.10 (at the time of that archived pass; current `main` uses `GopherML/neuralnetwork v0.25.0`) and **ORT 1.19.2 CPUExecutionProvider**.

| Runtime | Median inference latency | Range of seven report medians |
| :--- | ---: | ---: |
| Go `onnx` | **50.917 µs** | 50.750–51.438 µs |
| ONNX Runtime | **44.667 µs** | 41.708–45.042 µs |

Go takes **6.250 µs more per inference**, about **14.0% higher latency**, under these settings. Go uses `CGO_ENABLED=0`, `GOMAXPROCS=1`, and `GOARM64=v8.0`, without the `purego` tag. ORT uses sequential execution, one intra-op and one inter-op thread, and **disabled graph optimizations**. This compares the fixed graph through Go and Python APIs; it does not measure ORT's fully optimized deployment configuration or general model performance.

Each report includes 19 inputs: the upstream vector, zeros, ones, and sixteen seeded random inputs of shape `[1,1,28,28]`. Each case has ten warmups and 100 timed calls per runtime, including owned outputs. Building, loading, input preparation, and serialization are outside timing. The table uses the median of seven per-report medians. All numerical, top-1, original/converted-model, and upstream reference checks pass; maximum Go/ORT absolute error is `1.9073486328125e-5` with `atol=1e-4`, `rtol=1e-5`.

A separate ordinary Go benchmark records **1,265 B/op and 24 allocs/op** after warmup. It uses a different deterministic input and timing scope; its latency is not substituted into the ORT comparison. Static MNIST sessions retain **83,664 bytes of logical destination payload** after first use, plus metadata. That retention reduces recurring allocations and increases cold-call cost; [Pass 18](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS18.md) records the memory and lifecycle tradeoff.

### Performance progression

Recorded Go CPU latency on the pinned MNIST workload has fallen from **1,187.81 µs to 50.917 µs**, about **23.3×** across these historical observations. The table shows selected milestones on the same MNIST workload and fixed comparison policy. Early entries are single comparison runs; entries from v0.10.5 onward summarize repeated comparisons. Each row retains its own contemporaneous ORT reference. Hardware state, variance, and ORT movement affect the ratios across these separate experiments. Go / ORT divides the two latency medians; lower is better. Backend version labels below refer to `neuralnetwork`.

| Milestone / evidence | Go median (µs) | ORT median (µs) | Go / ORT |
| :--- | ---: | ---: | ---: |
| [Initial CPU baseline][early-comparison] | 1,187.810 | 41.790 | 28.42× |
| [v0.8.0 integration][early-comparison] | 689.580 | 41.540 | 16.60× |
| [v0.9.0 integration][early-comparison] | 452.900 | 44.620 | 10.15× |
| [v0.10.0 integration][early-comparison] | 324.210 | 44.210 | 7.33× |
| [v0.10.2 integration][early-comparison] | 161.810 | 42.960 | 3.77× |
| [v0.10.5: convolution tiles][v0105-results] | 98.855 | 44.375 | 2.23× |
| [v0.10.7: preserving ReLU][v0107-results] | 68.042 | 44.750 | 1.52× |
| [Pass 11: reuse decoded constants](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS11.md) | 65.813 | 44.750 | 1.47× |
| [Pass 12: prepare call metadata](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS12.md) | 62.792 | 44.833 | 1.40× |
| [Pass 13: retain constant Reshape](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS13.md) | 61.750 | 44.167 | 1.40× |
| [Pass 14: v0.10.8 ARM64 ReLU](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS14.md) | 55.146 | 42.417 | 1.30× |
| [Pass 15: v0.10.9 broadcast metadata](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS15_RELEASE.md) | 54.750 | 42.375 | 1.29× |
| [Pass 16: v0.10.10 Add adapter](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS16_RELEASE.md) | 54.625 | 42.084 | 1.30× |
| [Pass 18: retain static destinations](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS18.md) | 51.333 | 44.209 | 1.16× |
| [Pass 19: reuse node arguments](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS19.md) | 50.917 | 44.375 | 1.15× |
| [Pass 20: reuse actual dtype](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS20.md) | **50.917** | **44.667** | **1.14×** |

[early-comparison]: https://github.com/GopherML/onnx/blob/c2d5123/tools/compare_runtime/README.md#timing-and-observed-result
[v0105-results]: https://github.com/GopherML/onnx/blob/58ee8a1/README.md
[v0107-results]: https://github.com/GopherML/onnx/blob/3441c84/README.md

[Pass 17](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS17.md) was an investigation without a production change. The archived reports preserve before/after measurements, allocation counts, variance, correctness checks, and rejected experiments. Small timing changes in Passes 15, 16, 19, and 20 should be read with their recorded variance; allocation reductions and changes in ORT's reference timing are reported separately.

### Run benchmarks

Benchmark the checked-in inference fixtures without Python or downloads:

```sh
CGO_ENABLED=0 GOMAXPROCS=1 go test . -run '^$' -bench '^BenchmarkInference$' -benchmem
```

For the recorded MNIST workload, the comparison driver and Go runner are [archived at this revision](https://github.com/GopherML/onnx/tree/c2d5123/tools/compare_runtime). The top-level `tools/compare_runtime.py`, runner, and requirements file are no longer tracked. The archived [setup and usage guide](https://github.com/GopherML/onnx/blob/c2d5123/tools/compare_runtime/README.md) describes fixture preparation and ORT configuration; use those tool files with the current runtime to compare current code. The [archived Pass 20 evidence](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/tools/compare_runtime/pass20/README.md) retains raw samples, fingerprints, summaries, and replay scripts, which also require the archived driver.

Once `.cache/compare-runtime/mnist-ir8-opset13.onnx` is prepared, run the separate ordinary Go benchmark:

```sh
CGO_ENABLED=0 GOMAXPROCS=1 go test . -run '^$' -bench '^BenchmarkMNIST$' -benchmem
```

This benchmark skips when the optional model is absent. Its results alone do not reproduce the 19-case Go/ORT comparison above.

## Core Runtime Contracts

### Model Loading, Metadata & Output Selection

`Load` accepts an `io.Reader`; `LoadBytes` accepts model bytes; `LoadFile` opens and closes the model path. `NewFloat32`, `NewFloat16`, `NewInt64`, `NewInt32`, `NewInt8`, `NewUint8`, and `NewBool` copy row-major values and shapes, and typed output accessors (`Float32Values`, `Float16Values`, `Int64Values`, `Int32Values`, `Int8Values`, `Uint8Values`, `BoolValues`) also return independent copies.

Use `model.Metadata().Inputs` and `.Outputs` to inspect names, types, dimensions, and defaulted inputs. Input names are the keys in the map passed to `Session.Run`. An omitted defaulted input uses its initializer; supplying it overrides that default within the declared type and shape.

`RunOptions{}` returns all declared outputs in declaration order. To select outputs in a particular order, pass their names:

```go
outputs, err = session.Run(ctx, inputs, onnx.RunOptions{
	Outputs: []string{"probabilities"},
})
```

Selecting fewer outputs still executes the whole graph. Returned `NamedTensor` results own independent storage and remain valid after later runs or closing the session and model.

### Opt-In Metal GPU Execution (`-tags=metal`)

To opt into Metal GPU execution on Apple Silicon (`darwin/arm64` with `CGO_ENABLED=1` and `-tags=metal`), configure `Options.Execution`:

```go
model, err := onnx.LoadFile(ctx, "testdata/inference/models/mlp.onnx", onnx.Options{
	Execution: onnx.ExecutionOptions{
		Device:              onnx.DeviceMetal,
		WeightPrecision:     onnx.WeightFloat16, // WeightFloat32 (default), WeightFloat16, WeightBFloat16
		ActivationPrecision: onnx.ActivationFloat32,
	},
})
```

Requesting `DeviceMetal` on non-Metal builds or hosts without Metal fails explicitly at `Load*` with `onnx.ErrUnavailable` rather than silently falling back to CPU. Setting `ActivationPrecision` to `onnx.ActivationFloat16` requires `DeviceMetal` and `WeightFloat16`.

### Reuse Models, Sessions & External Weights

Load a model once and reuse its session for repeated inference. On CPU, eligible static graphs reuse bounded private destinations after the first call while dynamic geometry uses ordinary allocation; on Metal, `metalCache` pools activation buffers by `(dtype, elements)` across runs. Each session permits one active run. Use separate sessions from the same model for concurrent requests; overlapping `Run` or `Close` on one session returns `ErrBusy` immediately.

Close sessions when finished to release their retained storage and session slots. `Model.Close` prevents new sessions; existing sessions remain usable until closed. Failed or cancelled runs publish no partial outputs and leave the session reusable. Pass a `context.Context` to loading and inference for cancellation. Most synchronous kernels complete before cancellation is observed; ReLU also checks between chunks.

External weights require `Options.ExternalData`, including with `LoadFile`. Use `NewDirectoryResolver` for weights beneath an explicitly chosen directory, or implement `ExternalDataResolver` for your storage. The resolver remains caller-owned; close a directory resolver after loading. `LoadFile` never infers permission to read neighboring weight files.

### Compatible Models & Resource Limits

The supported profile is **IR 4–10**, exactly one empty standard-domain import at **opsets 11–21**, dense **Float32 / Float16 / Int64 / Int32 / Int8 / Uint8 / Bool** tensors, dynamic leading and non-leading input dimensions, and serial CPU or opt-in Metal GPU execution. The [capability table](CAPABILITIES.md) lists **73 operators** (158 audited capability records) with exact dtype, rank, attribute, and optional-slot restrictions.

Verified real-world models include transformer encoders (`all-MiniLM-L6-v2`), Vision Transformers (`vit-base-patch16-224`), object detectors (`yolov8n`), modern ConvNets (`convnext-tiny-224`), audio ASR (`Whisper-tiny` encoder), dense monocular depth (`DepthAnything-v2-Small`), semantic segmentation (`SegFormer-B0`), static INT8 QDQ vision (`MobileNetV2`, `EfficientNet-Lite4`, `ResNet-50`), Hugging Face dynamically quantized models (`Xenova/all-MiniLM-L6-v2`, `Xenova/resnet-50`), MLPs, branching/residual CNNs, and models with runtime shape subgraphs, `ConvTranspose`, `Resize`, `LayerNormalization`, `Gelu`, `Trilu`, and multi-dtype `Cast`/`Where` masks. Check the capability table before exporting or choosing a model; support for a backend kernel alone does not establish model compatibility. Arbitrary ONNX models (e.g., control-flow subgraphs or sequence/optional types) are not supported.

`Options{}` selects finite resource limits. Configure `Options.Limits` when you need explicit load, tensor, live-memory, workspace, or session budgets. These are logical runtime budgets rather than process RSS limits. See the archived [runtime contract](https://github.com/GopherML/onnx/blob/a5ea458f0ec147f7878d838730751a841549fb46/docs/runtime-contract.md) for accounting and numerical policies, including pooling and normalization reference differences.

## Runnable Examples

Run these commands from the repository root with `CGO_ENABLED=0`:

| Command | Workload Demonstrated | Source |
| :--- | :--- | :--- |
| `go run ./examples/inference -graph mlp -batch 3` | Batched MLP with symbolic leading batch dimension | [examples/inference/main.go](examples/inference/main.go) |
| `go run ./examples/inference -graph branch -batch 3` | Branching graph with multiple named inputs and outputs | [examples/inference/main.go](examples/inference/main.go) |
| `go run ./examples/inference -graph shape -batch 3` | Runtime shape operations and `int64` outputs | [examples/inference/main.go](examples/inference/main.go) |
| `go run ./examples/inference -graph cnn -batch 3` | NCHW convolution and pooling | [examples/inference/main.go](examples/inference/main.go) |
| `go run ./examples/inference -graph exported -batch 3` | Unmodified compatible IR-8/opset-17 PyTorch MLP export | [examples/inference/main.go](examples/inference/main.go) |
| `go run ./examples/external -batch 3` | Explicit `NewDirectoryResolver` external-weights loading | [examples/external/main.go](examples/external/main.go) |
| `go run ./examples/normalization` | Upstream opset-17 `LayerNormalization` model | [examples/normalization/main.go](examples/normalization/main.go) |

## GopherML Ecosystem

| Repository | Role |
| :--- | :--- |
| [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork) | Core pure-Go compute, tensor, NEON CPU, and Apple Silicon Metal GPU engine |
| [`GopherML/onnx`](https://github.com/GopherML/onnx) | Go-native ONNX inference runtime and graph compiler |
| [`GopherML/llama`](https://github.com/GopherML/llama) | Llama LLM inference runtime for Go (CPU NEON & resident Metal GPU) |
| [`GopherML/bag`](https://github.com/GopherML/bag) | Bag-of-Words NLP classifier and CLI |

## Development & License

Standard verification commands:

```sh
go test ./...
CGO_ENABLED=0 go test -tags=purego ./...
CGO_ENABLED=1 GOWORK=off METAL_DEVICE_WRAPPER_TYPE=1 go test -tags=metal ./...
```

Follow [AGENTS.md](AGENTS.md), [STYLEGUIDE.md](STYLEGUIDE.md), and the [PR template](.github/PULL_REQUEST_TEMPLATE.md) for contributor and coding-agent conventions.

Licensed under the [MIT License](LICENSE). See [third-party notices](third_party/README.md) for upstream artifacts and dependencies.
