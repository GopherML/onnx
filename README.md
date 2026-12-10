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

- **Pure-Go, zero-Python ONNX runtime:** Load `.onnx` models, supply named `float32`/`int64` tensors, and read named outputs on CPU without Python, `cgo`, or native C++ runtime libraries.
- **Powered by `GopherML/neuralnetwork v0.21.0`:** Combines vectorized CPU execution (ARM64 NEON / x86-64 SIMD) with opt-in resident Apple Silicon Metal GPU execution (`DeviceMetal`) supporting `WeightFloat32`, `WeightFloat16`, and `WeightBFloat16` weights plus opt-in `ActivationFloat16` CNN activations.
- **Load-time graph compiler & optimizer:** Performs budget-bounded constant folding, redundant node elimination (`Identity`, no-op `Transpose`/`Reshape`), `Conv + BatchNormalization` and `Pad + Conv` fusion, and lifetime-aware Metal activation buffer pooling.
- **Audited conformance & safety:** Supports ONNX IR 8 standard-domain opsets **13**, **17**, and **20** (37 / 38 / 39 operators respectively in [CAPABILITIES.md](CAPABILITIES.md)) with finite resource budgets, owned outputs, and `context.Context` cancellation.

## Install

Requires **Go 1.27.3** or later, as specified in [go.mod](go.mod).

```sh
go get github.com/GopherML/onnx
```

Build modes:

- **Default (`CGO_ENABLED=0`):** Pure-Go CPU backend with architecture-specific SIMD/NEON acceleration and zero `cgo` dependencies.
- **Portable (`CGO_ENABLED=0 -tags=purego`):** Pure-Go portable CPU backend without architecture-specific assembly.
- **Apple Silicon Metal GPU (`CGO_ENABLED=1 -tags=metal`):** Enables opt-in `onnx.DeviceMetal` execution on macOS Apple Silicon while keeping `onnx.DeviceCPU` as the zero-value default.

## Quickstart

Run the checked-in CLI example from the repository root (models and reference fixtures run offline after module download):

```sh
CGO_ENABLED=0 go run ./examples/inference -graph mlp -batch 1
```

Or embed `github.com/GopherML/onnx` directly in Go (run from the repository root so the fixture path resolves, or substitute your model's path, input name, shape, and values from `model.Metadata()`):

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

`Load` accepts an `io.Reader`; `LoadBytes` accepts model bytes. `NewFloat32` and `NewInt64` copy row-major values and shapes, and typed output accessors also return copies.

Use `model.Metadata().Inputs` and `.Outputs` to inspect names, types, dimensions, and defaulted inputs. Input names are the keys in the map passed to `Run`. An omitted defaulted input uses its initializer; supplying it overrides that default within the declared type and shape.

`RunOptions{}` returns all declared outputs in declaration order. To select outputs in a particular order, pass their names:

```go
outputs, err = session.Run(ctx, inputs, onnx.RunOptions{
	Outputs: []string{"probabilities"},
})
```

Selecting fewer outputs still executes the whole graph. Results own independent storage and remain valid after later runs or closing the session and model.

To opt into Metal GPU execution on Apple Silicon (`-tags=metal`), configure `Options.Execution`:

```go
model, err := onnx.LoadFile(ctx, "testdata/inference/models/mlp.onnx", onnx.Options{
	Execution: onnx.ExecutionOptions{
		Device:              onnx.DeviceMetal,
		WeightPrecision:     onnx.WeightFloat16, // WeightFloat32 (default), WeightFloat16, WeightBFloat16
		ActivationPrecision: onnx.ActivationFloat32,
	},
})
```

Requesting `DeviceMetal` on non-Metal builds or hosts without Metal fails explicitly at `Load*` with `onnx.ErrUnavailable` rather than silently falling back to CPU.

## Architecture & Backend Matrix

| Backend | Build Mode | Target | Precision / Capabilities |
| :--- | :--- | :--- | :--- |
| `Portable purego` | `CGO_ENABLED=0 -tags=purego` | Any Go-supported CPU | Portable `float32`/`int64` CPU reference kernels across all supported opsets (13, 17, 20); zero `cgo` or assembly |
| `CPU NEON (ARM64)` | `CGO_ENABLED=0` (default) | Apple Silicon & ARM64 (`GOARM64`) | Vectorized `float32`/`int64` CPU execution via `GopherML/neuralnetwork` with zero `cgo` (falls back cleanly on other architectures) |
| `Metal GPU (Apple Silicon)` | `CGO_ENABLED=1 -tags=metal` | macOS Apple Silicon (`darwin/arm64`) | Opt-in `DeviceMetal` single-scope resident execution; `WeightFloat32`/`WeightFloat16`/`WeightBFloat16` weights, `ActivationFloat32`/`ActivationFloat16` CNN activations, and seamless CPU fallback for host-only ops |

## Apple Silicon Benchmarks

Summary of verified measurements on **Apple M3 (macOS arm64)** from the CPU comparison and [GPU_ONNX_REPORT.md](GPU_ONNX_REPORT.md):

- **MNIST CNN (CPU NEON vs. ORT 1.19.2, graph optimizations disabled):** **50.917 µs** (Go `CGO_ENABLED=0`, `GOMAXPROCS=1`) vs. **44.667 µs** (ORT `CPUExecutionProvider`, 1T) — **1.14× ORT latency**, down from an initial `1,187.81 µs` baseline (**23.3×** speedup).
- **Production-style Metal GPU vs. CPU NEON & live ORT 1.22.2 (`ORT_ENABLE_ALL`, `GPU_ONNX_REPORT.md` `ONNX-20` / `ONNX-19`):**

| Workload (Apple M3) | Go CPU 1T | Go CPU MT (8c) | ORT 1.22.2 1T | ORT 1.22.2 MT | Go Metal (Best Mode) | Metal vs. ORT 1T (vs. ORT MT) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `MiniLMEncoder_B4_S32` (51-op Opset 20) | 16.784 ms | 9.304 ms | 4.744 ms | 1.425 ms | **1.434 ms** (`BF16`, 1 submit) | **3.31× faster** (0.99× vs. MT) |
| `TransformerBlock_B4_S32` (29-op Opset 17) | 21.407 ms | 8.694 ms | 7.589 ms | 2.333 ms | **1.870 ms** (`FP16`, 1 submit) | **4.06× faster** (**1.25× faster** vs. MT) |
| `MobileNetV2Stage_B16` (100% GPU-resident) | 22.482 ms | 15.738 ms | 3.851 ms | 2.809 ms | **1.930 ms** (`FP16`, `ONNX-20`) / **1.196 ms** (`FP16 ActFP16`, `ONNX-19`) | **2.00×–3.25× faster** (**1.46×–2.27× faster** vs. MT) |
| `ResNetBottleneck_B16` (`Conv+BN` folded) | 16.604 ms | 10.210 ms | 6.135 ms | 1.781 ms | **1.834 ms** (`FP32`, 1 submit) | **3.35× faster** (0.97× vs. MT) |

Tiny graphs and small `batch=1` MLPs remain faster on CPU NEON (`mlp.onnx`: `3.4 µs` CPU NEON vs. `186–242 µs` Metal) because a Metal command-buffer submit/wait costs ~180–240 µs on M3. See [GPU_ONNX_REPORT.md](GPU_ONNX_REPORT.md) for the complete parity tables, memory savings, and methodology.

## Reuse models and sessions

Load a model once and reuse its session for repeated inference. On CPU, eligible static graphs reuse bounded private destinations after the first call while dynamic geometry uses ordinary allocation; on Metal, `metalCache` pools activation buffers by `(dtype, elements)` across runs. Each session permits one active run. Use separate sessions from the same model for concurrent requests; overlapping `Run` or `Close` on one session returns `ErrBusy` immediately.

Close sessions when finished to release their retained storage and session slots. `Model.Close` prevents new sessions; existing sessions remain usable until closed. Failed or cancelled runs publish no partial outputs and leave the session reusable. Pass a context to loading and inference for cancellation. Most synchronous kernels complete before cancellation is observed; ReLU also checks between chunks.

## More examples

Run these commands from the repository root with `CGO_ENABLED=0`:

| Example | Command | Demonstrates |
| --- | --- | --- |
| Batched MLP | `go run ./examples/inference -graph mlp -batch 3` | Symbolic leading batch dimension |
| Branching graph | `go run ./examples/inference -graph branch -batch 3` | Multiple named inputs and outputs |
| Shape subgraph | `go run ./examples/inference -graph shape -batch 3` | Runtime shape operations and int64 outputs |
| CNN | `go run ./examples/inference -graph cnn -batch 3` | NCHW convolution and pooling |
| PyTorch export | `go run ./examples/inference -graph exported -batch 3` | Unmodified compatible IR-8/opset-17 MLP export |
| External weights | `go run ./examples/external -batch 3` | Explicit external-data resolver |
| Layer normalization | `go run ./examples/normalization` | Upstream opset-17 normalization model |

The source is in [examples/inference](examples/inference/main.go), [examples/external](examples/external/main.go), and [examples/normalization](examples/normalization/main.go).

External weights require `Options.ExternalData`, including with `LoadFile`. Use `NewDirectoryResolver` for weights beneath an explicitly chosen directory, or implement `ExternalDataResolver` for your storage. The resolver remains caller-owned; close a directory resolver after loading. `LoadFile` never infers permission to read neighboring weight files.

## Compatible models

The supported profile is **IR 8**, exactly one empty standard-domain import at **opset 13, 17, or 20**, dense **float32/int64** tensors, and serial CPU or opt-in Metal GPU execution. The [capability table](CAPABILITIES.md) lists **37** operators at opset 13, **38** at opset 17, and **39** at opset 20, with exact dtype, rank, attribute, and optional-slot restrictions.

Supported graphs include MLPs, branching and residual graphs, multiple named inputs/outputs, symbolic leading batches, scalar/empty tensors, runtime shape subgraphs, NCHW 2D CNNs (`Conv`, `BatchNormalization`, `MaxPool`, `AveragePool`, `GlobalAveragePool`), `LayerNormalization` (opset 17/20), `Gelu` (opset 20), and Transformer encoder blocks. Check the capability table before exporting or choosing a model; support for a backend kernel alone does not establish model compatibility. Arbitrary ONNX models are not supported.

`Options{}` selects finite resource limits. Configure `Options.Limits` when you need explicit load, tensor, live-memory, workspace, or session budgets. These are logical runtime budgets rather than process RSS limits. See the archived [runtime contract](https://github.com/GopherML/onnx/blob/a5ea458f0ec147f7878d838730751a841549fb46/docs/runtime-contract.md) for accounting and numerical policies, including pooling and normalization reference differences.

## Performance vs ONNX Runtime

The archived [Pass 20 measurements](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS20.md) compare the same pinned pretrained MNIST CNN and named inputs on **Apple M3, macOS arm64, Go 1.27.2**, using `neuralnetwork` v0.10.10 (at the time of that archived pass; current `main` uses `GopherML/neuralnetwork v0.21.0`) and **ORT 1.19.2 CPUExecutionProvider**.

| Runtime | Median inference latency | Range of seven report medians |
| --- | ---: | ---: |
| Go `onnx` | **50.917 µs** | 50.750–51.438 µs |
| ONNX Runtime | **44.667 µs** | 41.708–45.042 µs |

Go takes **6.250 µs more per inference**, about **14.0% higher latency**, under these settings. Go uses `CGO_ENABLED=0`, `GOMAXPROCS=1`, and `GOARM64=v8.0`, without the `purego` tag. ORT uses sequential execution, one intra-op and one inter-op thread, and **disabled graph optimizations**. This compares the fixed graph through Go and Python APIs; it does not measure ORT's fully optimized deployment configuration or general model performance.

Each report includes 19 inputs: the upstream vector, zeros, ones, and sixteen seeded random inputs of shape `[1,1,28,28]`. Each case has ten warmups and 100 timed calls per runtime, including owned outputs. Building, loading, input preparation, and serialization are outside timing. The table uses the median of seven per-report medians. All numerical, top-1, original/converted-model, and upstream reference checks pass; maximum Go/ORT absolute error is `1.9073486328125e-5` with `atol=1e-4`, `rtol=1e-5`.

A separate ordinary Go benchmark records **1,265 B/op and 24 allocs/op** after warmup. It uses a different deterministic input and timing scope; its latency is not substituted into the ORT comparison. Static MNIST sessions retain **83,664 bytes of logical destination payload** after first use, plus metadata. That retention reduces recurring allocations and increases cold-call cost; [Pass 18](https://github.com/GopherML/onnx/blob/ffc64b74c79167e64ca2354785bc5e3338640127/PERFORMANCE_PASS18.md) records the memory and lifecycle tradeoff.

### Performance progression

Recorded Go CPU latency on the pinned MNIST workload has fallen from **1,187.81 µs to 50.917 µs**, about **23.3×** across these historical observations. The table shows selected milestones on the same MNIST workload and fixed comparison policy. Early entries are single comparison runs; entries from v0.10.5 onward summarize repeated comparisons. Each row retains its own contemporaneous ORT reference. Hardware state, variance, and ORT movement affect the ratios across these separate experiments. Go / ORT divides the two latency medians; lower is better. Backend version labels below refer to `neuralnetwork`.

| Milestone / evidence | Go median (µs) | ORT median (µs) | Go / ORT |
| --- | ---: | ---: | ---: |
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

## GopherML Ecosystem

| Repository | Role |
| :--- | :--- |
| [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork) | Core pure-Go compute, tensor, NEON CPU, and Apple Silicon Metal GPU engine |
| [`GopherML/onnx`](https://github.com/GopherML/onnx) | Go-native ONNX inference runtime and graph compiler |
| [`GopherML/llama`](https://github.com/GopherML/llama) | Llama LLM inference runtime for Go (CPU NEON & resident Metal GPU) |
| [`GopherML/bag`](https://github.com/GopherML/bag) | Bag-of-Words NLP classifier and CLI |

## Development & License

Run the offline verification suites after downloading Go modules:

```sh
go test ./...
CGO_ENABLED=0 go test -tags=purego ./...
CGO_ENABLED=1 GOWORK=off METAL_DEVICE_WRAPPER_TYPE=1 go test -tags=metal ./...
```

Read [AGENTS.md](AGENTS.md), [STYLEGUIDE.md](STYLEGUIDE.md), and the [PR template](.github/PULL_REQUEST_TEMPLATE.md) before contributing. Detailed older guides remain archived: [getting started](https://github.com/GopherML/onnx/blob/a5ea458f0ec147f7878d838730751a841549fb46/docs/getting-started.md), [development](https://github.com/GopherML/onnx/blob/a5ea458f0ec147f7878d838730751a841549fb46/docs/development.md), and [release checklist and fixture provenance](https://github.com/GopherML/onnx/blob/a5ea458f0ec147f7878d838730751a841549fb46/docs/release-checklist.md).

Licensed under the [MIT License](LICENSE). See [third-party notices](third_party/README.md) for upstream artifacts and dependencies.
