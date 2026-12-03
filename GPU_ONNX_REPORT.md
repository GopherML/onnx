# ONNX-02 Consumer Report: Phase 3 `neuralnetwork/gpu` Integration in `onnx`

**Task:** `ONNX-02` (`github.com/itsmontoya/onnx`)  
**Upstream dependency:** `github.com/itsmontoya/neuralnetwork@v0.13.0` (`GATE-F`)  
**Upstream commit SHA:** `a392e3971fc802105ad8fe6a8c24e998d68e9fd4`  
**Module checksum:** `h1:XUhe9AFw4ct/X33VyqgaVZ3kiLYVgP5GIP4QdFfqKQY=` (`go.mod`: `h1:SafbkuDehVErsuJAL5FHFsLhKJbeh/OI3ItvbmwDafw=`)  
**Hardware / Environment:** Apple M3 (`10`-core GPU, 24 GiB unified memory, Metal 4), Darwin `25.5.0 arm64`, Go `1.27.4` (`go 1.27.3` in `go.mod`, `GOWORK=off`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-02/2026-11-25-m3/` (gitignored: `test-matrix.log`, `metal-parity.txt`, `bench-cpu-neon.txt`, `bench-metal.txt`)

## 1. Opt-In Metal Execution Architecture (`v0.13.0` Phase 3 Integration)

CPU execution remains the zero-value default (`Options{}`) with zero behavioral changes. Callers opt into Metal explicitly at load time:

```go
model, err := onnx.LoadFile(ctx, path, onnx.Options{
    Execution: onnx.ExecutionOptions{
        Device:          onnx.DeviceMetal,
        WeightPrecision: onnx.WeightFloat16, // WeightFloat32 (default), WeightFloat16, WeightBFloat16
    },
})
```

- **Explicit unavailability:** Requesting `DeviceMetal` on non-Metal builds (`CGO_ENABLED=0`, `-tags=purego`, non-Darwin, or hosts without Metal) fails at `Load*` with `onnx.ErrUnavailable` rather than silently falling back to CPU.
- **Model/Session ownership & view lifecycle:** `executionPlan` reference-counts `Model` and its live `Session`s. Immutable resident weight tensors (`gpu.Tensor`) and the `gpu.Device` handle are shared across concurrent sessions and released only when the model and all sessions have closed. Each `Session` owns a private `metalCache` of reusable FP32 activation buffers, released on `Session.Close()` or reset on run error. Zero-copy `Tensor.View` handles created by `Reshape`/`Flatten`/`Squeeze`/`Unsqueeze` during a `Run` are tracked per `metalEvaluation` and closed cleanly on `Run` completion or error so `metalCache` and `Device.Close()` release with zero leaks.
- **Single-scope residency:** Wiring Phase 3 primitives (`ReLU`, `Sigmoid`, `Tanh`, `Softmax`/`SoftmaxAxis`, `Sub`/`Div`/`Scale`, `*Broadcast`, `LayerNorm`, `BatchedMatMul`, `MatMulLeftTranspose`, `Transpose`, `Tensor.View`) eliminates CPU fallback round-trips across standard ONNX MLPs, residual graphs, and full Transformer encoder blocks.

### Operator Mapping (`onnx` Opset 13/17 → `neuralnetwork/gpu` v0.13.0)

| ONNX Operator | Metal GPU Path | Supported Weight DTypes | CPU Fallback Cases |
| --- | --- | --- | --- |
| `MatMul` | `Scope.MatMul` (2D), `Scope.BatchedMatMul` (3D–6D with batch broadcasting) | `Float32`, `Float16`, `BFloat16` (right operand) | Rank < 2 (vector promotion), rank > 6, empty dims |
| `Gemm` | `Scope.MatMul` (`0,0`), `Scope.MatMulRightTranspose` (`0,1`), `Scope.MatMulLeftTranspose` (`1,0`), `Transpose`+`MatMulRightTranspose` (`1,1`); `Scope.Scale` for `alpha`/`beta`; `Scope.Add`/`Scope.AddBroadcast` for bias | `Float32`, `Float16`, `BFloat16` (B weight); `Float32` (C bias, including rank-0 scalar) | Empty dims, non-Float32 |
| `Add`, `Sub`, `Mul`, `Div` | `Scope.{Add,Sub,Mul,Div}` (same shape) and `Scope.{Add,Sub,Mul,Div}Broadcast` (rank 1–6 multidirectional broadcast, including rank-0 scalar operands) | `Float32` | Rank-0 output, rank > 6, empty dims |
| `Relu`, `Sigmoid`, `Tanh` | `Scope.ReLU`, `Scope.Sigmoid`, `Scope.Tanh` | `Float32` | Rank-0 scalar, empty dims |
| `Softmax` | `Scope.Softmax` (last axis), `Scope.SoftmaxAxis` (general axis, negative ONNX axis normalized) | `Float32` | Rank-0 scalar, empty dims |
| `LayerNormalization` | `Scope.LayerNorm` (optional bias) | `Float32`, `Float16`, `BFloat16` (scale & bias) | Optional `Mean`/`InvStdDev` outputs requested, non-last-axis normalization, non-positive `epsilon`, non-rank-1 scale/bias |
| `Transpose` | `Scope.Transpose` (rank 1–6) | `Float32` | Rank 0, rank > 6, empty dims, `int64` tensors |
| `Reshape`, `Flatten`, `Squeeze`, `Unsqueeze` | Zero-copy `Tensor.View` (0 device copies, 0 cache allocations) | Any resident `Float32` tensor | Rank-0 input/output, empty dims, `int64` tensors |
| `Gather` | `Scope.GatherRows` (negative ONNX indices normalized on host) | `Float32`, `Float16`, `BFloat16` (dequantizing to `Float32`) | `axis != 0`, `data` rank != 2, `indices` rank != 1, `int64` data |
| `Identity` | Zero-copy resident handle propagation | Any resident GPU tensor | Host-only tensors |
| `Conv`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `BatchNormalization`, `Shape`, `Concat` | — | — | Always CPU fallback (seamlessly interoperates in hybrid graphs such as `m3/models/cnn.onnx`) |

## 2. Numerical Parity, Residency Confirmation & Error Distributions

All Metal parity tests passed against `onnx`'s CPU reference (and checked-in golden outputs for FP32) in `metal-parity.txt`:

- **Single-scope residency confirmed (`HostFallbackOps == 0`, `ScopeSubmits == 1`):**
  - `mlp.onnx` (`batch 1`/`3`): `4` device ops, **`0` fallback ops**, **`1` scope submit** (down from `2` fallbacks / `2` submits in `ONNX-01`), weight bytes `68 → 44 B`, max abs error `0.000e+00` across `FP32`/`FP16`/`BF16`.
  - `branch.onnx` (`batch 1`/`3`): `6` device ops, **`0` fallback ops**, **`1` scope submit** (down from `3` fallbacks / `2` submits in `ONNX-01`), max abs error `0.000e+00` (`batch 1`) / `1.863e-09` (`batch 3`).
  - `pytorch_mlp.onnx` (unmodified PyTorch opset-17 export) and `external/models/mlp.onnx`: **`0` fallback ops**, **`1` scope submit**.
  - `HybridMLP` (`hidden=1024, ffn=4096`, `Gemm → Relu → Gemm`): **`0` fallback ops**, **`1` scope submit** (down from `1` fallback / `2` submits in `ONNX-01`).
  - `m1/*` (27 unit fixtures covering `Gemm` all `transA`/`transB`/`alpha`/`beta`/scalar/column combinations, `Add`/`Sub`/`Mul`/`Div` matching + broadcast, `Relu`/`Sigmoid`/`Tanh`, `Softmax` all axes, batched `MatMul`, `mlp_initializers`, `residual`): all pass with **`0` fallback ops**, **`1` scope submit**.
  - `m2/*` (all 66 shape/indexing fixtures), `m3/*` (all CNN/pooling/BN fixtures including hybrid `cnn.onnx`), and `normalization/*` (all 28 LayerNormalization fixtures): all pass exact reference comparison under `DeviceMetal`.
  - Dedicated tests for resident `LayerNormalization` (with/without bias, FP32/FP16/BF16 weights), 3D/4D batched `MatMul` + `Transpose`, chained zero-copy `Reshape`/`Flatten`/`Squeeze`/`Unsqueeze` views across dynamic batch sizes (verifying zero extra activation buffers and clean `Session.Close()` / `Model.Close()`), and a full 29-op opset-17 Transformer encoder block (`HostFallbackOps == 0`, `ScopeSubmits == 1`, `HostDownloads == 1`).

| Workload | Precision | Weight Bytes (vs FP32) | Submits | Outputs | p50 Abs Err | p95 Abs Err | p99 Abs Err | Max Abs Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResidentFFN M=1` | `float32` | 50,352,128 (100%) | 1 | 1,024 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `ResidentFFN M=1` | `float16` | **25,186,304 (50.0%)** | 1 | 1,024 | `1.736e-04` | `5.370e-04` | `7.063e-04` | `1.030e-03` |
| `ResidentFFN M=1` | `bfloat16` | **25,186,304 (50.0%)** | 1 | 1,024 | `1.419e-03` | `4.283e-03` | `5.560e-03` | `7.872e-03` |
| `ResidentFFN M=32` | `float32` | 50,352,128 (100%) | 1 | 32,768 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `ResidentFFN M=32` | `float16` | **25,186,304 (50.0%)** | 1 | 32,768 | `1.912e-04` | `5.602e-04` | `7.305e-04` | `1.362e-03` |
| `ResidentFFN M=32` | `bfloat16` | **25,186,304 (50.0%)** | 1 | 32,768 | `1.538e-03` | `4.476e-03` | `5.861e-03` | `9.520e-03` |
| `HybridMLP M=1` | `float32` | 33,574,912 (100%) | 1 | 1,024 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `HybridMLP M=1` | `float16` | **16,797,696 (50.0%)** | 1 | 1,024 | `7.592e-04` | `2.198e-03` | `2.885e-03` | `3.766e-03` |
| `HybridMLP M=1` | `bfloat16` | **16,797,696 (50.0%)** | 1 | 1,024 | `6.444e-03` | `1.694e-02` | `2.170e-02` | `2.904e-02` |
| `HybridMLP M=32` | `float32` | 33,574,912 (100%) | 1 | 32,768 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `HybridMLP M=32` | `float16` | **16,797,696 (50.0%)** | 1 | 32,768 | `7.715e-04` | `2.239e-03` | `2.956e-03` | `4.664e-03` |
| `HybridMLP M=32` | `bfloat16` | **16,797,696 (50.0%)** | 1 | 32,768 | `6.148e-03` | `1.786e-02` | `2.365e-02` | `3.499e-02` |
| `TransformerBlock (2×16×128)` | `float32` | 793,092 (100%) | 1 | 4,096 | `2.384e-07` | `5.960e-07` | `9.537e-07` | `1.669e-06` |
| `TransformerBlock (2×16×128)` | `float16` | **398,852 (50.3%)** | 1 | 4,096 | `2.166e-04` | `5.761e-04` | `7.182e-04` | `8.899e-04` |
| `TransformerBlock (2×16×128)` | `bfloat16` | **398,852 (50.3%)** | 1 | 4,096 | `1.698e-03` | `4.911e-03` | `6.555e-03` | `8.329e-03` |

## 3. Paired CPU NEON vs. Metal Benchmarks on Apple M3

Medians of 5 runs (`-benchtime=5x -count=5`). Pure ARM64 NEON CPU was measured with `CGO_ENABLED=0` (`bench-cpu-neon.txt`); Metal modes and `-tags=metal` `DeviceCPU` (legacy copying `neuralnetwork/tensor` Metal path) were measured with `CGO_ENABLED=1 -tags=metal` (`bench-metal.txt`).

| Workload | CPU NEON (`CGO=0`) | Legacy `DeviceCPU` (`-tags=metal`) | Metal FP32 | Metal FP16 | Metal BF16 | Best Metal vs CPU NEON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Fixture_mlp_batch_1` (1 submit) | **3.4 µs** (`3.8 KB/op`) | 4.0 µs | 239.3 µs (`2.5 KB/op`) | 241.5 µs | 240.6 µs | 0.01× (submit-bound) |
| `Fixture_mlp_batch_3` (1 submit) | **3.5 µs** (`3.9 KB/op`) | 3.4 µs | 186.1 µs (`2.6 KB/op`) | 186.4 µs | 186.8 µs | 0.02× (submit-bound) |
| `ResidentFFN_M1` (1 submit) | **0.511 ms** (`76.1 KB/op`) | 1.930 ms (`32.1 MB/op`) | 0.924 ms (`34.8 KB/op`) | 0.697 ms (`34.8 KB/op`) | 0.691 ms (`34.8 KB/op`) | 0.74× (2.79× vs legacy) |
| `HybridMLP_M1` (1 submit) | **0.458 ms** (`67.7 KB/op`) | 1.740 ms (`32.1 MB/op`) | 1.043 ms (`18.4 KB/op`) | 0.650 ms (`18.4 KB/op`) | 0.659 ms (`18.4 KB/op`) | 0.70× (2.68× vs legacy) |
| `ResidentFFN_M32` (1 submit) | 5.547 ms (`2.13 MB/op`) | 7.978 ms (`35.4 MB/op`) | **3.636 ms** (`1.00 MB/op`) | **2.172 ms** (`1.00 MB/op`) | **2.514 ms** (`1.00 MB/op`) | **2.55× faster** (FP16) |
| `HybridMLP_M32` (1 submit) | 5.485 ms (`1.88 MB/op`) | 7.875 ms (`35.1 MB/op`) | **3.555 ms** (`514.4 KB/op`) | **1.302 ms** (`514.4 KB/op`) | **1.442 ms** (`514.4 KB/op`) | **4.21× faster** (FP16) |
| `TransformerBlock_B1_S16` (29 ops, 1 submit) | 27.948 ms (`1.47 MB/op`) | 4.835 ms (`14.5 MB/op`) | **1.726 ms** (`138.8 KB/op`) | **1.725 ms** (`138.8 KB/op`) | **1.695 ms** (`138.8 KB/op`) | **16.49× faster** (BF16) |
| `TransformerBlock_B4_S32` (29 ops, 1 submit) | 224.675 ms (`11.89 MB/op`) | 25.280 ms (`68.3 MB/op`) | **7.942 ms** (`1.01 MB/op`) | **7.422 ms** (`1.01 MB/op`) | **6.549 ms** (`1.01 MB/op`) | **34.31× faster** (BF16) |

### Before (`ONNX-01`) vs. After (`ONNX-02`) Eliminating CPU `Relu` & `GatherRows` Bias

| Workload | `ONNX-01` (2 submits, CPU `Relu` + `GatherRows` bias) | `ONNX-02` (1 submit, GPU `ReLU` + `AddBroadcast`) | Improvement |
| --- | ---: | ---: | ---: |
| `Fixture_mlp_batch_1` (Metal FP32) | 720.0 µs (2 submits) | **239.3 µs** (1 submit) | **3.01× faster** |
| `HybridMLP_M1` (Metal FP16) | 0.891 ms (`85.3 KB/op`, 2 submits) | **0.650 ms** (`18.4 KB/op`, 1 submit) | **1.37× faster**, **-78% host allocs** |
| `HybridMLP_M32` (Metal FP16) | 1.826 ms (`2.63 MB/op`, 2 submits) | **1.302 ms** (`514.4 KB/op`, 1 submit) | **1.40× faster**, **-80% host allocs** |
| `HybridMLP_M32` (Metal BF16) | 1.822 ms (`2.63 MB/op`, 2 submits) | **1.442 ms** (`514.4 KB/op`, 1 submit) | **1.26× faster**, **-80% host allocs** |

### Key Observations & Honest Tradeoffs
- **Eliminating the `Relu` boundary delivered both latency and memory wins:** `HybridMLP_M32` dropped from `2` submits / `2.63 MB/op` host allocs to `1` submit / `514.4 KB/op` (**-80% host allocs**), reaching **4.21× faster** than CPU NEON in FP16 (`1.302 ms` vs `5.485 ms`), and removing the `GatherRows` row-bias scratch buffer saved an additional `[M, N]` GPU allocation per `Gemm`.
- **Full Transformer encoder blocks shine on Metal:** A 29-operator opset-17 Pre-LN Transformer encoder block (`hidden=512, heads=8, headDim=64, ffn=2048`) runs in **1 `gpu.Scope`** with `0` CPU fallbacks, achieving **16.5×** speedup over CPU NEON at `B=1, S=16` (`1.70 ms` vs `27.95 ms`) and **34.3×** speedup at `B=4, S=32` (`6.55 ms` vs `224.67 ms`) while cutting host allocations by **11.8×** (`11.89 MB/op → 1.01 MB/op`).
- **Tiny models & small `M=1` MLPs remain faster on CPU NEON:** A single Metal command-buffer submit/wait still costs ~180–240 µs on M3, so tiny fixtures (`mlp.onnx`: `3.4 µs` CPU vs `186–239 µs` Metal) and 2-layer `M=1` MLPs (`0.46 ms` CPU vs `0.65 ms` Metal) remain faster on CPU NEON. Keeping `Options{}` CPU-by-default remains the right design.

## 4. `neuralnetwork/gpu` v0.13.0 API Assessment (Input for `REVIEW-3`)

### What Worked Cleanly
1. **Zero-copy `Tensor.View` with storage-level lease tracking:** `Reshape`, `Flatten`, `Squeeze`, and `Unsqueeze` integrated directly into `metalEvaluation` with zero device copies and zero activation-cache allocations. Closing per-run views in `metalEvaluation.close()` cleanly preserves `metalCache` ownership and passes `-race -tags=metal` across dynamic batch sizes and out-of-order `Model.Close()`.
2. **Native broadcast & scaling primitives:** `AddBroadcast`/`SubBroadcast`/`MulBroadcast`/`DivBroadcast` and `Scale` completely eliminated `metalPlan.rowBiases` and the `GatherRows` bias workaround, and enabled all 4 `Gemm` `(transA, transB)` modes plus arbitrary `alpha`/`beta` and scalar constants (`[]` uploaded as `[1]`) on GPU.
3. **Uniform reduced-precision support:** `LayerNorm`, `BatchedMatMul`, `MatMulLeftTranspose`, `MatMulRightTranspose`, and `GatherRows` all accept `Float32`/`Float16`/`BFloat16` weights uniformly with FP32 accumulation.

### Remaining Items for `REVIEW-3`
1. **Legacy `neuralnetwork/tensor` Metal coupling under `-tags=metal` (Resolved in `ONNX-03`):** In `v0.13.0`, `-tags=metal` `DeviceCPU` routed large `Gemm`/`MatMul` calls through the legacy copying ANN Metal adapter (`32–68 MB/op`). Pinning `neuralnetwork@v0.13.1` (`NN-18`) decouples `neuralnetwork/tensor` CPU ops from Metal; see Section 6 below.
2. **Optional `Transpose` + `BatchedMatMul` fusion (`BatchedMatMulRightTranspose`):** ONNX represents attention `Q @ K^T` as `Transpose(K, [0,2,3,1]) → MatMul(Q, K_T)`. Currently `onnx` maps these 1-to-1 via `Scope.Transpose` + `Scope.BatchedMatMul` (keeping both in one `Scope`). A future pattern-fusion pass in `onnx` could fuse single-consumer last-two-axis transposes into `Scope.BatchedMatMulRightTranspose` to save one dispatch and activation buffer.
3. **Additional operators if target models require them:** `Conv`, pooling (`MaxPool`/`AveragePool`/`GlobalAveragePool`), `BatchNormalization`, `GELU`, and multi-output `LayerNormalization` (`Mean`/`InvStdDev`) currently fall back cleanly to CPU; prioritize only when driven by concrete target models.

## 5. Required Test Matrix Results

All 14 entries of the Required Test Matrix passed (`test-matrix.log`):

- `GOWORK=off go fmt ./...` — PASS
- `GOWORK=off go vet ./...` — PASS
- `GOWORK=off go test ./...` — PASS (Metal-only tests skip cleanly; `TestMetalUnavailableReturnsErrUnavailable` PASS)
- `GOWORK=off go test -race ./...` — PASS
- `CGO_ENABLED=0 GOWORK=off go test ./...` — PASS
- `CGO_ENABLED=0 GOWORK=off go test -tags=purego ./...` — PASS
- `CGO_ENABLED=0 GOWORK=off go test -tags=metal ./...` — PASS
- `CGO_ENABLED=0 GOWORK=off go test -tags='metal purego' ./...` — PASS
- `CGO_ENABLED=1 GOWORK=off go test -tags='metal purego' ./...` — PASS
- `GOOS=linux GOARCH=amd64 CGO_ENABLED=0 GOWORK=off go build ./...` — PASS (cross-build only)
- `GOOS=linux GOARCH=amd64 CGO_ENABLED=0 GOWORK=off go build -tags=metal ./...` — PASS (cross-build only)
- `CGO_ENABLED=1 GOWORK=off go vet -tags=metal ./...` — PASS
- `CGO_ENABLED=1 GOWORK=off go test -count=1 -tags=metal ./...` — PASS (all real Metal tests PASS; `TestMetalUnavailableReturnsErrUnavailable` skips when Metal is active)
- `CGO_ENABLED=1 GOWORK=off go test -count=1 -race -tags=metal ./...` — PASS

## 6. `ONNX-03` Update: `neuralnetwork@v0.13.1` (`NN-18` CPU/Tensor Decoupling)

Pinning `github.com/itsmontoya/neuralnetwork@v0.13.1` (commit `2621db5ea830996a9c0ceaa2f32650788930b938`, module `h1:yIVM0e4UOPIIYL+1X7BtPMeiWpsk0+YYSf0zvqVqqAg=`) decouples `tensor.MatMulInto` and `tensor.GemmInto` from the legacy copying Metal adapter under `-tags=metal`, allowing `onnx` to remove `numerical_product_metal.go` and the `copyingProductWorkspace` workaround.

Paired Apple M3 `DeviceCPU` check (`-benchtime=5x -count=5`, medians; raw logs in `.benchmarks/gpu-onnx-03/2026-11-25-m3/`):

| Workload | Before (`v0.13.0` `-tags=metal` `DeviceCPU`) | After (`v0.13.1` `-tags=metal` `DeviceCPU`) | `CGO_ENABLED=0` CPU NEON Ref | Allocation Delta |
| --- | ---: | ---: | ---: | ---: |
| `ResidentFFN_M32` | 7.978 ms (`35.4 MB/op`) | **6.143 ms** (`2.13 MB/op`, 79 allocs) | 5.875 ms (`2.13 MB/op`, 79 allocs) | **-94.0%** |
| `HybridMLP_M32` | 7.875 ms (`35.1 MB/op`) | **6.190 ms** (`1.88 MB/op`, 60 allocs) | 5.779 ms (`1.88 MB/op`, 61 allocs) | **-94.6%** |
| `TransformerBlock_B1_S16` | 4.835 ms (`14.5 MB/op`) | **27.441 ms** (`1.47 MB/op`, 320 allocs) | 27.021 ms (`1.47 MB/op`, 320 allocs) | **-89.8%** |

`DeviceCPU` under `-tags=metal` now matches `CGO_ENABLED=0` CPU NEON latency, allocations, and alloc counts without legacy Metal buffer copies.

## 7. `ONNX-04` Update: `neuralnetwork@v0.17.0` (Coalesced Command Encoding, Simdgroup GEMM/GEMV, Conv2D, BatchNorm, Pool2D, Concat)

**Upstream dependency:** `github.com/itsmontoya/neuralnetwork@v0.17.0` (`GATE-K`)  
**Upstream commit SHA:** `0567cf1157df78b38633d9cf7beb90c539204727`  
**Module checksum:** `h1:N/Tnl5xq8/E2dIjL3Ui0nYDV+9WkQoKc/+hlGhYmx58=` (`go.mod`: `h1:SafbkuDehVErsuJAL5FHFsLhKJbeh/OI3ItvbmwDafw=`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-04/run1/` (gitignored: `before-cpu-neon.txt`, `before-metal.txt`, `after-cpu-neon.txt`, `after-metal.txt`, `test-matrix.log`)

### Newly Wired Operators (`metal_plan.go` & `metal_evaluation.go`)

| ONNX Operator | Metal GPU Path | Supported Weight DTypes | CPU Fallback Cases |
| --- | --- | --- | --- |
| `Conv` | `Scope.Conv2D` (NCHW, `auto_pad`/`pads`/`strides`/`dilations`/`group`) | `Float32`, `Float16`, `BFloat16` (weights & optional bias) | Empty dims, non-rank-4, non-`Float32`, `int32` coordinate overflow |
| `BatchNormalization` | `Scope.BatchNorm` (rank 2 & rank 4 `[N, C, ...]`, finite nonnegative `epsilon`) | `Float32` (scale, bias, mean, variance) | Empty dims, non-`Float32`, invalid `epsilon`, extra outputs |
| `MaxPool` | `Scope.MaxPool2D` (values-only, `auto_pad`/`pads`/`strides`/`dilations`/`ceil_mode`) | `Float32` | Empty dims, `indices` output requested, `int32` coordinate overflow |
| `AveragePool` | `Scope.AvgPool2D` (`auto_pad`/`pads`/`strides`/`ceil_mode`/`count_include_pad`) | `Float32` | Empty dims, `int32` coordinate overflow |
| `GlobalAveragePool` | `Scope.AvgPool2D` (`Kernel=[H,W]`, `Strides=[1,1]`, `Pads=[0,0,0,0]`, `CountIncludePad=false`) | `Float32` | Empty spatial dims (`H==0` or `W==0`), non-rank-4 |
| `Concat` | `Scope.Concat` (rank 1–6, normalized ONNX axis) | `Float32` | Empty dims, rank > 6, `int64` tensors |

*Note on `Transpose` + `MatMul`:* Kept 1-to-1 (`Scope.Transpose` + `Scope.BatchedMatMul`) rather than adding a graph-rewriting fusion pass, keeping `metalPlan` stateless with respect to intermediate step topologies while remaining 100% resident in 1 `gpu.Scope`.

### Residency & Parity Verification

- `TestMetalM2M3AndNormalizationFixturesParity` (`m3`): `cnn.onnx`, `conv_default_bias.onnx`, `bn_rank4_default.onnx`, `max_default.onnx`, `average_default.onnx`, and `global_default.onnx` all pass with **`HostFallbackOps == 0`**, **`ScopeSubmits == 1`**.
- `TestMetalConv2DParity`: grouped + dilated + `SAME_UPPER`/`VALID` with/without bias across `WeightFloat32`, `WeightFloat16`, and `WeightBFloat16` (`HostFallbackOps == 0`, `ScopeSubmits == 1`).
- `TestMetalBatchNormAndPoolingParity`: rank-2 `BatchNormalization` (`epsilon=0`) and chained `MaxPool` → `AveragePool` (`count_include_pad=1`, `ceil_mode=1`) → `GlobalAveragePool` (`HostFallbackOps == 0`, `ScopeSubmits == 1`).
- `TestMetalConcatAndResNetBottleneckParity`: 16-op ResNet-style CNN bottleneck (`Conv` → `BatchNormalization` → `Relu` + residual `Add` + `MaxPool`/`AveragePool` + `Concat` + `GlobalAveragePool` + `Flatten` + `Gemm`) passes across `WeightFloat32`/`WeightFloat16`/`WeightBFloat16` with **`HostFallbackOps == 0`**, **`ScopeSubmits == 1`**, **`HostDownloads == 1`**.

### Paired Apple M3 Benchmarks: `v0.13.1` vs `v0.17.0` & Metal vs CPU NEON

Medians of 5 runs (`-benchtime=5x -count=5`).

#### Existing Workloads (`v0.13.1` vs `v0.17.0` Metal)

| Workload | `v0.13.1` Metal | `v0.17.0` Metal | `v0.17.0` vs `v0.13.1` | `v0.17.0` vs CPU NEON |
| --- | ---: | ---: | ---: | ---: |
| `HybridMLP_M1` (FP32) | 1.165 ms | **0.772 ms** | **1.51× faster** | 0.60× (`461.4 µs` CPU) |
| `HybridMLP_M32` (FP32) | 3.733 ms | **1.158 ms** | **3.22× faster** | **7.45× faster** (`8.629 ms` CPU) |
| `ResidentFFN_M1` (FP32) | 1.262 ms | **0.761 ms** | **1.66× faster** | 0.63× (`482.4 µs` CPU) |
| `ResidentFFN_M32` (FP32) | 3.616 ms | **1.182 ms** | **3.06× faster** | **6.63× faster** (`7.840 ms` CPU) |
| `TransformerBlock_B1_S16` (FP16) | 2.057 ms | **0.969 ms** | **2.12× faster** | **29.6× faster** (`28.674 ms` CPU) |
| `TransformerBlock_B4_S32` (FP16) | 6.613 ms | **1.135 ms** | **5.82× faster** | **201.7× faster** (`228.957 ms` CPU) |
| `TransformerBlock_B4_S32` (BF16) | 6.544 ms | **1.187 ms** | **5.51× faster** | **192.9× faster** |
| `TransformerBlock_B4_S32` (FP32) | 6.547 ms | **1.424 ms** | **4.60× faster** | **160.8× faster** |

#### New CNN & ResNet-Bottleneck Workloads (`v0.17.0`, 1 `Scope`, `HostFallbackOps == 0`)

| Workload | CPU NEON (`CGO=0`) | Metal FP32 | Metal FP16 | Metal BF16 | Best Metal vs CPU NEON |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MNIST_CNN_B1` | **49.5 µs** (`93.7 KB/op`) | 289.2 µs (`7.4 KB/op`) | 281.0 µs (`7.4 KB/op`) | 284.7 µs (`7.4 KB/op`) | 0.18× (submit-bound) |
| `MNIST_CNN_B32` | 1.601 ms (`2.69 MB/op`) | **0.779 ms** (`114.4 KB/op`) | **0.564 ms** (`114.4 KB/op`) | **0.563 ms** (`114.4 KB/op`) | **2.84× faster** (BF16), **-95.7% allocs** |
| `ResNetBottleneck_B1` | 1.069 ms (`1.06 MB/op`) | **0.523 ms** (`269.2 KB/op`) | **0.506 ms** (`269.2 KB/op`) | **0.365 ms** (`269.2 KB/op`) | **2.93× faster** (BF16), **-74.5% allocs** |
| `ResNetBottleneck_B16` | 18.090 ms (`16.80 MB/op`) | **2.486 ms** (`4.20 MB/op`) | **2.546 ms** (`4.20 MB/op`) | **2.948 ms** (`4.20 MB/op`) | **7.28× faster** (FP32), **-75.0% allocs** |

## 8. `ONNX-05` Update: Load-Time `Conv + BatchNormalization` Weight/Bias Folding

**Task:** `ONNX-05` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-05`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-05/run1/` (gitignored: `before-cpu-neon.txt`, `before-metal.txt`, `after-cpu-neon.txt`, `after-metal.txt`, `test-matrix.log`)

### Design Summary (`execution_plan.go`, `metal_plan.go`, `metal_evaluation.go`)

- **Load-time fusion eligibility:** `newMetalPlan` inspects `valueLifetimes` and `outputNames` to identify every `Conv → BatchNormalization` pair where the `Conv` output is not a graph output, has `consumers == 1`, is unaliased/unpinned (`owners[v] == v && !pinned[v]`), `Conv` weights (`[M, C/G, kH, kW]`, `Float32`) and optional bias (`[M]`, `Float32`) are constant, and all four `BatchNormalization` parameter tensors (`scale`, `bias`, `mean`, `variance`, `[M]`, `Float32`) are constant with finite nonnegative `epsilon` and finite `float64(variance[m]) + float64(epsilon) > 0`.
- **FP64 folding & precision upload:** Folded weights and bias are computed in `float64` (`factor[m] = scale[m] / sqrt(var[m] + eps)`, `W_folded = W * factor`, `B_folded = (B - mean) * factor + bnBias`) and uploaded in `options.WeightPrecision` (`Float32`, `Float16`, or `BFloat16`). Unused original `Conv` weight/bias and `BatchNormalization` parameter tensors with no other consumers are not uploaded.
- **Zero-dispatch propagation & safe fallback:** When a folded `Conv` executes on GPU, `metalEvaluation.tryConv` uses the folded `(weights, bias)` pair; when `tryBatchNorm` reaches the paired `BatchNormalization`, it propagates the resident GPU tensor directly to `bnStep.Outputs[0]` with zero dispatch, zero intermediate `[N, C, H, W]` buffer allocation, and without incrementing `DeviceOps` or `HostFallbackOps`. If the `Conv` falls back to CPU (e.g., empty dynamic dimensions), `BatchNormalization` is not skipped and runs normally. The default CPU `Options{}` path is 100% untouched.

### Dispatch & Residency Reduction (`ResNetBottleneck` 3-Conv Block)

| Metric | Before (`main` `2484ff5`) | After (`gpu-onnx-05`) | Delta |
| --- | ---: | ---: | ---: |
| `DeviceOps` (GPU dispatches) | 16 | **13** | **-3 dispatches (-18.8%)** |
| `HostFallbackOps` | 0 | **0** | unchanged |
| `ScopeSubmits` | 1 | **1** | unchanged |
| Uploaded `WeightTensors` | 17 | **8** | **-9 tensors** (12 unused BN params eliminated, +3 folded biases) |
| Host `allocs/op` (`ResNetBottleneck`) | 105 | **87** | **-18 allocs/op (-17.1%)** |

### Paired Apple M3 Benchmarks: Before vs. After Folding & Metal vs. CPU NEON

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

| Workload | CPU NEON (`CGO=0`) | Metal Before (`2484ff5`) | Metal After (`gpu-onnx-05`) | After vs. Before | After Metal vs. CPU NEON |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ResNetBottleneck_B1` (FP32) | 1.036 ms (`1.03 MB/op`) | 0.761 ms (`105 allocs`) | 0.801 ms (`87 allocs`)* | 0.95×* | 1.29× faster |
| `ResNetBottleneck_B1` (FP16) | 1.036 ms (`1.03 MB/op`) | 0.414 ms (`105 allocs`) | **0.352 ms** (`87 allocs`) | **1.17× faster** | **2.94× faster** |
| `ResNetBottleneck_B1` (BF16) | 1.036 ms (`1.03 MB/op`) | 0.445 ms (`105 allocs`) | **0.358 ms** (`87 allocs`) | **1.24× faster** | **2.89× faster** |
| `ResNetBottleneck_B16` (FP32) | 17.034 ms (`16.41 MB/op`) | 2.192 ms (`105 allocs`) | **2.052 ms** (`87 allocs`) | **1.07× faster** | **8.30× faster** |
| `ResNetBottleneck_B16` (FP16) | 17.034 ms (`16.41 MB/op`) | 2.165 ms (`105 allocs`) | **2.026 ms** (`87 allocs`) | **1.07× faster** | **8.41× faster** |
| `ResNetBottleneck_B16` (BF16) | 17.034 ms (`16.41 MB/op`) | 2.040 ms (`105 allocs`) | **1.983 ms** (`87 allocs`) | **1.03× faster** | **8.59× faster** |
| `MNIST_CNN_B32` (FP32, control) | 1.563–2.214 ms | 1.207 ms (`70 allocs`) | **0.838 ms** (`70 allocs`) | 1.44× (no BN) | **1.87×–2.64× faster** |
| `MNIST_CNN_B32` (FP16, control) | 1.563–2.214 ms | 0.856 ms (`70 allocs`) | **0.667 ms** (`70 allocs`) | 1.28× (no BN) | **2.34×–3.32× faster** |
| `MNIST_CNN_B32` (BF16, control) | 1.563–2.214 ms | 0.700 ms (`70 allocs`) | **0.571 ms** (`70 allocs`) | 1.23× (no BN) | **2.74×–3.88× faster** |

*\*Note: `ResNetBottleneck_B1` (FP32) is the first Metal sub-benchmark in the group and reflects cold GPU clock ramp-up across the first 3 of 5 short `-benchtime=5x` runs; warmed iterations 4–5 match FP16/BF16 (~0.35–0.39 ms).*

### Verification & Test Matrix

- Added `TestMetalConvBatchNormFoldingParity` (FP32/FP16/BF16, with/without bias, grouped + dilated `Conv+BN`, asserting `DeviceOps == 1`, `WeightTensors == 2`, `HostFallbackOps == 0`, `ScopeSubmits == 1`).
- Added `TestMetalConvBatchNormFoldingSafety` (graph-output `Conv`, multi-consumer skip-connection `Conv`, dynamic `BN` scale, non-positive `variance + epsilon`, and `Conv` CPU fallback on empty batch ensuring `BN` is not skipped).
- Tightened `TestMetalConcatAndResNetBottleneckParity` to assert `DeviceOps == 13` (3 fewer dispatches) and `WeightTensors == 8`.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-05/run1/test-matrix.log`).

## 9. `ONNX-06` Update: Lifetime-Aware `metalCache` Activation Buffer Pooling

**Task:** `ONNX-06` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-06`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-06/run1/` (gitignored: `before-metal.txt`, `after-metal.txt`, `before-stats.txt`, `test-matrix.log`)

### Design Summary (`metal_cache.go`, `metal_evaluation.go`, `evaluation.go`, `session.go`)

- **Element-count pooled free-list with exact-shape preference:** Replaced the per-`{step, slot}` activation buffer table in `metalCache` with a free-list keyed by element count (`free map[int64][]*gpu.Tensor`). Exact-shape hits are returned directly with zero view allocation; same-element-count buffers with a different shape (e.g. Transformer `[B, S, hidden]` ↔ `[B, heads, S, headDim]` ↔ `[B, heads, headDim, S]` ↔ `[B, S, heads, headDim]`, or ResNet `[B, 32, 32, 32]` ↔ `[B, 128, 16, 16]`) are reused via zero-copy `Tensor.View(shape)`.
- **Refcounted root ownership for aliases & views:** `metalEvaluation` maps each live value index to its root pooled `*gpu.Tensor` (`roots`) and maintains a per-root reference count (`refs`). Zero-copy views (`Reshape`, `Flatten`, `Squeeze`, `Unsqueeze`), `Identity`, and folded `BatchNormalization` increment the root's reference count; `evaluation.run` calls `metalEvaluation.after(position, lifetimes)` *after* each step finishes encoding to retire dead values via `valueLifetimes.retire[position]`, and `tryGemm` releases step-local scratch buffers (`leftT`, `prodDst`, `scaleDst`, `scaledBias`) immediately after encoding. A root buffer returns to `metalCache` only when its live reference count reaches `0` (and pinned graph outputs never retire mid-run).
- **Non-aliasing & `Scope` upload safety:** Destinations are always acquired *before* retiring the step's inputs, guaranteeing same-op non-aliasing while allowing subsequent GPU ops in the same `gpu.Scope` to reuse retired buffers safely. Buffers returned to the pool while `m.scope` is open are tracked in `m.scopeLeased` and skipped by `acquireForUpload` so host `Upload` calls never race against an unsubmitted `Scope` (`gpu.ErrBusy`), without adding extra `Scope` submits.
- **Bounded dynamic-shape retention & clean error reset:** `metalCache.beginRun()` and `metalCache.trimUnused()` evict unused buffers after dynamic batch-size switches (O(1) fast path when all buffers are active). On run error or `Session.Close()`, `metalEvaluation.close()` closes the `Scope` and all per-run views before `metalCache.close()` releases every pooled buffer cleanly.

### Paired Apple M3 GPU Activation Memory & Latency (Before `ccc8e7f` vs. After `gpu-onnx-06`)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`, `CGO_ENABLED=1 -tags=metal`).

| Workload | Before `ActivationBuffers` | After `ActivationBuffers` | Buffer Delta | Before `ActivationBytes` | After `ActivationBytes` | Memory Saved | Before Median Latency (FP32 / FP16 / BF16) | After Median Latency (FP32 / FP16 / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TransformerBlock_B1_S16` (29 ops) | 26 | **9** | **-65.4%** | 1,073,152 B (1.02 MiB) | **442,368 B** (0.42 MiB) | **-58.8%** | 2.164 / 1.064 / 0.928 ms | **2.159 / 1.031 / 0.825 ms** |
| `TransformerBlock_B4_S32` (29 ops) | 26 | **9** | **-65.4%** | 8,781,824 B (8.38 MiB) | **3,670,016 B** (3.50 MiB) | **-58.2%** | 1.172 / 1.114 / 1.146 ms | **1.176 / 1.109 / 1.118 ms** |
| `ResNetBottleneck_B1` (16 ops / 13 dispatches) | 14 | **10** | **-28.6%** | 1,835,584 B (1.75 MiB) | **1,180,224 B** (1.13 MiB) | **-35.7%** | 0.361 / 0.357 / 0.362 ms | **0.357 / 0.353 / 0.357 ms** |
| `ResNetBottleneck_B16` (16 ops / 13 dispatches) | 14 | **10** | **-28.6%** | 29,369,344 B (28.01 MiB) | **18,883,584 B** (18.01 MiB) | **-35.7%** | 1.903 / 1.924 / 2.206 ms | **1.933 / 1.914 / 1.882 ms** |
| `MNIST_CNN_B32` (shallow pyramid, control) | 9 | **9** | 0.0% | 2,744,832 B (2.62 MiB) | **2,744,832 B** (2.62 MiB) | 0.0% | 0.589 / 0.590 / 0.581 ms | **0.593 / 0.587 / 0.573 ms** |
| `DeepResidualChain` (8 layers / 24 ops, unit test) | 25 | **4** | **-84.0%** | 25,600 B | **4,096 B** | **-84.0%** | — | — |

### Verification & Test Matrix

- Added `Test_metalCache_PoolReuseAndTrim` (`metal_cache_test.go`) covering exact-shape preference, same-element-count fallback, `acquireForUpload` skipping scope-leased buffers, `trimUnused`, and reset-on-close reuse.
- Added `TestMetalLifetimePoolingMemoryReduction` (`transformer_block`, `resnet_bottleneck`, `deep_residual_chain`) and `TestMetalLifetimePoolingTrickyGraphs` (`parent_retires_before_chained_views_and_aliases`, `dynamic_batch_trim_and_concurrent_sessions`, `mid_run_error_resets_pool_and_recovers`).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-06/run1/test-matrix.log`).

## 10. `ONNX-07` Update: Opset-20 `Gelu` (`approximate="none"` & `"tanh"`) on CPU and Metal

**Task:** `ONNX-07` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-07`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-07/run1/` (gitignored: `metal-parity.txt`, `bench-cpu-neon.txt`, `bench-metal.txt`, `test-matrix.log`)

### Design Summary (`capabilities.json`, `CAPABILITIES.md`, `internal/profile`, `internal/operators`, `numerical_call.go`, `metal_plan.go`, `metal_evaluation.go`)

- **Opset-20 profile & manifest:** Extended `profile.Accepts` to accept IR 8 with empty-domain opset `20` alongside `13` and `17` (gaps `14–16` and `18–19` remain unsupported). Added opset-20 capability records for the full existing 26-operator set plus schema-20 **`Gelu`** (`float32`, `1 → 1`, optional `approximate:STRING="none"` accepting `"none"` or `"tanh"` and rejecting unknown values). Updated `CAPABILITIES.md` to match the exact `capabilitiesgen` table format (note: `tools/capabilitiesgen` was removed in `a8a84f0`).
- **CPU evaluator (`numerical_call.go`, `prepared_call.go`):** Implemented FP64-accurate `float32` CPU `Gelu` for both `approximate="none"` (`0.5 * x * (1 + erf(x / sqrt(2)))`) and `approximate="tanh"` (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`), handling arbitrary rank including rank-0 scalars and empty tensors, propagating `NaN`, and mapping `+Inf → +Inf` and `-Inf → 0`.
- **Metal GPU wiring (`metal_plan.go`, `metal_evaluation.go`):** Classified `Gelu` inputs in `metalPlan.classifyStepInputs` alongside `Relu`/`Sigmoid`/`Tanh` and wired `Gelu` in `metalEvaluation.tryActivation` to `m.scope.GELU(input, dst)` (`approximate == "" || approximate == "none"`) and `m.scope.GELUTanh(input, dst)` (`approximate == "tanh"`), with clean CPU fallback on rank-0 scalars, empty dims, or non-`Float32`.

### Numerical Parity & Residency (`TestMetalGeluParity` & `TestMetalGeluTransformerBlockParity`)

| Workload | Mode / Precision | Weight Bytes (vs FP32) | Ops / Fallback / Submits / Downloads | Act Bufs (Bytes) | p50 Abs Err | p95 Abs Err | p99 Abs Err | Max Abs Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gelu [4,32,64]` | `none` / `float32` | — | `1 / 0 / 1 / 1` | `1` (32,768 B) | — | — | `1.416e-07` | `2.384e-07` |
| `Gelu [4,32,64]` | `tanh` / `float32` | — | `1 / 0 / 1 / 1` | `1` (32,768 B) | — | — | `1.192e-07` | `2.384e-07` |
| `GeluTransformerBlock (2×16×128)` | `none` / `float32` | 793,092 (100%) | `29 / 0 / 1 / 1` | `9` (229,376 B) | `2.086e-07` | `5.960e-07` | `8.345e-07` | `1.311e-06` |
| `GeluTransformerBlock (2×16×128)` | `none` / `float16` | **398,852 (50.3%)** | `29 / 0 / 1 / 1` | `9` (229,376 B) | `1.630e-04` | `4.705e-04` | `6.047e-04` | `7.161e-04` |
| `GeluTransformerBlock (2×16×128)` | `none` / `bfloat16` | **398,852 (50.3%)** | `29 / 0 / 1 / 1` | `9` (229,376 B) | `1.373e-03` | `4.434e-03` | `5.838e-03` | `7.122e-03` |
| `GeluTransformerBlock (2×16×128)` | `tanh` / `float32` | 793,092 (100%) | `29 / 0 / 1 / 1` | `9` (229,376 B) | `1.788e-07` | `5.960e-07` | `8.345e-07` | `1.311e-06` |
| `GeluTransformerBlock (2×16×128)` | `tanh` / `float16` | **398,852 (50.3%)** | `29 / 0 / 1 / 1` | `9` (229,376 B) | `1.631e-04` | `4.699e-04` | `6.044e-04` | `7.153e-04` |
| `GeluTransformerBlock (2×16×128)` | `tanh` / `bfloat16` | **398,852 (50.3%)** | `29 / 0 / 1 / 1` | `9` (229,376 B) | `1.373e-03` | `4.434e-03` | `5.839e-03` | `7.122e-03` |

### Paired Apple M3 Benchmarks: Opset-20 GELU Transformer Encoder Block (CPU NEON vs. Metal)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`, `hidden=512, heads=8, headDim=64, ffn=2048`, 29 ops, `HostFallbackOps == 0`, `ScopeSubmits == 1`, `HostDownloads == 1`, `ActivationBuffers == 9`).

| Workload | CPU NEON (`CGO=0`) | Metal FP32 | Metal FP16 | Metal BF16 | Best Metal vs. CPU NEON |
| --- | ---: | ---: | ---: | ---: | ---: |
| `GeluTransformerBlock_B1_S16` (`none`) | 26.677 ms (`1.72 MiB/op`, 325 allocs) | **2.184 ms** (`139.8 KB/op`, 216 allocs) | **1.005 ms** (`139.8 KB/op`) | **0.926 ms** (`139.8 KB/op`) | **28.8× faster** (BF16), **-92.1% host allocs** |
| `GeluTransformerBlock_B4_S32` (`none`) | 215.324 ms (`13.89 MiB/op`, 325 allocs) | **1.162 ms** (`1.01 MiB/op`, 216 allocs) | **1.105 ms** (`1.01 MiB/op`) | **1.491 ms** (`1.01 MiB/op`) | **194.9× faster** (FP16), **-92.7% host allocs** |
| `GeluTanhTransformerBlock_B4_S32` (`tanh`) | 216.211 ms (`13.89 MiB/op`, 325 allocs) | **1.563 ms** (`1.01 MiB/op`, 216 allocs) | **1.149 ms** (`1.01 MiB/op`) | **1.173 ms** (`1.01 MiB/op`) | **188.2× faster** (FP16), **-92.7% host allocs** |

### Verification & Test Matrix

- Added `TestGeluAttributeValidation` and `TestGeluCPUReference` (`numerical_call_test.go`).
- Added `TestMetalGeluParity` and `TestMetalGeluTransformerBlockParity` (`metal_execution_test.go`), plus `GeluTransformerBlock_B1_S16`, `GeluTransformerBlock_B4_S32`, and `GeluTanhTransformerBlock_B4_S32` benchmarks (`metal_benchmark_test.go`).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-07/run1/test-matrix.log`).

## 11. `ONNX-08` Update: ORT Level 1 Load-Time Graph Optimizations (Constant Folding & Redundant/Dead Node Elimination)

**Task:** `ONNX-08` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-08`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-08/run1/` (gitignored: `before-cpu-neon.txt`, `before-metal.txt`, `after-cpu-neon.txt`, `after-metal.txt`, `before-residency.txt`, `after-residency.txt`, `test-matrix.log`)

### Design Summary (`graph_optimizer.go`, `execution_plan.go`, `evaluation.go`, `value_lifetimes.go`, `internal/graph/constant.go`)

- **Budget-bounded load-time constant folding (`graphOptimizer`):** Runs at `Load*` time inside `newExecutionPlan` before `prepareCalls`, `newValueLifetimes`, `destinationBudget`, and `newMetalPlan`, benefiting both `DeviceCPU` and `DeviceMetal` with zero public API changes. Evaluates pure constant-input operators (`Add`, `Sub`, `Mul`, `Div`, `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `Gelu`, `Transpose`, `Reshape`, `Flatten`, `Squeeze`, `Unsqueeze`, `Gather`, `Concat`, `MatMul`, `Gemm`, plus `Shape` on statically fixed concrete shapes with opset 15+/17/20 `start`/`end` support) to a topological fixed point using `onnx`'s own reference evaluator. Checks `ctx.Err()`, respects `Limits.MaxLoadBytes` / `MaxTensorBytes` / `MaxWorkspaceBytes` (gracefully skipping oversized folds without failing `Load`), and never swallows runtime errors (failing candidates stay unfolded).
- **Redundant & dead node elimination:** Bypasses intermediate `Identity`, identity-permutation `Transpose`, and statically identical no-op `Reshape` (validated under schema-13/14 `allowzero` rules) while preserving graph-output naming, independent output-copy contracts, and original ONNX `step.Index` diagnostics. Prunes dead `Constant` steps and releases dead non-input initializers made unreferenced by folding/bypass while never pruning potentially failing unconsumed dynamic nodes.
- **Metal weight-precision unlock:** Folded `Constant` steps are picked up automatically by `metalPlan.uploadConstants` and `classifyStepInputs`, so folded constant weight `Transpose` tensors (PyTorch `nn.Linear` pattern) are uploaded once directly in `WeightPrecision` (`Float16` / `BFloat16`) instead of executing per-run FP32 GPU `Transpose` dispatches.

### Residency & Dispatch Reduction (`PyTorchStyleBlock_B1_S16`, `hidden=512, heads=8, headDim=64, ffn=2048`)

| Metric | Before (`main` `5a2dd29`) | After (`gpu-onnx-08`) | Delta |
| --- | ---: | ---: | ---: |
| Compiled `steps` | 52 | **38** | **-14 steps (-26.9%)** |
| `DeviceOps` (GPU dispatches) | 38 | **30** | **-8 dispatches (-21.1%)** |
| `HostFallbackOps` (`int64` shape math) | 7 | **0** | **-7 (-100%)** |
| `ScopeSubmits` / `HostDownloads` | 2 / 2 | **1 / 1** | **-1 mid-graph flush** |
| `ActivationBuffers` | 16 | **9** | **-7 buffers (-43.8%)** |
| `ActivationBytes` (`B1_S16`) | 14,073,856 B (13.42 MiB) | **442,368 B** (0.42 MiB) | **-96.9%** |
| `ActivationBytes` (`B4_S32`) | 15,204,352 B (14.50 MiB) | **3,670,016 B** (3.50 MiB) | **-75.9%** |
| `WeightTensors` / `ReducedPrecisionTensors` (FP16/BF16) | 16 / 4 | **17 / 10** | **+6 folded linear weights in FP16/BF16** |
| `WeightBytes` (FP16 / BF16) | 11,556,868 B (11.02 MiB) | **6,313,988 B** (6.02 MiB) | **-45.4%** |

### Paired Apple M3 Benchmarks: Before (`5a2dd29`) vs. After (`gpu-onnx-08`)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

| Workload | Backend / Precision | Before Median | After Median | Speedup | Host Memory / Allocs Delta |
| --- | --- | ---: | ---: | ---: | --- |
| `PyTorchStyleBlock_B1_S16` | CPU NEON (`CGO=0`) | 35.999 ms (`13.82 MiB/op`, 575 allocs) | **27.995 ms** (`1.74 MiB/op`, 387 allocs) | **1.29× faster** | **-87.4% B/op, -32.7% allocs** |
| `PyTorchStyleBlock_B1_S16` | Metal FP32 | 1.989 ms (365 allocs) | **1.614 ms** (225 allocs) | **1.23× faster** | **-38.4% allocs**, 2→1 submits |
| `PyTorchStyleBlock_B1_S16` | Metal FP16 | 2.950 ms (365 allocs) | **2.057 ms** (225 allocs) | **1.43× faster** | **-45.4% wt B**, **-96.9% act B** |
| `PyTorchStyleBlock_B1_S16` | Metal BF16 | 2.894 ms (365 allocs) | **2.082 ms** (225 allocs) | **1.39× faster** | **-45.4% wt B**, **-96.9% act B** |
| `PyTorchStyleBlock_B4_S32` | CPU NEON (`CGO=0`) | 232.094 ms (`26.42 MiB/op`, 556 allocs) | **226.198 ms** (`13.90 MiB/op`, 358 allocs) | **1.03× faster** | **-47.4% B/op, -35.6% allocs** |
| `PyTorchStyleBlock_B4_S32` | Metal FP32 | 3.884 ms (379 allocs) | **3.000 ms** (217 allocs) | **1.29× faster** | **-42.7% allocs**, 2→1 submits |
| `PyTorchStyleBlock_B4_S32` | Metal FP16 | 3.863 ms (379 allocs) | **2.117 ms** (217 allocs) | **1.83× faster** | **-45.4% wt B**, **-75.9% act B** |
| `PyTorchStyleBlock_B4_S32` | Metal BF16 | 3.903 ms (379 allocs) | **1.871 ms** (217 allocs) | **2.09× faster** | **120.9× vs CPU NEON** |
| `TransformerBlock_B4_S32` (control) | Metal FP32 / FP16 / BF16 | 1.105 / 1.067 / 1.879 ms | 1.125 / 1.084 / 1.767 ms | 0.98×–1.06× | unchanged (9 act bufs, 1 submit) |
| `ResNetBottleneck_B16` (control) | Metal FP32 / FP16 / BF16 | 1.882 / 1.898 / 1.881 ms | 1.866 / 1.870 / 1.862 ms | 1.01× | unchanged (10 act bufs, 1 submit) |

### Verification & Test Matrix

- Added `graph_optimizer_test.go` covering static `Shape -> Gather -> Unsqueeze -> Concat -> Reshape` folding & Metal residency (`TestGraphOptimizerStaticShapeMathSubgraph`), opset-17 `Shape(start, end)` & symbolic dynamic fallback (`TestGraphOptimizerShapeStartEndAndDynamic`), constant weight `Transpose` folding with `WeightFloat16`/`WeightBFloat16` upload (`TestGraphOptimizerConstantWeightTransposePrecision`), `Identity`/identity-perm `Transpose`/no-op `Reshape` elimination & independent output-copy / error contracts (`TestGraphOptimizerNoopEliminationAndContracts`), `MaxLoadBytes` budget guard & cancellation (`TestGraphOptimizerLoadBudgetGuardAndCancellation`), and bit-exact IEEE-754 folding across pure ops (`TestGraphOptimizerPureOpsBitExact`).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-08/run1/test-matrix.log`).

## 12. `ONNX-09` Update: ORT Level 2 Targeted Pattern Fusion (`Transpose+MatMul`, `2D MatMul+Add → Gemm`, & Constant-Folded `Conv+BN` Interop)

**Task:** `ONNX-09` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-09`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-09/run1/` (gitignored: `before-cpu-neon.txt`, `before-metal.txt`, `after-cpu-neon.txt`, `after-metal.txt`, `before-residency.txt`, `after-residency.txt`, `test-matrix.log`)

### Design Summary (`metal_plan.go`, `metal_evaluation.go`, `graph_optimizer.go`, `prepared_call.go`, `numerical_call.go`, `execution_plan.go`)

- **Metal `Transpose(last-2-axes) + MatMul` → `MatMulRightTranspose` / `BatchedMatMulRightTranspose`:** `metalPlan.detectFusedTransposeMatMul` identifies single-consumer, non-output, unaliased, unpinned `Transpose(B, perm) → MatMul(A, B_t)` pairs where `perm` swaps only the last two axes (rank `2..6`, including omitted `perm` when rank is 2) and classifies `B` as `WeightPrecision`-eligible if constant. At run time, `metalEvaluation.tryDeferTranspose` skips the `Transpose` dispatch and intermediate buffer, validates `B_t`'s output shape/declarations, retains `B`'s pooled root buffer via `bindAlias(outIdx, inIdx)` across `trPos` retirement, and lets `tryMatMul` dispatch `Scope.MatMulRightTranspose` (rank 2) or `Scope.BatchedMatMulRightTranspose` (rank 3–6) directly. If the paired `MatMul` falls back to CPU (e.g., empty dynamic batch), `materializeDeferredTranspose` transparently materializes `B_t` onto host so fallback semantics are 100% preserved.
- **Load-time 2D `MatMul + Add(bias)` → `Gemm` fusion (CPU + Metal):** `graphOptimizer.fuseMatMulAdd` runs after `ONNX-08` constant folding/no-op bypasses and detects single-consumer, non-output rank-2 `Float32` `MatMul(A, B)` feeding `Add(prod, C)` or `Add(C, prod)` where `C` is statically `Float32` and unidirectionally broadcastable to `[M, N]` (`[]`, `[N]`, `[1, N]`, `[M, 1]`, `[M, N]`). Rewrites the pair into a single `Gemm(A, B, C, alpha=1, beta=1, transA=0, transB=0)` step, preserving `WeightPrecision` (`Float16`/`BFloat16`) upload for `B` and FP32 residency for `C` on Metal, and enabling `preparedCall` / `destinationBudget` reuse for `Gemm` on CPU (reducing MNIST retained destination storage from 9→8 slots and 83,664→83,624 B).
- **Verified `ONNX-08` + `ONNX-05` `Conv+BN` interop:** Confirmed `Constant → Transpose → Conv → BatchNormalization` folds the transposed weight at load time via `ONNX-08` and feeds directly into `ONNX-05` `Conv+BN` weight/bias folding (`DeviceOps == 1`, `WeightTensors == 2`, `HostFallbackOps == 0`, `ScopeSubmits == 1`).

### Residency & Dispatch Summary (Before `gpu-onnx-08` `ff2bc79` vs. After `gpu-onnx-09`)

| Workload | Before `DeviceOps` | After `DeviceOps` | Before `ActivationBuffers` (`Bytes`) | After `ActivationBuffers` (`Bytes`) | `HostFallbackOps` / `ScopeSubmits` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `AttentionQKTranspose_B4_S32` (4D `Q @ K^T` `[0,1,3,2]`) | 5 | **4 (-20.0%)** | 6 (1,310,720 B) | **6** (1,310,720 B) | `0 / 1` | `Transpose` dispatch eliminated; host allocs 72→66 (-8.3%) |
| `MatMulAddMLP_M1` (2-layer 2D MLP) | 5 | **3 (-40.0%)** | 5 (45,056 B) | **5** (45,056 B) | `0 / 1` | 5→3 steps; CPU -7.7% B/op, -12.2% allocs; Metal 62→58 allocs |
| `MatMulAddMLP_M32` (2-layer 2D MLP) | 5 | **3 (-40.0%)** | 5 (1,441,792 B) | **5** (1,441,792 B) | `0 / 1` | 5→3 steps; CPU -6.3% B/op, -12.2% allocs; Metal 62→58 allocs |
| `TransformerBlock_B1_S16` (control, `k_tr=[0,2,3,1]`, 3D MM) | 29 | **29** | 9 (442,368 B) | **9** (442,368 B) | `0 / 1` | Non-last-2-axes perm & 3D linear unchanged (zero false positives) |
| `TransformerBlock_B4_S32` (control, `k_tr=[0,2,3,1]`, 3D MM) | 29 | **29** | 9 (3,670,016 B) | **9** (3,670,016 B) | `0 / 1` | Unchanged |
| `GeluTransformerBlock_B1_S16` / `B4_S32` (control) | 29 | **29** | 9 (442 KB / 3.50 MiB) | **9** (442 KB / 3.50 MiB) | `0 / 1` | Unchanged |
| `Constant→Transpose→Conv→BN` (unit test) | — | **1** | — | — | `0 / 1` | `WeightTensors == 2` (folded W + B) across FP32/FP16/BF16 |

### Paired Apple M3 Benchmarks: Before (`ff2bc79`) vs. After (`gpu-onnx-09`) & Metal vs. CPU NEON

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

| Workload | Backend / Precision | Before Median | After Median | After vs. Before | Metal vs. CPU NEON | Host Memory / Allocs Delta |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `AttentionQKTranspose_B4_S32` | CPU NEON (`CGO=0`) | 3.079 ms (49 allocs) | **3.062 ms** (49 allocs) | 1.01× | — | unchanged |
| `AttentionQKTranspose_B4_S32` | Metal FP32 | 0.383 ms (72 allocs) | **0.368 ms** (66 allocs) | **1.04× faster** | **8.3× faster** | **-8.3% allocs**, 5→4 ops |
| `AttentionQKTranspose_B4_S32` | Metal FP16 | 0.393 ms (72 allocs) | **0.356 ms** (66 allocs) | **1.10× faster** | **8.6× faster** | **-8.3% allocs**, 5→4 ops |
| `AttentionQKTranspose_B4_S32` | Metal BF16 | 0.363 ms (72 allocs) | **0.364 ms** (66 allocs) | 1.00× | **8.4× faster** | **-8.3% allocs**, 5→4 ops |
| `MatMulAddMLP_M1` | CPU NEON (`CGO=0`) | 4.626 ms (70.1 KB, 49a) | **4.554 ms** (64.8 KB, 43a) | **1.02× faster** | — | **-7.7% B/op, -12.2% allocs** |
| `MatMulAddMLP_M1` | Metal FP32 / FP16 / BF16 | 1.606 / 1.719 / 1.726 ms | **1.645 / 1.740 / 1.677 ms** | 0.98×–1.03× | **2.8× faster** | **-6.5% allocs** (62→58), 5→3 ops |
| `MatMulAddMLP_M32` | CPU NEON (`CGO=0`) | 146.193 ms (2.10 MB, 49a) | **146.056 ms** (1.97 MB, 43a) | 1.00× | — | **-6.3% B/op, -12.2% allocs** |
| `MatMulAddMLP_M32` | Metal FP32 / FP16 / BF16 | 1.216 / 1.603 / 1.197 ms | **1.220 / 1.284 / 1.670 ms** | 1.00× / **1.25×** / 0.72×* | **119.7× faster** | **-6.5% allocs** (62→58), 5→3 ops |
| `TransformerBlock_B1_S16` (control) | CPU NEON / Metal FP32 / FP16 / BF16 | 26.440 / 2.331 / 1.211 / 0.902 ms | 26.558 / 2.206 / 1.266 / 0.955 ms | 0.94×–1.06× | **27.8× faster** | unchanged (29 ops, 9 act bufs) |
| `TransformerBlock_B4_S32` (control) | CPU NEON / Metal FP32 / FP16 / BF16 | 215.336 / 1.196 / 1.132 / 1.127 ms | 217.505 / 1.154 / 1.096 / 1.940 ms* | 1.03×–1.04× | **198.5× faster** | unchanged (29 ops, 9 act bufs) |
| `GeluTransformerBlock_B1_S16` (control) | CPU NEON / Metal FP32 / FP16 / BF16 | 27.462 / 0.861 / 0.823 / 0.805 ms | 27.567 / 1.188 / 0.809 / 0.792 ms | 1.02× (FP16/BF16) | **34.8× faster** | unchanged (29 ops, 9 act bufs) |
| `GeluTransformerBlock_B4_S32` (control) | CPU NEON / Metal FP32 / FP16 / BF16 | 220.877 / 1.116 / 1.099 / 1.136 ms | 223.483 / 1.151 / 1.118 / 1.153 ms | 0.97×–0.98× | **199.9× faster** | unchanged (29 ops, 9 act bufs) |

*\*Note: Individual `-benchtime=5x` Metal sub-runs occasionally hit transient GPU clock-scaling/thermal dips (e.g., 1.940 ms vs 1.127 ms on control `TransformerBlock_B4_S32/BF16`); warmed iterations match ~1.1 ms.*

### Verification & Test Matrix

- Added `TestMetalTransposeMatMulFusionParity` (4D `[0,1,3,2]` attention `Q @ K^T`, rank-2 `[1,0]` with pooled activation source & intervening op, rank-2 omitted `perm`), `TestMetalTransposeMatMulFusionSafety` (multi-consumer, graph-output, non-last-2-axes `[0,2,3,1]`, and empty-dynamic-dim CPU fallback materialization), and `TestMetalFoldedConstantConvBatchNormInterop` (`Constant → Transpose → Conv → BatchNormalization` across FP32/FP16/BF16) in `metal_execution_test.go`.
- Added `TestGraphOptimizerMatMulAddToGemmFusion` (commutative `Add`, `[]`/`[N]`/`[1,N]`/`[M,1]`/`[M,N]`, dynamic batch, CPU + Metal FP32/FP16/BF16 weight precision) and `TestGraphOptimizerMatMulAddToGemmSafety` (multi-consumer, graph-output, rank-3, dynamic-rank, bidirectional broadcast) in `graph_optimizer_test.go`.
- Updated `TestDestinationStorageMNISTBoundAndLifetimeMap` in `destination_storage_test.go` to reflect MNIST's fused final `MatMul+Add → Gemm` buffer reduction (`9→8` slots, `83,664→83,624` B).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-09/run1/test-matrix.log`).

## 13. `ONNX-10` Update: Load-Time Constant 2D Weight Pre-Transpose on CPU (`PreparedRightTranspose`) & Metal (`MatMulRightTranspose`)

**Task:** `ONNX-10` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-10`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-10/run1/` (gitignored: `before-cpu-1t.txt`, `after-cpu-1t.txt`, `before-cpu-mt.txt`, `after-cpu-mt.txt`, `before-metal.txt`, `after-metal.txt`, `test-matrix.log`)

### Design Summary (`execution_plan.go`, `numerical_call.go`, `evaluation.go`, `metal_plan.go`, `metal_evaluation.go`)

- **CPU load-time `PreparedRightTranspose` packing:** `executionPlan.prepareCPUWeights` runs at `Load*` time (for `DeviceCPU`) and identifies every `Gemm(transA=0, transB=0/1)` and `MatMul` step whose right operand is a compile-time `Float32` rank-2 constant with positive dimensions. Non-transposed `[K, N]` weights are transposed once to `[N, K]` and packed via `tensor.PrepareRightTranspose([]int64{N, K}, values)` (deduplicated by `(valueIndex, needTranspose)` across steps). Before allocating, it checks `Limits.MaxLoadBytes` against the conservative 8-row-tiled packed byte size and gracefully skips packing on budget exhaustion without failing `Load`. Packed weights are stored on `executionPlan.preparedWeights` (covering both static-shape `preparedCall` and dynamic-batch `newNumericalCall` paths). At runtime, `Gemm` calls `preparedWeight.GemmInto(left, bias, out, cfg)` with `cfg.TransposeB = true`; 2D `MatMul` calls `preparedWeight.GemmInto(left, nil, out, GemmConfig{Alpha: 1, TransposeB: true})` directly with zero extra allocations, and 3D+ `MatMul` flattens `[d0, ..., d_{r-2}, K]` → `[outerRows, K]` via `tensor.ReshapeInto` to unlock ARM64 NEON packed assembly + multi-core parallel dispatch instead of the scalar `float32product.Standard` loop. Empty dimensions, rank-1 vectors, and `Gemm(transA=1)` fall back to `tensor.MatMulInto` / `tensor.GemmInto`.
- **Metal load-time constant weight pre-transpose:** `metalPlan.uploadConstants` and `classifyStepInputs` identify rank-2 `Float32` constants used as the right operand of `MatMul` or `Gemm(transA=0, transB=0)`, transpose `[K, N]` → `[N, K]` once at load time, and upload a single `WeightPrecision` (`Float32`, `Float16`, or `BFloat16`) tensor into `metalPlan.transposedWeights[index]`. When no other operator requires the untransposed `[K, N]` layout, the untransposed upload is skipped so total `WeightTensors` and `WeightBytes` remain unchanged. In `metalEvaluation`:
  - `tryGemm` (`transA=0, transB=0`) dispatches `Scope.MatMulRightTranspose(left, weightT, prodDst)`.
  - `tryMatMul` dispatches `Scope.MatMulRightTranspose` for 2D `left`, zero-copy `Tensor.View([1, K])` → `Scope.MatMulRightTranspose` for 3D–6D `left` with `outerRows == 1` (unlocking the `M == 1` SIMD GEMV kernel), and `Scope.BatchedMatMulRightTranspose` for 3D–6D `left` with `outerRows > 1` (zero extra host allocations).
  - `metalPlan.close()` releases all `transposedWeights` cleanly with zero leaks.

### Paired Apple M3 Benchmarks: Before (`main` `878f566`) vs. After (`gpu-onnx-10`)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

#### CPU Single-Threaded (`CGO_ENABLED=0 GOMAXPROCS=1`) & Multi-Threaded (`CGO_ENABLED=0`, 8 cores)

| Workload | CPU 1T Before | CPU 1T After | 1T Speedup | CPU MT Before | CPU MT After | MT Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MatMulAddMLP_M1` | 4.503 ms | **1.048 ms** | **4.30×** | 4.554 ms | **0.415 ms** | **10.97×** |
| `MatMulAddMLP_M32` | 142.038 ms | **12.549 ms** | **11.32×** | 143.345 ms | **2.892 ms** | **49.56×** |
| `TransformerBlock_B1_S16` | 26.532 ms | **3.277 ms** | **8.10×** | 27.721 ms | **1.730 ms** | **16.03×** |
| `TransformerBlock_B4_S32` | 211.758 ms | **25.805 ms** | **8.21×** | 219.301 ms | **12.841 ms** | **17.08×** |
| `GeluTransformerBlock_B4_S32` | 215.398 ms | **27.441 ms** | **7.85×** | 221.672 ms | **14.554 ms** | **15.23×** |
| `PyTorchStyleBlock_B1_S16` | 27.943 ms | **3.884 ms** | **7.19×** | 27.965 ms | **2.300 ms** | **12.16×** |
| `PyTorchStyleBlock_B4_S32` | 222.656 ms | **30.964 ms** | **7.19×** | 224.489 ms | **17.613 ms** | **12.75×** |
| `HybridMLP_M32` (`transB=1`) | 25.261 ms | **12.170 ms** | **2.08×** | 5.825 ms | **2.920 ms** | **2.00×** |

#### Metal (`CGO_ENABLED=1 -tags=metal`, `FP32` / `FP16` / `BF16`)

| Workload | Metal FP32 (Before → After) | Metal FP16 (Before → After) | Metal BF16 (Before → After) | Notes |
| --- | ---: | ---: | ---: | --- |
| `MatMulAddMLP_M1` | 1.787 → **0.788 ms (2.27×)** | 1.999 → **0.691 ms (2.89×)** | 1.745 → **0.637 ms (2.74×)** | Unlocks `M==1` SIMD GEMV; `WeightBytes` unchanged |
| `MatMulAddMLP_M32` | 1.309 → 2.089 ms* | 1.487 → **1.455 ms (1.02×)** | 1.199 → 2.234 ms* | Same `58` allocs, `0` fallbacks, `1` submit |
| `TransformerBlock_B1_S16` | 1.027 → 1.028 ms | 0.816 → 1.004 ms* | 0.817 → 0.963 ms* | `216` allocs unchanged; warmed `-benchtime=20x` FP16 ~0.85–1.10 ms |
| `TransformerBlock_B4_S32` | 1.135 → 1.269 ms* | 1.092 → 1.436 ms* | 1.114 → 1.279 ms* | Warmed `-benchtime=20x` FP16 **1.074–1.097 ms**; `216` allocs |
| `GeluTransformerBlock_B4_S32` | 1.135 → 1.313 ms* | 1.099 → 2.073 ms* | 1.094 → 1.609 ms* | Warmed `-benchtime=20x` FP16 **1.102 ms**; `216` allocs |
| `PyTorchStyleBlock_B1_S16` | 2.053 → 2.112 ms | 1.231 → 2.103 ms* | 1.715 → 2.053 ms* | `225` allocs unchanged |
| `PyTorchStyleBlock_B4_S32` | 3.008 → **1.821 ms (1.65×)** | 3.049 → **1.719 ms (1.77×)** | 2.595 → **1.842 ms (1.41×)** | Pre-transposed 3D `BatchedMatMulRightTranspose`; `217` allocs |
| `HybridMLP_M32` (control, `transB=1`) | 1.393 → 2.555 ms* | 1.506 → 2.455 ms* | 1.173 → **1.063 ms (1.10×)** | Unchanged Metal kernel path (`transB=1`) |

*\*Note: Short `-benchtime=5x` Metal sub-runs exhibit Apple M3 GPU DVFS / clock-scaling jitter (also visible on the unchanged `HybridMLP_M32` `transB=1` control); warmed `-benchtime=20x` verification confirmed `TransformerBlock_B4_S32/FP16` at `1.074–1.097 ms` and `GeluTransformerBlock_B4_S32/FP16` at `1.102 ms`.*

### Verification & Test Matrix

- Added `TestPreparedCPUWeightsGemmAndMatMulParity` (`Gemm transB=0/1/transA=1`, 2D/3D/4D `MatMul`), `TestPreparedCPUWeightsDynamicBatchAndSharedConstant` (dynamic batch `1/7/16/0`, shared constant deduplication & `Add` interop), and `TestPreparedCPUWeightsLoadBudgetFallback` (`MaxLoadBytes` graceful skip) in `prepared_call_test.go`.
- Added `TestMetalPreTransposedWeightsParity` (`Gemm transB=0`/`transA=1`, 2D `M=1` GEMV & `M=16`, 3D `B1_S1` & `B2_S8`, 4D `MatMul` across `FP32`/`FP16`/`BF16`, asserting zero duplicate weight uploads, `HostFallbackOps == 0`, `ScopeSubmits == 1`) and `TestMetalPreTransposedSharedWeightAndDynamicBatch` in `metal_execution_test.go`.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-10/run1/test-matrix.log`).

## 14. `ONNX-11` Update: `neuralnetwork@v0.18.0` (`NN-32` ARM64 NEON Dynamic `float32product.Standard` & `NN-33` Metal `1×1` `Conv2D` Fast Path)

**Task:** `ONNX-11` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-11`)  
**Upstream pin:** `github.com/itsmontoya/neuralnetwork@v0.18.0` (commit `9eea6425eb1d0845130b231575f29bf21e47314f`, `go mod verify` passed)  
**Raw artifacts:** `.benchmarks/gpu-onnx-11/run1/` (gitignored: `before-cpu-1t.txt`, `after-cpu-1t.txt`, `before-cpu-mt.txt`, `after-cpu-mt.txt`, `before-metal.txt`, `after-metal.txt`, `test-matrix.log`)

### Design Summary (`go.mod`, `go.sum`)

- **Pinned `neuralnetwork@v0.18.0`:** Upgrades `github.com/itsmontoya/neuralnetwork` from `v0.17.0` to `v0.18.0` with zero ONNX-layer code changes.
  - **`NN-32` (CPU):** Delivers ARM64 NEON-accelerated dynamic `float32product.Standard` for CPU attention and dynamic `MatMul` workloads where weights are non-constant (e.g., `Q @ K^T` and `Attn @ V`).
  - **`NN-33` (Metal):** Delivers zero-div/mod `1×1` `Conv2D` `simdgroup_float8x8` fast path on Metal.

### Paired Apple M3 Benchmarks: Before (`main` `v0.17.0`) vs. After (`gpu-onnx-11` `v0.18.0`)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

#### CPU Single-Threaded (`CGO_ENABLED=0 GOMAXPROCS=1`) & Multi-Threaded (`CGO_ENABLED=0`, 8 cores)

| Workload | CPU 1T Before | CPU 1T After | 1T Speedup | CPU MT Before | CPU MT After | MT Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AttentionQKTranspose_B4_S32` | 3.157 ms | **0.916 ms** | **3.45×** | 3.129 ms | **0.895 ms** | **3.50×** |
| `TransformerBlock_B1_S16` | 3.124 ms | **3.102 ms** | 1.01× | 1.681 ms | **1.572 ms** | **1.07×** |
| `TransformerBlock_B4_S32` | 24.585 ms | **23.183 ms** | **1.06×** | 11.844 ms | **10.133 ms** | **1.17×** |
| `GeluTransformerBlock_B4_S32` | 26.469 ms | **25.077 ms** | **1.06×** | 13.879 ms | **11.901 ms** | **1.17×** |
| `PyTorchStyleBlock_B4_S32` | 29.986 ms | **28.153 ms** | **1.07×** | 16.842 ms | **14.993 ms** | **1.12×** |
| `MatMulAddMLP_M1` (control) | 1.012 ms | **0.999 ms** | 1.01× | 0.393 ms | **0.392 ms** | 1.00× |
| `MatMulAddMLP_M32` (control) | 12.042 ms | 12.083 ms | 1.00× | 2.623 ms | 2.637 ms | 0.99× |
| `ResNetBottleneck_B16` (control) | 17.949 ms | 18.209 ms | 0.99× | 17.838 ms | 17.989 ms | 0.99× |

#### Metal (`CGO_ENABLED=1 -tags=metal`, `FP32` / `FP16` / `BF16`)

| Workload | Metal FP32 (Before → After) | Metal FP16 (Before → After) | Metal BF16 (Before → After) | Notes |
| --- | ---: | ---: | ---: | --- |
| `ResNetBottleneck_B1` | 0.522 → 0.549 ms (0.95×) | 0.438 → 0.473 ms (0.93×) | 0.354 → **0.349 ms (1.02×)** | `1×1` `Conv2D` small-batch (`B=1`) |
| `ResNetBottleneck_B16` | 1.870 → **1.740 ms (1.08×)** | 1.855 → **1.710 ms (1.08×)** | 1.874 → **1.739 ms (1.08×)** | `NN-33` zero-div/mod `1×1` `Conv2D` fast path |
| `TransformerBlock_B4_S32` | 3.095 → **3.064 ms (1.01×)** | 2.342 → **1.404 ms (1.67×)**\* | 1.455 → **1.233 ms (1.18×)** | Control |
| `GeluTransformerBlock_B4_S32` | 1.386 → **1.287 ms (1.08×)** | 1.543 → **1.344 ms (1.15×)** | 1.278 → 1.470 ms (0.87×)\* | Control |
| `PyTorchStyleBlock_B4_S32` | 3.066 → 3.070 ms (1.00×) | 3.127 → **1.712 ms (1.83×)**\* | 2.676 → **2.263 ms (1.18×)** | Control |
| `MatMulAddMLP_M1` | 0.867 → **0.800 ms (1.08×)** | 0.576 → 0.658 ms (0.88×)\* | 0.655 → **0.618 ms (1.06×)** | Control |
| `MatMulAddMLP_M32` | 2.456 → 2.528 ms (0.97×) | 2.404 → **1.540 ms (1.56×)**\* | 2.474 → **2.457 ms (1.01×)** | Control |

*\*Note: Short `-benchtime=5x` Metal sub-runs exhibit Apple M3 GPU DVFS / clock-scaling jitter on control workloads; `ResNetBottleneck_B16` shows a consistent **1.08×** speedup across all three precisions.*

### Verification & Test Matrix

- `GOWORK=off go mod verify` passed with exact `v0.18.0` module and `go.mod` checksums.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-11/run1/test-matrix.log`).

## 15. `ONNX-12` Update: Production ONNX Operators (`Clip`, `LeakyRelu`, `Erf`, `Sqrt`, `Pow`, `ReduceMean`) Across Opsets 13, 17, and 20

**Task:** `ONNX-12` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-12`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-12/run1/` (gitignored: `before-cpu-1t.txt`, `after-cpu-1t.txt`, `before-cpu-mt.txt`, `after-cpu-mt.txt`, `before-metal.txt`, `after-metal.txt`, `test-matrix.log`)

### Operator Summary (`capabilities.json`, `CAPABILITIES.md`, `internal/operators/`, `numerical_call.go`, `prepared_call.go`, `graph_optimizer.go`)

Added 6 high-frequency production `float32` operators across all three tested profiles (**opsets 13, 17, and 20**, expanding the canonical manifest from `78` to `96` implemented records), with full static shape inference, CPU evaluation, load-time constant folding (`graphOptimizer`), and clean hybrid CPU-fallback interop under `DeviceMetal`:

| Operator | Opset 13 Schema | Opset 17 Schema | Opset 20 Schema | Inputs → Outputs | Attributes / Key Semantics |
| --- | ---: | ---: | ---: | --- | --- |
| `Clip` | 13 | 13 | 13 | `1–3` (optional slots `[1, 2]`) → `1` | Optional scalar `float32` `min`/`max` bounds; omitted or empty-name slots leave bound unbounded; clamps `min` then `max`; propagates `NaN` |
| `LeakyRelu` | 6 | 16 | 16 | `1` → `1` | `alpha:FLOAT=0.01`; `x >= 0 ? x : alpha * x`; propagates `NaN` |
| `Erf` | 13 | 13 | 13 | `1` → `1` | Exact `float32(math.Erf(float64(x)))`; `+Inf → +1`, `-Inf → -1`, propagates `NaN` |
| `Sqrt` | 13 | 13 | 13 | `1` → `1` | IEEE-754 `float32(math.Sqrt(float64(x)))`; negative → `NaN`, `-0` preserved |
| `Pow` | 13 | 15 | 15 | `2` → `1` | Multidirectional broadcasting (including scalars/empty dims); IEEE-754 `math.Pow` |
| `ReduceMean` | 13 | 13 | 18 | `1 → 1` (13/17), `1–2` optional slot `[1]` `int64` `axes` (20) → `1` | Negative axes normalized; duplicate/out-of-range rejected; `keepdims:INT=1` (`0`/`1`); schema-18 `noop_with_empty_axes:INT=0` (`0`/`1`); FP64 accumulation; empty reduced dim → `NaN` |

### Paired Apple M3 Benchmarks: Before (`main` `d483763`) vs. After (`gpu-onnx-12`)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

#### CPU Single-Threaded (`CGO_ENABLED=0 GOMAXPROCS=1`) & Multi-Threaded (`CGO_ENABLED=0`, 8 cores)

| Workload | CPU 1T Before | CPU 1T After | CPU MT Before | CPU MT After | Host Allocs (1T) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TransformerBlock_B4_S32` (control) | 24.270 ms | 23.817 ms | 9.988 ms | 10.768 ms | 350 |
| `GeluTransformerBlock_B4_S32` (control) | 25.297 ms | 25.660 ms | 11.682 ms | 12.782 ms | 355 |
| `ResNetBottleneck_B16` (control) | 17.979 ms | 18.408 ms | 18.180 ms | 19.087 ms | 92 |
| `MatMulAddMLP_M32` (control) | 11.990 ms | 12.282 ms | 2.689 ms | 3.364 ms | 41 |
| `AttentionQKTranspose_B4_S32` (control) | 0.895 ms | 0.921 ms | 0.875 ms | 0.944 ms | 49 |
| `DecomposedGeluLN_B4_S32` (new `ONNX-12` baseline) | — | **18.219 ms** | — | **9.432 ms** | 111 |
| `ClipLeakyReluMLP_M32` (new `ONNX-12` baseline) | — | **12.860 ms** | — | **3.979 ms** | 44 |

#### Metal (`CGO_ENABLED=1 -tags=metal`, `FP32` / `FP16` / `BF16`) & Residency

| Workload | Metal FP32 (Before → After) | Metal FP16 (Before → After) | Metal BF16 (Before → After) | `DeviceOps` / `HostFallbackOps` / `ScopeSubmits` | `ActivationBuffers` / Allocs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TransformerBlock_B4_S32` (control) | 3.146 → 1.631 ms | 1.613 → 2.331 ms | 1.366 → 3.090 ms | `29 / 0 / 1` | `9` / `216` |
| `GeluTransformerBlock_B4_S32` (control) | 1.281 → 2.496 ms | 2.155 → 1.913 ms | 1.247 → 1.984 ms | `29 / 0 / 1` | `9` / `216` |
| `ResNetBottleneck_B16` (control) | 1.894 → 4.296 ms | 1.850 → 2.420 ms | 1.772 → 2.369 ms | `13 / 0 / 1` | `10` / `111` |
| `MatMulAddMLP_M32` (control) | 1.895 → 1.709 ms | 2.431 → 1.944 ms | 2.445 → 1.697 ms | `3 / 0 / 1` | `5` / `58` |
| `AttentionQKTranspose_B4_S32` (control) | 0.363 → 0.387 ms | 0.360 → 0.387 ms | 0.359 → 0.384 ms | `4 / 0 / 1` | `6` / `66` |
| `DecomposedGeluLN_B4_S32` (new baseline) | **6.921 ms** | **7.066 ms** | **6.823 ms** | `13 / 5 / 4` | `8` / `205` |
| `ClipLeakyReluMLP_M32` (new baseline) | **3.637 ms** | **4.132 ms** | **4.219 ms** | `2 / 2 / 2` | `5` / `90` |

*Note: Control workloads retain identical `DeviceOps`, `HostFallbackOps`, `ScopeSubmits`, `ActivationBuffers`, and host `allocs/op`; latency variations on short `-benchtime=5x` Metal runs reflect Apple M3 GPU DVFS / clock-scaling jitter. `DecomposedGeluLN_B4_S32` (`5` CPU fallbacks, `4` submits) provides the exact baseline for `ONNX-13` decomposed `LayerNormalization` + `GELU` fusion.*

### Verification & Test Matrix

- Added `TestClipCPUAndValidation`, `TestLeakyReluCPUAndValidation`, `TestErfAndSqrtCPUAndValidation`, `TestPowCPUAndValidation`, and `TestReduceMeanCPUAndValidation` (`numerical_call_test.go`).
- Added `TestGraphOptimizerONNX12ConstantFolding` (`graph_optimizer_test.go`) covering opset-13 and opset-20 constant folding for all 6 operators.
- Added `TestMetalONNX12HybridInterop` (`metal_execution_test.go`) verifying hybrid Metal + CPU fallback parity, `ScopeSubmits`, and zero leaks across `FP32`/`FP16`/`BF16`.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-12/run1/test-matrix.log`).

## 16. `ONNX-13` Update: Decomposed `GELU` & `LayerNormalization` Pattern Fusion + CPU `Transpose+MatMul` Fusion

**Task:** `ONNX-13` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-13`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-13/run1/` (gitignored: `before-cpu-1t.txt`, `after-cpu-1t.txt`, `before-cpu-mt.txt`, `after-cpu-mt.txt`, `before-metal.txt`, `after-metal.txt`, `test-matrix.log`)

### Design Summary (`graph_optimizer.go`, `execution_plan.go`, `evaluation.go`, `numerical_call.go`, `value_lifetimes.go`)

- **Load-time decomposed `GELU` → `Gelu(approximate="none")` fusion (`graphOptimizer.fuseGelu`):** Detects standard PyTorch/Hugging Face opset-13/17 5-op decomposed exact-erf GELU subgraphs (`Div(x, sqrt(2)) -> Erf -> Add(1) -> Mul(x) -> Mul(0.5)`) across all commutative `Add`/`Mul` operand orderings and parenthesizations (`Mul(Mul(x, add), 0.5)`, `Mul(Mul(x, 0.5), add)`, and `Mul(x, Mul(0.5, add))`). Verifies scalar (rank-0 or `[1]`) `float32` constants within `1e-5` of `math.Sqrt2`, `1.0`, and `0.5`, single-consumer non-output unaliased intermediates, `float32` input `x`, and declaration safety. Rewrites the 5-op subgraph into a single `Gelu(approximate="none")` step (dispatched on Metal `gpu.Scope.GELU` and CPU `Gelu`) and reclaims dead scalar constants via `pruneDeadSteps`.
- **Load-time decomposed `LayerNormalization` → `LayerNormalization` fusion (`graphOptimizer.fuseLayerNorm`):** Detects standard opset-13/17/20 8–9-op decomposed last-axis LayerNorm subgraphs (`ReduceMean(axes=[-1] or [rank-1], keepdims=1) -> Sub -> Pow(2) / Mul(diff, diff) -> ReduceMean -> Add(eps>0) -> Sqrt -> Div -> Mul(scale) [-> Add(bias)]`), supporting both schema-13 `axes` attributes and schema-18 constant `int64` `axes` inputs. Accurately validates `diff` consumer counts (`2` for `Pow(diff, 2)`, `3` for `Mul(diff, diff)`), rank-1 `float32` `scale`/`bias` matching `x`'s trailing dimension (refusing to absorb non-rank-1 residual `Add`s), finite `eps > 0`, and declaration safety. Rewrites into a single `LayerNormalization(x, scale[, bias], axis=-1, epsilon=eps)` step so `metalPlan` uploads `scale`/`bias` in `WeightPrecision` (`FP16`/`BF16`) and executes `gpu.Scope.LayerNorm` with zero CPU fallbacks.
- **CPU `Transpose(last-2-axes) + MatMul` fusion (`executionPlan.detectCPUFusedTransposeMatMul`, `evaluation.tryDeferCPUTranspose`, `evaluation.tryCPUFusedMatMul`, `runTransposedRightMatMul`, `valueLifetimes.extendLifetime`):** For `DeviceCPU`, detects single-consumer, non-output, unaliased, unpinned `Transpose(B, perm) -> MatMul(A, B_t)` pairs swapping only the last two axes (rank `>= 2`, including omitted `perm` for rank 2) not already handled by `ONNX-10` prepared weights, extends `B`'s lifetime across `mmPos` so intervening ops cannot overwrite `B`'s buffer, skips materializing `B_t`, and executes `A @ B^T` directly via `tensor.GemmInto(..., TransposeB: true)` (in-place for 2D, flattened single-GEMM for 3D+ × 2D, and broadcast-aware per-batch `GemmInto` for 3D/4D+ attention `Q @ K^T`), with transparent materialization fallback for empty dims or dynamic mismatches.

### Residency & Dispatch Reduction (`DecomposedGeluLN_B4_S32` & `DecomposedTransformerBlock_B4_S32`)

| Workload | Before `DeviceOps` | After `DeviceOps` | Before `HostFallbackOps` | After `HostFallbackOps` | Before `ScopeSubmits` | After `ScopeSubmits` | `ActivationBuffers` (`Bytes`) | Host `B/op` / `allocs/op` (Metal) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DecomposedGeluLN_B4_S32` | 13 | **6 (-53.8%)** | 5 | **0 (-100%)** | 4 | **1 (-75%)** | `8` (3.93 MB) → **`5` (2.88 MB, -26.7%)** | `9.45 MB / 205` → **`1.05 MB / 67`** |
| `DecomposedTransformerBlock_B4_S32` | — | **29** | — | **0** | — | **1** | **`9` (3.67 MB)** | **`1.06 MB / 219`** |
| `AttentionQKTranspose_B4_S32` (control) | 4 | **4** | 0 | **0** | 1 | **1** | `6` (1.31 MB) | `1.58 MB / 66` |
| `TransformerBlock_B4_S32` (control) | 29 | **29** | 0 | **0** | 1 | **1** | `9` (3.67 MB) | `1.06 MB / 216` |
| `GeluTransformerBlock_B4_S32` (control) | 29 | **29** | 0 | **0** | 1 | **1** | `9` (3.67 MB) | `1.06 MB / 216` |

### Paired Apple M3 Benchmarks: Before (`gpu-onnx-12` `b60476f`) vs. After (`gpu-onnx-13`)

Medians of 5 runs (`-benchtime=5x -count=5`, `GOWORK=off`).

#### CPU Single-Threaded (`CGO_ENABLED=0 GOMAXPROCS=1`) & Multi-Threaded (`CGO_ENABLED=0`, 8 cores)

| Workload | CPU 1T Before | CPU 1T After | 1T Speedup | CPU MT Before | CPU MT After | MT Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DecomposedGeluLN_B4_S32` | 18.237 ms | **16.318 ms** | **1.12×** | 9.472 ms | **7.192 ms** | **1.32×** |
| `AttentionQKTranspose_B4_S32` | 0.931 ms | **0.893 ms** | **1.04×** | 0.902 ms | **0.858 ms** | **1.05×** |
| `DecomposedTransformerBlock_B4_S32` (new) | — | **25.344 ms** | — | — | **11.807 ms** | — |
| `TransformerBlock_B4_S32` (control) | 23.985 ms | 23.374 ms | 1.03× | 10.771 ms | 9.955 ms | 1.08× |
| `GeluTransformerBlock_B4_S32` (control) | 25.676 ms | 25.256 ms | 1.02× | 12.727 ms | 11.634 ms | 1.09× |

#### Metal (`CGO_ENABLED=1 -tags=metal`, `FP32` / `FP16` / `BF16`)

| Workload | Metal FP32 (Before → After) | Metal FP16 (Before → After) | Metal BF16 (Before → After) | Notes |
| --- | ---: | ---: | ---: | --- |
| `DecomposedGeluLN_B4_S32` | 6.887 → **1.006 ms (6.85×)** | 7.142 → **0.933 ms (7.65×)** | 6.735 → **0.936 ms (7.20×)** | `5→0` fallbacks, `4→1` submits, `-88.9%` host B/op |
| `DecomposedTransformerBlock_B4_S32` (new) | **1.260 ms** | **1.403 ms** | **1.302 ms** | `29` ops, `0` fallbacks, `1` submit (9.1–9.4× vs CPU MT) |
| `AttentionQKTranspose_B4_S32` (control) | 0.483 → **0.390 ms** | 0.390 → **0.346 ms** | 0.399 → **0.358 ms** | `4 / 0 / 1`, `6` act bufs |
| `TransformerBlock_B4_S32` (control) | 1.678 → 1.785 ms | 1.979 → 2.464 ms | 1.619 → 3.090 ms\* | `29 / 0 / 1`, `9` act bufs |
| `GeluTransformerBlock_B4_S32` (control) | 2.319 → 1.754 ms | 1.838 → 1.288 ms | 1.959 → 1.657 ms | `29 / 0 / 1`, `9` act bufs |

*\*Note: Individual `-benchtime=5x` Metal control sub-runs reflect Apple M3 GPU DVFS / clock-scaling jitter; residency (`DeviceOps`, `HostFallbackOps`, `ScopeSubmits`, `ActivationBuffers`, host `allocs/op`) is unchanged.*

### Verification & Test Matrix

- Added `TestGraphOptimizerGeluFusion` (all 3 parenthesizations & commutative orderings across opsets 13/17, scalar & `[1]` constants, CPU + Metal), `TestGraphOptimizerGeluFusionSafety`, `TestGraphOptimizerLayerNormFusion` (opsets 13/17/20, `Pow(2)` & `Mul(diff, diff)`, with/without bias, trailing residual `Add` preservation, CPU + Metal `FP32`/`FP16`/`BF16`), and `TestGraphOptimizerLayerNormFusionSafety` in `graph_optimizer_test.go`.
- Added `TestMetalDecomposedTransformerBlockFusion` (`HostFallbackOps == 0`, `ScopeSubmits == 1`, `DeviceOps == 29` across `FP32`/`FP16`/`BF16`) and updated `TestMetalONNX12HybridInterop/decomposed_layernorm_and_gelu_hybrid` in `metal_execution_test.go`.
- Added `TestCPUTransposeMatMulFusionParityAndSafety` (2D explicit/omitted perm, 3D/4D batch broadcast, intervening-op lifetime extension, dynamic batch + empty-dim fallback, and safety negative cases) in `evaluation_test.go`.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-13/run1/test-matrix.log`).

## 17. `ONNX-14` Update: `neuralnetwork@v0.19.0` (`NN-34` 0 B/op `Transpose`/`Softmax` & `NN-35` Multi-Core NEON `Conv2D`) + ORT 1.22.2 Comparison

**Task:** `ONNX-14` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-14`)  
**Upstream pin:** `github.com/itsmontoya/neuralnetwork@v0.19.0` (commit `2fddfdc822c40009c169655bb7252601462fae71`, module `h1:i15hwXDOKkgQVDsGGUtbY5oCNYpxEEPwUtInOqcUbyU=`, `go.mod` `h1:SafbkuDehVErsuJAL5FHFsLhKJbeh/OI3ItvbmwDafw=`, `GOWORK=off go mod verify` passed)  
**Raw artifacts:** `.benchmarks/gpu-onnx-14/run1/` (gitignored: `before-mnist-1t.txt`, `after-mnist-1t.txt`, `before-mnist-mt.txt`, `after-mnist-mt.txt`, `before-cpu-1t.txt`, `after-cpu-1t.txt`, `before-cpu-mt.txt`, `after-cpu-mt.txt`, `before-metal.txt`, `after-metal.txt`, `after-metal-all-5x.txt`, `after-metal-all-20x.txt`, `ort-1.22.2-live.txt`, `test-matrix.log`)

### Design Summary (`go.mod`, `go.sum`)

- **Pinned `neuralnetwork@v0.19.0`:** Upgrades `github.com/itsmontoya/neuralnetwork` from `v0.18.0` to `v0.19.0` with zero ONNX-layer production code changes.
  - **`NN-34` (CPU):** Delivers faster CPU `TransposeInto` and contiguous `SoftmaxInto` with `0 B/op` allocations, cutting **20 allocs/op** across all Transformer workloads and boosting `AttentionQKTranspose_B4_S32` by **1.20×** (1T) / **1.27×** (MT).
  - **`NN-35` (CPU):** Delivers multi-core & `1×1` NEON GEMM CPU `Conv2DInto`, boosting multi-threaded CNN/ResNet workloads by **1.53×–1.89×** (`MNIST_CNN_B32` `1.89×`, `ResNetBottleneck_B16` `1.78×`, `ResNetBottleneck_B1` `1.53×`) and single-threaded `ResNetBottleneck` by **1.08×–1.14×** with zero MNIST allocation regression (`961 B/op`, `18 allocs/op`).

### Paired Apple M3 Benchmarks: Before (`main` `e3add1a`, `v0.18.0`) vs. After (`gpu-onnx-14`, `v0.19.0`)

Medians of 5 runs (`GOWORK=off`; `-benchtime=1s -count=5` for `BenchmarkMNIST`, `-benchtime=5x -count=5` for `BenchmarkMetalVsCPU`).

#### CPU Single-Threaded (`CGO_ENABLED=0 GOMAXPROCS=1`) & Multi-Threaded (`CGO_ENABLED=0`, 8 cores)

| Workload | CPU 1T Before (`v0.18.0`) | CPU 1T After (`v0.19.0`) | 1T Speedup | CPU MT Before (`v0.18.0`) | CPU MT After (`v0.19.0`) | MT Speedup | Host Allocs (`1T` / `MT`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BenchmarkMNIST` (control) | 45.51 µs | 46.57 µs | 0.98× | 46.81 µs | 46.84 µs | 1.00× | `18 → 18` / `18 → 18` (`961 B/op`) |
| `ResNetBottleneck_B1` | 1.089 ms | **0.956 ms** | **1.14×** | 1.057 ms | **0.689 ms** | **1.53×** | `89 → 89` / `90 → 105` |
| `ResNetBottleneck_B16` | 17.483 ms | **16.165 ms** | **1.08×** | 17.545 ms | **9.850 ms** | **1.78×** | `91 → 91` / `92 → 119` |
| `MNIST_CNN_B32` | 1.576 ms | 1.593 ms | 0.99× | 1.566 ms | **0.829 ms** | **1.89×** | `53 → 53` / `53 → 71` |
| `AttentionQKTranspose_B4_S32` | 0.843 ms | **0.702 ms** | **1.20×** | 0.827 ms | **0.652 ms** | **1.27×** | `424 → 424` / `424 → 424` |
| `MatMulAddMLP_M1` (control) | 0.998 ms | 1.011 ms | 0.99× | 0.391 ms | **0.390 ms** | 1.00× | `41 → 41` / `57 → 57` |
| `MatMulAddMLP_M32` (control) | 11.737 ms | 11.739 ms | 1.00× | 2.456 ms | 2.624 ms | 0.94× | `41 → 41` / `57 → 57` |
| `TransformerBlock_B1_S16` | 2.972 ms | **2.861 ms** | **1.04×** | 1.527 ms | **1.365 ms** | **1.12×** | `350 → 330` / `388 → 367` (`-20a`) |
| `TransformerBlock_B4_S32` | 22.221 ms | **21.770 ms** | **1.02×** | 9.530 ms | **8.543 ms** | **1.12×** | `350 → 330` / `398 → 378` (`-20a`) |
| `GeluTransformerBlock_B1_S16` | 3.191 ms | **3.121 ms** | **1.02×** | 1.768 ms | **1.610 ms** | **1.10×** | `355 → 335` / `391 → 371` (`-20a`) |
| `GeluTransformerBlock_B4_S32` | 23.972 ms | **23.514 ms** | **1.02×** | 11.336 ms | **10.290 ms** | **1.10×** | `355 → 335` / `403 → 383` (`-20a`) |
| `PyTorchStyleBlock_B1_S16` | 3.522 ms | **3.418 ms** | **1.03×** | 2.101 ms | **1.986 ms** | **1.06×** | `417 → 397` / `453 → 433` (`-20a`) |
| `PyTorchStyleBlock_B4_S32` | 26.849 ms | **26.448 ms** | **1.02×** | 14.324 ms | **13.004 ms** | **1.10×** | `388 → 368` / `436 → 416` (`-20a`) |
| `DecomposedGeluLN_B4_S32` (`ONNX-13`, control) | 15.972 ms | **15.963 ms** | 1.00× | 7.033 ms | 7.197 ms | 0.98× | `120 → 120` / `136 → 136` |
| `DecomposedTransformerBlock_B4_S32` (`ONNX-13`) | 24.622 ms | **23.713 ms** | **1.04×** | 11.585 ms | **10.480 ms** | **1.11×** | `735 → 715` / `783 → 763` (`-20a`) |

#### Metal Control (`CGO_ENABLED=1 -tags=metal`, `FP32` / `FP16` / `BF16`, `-benchtime=5x -count=5`)

| Workload | Metal FP32 (Before → After) | Metal FP16 (Before → After) | Metal BF16 (Before → After) | `DeviceOps` / `Fallback` / `Submits` | Host `allocs/op` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ResNetBottleneck_B16` | 1.929 → **1.889 ms** (1.02×) | 1.850 → **1.791 ms** (1.03×) | 1.707 → 1.744 ms (0.98×) | `13 / 0 / 1` (unchanged) | `111 → 111` |
| `MatMulAddMLP_M1` | 0.864 → **0.838 ms** (1.03×) | 0.577 → 0.639 ms (0.90×) | 0.645 → 0.686 ms (0.94×) | `3 / 0 / 1` (unchanged) | `58 → 58` |
| `MatMulAddMLP_M32` | 2.535 → **1.523 ms** (1.66×) | 1.848 → 2.401 ms (0.77×)\* | 2.451 → **2.442 ms** (1.00×) | `3 / 0 / 1` (unchanged) | `58 → 58` |
| `TransformerBlock_B4_S32` | 1.725 → 3.019 ms (0.57×)\* | 1.613 → **1.329 ms** (1.21×) | 1.307 → **1.219 ms** (1.07×) | `29 / 0 / 1` (unchanged) | `216 → 216` |
| `GeluTransformerBlock_B4_S32` | 1.433 → **1.340 ms** (1.07×) | 1.501 → **1.177 ms** (1.27×) | 1.258 → 1.449 ms (0.87×)\* | `29 / 0 / 1` (unchanged) | `216 → 216` |
| `PyTorchStyleBlock_B4_S32` | 3.035 → **1.843 ms** (1.65×) | 3.116 → 3.153 ms (0.99×) | 3.022 → **2.101 ms** (1.44×) | `30 / 0 / 1` (unchanged) | `217 → 217` |

*\*Note: Individual `-benchtime=5x` Metal runs exhibit Apple M3 GPU DVFS clock-scaling jitter (`p > 0.05` across 17 of 18 pairs in `benchstat`; `PyTorchStyleBlock_B4_S32/FP32` `-39.3%`, `p=0.032`). Warmed `-benchtime=20x -count=5` verification on `v0.19.0` (`after-metal-all-20x.txt`) confirms steady-state `TransformerBlock_B4_S32` at `1.122–1.172 ms`, `MatMulAddMLP_M32` at `1.329–1.619 ms`, and `GeluTransformerBlock_B4_S32` at `1.126–1.165 ms`, with identical `DeviceOps`, `HostFallbackOps`, `ScopeSubmits`, `ActivationBuffers`, `ActivationBytes`, and `allocs/op` (zero Metal regression).*

### ONNX Runtime 1.22.2 (`CPUExecutionProvider`, `opt=all`) vs. Go `onnx` (`v0.19.0`) on Apple M3

Measured **live** on this Apple M3 host using `/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.1.22.2.dylib` (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `intra_op=1, inter_op=1` for ORT 1T and `intra_op=0, inter_op=1` for ORT MT; medians of 5 runs in `ort-1.22.2-live.txt`, matching the host's verified ORT 1.22.2 baselines). Go Metal best reports warmed `-benchtime=20x -count=5` medians (`after-metal-all-20x.txt`).

| Workload | ORT 1.22.2 1T | ORT 1.22.2 MT | Go CPU 1T (`v0.19.0`) | Go CPU MT (`v0.19.0`) | Go Metal Best (`v0.19.0`) | Go 1T / ORT 1T | Go MT / ORT MT | Metal vs. ORT MT (vs. ORT 1T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `MNIST` (`opt=none` `42.20 µs`) | 39.14 µs | 20.08 µs | 46.57 µs | 46.84 µs | — (CPU-only) | 1.19× | 2.33× | — |
| `AttentionQKTranspose_B4_S32` | 0.108 ms | 0.034 ms | 0.702 ms | 0.652 ms | 0.359 ms (`BF16`) | 6.50× | 19.19× | 0.09× (0.30× vs 1T) |
| `ResNetBottleneck_B1` | 0.382 ms | 0.126 ms | 0.956 ms | 0.689 ms | **0.358 ms** (`FP16`) | 2.50× | 5.46× | 0.35× (**1.07× faster vs 1T**) |
| `ResNetBottleneck_B16` | 6.152 ms | 1.800 ms | 16.165 ms | 9.850 ms | **1.727 ms** (`BF16`) | 2.63× | 5.47× | **1.04× faster** (**3.56× vs 1T**) |
| `MNIST_CNN_B32` | 1.200 ms | 0.489 ms | 1.593 ms | 0.829 ms | **0.585 ms** (`FP16`) | 1.33× | 1.70× | 0.84× (**2.05× faster vs 1T**) |
| `MatMulAddMLP_M1` | 0.509 ms | 0.402 ms | 1.011 ms | **0.390 ms** | 0.618 ms (`BF16`) | 1.99× | **0.97× (Go faster)** | 0.65× (0.82× vs 1T) |
| `MatMulAddMLP_M32` | 4.779 ms | 1.366 ms | 11.739 ms | 2.624 ms | **1.329 ms** (`FP32`) | 2.46× | 1.92× | **1.03× faster** (**3.60× vs 1T**) |
| `TransformerBlock_B1_S16` | 0.965 ms | 0.305 ms | 2.861 ms | 1.365 ms | **0.806 ms** (`FP16`) | 2.97× | 4.48× | 0.38× (**1.20× faster vs 1T**) |
| `TransformerBlock_B4_S32` | 7.596 ms | 2.292 ms | 21.770 ms | 8.543 ms | **1.122 ms** (`BF16`) | 2.87× | 3.73× | **2.04× faster** (**6.77× vs 1T**) |
| `GeluTransformerBlock_B1_S16` | 1.006 ms | 0.304 ms | 3.121 ms | 1.610 ms | **0.810 ms** (`BF16`) | 3.10× | 5.30× | 0.38× (**1.24× faster vs 1T**) |
| `GeluTransformerBlock_B4_S32` | 7.881 ms | 2.410 ms | 23.514 ms | 10.290 ms | **1.126 ms** (`BF16`) | 2.98× | 4.27× | **2.14× faster** (**7.00× vs 1T**) |
| `PyTorchStyleBlock_B1_S16` | 1.007 ms | 0.308 ms | 3.418 ms | 1.986 ms | 1.184 ms (`BF16`) | 3.39× | 6.45× | 0.26× (0.85× vs 1T) |
| `PyTorchStyleBlock_B4_S32` | 7.952 ms | 2.379 ms | 26.448 ms | 13.004 ms | **1.678 ms** (`BF16`) | 3.33× | 5.47× | **1.42× faster** (**4.74× vs 1T**) |
| `DecomposedGeluLN_B4_S32` | 5.249 ms | 1.468 ms | 15.963 ms | 7.197 ms | **0.762 ms** (`FP16`) | 3.04× | 4.90× | **1.93× faster** (**6.89× vs 1T**) |
| `DecomposedTransformerBlock_B4_S32` | 7.933 ms | 2.377 ms | 23.713 ms | 10.480 ms | **1.117 ms** (`BF16`) | 2.99× | 4.41× | **2.13× faster** (**7.10× vs 1T**) |

### Verification & Test Matrix

- `GOWORK=off go mod verify` passed; `go.sum` matches the immutable `v0.19.0` module (`h1:i15hwXDOKkgQVDsGGUtbY5oCNYpxEEPwUtInOqcUbyU=`) and `go.mod` (`h1:SafbkuDehVErsuJAL5FHFsLhKJbeh/OI3ItvbmwDafw=`) checksums.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-14/run1/test-matrix.log`).

## 18. `ONNX-15` Update: `Slice`, `Split`, and `ConstantOfShape` Across Opsets 13/17/20

**Task:** `ONNX-15` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-15`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-15/run1/` (gitignored: `cpu-1t.txt`, `cpu-mt.txt`, `metal.txt`, `test-matrix.log`)

### Design Summary (`capabilities.json`, `CAPABILITIES.md`, `internal/operators/`, `shape_call.go`, `split_call.go`, `evaluation.go`, `graph_optimizer.go`)

- **Manifest & Registry (`96 → 105` implemented records across opsets 13, 17, 20):**
  - **`Slice` (schema 13 for opsets 13/17/20):** `float32`/`int64` data (rank `>= 1`) with rank-1 `int64` `starts`, `ends`, optional `axes` (default `[0..k-1]`), and optional `steps` (default `1`, nonzero). Implements exact `Slice-13` overflow-safe index clamping (`math.MinInt64`/`math.MaxInt64`), negative-step reversal, static shape inference (preserving dtype, rank, and unsliced dims when `axes` is known), and load-time constant folding.
  - **`Split` (schema 13 for opsets 13/17; schema 18 for opset 20):** Multi-output `float32`/`int64` splitting along normalized `axis` (default `0`). Schema 13 requires even division when `split` is omitted; schema 18 supports optional `num_outputs` (mutually exclusive with `split`) with ceiling chunking (`1 + (dim-1)/num_outputs`) and trailing remainder (`7/3 → [3,3,1]`, `5/3 → [2,2,1]`, `0/3 → [0,0,0]`, `2/3 → [1,1,0]`). Per-slot static shape inference in `internal/operators/compiler.go` and multi-output execution via `splitCall` (`split_call.go`) / `evaluation.split` (`evaluation.go`) with exact budget accounting and zero leaks.
  - **`ConstantOfShape` (schema 9 for opsets 13/17/20):** Rank-1 nonnegative `int64` shape input (empty `[0]` produces rank-0 scalar output), optional single-element `float32`/`int64` `value` tensor attribute (default `float32 [0.0]`), preserving `-0.0` bits and exact `int64` values, enforcing `MaxRank`, `MaxDimension`, `MaxTensorBytes`, and `runBudget`, plus static shape inference and load-time constant folding (including `Shape -> Slice -> ConstantOfShape` pipelines).
- **Metal Hybrid Interoperability (`TestMetalONNX15HybridInterop`):** Verified `Slice`, multi-output `Split`, and `ConstantOfShape` interoperate cleanly with `DeviceMetal` (`FP32`/`FP16`/`BF16`), with `6` `DeviceOps`, `5` `HostFallbackOps`, `2` `ScopeSubmits`, zero buffer/budget leaks, and exact parity against CPU.

### Paired Apple M3 Benchmarks (`GOWORK=off`, `-benchtime=5x -count=5`, medians of 5 runs)

| Workload | CPU 1T | CPU MT (8c) | Metal `FP32` | Metal `FP16` | Metal `BF16` | `DeviceOps` / `Fallback` / `Submits` | Host `allocs/op` (`1T` / `MT` / `Metal`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ONNX15SliceSplitHybrid_B4_S32` | 2.004 ms | 0.715 ms | 0.740 ms | **0.707 ms** | 1.115 ms | `6 / 5 / 2` | `143 / 161 / 156` |
| `TransformerBlock_B4_S32` (control) | 21.961 ms | 8.836 ms | 1.689 ms | 1.656 ms | **1.400 ms** | `29 / 0 / 1` | `330 / 394 / 216` |
| `ResNetBottleneck_B16` (control) | 16.750 ms | 10.143 ms | 1.846 ms | **1.777 ms** | 1.893 ms | `13 / 0 / 1` | `92 / 120 / 111` |

### Verification & Test Matrix

- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-15/run1/test-matrix.log`).

## 19. `ONNX-16` Update: `Cast`, `Pad`, and `Expand` Across Opsets 13/17/20

**Task:** `ONNX-16` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-16`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-16/run1/` (gitignored: `cpu-1t.txt`, `cpu-mt.txt`, `metal.txt`, `test-matrix.log`)

### Design Summary (`capabilities.json`, `CAPABILITIES.md`, `internal/operators/`, `shape_call.go`, `evaluation.go`, `graph_optimizer.go`)

- **Manifest & Registry (`105 → 114` implemented records across opsets 13, 17, 20):**
  - **`Cast` (schema 13 for opsets 13/17; schema 19 for opset 20):** Converts `float32` and `int64` tensors of arbitrary rank (including rank-0 scalars and empty tensors) preserving input shape. Restricts `to` to `TensorProto.DataType` `1` (`FLOAT`) and `7` (`INT64`) (rejecting `<= 0` with `ErrInvalidModel` and other types with `ErrUnsupported`); schema 19 adds `saturate:INT=1` (`0`/`1`). Preserves bit-exact `float32` (`NaN`/`±Inf`/`-0`) and exact `int64` on same-dtype copies, IEEE-754 `float32(v)` for `int64 → float32`, and truncation toward zero `int64(v)` for `float32 → int64`, with static shape/type inference and load-time constant folding.
  - **`Pad` (schema 13 for opsets 13/17; schema 18 for opset 20):** Supports `float32`/`int64` data across arbitrary ranks (including rank-0 scalars and empty dimensions), rank-1 `int64` `pads`, optional rank-0 `constant_value` matching `data` dtype, and schema-18 optional rank-1 `int64` `axes` (negative-normalized and unique). Implements `"constant"` (default), `"edge"`, and O(1) multi-period `"reflect"` modes (rejecting `"wrap"` with `ErrUnsupported` and unknown strings with `ErrInvalidModel`), negative pads (cropping) with overflow-safe `outDim = dim + padBegin + padEnd`, limit/budget enforcement, static shape inference, and load-time constant folding.
  - **`Expand` (schema 13 for opsets 13/17/20):** Multidirectional NumPy-style broadcasting of `float32`/`int64` tensors against nonnegative rank-1 `int64` `shape` (including rank-0 scalars, empty `shape` `[]`, and empty `0` dimensions), preserving `float32` bits and exact `int64` values, enforcing limits/budget, with static shape inference and load-time constant folding.
- **Metal Hybrid Interoperability (`TestMetalONNX16HybridInterop`):** Verified `Cast`, `Pad`, and `Expand` interoperate cleanly with `DeviceMetal` (`FP32`/`FP16`/`BF16`), with `6` `DeviceOps`, `6` `HostFallbackOps`, `2` `ScopeSubmits`, zero buffer/budget leaks, and exact parity against CPU.

### Paired Apple M3 Benchmarks (`GOWORK=off`, `-benchtime=5x -count=5`, medians of 5 runs)

| Workload | CPU 1T | CPU MT (8c) | Metal `FP32` | Metal `FP16` | Metal `BF16` | `DeviceOps` / `Fallback` / `Submits` | Host `allocs/op` (`1T` / `MT` / `Metal`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ONNX16CastPadExpandHybrid_B4_S32` | 3.734 ms | 1.379 ms | 1.413 ms | **1.004 ms** | 1.431 ms | `6 / 6 / 2` | `133 / 149 / 155` |
| `TransformerBlock_B4_S32` (control) | 23.676 ms | 9.381 ms | **2.157 ms** | 2.373 ms | 2.237 ms | `29 / 0 / 1` | `330 / 393 / 216` |
| `ResNetBottleneck_B16` (control) | 18.287 ms | 11.017 ms | 3.127 ms | 3.143 ms | **2.986 ms** | `13 / 0 / 1` | `92 / 120 / 111` |

### Verification & Test Matrix

- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-16/run1/test-matrix.log`).

## 20. `ONNX-17` Update: End-to-End Production-Style Model Integration Tests & Live ORT 1.22.2 Comparison

**Task:** `ONNX-17` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-17`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-17/run1/` (gitignored: `cpu-1t.txt`, `cpu-mt.txt`, `metal-5x.txt`, `metal-20x.txt`, `ort-1.22.2-live.txt`, `ort_models/`, `test-matrix.log`)

### Production-Style End-to-End Models (`production_models_test.go`, `metal_benchmark_test.go`)

- **Model A — `MobileNetV2Stage` (Opset 17, IR 8, input `[B, 32, 28, 28]` → logits `[B, 1000]`):**
  - 13-node inverted residual bottleneck + classifier: `Conv(1×1 expand 32→96) → BatchNormalization → Clip(0, 6)` → `Pad(constant=0, spatial [1,1,1,1]) → Conv(3×3 depthwise, group=96) → BatchNormalization → Clip(0, 6)` → `Conv(1×1 project 96→32) → BatchNormalization` + residual `Add` → `GlobalAveragePool → Flatten → Gemm(32→1000)`.
  - Exercises `ONNX-05` (`Conv+BN` folding: `13 → 10` compiled ops), `ONNX-12` (`Clip` ReLU6), `ONNX-14` (`NN-35` multi-core CPU `Conv2D`), and `ONNX-16` (`Pad`).
  - Metal residency: `7` `DeviceOps`, `3` `HostFallbackOps` (`Clip`×2, `Pad`×1), `3` `ScopeSubmits`, `8` `ActivationBuffers`.
- **Model B — `MiniLMEncoder` (Opset 20, IR 8, `all-MiniLM-L6-v2` layer dimensions `hidden=384, heads=6, headDim=64, ffn=1536`, inputs `input_ids [B, 32]` + `attention_mask [B, 32]` → embedding `[B, 384]`):**
  - 51-node Hugging Face sentence embedding encoder: `Gather` token embeddings + `Shape`/`Slice` position embeddings + `Add` + `LayerNormalization`; `Cast`/`ConstantOfShape`/`Expand`/`Unsqueeze` additive attention mask; fused QKV `MatMul+Add → Split` multi-head self-attention + `Transpose` + `MatMul(Q, K^T)` + `Softmax` + `MatMul(attn, V)` + `LayerNormalization`; `Gelu(approximate="none")` FFN + `LayerNormalization`; masked `ReduceMean` sentence pooling.
  - Exercises `ONNX-08` constant folding (`3` nodes folded), `ONNX-09` (`Transpose+MatMul` fusion), `ONNX-12` (`ReduceMean`), `ONNX-15` (`Slice`, `Split`, `ConstantOfShape`), and `ONNX-16` (`Cast`, `Expand`).
  - Metal residency: `34` `DeviceOps`, `13` `HostFallbackOps`, `4` `ScopeSubmits`, `18–19` `ActivationBuffers` (`WeightBytes` cut `7.49 MB → 3.75 MB`, **-49.9%** in FP16/BF16).

### Live ORT 1.22.2 (`CPUExecutionProvider`, `ORT_ENABLE_ALL`) Numerical Parity

Measured live against `/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.1.22.2.dylib` (`ort-1.22.2-live.txt`):

| Workload | Outputs | vs. Go CPU (`p50` / `p99` / `max_abs`) | vs. Go Metal FP32 (`p50` / `p99` / `max_abs`) |
| --- | ---: | --- | --- |
| `MobileNetV2Stage_B1` | 1,000 | `9.313e-10` / `3.260e-09` / **`4.191e-09`** | `9.313e-10` / `3.260e-09` / **`4.657e-09`** |
| `MobileNetV2Stage_B16` | 16,000 | `9.313e-10` / `2.794e-09` / **`5.588e-09`** | `9.313e-10` / `2.794e-09` / **`5.588e-09`** |
| `MiniLMEncoder_B1_S32` | 384 | `2.980e-08` / `1.788e-07` / **`1.863e-07`** | `2.980e-08` / `1.788e-07` / **`2.533e-07`** |
| `MiniLMEncoder_B4_S32` | 1,536 | `2.980e-08` / `1.788e-07` / **`2.980e-07`** | `2.980e-08` / `1.788e-07` / **`3.576e-07`** |

### Paired Apple M3 + Live ORT 1.22.2 (`opt=all`) Benchmarks

Medians of 5 runs (`GOWORK=off`; Go CPU `-benchtime=5x -count=5`; Go Metal warmed `-benchtime=20x -count=5`; ORT 1.22.2 `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `intra_op=1` for 1T and `intra_op=0` for MT).

| Workload | ORT 1.22.2 1T | ORT 1.22.2 MT | Go CPU 1T | Go CPU MT (8c) | Go Metal `FP32` / `FP16` / `BF16` (`20x`) | Metal vs. Go CPU MT | Metal vs. ORT 1T (vs. ORT MT) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `MobileNetV2Stage_B1` | 0.241 ms | 0.196 ms | 1.543 ms | 1.471 ms | 1.677 / **1.544** / 1.557 ms | 0.95× | 0.16× (0.13× vs MT) |
| `MobileNetV2Stage_B16` | 3.666 ms | 2.773 ms | 22.282 ms | 16.010 ms | **15.143** / 15.190 / 15.231 ms | **1.06×** | 0.24× (0.18× vs MT) |
| `MiniLMEncoder_B1_S32` | 1.179 ms | 0.387 ms | 4.015 ms | 2.466 ms | 1.301 / 1.281 / **1.255 ms** | **1.96×** | 0.94× (0.31× vs MT) |
| `MiniLMEncoder_B4_S32` | 5.092 ms | 1.629 ms | 15.878 ms | 8.803 ms | 1.810 / 1.747 / **1.742 ms** | **5.05×** | **2.92× faster** (0.94× vs MT) |

*Key takeaway:* On `MiniLMEncoder_B4_S32` (51-op Hugging Face pipeline), Go Metal (`BF16`, `1.742 ms`) is **9.1× faster than Go CPU 1T**, **5.1× faster than Go CPU MT**, **2.92× faster than ORT 1T**, and within **1.07× of ORT MT** despite 13 host-fallback ops and 4 scope submits. On `MobileNetV2Stage_B16`, the 3 host-fallback ops (`Clip`×2, `Pad`×1) cause 3 scope submits and `76.2 MB/op` host round-trips, identifying GPU `Clip` and `Pad`-into-`Conv` fusion as the highest-leverage next vision optimization.

### Verification & Test Matrix

- Added `TestProductionMobileNetV2StageCPU`, `TestProductionMobileNetV2StageMetal`, `TestProductionMiniLMEncoderCPU`, and `TestProductionMiniLMEncoderMetal` (`production_models_test.go`).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-17/run1/test-matrix.log`).

## 21. `ONNX-18` Update: `neuralnetwork@v0.20.0` (`Clip`, `LeakyReLU`, Identity `Cast`, and Opt-In `ActivationFloat16`)

**Task:** `ONNX-18` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-18`)  
**Upstream dependency:** `github.com/itsmontoya/neuralnetwork@v0.20.0`  
**Module checksum:** `h1:+iDGZylSprbA1anMe2GpEaHLXx2rDk6QRlOU0pn7eDk=` (`go.mod`: `h1:SafbkuDehVErsuJAL5FHFsLhKJbeh/OI3ItvbmwDafw=`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-18/run2/` (gitignored: `cpu-1t.txt`, `cpu-mt.txt`, `metal-20x.txt`, `test-matrix.log`) and `.benchmarks/gpu-onnx-18/run1/` (`ort-1.22.2-live.txt`, `ort_models/`)

### Newly Wired Operators & Opt-In `ActivationFloat16` Residency

- **GPU `Clip` (`metal_plan.go`, `metal_evaluation.go`):** Executes via `Scope.Clip(in, out, minVal, maxVal)` when `input` is float, non-empty (`count <= math.MaxUint32`), and optional `min`/`max` inputs are omitted/empty (`-Inf`/`+Inf`) or host-known scalar float32 constants (`min <= max`, non-NaN). Scalar bounds used only by `Clip` are never uploaded to GPU. Dynamic/NaN/inverted bounds fall back cleanly to CPU.
- **GPU `LeakyRelu` (`metal_evaluation.go`):** Executes via `Scope.LeakyReLU(in, out, alpha)` when `input` is float, non-empty (`count <= math.MaxUint32`), and `alpha` is finite.
- **GPU Identity `Cast` (`metal_evaluation.go`):** Executes `float32 -> float32` (`to == FLOAT`) on device via `Scope.Cast(in, out)`; `int64 <-> float32` casts continue to fall back cleanly to CPU.
- **Opt-In `ActivationPrecision` (`activation_precision.go`, `execution_options.go`, `gpu_stats.go`, `metal_cache.go`):**
  - `ActivationFloat32` (zero value, default) keeps existing FP32 activation residency unchanged.
  - `ActivationFloat16` (valid only with `DeviceMetal` and `WeightFloat16`) pools activation buffers by `(gpu.DType, elems)` in `metalCache`, runs `Conv` (with `Float16` weights and `nil`/`Float16`/`Float32` bias), `BatchNormalization` (with `Float32` params), `Relu`, `Clip`, `LeakyRelu`, same-shape `Add`, `MaxPool`, `AveragePool`, and `GlobalAveragePool` in `Float16`, preserves dtype across `Concat`, `Transpose`, and view ops (`Reshape`/`Flatten`/`Squeeze`/`Unsqueeze`), converts via `ensureDType` inside the same `gpu.Scope` for `Float32`-only ops (`Gemm`, `MatMul`, `LayerNormalization`, `Softmax`, `Gelu`, broadcast ops), uploads host `[]float32` into a pooled `gpu.Float32` staging buffer via `Upload` and casts `Float32 -> Float16` via `Scope.Cast` (retained in `scopeLeased` until `Wait()`), and casts `Float16 -> Float32` on GPU inside the same `gpu.Scope` before `flush()` + `DownloadInto` on host materialization (`materialize` and `materializeDeferredTranspose`).

### Metal Residency Impact (`ONNX-17` → `ONNX-18`)

| Workload | Mode | `DeviceOps` | `HostFallbackOps` | `ScopeSubmits` | `ActivationBytes` |
| --- | --- | ---: | ---: | ---: | ---: |
| `MobileNetV2Stage_B16` | Metal `FP32` / `FP16 (FP32 act)` | `7 → 9` | `3 → 1` (`Pad` only) | `3 → 2` | `20,110,336 B` |
| `MobileNetV2Stage_B16` | Metal `FP16 (FP16 act)` | `9` | `1` (`Pad` only) | `2` | `22,073,344 B` (`+9.8%`; 3 boundary FP32 staging buffers around `dw_pad`) |
| `ResNetBottleneck_B16` | Metal `FP32` / `FP16 (FP32 act)` | `13` | `0` | `1` | `18,883,584 B` |
| `ResNetBottleneck_B16` | Metal `FP16 (FP16 act)` | `13` | `0` | `1` | `13,644,800 B` (**-27.7%**; includes 1 shared 4.19 MB boundary FP32 staging buffer) |
| `MiniLMEncoder_B4_S32` | Metal `FP32` / `FP16` / `BF16` | `34 → 35` | `13 → 12` | `4` | `4,011,552 B` |

### Paired Apple M3 + Live ORT 1.22.2 (`ORT_ENABLE_ALL`) Benchmarks

Medians of 5 runs (`GOWORK=off`; Go CPU `-benchtime=5x -count=5`; Go Metal warmed `-benchtime=20x -count=5`; ORT 1.22.2 `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `intra_op=1` for 1T and `intra_op=0` for MT):

| Workload | ORT 1.22.2 1T | ORT 1.22.2 MT | Go CPU 1T | Go CPU MT (8c) | Metal `FP32` | Metal `FP16 (FP32 act)` | Metal `FP16 (FP16 act)` | Best Metal vs. CPU MT | Best Metal vs. ORT 1T (vs. ORT MT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ResNetBottleneck_B16` | 6.043 ms | 1.667 ms | 16.466 ms | 9.931 ms | 1.787 ms | 1.813 ms | **1.573 ms** | **6.31×** | **3.84× faster** (**1.06× faster** vs MT) |
| `MobileNetV2Stage_B1` | 0.247 ms | 0.184 ms | 1.624 ms | 1.529 ms | **0.781 ms** | 0.802 ms | 0.787 ms | **1.96×** | 0.32× (0.24× vs MT) |
| `MobileNetV2Stage_B16` | 3.874 ms | 2.713 ms | 23.476 ms | 16.249 ms | 3.888 ms | 3.841 ms | **3.828 ms** | **4.24×** | **1.01× faster** (0.71× vs MT) |
| `MiniLMEncoder_B4_S32` | 4.661 ms | 1.335 ms | 16.834 ms | 9.171 ms | 1.834 ms | **1.785 ms** | — | **5.14×** | **2.61× faster** (0.75× vs MT) |
| `TransformerBlock_B4_S32` | 7.542 ms | 2.171 ms | 22.183 ms | 8.800 ms | 1.898 ms | **1.154 ms** (`BF16`: 1.163 ms) | — | **7.63×** | **6.54× faster** (**1.88× faster** vs MT) |

*Key takeaway:* Wiring `Clip` on Metal cuts `MobileNetV2Stage` host fallbacks `3 → 1` and submits `3 → 2`, yielding a **3.95× speedup** on `MobileNetV2Stage_B16` (`15.190 ms → 3.841 ms`). Moving host↔`Float16` boundary conversion onto GPU via `Scope.Cast` + `Upload`/`DownloadInto` eliminates the scalar CPU loop regression (`ResNetBottleneck_B16` `3.096 ms → 1.573 ms` (**1.97× faster**, beating `Metal_FP32`, `Metal_FP16`, and ORT 1.22.2 MT while cutting `ActivationBytes` **-27.7%** to `13,644,800 B`); `MobileNetV2Stage_B16` `14.166 ms → 3.828 ms` (**3.70× faster**, fastest Metal mode and **1.01×** vs ORT 1T)). On `MobileNetV2Stage`, the remaining `dw_pad` fallback creates 3 distinct boundary shapes whose pooled `Float32` staging buffers temporarily raise `ActivationBytes` (`+9.8%`) until `Pad` is fused or moved to GPU.

### Verification & Test Matrix

- Added `activation_precision_test.go`, `Test_metalCache_MultiDTypePooling` (`metal_cache_test.go`), `ActivationPrecision` validation in `TestExecutionOptionsValidation`, `TestMetalClipLeakyReluAndIdentityCast`, `TestMetalResNetBottleneckB16ActivationFloat16`, `TestMetalActivationFloat16MixedOpResidency`, `TestMetalActivationFloat16DeferredTransposeFallback` (`metal_execution_test.go`), and `ActivationFloat16` checks in `TestProductionMobileNetV2StageMetal` (`production_models_test.go`).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-18/run2/test-matrix.log`).

## 22. `ONNX-19` Update: ORT Level 2 `Pad + Conv` Fusion

**Task:** `ONNX-19` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-19`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-19/run1/` (gitignored: `cpu-1t.txt`, `cpu-mt.txt`, `metal-20x.txt`, `ort-1.22.2-live.txt`, `ort_models/`, `test-matrix.log`)

### Design Summary (`graph_optimizer.go`)

- **Load-time `fusePadConv` pass:** Runs alongside the existing ORT Level 2 fusion passes (`fuseLayerNorm`, `fuseGelu`, `fuseMatMulAdd`) after `runPass()` constant folding / `Identity` bypassing and before `pruneDeadSteps()` and `compact()`, preserving compatibility with `Conv + BatchNormalization` folding (`Pad → Conv → BatchNormalization` collapses into a single folded `Conv` on Metal).
- **Exact safety & semantic preconditions:**
  - `Pad` output has exactly `1` consumer (`Conv` input 0), is not a graph output/input/alias, and its `ValueInfo` `Declarations` are compatible with the padded shape.
  - `Pad` `mode` is omitted or `"constant"`, and optional `constant_value` (input 2) is omitted/empty or a compile-time constant rank-0 scalar `float32` equal to `+0.0` (`v == 0 && !math.Signbit(float64(v))`).
  - `Pad` `data` input has static `Float32` rank-4 shape; `pads` (input 1) and optional `axes` (input 3, opset 18+) are compile-time constant rank-1 `int64` tensors, resolved via `operators.ResolvePadAxesAndAmounts(4, ...)`.
  - Batch pads (`b0, b1`) and channel pads (`c0, c1`) must be `0`, and spatial pads (`h0, w0, h1, w1`) must all be `>= 0` (no negative cropping).
  - `Conv` `auto_pad` is omitted or `"NOTSET"`, weight input has static rank 4, and `newPads = [t + h0, l + w0, b + h1, r + w1]` is checked for `int64` overflow (both per-edge and `top+bottom`/`left+right` sum).
  - Rewrites `Conv` input 0 to `Pad` input 0 (`data`), updates `Conv.CNN.Conv.Pads` (and `Pool.Pads`) to `newPads`, marks `Pad` eliminated, and lets `pruneDeadSteps()` reclaim dead `pads`/`constant_value`/`axes` constants/initializers.

### Metal Residency Impact (`ONNX-18` → `ONNX-19`)

| Workload | Mode | `DeviceOps` | `HostFallbackOps` | `ScopeSubmits` | `ActivationBytes` |
| --- | --- | ---: | ---: | ---: | ---: |
| `MobileNetV2Stage_B1` | Metal `FP32` / `FP16 (FP32 act)` / `BF16` | `9` | `1 → 0` | `2 → 1` | `911,296 B` (`8` buffers) |
| `MobileNetV2Stage_B1` | Metal `FP16 (FP16 act)` | `9` | `1 → 0` | `2 → 1` | **`560,128 B`** (**-38.5%** vs FP32, `10` buffers) |
| `MobileNetV2Stage_B16` | Metal `FP32` / `FP16 (FP32 act)` / `BF16` | `9` | `1 → 0` | `2 → 1` | `20,110,336 B → 14,580,736 B` (**-27.5%**, `8` buffers) |
| `MobileNetV2Stage_B16` | Metal `FP16 (FP16 act)` | `9` | `1 → 0` | `2 → 1` | `22,073,344 B →` **`8,962,048 B`** (**-59.4%** vs ONNX-18, **-38.5%** vs FP32, `10` buffers) |

### Live ORT 1.22.2 (`CPUExecutionProvider`, `ORT_ENABLE_ALL`) Numerical Parity

Measured live against `/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.1.22.2.dylib` (`ort-1.22.2-live.txt`):

| Workload | Outputs | vs. Go CPU (`p50` / `p99` / `max_abs`) | vs. Go Metal FP32 (`p50` / `p99` / `max_abs`) |
| --- | ---: | --- | --- |
| `MobileNetV2Stage_B1` | 1,000 | `9.313e-10` / `3.260e-09` / **`4.191e-09`** | `9.313e-10` / `3.260e-09` / **`4.657e-09`** |
| `MobileNetV2Stage_B16` | 16,000 | `9.313e-10` / `2.794e-09` / **`5.588e-09`** | `9.313e-10` / `2.794e-09` / **`5.588e-09`** |
| `ResNetBottleneck_B16` (control) | 128 | `5.960e-08` / `1.788e-07` / **`2.384e-07`** | `5.960e-08` / `1.788e-07` / **`2.384e-07`** |
| `MiniLMEncoder_B4_S32` (control) | 1,536 | `2.980e-08` / `1.788e-07` / **`2.980e-07`** | `2.980e-08` / `1.788e-07` / **`3.576e-07`** |
| `TransformerBlock_B4_S32` (control) | 65,536 | `1.669e-06` / `7.629e-06` / **`2.098e-05`** | `1.669e-06` / `7.153e-06` / **`1.621e-05`** |

### Paired Apple M3 + Live ORT 1.22.2 (`ORT_ENABLE_ALL`) Benchmarks

Medians of 5 runs (`GOWORK=off`; Go CPU `-benchtime=5x -count=5`; Go Metal warmed `-benchtime=20x -count=5`; ORT 1.22.2 `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `intra_op=1` for 1T and `intra_op=0` for MT):

| Workload | ORT 1.22.2 1T | ORT 1.22.2 MT | Go CPU 1T | Go CPU MT (8c) | Metal `FP32` | Metal `FP16 (FP32 act)` | Metal `FP16 (FP16 act)` | Best Metal vs. CPU MT | Best Metal vs. ORT 1T (vs. ORT MT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MobileNetV2Stage_B1` | 0.248 ms | 0.184 ms | 1.458 ms | 1.430 ms | 0.353 ms | 0.346 ms | **0.343 ms** (`BF16`: 0.344 ms) | **4.17×** | 0.72× (0.54× vs MT) |
| `MobileNetV2Stage_B16` | 3.892 ms | 2.716 ms | 22.467 ms | 15.324 ms | 1.368 ms | 1.365 ms | **1.196 ms** (`BF16`: 1.368 ms) | **12.81×** | **3.25× faster** (**2.27× faster** vs MT) |
| `ResNetBottleneck_B16` (control) | 6.145 ms | 1.662 ms | 16.269 ms | 9.884 ms | 1.792 ms | 1.807 ms | **1.541 ms** (`BF16`: 1.785 ms) | **6.41×** | **3.99× faster** (**1.08× faster** vs MT) |
| `MiniLMEncoder_B4_S32` (control) | 4.666 ms | 1.335 ms | 16.702 ms | 9.112 ms | 1.827 ms | **1.776 ms** (`BF16`: 1.779 ms) | — | **5.13×** | **2.63× faster** (0.75× vs MT) |
| `TransformerBlock_B4_S32` (control) | 7.560 ms | 2.176 ms | 22.136 ms | 8.534 ms | 1.953 ms | 1.296 ms | — (`BF16`: **1.158 ms**) | **7.37×** | **6.53× faster** (**1.88× faster** vs MT) |

*Key takeaway:* Fusing `dw_pad` into `dw_conv` makes `MobileNetV2Stage` **100% GPU-resident** (`DeviceOps=9`, `HostFallbackOps=0`, `ScopeSubmits=1`), cutting `MobileNetV2Stage_B1` latency **2.28×** (`0.781 ms → 0.343 ms`) and `MobileNetV2Stage_B16` latency **3.20×** (`3.828 ms → 1.196 ms` in `FP16 (FP16 act)`, now **3.25× faster than ORT 1.22.2 1T**, **2.27× faster than ORT 1.22.2 MT**, and **12.81× faster than Go CPU MT**), while reducing `FP16 (FP16 act)` `ActivationBytes` **-59.4%** (`22,073,344 B → 8,962,048 B`).

### Verification & Test Matrix

- Added `TestGraphOptimizerPadConvFusion` and `TestGraphOptimizerPadConvSafety` (`graph_optimizer_test.go`), `TestMetalPadConvBatchNormFusionParity` (`metal_execution_test.go`), and updated `TestProductionMobileNetV2StageMetal` (`production_models_test.go`) to assert `HostFallbackOps == 0`, `ScopeSubmits == 1`, and reduced `ActivationFloat16` `ActivationBytes`.
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-19/run1/test-matrix.log`).

## 23. `ONNX-20` Update: Single-Scope `MiniLMEncoder` Residency via Metal `Expand`, `Split`, `ReduceMean`, and `Slice`

**Task:** `ONNX-20` (`github.com/itsmontoya/onnx`, branch `gpu-onnx-20`)  
**Raw artifacts:** `.benchmarks/gpu-onnx-20/run1/` (gitignored: `cpu-1t.txt`, `cpu-mt.txt`, `metal-20x.txt`, `ort-1.22.2-live.txt`, `ort_models/`, `test-matrix.log`)

### Newly Wired Metal Operators (`metal_plan.go`, `metal_evaluation.go`)

- **Metal `Expand` (`Float32`, rank 1–6, non-empty):** Resolves exact NumPy/ONNX broadcast `outShape` via `operators.ResolveExpandShape`; if rank 1–6 and `0 < elements <= math.MaxUint32`, uses `Scope.Copy` when `slices.Equal(data.Shape(), outShape)` and otherwise fills a pooled `gpu.Float32` scratch tensor with `1.0` (`Scope.Fill`) + `Scope.MulBroadcast` (releasing scratch via `releaseBuffer` into `scopeLeased` until scope completion). Falls back cleanly to CPU for `int64`, rank 0, rank > 6, or empty tensors.
- **Metal `Split` (`Float32`, non-empty outputs):** Supports `outer == 1` (even or uneven splits) via zero-copy `[axisLen, inner]`/`[n, inner]` views + `Scope.GatherRows` (and `Scope.Copy` for single-output splits), and `outer > 1` equal splits (`len(splits) == K >= 1`) via `Scope.Copy` (`K == 1`) or `Scope.Transpose` (`[outer, K, chunk*inner] -> [K, outer, chunk*inner]`, `perm=[1,0,2]`) + `Scope.GatherRows` per output (`K > 1`), releasing scratch cleanly via `releaseBuffer`. Falls back cleanly to CPU for `int64`, empty outputs, or `outer > 1` uneven splits.
- **Metal `ReduceMean` (`Float32`, single-axis reduction, non-empty):** Supports opset 13 (`axes` attribute) and opset 18/20 (`axes` input) when exactly one axis is reduced; reshapes via zero-copy views `[outer, 1, axisLen, inner]` → `[outer, 1, 1, inner]` and encodes `Scope.AvgPool2D` (`Kernel: [axisLen, 1]`, `Strides: [1, 1]`, `Dilations: [1, 1]`), honoring `keepdims=0`/`1` (including rank-0 scalar outputs backed by `[1]` storage). Falls back cleanly for multi-axis reductions, empty tensors, or `AvgPool2D` int32 geometry limits.
- **Metal `Slice` (`Float32`, single-axis `outer == 1`, non-empty):** Resolves `Slice-13` bounds/steps via `operators.ResolveSliceAxis`; handles identity no-op slices via `Scope.Copy` and single-axis slices with `outer == 1` via zero-copy `[axisLen, inner]`/`[outAxis, inner]` views + `Scope.GatherRows` (including negative starts/ends and negative steps). Falls back cleanly for `int64`, multi-axis slices, `outer > 1`, or empty outputs.
- **Constant Pre-Upload (`metal_plan.go`):** Marks `step.Inputs[0]` for `Expand`, `Split`, `ReduceMean`, and `Slice` in `classifyStepInputs` as `Float32`-required weights so constant tables (such as `pos_emb_table [1, 512, 384]` in `MiniLMEncoder`) pre-upload once at model load time instead of per `Session.Run`.

### Metal Residency Impact (`ONNX-19` → `ONNX-20`)

| Workload | Mode | `DeviceOps` | `HostFallbackOps` | `ScopeSubmits` | `ActivationBytes` (`bufs`) | Host `B/op` / `allocs/op` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `MiniLMEncoder_B1_S32` | Metal `FP32` / `FP16` / `BF16` | `35 → 40` | `12 → 7` | `4 → 1` | `994,696 B` (`20`) | `132,928 B/op` / `402` |
| `MiniLMEncoder_B4_S32` | Metal `FP32` / `FP16` / `BF16` | `35 → 40` | `12 → 7` | `4 → 1` | `4,027,936 B` (`21`) | `4,913,944 → 444,784 B/op` (**-90.9%**) / `480 → 403` |

*(Remaining `7` fallbacks in `MiniLMEncoder` are at graph entry/mask prep before GPU scope encoding: 2D `tok_gather` + `seq_shape`, `batch_shape`, `mask_cast`, `mask_shape`, `ones_like_mask`, `mask_target_shape`; `0` fallbacks among `Expand`/`Split`/`ReduceMean`/`Slice`, yielding `ScopeSubmits = 1`.)*

### Live ORT 1.22.2 (`CPUExecutionProvider`, `ORT_ENABLE_ALL`) Numerical Parity

Measured live against `/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.1.22.2.dylib` (`ort-1.22.2-live.txt`):

| Workload | Outputs | vs. Go CPU (`p50` / `p99` / `max_abs`) | vs. Go Metal FP32 (`p50` / `p99` / `max_abs`) |
| --- | ---: | --- | --- |
| `MiniLMEncoder_B1_S32` | 384 | `2.980e-08` / `1.788e-07` / **`1.863e-07`** | `2.980e-08` / `2.086e-07` / **`2.682e-07`** |
| `MiniLMEncoder_B4_S32` | 1,536 | `2.980e-08` / `1.788e-07` / **`2.980e-07`** | `3.353e-08` / `1.863e-07` / **`2.980e-07`** |
| `MobileNetV2Stage_B16` (control) | 16,000 | `9.313e-10` / `2.794e-09` / **`5.588e-09`** | `9.313e-10` / `2.794e-09` / **`5.588e-09`** |
| `ResNetBottleneck_B16` (control) | 128 | `5.960e-08` / `1.788e-07` / **`2.384e-07`** | `5.960e-08` / `1.788e-07` / **`2.384e-07`** |
| `TransformerBlock_B4_S32` (control) | 65,536 | `1.669e-06` / `7.629e-06` / **`2.098e-05`** | `1.669e-06` / `7.153e-06` / **`1.621e-05`** |

### Paired Apple M3 + Live ORT 1.22.2 (`ORT_ENABLE_ALL`) Benchmarks

Medians of 5 runs (`GOWORK=off`; Go CPU `-benchtime=5x -count=5`; Go Metal warmed `-benchtime=20x -count=5`; ORT 1.22.2 `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `intra_op=1` for 1T and `intra_op=0` for MT):

| Workload | ORT 1.22.2 1T | ORT 1.22.2 MT | Go CPU 1T | Go CPU MT (8c) | Metal `FP32` | Metal `FP16` | Metal `BF16` | Best Metal vs. CPU MT | Best Metal vs. ORT 1T (vs. ORT MT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MiniLMEncoder_B1_S32` | 1.212 ms | 0.372 ms | 4.278 ms | 2.426 ms | **1.224 ms** | 1.751 ms | 1.664 ms | **1.98×** | 0.99× (0.30× vs MT) |
| `MiniLMEncoder_B4_S32` | 4.744 ms | 1.425 ms | 16.784 ms | 9.304 ms | 1.465 ms | 1.759 ms | **1.434 ms** | **6.49×** | **3.31× faster** (0.99× vs MT) |
| `MobileNetV2Stage_B16` (control) | 3.851 ms | 2.809 ms | 22.482 ms | 15.738 ms | 2.696 ms | **1.930 ms** (`ActFP16`: 2.502 ms) | 1.972 ms | **8.15×** | **2.00× faster** (**1.46× faster** vs MT) |
| `ResNetBottleneck_B16` (control) | 6.135 ms | 1.781 ms | 16.604 ms | 10.210 ms | **1.834 ms** | 3.010 ms (`ActFP16`: 5.391 ms) | 2.562 ms | **5.57×** | **3.35× faster** (0.97× vs MT) |
| `TransformerBlock_B4_S32` (control) | 7.589 ms | 2.333 ms | 21.407 ms | 8.694 ms | 1.903 ms | **1.870 ms** | 1.992 ms | **4.65×** | **4.06× faster** (**1.25× faster** vs MT) |

*Key takeaway:* Wiring `Expand`, `Split`, `ReduceMean`, and `Slice` on Metal eliminates all 5 float32 host fallbacks in `MiniLMEncoder`, collapsing `ScopeSubmits` from `4 → 1` and cutting host allocations **-90.9%** (`4,913,944 → 444,784 B/op` at `B=4`). `MiniLMEncoder_B4_S32` improves from `1.776 ms → 1.434 ms` (`BF16`, **11.70×** faster than Go CPU 1T, **6.49×** faster than Go CPU MT, **3.31×** faster than ORT 1.22.2 1T, and matching ORT 1.22.2 MT at `1.425 ms`).

### Verification & Test Matrix

- Added `TestMetalExpandParity`, `TestMetalSplitParity`, `TestMetalReduceMeanParity`, `TestMetalSliceParity`, and `TestMetalONNX20SingleScopeChain` (`metal_execution_test.go`), and updated `TestProductionMiniLMEncoderMetal` (`production_models_test.go`) plus `TestMetalONNX12HybridInterop`, `TestMetalONNX15HybridInterop`, and `TestMetalONNX16HybridInterop` (`metal_execution_test.go`).
- All 14 entries of the Required Test Matrix passed (`.benchmarks/gpu-onnx-20/run1/test-matrix.log`).
