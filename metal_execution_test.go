package onnx

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"sync"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func metalAvailable() (ok bool) {
	if vulkanBuild {
		return false
	}

	device, err := gpu.OpenDefault()
	if err != nil {
		return false
	}

	_ = device.Close()
	return true
}

func requireMetal(t *testing.T) {
	t.Helper()
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}
}

func TestExecutionOptionsValidation(t *testing.T) {
	if !DeviceCPU.Valid() || !DeviceMetal.Valid() || Device(99).Valid() {
		t.Fatal("Device.Valid mismatch")
	}

	if DeviceCPU.String() != "cpu" || DeviceMetal.String() != "metal" || Device(99).String() != "invalid" {
		t.Fatal("Device.String mismatch")
	}

	if !WeightFloat32.Valid() || !WeightFloat16.Valid() || !WeightBFloat16.Valid() || WeightPrecision(99).Valid() {
		t.Fatal("WeightPrecision.Valid mismatch")
	}

	if WeightFloat32.String() != "float32" || WeightFloat16.String() != "float16" || WeightBFloat16.String() != "bfloat16" || WeightPrecision(99).String() != "invalid" {
		t.Fatal("WeightPrecision.String mismatch")
	}

	if !ActivationFloat32.Valid() || !ActivationFloat16.Valid() || ActivationPrecision(99).Valid() {
		t.Fatal("ActivationPrecision.Valid mismatch")
	}

	if ActivationFloat32.String() != "float32" || ActivationFloat16.String() != "float16" || ActivationPrecision(99).String() != "invalid" {
		t.Fatal("ActivationPrecision.String mismatch")
	}

	data := modelFixture(t, "inference/models/mlp")
	invalidOptions := []struct {
		name    string
		options ExecutionOptions
	}{
		{"invalid device", ExecutionOptions{Device: Device(42)}},
		{"invalid precision", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightPrecision(42)}},
		{"invalid activation precision", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationPrecision(42)}},
		{"cpu with fp16 weights", ExecutionOptions{Device: DeviceCPU, WeightPrecision: WeightFloat16}},
		{"cpu with bf16 weights", ExecutionOptions{Device: DeviceCPU, WeightPrecision: WeightBFloat16}},
		{"cpu with fp16 activations", ExecutionOptions{Device: DeviceCPU, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16}},
		{"fp32 weights with fp16 activations", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32, ActivationPrecision: ActivationFloat16}},
		{"bf16 weights with fp16 activations", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightBFloat16, ActivationPrecision: ActivationFloat16}},
	}

	for _, tt := range invalidOptions {
		t.Run(tt.name, func(t *testing.T) {
			model, err := LoadBytes(context.Background(), data, Options{Execution: tt.options})
			if model != nil || !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("expected ErrInvalidArgument, got model=%v err=%v", model, err)
			}
		})
	}

	validFP16Act := ExecutionOptions{
		Device:              DeviceMetal,
		WeightPrecision:     WeightFloat16,
		ActivationPrecision: ActivationFloat16,
	}
	if _, err := validFP16Act.normalized(); err != nil {
		t.Fatalf("expected validFP16Act to normalize cleanly, got %v", err)
	}
}

func TestMetalUnavailableReturnsErrUnavailable(t *testing.T) {
	if vulkanBuild {
		t.Skip("Vulkan backend is active via OpenDefault in this build")
	}

	if metalAvailable() {
		t.Skip("Metal is available in this build; unavailable path tested on non-metal builds")
	}

	data := modelFixture(t, "inference/models/mlp")
	model, err := LoadBytes(context.Background(), data, Options{
		Execution: ExecutionOptions{Device: DeviceMetal},
	})
	if model != nil || !errors.Is(err, ErrUnavailable) {
		t.Fatalf("expected ErrUnavailable, got model=%v err=%v", model, err)
	}

	var diagnostic *Error
	if !errors.As(err, &diagnostic) || diagnostic.Kind != ErrUnavailable || diagnostic.Stage != "load" {
		t.Fatalf("expected load diagnostic with ErrUnavailable, got %+v", diagnostic)
	}
}

func TestCPUModelGPUStatsZero(t *testing.T) {
	var (
		nilModel   *Model
		zeroModel  Model
		nilSession *Session
		zeroSess   Session
	)

	if nilModel.GPUStats().Active || zeroModel.GPUStats().Active {
		t.Fatal("nil/zero model reported active GPU stats")
	}

	if _, err := nilSession.GPUStats(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nil session GPUStats: %v", err)
	}

	if _, err := zeroSess.GPUStats(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("zero session GPUStats: %v", err)
	}

	model := loadedModel(t, modelFixture(t, "inference/models/mlp"), Options{})
	if stats := model.GPUStats(); stats.Active || stats.WeightTensors != 0 || stats.WeightBytes != 0 {
		t.Fatalf("CPU model reported GPU stats: %+v", stats)
	}

	session := modelSession(t, model)
	stats, err := session.GPUStats()
	if err != nil || stats.Active || stats.DeviceOps != 0 {
		t.Fatalf("CPU session reported GPU stats: %+v, %v", stats, err)
	}
}

func TestMetalInferenceFixturesParity(t *testing.T) {
	requireMetal(t)
	cases := readInferenceCases(t)
	precisions := []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 1e-5, 1e-5},
		{WeightFloat16, 2e-3, 2e-3},
		{WeightBFloat16, 1.5e-2, 1.5e-2},
	}

	for _, prec := range precisions {
		t.Run(prec.precision.String(), func(t *testing.T) {
			for _, fixture := range cases {
				if fixture.Model.Path == "inference/models/shape.onnx" {
					continue
				}

				t.Run(fixture.Name, func(t *testing.T) {
					data, err := fixture.Model.read()
					if err != nil {
						t.Fatal(err)
					}

					inputs, err := fixture.readInputs()
					if err != nil {
						t.Fatal(err)
					}

					cpuModel := loadedModel(t, data, Options{})
					cpuSession := modelSession(t, cpuModel)
					cpuOutputs, err := cpuSession.Run(context.Background(), inputs, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					gpuModel := loadedModel(t, data, Options{
						Execution: ExecutionOptions{
							Device:          DeviceMetal,
							WeightPrecision: prec.precision,
						},
					})
					gpuStats := gpuModel.GPUStats()
					if !gpuStats.Active || gpuStats.WeightTensors == 0 || gpuStats.WeightBytes == 0 {
						t.Fatalf("expected active GPU weight residency, got %+v", gpuStats)
					}

					if prec.precision != WeightFloat32 && gpuStats.ReducedPrecisionTensors == 0 {
						t.Fatalf("expected reduced-precision weights for %s, got %+v", prec.precision, gpuStats)
					}

					gpuSession := modelSession(t, gpuModel)
					gpuOutputs, err := gpuSession.Run(context.Background(), inputs, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					sessStats, err := gpuSession.GPUStats()
					if err != nil {
						t.Fatal(err)
					}

					if !sessStats.Active || sessStats.DeviceOps == 0 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 {
						t.Fatalf("expected fully resident single-scope Metal execution, got %+v", sessStats)
					}

					if prec.precision == WeightFloat32 {
						if err = fixture.compareOutputs(gpuOutputs); err != nil {
							t.Fatalf("Metal FP32 vs golden reference: %v", err)
						}
					}

					dist := compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
					t.Logf("%s (%s): deviceOps=%d fallbackOps=%d submits=%d weightBytes=%d/%d maxAbs=%.3e p99=%.3e",
						fixture.Name, prec.precision, sessStats.DeviceOps, sessStats.HostFallbackOps,
						sessStats.ScopeSubmits, gpuStats.WeightBytes, gpuStats.FP32EquivalentWeightBytes,
						dist.maxAbs, dist.p99)
				})
			}
		})
	}
}

func TestMetalPyTorchExportAndExternalWeightsParity(t *testing.T) {
	requireMetal(t)
	t.Run("pytorch_mlp_opset17", func(t *testing.T) {
		modelBytesData, err := loadFixtureFile("testdata/profiles/exports/pytorch_mlp.onnx")
		if err != nil {
			t.Fatal(err)
		}

		input := floatTensor(t, []int64{3, 2}, []float32{0.5, -1.25, 2.0, 0.75, -0.5, 1.5})
		inputs := map[string]*Tensor{"features": input}

		cpuModel := loadedModel(t, modelBytesData, Options{})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, prec := range []struct {
			p    WeightPrecision
			atol float64
		}{
			{WeightFloat32, 1e-5},
			{WeightFloat16, 3e-3},
			{WeightBFloat16, 2e-2},
		} {
			gpuModel := loadedModel(t, modelBytesData, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.p},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			sessStats, statsErr := gpuSess.GPUStats()
			if statsErr != nil || sessStats.DeviceOps == 0 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 {
				t.Fatalf("expected fully resident single-scope Metal execution on PyTorch export: stats=%+v err=%v", sessStats, statsErr)
			}

			compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.atol)
		}
	})

	t.Run("external_mlp", func(t *testing.T) {
		resolver, err := NewDirectoryResolver("testdata/external/models")
		if err != nil {
			t.Fatal(err)
		}

		defer func() {
			if closeErr := resolver.Close(); closeErr != nil {
				t.Error(closeErr)
			}
		}()

		input := floatTensor(t, []int64{2, 2}, []float32{1.0, 2.0, -0.5, 1.5})
		inputs := map[string]*Tensor{"features": input}

		cpuModel, err := LoadFile(context.Background(), "testdata/external/models/mlp.onnx", Options{ExternalData: resolver})
		if err != nil {
			t.Fatal(err)
		}

		defer func() { _ = cpuModel.Close() }()
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel, err := LoadFile(context.Background(), "testdata/external/models/mlp.onnx", Options{
			ExternalData: resolver,
			Execution:    ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		if err != nil {
			t.Fatal(err)
		}

		defer func() { _ = gpuModel.Close() }()
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sessStats, err := gpuSess.GPUStats()
		if err != nil || sessStats.DeviceOps == 0 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 {
			t.Fatalf("expected fully resident single-scope Metal execution on external mlp: stats=%+v err=%v", sessStats, err)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})
}

func TestMetalOperatorsAndResidentChainParity(t *testing.T) {
	requireMetal(t)
	graphBytes := buildResidentTransformerFFNLikeGraph(t, 64, 128, 256)
	indices := intTensor(t, []int64{4}, []int64{0, 17, -1, 63})
	residualVals := deterministicFloats(4*128, 101)
	gateVals := deterministicFloats(4*256, 202)
	inputs := map[string]*Tensor{
		"indices":  indices,
		"residual": floatTensor(t, []int64{4, 128}, residualVals),
		"scale":    floatTensor(t, []int64{4, 256}, gateVals),
	}

	cpuModel := loadedModel(t, graphBytes, Options{})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	precisions := []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 1e-4, 1e-4},
		{WeightFloat16, 1e-2, 1e-2},
		{WeightBFloat16, 5e-2, 5e-2},
	}

	for _, prec := range precisions {
		t.Run(prec.precision.String(), func(t *testing.T) {
			gpuModel := loadedModel(t, graphBytes, Options{
				Execution: ExecutionOptions{
					Device:          DeviceMetal,
					WeightPrecision: prec.precision,
				},
			})
			modelStats := gpuModel.GPUStats()
			if !modelStats.Active || modelStats.WeightTensors != 5 {
				t.Fatalf("unexpected model GPUStats: %+v", modelStats)
			}

			if prec.precision != WeightFloat32 {
				if modelStats.ReducedPrecisionTensors != 3 {
					t.Fatalf("expected 3 reduced-precision weights (embed, w1, w2), got %+v", modelStats)
				}

				if modelStats.WeightBytes >= modelStats.FP32EquivalentWeightBytes {
					t.Fatalf("expected reduced weight bytes, got %+v", modelStats)
				}
			}

			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			sessStats, statsErr := gpuSess.GPUStats()
			if statsErr != nil {
				t.Fatal(statsErr)
			}

			if sessStats.DeviceOps != 6 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 || sessStats.HostDownloads != 1 {
				t.Fatalf("expected single-scope resident chain (6 device ops, 0 fallback, 1 submit, 1 download), got %+v", sessStats)
			}

			dist := compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
			t.Logf("resident_chain (%s): weightBytes=%d (fp32=%d) actBufs=%d actBytes=%d p50=%.3e p95=%.3e p99=%.3e max=%.3e",
				prec.precision, modelStats.WeightBytes, modelStats.FP32EquivalentWeightBytes,
				sessStats.ActivationBuffers, sessStats.ActivationBytes,
				dist.p50, dist.p95, dist.p99, dist.maxAbs)
		})
	}
}

func TestMetalLifecycleConcurrencyAndDynamicBatch(t *testing.T) {
	requireMetal(t)
	graphBytes := buildResidentTransformerFFNLikeGraph(t, 32, 64, 128)
	model, err := LoadBytes(context.Background(), graphBytes, Options{
		Limits:    Limits{MaxSessions: 4},
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Create sessions, then close Model BEFORE sessions finish (ownership contract).
	sessions := make([]*Session, 3)
	for i := range sessions {
		if sessions[i], err = model.NewSession(); err != nil {
			t.Fatal(err)
		}
	}

	if err = model.Close(); err != nil {
		t.Fatal(err)
	}

	// Model.Close must be idempotent.
	if err = model.Close(); err != nil {
		t.Fatal(err)
	}

	cpuModel := loadedModel(t, graphBytes, Options{})
	cpuSess := modelSession(t, cpuModel)

	errs := make(chan error, len(sessions))
	for i, sess := range sessions {
		go func(worker int, s *Session) {
			defer func() {
				if closeErr := s.Close(); closeErr != nil {
					errs <- closeErr
				}
			}()

			// Dynamic batch sizes exercise metalCache reallocation across runs.
			for _, batch := range []int64{1, 5, 2} {
				rows := make([]int64, batch)
				for r := int64(0); r < batch; r++ {
					rows[r] = (r + int64(worker)*3) % 32
				}

				inputs := map[string]*Tensor{
					"indices":  intTensor(t, []int64{batch}, rows),
					"residual": floatTensor(t, []int64{batch, 64}, deterministicFloats(int(batch*64), worker+1)),
					"scale":    floatTensor(t, []int64{batch, 128}, deterministicFloats(int(batch*128), worker+10)),
				}

				if _, runErr := s.Run(context.Background(), inputs, RunOptions{}); runErr != nil {
					errs <- runErr
					return
				}
			}

			errs <- nil
		}(i, sess)
	}

	for range sessions {
		if workerErr := <-errs; workerErr != nil {
			t.Fatal(workerErr)
		}
	}

	// Verify CPU reference still works independently.
	checkInputs := map[string]*Tensor{
		"indices":  intTensor(t, []int64{1}, []int64{0}),
		"residual": floatTensor(t, []int64{1, 64}, deterministicFloats(64, 1)),
		"scale":    floatTensor(t, []int64{1, 128}, deterministicFloats(128, 10)),
	}
	if _, err = cpuSess.Run(context.Background(), checkInputs, RunOptions{}); err != nil {
		t.Fatal(err)
	}
}

func TestMetalCancellationAndOutOfBoundsGatherRecovery(t *testing.T) {
	requireMetal(t)
	graphBytes := buildResidentTransformerFFNLikeGraph(t, 16, 32, 64)
	model := loadedModel(t, graphBytes, Options{
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
	})
	sess := modelSession(t, model)

	validInputs := map[string]*Tensor{
		"indices":  intTensor(t, []int64{2}, []int64{0, -1}),
		"residual": floatTensor(t, []int64{2, 32}, deterministicFloats(64, 7)),
		"scale":    floatTensor(t, []int64{2, 64}, deterministicFloats(128, 9)),
	}

	// Canceled context before Run.
	canceledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if outputs, err := sess.Run(canceledCtx, validInputs, RunOptions{}); outputs != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got outputs=%v err=%v", outputs, err)
	}

	// Out-of-bounds Gather index must fail with ErrInvalidModel.
	badInputs := map[string]*Tensor{
		"indices":  intTensor(t, []int64{2}, []int64{0, 16}),
		"residual": validInputs["residual"],
		"scale":    validInputs["scale"],
	}
	if outputs, err := sess.Run(context.Background(), badInputs, RunOptions{}); outputs != nil || !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("expected ErrInvalidModel for OOB Gather, got outputs=%v err=%v", outputs, err)
	}

	// Session must recover cleanly after both failures.
	if outputs, err := sess.Run(context.Background(), validInputs, RunOptions{}); err != nil || len(outputs) != 1 {
		t.Fatalf("session recovery failed: outputs=%v err=%v", outputs, err)
	}
}

type errorDistribution struct {
	count  int
	p50    float64
	p95    float64
	p99    float64
	maxAbs float64
}

func compareOutputsAgainstCPU(t *testing.T, cpuOutputs, gpuOutputs []NamedTensor, atol, rtol float64) (dist errorDistribution) {
	t.Helper()
	if len(cpuOutputs) != len(gpuOutputs) {
		t.Fatalf("output count mismatch: cpu=%d gpu=%d", len(cpuOutputs), len(gpuOutputs))
	}

	var diffs []float64
	for index := range cpuOutputs {
		if cpuOutputs[index].Name != gpuOutputs[index].Name {
			t.Fatalf("output[%d] name mismatch: cpu=%q gpu=%q", index, cpuOutputs[index].Name, gpuOutputs[index].Name)
		}

		if !slices.Equal(cpuOutputs[index].Tensor.Shape(), gpuOutputs[index].Tensor.Shape()) {
			t.Fatalf("output[%d] shape mismatch: cpu=%v gpu=%v", index, cpuOutputs[index].Tensor.Shape(), gpuOutputs[index].Tensor.Shape())
		}

		cpuVals, err := cpuOutputs[index].Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}

		gpuVals, err := gpuOutputs[index].Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}

		for elem := range cpuVals {
			diff := math.Abs(float64(gpuVals[elem]) - float64(cpuVals[elem]))
			diffs = append(diffs, diff)
			limit := atol + rtol*math.Abs(float64(cpuVals[elem]))
			if math.IsNaN(diff) || diff > limit {
				t.Fatalf("output %q[%d] mismatch: cpu=%g gpu=%g absDiff=%g limit=%g",
					cpuOutputs[index].Name, elem, cpuVals[elem], gpuVals[elem], diff, limit)
			}
		}
	}

	return summarizeErrors(diffs)
}

func summarizeErrors(diffs []float64) (dist errorDistribution) {
	if len(diffs) == 0 {
		return dist
	}

	sorted := slices.Clone(diffs)
	slices.Sort(sorted)
	dist.count = len(sorted)
	dist.p50 = sorted[(len(sorted)-1)*50/100]
	dist.p95 = sorted[(len(sorted)-1)*95/100]
	dist.p99 = sorted[(len(sorted)-1)*99/100]
	dist.maxAbs = sorted[len(sorted)-1]
	return dist
}

func deterministicFloats(count, seed int) (out []float32) {
	out = make([]float32, count)
	state := uint64(seed*6364136223846793005 + 1442695040888963407)
	for i := range out {
		state = state*6364136223846793005 + 1442695040888963407
		unit := float64(state>>40) / float64(uint64(1)<<24)
		out[i] = float32((unit*2.0 - 1.0) * 0.25)
	}

	return out
}

func float32RawBytes(values []float32) (raw []byte) {
	raw = make([]byte, len(values)*4)
	for i, v := range values {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}

	return raw
}

func makeFloatInitializer(name string, shape []int64, values []float32) (out *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:     proto.String(name),
		DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
		Dims:     shape,
		RawData:  float32RawBytes(values),
	}
}

func makeDynamicFloatValueInfo(name, batchSymbol string, cols int64) (out *onnxpb.ValueInfoProto) {
	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
					Shape: &onnxpb.TensorShapeProto{
						Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: batchSymbol}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: cols}},
						},
					},
				},
			},
		},
	}
}

func makeDynamicInt64VectorValueInfo(name, batchSymbol string) (out *onnxpb.ValueInfoProto) {
	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(onnxpb.TensorProto_INT64)),
					Shape: &onnxpb.TensorShapeProto{
						Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: batchSymbol}},
						},
					},
				},
			},
		},
	}
}

// buildResidentTransformerFFNLikeGraph constructs a valid IR-8 opset-13 ONNX
// model exercising Gather -> Gemm(transB=1, bias) -> Mul -> Gemm(transB=1, bias) -> Add -> Identity.
func buildResidentTransformerFFNLikeGraph(tb testing.TB, vocab, hidden, ffn int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(13)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("resident_ffn_like"),
			Input: []*onnxpb.ValueInfoProto{
				makeDynamicInt64VectorValueInfo("indices", "batch"),
				makeDynamicFloatValueInfo("residual", "batch", hidden),
				makeDynamicFloatValueInfo("scale", "batch", ffn),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("output", "batch", hidden),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("embed_table", []int64{vocab, hidden}, deterministicFloats(int(vocab*hidden), 11)),
				makeFloatInitializer("w1", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 22)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 33)),
				makeFloatInitializer("w2", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 44)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 55)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("gather_embed"),
					OpType: proto.String("Gather"),
					Input:  []string{"embed_table", "indices"},
					Output: []string{"embedded"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
				{
					Name:   proto.String("up_proj"),
					OpType: proto.String("Gemm"),
					Input:  []string{"embedded", "w1", "b1"},
					Output: []string{"up"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("gate_mul"),
					OpType: proto.String("Mul"),
					Input:  []string{"up", "scale"},
					Output: []string{"gated"},
				},
				{
					Name:   proto.String("down_proj"),
					OpType: proto.String("Gemm"),
					Input:  []string{"gated", "w2", "b2"},
					Output: []string{"projected"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("residual_add"),
					OpType: proto.String("Add"),
					Input:  []string{"projected", "residual"},
					Output: []string{"summed"},
				},
				{
					Name:   proto.String("out_identity"),
					OpType: proto.String("Identity"),
					Input:  []string{"summed"},
					Output: []string{"output"},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

// buildHybridMLPONNXGraph constructs a valid IR-8 opset-13 ONNX model with
// Gemm(transB=1) -> Relu (CPU fallback) -> Gemm(transB=1) to measure hybrid boundary cost.
func buildHybridMLPONNXGraph(tb testing.TB, hidden, ffn int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(13)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("hybrid_mlp"),
			Input: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("features", "batch", hidden),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("output", "batch", hidden),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w1", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 61)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 62)),
				makeFloatInitializer("w2", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 63)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 64)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("fc1"),
					OpType: proto.String("Gemm"),
					Input:  []string{"features", "w1", "b1"},
					Output: []string{"h1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("relu"),
					OpType: proto.String("Relu"),
					Input:  []string{"h1"},
					Output: []string{"a1"},
				},
				{
					Name:   proto.String("fc2"),
					OpType: proto.String("Gemm"),
					Input:  []string{"a1", "w2", "b2"},
					Output: []string{"output"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func loadFixtureFile(path string) (data []byte, err error) {
	if data, err = os.ReadFile(path); err != nil {
		return nil, fmt.Errorf("read %q: %w", path, err)
	}

	return data, nil
}

func largeModelLimits() (out Limits) {
	return Limits{
		MaxModelBytes:       128 << 20,
		MaxLoadBytes:        2 << 30,
		MaxInitializerBytes: 256 << 20,
		MaxTensorBytes:      128 << 20,
		MaxLiveBytes:        512 << 20,
		MaxWorkspaceBytes:   256 << 20,
	}
}

func TestMetalUnitOperatorsParity(t *testing.T) {
	requireMetal(t)
	tests := []struct {
		name      string
		fixture   string
		deviceOps int
	}{
		{"gemm_00_full", "m1/gemm_00_full", 1},
		{"gemm_01_row", "m1/gemm_01_row", 1},
		{"gemm_10_full", "m1/gemm_10_full", 1},
		{"gemm_11_full", "m1/gemm_11_full", 1},
		{"gemm_00_scalar", "m1/gemm_00_scalar", 1},
		{"gemm_00_column", "m1/gemm_00_column", 1},
		{"gemm_beta_zero", "m1/gemm_beta_zero", 1},
		{"gemm_defaults", "m1/gemm_defaults", 1},
		{"add_matching", "m1/add_matching", 1},
		{"add_broadcast", "m1/add_broadcast", 1},
		{"sub_matching", "m1/sub_matching", 1},
		{"sub_broadcast", "m1/sub_broadcast", 1},
		{"mul_matching", "m1/mul_matching", 1},
		{"mul_broadcast", "m1/mul_broadcast", 1},
		{"div_matching", "m1/div_matching", 1},
		{"div_broadcast", "m1/div_broadcast", 1},
		{"relu_finite", "m1/relu_finite", 1},
		{"sigmoid_finite", "m1/sigmoid_finite", 1},
		{"tanh_finite", "m1/tanh_finite", 1},
		{"softmax_default", "m1/softmax_default", 1},
		{"softmax_axis_neg1", "m1/softmax_axis_-1", 1},
		{"softmax_axis_neg2", "m1/softmax_axis_-2", 1},
		{"softmax_axis_0", "m1/softmax_axis_0", 1},
		{"softmax_axis_1", "m1/softmax_axis_1", 1},
		{"matmul_batch", "m1/matmul_batch", 1},
		{"mlp_initializers", "m1/mlp_initializers", 2},
		{"residual", "m1/residual", 2},
	}

	for index, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data := modelFixture(t, tt.fixture)
			cpuModel := loadedModel(t, data, Options{})
			inputs := makeInputsForMetadata(t, cpuModel.Metadata().Inputs, index+1)
			cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuModel := loadedModel(t, data, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			sessStats, err := gpuSess.GPUStats()
			if err != nil {
				t.Fatal(err)
			}

			if sessStats.DeviceOps < tt.deviceOps || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 {
				t.Fatalf("expected fully resident single-scope execution (>=%d device ops, 0 fallback, 1 submit), got %+v", tt.deviceOps, sessStats)
			}

			compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
		})
	}
}

func TestMetalLargeGraphErrorDistributions(t *testing.T) {
	requireMetal(t)
	const (
		vocab  int64 = 4096
		hidden int64 = 1024
		ffn    int64 = 4096
	)

	residentGraph := buildResidentTransformerFFNLikeGraph(t, vocab, hidden, ffn)
	hybridGraph := buildHybridMLPONNXGraph(t, hidden, ffn)

	precisions := []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 1e-4, 1e-4},
		{WeightFloat16, 1.5e-2, 1.5e-2},
		{WeightBFloat16, 1e-1, 1e-1},
	}

	for _, batch := range []int64{1, 32} {
		rows := make([]int64, batch)
		for i := range rows {
			rows[i] = int64(i*7) % vocab
		}

		resInputs := map[string]*Tensor{
			"indices":  intTensor(t, []int64{batch}, rows),
			"residual": floatTensor(t, []int64{batch, hidden}, deterministicFloats(int(batch*hidden), 101)),
			"scale":    floatTensor(t, []int64{batch, ffn}, deterministicFloats(int(batch*ffn), 202)),
		}
		resCPUModel := loadedModel(t, residentGraph, Options{Limits: largeModelLimits()})
		resCPUOut, err := modelSession(t, resCPUModel).Run(context.Background(), resInputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		hybInputs := map[string]*Tensor{
			"features": floatTensor(t, []int64{batch, hidden}, deterministicFloats(int(batch*hidden), 303)),
		}
		hybCPUModel := loadedModel(t, hybridGraph, Options{Limits: largeModelLimits()})
		hybCPUOut, err := modelSession(t, hybCPUModel).Run(context.Background(), hybInputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, prec := range precisions {
			t.Run(fmt.Sprintf("ResidentFFN_M%d_%s", batch, prec.precision), func(t *testing.T) {
				gpuModel := loadedModel(t, residentGraph, Options{
					Limits:    largeModelLimits(),
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
				})
				gpuSess := modelSession(t, gpuModel)
				gpuOut, runErr := gpuSess.Run(context.Background(), resInputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				dist := compareOutputsAgainstCPU(t, resCPUOut, gpuOut, prec.atol, prec.rtol)
				mStats := gpuModel.GPUStats()
				sStats, _ := gpuSess.GPUStats()
				if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
					t.Fatalf("expected fully resident single-scope ResidentFFN, got %+v", sStats)
				}

				t.Logf("ResidentFFN M=%d %s: wtBytes=%d/%d actBytes=%d submits=%d n=%d p50=%.3e p95=%.3e p99=%.3e max=%.3e",
					batch, prec.precision, mStats.WeightBytes, mStats.FP32EquivalentWeightBytes,
					sStats.ActivationBytes, sStats.ScopeSubmits, dist.count, dist.p50, dist.p95, dist.p99, dist.maxAbs)
			})

			t.Run(fmt.Sprintf("HybridMLP_M%d_%s", batch, prec.precision), func(t *testing.T) {
				gpuModel := loadedModel(t, hybridGraph, Options{
					Limits:    largeModelLimits(),
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
				})
				gpuSess := modelSession(t, gpuModel)
				gpuOut, runErr := gpuSess.Run(context.Background(), hybInputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				dist := compareOutputsAgainstCPU(t, hybCPUOut, gpuOut, prec.atol, prec.rtol)
				mStats := gpuModel.GPUStats()
				sStats, _ := gpuSess.GPUStats()
				if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
					t.Fatalf("expected fully resident single-scope HybridMLP, got %+v", sStats)
				}

				t.Logf("HybridMLP M=%d %s: wtBytes=%d/%d actBytes=%d submits=%d n=%d p50=%.3e p95=%.3e p99=%.3e max=%.3e",
					batch, prec.precision, mStats.WeightBytes, mStats.FP32EquivalentWeightBytes,
					sStats.ActivationBytes, sStats.ScopeSubmits, dist.count, dist.p50, dist.p95, dist.p99, dist.maxAbs)
			})
		}
	}
}

func makeInputsForMetadata(t *testing.T, infos []ValueInfo, seed int) (inputs map[string]*Tensor) {
	t.Helper()
	inputs = make(map[string]*Tensor, len(infos))
	for i, info := range infos {
		if info.Defaulted {
			continue
		}

		shape := make([]int64, len(info.Dimensions))
		elements := int64(1)
		for axis, dim := range info.Dimensions {
			size := dim.Value
			if dim.Kind != FixedDimension {
				size = 2
			}

			shape[axis] = size
			elements *= size
		}

		if info.DataType == Float32 {
			inputs[info.Name] = floatTensor(t, shape, deterministicFloats(int(elements), seed*31+i))
		} else {
			vals := make([]int64, elements)
			inputs[info.Name] = intTensor(t, shape, vals)
		}
	}

	return inputs
}

func TestMetalM2M3AndNormalizationFixturesParity(t *testing.T) {
	requireMetal(t)
	runSuite := func(t *testing.T, cases []conformanceCase, requireResident map[string]bool) {
		t.Helper()
		for _, fixture := range cases {
			t.Run(fixture.Name, func(t *testing.T) {
				data, err := fixture.Model.read()
				if err != nil {
					t.Fatal(err)
				}

				inputs, err := fixture.readInputs()
				if err != nil {
					t.Fatal(err)
				}

				gpuModel := loadedModel(t, data, Options{
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
				})
				gpuSess := modelSession(t, gpuModel)
				gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				if err = fixture.compareOutputs(gpuOutputs); err != nil {
					t.Fatalf("Metal vs reference: %v", err)
				}

				if requireResident[fixture.Name] {
					sessStats, statsErr := gpuSess.GPUStats()
					if statsErr != nil || sessStats.DeviceOps == 0 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 {
						t.Fatalf("expected fully resident single-scope execution for %s, got stats=%+v err=%v", fixture.Name, sessStats, statsErr)
					}
				}
			})
		}
	}

	t.Run("m2", func(t *testing.T) {
		runSuite(t, readM2Cases(t), map[string]bool{
			"transpose_default_float32":  true,
			"transpose_explicit_float32": true,
		})
	})

	t.Run("m3", func(t *testing.T) {
		runSuite(t, readM3Cases(t), map[string]bool{
			"cnn":               true,
			"conv_default_bias": true,
			"bn_rank4_default":  true,
			"max_default":       true,
			"average_default":   true,
			"global_default":    true,
		})
	})

	t.Run("normalization", func(t *testing.T) {
		runSuite(t, readNormalizationCases(t), nil)
	})
}

func TestMetalLayerNormalizationParity(t *testing.T) {
	requireMetal(t)
	for _, withBias := range []bool{false, true} {
		name := "no_bias"
		if withBias {
			name = "with_bias"
		}

		t.Run(name, func(t *testing.T) {
			graphBytes := buildLayerNormGraph(t, 256, withBias)
			input := floatTensor(t, []int64{3, 5, 256}, deterministicFloats(3*5*256, 701))
			inputs := map[string]*Tensor{"x": input}

			cpuModel := loadedModel(t, graphBytes, Options{})
			cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			precisions := []struct {
				precision WeightPrecision
				atol      float64
				rtol      float64
			}{
				{WeightFloat32, 1e-5, 1e-5},
				{WeightFloat16, 2e-3, 2e-3},
				{WeightBFloat16, 1.5e-2, 1.5e-2},
			}

			for _, prec := range precisions {
				t.Run(prec.precision.String(), func(t *testing.T) {
					gpuModel := loadedModel(t, graphBytes, Options{
						Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
					})
					mStats := gpuModel.GPUStats()
					expectedReduced := 1
					if withBias {
						expectedReduced = 2
					}

					if prec.precision != WeightFloat32 && mStats.ReducedPrecisionTensors != expectedReduced {
						t.Fatalf("expected %d reduced-precision LayerNorm params, got %+v", expectedReduced, mStats)
					}

					gpuSess := modelSession(t, gpuModel)
					gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					sStats, statsErr := gpuSess.GPUStats()
					if statsErr != nil || sStats.DeviceOps != 1 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
						t.Fatalf("expected resident single-scope LayerNorm, got stats=%+v err=%v", sStats, statsErr)
					}

					compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
				})
			}
		})
	}
}

func TestMetalBatchedMatMulAndTransposeParity(t *testing.T) {
	requireMetal(t)
	graphBytes := buildBatchedMatMulTransposeGraph(t, 2, 4, 8, 16)
	q := floatTensor(t, []int64{2, 8, 4, 16}, deterministicFloats(2*8*4*16, 801))
	k := floatTensor(t, []int64{2, 8, 4, 16}, deterministicFloats(2*8*4*16, 802))
	inputs := map[string]*Tensor{"q": q, "k": k}

	cpuModel := loadedModel(t, graphBytes, Options{})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for _, prec := range []struct {
		precision WeightPrecision
		atol      float64
	}{
		{WeightFloat32, 1e-4},
		{WeightFloat16, 5e-3},
		{WeightBFloat16, 3e-2},
	} {
		t.Run(prec.precision.String(), func(t *testing.T) {
			gpuModel := loadedModel(t, graphBytes, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			sStats, statsErr := gpuSess.GPUStats()
			if statsErr != nil || sStats.DeviceOps != 5 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
				t.Fatalf("expected 5 resident device ops in 1 scope, got stats=%+v err=%v", sStats, statsErr)
			}

			compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.atol)
		})
	}
}

func TestMetalZeroCopyShapeViewsAndLifecycle(t *testing.T) {
	requireMetal(t)
	graphBytes := buildZeroCopyShapeViewChainGraph(t, 16, 32)

	cpuModel := loadedModel(t, graphBytes, Options{})
	cpuSess := modelSession(t, cpuModel)

	gpuModel, err := LoadBytes(context.Background(), graphBytes, Options{
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
	})
	if err != nil {
		t.Fatal(err)
	}

	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		_ = gpuModel.Close()
		t.Fatal(err)
	}

	// Run multiple dynamic batch sizes to exercise view creation, reuse, and cleanup.
	for _, batch := range []int64{1, 4, 2, 3} {
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{batch, 16}, deterministicFloats(int(batch*16), int(900+batch))),
		}
		cpuOutputs, cpuErr := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if cpuErr != nil {
			t.Fatal(cpuErr)
		}

		gpuOutputs, gpuErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if gpuErr != nil {
			t.Fatal(gpuErr)
		}

		sStats, statsErr := gpuSess.GPUStats()
		if statsErr != nil || sStats.DeviceOps != 6 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 || sStats.HostUploads != 1 || sStats.HostDownloads != 1 {
			t.Fatalf("batch=%d: expected 6 device ops (2 Gemm + 4 zero-copy views), 0 fallback, 1 submit, 1 upload, 1 download; got stats=%+v err=%v", batch, sStats, statsErr)
		}

		// Verify zero-copy views allocate no activation buffers of their own:
		// only input upload + Gemm1 (in-place AddRowVector) + Gemm2 (in-place AddRowVector) = 3 buffers.
		if sStats.ActivationBuffers != 3 {
			t.Fatalf("batch=%d: expected 3 cached activation buffers (0 for views), got %+v", batch, sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	}

	// Closing session then model must succeed cleanly (Device.Close returns ErrBusy if any view leaked).
	if err = gpuSess.Close(); err != nil {
		t.Fatalf("Session.Close failed (possible leaked view): %v", err)
	}

	if err = gpuModel.Close(); err != nil {
		t.Fatalf("Model.Close failed (possible leaked view): %v", err)
	}
}

func TestMetalTransformerEncoderBlockParity(t *testing.T) {
	requireMetal(t)
	const (
		batch   int64 = 2
		seqLen  int64 = 16
		heads   int64 = 4
		headDim int64 = 32
		hidden  int64 = heads * headDim
		ffn     int64 = hidden * 4
	)

	graphBytes := buildTransformerEncoderBlockGraph(t, batch, seqLen, heads, headDim, ffn)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 1201)),
	}

	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	precisions := []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 1e-4, 1e-4},
		{WeightFloat16, 1.5e-2, 1.5e-2},
		{WeightBFloat16, 1e-1, 1e-1},
	}

	for _, prec := range precisions {
		t.Run(prec.precision.String(), func(t *testing.T) {
			gpuModel := loadedModel(t, graphBytes, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			mStats := gpuModel.GPUStats()
			sStats, statsErr := gpuSess.GPUStats()
			if statsErr != nil {
				t.Fatal(statsErr)
			}

			if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 || sStats.HostDownloads != 1 {
				t.Fatalf("expected fully resident single-scope Transformer block, got %+v", sStats)
			}

			dist := compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
			t.Logf("TransformerBlock (%s): deviceOps=%d wtBytes=%d/%d actBufs=%d actBytes=%d submits=%d p50=%.3e p95=%.3e p99=%.3e max=%.3e",
				prec.precision, sStats.DeviceOps, mStats.WeightBytes, mStats.FP32EquivalentWeightBytes,
				sStats.ActivationBuffers, sStats.ActivationBytes, sStats.ScopeSubmits,
				dist.p50, dist.p95, dist.p99, dist.maxAbs)
		})
	}
}

func makeInt64Initializer(name string, shape []int64, values []int64) (out *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(int32(onnxpb.TensorProto_INT64)),
		Dims:      shape,
		Int64Data: values,
	}
}

func makeFixedFloatValueInfo(name string, dims []int64) (out *onnxpb.ValueInfoProto) {
	protoDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		protoDims[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
					Shape:    &onnxpb.TensorShapeProto{Dim: protoDims},
				},
			},
		},
	}
}

func buildLayerNormGraph(tb testing.TB, width int64, withBias bool) (data []byte) {
	tb.Helper()
	inits := []*onnxpb.TensorProto{
		makeFloatInitializer("scale", []int64{width}, deterministicFloats(int(width), 711)),
	}
	nodeInputs := []string{"x", "scale"}
	if withBias {
		inits = append(inits, makeFloatInitializer("bias", []int64{width}, deterministicFloats(int(width), 712)))
		nodeInputs = append(nodeInputs, "bias")
	}

	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(17)},
		},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("layernorm_test"),
			Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{3, 5, width})},
			Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{3, 5, width})},
			Initializer: inits,
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("ln"),
					OpType: proto.String("LayerNormalization"),
					Input:  nodeInputs,
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildBatchedMatMulTransposeGraph(tb testing.TB, batch, heads, seqLen, headDim int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(13)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("batched_matmul_transpose"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("q", []int64{batch, seqLen, heads, headDim}),
				makeFixedFloatValueInfo("k", []int64{batch, seqLen, heads, headDim}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("out", []int64{batch, heads, seqLen, headDim}),
			},
			Initializer: []*onnxpb.TensorProto{
				// Shared [seqLen, headDim] weight broadcast across [batch, heads].
				makeFloatInitializer("proj", []int64{seqLen, headDim}, deterministicFloats(int(seqLen*headDim), 811)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("q_t"),
					OpType: proto.String("Transpose"),
					Input:  []string{"q"},
					Output: []string{"qt"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}},
					},
				},
				{
					Name:   proto.String("k_t"),
					OpType: proto.String("Transpose"),
					Input:  []string{"k"},
					Output: []string{"kt"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}},
					},
				},
				{
					Name:   proto.String("scores_mm"),
					OpType: proto.String("MatMul"),
					Input:  []string{"qt", "kt"},
					Output: []string{"scores"},
				},
				{
					Name:   proto.String("scores_sm"),
					OpType: proto.String("Softmax"),
					Input:  []string{"scores"},
					Output: []string{"probs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
					},
				},
				{
					Name:   proto.String("proj_mm"),
					OpType: proto.String("MatMul"),
					Input:  []string{"probs", "proj"},
					Output: []string{"out"},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildZeroCopyShapeViewChainGraph(tb testing.TB, inDim, hiddenDim int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(13)},
		},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("zero_copy_shape_views"),
			Input:  []*onnxpb.ValueInfoProto{makeDynamicFloatValueInfo("x", "batch", inDim)},
			Output: []*onnxpb.ValueInfoProto{makeDynamicFloatValueInfo("y", "batch", inDim)},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w1", []int64{hiddenDim, inDim}, deterministicFloats(int(hiddenDim*inDim), 911)),
				makeFloatInitializer("b1", []int64{hiddenDim}, deterministicFloats(int(hiddenDim), 912)),
				makeFloatInitializer("w2", []int64{inDim, hiddenDim}, deterministicFloats(int(inDim*hiddenDim), 913)),
				makeFloatInitializer("b2", []int64{inDim}, deterministicFloats(int(inDim), 914)),
				makeInt64Initializer("unsq_axes", []int64{1}, []int64{1}),
				makeInt64Initializer("reshape_3d", []int64{3}, []int64{0, 1, hiddenDim}),
				makeInt64Initializer("sq_axes", []int64{1}, []int64{1}),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("fc1"),
					OpType: proto.String("Gemm"),
					Input:  []string{"x", "w1", "b1"},
					Output: []string{"h1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("unsq"),
					OpType: proto.String("Unsqueeze"),
					Input:  []string{"h1", "unsq_axes"},
					Output: []string{"h2"},
				},
				{
					Name:   proto.String("resh"),
					OpType: proto.String("Reshape"),
					Input:  []string{"h2", "reshape_3d"},
					Output: []string{"h3"},
				},
				{
					Name:   proto.String("sq"),
					OpType: proto.String("Squeeze"),
					Input:  []string{"h3", "sq_axes"},
					Output: []string{"h4"},
				},
				{
					Name:   proto.String("flat"),
					OpType: proto.String("Flatten"),
					Input:  []string{"h4"},
					Output: []string{"h5"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("fc2"),
					OpType: proto.String("Gemm"),
					Input:  []string{"h5", "w2", "b2"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

// buildTransformerEncoderBlockGraph constructs a complete opset-17 ONNX
// Transformer encoder block (Pre-LN Multi-Head Self-Attention + Pre-LN FFN)
// that executes 100% GPU-resident in one gpu.Scope.
func buildTransformerEncoderBlockGraph(tb testing.TB, batch, seqLen, heads, headDim, ffn int64) (data []byte) {
	tb.Helper()
	hidden := heads * headDim
	invSqrtD := float32(1.0 / math.Sqrt(float64(headDim)))

	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(17)},
		},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("transformer_encoder_block"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seqLen, hidden})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, seqLen, hidden})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("ln1_w", []int64{hidden}, deterministicFloats(int(hidden), 1001)),
				makeFloatInitializer("ln1_b", []int64{hidden}, deterministicFloats(int(hidden), 1002)),
				makeFloatInitializer("wq", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 1003)),
				makeFloatInitializer("bq", []int64{hidden}, deterministicFloats(int(hidden), 1004)),
				makeFloatInitializer("wk", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 1005)),
				makeFloatInitializer("bk", []int64{hidden}, deterministicFloats(int(hidden), 1006)),
				makeFloatInitializer("wv", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 1007)),
				makeFloatInitializer("bv", []int64{hidden}, deterministicFloats(int(hidden), 1008)),
				makeFloatInitializer("wo", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 1009)),
				makeFloatInitializer("bo", []int64{hidden}, deterministicFloats(int(hidden), 1010)),
				makeFloatInitializer("attn_scale", nil, []float32{invSqrtD}),
				makeInt64Initializer("split_heads_shape", []int64{4}, []int64{batch, seqLen, heads, headDim}),
				makeInt64Initializer("merge_heads_shape", []int64{3}, []int64{batch, seqLen, hidden}),
				makeFloatInitializer("ln2_w", []int64{hidden}, deterministicFloats(int(hidden), 1011)),
				makeFloatInitializer("ln2_b", []int64{hidden}, deterministicFloats(int(hidden), 1012)),
				makeFloatInitializer("w1", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 1013)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 1014)),
				makeFloatInitializer("w2", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 1015)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 1016)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("ln1"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"x", "ln1_w", "ln1_b"},
					Output: []string{"n1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				{Name: proto.String("q_mm"), OpType: proto.String("MatMul"), Input: []string{"n1", "wq"}, Output: []string{"q_lin"}},
				{Name: proto.String("q_add"), OpType: proto.String("Add"), Input: []string{"q_lin", "bq"}, Output: []string{"q_b"}},
				{Name: proto.String("q_resh"), OpType: proto.String("Reshape"), Input: []string{"q_b", "split_heads_shape"}, Output: []string{"q_4d"}},
				{
					Name: proto.String("q_tr"), OpType: proto.String("Transpose"), Input: []string{"q_4d"}, Output: []string{"q_h"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{Name: proto.String("k_mm"), OpType: proto.String("MatMul"), Input: []string{"n1", "wk"}, Output: []string{"k_lin"}},
				{Name: proto.String("k_add"), OpType: proto.String("Add"), Input: []string{"k_lin", "bk"}, Output: []string{"k_b"}},
				{Name: proto.String("k_resh"), OpType: proto.String("Reshape"), Input: []string{"k_b", "split_heads_shape"}, Output: []string{"k_4d"}},
				{
					Name: proto.String("k_tr"), OpType: proto.String("Transpose"), Input: []string{"k_4d"}, Output: []string{"k_h_t"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}}},
				},
				{Name: proto.String("v_mm"), OpType: proto.String("MatMul"), Input: []string{"n1", "wv"}, Output: []string{"v_lin"}},
				{Name: proto.String("v_add"), OpType: proto.String("Add"), Input: []string{"v_lin", "bv"}, Output: []string{"v_b"}},
				{Name: proto.String("v_resh"), OpType: proto.String("Reshape"), Input: []string{"v_b", "split_heads_shape"}, Output: []string{"v_4d"}},
				{
					Name: proto.String("v_tr"), OpType: proto.String("Transpose"), Input: []string{"v_4d"}, Output: []string{"v_h"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{Name: proto.String("scores_mm"), OpType: proto.String("MatMul"), Input: []string{"q_h", "k_h_t"}, Output: []string{"scores"}},
				{Name: proto.String("scores_scale"), OpType: proto.String("Mul"), Input: []string{"scores", "attn_scale"}, Output: []string{"scaled_scores"}},
				{
					Name: proto.String("scores_sm"), OpType: proto.String("Softmax"), Input: []string{"scaled_scores"}, Output: []string{"probs"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
				},
				{Name: proto.String("ctx_mm"), OpType: proto.String("MatMul"), Input: []string{"probs", "v_h"}, Output: []string{"ctx_h"}},
				{
					Name: proto.String("ctx_tr"), OpType: proto.String("Transpose"), Input: []string{"ctx_h"}, Output: []string{"ctx_t"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{Name: proto.String("ctx_resh"), OpType: proto.String("Reshape"), Input: []string{"ctx_t", "merge_heads_shape"}, Output: []string{"ctx"}},
				{Name: proto.String("o_mm"), OpType: proto.String("MatMul"), Input: []string{"ctx", "wo"}, Output: []string{"o_lin"}},
				{Name: proto.String("o_add"), OpType: proto.String("Add"), Input: []string{"o_lin", "bo"}, Output: []string{"attn_out"}},
				{Name: proto.String("res1"), OpType: proto.String("Add"), Input: []string{"x", "attn_out"}, Output: []string{"h1"}},
				{
					Name:   proto.String("ln2"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"h1", "ln2_w", "ln2_b"},
					Output: []string{"n2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				{Name: proto.String("ffn1_mm"), OpType: proto.String("MatMul"), Input: []string{"n2", "w1"}, Output: []string{"f1_lin"}},
				{Name: proto.String("ffn1_add"), OpType: proto.String("Add"), Input: []string{"f1_lin", "b1"}, Output: []string{"f1"}},
				{Name: proto.String("ffn_relu"), OpType: proto.String("Relu"), Input: []string{"f1"}, Output: []string{"f1_act"}},
				{Name: proto.String("ffn2_mm"), OpType: proto.String("MatMul"), Input: []string{"f1_act", "w2"}, Output: []string{"f2_lin"}},
				{Name: proto.String("ffn2_add"), OpType: proto.String("Add"), Input: []string{"f2_lin", "b2"}, Output: []string{"ffn_out"}},
				{Name: proto.String("res2"), OpType: proto.String("Add"), Input: []string{"h1", "ffn_out"}, Output: []string{"y"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func TestMetalConv2DParity(t *testing.T) {
	requireMetal(t)
	type testcase struct {
		name      string
		precision WeightPrecision
		atol      float64
		rtol      float64
		withBias  bool
		groups    int64
		dilations []int64
		autoPad   string
		inShape   []int64
		wShape    []int64
	}

	tests := []testcase{
		{
			name: "fp32_grouped_dilated_bias", precision: WeightFloat32, atol: 1e-5, rtol: 1e-4,
			withBias: true, groups: 2, dilations: []int64{2, 2}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 7, 7}, wShape: []int64{6, 2, 3, 3},
		},
		{
			name: "fp16_valid_no_bias", precision: WeightFloat16, atol: 5e-2, rtol: 5e-2,
			withBias: false, groups: 1, dilations: []int64{1, 1}, autoPad: "VALID",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
		{
			name: "bf16_same_bias", precision: WeightBFloat16, atol: 1e-1, rtol: 1e-1,
			withBias: true, groups: 1, dilations: []int64{1, 1}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wCount := int(tt.wShape[0] * tt.wShape[1] * tt.wShape[2] * tt.wShape[3])
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tt.wShape, deterministicFloats(wCount, 401)),
			}

			inputs := []string{"x", "w"}
			if tt.withBias {
				inits = append(inits, makeFloatInitializer("b", []int64{tt.wShape[0]}, deterministicFloats(int(tt.wShape[0]), 402)))
				inputs = append(inputs, "b")
			}

			model := &onnxpb.ModelProto{
				IrVersion:    proto.Int64(8),
				ProducerName: proto.String("onnx-gpu-test"),
				OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("conv_test"),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tt.inShape)},
					Output:      []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{
							Name:   proto.String("conv"),
							OpType: proto.String("Conv"),
							Input:  inputs,
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tt.autoPad)},
								{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tt.dilations},
								{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.groups)},
							},
						},
					},
				},
			}

			data, err := proto.Marshal(model)
			if err != nil {
				t.Fatal(err)
			}

			inCount := int(tt.inShape[0] * tt.inShape[1] * tt.inShape[2] * tt.inShape[3])
			x, err := NewFloat32(tt.inShape, deterministicFloats(inCount, 403))
			if err != nil {
				t.Fatal(err)
			}

			runInputs := map[string]*Tensor{"x": x}
			cpuModel := loadedModel(t, data, Options{})
			cpuSess := modelSession(t, cpuModel)
			cpuOut, err := cpuSess.Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuModel := loadedModel(t, data, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tt.precision},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOut, err := gpuSess.Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tt.atol, tt.rtol)
			sessStats, err := gpuSess.GPUStats()
			if err != nil || sessStats.DeviceOps != 1 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 {
				t.Fatalf("unexpected GPUStats: %+v err=%v", sessStats, err)
			}
		})
	}
}

func TestMetalBatchNormAndPoolingParity(t *testing.T) {
	requireMetal(t)
	bn2Model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("bn_rank2"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{3, 4})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{3, 4})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("scale", []int64{4}, []float32{1.2, 0.8, 1.5, 0.5}),
				makeFloatInitializer("bias", []int64{4}, []float32{0.1, -0.2, 0.3, -0.4}),
				makeFloatInitializer("mean", []int64{4}, []float32{0.5, -0.5, 1.0, -1.0}),
				makeFloatInitializer("var", []int64{4}, []float32{0.25, 1.0, 2.0, 0.5}),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("bn"),
					OpType: proto.String("BatchNormalization"),
					Input:  []string{"x", "scale", "bias", "mean", "var"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0)},
					},
				},
			},
		},
	}

	bn2Data, err := proto.Marshal(bn2Model)
	if err != nil {
		t.Fatal(err)
	}

	x2, err := NewFloat32([]int64{3, 4}, deterministicFloats(12, 501))
	if err != nil {
		t.Fatal(err)
	}

	cpuBN2 := loadedModel(t, bn2Data, Options{})
	cpuBN2Out, err := modelSession(t, cpuBN2).Run(context.Background(), map[string]*Tensor{"x": x2}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuBN2 := loadedModel(t, bn2Data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
	gpuBN2Sess := modelSession(t, gpuBN2)
	gpuBN2Out, err := gpuBN2Sess.Run(context.Background(), map[string]*Tensor{"x": x2}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	compareOutputsAgainstCPU(t, cpuBN2Out, gpuBN2Out, 1e-5, 1e-4)
	if stats, statsErr := gpuBN2Sess.GPUStats(); statsErr != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
		t.Fatalf("unexpected rank-2 BN stats: %+v err=%v", stats, statsErr)
	}

	poolModel := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("pool_chain"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 3, 9, 9})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 3, 1, 1})},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("mp"),
					OpType: proto.String("MaxPool"),
					Input:  []string{"x"},
					Output: []string{"p1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{3, 3}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
					},
				},
				{
					Name:   proto.String("ap"),
					OpType: proto.String("AveragePool"),
					Input:  []string{"p1"},
					Output: []string{"p2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						{Name: proto.String("ceil_mode"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						{Name: proto.String("count_include_pad"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("gap"),
					OpType: proto.String("GlobalAveragePool"),
					Input:  []string{"p2"},
					Output: []string{"y"},
				},
			},
		},
	}

	poolData, err := proto.Marshal(poolModel)
	if err != nil {
		t.Fatal(err)
	}

	x4, err := NewFloat32([]int64{2, 3, 9, 9}, deterministicFloats(2*3*9*9, 502))
	if err != nil {
		t.Fatal(err)
	}

	cpuPool := loadedModel(t, poolData, Options{})
	cpuPoolOut, err := modelSession(t, cpuPool).Run(context.Background(), map[string]*Tensor{"x": x4}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuPool := loadedModel(t, poolData, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
	gpuPoolSess := modelSession(t, gpuPool)
	gpuPoolOut, err := gpuPoolSess.Run(context.Background(), map[string]*Tensor{"x": x4}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	compareOutputsAgainstCPU(t, cpuPoolOut, gpuPoolOut, 1e-5, 1e-4)
	if stats, statsErr := gpuPoolSess.GPUStats(); statsErr != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
		t.Fatalf("unexpected pool chain stats: %+v err=%v", stats, statsErr)
	}
}

func TestMetalConcatAndResNetBottleneckParity(t *testing.T) {
	requireMetal(t)
	graph := buildResNetBottleneckConcatGraph(t, 2, 16, 12, 12)
	x, err := NewFloat32([]int64{2, 16, 12, 12}, deterministicFloats(2*16*12*12, 601))
	if err != nil {
		t.Fatal(err)
	}

	inputs := map[string]*Tensor{"x": x}
	cpuModel := loadedModel(t, graph, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name      string
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{"float32", WeightFloat32, 1e-4, 1e-3},
		{"float16", WeightFloat16, 5e-2, 5e-2},
		{"bfloat16", WeightBFloat16, 1e-1, 1e-1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gpuModel := loadedModel(t, graph, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tc.precision},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, tc.atol, tc.rtol)
			sessStats, err := gpuSess.GPUStats()
			// 16 total ops minus 3 folded BatchNormalization steps = 13 GPU dispatches.
			if err != nil || sessStats.DeviceOps != 13 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 || sessStats.HostDownloads != 1 {
				t.Fatalf("unexpected ResNet+Concat stats (%s): %+v err=%v", tc.name, sessStats, err)
			}

			modelStats := gpuModel.GPUStats()
			// 3 folded (weight, bias) pairs + fc_w + fc_b = 8 uploaded weight tensors
			// (12 unused original BN parameter tensors are not uploaded).
			if modelStats.WeightTensors != 8 {
				t.Fatalf("unexpected ResNet+Concat WeightTensors (%s): got %d, want 8 (%+v)", tc.name, modelStats.WeightTensors, modelStats)
			}
		})
	}
}

func TestMetalConvBatchNormFoldingParity(t *testing.T) {
	requireMetal(t)
	type testcase struct {
		name      string
		precision WeightPrecision
		atol      float64
		rtol      float64
		withBias  bool
		groups    int64
		dilations []int64
		autoPad   string
		inShape   []int64
		wShape    []int64
	}

	tests := []testcase{
		{
			name: "fp32_with_bias", precision: WeightFloat32, atol: 1e-5, rtol: 1e-4,
			withBias: true, groups: 1, dilations: []int64{1, 1}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
		{
			name: "fp32_without_bias", precision: WeightFloat32, atol: 1e-5, rtol: 1e-4,
			withBias: false, groups: 1, dilations: []int64{1, 1}, autoPad: "VALID",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
		{
			name: "fp32_grouped_dilated_with_bias", precision: WeightFloat32, atol: 1e-5, rtol: 1e-4,
			withBias: true, groups: 2, dilations: []int64{2, 2}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 7, 7}, wShape: []int64{6, 2, 3, 3},
		},
		{
			name: "fp16_with_bias", precision: WeightFloat16, atol: 5e-2, rtol: 5e-2,
			withBias: true, groups: 1, dilations: []int64{1, 1}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
		{
			name: "fp16_grouped_without_bias", precision: WeightFloat16, atol: 5e-2, rtol: 5e-2,
			withBias: false, groups: 2, dilations: []int64{2, 2}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 7, 7}, wShape: []int64{6, 2, 3, 3},
		},
		{
			name: "bf16_with_bias", precision: WeightBFloat16, atol: 1e-1, rtol: 1e-1,
			withBias: true, groups: 1, dilations: []int64{1, 1}, autoPad: "SAME_UPPER",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
		{
			name: "bf16_without_bias", precision: WeightBFloat16, atol: 1e-1, rtol: 1e-1,
			withBias: false, groups: 1, dilations: []int64{1, 1}, autoPad: "VALID",
			inShape: []int64{2, 4, 8, 8}, wShape: []int64{6, 4, 3, 3},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			outCh := tt.wShape[0]
			wCount := int(tt.wShape[0] * tt.wShape[1] * tt.wShape[2] * tt.wShape[3])
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tt.wShape, deterministicFloats(wCount, 901)),
				makeFloatInitializer("bn_s", []int64{outCh}, deterministicFloats(int(outCh), 902)),
				makeFloatInitializer("bn_b", []int64{outCh}, deterministicFloats(int(outCh), 903)),
				makeFloatInitializer("bn_m", []int64{outCh}, deterministicFloats(int(outCh), 904)),
				makeFloatInitializer("bn_v", []int64{outCh}, positiveFloats(int(outCh), 905)),
			}

			convInputs := []string{"x", "w"}
			if tt.withBias {
				inits = append(inits, makeFloatInitializer("b", []int64{outCh}, deterministicFloats(int(outCh), 906)))
				convInputs = append(convInputs, "b")
			}

			model := &onnxpb.ModelProto{
				IrVersion:    proto.Int64(8),
				ProducerName: proto.String("onnx-gpu-test"),
				OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("conv_bn_folded"),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tt.inShape)},
					Output:      []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{
							Name:   proto.String("conv"),
							OpType: proto.String("Conv"),
							Input:  convInputs,
							Output: []string{"c_out"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tt.autoPad)},
								{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tt.dilations},
								{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.groups)},
							},
						},
						{
							Name:   proto.String("bn"),
							OpType: proto.String("BatchNormalization"),
							Input:  []string{"c_out", "bn_s", "bn_b", "bn_m", "bn_v"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
							},
						},
					},
				},
			}

			data, err := proto.Marshal(model)
			if err != nil {
				t.Fatal(err)
			}

			inCount := int(tt.inShape[0] * tt.inShape[1] * tt.inShape[2] * tt.inShape[3])
			x, err := NewFloat32(tt.inShape, deterministicFloats(inCount, 907))
			if err != nil {
				t.Fatal(err)
			}

			runInputs := map[string]*Tensor{"x": x}
			cpuModel := loadedModel(t, data, Options{})
			cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuModel := loadedModel(t, data, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tt.precision},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOut, err := gpuSess.Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tt.atol, tt.rtol)
			sessStats, err := gpuSess.GPUStats()
			if err != nil || sessStats.DeviceOps != 1 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 || sessStats.HostDownloads != 1 {
				t.Fatalf("unexpected folded Conv+BN stats: %+v err=%v", sessStats, err)
			}

			modelStats := gpuModel.GPUStats()
			if modelStats.WeightTensors != 2 {
				t.Fatalf("expected only 2 folded weight tensors (W, B), got %d (%+v)", modelStats.WeightTensors, modelStats)
			}
		})
	}
}

func TestMetalConvBatchNormFoldingSafety(t *testing.T) {
	requireMetal(t)
	inShape := []int64{1, 4, 6, 6}
	wShape := []int64{4, 4, 3, 3}
	xVals := deterministicFloats(int(inShape[0]*inShape[1]*inShape[2]*inShape[3]), 951)
	x, err := NewFloat32(inShape, xVals)
	if err != nil {
		t.Fatal(err)
	}

	baseInits := func() []*onnxpb.TensorProto {
		return []*onnxpb.TensorProto{
			makeFloatInitializer("w", wShape, deterministicFloats(4*4*3*3, 952)),
			makeFloatInitializer("b", []int64{4}, deterministicFloats(4, 953)),
			makeFloatInitializer("bn_s", []int64{4}, deterministicFloats(4, 954)),
			makeFloatInitializer("bn_b", []int64{4}, deterministicFloats(4, 955)),
			makeFloatInitializer("bn_m", []int64{4}, deterministicFloats(4, 956)),
			makeFloatInitializer("bn_v", []int64{4}, positiveFloats(4, 957)),
		}
	}

	t.Run("conv_output_is_graph_output", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:    proto.Int64(8),
			ProducerName: proto.String("onnx-gpu-test"),
			OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name:  proto.String("conv_graph_output"),
				Input: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", inShape)},
				Output: []*onnxpb.ValueInfoProto{
					{Name: proto.String("c_out"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}},
					{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}},
				},
				Initializer: baseInits(),
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("conv"),
						OpType: proto.String("Conv"),
						Input:  []string{"x", "w", "b"},
						Output: []string{"c_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						},
					},
					{
						Name:   proto.String("bn"),
						OpType: proto.String("BatchNormalization"),
						Input:  []string{"c_out", "bn_s", "bn_b", "bn_m", "bn_v"},
						Output: []string{"y"},
					},
				},
			},
		}

		data, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		runInputs := map[string]*Tensor{"x": x}
		cpuOut, runErr := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, runErr := gpuSess.Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-4)
		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("expected unfolded Conv+BN (DeviceOps=2) when Conv output is graph output, got %+v err=%v", stats, statsErr)
		}
	})

	t.Run("conv_output_multiple_consumers", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:    proto.Int64(8),
			ProducerName: proto.String("onnx-gpu-test"),
			OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name:        proto.String("conv_skip_before_bn"),
				Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", inShape)},
				Output:      []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
				Initializer: baseInits(),
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("conv"),
						OpType: proto.String("Conv"),
						Input:  []string{"x", "w", "b"},
						Output: []string{"c_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						},
					},
					{
						Name:   proto.String("bn"),
						OpType: proto.String("BatchNormalization"),
						Input:  []string{"c_out", "bn_s", "bn_b", "bn_m", "bn_v"},
						Output: []string{"bn_out"},
					},
					{
						Name:   proto.String("skip_add"),
						OpType: proto.String("Add"),
						Input:  []string{"c_out", "bn_out"},
						Output: []string{"y"},
					},
				},
			},
		}

		data, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		runInputs := map[string]*Tensor{"x": x}
		cpuOut, runErr := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, runErr := gpuSess.Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-4)
		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("expected unfolded Conv+BN+Add (DeviceOps=3) with multi-consumer Conv output, got %+v err=%v", stats, statsErr)
		}
	})

	t.Run("dynamic_bn_scale", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:    proto.Int64(8),
			ProducerName: proto.String("onnx-gpu-test"),
			OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("conv_dynamic_bn"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", inShape),
					makeFixedFloatValueInfo("bn_s", []int64{4}),
				},
				Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w", wShape, deterministicFloats(4*4*3*3, 952)),
					makeFloatInitializer("bn_b", []int64{4}, deterministicFloats(4, 955)),
					makeFloatInitializer("bn_m", []int64{4}, deterministicFloats(4, 956)),
					makeFloatInitializer("bn_v", []int64{4}, positiveFloats(4, 957)),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("conv"),
						OpType: proto.String("Conv"),
						Input:  []string{"x", "w"},
						Output: []string{"c_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						},
					},
					{
						Name:   proto.String("bn"),
						OpType: proto.String("BatchNormalization"),
						Input:  []string{"c_out", "bn_s", "bn_b", "bn_m", "bn_v"},
						Output: []string{"y"},
					},
				},
			},
		}

		data, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		scale, scaleErr := NewFloat32([]int64{4}, deterministicFloats(4, 958))
		if scaleErr != nil {
			t.Fatal(scaleErr)
		}

		runInputs := map[string]*Tensor{"x": x, "bn_s": scale}
		cpuOut, runErr := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, runErr := gpuSess.Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-4)
		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("expected unfolded Conv+BN (DeviceOps=2) with dynamic BN scale, got %+v err=%v", stats, statsErr)
		}
	})

	t.Run("non_positive_variance_plus_epsilon", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:    proto.Int64(8),
			ProducerName: proto.String("onnx-gpu-test"),
			OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("conv_bn_zero_var"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", inShape)},
				Output: []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w", wShape, deterministicFloats(4*4*3*3, 952)),
					makeFloatInitializer("bn_s", []int64{4}, deterministicFloats(4, 954)),
					makeFloatInitializer("bn_b", []int64{4}, deterministicFloats(4, 955)),
					makeFloatInitializer("bn_m", []int64{4}, deterministicFloats(4, 956)),
					makeFloatInitializer("bn_v", []int64{4}, []float32{0.5, 0.0, 1.0, 0.25}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("conv"),
						OpType: proto.String("Conv"),
						Input:  []string{"x", "w"},
						Output: []string{"c_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						},
					},
					{
						Name:   proto.String("bn"),
						OpType: proto.String("BatchNormalization"),
						Input:  []string{"c_out", "bn_s", "bn_b", "bn_m", "bn_v"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0)},
						},
					},
				},
			},
		}

		data, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if len(gpuModel.plan.metal.foldedConvs) != 0 || len(gpuModel.plan.metal.foldedBNStep) != 0 {
			t.Fatalf("expected folding skipped when variance+epsilon <= 0, got folded=%d", len(gpuModel.plan.metal.foldedConvs))
		}
	})

	t.Run("conv_cpu_fallback_does_not_skip_bn", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:    proto.Int64(8),
			ProducerName: proto.String("onnx-gpu-test"),
			OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("conv_bn_empty_batch"),
				Input: []*onnxpb.ValueInfoProto{
					{
						Name: proto.String("x"),
						Type: &onnxpb.TypeProto{
							Value: &onnxpb.TypeProto_TensorType{
								TensorType: &onnxpb.TypeProto_Tensor{
									ElemType: proto.Int32(1),
									Shape: &onnxpb.TensorShapeProto{
										Dim: []*onnxpb.TensorShapeProto_Dimension{
											{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
											{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}},
											{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 6}},
											{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 6}},
										},
									},
								},
							},
						},
					},
				},
				Output:      []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
				Initializer: baseInits(),
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("conv"),
						OpType: proto.String("Conv"),
						Input:  []string{"x", "w", "b"},
						Output: []string{"c_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						},
					},
					{
						Name:   proto.String("bn"),
						OpType: proto.String("BatchNormalization"),
						Input:  []string{"c_out", "bn_s", "bn_b", "bn_m", "bn_v"},
						Output: []string{"y"},
					},
				},
			},
		}

		data, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		emptyX, emptyErr := NewFloat32([]int64{0, 4, 6, 6}, nil)
		if emptyErr != nil {
			t.Fatal(emptyErr)
		}

		runInputs := map[string]*Tensor{"x": emptyX}
		cpuOut, runErr := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if len(gpuModel.plan.metal.foldedConvs) != 1 {
			t.Fatalf("expected Conv+BN pair to be folded at load time, got %d", len(gpuModel.plan.metal.foldedConvs))
		}

		gpuSess := modelSession(t, gpuModel)
		gpuOut, runErr := gpuSess.Run(context.Background(), runInputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-4)
		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil || stats.DeviceOps != 0 || stats.HostFallbackOps != 2 {
			t.Fatalf("expected both Conv and BN to fall back on empty batch, got %+v err=%v", stats, statsErr)
		}
	})
}

func buildMNISTCNNGraph(tb testing.TB, batch int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("mnist_cnn"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, 1, 28, 28})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("logits", []int64{batch, 10})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("c1_w", []int64{8, 1, 5, 5}, deterministicFloats(8*1*5*5, 701)),
				makeFloatInitializer("c1_b", []int64{8}, deterministicFloats(8, 702)),
				makeFloatInitializer("c2_w", []int64{16, 8, 5, 5}, deterministicFloats(16*8*5*5, 703)),
				makeFloatInitializer("c2_b", []int64{16}, deterministicFloats(16, 704)),
				makeFloatInitializer("fc_w", []int64{16 * 4 * 4, 10}, deterministicFloats(16*4*4*10, 705)),
				makeFloatInitializer("fc_b", []int64{10}, deterministicFloats(10, 706)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("conv1"),
					OpType: proto.String("Conv"),
					Input:  []string{"x", "c1_w", "c1_b"},
					Output: []string{"c1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2, 2, 2}},
					},
				},
				{Name: proto.String("relu1"), OpType: proto.String("Relu"), Input: []string{"c1"}, Output: []string{"r1"}},
				{
					Name:   proto.String("pool1"),
					OpType: proto.String("MaxPool"),
					Input:  []string{"r1"},
					Output: []string{"p1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				},
				{
					Name:   proto.String("conv2"),
					OpType: proto.String("Conv"),
					Input:  []string{"p1", "c2_w", "c2_b"},
					Output: []string{"c2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2, 2, 2}},
					},
				},
				{Name: proto.String("relu2"), OpType: proto.String("Relu"), Input: []string{"c2"}, Output: []string{"r2"}},
				{
					Name:   proto.String("pool2"),
					OpType: proto.String("MaxPool"),
					Input:  []string{"r2"},
					Output: []string{"p2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{3, 3}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{3, 3}},
					},
				},
				{Name: proto.String("flat"), OpType: proto.String("Flatten"), Input: []string{"p2"}, Output: []string{"f"}},
				{Name: proto.String("fc"), OpType: proto.String("Gemm"), Input: []string{"f", "fc_w", "fc_b"}, Output: []string{"logits"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildResNetBottleneckConcatGraph(tb testing.TB, batch, channels, height, width int64) (data []byte) {
	tb.Helper()
	mid := channels / 2
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("resnet_bottleneck_concat"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, channels, height, width})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("logits", []int64{batch, 8})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("c1_w", []int64{mid, channels, 1, 1}, deterministicFloats(int(mid*channels), 801)),
				makeFloatInitializer("bn1_s", []int64{mid}, deterministicFloats(int(mid), 802)),
				makeFloatInitializer("bn1_b", []int64{mid}, deterministicFloats(int(mid), 803)),
				makeFloatInitializer("bn1_m", []int64{mid}, deterministicFloats(int(mid), 804)),
				makeFloatInitializer("bn1_v", []int64{mid}, positiveFloats(int(mid), 805)),
				makeFloatInitializer("c2_w", []int64{mid, mid, 3, 3}, deterministicFloats(int(mid*mid*9), 806)),
				makeFloatInitializer("bn2_s", []int64{mid}, deterministicFloats(int(mid), 807)),
				makeFloatInitializer("bn2_b", []int64{mid}, deterministicFloats(int(mid), 808)),
				makeFloatInitializer("bn2_m", []int64{mid}, deterministicFloats(int(mid), 809)),
				makeFloatInitializer("bn2_v", []int64{mid}, positiveFloats(int(mid), 810)),
				makeFloatInitializer("c3_w", []int64{channels, mid, 1, 1}, deterministicFloats(int(channels*mid), 811)),
				makeFloatInitializer("bn3_s", []int64{channels}, deterministicFloats(int(channels), 812)),
				makeFloatInitializer("bn3_b", []int64{channels}, deterministicFloats(int(channels), 813)),
				makeFloatInitializer("bn3_m", []int64{channels}, deterministicFloats(int(channels), 814)),
				makeFloatInitializer("bn3_v", []int64{channels}, positiveFloats(int(channels), 815)),
				makeFloatInitializer("fc_w", []int64{channels * 2, 8}, deterministicFloats(int(channels*2*8), 816)),
				makeFloatInitializer("fc_b", []int64{8}, deterministicFloats(8, 817)),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("c1"), OpType: proto.String("Conv"), Input: []string{"x", "c1_w"}, Output: []string{"c1_out"}},
				{Name: proto.String("bn1"), OpType: proto.String("BatchNormalization"), Input: []string{"c1_out", "bn1_s", "bn1_b", "bn1_m", "bn1_v"}, Output: []string{"bn1_out"}},
				{Name: proto.String("r1"), OpType: proto.String("Relu"), Input: []string{"bn1_out"}, Output: []string{"r1_out"}},
				{
					Name: proto.String("c2"), OpType: proto.String("Conv"), Input: []string{"r1_out", "c2_w"}, Output: []string{"c2_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}}},
				},
				{Name: proto.String("bn2"), OpType: proto.String("BatchNormalization"), Input: []string{"c2_out", "bn2_s", "bn2_b", "bn2_m", "bn2_v"}, Output: []string{"bn2_out"}},
				{Name: proto.String("r2"), OpType: proto.String("Relu"), Input: []string{"bn2_out"}, Output: []string{"r2_out"}},
				{Name: proto.String("c3"), OpType: proto.String("Conv"), Input: []string{"r2_out", "c3_w"}, Output: []string{"c3_out"}},
				{Name: proto.String("bn3"), OpType: proto.String("BatchNormalization"), Input: []string{"c3_out", "bn3_s", "bn3_b", "bn3_m", "bn3_v"}, Output: []string{"bn3_out"}},
				{Name: proto.String("res"), OpType: proto.String("Add"), Input: []string{"x", "bn3_out"}, Output: []string{"res_out"}},
				{Name: proto.String("r3"), OpType: proto.String("Relu"), Input: []string{"res_out"}, Output: []string{"r3_out"}},
				{
					Name: proto.String("mp"), OpType: proto.String("MaxPool"), Input: []string{"r3_out"}, Output: []string{"mp_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				},
				{
					Name: proto.String("ap"), OpType: proto.String("AveragePool"), Input: []string{"r3_out"}, Output: []string{"ap_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				},
				{
					Name: proto.String("cat"), OpType: proto.String("Concat"), Input: []string{"mp_out", "ap_out"}, Output: []string{"cat_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-3)}},
				},
				{Name: proto.String("gap"), OpType: proto.String("GlobalAveragePool"), Input: []string{"cat_out"}, Output: []string{"gap_out"}},
				{Name: proto.String("flat"), OpType: proto.String("Flatten"), Input: []string{"gap_out"}, Output: []string{"flat_out"}},
				{Name: proto.String("fc"), OpType: proto.String("Gemm"), Input: []string{"flat_out", "fc_w", "fc_b"}, Output: []string{"logits"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func positiveFloats(count, seed int) (out []float32) {
	out = make([]float32, count)
	for i := range out {
		out[i] = 0.5 + float32((i*17+seed)%29)*0.05
	}

	return out
}

func TestMetalLifetimePoolingMemoryReduction(t *testing.T) {
	requireMetal(t)

	t.Run("transformer_block", func(t *testing.T) {
		const (
			batch   int64 = 2
			seqLen  int64 = 16
			heads   int64 = 4
			headDim int64 = 32
			hidden  int64 = heads * headDim
			ffn     int64 = hidden * 4
		)

		graphBytes := buildTransformerEncoderBlockGraph(t, batch, seqLen, heads, headDim, ffn)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 1201)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Limits:    largeModelLimits(),
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		// Before ONNX-06: 26 buffers, 548,864 bytes.
		// After ONNX-06: 9 buffers (-65.4%), 229,376 bytes (-58.2%).
		// After Phase B fused SDPA: 7 buffers (-73.1%), 212,992 bytes (-61.2%).
		// After v0.20.0 fused Linear + AddLayerNorm: 6 buffers (-76.9%), 147,456 bytes (-73.1%).
		if sStats.ActivationBuffers != 6 || sStats.ActivationBytes != 147456 {
			t.Fatalf("expected 6 pooled buffers / 147456 bytes on Transformer block, got %d / %d", sStats.ActivationBuffers, sStats.ActivationBytes)
		}

		if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
			t.Fatalf("expected single-scope resident execution, got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-4, 1e-4)
	})

	t.Run("resnet_bottleneck", func(t *testing.T) {
		graphBytes := buildResNetBottleneckConcatGraph(t, 1, 64, 32, 32)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{1, 64, 32, 32}, deterministicFloats(64*32*32, 1501)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Limits:    largeModelLimits(),
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		// Before ONNX-06: 14 buffers, 1,835,584 bytes.
		// After ONNX-06 + in-place Gemm AddRowVector: 9 buffers, 1,180,192 bytes.
		if sStats.ActivationBuffers != 9 || sStats.ActivationBytes != 1180192 {
			t.Fatalf("expected 9 pooled buffers / 1180192 bytes on ResNet bottleneck, got %d / %d", sStats.ActivationBuffers, sStats.ActivationBytes)
		}

		if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
			t.Fatalf("expected single-scope resident execution, got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-4, 1e-4)
	})

	t.Run("deep_residual_chain", func(t *testing.T) {
		const (
			layers int   = 8
			batch  int64 = 4
			dim    int64 = 64
		)

		graphBytes := buildDeepResidualChainGraph(t, layers, dim)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{batch, dim}, deterministicFloats(int(batch*dim), 2101)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Limits:    largeModelLimits(),
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		// 8 residual layers = 24 ops (MatMul + Relu + Add per layer) + input = 25 buffers unpooled.
		// Lifetime pooling keeps peak live buffers bounded to 4 (-84.0% buffers & bytes).
		if sStats.ActivationBuffers > 4 {
			t.Fatalf("expected <=4 pooled buffers for %d-layer residual chain (25 unpooled), got %+v", layers, sStats)
		}

		if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
			t.Fatalf("expected single-scope resident execution, got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-4, 1e-4)
	})
}

func TestMetalLifetimePoolingTrickyGraphs(t *testing.T) {
	requireMetal(t)

	t.Run("parent_retires_before_chained_views_and_aliases", func(t *testing.T) {
		graphBytes := buildViewLifetimeAliasingGraph(t, 16)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{4, 16}, deterministicFloats(64, 2201)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		if sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
			t.Fatalf("expected single-scope resident execution, got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})

	t.Run("dynamic_batch_trim_and_concurrent_sessions", func(t *testing.T) {
		const (
			layers int   = 6
			dim    int64 = 32
		)

		graphBytes := buildDeepResidualChainGraph(t, layers, dim)
		cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
		gpuModel := loadedModel(t, graphBytes, Options{
			Limits:    largeModelLimits(),
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})

		gpuSess := modelSession(t, gpuModel)
		cpuSess := modelSession(t, cpuModel)

		var prevBytes uint64
		for _, batch := range []int64{1, 8, 2, 4, 1} {
			inputs := map[string]*Tensor{
				"x": floatTensor(t, []int64{batch, dim}, deterministicFloats(int(batch*dim), int(2300+batch))),
			}

			cpuOutputs, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatalf("cpu batch=%d: %v", batch, err)
			}

			gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatalf("gpu batch=%d: %v", batch, err)
			}

			compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-4, 1e-4)

			sStats, err := gpuSess.GPUStats()
			if err != nil {
				t.Fatalf("stats batch=%d: %v", batch, err)
			}

			expectedMaxBytes := uint64(4 * batch * dim * 4)
			if sStats.ActivationBytes > expectedMaxBytes {
				t.Fatalf("batch=%d: expected trimmed activation bytes <= %d, got %d (bufs=%d)", batch, expectedMaxBytes, sStats.ActivationBytes, sStats.ActivationBuffers)
			}

			if batch == 1 && prevBytes > 0 && sStats.ActivationBytes != prevBytes {
				t.Fatalf("returning to batch=1 expected identical trimmed bytes %d, got %d", prevBytes, sStats.ActivationBytes)
			}

			if batch == 1 && prevBytes == 0 {
				prevBytes = sStats.ActivationBytes
			}
		}

		// Concurrent sessions sharing one Metal Model with distinct dynamic batch sizes.
		var wg sync.WaitGroup
		errCh := make(chan error, 4)
		for worker := range 4 {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				sess, err := gpuModel.NewSession()
				if err != nil {
					errCh <- err
					return
				}

				defer func() {
					if closeErr := sess.Close(); closeErr != nil {
						errCh <- closeErr
					}
				}()

				for iter := range 6 {
					batch := int64((id+iter)%4 + 1)
					inputs := map[string]*Tensor{
						"x": floatTensor(t, []int64{batch, dim}, deterministicFloats(int(batch*dim), 2400+id*10+iter)),
					}

					if _, err = sess.Run(context.Background(), inputs, RunOptions{}); err != nil {
						errCh <- err
						return
					}
				}
			}(worker)
		}

		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatal(err)
		}
	})

	t.Run("mid_run_error_resets_pool_and_recovers", func(t *testing.T) {
		graphBytes := buildResidentTransformerFFNLikeGraph(t, 16, 32, 64)
		gpuModel := loadedModel(t, graphBytes, Options{
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)

		validIndices, err := NewInt64([]int64{2}, []int64{0, 3})
		if err != nil {
			t.Fatal(err)
		}

		validInputs := map[string]*Tensor{
			"indices":  validIndices,
			"residual": floatTensor(t, []int64{2, 32}, deterministicFloats(64, 2501)),
			"scale":    floatTensor(t, []int64{2, 64}, deterministicFloats(128, 2502)),
		}

		if _, err = gpuSess.Run(context.Background(), validInputs, RunOptions{}); err != nil {
			t.Fatalf("initial run failed: %v", err)
		}

		// Trigger an out-of-bounds Gather error mid-run.
		badIndices, err := NewInt64([]int64{2}, []int64{0, 99})
		if err != nil {
			t.Fatal(err)
		}

		badInputs := map[string]*Tensor{
			"indices":  badIndices,
			"residual": validInputs["residual"],
			"scale":    validInputs["scale"],
		}

		if _, err := gpuSess.Run(context.Background(), badInputs, RunOptions{}); err == nil {
			t.Fatal("expected out-of-bounds Gather error")
		}

		afterErrStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		if afterErrStats.ActivationBuffers != 0 || afterErrStats.ActivationBytes != 0 {
			t.Fatalf("expected pool reset to 0 after run error, got %+v", afterErrStats)
		}

		// Session must recover cleanly on the next valid Run.
		if _, err = gpuSess.Run(context.Background(), validInputs, RunOptions{}); err != nil {
			t.Fatalf("recovery run failed: %v", err)
		}
	})
}

func buildDeepResidualChainGraph(tb testing.TB, layers int, dim int64) (data []byte) {
	tb.Helper()
	var (
		inits []*onnxpb.TensorProto
		nodes []*onnxpb.NodeProto
	)

	prev := "x"
	for layer := range layers {
		wName := fmt.Sprintf("w%d", layer)
		mmOut := fmt.Sprintf("mm%d", layer)
		actOut := fmt.Sprintf("act%d", layer)
		addOut := fmt.Sprintf("h%d", layer)
		if layer == layers-1 {
			addOut = "y"
		}

		inits = append(inits, makeFloatInitializer(wName, []int64{dim, dim}, deterministicFloats(int(dim*dim), 3000+layer*7)))
		nodes = append(nodes,
			&onnxpb.NodeProto{Name: proto.String(mmOut), OpType: proto.String("MatMul"), Input: []string{prev, wName}, Output: []string{mmOut}},
			&onnxpb.NodeProto{Name: proto.String(actOut), OpType: proto.String("Relu"), Input: []string{mmOut}, Output: []string{actOut}},
			&onnxpb.NodeProto{Name: proto.String(addOut), OpType: proto.String("Add"), Input: []string{prev, actOut}, Output: []string{addOut}},
		)
		prev = addOut
	}

	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("deep_residual_chain"),
			Input:       []*onnxpb.ValueInfoProto{makeDynamicFloatValueInfo("x", "batch", dim)},
			Output:      []*onnxpb.ValueInfoProto{makeDynamicFloatValueInfo("y", "batch", dim)},
			Initializer: inits,
			Node:        nodes,
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

// buildViewLifetimeAliasingGraph produces a value p1, creates chained
// Identity/Unsqueeze/Reshape/Squeeze/Flatten views so p1 retires immediately,
// then runs several same-shape ops on an independent branch before consuming
// the final view in Add + Concat. Prematurely freeing p1's root buffer would
// overwrite the view's backing storage.
func buildViewLifetimeAliasingGraph(tb testing.TB, dim int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("view_lifetime_aliasing"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{4, dim})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{4, dim * 2})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w1", []int64{dim, dim}, deterministicFloats(int(dim*dim), 3101)),
				makeFloatInitializer("w2", []int64{dim, dim}, deterministicFloats(int(dim*dim), 3102)),
				makeFloatInitializer("w3", []int64{dim, dim}, deterministicFloats(int(dim*dim), 3103)),
				makeInt64Initializer("unsq_axes", []int64{1}, []int64{1}),
				makeInt64Initializer("resh_shape", []int64{3}, []int64{4, 1, dim}),
				makeInt64Initializer("sq_axes", []int64{1}, []int64{1}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("p1_mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w1"}, Output: []string{"p1"}},
				{Name: proto.String("id1"), OpType: proto.String("Identity"), Input: []string{"p1"}, Output: []string{"v_id"}},
				{Name: proto.String("unsq"), OpType: proto.String("Unsqueeze"), Input: []string{"v_id", "unsq_axes"}, Output: []string{"v_unsq"}},
				{Name: proto.String("resh"), OpType: proto.String("Reshape"), Input: []string{"v_unsq", "resh_shape"}, Output: []string{"v_resh"}},
				{Name: proto.String("sq"), OpType: proto.String("Squeeze"), Input: []string{"v_resh", "sq_axes"}, Output: []string{"v_sq"}},
				{Name: proto.String("flat"), OpType: proto.String("Flatten"), Input: []string{"v_sq"}, Output: []string{"v_final"}},
				// Independent same-shape branch while v_final is still live.
				{Name: proto.String("b1_mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w2"}, Output: []string{"b1"}},
				{Name: proto.String("b1_relu"), OpType: proto.String("Relu"), Input: []string{"b1"}, Output: []string{"b2"}},
				{Name: proto.String("b2_mm"), OpType: proto.String("MatMul"), Input: []string{"b2", "w3"}, Output: []string{"b3"}},
				{Name: proto.String("b2_tanh"), OpType: proto.String("Tanh"), Input: []string{"b3"}, Output: []string{"b4"}},
				// Consume v_final after the independent same-shape chain.
				{Name: proto.String("join_add"), OpType: proto.String("Add"), Input: []string{"v_final", "b4"}, Output: []string{"joined"}},
				{
					Name: proto.String("join_cat"), OpType: proto.String("Concat"), Input: []string{"joined", "v_final"}, Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func TestMetalGeluParity(t *testing.T) {
	requireMetal(t)
	modes := []struct {
		name  string
		attrs []*onnxpb.AttributeProto
	}{
		{"default_none", nil},
		{"explicit_none", []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("none")}}},
		{"tanh", []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("tanh")}}},
	}

	for _, mode := range modes {
		t.Run(mode.name, func(t *testing.T) {
			t.Run("finite_and_large", func(t *testing.T) {
				shape := []int64{4, 32, 64}
				count := int(4 * 32 * 64)
				vals := deterministicFloats(count, 4101)
				for i := range vals {
					vals[i] *= 8.0
				}
				vals[0], vals[1], vals[2], vals[3] = -100, -10, 10, 100
				vals[4], vals[5], vals[6] = -1e-4, 0, 1e-4

				data := modelBytes(t, buildGeluModelProto(20, shape, 1, mode.attrs))
				inputs := map[string]*Tensor{"x": floatTensor(t, shape, vals)}

				cpuModel := loadedModel(t, data, Options{})
				cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				gpuModel := loadedModel(t, data, Options{
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
				})
				gpuSess := modelSession(t, gpuModel)
				gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				stats, err := gpuSess.GPUStats()
				if err != nil {
					t.Fatal(err)
				}

				if stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostDownloads != 1 {
					t.Fatalf("unexpected Metal Gelu stats: %+v", stats)
				}

				dist := compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-6, 1e-6)
				t.Logf("Gelu (%s) finite/large: maxAbs=%.3e p99=%.3e", mode.name, dist.maxAbs, dist.p99)
			})

			t.Run("special_values", func(t *testing.T) {
				vals := []float32{
					float32(math.NaN()),
					float32(math.Inf(1)),
					float32(math.Inf(-1)),
					-100, 0, 100,
				}
				shape := []int64{int64(len(vals))}
				data := modelBytes(t, buildGeluModelProto(20, shape, 1, mode.attrs))
				inputs := map[string]*Tensor{"x": floatTensor(t, shape, vals)}

				cpuModel := loadedModel(t, data, Options{})
				cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				gpuModel := loadedModel(t, data, Options{
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
				})
				gpuSess := modelSession(t, gpuModel)
				gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				cpuVals, err := cpuOut[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				gpuVals, err := gpuOut[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				for i := range cpuVals {
					if math.IsNaN(float64(cpuVals[i])) {
						if !math.IsNaN(float64(gpuVals[i])) {
							t.Fatalf("idx %d: got %v, want NaN", i, gpuVals[i])
						}

						continue
					}

					if math.IsInf(float64(cpuVals[i]), 0) {
						if gpuVals[i] != cpuVals[i] {
							t.Fatalf("idx %d: got %v, want %v", i, gpuVals[i], cpuVals[i])
						}

						continue
					}

					if diff := math.Abs(float64(gpuVals[i] - cpuVals[i])); diff > 1e-6 {
						t.Fatalf("idx %d: got %v, want %v (diff=%.3e)", i, gpuVals[i], cpuVals[i], diff)
					}
				}
			})

			t.Run("scalar_and_empty_fallback", func(t *testing.T) {
				for _, tc := range []struct {
					label string
					shape []int64
					vals  []float32
				}{
					{"scalar", nil, []float32{0.75}},
					{"empty", []int64{2, 0, 3}, nil},
				} {
					t.Run(tc.label, func(t *testing.T) {
						data := modelBytes(t, buildGeluModelProto(20, tc.shape, 1, mode.attrs))
						inputs := map[string]*Tensor{"x": floatTensor(t, tc.shape, tc.vals)}

						cpuModel := loadedModel(t, data, Options{})
						cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
						if err != nil {
							t.Fatal(err)
						}

						gpuModel := loadedModel(t, data, Options{
							Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
						})
						gpuSess := modelSession(t, gpuModel)
						gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
						if err != nil {
							t.Fatal(err)
						}

						stats, err := gpuSess.GPUStats()
						if err != nil {
							t.Fatal(err)
						}

						if stats.DeviceOps != 0 || stats.HostFallbackOps != 1 || stats.ScopeSubmits != 0 {
							t.Fatalf("expected clean CPU fallback for %s, got %+v", tc.label, stats)
						}

						compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-6, 1e-6)
					})
				}
			})
		})
	}
}

func TestMetalGeluTransformerBlockParity(t *testing.T) {
	requireMetal(t)
	const (
		batch   int64 = 2
		seqLen  int64 = 16
		heads   int64 = 4
		headDim int64 = 32
		ffn     int64 = 512
	)

	hidden := heads * headDim
	x, err := NewFloat32([]int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 4201))
	if err != nil {
		t.Fatal(err)
	}

	inputs := map[string]*Tensor{"x": x}
	precisions := []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 5e-6, 5e-6},
		{WeightFloat16, 3e-3, 3e-3},
		{WeightBFloat16, 2e-2, 2e-2},
	}

	for _, approx := range []string{"none", "tanh"} {
		t.Run("approximate_"+approx, func(t *testing.T) {
			graphBytes := buildGeluTransformerEncoderBlockGraph(t, batch, seqLen, heads, headDim, ffn, approx)
			cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
			cpuOutputs, runErr := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			for _, prec := range precisions {
				t.Run(prec.precision.String(), func(t *testing.T) {
					gpuModel := loadedModel(t, graphBytes, Options{
						Limits: largeModelLimits(),
						Execution: ExecutionOptions{
							Device:          DeviceMetal,
							WeightPrecision: prec.precision,
						},
					})
					gpuSess := modelSession(t, gpuModel)
					gpuOutputs, gpuErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
					if gpuErr != nil {
						t.Fatal(gpuErr)
					}

					sessStats, statsErr := gpuSess.GPUStats()
					if statsErr != nil {
						t.Fatal(statsErr)
					}

					if sessStats.DeviceOps != 17 || sessStats.HostFallbackOps != 0 || sessStats.ScopeSubmits != 1 || sessStats.HostDownloads != 1 {
						t.Fatalf("expected 100%% resident 1-Scope opset-20 GELU Transformer block, got %+v", sessStats)
					}

					modelStats := gpuModel.GPUStats()
					dist := compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
					t.Logf("GeluTransformerBlock (%s, %s): ops=%d fallback=%d submits=%d downloads=%d weightBytes=%d/%d actBufs=%d actBytes=%d p50=%.3e p95=%.3e p99=%.3e maxAbs=%.3e",
						approx, prec.precision, sessStats.DeviceOps, sessStats.HostFallbackOps, sessStats.ScopeSubmits, sessStats.HostDownloads,
						modelStats.WeightBytes, modelStats.FP32EquivalentWeightBytes, sessStats.ActivationBuffers, sessStats.ActivationBytes,
						dist.p50, dist.p95, dist.p99, dist.maxAbs)
				})
			}
		})
	}
}

// buildGeluTransformerEncoderBlockGraph constructs a complete opset-20 ONNX
// Transformer encoder block (BERT/GPT-2/ViT-style Pre-LN MHSA + Pre-LN GELU FFN)
// that executes 100% GPU-resident in one gpu.Scope.
func buildGeluTransformerEncoderBlockGraph(tb testing.TB, batch, seqLen, heads, headDim, ffn int64, approximate string) (data []byte) {
	tb.Helper()
	baseData := buildTransformerEncoderBlockGraph(tb, batch, seqLen, heads, headDim, ffn)
	var model onnxpb.ModelProto
	if err := proto.Unmarshal(baseData, &model); err != nil {
		tb.Fatal(err)
	}

	model.OpsetImport[0].Version = proto.Int64(20)
	model.Graph.Name = proto.String("gelu_transformer_encoder_block")
	for _, node := range model.Graph.Node {
		if node.GetOpType() == "Relu" {
			node.Name = proto.String("ffn_gelu")
			node.OpType = proto.String("Gelu")
			node.Attribute = []*onnxpb.AttributeProto{
				{
					Name: proto.String("approximate"),
					Type: onnxpb.AttributeProto_STRING.Enum(),
					S:    []byte(approximate),
				},
			}
		}
	}

	var err error
	if data, err = proto.Marshal(&model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func TestMetalTransposeMatMulFusionParity(t *testing.T) {
	requireMetal(t)

	t.Run("attention_4d_last_two_axes", func(t *testing.T) {
		const (
			batch   int64 = 2
			heads   int64 = 4
			seqLen  int64 = 16
			headDim int64 = 32
		)

		graphBytes := buildAttentionQKTransposeGraph(t, batch, heads, seqLen, headDim)
		elemCount := int(batch * heads * seqLen * headDim)
		inputs := map[string]*Tensor{
			"q": floatTensor(t, []int64{batch, heads, seqLen, headDim}, deterministicFloats(elemCount, 5001)),
			"k": floatTensor(t, []int64{batch, heads, seqLen, headDim}, deterministicFloats(elemCount, 5002)),
			"v": floatTensor(t, []int64{batch, heads, seqLen, headDim}, deterministicFloats(elemCount, 5003)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Limits:    largeModelLimits(),
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		// 5 graph ops (Transpose, MatMul, Mul, Softmax, MatMul) fuse to 1 SDPA DeviceOp
		// with zero [B,H,S,S] or [B,H,D,S] intermediate buffers.
		if sStats.DeviceOps != 1 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 || sStats.HostDownloads != 1 {
			t.Fatalf("expected 1 fused SDPA DeviceOp in 1 scope with 0 fallbacks, got %+v", sStats)
		}

		// 3 uploaded inputs (q, k, v) + 1 output = 4 buffers (zero intermediate buffers).
		if sStats.ActivationBuffers != 4 {
			t.Fatalf("expected 4 activation buffers (zero intermediate buffers), got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})

	t.Run("rank2_explicit_perm_and_pooled_source_lifetime", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("rank2_tr_mm_pooled"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("a", []int64{4, 8}),
					makeFixedFloatValueInfo("b_in", []int64{6, 8}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{4, 6}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b_bias", []int64{8}, deterministicFloats(8, 5101)),
					makeFloatInitializer("a_bias", []int64{8}, deterministicFloats(8, 5102)),
				},
				Node: []*onnxpb.NodeProto{
					// b_act is a non-pinned GPU activation whose only consumer is Transpose.
					{Name: proto.String("b_add"), OpType: proto.String("Add"), Input: []string{"b_in", "b_bias"}, Output: []string{"b_act"}},
					{
						Name:   proto.String("b_tr"),
						OpType: proto.String("Transpose"),
						Input:  []string{"b_act"},
						Output: []string{"b_t"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}},
						},
					},
					// Intervening op between Transpose and MatMul verifies b_act root buffer is not retired early.
					{Name: proto.String("a_add"), OpType: proto.String("Add"), Input: []string{"a", "a_bias"}, Output: []string{"a_act"}},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a_act", "b_t"}, Output: []string{"y"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"a":    floatTensor(t, []int64{4, 8}, deterministicFloats(32, 5103)),
			"b_in": floatTensor(t, []int64{6, 8}, deterministicFloats(48, 5104)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		// Add(b) + Add(a) + fused MatMulRightTranspose = 3 DeviceOps (Transpose skipped).
		if sStats.DeviceOps != 3 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
			t.Fatalf("expected 3 DeviceOps (Transpose skipped), got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})

	t.Run("rank2_omitted_perm", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("rank2_omitted_perm"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("a", []int64{3, 5}),
					makeFixedFloatValueInfo("b", []int64{7, 5}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{3, 7}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("b_tr"), OpType: proto.String("Transpose"), Input: []string{"b"}, Output: []string{"b_t"}},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b_t"}, Output: []string{"y"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"a": floatTensor(t, []int64{3, 5}, deterministicFloats(15, 5201)),
			"b": floatTensor(t, []int64{7, 5}, deterministicFloats(35, 5202)),
		}

		cpuModel := loadedModel(t, graphBytes, Options{})
		cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, graphBytes, Options{
			Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
		})
		gpuSess := modelSession(t, gpuModel)
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}

		if sStats.DeviceOps != 1 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
			t.Fatalf("expected 1 fused DeviceOp for omitted rank-2 perm, got %+v", sStats)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})
}

func TestMetalTransposeMatMulFusionSafety(t *testing.T) {
	requireMetal(t)

	t.Run("multi_consumer_transpose_not_fused", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("multi_consumer_tr"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("a", []int64{3, 5}),
					makeFixedFloatValueInfo("b", []int64{7, 5}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{3, 7}),
					makeFixedFloatValueInfo("r", []int64{5, 7}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("b_tr"),
						OpType:    proto.String("Transpose"),
						Input:     []string{"b"},
						Output:    []string{"b_t"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}}},
					},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b_t"}, Output: []string{"y"}},
					{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"b_t"}, Output: []string{"r"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"a": floatTensor(t, []int64{3, 5}, deterministicFloats(15, 5301)),
			"b": floatTensor(t, []int64{7, 5}, deterministicFloats(35, 5302)),
		}

		cpuOutputs, err := modelSession(t, loadedModel(t, graphBytes, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, graphBytes, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil || sStats.DeviceOps != 3 || sStats.HostFallbackOps != 0 {
			t.Fatalf("expected 3 unfolded DeviceOps, got %+v err=%v", sStats, err)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})

	t.Run("graph_output_transpose_not_fused", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("graph_output_tr"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("a", []int64{3, 5}),
					makeFixedFloatValueInfo("b", []int64{7, 5}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{3, 7}),
					makeFixedFloatValueInfo("b_t", []int64{5, 7}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("b_tr"),
						OpType:    proto.String("Transpose"),
						Input:     []string{"b"},
						Output:    []string{"b_t"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}}},
					},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b_t"}, Output: []string{"y"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"a": floatTensor(t, []int64{3, 5}, deterministicFloats(15, 5311)),
			"b": floatTensor(t, []int64{7, 5}, deterministicFloats(35, 5312)),
		}

		cpuOutputs, err := modelSession(t, loadedModel(t, graphBytes, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, graphBytes, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil || sStats.DeviceOps != 2 || sStats.HostFallbackOps != 0 {
			t.Fatalf("expected 2 unfolded DeviceOps when Transpose output is graph output, got %+v err=%v", sStats, err)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})

	t.Run("non_last_two_axes_not_fused", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("non_last_two_axes_tr"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("q", []int64{2, 4, 6, 8}),
					makeFixedFloatValueInfo("k", []int64{2, 6, 4, 8}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("scores", []int64{2, 4, 6, 6}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("k_tr"),
						OpType:    proto.String("Transpose"),
						Input:     []string{"k"},
						Output:    []string{"k_t"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}}},
					},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"q", "k_t"}, Output: []string{"scores"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"q": floatTensor(t, []int64{2, 4, 6, 8}, deterministicFloats(2*4*6*8, 5321)),
			"k": floatTensor(t, []int64{2, 6, 4, 8}, deterministicFloats(2*6*4*8, 5322)),
		}

		cpuOutputs, err := modelSession(t, loadedModel(t, graphBytes, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, graphBytes, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil || sStats.DeviceOps != 2 || sStats.HostFallbackOps != 0 {
			t.Fatalf("expected 2 unfolded DeviceOps for [0,2,3,1], got %+v err=%v", sStats, err)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 1e-5, 1e-5)
	})

	t.Run("cpu_fallback_on_empty_dynamic_matmul_preserves_transpose", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("empty_dynamic_matmul_fallback"),
				Input: []*onnxpb.ValueInfoProto{
					makeDynamicFloatValueInfo("a", "m", 8),
					makeFixedFloatValueInfo("b_in", []int64{6, 8}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeDynamicFloatValueInfo("y", "m", 6),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("b_bias", []int64{8}, deterministicFloats(8, 5331)),
				},
				Node: []*onnxpb.NodeProto{
					// b_act is GPU-resident when Transpose is deferred, then MatMul falls back to CPU on m=0.
					{Name: proto.String("b_add"), OpType: proto.String("Add"), Input: []string{"b_in", "b_bias"}, Output: []string{"b_act"}},
					{
						Name:      proto.String("b_tr"),
						OpType:    proto.String("Transpose"),
						Input:     []string{"b_act"},
						Output:    []string{"b_t"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}}},
					},
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a", "b_t"}, Output: []string{"y"}},
				},
			},
		}

		graphBytes := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"a":    floatTensor(t, []int64{0, 8}, nil),
			"b_in": floatTensor(t, []int64{6, 8}, deterministicFloats(48, 5332)),
		}

		cpuOutputs, err := modelSession(t, loadedModel(t, graphBytes, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, graphBytes, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		sStats, err := gpuSess.GPUStats()
		if err != nil || sStats.HostFallbackOps != 1 {
			t.Fatalf("expected 1 CPU fallback op for empty-batch MatMul, got %+v err=%v", sStats, err)
		}

		compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, 0, 0)
	})
}

func TestMetalFoldedConstantConvBatchNormInterop(t *testing.T) {
	requireMetal(t)

	// Constant([4, 2, 3, 3]) -> Transpose([0, 1, 3, 2]) -> Conv -> BatchNormalization.
	// ONNX-08 folds Constant+Transpose into a Constant, which ONNX-05 folds with BN
	// into a single GPU Conv2D dispatch with 2 uploaded weight tensors (W_folded, B_folded).
	const (
		outC int64 = 4
		inC  int64 = 2
	)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("folded_const_conv_bn"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{2, inC, 8, 8}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("y", []int64{2, outC, 6, 6}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("bn_scale", []int64{outC}, []float32{1.2, 0.8, 1.5, 0.7}),
				makeFloatInitializer("bn_bias", []int64{outC}, []float32{0.1, -0.2, 0.3, -0.4}),
				makeFloatInitializer("bn_mean", []int64{outC}, []float32{0.05, -0.1, 0.2, 0.0}),
				makeFloatInitializer("bn_var", []int64{outC}, []float32{0.5, 1.25, 0.75, 2.0}),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("const_w"),
					OpType: proto.String("Constant"),
					Output: []string{"w_raw"},
					Attribute: []*onnxpb.AttributeProto{
						{
							Name: proto.String("value"),
							Type: onnxpb.AttributeProto_TENSOR.Enum(),
							T:    makeFloatInitializer("w_raw_t", []int64{outC, inC, 3, 3}, deterministicFloats(int(outC*inC*3*3), 5401)),
						},
					},
				},
				{
					Name:   proto.String("tr_w"),
					OpType: proto.String("Transpose"),
					Input:  []string{"w_raw"},
					Output: []string{"w_folded"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 3, 2}},
					},
				},
				{
					Name:   proto.String("conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"x", "w_folded"},
					Output: []string{"conv_out"},
				},
				{
					Name:   proto.String("bn"),
					OpType: proto.String("BatchNormalization"),
					Input:  []string{"conv_out", "bn_scale", "bn_bias", "bn_mean", "bn_var"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
			},
		},
	}

	graphBytes := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{2, inC, 8, 8}, deterministicFloats(int(2*inC*8*8), 5402)),
	}

	cpuOutputs, err := modelSession(t, loadedModel(t, graphBytes, Options{})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for _, prec := range []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 1e-5, 1e-5},
		{WeightFloat16, 1e-2, 1e-2},
		{WeightBFloat16, 5e-2, 5e-2},
	} {
		t.Run(prec.precision.String(), func(t *testing.T) {
			gpuModel := loadedModel(t, graphBytes, Options{
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
			})
			mStats := gpuModel.GPUStats()
			if mStats.WeightTensors != 2 {
				t.Fatalf("expected WeightTensors == 2 (folded weight + bias), got %+v", mStats)
			}

			gpuSess := modelSession(t, gpuModel)
			gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			sStats, statsErr := gpuSess.GPUStats()
			if statsErr != nil || sStats.DeviceOps != 1 || sStats.HostFallbackOps != 0 || sStats.ScopeSubmits != 1 {
				t.Fatalf("expected DeviceOps=1 HostFallbackOps=0 ScopeSubmits=1, got %+v err=%v", sStats, statsErr)
			}

			compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
		})
	}
}

func TestMetalPreTransposedWeightsParity(t *testing.T) {
	requireMetal(t)

	type testcase struct {
		name               string
		op                 string
		inputShape         []int64
		weightShape        []int64
		biasShape          []int64
		transA             int64
		transB             int64
		alpha              float32
		beta               float32
		expectTransposed   int
		expectGeneralCount int
	}

	tests := []testcase{
		{
			name:               "gemm_transB0_alpha_beta",
			op:                 "Gemm",
			inputShape:         []int64{8, 32},
			weightShape:        []int64{32, 24},
			biasShape:          []int64{24},
			alpha:              1.5,
			beta:               0.5,
			expectTransposed:   1,
			expectGeneralCount: 1, // bias only; no duplicate untransposed weight
		},
		{
			name:               "gemm_transA1_transB0",
			op:                 "Gemm",
			inputShape:         []int64{32, 8},
			weightShape:        []int64{32, 24},
			biasShape:          []int64{24},
			transA:             1,
			alpha:              1,
			beta:               1,
			expectTransposed:   0,
			expectGeneralCount: 2, // untransposed weight + bias
		},
		{
			name:               "matmul_2d_m1_gemv",
			op:                 "MatMul",
			inputShape:         []int64{1, 64},
			weightShape:        []int64{64, 48},
			expectTransposed:   1,
			expectGeneralCount: 0,
		},
		{
			name:               "matmul_2d_m16",
			op:                 "MatMul",
			inputShape:         []int64{16, 64},
			weightShape:        []int64{64, 48},
			expectTransposed:   1,
			expectGeneralCount: 0,
		},
		{
			name:               "matmul_3d_b1_s1",
			op:                 "MatMul",
			inputShape:         []int64{1, 1, 64},
			weightShape:        []int64{64, 32},
			expectTransposed:   1,
			expectGeneralCount: 0,
		},
		{
			name:               "matmul_3d_b2_s8",
			op:                 "MatMul",
			inputShape:         []int64{2, 8, 64},
			weightShape:        []int64{64, 32},
			expectTransposed:   1,
			expectGeneralCount: 0,
		},
		{
			name:               "matmul_4d",
			op:                 "MatMul",
			inputShape:         []int64{2, 3, 4, 32},
			weightShape:        []int64{32, 24},
			expectTransposed:   1,
			expectGeneralCount: 0,
		},
	}

	precisions := []struct {
		precision WeightPrecision
		atol      float64
		rtol      float64
	}{
		{WeightFloat32, 1e-5, 1e-5},
		{WeightFloat16, 5e-3, 5e-3},
		{WeightBFloat16, 2e-2, 2e-2},
	}

	for idx, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inElems := int64(1)
			for _, d := range tt.inputShape {
				inElems *= d
			}

			wElems := tt.weightShape[0] * tt.weightShape[1]
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tt.weightShape, deterministicFloats(int(wElems), 7100+idx*10)),
			}
			nodeInputs := []string{"x", "w"}
			var attrs []*onnxpb.AttributeProto
			if tt.op == "Gemm" {
				if len(tt.biasShape) > 0 {
					inits = append(inits, makeFloatInitializer("b", tt.biasShape, deterministicFloats(int(tt.biasShape[0]), 7101+idx*10)))
					nodeInputs = append(nodeInputs, "b")
				}

				attrs = []*onnxpb.AttributeProto{
					{Name: proto.String("transA"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.transA)},
					{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.transB)},
					{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(tt.alpha)},
					{Name: proto.String("beta"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(tt.beta)},
				}
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String(tt.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tt.inputShape)},
					Output:      []*onnxpb.ValueInfoProto{{Name: proto.String("y"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}}},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("op"), OpType: proto.String(tt.op), Input: nodeInputs, Output: []string{"y"}, Attribute: attrs},
					},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{
				"x": floatTensor(t, tt.inputShape, deterministicFloats(int(inElems), 7102+idx*10)),
			}

			cpuOutputs, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			for _, prec := range precisions {
				t.Run(prec.precision.String(), func(t *testing.T) {
					gpuModel := loadedModel(t, data, Options{
						Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.precision},
					})
					if got := len(gpuModel.plan.metal.transposedWeights); got != tt.expectTransposed {
						t.Fatalf("transposedWeights len = %d, want %d", got, tt.expectTransposed)
					}

					if got := len(gpuModel.plan.metal.weights); got != tt.expectGeneralCount {
						t.Fatalf("general weights len = %d, want %d", got, tt.expectGeneralCount)
					}

					gpuSess := modelSession(t, gpuModel)
					gpuOutputs, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					stats, statsErr := gpuSess.GPUStats()
					if statsErr != nil || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
						t.Fatalf("expected HostFallbackOps=0 ScopeSubmits=1, got %+v err=%v", stats, statsErr)
					}

					compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
				})
			}
		})
	}
}

func TestMetalPreTransposedSharedWeightAndDynamicBatch(t *testing.T) {
	requireMetal(t)

	const dim int64 = 32
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_shared_dynamic"),
			Input: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("x", "batch", dim),
				makeFixedFloatValueInfo("y", []int64{dim, dim}),
			},
			Output: []*onnxpb.ValueInfoProto{
				{Name: proto.String("z"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}},
				{Name: proto.String("sum"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(1)}}}},
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w", []int64{dim, dim}, deterministicFloats(int(dim*dim), 7201)),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm1"), OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"h"}},
				{Name: proto.String("mm2"), OpType: proto.String("MatMul"), Input: []string{"h", "w"}, Output: []string{"z"}},
				{Name: proto.String("add_w"), OpType: proto.String("Add"), Input: []string{"y", "w"}, Output: []string{"sum"}},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	gpuModel := loadedModel(t, data, Options{
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16},
	})
	if len(gpuModel.plan.metal.transposedWeights) != 1 || len(gpuModel.plan.metal.weights) != 1 {
		t.Fatalf("expected 1 transposed weight (FP16) and 1 general weight (FP32 for Add), got transposed=%d general=%d",
			len(gpuModel.plan.metal.transposedWeights), len(gpuModel.plan.metal.weights))
	}

	gpuSess := modelSession(t, gpuModel)
	y := floatTensor(t, []int64{dim, dim}, deterministicFloats(int(dim*dim), 7202))

	for _, batch := range []int64{1, 16, 3} {
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{batch, dim}, deterministicFloats(int(batch*dim), 7210+int(batch))),
			"y": y,
		}
		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatalf("batch=%d cpu: %v", batch, err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatalf("batch=%d gpu: %v", batch, err)
		}

		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("batch=%d expected HostFallbackOps=0 ScopeSubmits=1, got %+v err=%v", batch, stats, statsErr)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 5e-3, 5e-3)
	}
}

func TestMetalONNX12HybridInterop(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}

	t.Run("gemm_clip_leakyrelu_gemm", func(t *testing.T) {
		const (
			batch  int64 = 4
			hidden int64 = 32
		)

		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_clip_leakyrelu"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, hidden})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, hidden})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w1", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 8101)),
					makeFloatInitializer("b1", []int64{hidden}, deterministicFloats(int(hidden), 8102)),
					makeFloatInitializer("cmin", nil, []float32{-1.5}),
					makeFloatInitializer("cmax", nil, []float32{1.5}),
					makeFloatInitializer("w2", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 8103)),
					makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 8104)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("g1"), OpType: proto.String("Gemm"), Input: []string{"x", "w1", "b1"}, Output: []string{"h1"}},
					{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"h1", "cmin", "cmax"}, Output: []string{"h2"}},
					{
						Name:      proto.String("lrelu"),
						OpType:    proto.String("LeakyRelu"),
						Input:     []string{"h2"},
						Output:    []string{"h3"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.1)}},
					},
					{Name: proto.String("g2"), OpType: proto.String("Gemm"), Input: []string{"h3", "w2", "b2"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{batch, hidden}, deterministicFloats(int(batch*hidden), 8105))}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, prec := range []struct {
			name string
			wp   WeightPrecision
			tol  float64
		}{
			{"FP32", WeightFloat32, 1e-4},
			{"FP16", WeightFloat16, 1e-2},
			{"BF16", WeightBFloat16, 5e-2},
		} {
			t.Run(prec.name, func(t *testing.T) {
				gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp}})
				gpuSess := modelSession(t, gpuModel)
				gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				stats, statsErr := gpuSess.GPUStats()
				if statsErr != nil || stats.DeviceOps != 4 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("unexpected Clip+LeakyRelu stats: %+v err=%v", stats, statsErr)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
			})
		}
	})

	t.Run("decomposed_layernorm_and_gelu_hybrid", func(t *testing.T) {
		data := buildDecomposedGeluLNGraph(t, 2, 8, 32, 64)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 8, 32}, deterministicFloats(2*8*32, 8201))}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32}})
		gpuSess := modelSession(t, gpuModel)
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected fused decomposed stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
	})

	t.Run("opset20_reducemean_between_metal_ops", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_opset20_rm"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{4, 16})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{4, 1})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w", []int64{16, 16}, deterministicFloats(16*16, 8301)),
					{Name: proto.String("axes"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{-1}},
					makeFloatInitializer("bias", nil, []float32{0.5}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"h1"}},
					{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: []string{"h1", "axes"}, Output: []string{"h2"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"h2", "bias"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{4, 16}, deterministicFloats(4*16, 8302))}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32}})
		gpuSess := modelSession(t, gpuModel)
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected opset20 ReduceMean single-scope stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
	})
}

// buildDecomposedGeluLNGraph constructs an opset-13 block with decomposed
// LayerNormalization (ReduceMean -> Sub -> Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul -> Add)
// followed by a two-layer FFN with decomposed exact-erf GELU (Div -> Erf -> Add -> Mul -> Mul).
func buildDecomposedGeluLNGraph(tb testing.TB, batch, seqLen, hidden, ffn int64) (data []byte) {
	tb.Helper()
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("decomposed_gelu_ln"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seqLen, hidden})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, seqLen, hidden})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("two", nil, []float32{2}),
				makeFloatInitializer("eps", nil, []float32{1e-5}),
				makeFloatInitializer("gamma", []int64{hidden}, deterministicFloats(int(hidden), 8401)),
				makeFloatInitializer("beta", []int64{hidden}, deterministicFloats(int(hidden), 8402)),
				makeFloatInitializer("w1", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 8403)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 8404)),
				makeFloatInitializer("sqrt2", nil, []float32{float32(math.Sqrt2)}),
				makeFloatInitializer("one", nil, []float32{1}),
				makeFloatInitializer("half", nil, []float32{0.5}),
				makeFloatInitializer("w2", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 8405)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 8406)),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("ln_mean"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"mean"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}}},
				{Name: proto.String("ln_sub"), OpType: proto.String("Sub"), Input: []string{"x", "mean"}, Output: []string{"centered"}},
				{Name: proto.String("ln_pow"), OpType: proto.String("Pow"), Input: []string{"centered", "two"}, Output: []string{"sq"}},
				{Name: proto.String("ln_var"), OpType: proto.String("ReduceMean"), Input: []string{"sq"}, Output: []string{"variance"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}}},
				{Name: proto.String("ln_add_eps"), OpType: proto.String("Add"), Input: []string{"variance", "eps"}, Output: []string{"var_eps"}},
				{Name: proto.String("ln_sqrt"), OpType: proto.String("Sqrt"), Input: []string{"var_eps"}, Output: []string{"std"}},
				{Name: proto.String("ln_div"), OpType: proto.String("Div"), Input: []string{"centered", "std"}, Output: []string{"normed"}},
				{Name: proto.String("ln_mul"), OpType: proto.String("Mul"), Input: []string{"normed", "gamma"}, Output: []string{"scaled"}},
				{Name: proto.String("ln_add"), OpType: proto.String("Add"), Input: []string{"scaled", "beta"}, Output: []string{"ln_out"}},
				{Name: proto.String("ffn_mm1"), OpType: proto.String("MatMul"), Input: []string{"ln_out", "w1"}, Output: []string{"ffn_mm1_out"}},
				{Name: proto.String("ffn_b1"), OpType: proto.String("Add"), Input: []string{"ffn_mm1_out", "b1"}, Output: []string{"ffn_pre"}},
				{Name: proto.String("gelu_div"), OpType: proto.String("Div"), Input: []string{"ffn_pre", "sqrt2"}, Output: []string{"g_div"}},
				{Name: proto.String("gelu_erf"), OpType: proto.String("Erf"), Input: []string{"g_div"}, Output: []string{"g_erf"}},
				{Name: proto.String("gelu_add"), OpType: proto.String("Add"), Input: []string{"g_erf", "one"}, Output: []string{"g_add"}},
				{Name: proto.String("gelu_mul1"), OpType: proto.String("Mul"), Input: []string{"ffn_pre", "g_add"}, Output: []string{"g_mul1"}},
				{Name: proto.String("gelu_mul2"), OpType: proto.String("Mul"), Input: []string{"g_mul1", "half"}, Output: []string{"ffn_act"}},
				{Name: proto.String("ffn_mm2"), OpType: proto.String("MatMul"), Input: []string{"ffn_act", "w2"}, Output: []string{"ffn_mm2_out"}},
				{Name: proto.String("ffn_b2"), OpType: proto.String("Add"), Input: []string{"ffn_mm2_out", "b2"}, Output: []string{"y"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

// buildDecomposedTransformerBlockGraph constructs a full opset-13 Hugging Face-style
// Transformer encoder block using two 9-op decomposed LayerNormalization subgraphs,
// multi-head self-attention with Q @ K^T Transpose([0,1,3,2]) + MatMul, and a 5-op
// decomposed exact-erf GELU FFN.
func buildDecomposedTransformerBlockGraph(tb testing.TB, batch, seqLen, heads, headDim, ffn int64) (data []byte) {
	tb.Helper()
	hidden := heads * headDim
	invSqrtD := float32(1.0 / math.Sqrt(float64(headDim)))

	addDecomposedLN := func(prefix, input, output string) []*onnxpb.NodeProto {
		return []*onnxpb.NodeProto{
			{Name: proto.String(prefix + "_mean"), OpType: proto.String("ReduceMean"), Input: []string{input}, Output: []string{prefix + "_mean"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}}},
			{Name: proto.String(prefix + "_sub"), OpType: proto.String("Sub"), Input: []string{input, prefix + "_mean"}, Output: []string{prefix + "_diff"}},
			{Name: proto.String(prefix + "_pow"), OpType: proto.String("Pow"), Input: []string{prefix + "_diff", "two"}, Output: []string{prefix + "_sq"}},
			{Name: proto.String(prefix + "_var"), OpType: proto.String("ReduceMean"), Input: []string{prefix + "_sq"}, Output: []string{prefix + "_var"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}}}},
			{Name: proto.String(prefix + "_veps"), OpType: proto.String("Add"), Input: []string{prefix + "_var", "eps"}, Output: []string{prefix + "_veps"}},
			{Name: proto.String(prefix + "_sqrt"), OpType: proto.String("Sqrt"), Input: []string{prefix + "_veps"}, Output: []string{prefix + "_std"}},
			{Name: proto.String(prefix + "_div"), OpType: proto.String("Div"), Input: []string{prefix + "_diff", prefix + "_std"}, Output: []string{prefix + "_norm"}},
			{Name: proto.String(prefix + "_mul"), OpType: proto.String("Mul"), Input: []string{prefix + "_norm", prefix + "_gamma"}, Output: []string{prefix + "_scaled"}},
			{Name: proto.String(prefix + "_add"), OpType: proto.String("Add"), Input: []string{prefix + "_scaled", prefix + "_beta"}, Output: []string{output}},
		}
	}

	nodes := make([]*onnxpb.NodeProto, 0, 48)
	nodes = append(nodes, addDecomposedLN("ln1", "x", "h1")...)
	nodes = append(nodes,
		&onnxpb.NodeProto{Name: proto.String("q_mm"), OpType: proto.String("MatMul"), Input: []string{"h1", "wq"}, Output: []string{"q_lin"}},
		&onnxpb.NodeProto{Name: proto.String("q_b"), OpType: proto.String("Add"), Input: []string{"q_lin", "bq"}, Output: []string{"q_proj"}},
		&onnxpb.NodeProto{Name: proto.String("k_mm"), OpType: proto.String("MatMul"), Input: []string{"h1", "wk"}, Output: []string{"k_lin"}},
		&onnxpb.NodeProto{Name: proto.String("k_b"), OpType: proto.String("Add"), Input: []string{"k_lin", "bk"}, Output: []string{"k_proj"}},
		&onnxpb.NodeProto{Name: proto.String("v_mm"), OpType: proto.String("MatMul"), Input: []string{"h1", "wv"}, Output: []string{"v_lin"}},
		&onnxpb.NodeProto{Name: proto.String("v_b"), OpType: proto.String("Add"), Input: []string{"v_lin", "bv"}, Output: []string{"v_proj"}},
		&onnxpb.NodeProto{Name: proto.String("q_rs"), OpType: proto.String("Reshape"), Input: []string{"q_proj", "shape_4d"}, Output: []string{"q_4d"}},
		&onnxpb.NodeProto{Name: proto.String("k_rs"), OpType: proto.String("Reshape"), Input: []string{"k_proj", "shape_4d"}, Output: []string{"k_4d"}},
		&onnxpb.NodeProto{Name: proto.String("v_rs"), OpType: proto.String("Reshape"), Input: []string{"v_proj", "shape_4d"}, Output: []string{"v_4d"}},
		&onnxpb.NodeProto{Name: proto.String("q_tr"), OpType: proto.String("Transpose"), Input: []string{"q_4d"}, Output: []string{"q_h"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
		&onnxpb.NodeProto{Name: proto.String("k_tr"), OpType: proto.String("Transpose"), Input: []string{"k_4d"}, Output: []string{"k_h"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
		&onnxpb.NodeProto{Name: proto.String("k_last_tr"), OpType: proto.String("Transpose"), Input: []string{"k_h"}, Output: []string{"k_ht"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 3, 2}}}},
		&onnxpb.NodeProto{Name: proto.String("v_tr"), OpType: proto.String("Transpose"), Input: []string{"v_4d"}, Output: []string{"v_h"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
		&onnxpb.NodeProto{Name: proto.String("scores_mm"), OpType: proto.String("MatMul"), Input: []string{"q_h", "k_ht"}, Output: []string{"scores"}},
		&onnxpb.NodeProto{Name: proto.String("scores_sc"), OpType: proto.String("Mul"), Input: []string{"scores", "attn_scale"}, Output: []string{"scores_scaled"}},
		&onnxpb.NodeProto{Name: proto.String("scores_sm"), OpType: proto.String("Softmax"), Input: []string{"scores_scaled"}, Output: []string{"probs"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}}},
		&onnxpb.NodeProto{Name: proto.String("ctx_mm"), OpType: proto.String("MatMul"), Input: []string{"probs", "v_h"}, Output: []string{"ctx_h"}},
		&onnxpb.NodeProto{Name: proto.String("ctx_tr"), OpType: proto.String("Transpose"), Input: []string{"ctx_h"}, Output: []string{"ctx_4d"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
		&onnxpb.NodeProto{Name: proto.String("ctx_rs"), OpType: proto.String("Reshape"), Input: []string{"ctx_4d", "shape_3d"}, Output: []string{"ctx_3d"}},
		&onnxpb.NodeProto{Name: proto.String("o_mm"), OpType: proto.String("MatMul"), Input: []string{"ctx_3d", "wo"}, Output: []string{"o_lin"}},
		&onnxpb.NodeProto{Name: proto.String("o_b"), OpType: proto.String("Add"), Input: []string{"o_lin", "bo"}, Output: []string{"attn_out"}},
		&onnxpb.NodeProto{Name: proto.String("res1"), OpType: proto.String("Add"), Input: []string{"x", "attn_out"}, Output: []string{"r1"}},
	)
	nodes = append(nodes, addDecomposedLN("ln2", "r1", "h2")...)
	nodes = append(nodes,
		&onnxpb.NodeProto{Name: proto.String("ff1_mm"), OpType: proto.String("MatMul"), Input: []string{"h2", "w1"}, Output: []string{"ff1_lin"}},
		&onnxpb.NodeProto{Name: proto.String("ff1_b"), OpType: proto.String("Add"), Input: []string{"ff1_lin", "b1"}, Output: []string{"ff1_pre"}},
		&onnxpb.NodeProto{Name: proto.String("gelu_div"), OpType: proto.String("Div"), Input: []string{"ff1_pre", "sqrt2"}, Output: []string{"g_div"}},
		&onnxpb.NodeProto{Name: proto.String("gelu_erf"), OpType: proto.String("Erf"), Input: []string{"g_div"}, Output: []string{"g_erf"}},
		&onnxpb.NodeProto{Name: proto.String("gelu_add"), OpType: proto.String("Add"), Input: []string{"g_erf", "one"}, Output: []string{"g_add"}},
		&onnxpb.NodeProto{Name: proto.String("gelu_mul1"), OpType: proto.String("Mul"), Input: []string{"ff1_pre", "g_add"}, Output: []string{"g_mul1"}},
		&onnxpb.NodeProto{Name: proto.String("gelu_mul2"), OpType: proto.String("Mul"), Input: []string{"g_mul1", "half"}, Output: []string{"ff1_act"}},
		&onnxpb.NodeProto{Name: proto.String("ff2_mm"), OpType: proto.String("MatMul"), Input: []string{"ff1_act", "w2"}, Output: []string{"ff2_lin"}},
		&onnxpb.NodeProto{Name: proto.String("ff2_b"), OpType: proto.String("Add"), Input: []string{"ff2_lin", "b2"}, Output: []string{"ffn_out"}},
		&onnxpb.NodeProto{Name: proto.String("res2"), OpType: proto.String("Add"), Input: []string{"r1", "ffn_out"}, Output: []string{"y"}},
	)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("decomposed_transformer_block"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seqLen, hidden})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, seqLen, hidden})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("two", nil, []float32{2}),
				makeFloatInitializer("eps", nil, []float32{1e-5}),
				makeFloatInitializer("sqrt2", nil, []float32{float32(math.Sqrt2)}),
				makeFloatInitializer("one", nil, []float32{1}),
				makeFloatInitializer("half", nil, []float32{0.5}),
				makeFloatInitializer("attn_scale", nil, []float32{invSqrtD}),
				{Name: proto.String("shape_4d"), DataType: proto.Int32(7), Dims: []int64{4}, Int64Data: []int64{batch, seqLen, heads, headDim}},
				{Name: proto.String("shape_3d"), DataType: proto.Int32(7), Dims: []int64{3}, Int64Data: []int64{batch, seqLen, hidden}},
				makeFloatInitializer("ln1_gamma", []int64{hidden}, deterministicFloats(int(hidden), 8501)),
				makeFloatInitializer("ln1_beta", []int64{hidden}, deterministicFloats(int(hidden), 8502)),
				makeFloatInitializer("ln2_gamma", []int64{hidden}, deterministicFloats(int(hidden), 8503)),
				makeFloatInitializer("ln2_beta", []int64{hidden}, deterministicFloats(int(hidden), 8504)),
				makeFloatInitializer("wq", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 8505)),
				makeFloatInitializer("bq", []int64{hidden}, deterministicFloats(int(hidden), 8506)),
				makeFloatInitializer("wk", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 8507)),
				makeFloatInitializer("bk", []int64{hidden}, deterministicFloats(int(hidden), 8508)),
				makeFloatInitializer("wv", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 8509)),
				makeFloatInitializer("bv", []int64{hidden}, deterministicFloats(int(hidden), 8510)),
				makeFloatInitializer("wo", []int64{hidden, hidden}, deterministicFloats(int(hidden*hidden), 8511)),
				makeFloatInitializer("bo", []int64{hidden}, deterministicFloats(int(hidden), 8512)),
				makeFloatInitializer("w1", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 8513)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 8514)),
				makeFloatInitializer("w2", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 8515)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 8516)),
			},
			Node: nodes,
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func TestMetalDecomposedTransformerBlockFusion(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}

	const (
		batch   int64 = 2
		seqLen  int64 = 8
		heads   int64 = 4
		headDim int64 = 16
		ffn     int64 = 128
	)

	hidden := heads * headDim
	data := buildDecomposedTransformerBlockGraph(t, batch, seqLen, heads, headDim, ffn)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 8601)),
	}

	unoptModel := loadUnoptimizedModel(t, data, Options{Limits: largeModelLimits()})
	unoptOut, err := modelSession(t, unoptModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cpuModel := loadedModel(t, data, Options{Limits: largeModelLimits()})
	if len(cpuModel.plan.cpuFusedTranspose) != 1 {
		t.Fatalf("expected 1 CPU fused Transpose+MatMul in decomposed transformer block, got %d", len(cpuModel.plan.cpuFusedTranspose))
	}

	cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	compareOutputsAgainstCPU(t, unoptOut, cpuOut, 1e-4, 1e-4)

	for _, prec := range []struct {
		name string
		wp   WeightPrecision
		tol  float64
	}{
		{"FP32", WeightFloat32, 1e-4},
		{"FP16", WeightFloat16, 2e-2},
		{"BF16", WeightBFloat16, 1e-1},
	} {
		t.Run(prec.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp},
			})
			gpuSess := modelSession(t, gpuModel)
			gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			stats, statsErr := gpuSess.GPUStats()
			if statsErr != nil || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.DeviceOps != 17 {
				t.Fatalf("unexpected Metal decomposed transformer stats (%s): %+v err=%v", prec.name, stats, statsErr)
			}

			compareOutputsAgainstCPU(t, unoptOut, gpuOut, prec.tol, prec.tol)
		})
	}
}

func TestMetalONNX15HybridInterop(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}

	const (
		batch  int64 = 4
		seqLen int64 = 8
		dim    int64 = 32
	)

	// Pipeline:
	// x -> MatMul(w_in) -> Split(axis=-1, [16, 16]) -> (h_a, h_b)
	// h_a -> Slice(first 4 seq positions) -> MatMul(w_a) -> a_proj
	// h_b -> Slice(last 4 seq positions) + ConstantOfShape([batch, 4, 16], fill=0.25) -> MatMul(w_b) -> b_proj
	// a_proj + b_proj -> Relu -> y
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("metal_onnx15_hybrid"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seqLen, dim})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, seqLen / 2, dim / 2})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w_in", []int64{dim, dim}, deterministicFloats(int(dim*dim), 8701)),
				makeFloatInitializer("w_a", []int64{dim / 2, dim / 2}, deterministicFloats(int((dim/2)*(dim/2)), 8702)),
				makeFloatInitializer("w_b", []int64{dim / 2, dim / 2}, deterministicFloats(int((dim/2)*(dim/2)), 8703)),
				{Name: proto.String("s_front"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("e_front"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{seqLen / 2}},
				{Name: proto.String("s_back"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{seqLen / 2}},
				{Name: proto.String("e_back"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{seqLen}},
				{Name: proto.String("ax1"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
				{Name: proto.String("s_shape"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("e_shape"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{3}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm_in"), OpType: proto.String("MatMul"), Input: []string{"x", "w_in"}, Output: []string{"h_in"}},
				{
					Name:      proto.String("split"),
					OpType:    proto.String("Split"),
					Input:     []string{"h_in"},
					Output:    []string{"h_a", "h_b"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}, {Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				},
				{Name: proto.String("slice_a"), OpType: proto.String("Slice"), Input: []string{"h_a", "s_front", "e_front", "ax1"}, Output: []string{"a_slice"}},
				{Name: proto.String("slice_b"), OpType: proto.String("Slice"), Input: []string{"h_b", "s_back", "e_back", "ax1"}, Output: []string{"b_slice"}},
				// Dynamic Shape -> Slice -> ConstantOfShape (cannot be folded away because batch is dynamic if unfixed, or keep runtime ConstantOfShape by using dynamic shape).
				{Name: proto.String("b_shape"), OpType: proto.String("Shape"), Input: []string{"b_slice"}, Output: []string{"b_dims"}},
				{
					Name:   proto.String("cos_offset"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"b_dims"},
					Output: []string{"offset"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("fill", []int64{1}, []float32{0.25})},
					},
				},
				{Name: proto.String("b_shift"), OpType: proto.String("Add"), Input: []string{"b_slice", "offset"}, Output: []string{"b_shifted"}},
				{Name: proto.String("mm_a"), OpType: proto.String("MatMul"), Input: []string{"a_slice", "w_a"}, Output: []string{"a_proj"}},
				{Name: proto.String("mm_b"), OpType: proto.String("MatMul"), Input: []string{"b_shifted", "w_b"}, Output: []string{"b_proj"}},
				{Name: proto.String("merge"), OpType: proto.String("Add"), Input: []string{"a_proj", "b_proj"}, Output: []string{"sum"}},
				{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"sum"}, Output: []string{"y"}},
			},
		},
	}

	// Make x dynamic on batch so Shape->ConstantOfShape executes at runtime!
	wire.Graph.Input[0] = &onnxpb.ValueInfoProto{
		Name: proto.String("x"),
		Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
			ElemType: proto.Int32(1),
			Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
				{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
				{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
				{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}},
			}},
		}}},
	}
	wire.Graph.Output[0] = &onnxpb.ValueInfoProto{
		Name: proto.String("y"),
		Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
			ElemType: proto.Int32(1),
			Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
				{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
				{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen / 2}},
				{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim / 2}},
			}},
		}}},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{batch, seqLen, dim}, deterministicFloats(int(batch*seqLen*dim), 8704)),
	}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for _, prec := range []struct {
		name string
		wp   WeightPrecision
		tol  float64
	}{
		{"FP32", WeightFloat32, 1e-4},
		{"FP16", WeightFloat16, 2e-2},
		{"BF16", WeightBFloat16, 1e-1},
	} {
		t.Run(prec.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp},
			})
			gpuSess := modelSession(t, gpuModel)
			for repeat := 0; repeat < 2; repeat++ {
				gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
			}

			stats, statsErr := gpuSess.GPUStats()
			// DeviceOps: mm_in, split, slice_a, slice_b, cos_offset, b_shift, mm_a, mm_b, merge, act = 10.
			// HostFallbackOps: 0 (ConstantOfShape lowered to GPU Fill; b_shape uses Metal metadata).
			// ScopeSubmits: 1 (single-scope execution across Slice(outer>1) -> Shape -> ConstantOfShape -> Add).
			if statsErr != nil || stats.DeviceOps != 10 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
				t.Fatalf("unexpected Metal ONNX-15 hybrid stats (%s): %+v err=%v", prec.name, stats, statsErr)
			}
		})
	}
}

func TestMetalONNX16HybridInterop(t *testing.T) {
	if !metalAvailable() {
		t.Skip("Metal device unavailable in this build or host")
	}

	const (
		batch  int64 = 2
		seqLen int64 = 16
		dim    int64 = 64
	)

	// Scale w_in small and shift by 2.5 so GPU-produced values stay around ~2.5
	// (away from integer boundaries) before Cast(float32->int64->float32) across
	// FP32/FP16/BF16, while Pad and Expand run dynamically on GPU outputs.
	wInVals := deterministicFloats(int(dim*dim), 8801)
	for index := range wInVals {
		wInVals[index] *= 0.02
	}

	biasShiftVals := make([]float32, dim)
	for index := range biasShiftVals {
		biasShiftVals[index] = 2.5
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("onnx16_hybrid_interop"),
			Input: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}},
						}},
					}}},
				},
			},
			Output: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}},
						}},
					}}},
				},
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w_in", []int64{dim, dim}, wInVals),
				makeFloatInitializer("shift_25", []int64{1, 1, dim}, biasShiftVals),
				makeFloatInitializer("bias_vec", []int64{1, 1, dim}, deterministicFloats(int(dim), 8802)),
				makeFloatInitializer("w_out", []int64{dim, dim}, deterministicFloats(int(dim*dim), 8803)),
				{Name: proto.String("pads_reflect"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{1, 1}},
				{Name: proto.String("pads_crop"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{-1, -1}},
				{Name: proto.String("ax1"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm_in"), OpType: proto.String("MatMul"), Input: []string{"x", "w_in"}, Output: []string{"h_raw"}},
				{Name: proto.String("h_shift"), OpType: proto.String("Add"), Input: []string{"h_raw", "shift_25"}, Output: []string{"h_in"}},
				{Name: proto.String("h_shape"), OpType: proto.String("Shape"), Input: []string{"h_in"}, Output: []string{"h_dims"}},
				{Name: proto.String("expand_bias"), OpType: proto.String("Expand"), Input: []string{"bias_vec", "h_dims"}, Output: []string{"bias_exp"}},
				{Name: proto.String("cast_i64"), OpType: proto.String("Cast"), Input: []string{"h_in"}, Output: []string{"h_i64"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}}},
				{Name: proto.String("cast_f32"), OpType: proto.String("Cast"), Input: []string{"h_i64"}, Output: []string{"h_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
				{Name: proto.String("pad_reflect"), OpType: proto.String("Pad"), Input: []string{"h_in", "pads_reflect", "", "ax1"}, Output: []string{"h_pad"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("reflect")}}},
				{Name: proto.String("pad_crop"), OpType: proto.String("Pad"), Input: []string{"h_pad", "pads_crop", "", "ax1"}, Output: []string{"h_crop"}},
				{Name: proto.String("add_cast"), OpType: proto.String("Add"), Input: []string{"h_crop", "h_f32"}, Output: []string{"h_sum"}},
				{Name: proto.String("add_bias"), OpType: proto.String("Add"), Input: []string{"h_sum", "bias_exp"}, Output: []string{"h_biased"}},
				{Name: proto.String("mm_out"), OpType: proto.String("MatMul"), Input: []string{"h_biased", "w_out"}, Output: []string{"proj"}},
				{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"proj"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{batch, seqLen, dim}, deterministicFloats(int(batch*seqLen*dim), 8804)),
	}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for _, prec := range []struct {
		name string
		wp   WeightPrecision
		tol  float64
	}{
		{"FP32", WeightFloat32, 1e-4},
		{"FP16", WeightFloat16, 2e-2},
		{"BF16", WeightBFloat16, 1e-1},
	} {
		t.Run(prec.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp},
			})
			gpuSess := modelSession(t, gpuModel)
			for repeat := 0; repeat < 2; repeat++ {
				gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
			}

			stats, statsErr := gpuSess.GPUStats()
			// DeviceOps: mm_in, h_shift, expand_bias, cast_i64, cast_f32, pad_reflect, pad_crop, add_cast, add_bias, fused(mm_out+act) = 10.
			// HostFallbackOps: 0 (cast_i64 now lowered in-scope to GPU Int32 via neuralnetwork v0.41.0; h_shape reads GPU metadata).
			// ScopeSubmits: 1 (single uninterrupted GPU scope).
			if statsErr != nil || stats.DeviceOps != 10 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
				t.Fatalf("unexpected Metal ONNX-16 hybrid stats (%s): %+v err=%v", prec.name, stats, statsErr)
			}
		})
	}
}

func TestMetalClipLeakyReluAndIdentityCast(t *testing.T) {
	requireMetal(t)

	t.Run("clip_variants_no_weight_upload", func(t *testing.T) {
		type testcase struct {
			name       string
			init       []*onnxpb.TensorProto
			nodeInputs []string
		}

		tests := []testcase{
			{
				name: "relu6_0_to_6",
				init: []*onnxpb.TensorProto{
					makeFloatInitializer("cmin", nil, []float32{0}),
					makeFloatInitializer("cmax", nil, []float32{6}),
				},
				nodeInputs: []string{"x", "cmin", "cmax"},
			},
			{
				name: "unbounded_min_omitted",
				init: []*onnxpb.TensorProto{
					makeFloatInitializer("cmax", nil, []float32{3.5}),
				},
				nodeInputs: []string{"x", "", "cmax"},
			},
			{
				name: "unbounded_max_omitted",
				init: []*onnxpb.TensorProto{
					makeFloatInitializer("cmin", nil, []float32{-2.5}),
				},
				nodeInputs: []string{"x", "cmin"},
			},
			{
				name:       "unbounded_both_omitted",
				nodeInputs: []string{"x"},
			},
			{
				name: "equal_bounds",
				init: []*onnxpb.TensorProto{
					makeFloatInitializer("cmin", nil, []float32{1.25}),
					makeFloatInitializer("cmax", nil, []float32{1.25}),
				},
				nodeInputs: []string{"x", "cmin", "cmax"},
			},
		}

		x := floatTensor(t, []int64{4, 16}, deterministicFloats(64, 9101))
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
					Graph: &onnxpb.GraphProto{
						Name:        proto.String("clip_" + tt.name),
						Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{4, 16})},
						Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{4, 16})},
						Initializer: tt.init,
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: tt.nodeInputs, Output: []string{"y"}},
						},
					},
				}

				data := modelBytes(t, wire)
				cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
				if modelStats := gpuModel.GPUStats(); modelStats.WeightTensors != 0 || modelStats.WeightBytes != 0 {
					t.Fatalf("expected scalar Clip bounds not to upload to GPU, got %+v", modelStats)
				}

				gpuSess := modelSession(t, gpuModel)
				gpuOut, err := gpuSess.Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				stats, err := gpuSess.GPUStats()
				if err != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("unexpected Clip stats (%s): %+v err=%v", tt.name, stats, err)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-6, 1e-6)
			})
		}
	})

	t.Run("clip_dynamic_and_invalid_bounds_fallback", func(t *testing.T) {
		x := floatTensor(t, []int64{2, 8}, deterministicFloats(16, 9102))
		dynMin := floatTensor(t, nil, []float32{-1})

		dynWire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("clip_dynamic_bound"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 8}),
					makeFixedFloatValueInfo("cmin", nil),
				},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 8})},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"x", "cmin"}, Output: []string{"y"}},
				},
			},
		}

		dynData := modelBytes(t, dynWire)
		cpuOut, err := modelSession(t, loadedModel(t, dynData, Options{})).Run(context.Background(), map[string]*Tensor{"x": x, "cmin": dynMin}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, dynData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), map[string]*Tensor{"x": x, "cmin": dynMin}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 0 || stats.HostFallbackOps != 1 {
			t.Fatalf("expected dynamic Clip to fall back cleanly to CPU, got %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-6, 1e-6)

		invertedWire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("clip_min_gt_max"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 8})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 8})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("cmin", nil, []float32{5}),
					makeFloatInitializer("cmax", nil, []float32{1}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"x", "cmin", "cmax"}, Output: []string{"y"}},
				},
			},
		}

		invData := modelBytes(t, invertedWire)
		invCPU, err := modelSession(t, loadedModel(t, invData, Options{})).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		invSess := modelSession(t, loadedModel(t, invData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		invGPU, err := invSess.Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		invStats, err := invSess.GPUStats()
		if err != nil || invStats.DeviceOps != 0 || invStats.HostFallbackOps != 1 {
			t.Fatalf("expected invalid Clip bounds to fall back cleanly to CPU, got %+v err=%v", invStats, err)
		}

		compareOutputsAgainstCPU(t, invCPU, invGPU, 1e-6, 1e-6)
	})

	t.Run("leaky_relu_and_identity_cast", func(t *testing.T) {
		x := floatTensor(t, []int64{4, 16}, deterministicFloats(64, 9103))
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("lrelu_identity_cast"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{4, 16})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{4, 16})},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("cast_f32"),
						OpType:    proto.String("Cast"),
						Input:     []string{"x"},
						Output:    []string{"x_cast"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
					},
					{
						Name:      proto.String("lrelu"),
						OpType:    proto.String("LeakyRelu"),
						Input:     []string{"x_cast"},
						Output:    []string{"y"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.2)}},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), map[string]*Tensor{"x": x}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected identity Cast + LeakyRelu stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-6, 1e-6)
	})
}

func TestMetalResNetBottleneckB16ActivationFloat16(t *testing.T) {
	requireMetal(t)

	graph := buildResNetBottleneckConcatGraph(t, 16, 64, 32, 32)
	x, err := NewFloat32([]int64{16, 64, 32, 32}, deterministicFloats(16*64*32*32, 1501))
	if err != nil {
		t.Fatal(err)
	}

	inputs := map[string]*Tensor{"x": x}
	cpuModel := loadedModel(t, graph, Options{Limits: largeModelLimits()})
	cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	fp32Model := loadedModel(t, graph, Options{
		Limits:    largeModelLimits(),
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32, ActivationPrecision: ActivationFloat32},
	})
	fp32Sess := modelSession(t, fp32Model)
	fp32Out, err := fp32Sess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	fp32Stats, err := fp32Sess.GPUStats()
	if err != nil {
		t.Fatal(err)
	}

	fp16Model := loadedModel(t, graph, Options{
		Limits:    largeModelLimits(),
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
	})
	if modelStats := fp16Model.GPUStats(); modelStats.ActivationPrecision != ActivationFloat16 || modelStats.WeightPrecision != WeightFloat16 {
		t.Fatalf("unexpected model GPUStats: %+v", modelStats)
	}

	fp16Sess := modelSession(t, fp16Model)
	var fp16Out []NamedTensor
	for repeat := 0; repeat < 2; repeat++ {
		if fp16Out, err = fp16Sess.Run(context.Background(), inputs, RunOptions{}); err != nil {
			t.Fatal(err)
		}
	}

	fp16Stats, err := fp16Sess.GPUStats()
	if err != nil {
		t.Fatal(err)
	}

	if fp16Stats.DeviceOps != 13 || fp16Stats.HostFallbackOps != 0 || fp16Stats.ScopeSubmits != 1 {
		t.Fatalf("unexpected ResNetBottleneck_B16 FP16 activation stats: %+v", fp16Stats)
	}

	if fp16Stats.ActivationBytes > fp32Stats.ActivationBytes*75/100 {
		t.Fatalf("expected >=25%% lower ActivationBytes in ActivationFloat16 (including boundary Float32 staging): fp16=%d fp32=%d", fp16Stats.ActivationBytes, fp32Stats.ActivationBytes)
	}

	t.Logf("ResNetBottleneck_B16 FP32=%+v", fp32Stats)
	t.Logf("ResNetBottleneck_B16 FP16_ActFP16=%+v", fp16Stats)

	compareOutputsAgainstCPU(t, cpuOut, fp16Out, 8e-2, 8e-2)
	compareOutputsAgainstCPU(t, fp32Out, fp16Out, 8e-2, 8e-2)
}

func TestMetalActivationFloat16MixedOpResidency(t *testing.T) {
	requireMetal(t)

	// Exercises unfolded BatchNormalization, Clip, LeakyRelu, MaxPool, AveragePool,
	// Concat, Transpose, Reshape, Flatten, Identity Cast(float32->float32), and
	// fallback transition to Gemm (float32) under ActivationFloat16.
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("act_fp16_mixed_ops"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 8, 8, 8})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("c_w", []int64{8, 8, 3, 3}, scaledDeterministicFloats(8*8*9, 9201, 0.15)),
				makeFloatInitializer("c_b", []int64{8}, scaledDeterministicFloats(8, 9202, 0.05)),
				makeFloatInitializer("bn_s", []int64{8}, positiveFloats(8, 9203)),
				makeFloatInitializer("bn_b", []int64{8}, scaledDeterministicFloats(8, 9204, 0.05)),
				makeFloatInitializer("bn_m", []int64{8}, scaledDeterministicFloats(8, 9205, 0.05)),
				makeFloatInitializer("bn_v", []int64{8}, positiveFloats(8, 9206)),
				makeFloatInitializer("cmin", nil, []float32{-1.0}),
				makeFloatInitializer("cmax", nil, []float32{6.0}),
				makeInt64Initializer("rs_4d", []int64{4}, []int64{2, 8, 8, 4}),
				makeFloatInitializer("fc_w", []int64{256, 4}, scaledDeterministicFloats(256*4, 9207, 0.1)),
				makeFloatInitializer("fc_b", []int64{4}, scaledDeterministicFloats(4, 9208, 0.05)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"x", "c_w", "c_b"},
					Output: []string{"c_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
					},
				},
				{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"c_out", "cmin", "cmax"}, Output: []string{"clip_out"}},
				{Name: proto.String("bn"), OpType: proto.String("BatchNormalization"), Input: []string{"clip_out", "bn_s", "bn_b", "bn_m", "bn_v"}, Output: []string{"bn_out"}},
				{
					Name:      proto.String("lrelu"),
					OpType:    proto.String("LeakyRelu"),
					Input:     []string{"bn_out"},
					Output:    []string{"lr_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.1)}},
				},
				{Name: proto.String("res"), OpType: proto.String("Add"), Input: []string{"x", "lr_out"}, Output: []string{"res_out"}},
				{
					Name:      proto.String("cast_id"),
					OpType:    proto.String("Cast"),
					Input:     []string{"res_out"},
					Output:    []string{"cast_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
				{
					Name:   proto.String("mp"),
					OpType: proto.String("MaxPool"),
					Input:  []string{"cast_out"},
					Output: []string{"mp_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				},
				{
					Name:   proto.String("ap"),
					OpType: proto.String("AveragePool"),
					Input:  []string{"cast_out"},
					Output: []string{"ap_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				},
				{
					Name:      proto.String("cat"),
					OpType:    proto.String("Concat"),
					Input:     []string{"mp_out", "ap_out"},
					Output:    []string{"cat_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
				{Name: proto.String("rs"), OpType: proto.String("Reshape"), Input: []string{"cat_out", "rs_4d"}, Output: []string{"rs_out"}},
				{
					Name:      proto.String("tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"rs_out"},
					Output:    []string{"tr_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}}},
				},
				{Name: proto.String("flat"), OpType: proto.String("Flatten"), Input: []string{"tr_out"}, Output: []string{"flat_out"}},
				{Name: proto.String("fc"), OpType: proto.String("Gemm"), Input: []string{"flat_out", "fc_w", "fc_b"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	x := floatTensor(t, []int64{2, 8, 8, 8}, deterministicFloats(2*8*8*8, 9209))
	inputs := map[string]*Tensor{"x": x}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuModel := loadedModel(t, data, Options{
		Limits:    largeModelLimits(),
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
	})
	gpuSess := modelSession(t, gpuModel)
	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.DeviceOps != 13 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
		t.Fatalf("unexpected mixed FP16 activation stats: %+v err=%v", stats, err)
	}

	compareOutputsAgainstCPU(t, cpuOut, gpuOut, 3e-2, 3e-2)
}

func TestMetalActivationFloat16DeferredTransposeFallback(t *testing.T) {
	requireMetal(t)

	rsShapeInfo := &onnxpb.ValueInfoProto{
		Name: proto.String("rs_shape"),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(onnxpb.TensorProto_INT64)),
					Shape: &onnxpb.TensorShapeProto{
						Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "rank"}},
						},
					},
				},
			},
		},
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("act_fp16_deferred_transpose_fallback"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{1, 4, 2, 3}),
				makeFixedFloatValueInfo("a", []int64{1, 4, 2, 3}),
				rsShapeInfo,
			},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 1, 1, 1, 4, 2, 2})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("c_w", []int64{4, 4, 1, 1}, scaledDeterministicFloats(4*4, 9301, 0.25)),
				makeFloatInitializer("c_b", []int64{4}, scaledDeterministicFloats(4, 9302, 0.05)),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("conv"), OpType: proto.String("Conv"), Input: []string{"x", "c_w", "c_b"}, Output: []string{"c_out"}},
				{Name: proto.String("rs"), OpType: proto.String("Reshape"), Input: []string{"a", "rs_shape"}, Output: []string{"a_7d"}},
				{
					Name:      proto.String("tr"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"c_out"},
					Output:    []string{"tr_out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 3, 2}}},
				},
				{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"a_7d", "tr_out"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	x := floatTensor(t, []int64{1, 4, 2, 3}, deterministicFloats(1*4*2*3, 9303))
	a := floatTensor(t, []int64{1, 4, 2, 3}, deterministicFloats(1*4*2*3, 9304))
	rsShape, err := NewInt64([]int64{7}, []int64{1, 1, 1, 1, 4, 2, 3})
	if err != nil {
		t.Fatal(err)
	}

	inputs := map[string]*Tensor{"x": x, "a": a, "rs_shape": rsShape}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuModel := loadedModel(t, data, Options{
		Limits:    largeModelLimits(),
		Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
	})
	gpuSess := modelSession(t, gpuModel)
	for repeat := 0; repeat < 2; repeat++ {
		gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 2e-2, 2e-2)
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 1 || stats.ScopeSubmits != 2 || stats.HostDownloads != 2 {
		t.Fatalf("unexpected deferred transpose fallback stats: %+v err=%v", stats, err)
	}
}

func TestMetalPadConvBatchNormFusionParity(t *testing.T) {
	requireMetal(t)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("metal_pad_conv_bn"),
			Input:  []*onnxpb.ValueInfoProto{makeDynamic4DFloatValueInfo("x", "batch", 4, 7, 9)},
			Output: []*onnxpb.ValueInfoProto{makeDynamic4DFloatValueInfo("y", "batch", 6, 9, 11)},
			Initializer: []*onnxpb.TensorProto{
				makeInt64Initializer("pads", []int64{4}, []int64{1, 2, 2, 1}),
				makeInt64Initializer("axes", []int64{2}, []int64{2, 3}),
				makeFloatInitializer("zero", nil, []float32{0}),
				makeFloatInitializer("w", []int64{6, 2, 3, 3}, scaledDeterministicFloats(6*2*3*3, 9401, 0.25)),
				makeFloatInitializer("b", []int64{6}, scaledDeterministicFloats(6, 9402, 0.05)),
				makeFloatInitializer("bn_s", []int64{6}, positiveFloats(6, 9403)),
				makeFloatInitializer("bn_b", []int64{6}, scaledDeterministicFloats(6, 9404, 0.05)),
				makeFloatInitializer("bn_m", []int64{6}, scaledDeterministicFloats(6, 9405, 0.05)),
				makeFloatInitializer("bn_v", []int64{6}, positiveFloats(6, 9406)),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("pad"), OpType: proto.String("Pad"), Input: []string{"x", "pads", "zero", "axes"}, Output: []string{"padded"}},
				{
					Name:   proto.String("conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"padded", "w", "b"},
					Output: []string{"conv_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0, 0, 1}},
						{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
					},
				},
				{
					Name:      proto.String("bn"),
					OpType:    proto.String("BatchNormalization"),
					Input:     []string{"conv_out", "bn_s", "bn_b", "bn_m", "bn_v"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)}},
				},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuModel := loadedModel(t, data, Options{Limits: largeModelLimits()})
	cpuSess := modelSession(t, cpuModel)

	cases := []struct {
		name string
		wp   WeightPrecision
		ap   ActivationPrecision
		atol float64
		rtol float64
	}{
		{"FP32", WeightFloat32, ActivationFloat32, 1e-4, 1e-4},
		{"FP16", WeightFloat16, ActivationFloat32, 2e-2, 2e-2},
		{"FP16_ActFP16", WeightFloat16, ActivationFloat16, 3e-2, 3e-2},
		{"BF16", WeightBFloat16, ActivationFloat32, 1e-1, 1e-1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tc.wp, ActivationPrecision: tc.ap},
			})
			gpuSess := modelSession(t, gpuModel)

			for _, batch := range []int64{1, 3} {
				inputs := map[string]*Tensor{
					"x": floatTensor(t, []int64{batch, 4, 7, 9}, deterministicFloats(int(batch*4*7*9), 9407+int(batch))),
				}

				cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.atol, tc.rtol)
			}

			stats, err := gpuSess.GPUStats()
			if err != nil {
				t.Fatal(err)
			}

			if stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
				t.Fatalf("unexpected Pad+Conv+BN Metal stats (%s): %+v", tc.name, stats)
			}

			modelStats := gpuModel.GPUStats()
			if modelStats.WeightTensors != 2 {
				t.Fatalf("expected 2 folded weight tensors (%s), got %+v", tc.name, modelStats)
			}
		})
	}
}

func makeFixedInt64ValueInfo(name string, shape []int64) (out *onnxpb.ValueInfoProto) {
	dims := make([]*onnxpb.TensorShapeProto_Dimension, len(shape))
	for i, dim := range shape {
		dims[i] = &onnxpb.TensorShapeProto_Dimension{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(7),
					Shape:    &onnxpb.TensorShapeProto{Dim: dims},
				},
			},
		},
	}
}

func TestMetalExpandParity(t *testing.T) {
	requireMetal(t)

	type testcase struct {
		name         string
		inShape      []int64
		targetShape  []int64
		outShape     []int64
		vals         []float32
		int64Vals    []int64
		isInt64      bool
		bitExact     bool
		wantDevice   int
		wantFallback int
		wantSubmits  int
	}

	tests := []testcase{
		{
			name:         "1d_to_4d",
			inShape:      []int64{4},
			targetShape:  []int64{2, 3, 2, 4},
			outShape:     []int64{2, 3, 2, 4},
			vals:         deterministicFloats(4, 9501),
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "minilm_mask_4d",
			inShape:      []int64{4, 1, 1, 32},
			targetShape:  []int64{4, 1, 32, 32},
			outShape:     []int64{4, 1, 32, 32},
			vals:         deterministicFloats(4*32, 9502),
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "identity_expand",
			inShape:      []int64{2, 3, 4},
			targetShape:  []int64{2, 3, 4},
			outShape:     []int64{2, 3, 4},
			vals:         deterministicFloats(2*3*4, 9503),
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name: "special_ieee754_values",
			inShape: []int64{
				1, 8,
			},
			targetShape: []int64{3, 8},
			outShape:    []int64{3, 8},
			vals: []float32{
				0.0,
				float32(math.Copysign(0, -1)),
				float32(math.Inf(1)),
				float32(math.Inf(-1)),
				float32(math.NaN()),
				1e-30,
				-1e-30,
				3.5,
			},
			bitExact:     true,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "fallback_int64",
			inShape:      []int64{1, 4},
			targetShape:  []int64{3, 4},
			outShape:     []int64{3, 4},
			int64Vals:    []int64{1, -2, 3, 4},
			isInt64:      true,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "fallback_rank0",
			inShape:      nil,
			targetShape:  []int64{2, 3},
			outShape:     []int64{2, 3},
			vals:         []float32{2.25},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:         "fallback_rank7",
			inShape:      []int64{1, 1, 1, 1, 1, 1, 2},
			targetShape:  []int64{1, 2, 1, 1, 1, 1, 2},
			outShape:     []int64{1, 2, 1, 1, 1, 1, 2},
			vals:         []float32{1.25, -2.5},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:         "zero_element_in_scope",
			inShape:      []int64{0, 3},
			targetShape:  []int64{2, 0, 3},
			outShape:     []int64{2, 0, 3},
			vals:         nil,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				inInfo  *onnxpb.ValueInfoProto
				outInfo *onnxpb.ValueInfoProto
				xTensor *Tensor
			)

			if tc.isInt64 {
				inInfo = makeFixedInt64ValueInfo("x", tc.inShape)
				outInfo = makeFixedInt64ValueInfo("y", tc.outShape)
				xTensor = intTensor(t, tc.inShape, tc.int64Vals)
			} else {
				inInfo = makeFixedFloatValueInfo("x", tc.inShape)
				outInfo = makeFixedFloatValueInfo("y", tc.outShape)
				xTensor = floatTensor(t, tc.inShape, tc.vals)
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("expand_" + tc.name),
					Input:  []*onnxpb.ValueInfoProto{inInfo},
					Output: []*onnxpb.ValueInfoProto{outInfo},
					Initializer: []*onnxpb.TensorProto{
						makeInt64Initializer("shape", []int64{int64(len(tc.targetShape))}, tc.targetShape),
					},
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("exp"), OpType: proto.String("Expand"), Input: []string{"x", "shape"}, Output: []string{"y"}},
					},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{"x": xTensor}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
			}))

			var gpuOut []NamedTensor
			for repeat := range 2 {
				gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatalf("repeat %d failed: %v", repeat, err)
				}
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback || stats.ScopeSubmits != tc.wantSubmits {
				t.Fatalf("unexpected Expand stats (%s): %+v err=%v", tc.name, stats, err)
			}

			if tc.bitExact {
				gotVals, gotErr := gpuOut[0].Tensor.Float32Values()
				if gotErr != nil {
					t.Fatal(gotErr)
				}

				wantVals, wantErr := cpuOut[0].Tensor.Float32Values()
				if wantErr != nil {
					t.Fatal(wantErr)
				}

				if len(gotVals) != len(wantVals) {
					t.Fatalf("length mismatch: got %d want %d", len(gotVals), len(wantVals))
				}

				for i := range wantVals {
					if math.IsNaN(float64(wantVals[i])) {
						if !math.IsNaN(float64(gotVals[i])) {
							t.Fatalf("index %d: expected NaN, got %v", i, gotVals[i])
						}

						continue
					}

					if math.Float32bits(gotVals[i]) != math.Float32bits(wantVals[i]) {
						t.Fatalf("index %d bit mismatch: got %#x (%v), want %#x (%v)", i, math.Float32bits(gotVals[i]), gotVals[i], math.Float32bits(wantVals[i]), wantVals[i])
					}
				}
			} else if tc.isInt64 {
				gotVals, gotErr := gpuOut[0].Tensor.Int64Values()
				if gotErr != nil {
					t.Fatal(gotErr)
				}

				wantVals, wantErr := cpuOut[0].Tensor.Int64Values()
				if wantErr != nil {
					t.Fatal(wantErr)
				}

				if !slices.Equal(gotVals, wantVals) {
					t.Fatalf("int64 mismatch: got %v want %v", gotVals, wantVals)
				}
			} else {
				compareOutputsAgainstCPU(t, cpuOut, gpuOut, 0, 0)
			}
		})
	}
}

func TestMetalSplitParity(t *testing.T) {
	requireMetal(t)

	type testcase struct {
		name         string
		inShape      []int64
		axis         int64
		splits       []int64
		useNumOut    bool
		isInt64      bool
		wantDevice   int
		wantFallback int
		wantSubmits  int
	}

	tests := []testcase{
		{
			name:         "outer1_even",
			inShape:      []int64{1, 12, 8},
			axis:         1,
			splits:       []int64{4, 4, 4},
			useNumOut:    true,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "outer1_uneven",
			inShape:      []int64{1, 9, 16},
			axis:         1,
			splits:       []int64{2, 3, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "outer_many_equal_qkv",
			inShape:      []int64{4, 32, 1152},
			axis:         -1,
			splits:       []int64{384, 384, 384},
			useNumOut:    true,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "outer_many_single_output",
			inShape:      []int64{3, 4, 8},
			axis:         1,
			splits:       []int64{4},
			useNumOut:    true,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "fallback_outer_many_uneven",
			inShape:      []int64{4, 9, 8},
			axis:         1,
			splits:       []int64{2, 3, 4},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:         "fallback_empty_output",
			inShape:      []int64{1, 4, 8},
			axis:         1,
			splits:       []int64{0, 4},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:         "fallback_int64",
			inShape:      []int64{1, 6, 4},
			axis:         1,
			splits:       []int64{2, 4},
			isInt64:      true,
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			normAxis := int(tc.axis)
			if normAxis < 0 {
				normAxis += len(tc.inShape)
			}

			var (
				inInfo   *onnxpb.ValueInfoProto
				outInfos = make([]*onnxpb.ValueInfoProto, len(tc.splits))
				outNames = make([]string, len(tc.splits))
				inits    []*onnxpb.TensorProto
				nodeIns  = []string{"x"}
				attrs    = []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.axis)}}
				xTensor  *Tensor
			)

			elems := int(metalShapeElements(tc.inShape))
			if tc.isInt64 {
				inInfo = makeFixedInt64ValueInfo("x", tc.inShape)
				vals := make([]int64, elems)
				for i := range vals {
					vals[i] = int64(i) - 10
				}

				xTensor = intTensor(t, tc.inShape, vals)
			} else {
				inInfo = makeFixedFloatValueInfo("x", tc.inShape)
				xTensor = floatTensor(t, tc.inShape, deterministicFloats(elems, 9601))
			}

			for i, size := range tc.splits {
				name := fmt.Sprintf("y%d", i)
				outNames[i] = name
				outShape := slices.Clone(tc.inShape)
				outShape[normAxis] = size
				if tc.isInt64 {
					outInfos[i] = makeFixedInt64ValueInfo(name, outShape)
				} else {
					outInfos[i] = makeFixedFloatValueInfo(name, outShape)
				}
			}

			if tc.useNumOut {
				attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(len(tc.splits)))})
			} else {
				inits = append(inits, makeInt64Initializer("split_sizes", []int64{int64(len(tc.splits))}, tc.splits))
				nodeIns = append(nodeIns, "split_sizes")
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("split_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{inInfo},
					Output:      outInfos,
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("sp"), OpType: proto.String("Split"), Input: nodeIns, Output: outNames, Attribute: attrs},
					},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{"x": xTensor}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
			}))

			var gpuOut []NamedTensor
			for repeat := range 2 {
				gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatalf("repeat %d failed: %v", repeat, err)
				}
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback || stats.ScopeSubmits != tc.wantSubmits {
				t.Fatalf("unexpected Split stats (%s): %+v err=%v", tc.name, stats, err)
			}

			if tc.isInt64 {
				for i := range cpuOut {
					gotVals, gotErr := gpuOut[i].Tensor.Int64Values()
					if gotErr != nil {
						t.Fatal(gotErr)
					}

					wantVals, wantErr := cpuOut[i].Tensor.Int64Values()
					if wantErr != nil {
						t.Fatal(wantErr)
					}

					if !slices.Equal(gotVals, wantVals) {
						t.Fatalf("output %d int64 mismatch: got %v want %v", i, gotVals, wantVals)
					}
				}
			} else {
				compareOutputsAgainstCPU(t, cpuOut, gpuOut, 0, 0)
			}
		})
	}
}

func TestMetalReduceMeanParity(t *testing.T) {
	requireMetal(t)

	type testcase struct {
		name         string
		opset        int64
		inShape      []int64
		axes         []int64
		keepdims     int64
		outShape     []int64
		wantDevice   int
		wantFallback int
		wantSubmits  int
	}

	tests := []testcase{
		{
			name:         "opset13_axis0_keepdims0",
			opset:        13,
			inShape:      []int64{4, 8, 16},
			axes:         []int64{0},
			keepdims:     0,
			outShape:     []int64{8, 16},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset13_axis0_keepdims1",
			opset:        13,
			inShape:      []int64{4, 8, 16},
			axes:         []int64{0},
			keepdims:     1,
			outShape:     []int64{1, 8, 16},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset20_minilm_num_axis1_keepdims0",
			opset:        20,
			inShape:      []int64{4, 32, 384},
			axes:         []int64{1},
			keepdims:     0,
			outShape:     []int64{4, 384},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset20_minilm_den_axis1_keepdims0",
			opset:        20,
			inShape:      []int64{4, 32, 1},
			axes:         []int64{1},
			keepdims:     0,
			outShape:     []int64{4, 1},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset20_axis_neg1_keepdims1",
			opset:        20,
			inShape:      []int64{4, 16, 32},
			axes:         []int64{-1},
			keepdims:     1,
			outShape:     []int64{4, 16, 1},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset20_1d_to_scalar",
			opset:        20,
			inShape:      []int64{8},
			axes:         []int64{0},
			keepdims:     0,
			outShape:     nil,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "contiguous_multi_axis_metal",
			opset:        20,
			inShape:      []int64{2, 4, 8},
			axes:         []int64{1, 2},
			keepdims:     0,
			outShape:     []int64{2},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "fallback_noncontiguous_multi_axis",
			opset:        20,
			inShape:      []int64{2, 4, 8},
			axes:         []int64{0, 2},
			keepdims:     0,
			outShape:     []int64{4},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:         "fallback_empty",
			opset:        20,
			inShape:      []int64{0, 4},
			axes:         []int64{0},
			keepdims:     1,
			outShape:     []int64{1, 4},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				inits   []*onnxpb.TensorProto
				nodeIns = []string{"x"}
				attrs   = []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.keepdims)}}
			)

			if tc.opset >= 18 {
				inits = append(inits, makeInt64Initializer("axes", []int64{int64(len(tc.axes))}, tc.axes))
				nodeIns = append(nodeIns, "axes")
			} else {
				attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.axes})
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tc.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("reducemean_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.inShape)},
					Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", tc.outShape)},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: nodeIns, Output: []string{"y"}, Attribute: attrs},
					},
				},
			}

			data := modelBytes(t, wire)
			elems := int(metalShapeElements(tc.inShape))
			var xVals []float32
			if elems > 0 {
				xVals = deterministicFloats(elems, 9701)
			}

			inputs := map[string]*Tensor{"x": floatTensor(t, tc.inShape, xVals)}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
			}))

			var gpuOut []NamedTensor
			for repeat := range 2 {
				gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatalf("repeat %d failed: %v", repeat, err)
				}
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback || stats.ScopeSubmits != tc.wantSubmits {
				t.Fatalf("unexpected ReduceMean stats (%s): %+v err=%v", tc.name, stats, err)
			}

			if elems == 0 {
				gotVals, gotErr := gpuOut[0].Tensor.Float32Values()
				if gotErr != nil {
					t.Fatal(gotErr)
				}

				for i, v := range gotVals {
					if !math.IsNaN(float64(v)) {
						t.Fatalf("expected NaN at %d for empty ReduceMean, got %v", i, v)
					}
				}

				return
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
		})
	}
}

func TestMetalSliceParity(t *testing.T) {
	requireMetal(t)

	type testcase struct {
		name         string
		inShape      []int64
		starts       []int64
		ends         []int64
		axes         []int64
		steps        []int64
		outShape     []int64
		isInt64      bool
		wantDevice   int
		wantFallback int
		wantSubmits  int
	}

	tests := []testcase{
		{
			name:         "minilm_pos_slice",
			inShape:      []int64{1, 512, 384},
			starts:       []int64{0},
			ends:         []int64{32},
			axes:         []int64{1},
			outShape:     []int64{1, 32, 384},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "negative_step",
			inShape:      []int64{1, 16, 8},
			starts:       []int64{14},
			ends:         []int64{2},
			axes:         []int64{1},
			steps:        []int64{-3},
			outShape:     []int64{1, 4, 8},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "negative_bounds",
			inShape:      []int64{1, 10, 4},
			starts:       []int64{-4},
			ends:         []int64{-1},
			axes:         []int64{1},
			outShape:     []int64{1, 3, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "identity_full_slice",
			inShape:      []int64{2, 4, 8},
			starts:       []int64{0},
			ends:         []int64{4},
			axes:         []int64{1},
			outShape:     []int64{2, 4, 8},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "multi_input_single_effective_axis",
			inShape:      []int64{1, 12, 8},
			starts:       []int64{0, 2},
			ends:         []int64{1, 7},
			axes:         []int64{0, 1},
			steps:        []int64{1, 2},
			outShape:     []int64{1, 3, 8},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "outer_gt_1",
			inShape:      []int64{4, 8, 16},
			starts:       []int64{1},
			ends:         []int64{5},
			axes:         []int64{1},
			outShape:     []int64{4, 4, 16},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "whisper_axis3_outer_gt_1",
			inShape:      []int64{1, 1, 2, 3},
			starts:       []int64{0},
			ends:         []int64{2},
			axes:         []int64{3},
			outShape:     []int64{1, 1, 2, 2},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "outer_gt_1_axis3",
			inShape:      []int64{2, 3, 2, 3},
			starts:       []int64{0},
			ends:         []int64{2},
			axes:         []int64{3},
			outShape:     []int64{2, 3, 2, 2},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "strided_outer_gt_1",
			inShape:      []int64{2, 6, 4},
			starts:       []int64{1},
			ends:         []int64{6},
			axes:         []int64{1},
			steps:        []int64{2},
			outShape:     []int64{2, 3, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "negative_step_outer_gt_1",
			inShape:      []int64{2, 6, 4},
			starts:       []int64{5},
			ends:         []int64{0},
			axes:         []int64{1},
			steps:        []int64{-2},
			outShape:     []int64{2, 3, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "fallback_rank_gt_6",
			inShape:      []int64{2, 1, 1, 1, 1, 1, 4},
			starts:       []int64{1},
			ends:         []int64{3},
			axes:         []int64{6},
			outShape:     []int64{2, 1, 1, 1, 1, 1, 2},
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:         "multi_axis_gpu",
			inShape:      []int64{1, 8, 8},
			starts:       []int64{1, 2},
			ends:         []int64{5, 6},
			axes:         []int64{1, 2},
			outShape:     []int64{1, 4, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "zero_element_in_scope",
			inShape:      []int64{1, 8, 4},
			starts:       []int64{3},
			ends:         []int64{3},
			axes:         []int64{1},
			outShape:     []int64{1, 0, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  0,
		},
		{
			name:         "fallback_int64",
			inShape:      []int64{1, 8, 4},
			starts:       []int64{1},
			ends:         []int64{5},
			axes:         []int64{1},
			outShape:     []int64{1, 4, 4},
			isInt64:      true,
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				inInfo  *onnxpb.ValueInfoProto
				outInfo *onnxpb.ValueInfoProto
				xTensor *Tensor
				k       = int64(len(tc.starts))
				inits   = []*onnxpb.TensorProto{makeInt64Initializer("starts", []int64{k}, tc.starts), makeInt64Initializer("ends", []int64{k}, tc.ends)}
				nodeIns = []string{"x", "starts", "ends"}
				elems   = int(metalShapeElements(tc.inShape))
			)

			if tc.isInt64 {
				inInfo = makeFixedInt64ValueInfo("x", tc.inShape)
				outInfo = makeFixedInt64ValueInfo("y", tc.outShape)
				vals := make([]int64, elems)
				for i := range vals {
					vals[i] = int64(i) - 5
				}

				xTensor = intTensor(t, tc.inShape, vals)
			} else {
				inInfo = makeFixedFloatValueInfo("x", tc.inShape)
				outInfo = makeFixedFloatValueInfo("y", tc.outShape)
				xTensor = floatTensor(t, tc.inShape, deterministicFloats(elems, 9801))
			}

			if len(tc.axes) > 0 {
				inits = append(inits, makeInt64Initializer("axes", []int64{k}, tc.axes))
				nodeIns = append(nodeIns, "axes")
			}

			if len(tc.steps) > 0 {
				if len(tc.axes) == 0 {
					nodeIns = append(nodeIns, "")
				}

				inits = append(inits, makeInt64Initializer("steps", []int64{k}, tc.steps))
				nodeIns = append(nodeIns, "steps")
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("slice_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{inInfo},
					Output:      []*onnxpb.ValueInfoProto{outInfo},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: nodeIns, Output: []string{"y"}},
					},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{"x": xTensor}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
			}))

			var gpuOut []NamedTensor
			for repeat := range 2 {
				gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatalf("repeat %d failed: %v", repeat, err)
				}
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback || stats.ScopeSubmits != tc.wantSubmits {
				t.Fatalf("unexpected Slice stats (%s): %+v err=%v", tc.name, stats, err)
			}

			if tc.isInt64 {
				gotVals, gotErr := gpuOut[0].Tensor.Int64Values()
				if gotErr != nil {
					t.Fatal(gotErr)
				}

				wantVals, wantErr := cpuOut[0].Tensor.Int64Values()
				if wantErr != nil {
					t.Fatal(wantErr)
				}

				if !slices.Equal(gotVals, wantVals) {
					t.Fatalf("int64 mismatch: got %v want %v", gotVals, wantVals)
				}
			} else {
				compareOutputsAgainstCPU(t, cpuOut, gpuOut, 0, 0)
			}
		})
	}
}

func TestMetalONNX20SingleScopeChain(t *testing.T) {
	requireMetal(t)

	// Pipeline:
	// x [1, 8, 16] -> Slice(axis=1, 0:4) [1, 4, 16]
	// bias [16] -> Expand([1, 4, 16]) -> Add(sliced, expBias) [1, 4, 16]
	// -> Relu -> Split(axis=-1, [8, 8]) -> (s0, s1)
	// s0 -> ReduceMean(axis=1, keepdims=0) [1, 8]
	// s1 -> ReduceMean(axis=1, keepdims=0) [1, 8]
	// -> Add(m0, m1) -> y [1, 8]
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("onnx20_single_scope_chain"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{1, 8, 16}),
				makeFixedFloatValueInfo("bias", []int64{16}),
			},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 8})},
			Initializer: []*onnxpb.TensorProto{
				makeInt64Initializer("sl_starts", []int64{1}, []int64{0}),
				makeInt64Initializer("sl_ends", []int64{1}, []int64{4}),
				makeInt64Initializer("ax1", []int64{1}, []int64{1}),
				makeInt64Initializer("exp_shape", []int64{3}, []int64{1, 4, 16}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: []string{"x", "sl_starts", "sl_ends", "ax1"}, Output: []string{"x_sl"}},
				{Name: proto.String("exp"), OpType: proto.String("Expand"), Input: []string{"bias", "exp_shape"}, Output: []string{"b_exp"}},
				{Name: proto.String("add_b"), OpType: proto.String("Add"), Input: []string{"x_sl", "b_exp"}, Output: []string{"h0"}},
				{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"h0"}, Output: []string{"h1"}},
				{
					Name:   proto.String("sp"),
					OpType: proto.String("Split"),
					Input:  []string{"h1"},
					Output: []string{"s0", "s1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
					},
				},
				{
					Name:      proto.String("rm0"),
					OpType:    proto.String("ReduceMean"),
					Input:     []string{"s0", "ax1"},
					Output:    []string{"m0"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
				{
					Name:      proto.String("rm1"),
					OpType:    proto.String("ReduceMean"),
					Input:     []string{"s1", "ax1"},
					Output:    []string{"m1"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				},
				{Name: proto.String("sum"), OpType: proto.String("Add"), Input: []string{"m0", "m1"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x":    floatTensor(t, []int64{1, 8, 16}, deterministicFloats(8*16, 9902)),
		"bias": floatTensor(t, []int64{16}, deterministicFloats(16, 9901)),
	}
	cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name        string
		wp          WeightPrecision
		ap          ActivationPrecision
		wantSubmits int
		tol         float64
	}{
		{"FP32", WeightFloat32, ActivationFloat32, 1, 1e-5},
		{"FP16_ActFP16", WeightFloat16, ActivationFloat16, 1, 1e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tc.wp, ActivationPrecision: tc.ap},
			}))

			var gpuOut []NamedTensor
			for repeat := range 3 {
				gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatalf("repeat %d failed: %v", repeat, err)
				}
			}

			stats, statsErr := gpuSess.GPUStats()
			if statsErr != nil || stats.DeviceOps != 8 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != tc.wantSubmits {
				t.Fatalf("unexpected ONNX-20 chain stats (%s): %+v err=%v", tc.name, stats, statsErr)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.tol, tc.tol)
		})
	}
}

func TestMetalOpset11SoftmaxAndDynamicNonLeading(t *testing.T) {
	requireMetal(t)

	t.Run("opset11_softmax_and_unsqueeze_squeeze", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(6),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(11)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_opset11"),
				Input: []*onnxpb.ValueInfoProto{
					{
						Name: proto.String("x"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(1),
							Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
								{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "B"}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "S"}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}},
							}},
						}}},
					},
				},
				Output: []*onnxpb.ValueInfoProto{
					{
						Name: proto.String("y"),
						Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(1),
							Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
								{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "B"}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "S"}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}},
							}},
						}}},
					},
				},
				Node: []*onnxpb.NodeProto{
					{
						OpType:    proto.String("Unsqueeze"),
						Input:     []string{"x"},
						Output:    []string{"u"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}}},
					},
					{
						OpType:    proto.String("Softmax"),
						Input:     []string{"u"},
						Output:    []string{"s"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}},
					},
					{
						OpType:    proto.String("Squeeze"),
						Input:     []string{"s"},
						Output:    []string{"y"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}}},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		for _, shape := range [][]int64{{1, 2, 4}, {2, 3, 4}} {
			vals := deterministicFloats(int(shape[0]*shape[1]*shape[2]), 1101)
			inputs := map[string]*Tensor{"x": floatTensor(t, shape, vals)}

			cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatalf("CPU shape %v err = %v", shape, err)
			}

			gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatalf("GPU shape %v err = %v", shape, err)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps != 0 || stats.DeviceOps == 0 {
			t.Fatalf("unexpected Metal opset 11 stats: %+v err=%v", stats, err)
		}
	})
}

func TestMetalBoolAndInt64Fallback(t *testing.T) {
	requireMetal(t)

	// Graph mixes Metal-eligible Float32 ops (Add, Relu) with Int64 arithmetic (Mul, Div),
	// Cast(->Bool), Equal, and Where, verifying clean host fallback and parity with CPU.
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(14)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_bool_int64_fallback"),
			Input: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("xf", 1, []int64{2, 2}, true),
				makeONNX12ValueInfo("xi", 7, []int64{2, 2}, true),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("yf", 1, []int64{2, 2}, true),
				makeONNX12ValueInfo("yi", 7, []int64{2, 2}, true),
				makeONNX12ValueInfo("yb", 9, []int64{2, 2}, true),
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("bias_f"), DataType: proto.Int32(1), Dims: []int64{2}, FloatData: []float32{1, -1}},
				{Name: proto.String("scale_i"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{3}},
				{Name: proto.String("div_i"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{2}},
				{Name: proto.String("target_i"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{6}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("add_f"), OpType: proto.String("Add"), Input: []string{"xf", "bias_f"}, Output: []string{"f1"}},
				{Name: proto.String("relu_f"), OpType: proto.String("Relu"), Input: []string{"f1"}, Output: []string{"f2"}},
				{Name: proto.String("mul_i"), OpType: proto.String("Mul"), Input: []string{"xi", "scale_i"}, Output: []string{"i1"}},
				{Name: proto.String("div_i_op"), OpType: proto.String("Div"), Input: []string{"i1", "div_i"}, Output: []string{"yi"}},
				{Name: proto.String("eq_i"), OpType: proto.String("Equal"), Input: []string{"i1", "target_i"}, Output: []string{"yb"}},
				{
					Name:   proto.String("cast_b"),
					OpType: proto.String("Cast"),
					Input:  []string{"f2"},
					Output: []string{"b_mask"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(9)},
					},
				},
				{Name: proto.String("where_f"), OpType: proto.String("Where"), Input: []string{"b_mask", "f2", "xf"}, Output: []string{"yf"}},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

	inputs := map[string]*Tensor{
		"xf": floatTensor(t, []int64{2, 2}, []float32{0.5, 0.5, -2.0, 3.0}),
		"xi": intTensor(t, []int64{2, 2}, []int64{2, -3, 2, 4}),
	}

	cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	compareOutputsAgainstCPU(t, cpuOut[:1], gpuOut[:1], 1e-5, 1e-5)

	cpuInts, err := cpuOut[1].Tensor.Int64Values()
	if err != nil {
		t.Fatal(err)
	}

	gpuInts, err := gpuOut[1].Tensor.Int64Values()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(cpuInts, gpuInts) {
		t.Fatalf("Metal int64 mismatch: got %v, want %v", gpuInts, cpuInts)
	}

	cpuBools, err := cpuOut[2].Tensor.BoolValues()
	if err != nil {
		t.Fatal(err)
	}

	gpuBools, err := gpuOut[2].Tensor.BoolValues()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(cpuBools, gpuBools) {
		t.Fatalf("Metal bool mismatch: got %v, want %v", gpuBools, cpuBools)
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.DeviceOps == 0 || stats.HostFallbackOps == 0 {
		t.Fatalf("unexpected Metal stats for hybrid graph: %+v err=%v", stats, err)
	}
}

func TestMetalShapeMetadataZeroDownload(t *testing.T) {
	requireMetal(t)

	t.Run("shape_on_gpu_activation_and_downstream_relu", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_shape_zero_download"),
				Input: []*onnxpb.ValueInfoProto{
					symbolicValueInfo("x", onnxpb.TensorProto_FLOAT, []string{"b", "s", ""}, []int64{0, 0, 4}),
				},
				Output: []*onnxpb.ValueInfoProto{
					symbolicValueInfo("y", onnxpb.TensorProto_FLOAT, []string{"b", "s", ""}, []int64{0, 0, 4}),
					makeONNX12ValueInfo("s", 7, []int64{3}, true),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w", []int64{4, 4}, deterministicFloats(16, 9101)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"h"}},
					{Name: proto.String("sh"), OpType: proto.String("Shape"), Input: []string{"h"}, Output: []string{"s"}},
					{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"h"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 3, 4}, deterministicFloats(24, 9102)),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut[:1], gpuOut[:1], 1e-5, 1e-5)
		gotShape, err := gpuOut[1].Tensor.Int64Values()
		if err != nil || !slices.Equal(gotShape, []int64{2, 3, 4}) {
			t.Fatalf("Shape output = %v err=%v, want [2 3 4]", gotShape, err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostDownloads != 1 {
			t.Fatalf("expected DeviceOps=2 HostFallbackOps=0 ScopeSubmits=1 HostDownloads=1, got %+v err=%v", stats, err)
		}
	})

	t.Run("shape15_start_end_zero_downloads_when_only_shape_output", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_shape15_only_output"),
				Input: []*onnxpb.ValueInfoProto{
					symbolicValueInfo("x", onnxpb.TensorProto_FLOAT, []string{"b", "s", ""}, []int64{0, 0, 4}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("s", 7, []int64{2}, true),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w", []int64{4, 4}, deterministicFloats(16, 9103)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"h"}},
					{
						Name:   proto.String("sh"),
						OpType: proto.String("Shape"),
						Input:  []string{"h"},
						Output: []string{"s"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
							{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)},
						},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 5, 4}, deterministicFloats(40, 9104)),
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gotShape, err := gpuOut[0].Tensor.Int64Values()
		if err != nil || !slices.Equal(gotShape, []int64{5, 4}) {
			t.Fatalf("Shape-15 output = %v err=%v, want [5 4]", gotShape, err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostDownloads != 0 {
			t.Fatalf("expected DeviceOps=1 HostFallbackOps=0 ScopeSubmits=1 HostDownloads=0, got %+v err=%v", stats, err)
		}
	})
}

func TestMetalGatherMultiDimAndAxis(t *testing.T) {
	requireMetal(t)

	t.Run("axis0_2d_indices_embedding", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(14)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_gather_2d_indices"),
				Input: []*onnxpb.ValueInfoProto{
					symbolicValueInfo("ids", onnxpb.TensorProto_INT64, []string{"b", "s"}, nil),
				},
				Output: []*onnxpb.ValueInfoProto{
					symbolicValueInfo("y", onnxpb.TensorProto_FLOAT, []string{"b", "s", ""}, []int64{0, 0, 8}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("table", []int64{16, 8}, deterministicFloats(16*8, 9201)),
				},
				Node: []*onnxpb.NodeProto{
					gatherNode("table", "ids", "emb", 0),
					{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"emb"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inputs := map[string]*Tensor{
			"ids": intTensor(t, []int64{2, 4}, []int64{0, 5, -1, -16, 3, 7, 15, 2}),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostUploads != 0 {
			t.Fatalf("expected DeviceOps=2 HostFallbackOps=0 ScopeSubmits=1 HostUploads=0, got %+v err=%v", stats, err)
		}
	})

	t.Run("axis1_scalar_and_nd_indices", func(t *testing.T) {
		type testcase struct {
			name         string
			axis         int64
			indicesShape []int64
			indicesVals  []int64
			outShape     []int64
		}

		tests := []testcase{
			{
				name:         "axis1_scalar_cls",
				axis:         1,
				indicesShape: nil,
				indicesVals:  []int64{0},
				outShape:     []int64{2, 6},
			},
			{
				name:         "axis1_neg_scalar",
				axis:         1,
				indicesShape: nil,
				indicesVals:  []int64{-1},
				outShape:     []int64{2, 6},
			},
			{
				name:         "axis1_1d_indices",
				axis:         1,
				indicesShape: []int64{3},
				indicesVals:  []int64{0, 4, -2},
				outShape:     []int64{2, 3, 6},
			},
			{
				name:         "axis_neg1_2d_indices",
				axis:         -1,
				indicesShape: []int64{2, 2},
				indicesVals:  []int64{0, 2, -1, 3},
				outShape:     []int64{2, 5, 2, 2},
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(8),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(14)}},
					Graph: &onnxpb.GraphProto{
						Name: proto.String("metal_gather_axis_gt0"),
						Input: []*onnxpb.ValueInfoProto{
							makeONNX12ValueInfo("x", 1, []int64{2, 5, 6}, true),
						},
						Output: []*onnxpb.ValueInfoProto{
							makeONNX12ValueInfo("y", 1, tc.outShape, true),
						},
						Initializer: []*onnxpb.TensorProto{
							makeFloatInitializer("bias", []int64{1, 1, 6}, deterministicFloats(6, 9202)),
							int64Init("idx", tc.indicesShape, tc.indicesVals),
						},
						Node: []*onnxpb.NodeProto{
							{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x", "bias"}, Output: []string{"h"}},
							gatherNode("h", "idx", "y", tc.axis),
						},
					},
				}

				data := modelBytes(t, wire)
				cpuSess := modelSession(t, loadedModel(t, data, Options{}))
				gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
				inputs := map[string]*Tensor{
					"x": floatTensor(t, []int64{2, 5, 6}, deterministicFloats(2*5*6, 9203)),
				}

				cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
				stats, err := gpuSess.GPUStats()
				if err != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("expected DeviceOps=2 HostFallbackOps=0 ScopeSubmits=1, got %+v err=%v", stats, err)
				}
			})
		}
	})

	t.Run("axis1_out_of_bounds_error", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(14)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_gather_oob"),
				Input: []*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("x", 1, []int64{2, 5, 6}, true),
					makeONNX12ValueInfo("idx", 7, nil, true),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("y", 1, []int64{2, 6}, true),
				},
				Node: []*onnxpb.NodeProto{
					gatherNode("x", "idx", "y", 1),
				},
			},
		}

		gpuSess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		_, err := gpuSess.Run(context.Background(), map[string]*Tensor{
			"x":   floatTensor(t, []int64{2, 5, 6}, deterministicFloats(60, 9204)),
			"idx": intTensor(t, nil, []int64{5}),
		}, RunOptions{})
		if !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("expected ErrInvalidModel for out-of-bounds Gather, got %v", err)
		}
	})
}

func TestMetalMaskCPUAffinity(t *testing.T) {
	requireMetal(t)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(14)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_mask_cpu_affinity"),
			Input: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("scores", 1, []int64{2, 4}, true),
				makeONNX12ValueInfo("mask", 7, []int64{2, 4}, true),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("y", 1, []int64{2, 4}, true),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("one_f", nil, []float32{1.0}),
				makeFloatInitializer("neg_f", nil, []float32{-10000.0}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("scores_act"), OpType: proto.String("Relu"), Input: []string{"scores"}, Output: []string{"scores_pos"}},
				{
					Name:   proto.String("cast_f"),
					OpType: proto.String("Cast"),
					Input:  []string{"mask"},
					Output: []string{"mask_f"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{Name: proto.String("sub_mask"), OpType: proto.String("Sub"), Input: []string{"one_f", "mask_f"}, Output: []string{"inv_mask"}},
				{
					Name:   proto.String("cast_b"),
					OpType: proto.String("Cast"),
					Input:  []string{"inv_mask"},
					Output: []string{"inv_bool"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(9)},
					},
				},
				{Name: proto.String("where_mask"), OpType: proto.String("Where"), Input: []string{"inv_bool", "neg_f", "inv_mask"}, Output: []string{"mask_bias"}},
				{Name: proto.String("add_scores"), OpType: proto.String("Add"), Input: []string{"scores_pos", "mask_bias"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

	inputs := map[string]*Tensor{
		"scores": floatTensor(t, []int64{2, 4}, deterministicFloats(8, 9301)),
		"mask":   intTensor(t, []int64{2, 4}, []int64{1, 1, 0, 0, 1, 0, 1, 0}),
	}

	cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	stats, err := gpuSess.GPUStats()
	if err != nil || stats.DeviceOps != 6 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostDownloads != 1 || stats.HostUploads != 3 {
		t.Fatalf("expected single-scope mask affinity (DeviceOps=6 HostFallbackOps=0 ScopeSubmits=1 HostDownloads=1 HostUploads=3), got %+v err=%v", stats, err)
	}
}

func TestMetalSyntheticMiniLMAndViTSingleScope(t *testing.T) {
	requireMetal(t)

	t.Run("synthetic_minilm_single_scope", func(t *testing.T) {
		wire, _ := buildSyntheticMiniLM()
		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inputs := map[string]*Tensor{
			"input_ids":      intTensor(t, []int64{2, 6}, []int64{2, 7, 11, 4, 0, 0, 3, 8, 12, 15, 6, 1}),
			"attention_mask": intTensor(t, []int64{2, 6}, []int64{1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1}),
			"token_type_ids": intTensor(t, []int64{2, 6}, []int64{0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1}),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.ScopeSubmits != 1 || stats.HostDownloads != 1 {
			t.Fatalf("expected MiniLM single-scope residency (ScopeSubmits=1 HostDownloads=1), got %+v err=%v", stats, err)
		}
	})

	t.Run("synthetic_vit_single_scope", func(t *testing.T) {
		wire, _ := buildSyntheticViTOpset11()
		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inputs := map[string]*Tensor{
			"pixel_values": floatTensor(t, []int64{2, 3, 8, 8}, deterministicFloats(2*3*8*8, 9401)),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.ScopeSubmits != 1 || stats.HostDownloads != 1 || stats.HostUploads != 1 {
			t.Fatalf("expected ViT single-scope residency (ScopeSubmits=1 HostDownloads=1 HostUploads=1), got %+v err=%v", stats, err)
		}
	})
}

func TestMetalCompatOpsFallbackAndCorpusParity(t *testing.T) {
	requireMetal(t)

	t.Run("gpu_resident_to_cpu_fallback_ops_and_back", func(t *testing.T) {
		// Relu (GPU) -> Exp -> Sin -> HardSwish -> Max(x, 0.25) -> ReduceSum -> Trilu -> Greater(0) -> Where -> Add (GPU)
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(10),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(21)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_compat_fallback_chain"),
				Input: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 3, 3}),
				},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{1, 3, 3}),
					tensorValueInfoFixedProto("sz", onnxpb.TensorProto_INT64, []int64{}),
					tensorValueInfoFixedProto("rng", onnxpb.TensorProto_INT64, []int64{3}),
					tensorValueInfoFixedProto("logic_out", onnxpb.TensorProto_BOOL, []int64{2, 3, 3}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("floor_val", nil, []float32{0.25}),
					makeFloatInitializer("zero_f", nil, []float32{0.0}),
					makeFloatInitializer("one_f", nil, []float32{1.0}),
					{Name: proto.String("axes0"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
					{Name: proto.String("k0"), DataType: proto.Int32(7), Int64Data: []int64{0}},
					{Name: proto.String("r_start"), DataType: proto.Int32(7), Int64Data: []int64{0}},
					{Name: proto.String("r_limit"), DataType: proto.Int32(7), Int64Data: []int64{3}},
					{Name: proto.String("r_delta"), DataType: proto.Int32(7), Int64Data: []int64{1}},
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("gpu_relu"), OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"r"}},
					{Name: proto.String("sz_node"), OpType: proto.String("Size"), Input: []string{"r"}, Output: []string{"sz"}},
					{Name: proto.String("rng_node"), OpType: proto.String("Range"), Input: []string{"r_start", "r_limit", "r_delta"}, Output: []string{"rng"}},
					{Name: proto.String("exp_node"), OpType: proto.String("Exp"), Input: []string{"r"}, Output: []string{"e"}},
					{Name: proto.String("sin_node"), OpType: proto.String("Sin"), Input: []string{"e"}, Output: []string{"s"}},
					{Name: proto.String("hs_node"), OpType: proto.String("HardSwish"), Input: []string{"s"}, Output: []string{"hs"}},
					{Name: proto.String("max_node"), OpType: proto.String("Max"), Input: []string{"hs", "floor_val"}, Output: []string{"mx"}},
					{Name: proto.String("tr_node"), OpType: proto.String("Trilu"), Input: []string{"mx", "k0"}, Output: []string{"tr"}},
					{Name: proto.String("gt_node"), OpType: proto.String("Greater"), Input: []string{"tr", "zero_f"}, Output: []string{"gt"}},
					{Name: proto.String("not_node"), OpType: proto.String("Not"), Input: []string{"gt"}, Output: []string{"ngt"}},
					{Name: proto.String("or_node"), OpType: proto.String("Or"), Input: []string{"gt", "ngt"}, Output: []string{"logic_out"}},
					{Name: proto.String("wh_node"), OpType: proto.String("Where"), Input: []string{"logic_out", "tr", "zero_f"}, Output: []string{"sel"}},
					{Name: proto.String("rsum"), OpType: proto.String("ReduceSum"), Input: []string{"sel", "axes0"}, Output: []string{"sum0"}},
					{Name: proto.String("gpu_add"), OpType: proto.String("Add"), Input: []string{"sum0", "one_f"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 3, 3}, deterministicFloats(18, 9501)),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut[:1], gpuOut[:1], 1e-5, 1e-5)
		assertInt64s(t, gpuOut[1].Tensor, []int64{}, []int64{18})
		assertInt64s(t, gpuOut[2].Tensor, []int64{3}, []int64{0, 1, 2})
		wantLogic, err := cpuOut[3].Tensor.BoolValues()
		if err != nil {
			t.Fatal(err)
		}

		assertBools(t, gpuOut[3].Tensor, cpuOut[3].Tensor.Shape(), wantLogic)

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps == 0 || stats.HostDownloads == 0 || stats.DeviceOps == 0 {
			t.Fatalf("expected mixed Metal GPU + CPU fallback stats, got %+v err=%v", stats, err)
		}
	})

	t.Run("corpus_layer_normalization_default_axis_expanded_cpu_and_metal", func(t *testing.T) {
		modelData, err := os.ReadFile("testdata/corpus/models/test_layer_normalization_default_axis_expanded.onnx")
		if err != nil {
			t.Fatal(err)
		}

		// Read corpus golden values (from corpus_values directory directly).
		inX := readCorpusTensorPB(t, "testdata/corpus/values/test_layer_normalization_default_axis/input_0.pb")
		inW := readCorpusTensorPB(t, "testdata/corpus/values/test_layer_normalization_default_axis/input_1.pb")
		inB := readCorpusTensorPB(t, "testdata/corpus/values/test_layer_normalization_default_axis/input_2.pb")
		wantY := readCorpusTensorPB(t, "testdata/corpus/values/test_layer_normalization_default_axis/output_0.pb")
		wantMean := readCorpusTensorPB(t, "testdata/corpus/values/test_layer_normalization_default_axis/output_1.pb")
		wantInvStd := readCorpusTensorPB(t, "testdata/corpus/values/test_layer_normalization_default_axis/output_2.pb")

		inputs := map[string]*Tensor{"X": inX, "W": inW, "B": inB}
		cpuSess := modelSession(t, loadedModel(t, modelData, Options{}))
		gpuSess := modelSession(t, loadedModel(t, modelData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		wantAll := []NamedTensor{
			{Name: "Y", Tensor: wantY},
			{Name: "Mean", Tensor: wantMean},
			{Name: "InvStdDev", Tensor: wantInvStd},
		}
		compareOutputsAgainstCPU(t, wantAll, cpuOut, 1e-4, 1e-4)
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
	})

	t.Run("corpus_constant_pad_opset21_cpu_and_metal", func(t *testing.T) {
		modelData, err := os.ReadFile("testdata/corpus/models/test_constant_pad.onnx")
		if err != nil {
			t.Fatal(err)
		}

		cpuSess := modelSession(t, loadedModel(t, modelData, Options{}))
		gpuSess := modelSession(t, loadedModel(t, modelData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inputs := map[string]*Tensor{
			"x":     floatTensor(t, []int64{1, 3, 4, 5}, deterministicFloats(60, 9601)),
			"pads":  intTensor(t, []int64{8}, []int64{0, 0, 1, 3, 0, 0, 2, 4}),
			"value": floatTensor(t, nil, []float32{3.5}),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 0, 0)
	})

	t.Run("corpus_resize_downsample_scales_nearest_cpu_and_metal", func(t *testing.T) {
		modelData, err := os.ReadFile("testdata/corpus/models/test_resize_downsample_scales_nearest.onnx")
		if err != nil {
			t.Fatal(err)
		}

		cpuSess := modelSession(t, loadedModel(t, modelData, Options{}))
		gpuSess := modelSession(t, loadedModel(t, modelData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inputs := map[string]*Tensor{
			"X":      floatTensor(t, []int64{1, 1, 2, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8}),
			"scales": floatTensor(t, []int64{4}, []float32{1, 1, 0.6, 0.6}),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, cpuOut[0].Tensor, []int64{1, 1, 1, 2}, []float32{1, 3})
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 0, 0)

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps == 0 {
			t.Fatalf("expected Metal CPU fallback stats for Resize, got %+v err=%v", stats, err)
		}
	})

	t.Run("gpu_resident_to_resize_cpu_fallback_and_back", func(t *testing.T) {
		// Relu (GPU) -> Resize linear (CPU fallback) -> Add (GPU)
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(19)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_resize_fallback_chain"),
				Input: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{1, 1, 2, 2}),
				},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{1, 1, 4, 4}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("scales", []int64{4}, []float32{1, 1, 2, 2}),
					makeFloatInitializer("bias", []int64{1, 1, 4, 4}, deterministicFloats(16, 9701)),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("gpu_relu"), OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"r"}},
					{
						Name:   proto.String("cpu_resize"),
						OpType: proto.String("Resize"),
						Input:  []string{"r", "", "scales"},
						Output: []string{"resized"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("linear")},
							{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("pytorch_half_pixel")},
						},
					},
					{Name: proto.String("gpu_add"), OpType: proto.String("Add"), Input: []string{"resized", "bias"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{1, 1, 2, 2}, []float32{-1, 2, 3, 4}),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-6, 1e-6)

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps != 1 || stats.DeviceOps != 2 || stats.HostDownloads == 0 {
			t.Fatalf("expected mixed Metal GPU + Resize CPU fallback stats (DeviceOps=2, HostFallbackOps=1), got %+v err=%v", stats, err)
		}
	})

	t.Run("corpus_cast_FLOAT_to_FLOAT16_cpu_and_metal", func(t *testing.T) {
		modelData, err := os.ReadFile("testdata/corpus/models/test_cast_FLOAT_to_FLOAT16.onnx")
		if err != nil {
			t.Fatal(err)
		}

		cpuSess := modelSession(t, loadedModel(t, modelData, Options{}))
		gpuSess := modelSession(t, loadedModel(t, modelData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		inVals := []float32{0, math.Float32frombits(0x80000000), 1.5, -2.25, 0.0001, 65504, 65520, -65520, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 42}
		inputs := map[string]*Tensor{
			"input": floatTensor(t, []int64{3, 4}, inVals),
		}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		cpuBits, err := cpuOut[0].Tensor.Float16Values()
		if err != nil {
			t.Fatal(err)
		}

		assertFloat16Bits(t, gpuOut[0].Tensor, []int64{3, 4}, cpuBits)
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps == 0 {
			t.Fatalf("expected Metal CPU fallback stats for Cast->Float16, got %+v err=%v", stats, err)
		}
	})

	t.Run("gpu_resident_to_float16_int32_cpu_fallback_and_back", func(t *testing.T) {
		// Relu (GPU) -> Cast(f32->f16) -> Reshape -> Cast(f16->i32) -> Add(i32) -> Cast(i32->f32) -> Relu (GPU)
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(21)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_f16_i32_fallback_chain"),
				Input: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2}),
				},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{4}),
				},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("shape4"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{4}},
					{Name: proto.String("inc"), DataType: proto.Int32(6), Dims: []int64{4}, Int32Data: []int32{1, -1, 2, -5}},
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("gpu_relu0"), OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"r0"}},
					{Name: proto.String("to_f16"), OpType: proto.String("Cast"), Input: []string{"r0"}, Output: []string{"f16"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(10)}}},
					{Name: proto.String("rsh"), OpType: proto.String("Reshape"), Input: []string{"f16", "shape4"}, Output: []string{"f16_flat"}},
					{Name: proto.String("to_i32"), OpType: proto.String("Cast"), Input: []string{"f16_flat"}, Output: []string{"i32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(6)}}},
					{Name: proto.String("add_i32"), OpType: proto.String("Add"), Input: []string{"i32", "inc"}, Output: []string{"i32_sum"}},
					{Name: proto.String("to_f32"), OpType: proto.String("Cast"), Input: []string{"i32_sum"}, Output: []string{"f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
					{Name: proto.String("gpu_relu1"), OpType: proto.String("Relu"), Input: []string{"f32"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		cpuSess := modelSession(t, loadedModel(t, data, Options{}))
		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 2}, []float32{-1, 2.5, 3.75, 4.1})}

		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, cpuOut[0].Tensor, []int64{4}, []float32{1, 1, 5, 0})
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 0, 0)

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 5 || stats.HostDownloads == 0 || stats.HostUploads < 2 {
			t.Fatalf("unexpected mixed Metal + Int32/Float16 stats: %+v err=%v", stats, err)
		}
	})
}

func readCorpusTensorPB(t *testing.T, path string) (out *Tensor) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}

	var wire onnxpb.TensorProto
	if err = proto.Unmarshal(raw, &wire); err != nil {
		t.Fatal(err)
	}

	if len(wire.RawData) > 0 {
		count := len(wire.RawData) / 4
		vals := make([]float32, count)
		for i := range vals {
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(wire.RawData[i*4 : (i+1)*4]))
		}

		return floatTensor(t, wire.Dims, vals)
	}

	return floatTensor(t, wire.Dims, wire.FloatData)
}

func TestMetalFlattenedMatMulAndScalarScaleFastPath(t *testing.T) {
	requireMetal(t)

	t.Run("exact_reciprocal_power_of_two", func(t *testing.T) {
		for _, tc := range []struct {
			in   float32
			want float32
			ok   bool
		}{
			{8.0, 0.125, true},
			{-4.0, -0.25, true},
			{0.5, 2.0, true},
			{3.0, 0, false},
			{0.0, 0, false},
			{float32(math.NaN()), 0, false},
			{float32(math.Inf(1)), 0, false},
		} {
			got, ok := exactReciprocalPowerOfTwo(tc.in)
			if ok != tc.ok || (ok && got != tc.want) {
				t.Fatalf("exactReciprocalPowerOfTwo(%v) = (%v, %v), want (%v, %v)", tc.in, got, ok, tc.want, tc.ok)
			}
		}
	})

	t.Run("3d_x_2d_runtime_matmul_and_scalar_mul_div", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_flat_mm_scale"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 6, 16}),
					makeFixedFloatValueInfo("w", []int64{16, 12}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{2, 6, 12}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("s_mul", nil, []float32{0.35355338}),
					makeFloatInitializer("s_div", nil, []float32{8.0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"mm_out"}},
					{Name: proto.String("mul_r"), OpType: proto.String("Mul"), Input: []string{"mm_out", "s_mul"}, Output: []string{"scaled1"}},
					{Name: proto.String("mul_l"), OpType: proto.String("Mul"), Input: []string{"s_mul", "scaled1"}, Output: []string{"scaled2"}},
					{Name: proto.String("div_p2"), OpType: proto.String("Div"), Input: []string{"scaled2", "s_div"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 6, 16}, deterministicFloats(2*6*16, 9401)),
			"w": floatTensor(t, []int64{16, 12}, deterministicFloats(16*12, 9402)),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 4 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})
}

func TestMetalInPlaceAddRowVectorBiasParity(t *testing.T) {
	requireMetal(t)

	t.Run("3d_matmul_plus_1d_bias_single_and_shared_consumers", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_inplace_add_row_vec"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 5, 16}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{2, 5, 12}),
					makeFixedFloatValueInfo("z", []int64{2, 5, 12}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w1", []int64{16, 12}, deterministicFloats(16*12, 9501)),
					makeFloatInitializer("b1", []int64{12}, deterministicFloats(12, 9502)),
					makeFloatInitializer("b2", []int64{12}, deterministicFloats(12, 9503)),
				},
				Node: []*onnxpb.NodeProto{
					// mm1 has a single consumer (add1) -> eligible for in-place AddRowVector.
					{Name: proto.String("mm1"), OpType: proto.String("MatMul"), Input: []string{"x", "w1"}, Output: []string{"mm1_out"}},
					{Name: proto.String("add1"), OpType: proto.String("Add"), Input: []string{"mm1_out", "b1"}, Output: []string{"h"}},
					// h has two consumers (add2 and relu_shared) -> add2 must NOT clobber h!
					{Name: proto.String("add2"), OpType: proto.String("Add"), Input: []string{"b2", "h"}, Output: []string{"y"}},
					{Name: proto.String("relu_shared"), OpType: proto.String("Relu"), Input: []string{"h"}, Output: []string{"z"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 5, 16}, deterministicFloats(2*5*16, 9504)),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})
}

func TestMetalSiluFusionParity(t *testing.T) {
	requireMetal(t)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_silu_fusion"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{1, 8, 16, 16}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("y", []int64{1, 8, 16, 16}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("sig"), OpType: proto.String("Sigmoid"), Input: []string{"x"}, Output: []string{"s"}},
				{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"x", "s"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{1, 8, 16, 16}, deterministicFloats(8*16*16, 9602)),
	}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
		t.Fatalf("expected 1 fused SiLU DeviceOp and 1 ScopeSubmit, got %+v err=%v", stats, err)
	}

	compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
}

func TestMetalContiguousReduceMeanAndPowFastPath(t *testing.T) {
	requireMetal(t)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_contig_reducemean_pow"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{2, 8, 6, 6}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("y", []int64{2, 8}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("two", nil, []float32{2.0}),
				makeFloatInitializer("one", nil, []float32{1.0}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("pow2"), OpType: proto.String("Pow"), Input: []string{"x", "two"}, Output: []string{"sq"}},
				{Name: proto.String("pow1"), OpType: proto.String("Pow"), Input: []string{"sq", "one"}, Output: []string{"sq1"}},
				{
					Name:   proto.String("rm"),
					OpType: proto.String("ReduceMean"),
					Input:  []string{"sq1"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-2, -1}},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
			},
		},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{2, 8, 6, 6}, deterministicFloats(2*8*6*6, 9701)),
	}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
		t.Fatalf("expected 3 DeviceOps, 0 fallback, 1 ScopeSubmit, got %+v err=%v", stats, err)
	}

	compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
}

func TestMetalSqrtAndResizeNearest2DParity(t *testing.T) {
	requireMetal(t)

	t.Run("sqrt_and_resize_nearest_upsample_downsample_single_scope", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_sqrt_resize_nearest"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{1, 4, 8, 8}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{1, 4, 8, 8}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("scales_up", []int64{4}, []float32{1, 1, 2, 2}),
					makeFloatInitializer("scales_down", []int64{4}, []float32{1, 1, 0.5, 0.5}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("sqrt"), OpType: proto.String("Sqrt"), Input: []string{"x"}, Output: []string{"s"}},
					{
						Name:   proto.String("resize_up"),
						OpType: proto.String("Resize"),
						Input:  []string{"s", "", "scales_up"},
						Output: []string{"up"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("nearest")},
							{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("asymmetric")},
							{Name: proto.String("nearest_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("floor")},
						},
					},
					{
						Name:   proto.String("resize_down"),
						OpType: proto.String("Resize"),
						Input:  []string{"up", "", "scales_down"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("nearest")},
							{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("asymmetric")},
							{Name: proto.String("nearest_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("floor")},
						},
					},
				},
			},
		}

		raw := deterministicFloats(4*8*8, 9801)
		for i, v := range raw {
			raw[i] = v*v + 0.05
		}
		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{1, 4, 8, 8}, raw),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("expected 3 DeviceOps, 0 fallback, 1 ScopeSubmit, got %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})

	t.Run("resize_linear_pytorch_half_pixel_falls_back_to_cpu", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_resize_linear_fallback"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{1, 2, 4, 4}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{1, 2, 8, 8}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("scales_up", []int64{4}, []float32{1, 1, 2, 2}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("resize_lin"),
						OpType: proto.String("Resize"),
						Input:  []string{"x", "", "scales_up"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("linear")},
							{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("pytorch_half_pixel")},
						},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{1, 2, 4, 4}, deterministicFloats(2*4*4, 9802)),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.HostFallbackOps != 1 {
			t.Fatalf("expected 1 HostFallbackOp for pytorch_half_pixel linear Resize, got %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})
}

func TestMetalFullActivationFloat16TransformerAndVisionParity(t *testing.T) {
	requireMetal(t)

	// Exercises MatMul, Add (broadcast bias), LayerNormalization, Silu, Sqrt,
	// and Softmax end-to-end in ActivationFloat16 with ScopeSubmits=1.
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_full_act_fp16_chain"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{1, 4, 8}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("y", []int64{1, 4, 8}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w", []int64{8, 8}, deterministicFloats(64, 9901)),
				makeFloatInitializer("b", []int64{8}, deterministicFloats(8, 9902)),
				makeFloatInitializer("ln_scale", []int64{8}, []float32{1, 1, 1, 1, 1, 1, 1, 1}),
				makeFloatInitializer("ln_bias", []int64{8}, []float32{0, 0, 0, 0, 0, 0, 0, 0}),
				makeFloatInitializer("eps_shift", []int64{1}, []float32{2.0}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"mm_out"}},
				{Name: proto.String("bias"), OpType: proto.String("Add"), Input: []string{"mm_out", "b"}, Output: []string{"b_out"}},
				{
					Name:   proto.String("ln"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"b_out", "ln_scale", "ln_bias"},
					Output: []string{"ln_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				{Name: proto.String("sig"), OpType: proto.String("Sigmoid"), Input: []string{"ln_out"}, Output: []string{"sig_out"}},
				{Name: proto.String("silu"), OpType: proto.String("Mul"), Input: []string{"ln_out", "sig_out"}, Output: []string{"silu_out"}},
				{Name: proto.String("shift"), OpType: proto.String("Add"), Input: []string{"silu_out", "eps_shift"}, Output: []string{"pos_out"}},
				{Name: proto.String("sqrt"), OpType: proto.String("Sqrt"), Input: []string{"pos_out"}, Output: []string{"sqrt_out"}},
				{
					Name:   proto.String("sm"),
					OpType: proto.String("Softmax"),
					Input:  []string{"sqrt_out"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
					},
				},
			},
		},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{1, 4, 8}, deterministicFloats(32, 9903)),
	}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuSess := modelSession(t, loadedModel(t, data, Options{
		Execution: ExecutionOptions{
			Device:              DeviceMetal,
			WeightPrecision:     WeightFloat16,
			ActivationPrecision: ActivationFloat16,
		},
	}))
	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 || stats.HostUploads != 1 || stats.HostDownloads != 1 {
		t.Fatalf("expected single-Scope ActivationFloat16 residency, got %+v err=%v", stats, err)
	}

	compareOutputsAgainstCPU(t, cpuOut, gpuOut, 5e-3, 5e-3)
}

func TestMetalPhaseBFusionsConvActChannelFirstLNAndSDPA(t *testing.T) {
	requireMetal(t)

	t.Run("conv_fused_silu_and_relu", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_conv_fused_silu"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{1, 4, 8, 8}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{1, 8, 8, 8}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("w1", []int64{8, 4, 3, 3}, deterministicFloats(8*4*9, 1001)),
					makeFloatInitializer("b1", []int64{8}, deterministicFloats(8, 1002)),
					makeFloatInitializer("w2", []int64{8, 8, 1, 1}, deterministicFloats(64, 1003)),
					makeFloatInitializer("b2", []int64{8}, deterministicFloats(8, 1004)),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:   proto.String("c1"),
						OpType: proto.String("Conv"),
						Input:  []string{"x", "w1", "b1"},
						Output: []string{"c1_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
						},
					},
					{Name: proto.String("sig"), OpType: proto.String("Sigmoid"), Input: []string{"c1_out"}, Output: []string{"s1"}},
					{Name: proto.String("silu"), OpType: proto.String("Mul"), Input: []string{"c1_out", "s1"}, Output: []string{"a1"}},
					{Name: proto.String("c2"), OpType: proto.String("Conv"), Input: []string{"a1", "w2", "b2"}, Output: []string{"c2_out"}},
					{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"c2_out"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{1, 4, 8, 8}, deterministicFloats(4*64, 1005)),
		}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if len(gpuModel.plan.metal.fusedConvAct) != 2 {
			t.Fatalf("expected 2 fused Conv+Act pairs, got %d", len(gpuModel.plan.metal.fusedConvAct))
		}
		gpuOut, err := modelSession(t, gpuModel).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})

	t.Run("channel_first_layernorm_fusion", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_chfirst_ln"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{1, 8, 4, 4}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{1, 8, 4, 4}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("two", nil, []float32{2.0}),
					makeFloatInitializer("eps", nil, []float32{1e-6}),
					makeFloatInitializer("w", []int64{8, 1, 1}, deterministicFloats(8, 1101)),
					makeFloatInitializer("b", []int64{8, 1, 1}, deterministicFloats(8, 1102)),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name: proto.String("m1"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"mean"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}},
							{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						},
					},
					{Name: proto.String("sub"), OpType: proto.String("Sub"), Input: []string{"x", "mean"}, Output: []string{"diff"}},
					{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"diff", "two"}, Output: []string{"sq"}},
					{
						Name: proto.String("m2"), OpType: proto.String("ReduceMean"), Input: []string{"sq"}, Output: []string{"var"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}},
							{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						},
					},
					{Name: proto.String("add_eps"), OpType: proto.String("Add"), Input: []string{"var", "eps"}, Output: []string{"veps"}},
					{Name: proto.String("sqrt"), OpType: proto.String("Sqrt"), Input: []string{"veps"}, Output: []string{"std"}},
					{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"diff", "std"}, Output: []string{"norm"}},
					{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"w", "norm"}, Output: []string{"scaled"}},
					{Name: proto.String("add_b"), OpType: proto.String("Add"), Input: []string{"scaled", "b"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{1, 8, 4, 4}, deterministicFloats(8*16, 1103)),
		}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16}})
		if len(gpuModel.plan.metal.fusedLNChFirst) != 1 {
			t.Fatalf("expected 1 fused channel-first LayerNorm, got %d", len(gpuModel.plan.metal.fusedLNChFirst))
		}
		gpuSess := modelSession(t, gpuModel)
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("expected 1 fused DeviceOp and 1 ScopeSubmit, got %+v err=%v", stats, err)
		}
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 5e-3, 5e-3)
	})

	t.Run("sdpa_fusion_with_mask", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_sdpa_fusion"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("q", []int64{1, 4, 8, 16}),
					makeFixedFloatValueInfo("k", []int64{1, 4, 8, 16}),
					makeFixedFloatValueInfo("v", []int64{1, 4, 8, 16}),
					makeFixedFloatValueInfo("mask", []int64{1, 1, 1, 8}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{1, 4, 8, 16}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("scale_div", nil, []float32{4.0}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name: proto.String("tr_k"), OpType: proto.String("Transpose"), Input: []string{"k"}, Output: []string{"kt"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 3, 2}},
						},
					},
					{Name: proto.String("mm1"), OpType: proto.String("MatMul"), Input: []string{"q", "kt"}, Output: []string{"scores"}},
					{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"scores", "scale_div"}, Output: []string{"scaled"}},
					{Name: proto.String("add_m"), OpType: proto.String("Add"), Input: []string{"scaled", "mask"}, Output: []string{"masked"}},
					{
						Name: proto.String("sm"), OpType: proto.String("Softmax"), Input: []string{"masked"}, Output: []string{"probs"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						},
					},
					{Name: proto.String("mm2"), OpType: proto.String("MatMul"), Input: []string{"probs", "v"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"q":    floatTensor(t, []int64{1, 4, 8, 16}, deterministicFloats(4*8*16, 1201)),
			"k":    floatTensor(t, []int64{1, 4, 8, 16}, deterministicFloats(4*8*16, 1202)),
			"v":    floatTensor(t, []int64{1, 4, 8, 16}, deterministicFloats(4*8*16, 1203)),
			"mask": floatTensor(t, []int64{1, 1, 1, 8}, []float32{0, 0, 0, 0, 0, 0, -10000, -10000}),
		}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if len(gpuModel.plan.metal.fusedSDPA) != 1 {
			t.Fatalf("expected 1 fused SDPA block, got %d", len(gpuModel.plan.metal.fusedSDPA))
		}
		gpuSess := modelSession(t, gpuModel)
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("expected 1 fused SDPA DeviceOp and 1 ScopeSubmit, got %+v err=%v", stats, err)
		}
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})

	runLongSDPAParity := func(t *testing.T, name string, seqQ, seqK, heads, headDim int64, perm []int64, withMask, fp16, expectFused bool) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			kRawShape := []int64{1, heads, seqK, headDim}
			if slices.Equal(perm, []int64{0, 2, 3, 1}) {
				kRawShape = []int64{1, seqK, heads, headDim}
			}

			inputsProto := []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("q", []int64{1, heads, seqQ, headDim}),
				makeFixedFloatValueInfo("k_raw", kRawShape),
				makeFixedFloatValueInfo("v", []int64{1, heads, seqK, headDim}),
			}
			nodes := []*onnxpb.NodeProto{
				{
					Name: proto.String("tr_k"), OpType: proto.String("Transpose"), Input: []string{"k_raw"}, Output: []string{"kt"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: perm},
					},
				},
				{Name: proto.String("mm1"), OpType: proto.String("MatMul"), Input: []string{"q", "kt"}, Output: []string{"scores"}},
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"scores", "scale_div"}, Output: []string{"scaled"}},
			}
			softmaxIn := "scaled"
			if withMask {
				inputsProto = append(inputsProto, makeFixedFloatValueInfo("mask", []int64{1, 1, 1, seqK}))
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("add_m"), OpType: proto.String("Add"), Input: []string{"scaled", "mask"}, Output: []string{"masked"},
				})
				softmaxIn = "masked"
			}
			nodes = append(nodes,
				&onnxpb.NodeProto{
					Name: proto.String("sm"), OpType: proto.String("Softmax"), Input: []string{softmaxIn}, Output: []string{"probs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
					},
				},
				&onnxpb.NodeProto{Name: proto.String("mm2"), OpType: proto.String("MatMul"), Input: []string{"probs", "v"}, Output: []string{"y"}},
			)

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String(name),
					Input:       inputsProto,
					Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, heads, seqQ, headDim})},
					Initializer: []*onnxpb.TensorProto{makeFloatInitializer("scale_div", nil, []float32{float32(math.Sqrt(float64(headDim)))})},
					Node:        nodes,
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{
				"q":     floatTensor(t, []int64{1, heads, seqQ, headDim}, deterministicFloats(int(heads*seqQ*headDim), 1301)),
				"k_raw": floatTensor(t, kRawShape, deterministicFloats(int(heads*seqK*headDim), 1302)),
				"v":     floatTensor(t, []int64{1, heads, seqK, headDim}, deterministicFloats(int(heads*seqK*headDim), 1303)),
			}
			if withMask {
				maskVals := make([]float32, seqK)
				for i := seqK / 2; i < seqK; i++ {
					maskVals[i] = -10000
				}
				inputs["mask"] = floatTensor(t, []int64{1, 1, 1, seqK}, maskVals)
			}

			cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			execOpts := ExecutionOptions{Device: DeviceMetal}
			tol := 1e-4
			if fp16 {
				execOpts.WeightPrecision = WeightFloat16
				execOpts.ActivationPrecision = ActivationFloat16
				tol = 5e-3
			}

			gpuModel := loadedModel(t, data, Options{Execution: execOpts})
			wantFused := 0
			if expectFused {
				wantFused = 1
			}
			if len(gpuModel.plan.metal.fusedSDPA) != wantFused {
				t.Fatalf("expected %d fused SDPA block, got %d", wantFused, len(gpuModel.plan.metal.fusedSDPA))
			}

			gpuSess := modelSession(t, gpuModel)
			gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
				t.Fatalf("expected 1 ScopeSubmit and 0 HostFallbackOps, got %+v err=%v", stats, err)
			}
			wantDevOps := 4 // Transpose deferred into BatchedMatMul + Div + Softmax + MatMul
			if expectFused {
				wantDevOps = 1
				if slices.Equal(perm, []int64{0, 2, 3, 1}) {
					wantDevOps = 2
				}
			}
			if stats.DeviceOps != wantDevOps {
				t.Fatalf("expected %d DeviceOps, got %+v", wantDevOps, stats)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tol, tol)
		})
	}

	runLongSDPAParity(t, "sdpa_flash_seq197_d64_vit_fp32", 197, 197, 4, 64, []int64{0, 2, 3, 1}, false, false, true)
	runLongSDPAParity(t, "sdpa_flash_seq197_d64_vit_fp16", 197, 197, 4, 64, []int64{0, 2, 3, 1}, false, true, true)
	runLongSDPAParity(t, "sdpa_flash_seq137_d96_masked_fp32", 137, 137, 3, 96, []int64{0, 1, 3, 2}, true, false, true)
	runLongSDPAParity(t, "sdpa_flash_seq137_d96_masked_fp16", 137, 137, 3, 96, []int64{0, 1, 3, 2}, true, true, true)
	runLongSDPAParity(t, "sdpa_seq96_d160_fallback_fp32", 96, 96, 2, 160, []int64{0, 1, 3, 2}, false, false, false)

	t.Run("rank3_clip_vision_unmasked_prescaled", func(t *testing.T) {
		const (
			bh      = int64(12)
			seq     = int64(50)
			headDim = int64(64)
		)
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("rank3_clip_vision"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("q", []int64{bh, seq, headDim}),
					makeFixedFloatValueInfo("k_raw", []int64{bh, seq, headDim}),
					makeFixedFloatValueInfo("v", []int64{bh, seq, headDim}),
				},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{bh, seq, headDim})},
				Node: []*onnxpb.NodeProto{
					{
						Name: proto.String("tr_k"), OpType: proto.String("Transpose"), Input: []string{"k_raw"}, Output: []string{"kt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1}}},
					},
					{Name: proto.String("mm1"), OpType: proto.String("MatMul"), Input: []string{"q", "kt"}, Output: []string{"scores"}},
					{
						Name: proto.String("sm"), OpType: proto.String("Softmax"), Input: []string{"scores"}, Output: []string{"probs"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
					},
					{Name: proto.String("mm2"), OpType: proto.String("MatMul"), Input: []string{"probs", "v"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		qVals := deterministicFloats(int(bh*seq*headDim), 1401)
		for i := range qVals {
			qVals[i] *= 0.125
		}
		inputs := map[string]*Tensor{
			"q":     floatTensor(t, []int64{bh, seq, headDim}, qVals),
			"k_raw": floatTensor(t, []int64{bh, seq, headDim}, deterministicFloats(int(bh*seq*headDim), 1402)),
			"v":     floatTensor(t, []int64{bh, seq, headDim}, deterministicFloats(int(bh*seq*headDim), 1403)),
		}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if len(gpuModel.plan.metal.fusedSDPA) != 1 || len(gpuModel.plan.metal.fusedSDPATransposeSkip) != 1 {
			t.Fatalf("expected 1 fused SDPA + 1 transpose skip, got fused=%d trSkip=%d",
				len(gpuModel.plan.metal.fusedSDPA), len(gpuModel.plan.metal.fusedSDPATransposeSkip))
		}
		gpuSess := modelSession(t, gpuModel)
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 1 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected GPUStats: %+v err=%v", stats, err)
		}
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
	})

	for _, fp16 := range []bool{false, true} {
		name := "rank3_clip_text_double_mask_b2_fp32"
		if fp16 {
			name = "rank3_clip_text_double_mask_b2_fp16"
		}
		t.Run(name, func(t *testing.T) {
			const (
				batch   = int64(2)
				heads   = int64(4)
				bh      = batch * heads
				seq     = int64(16)
				headDim = int64(32)
			)
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String(name),
					Input: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("q", []int64{bh, seq, headDim}),
						makeFixedFloatValueInfo("k_raw", []int64{bh, seq, headDim}),
						makeFixedFloatValueInfo("v", []int64{bh, seq, headDim}),
						makeFixedFloatValueInfo("causal", []int64{1, 1, seq, seq}),
						makeFixedFloatValueInfo("pad", []int64{batch, 1, 1, seq}),
					},
					Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{bh, seq, headDim})},
					Initializer: []*onnxpb.TensorProto{
						makeInt64Initializer("s4", []int64{4}, []int64{batch, heads, seq, seq}),
						makeInt64Initializer("s3", []int64{3}, []int64{bh, seq, seq}),
					},
					Node: []*onnxpb.NodeProto{
						{
							Name: proto.String("tr_k"), OpType: proto.String("Transpose"), Input: []string{"k_raw"}, Output: []string{"kt"},
							Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1}}},
						},
						{Name: proto.String("mm1"), OpType: proto.String("MatMul"), Input: []string{"q", "kt"}, Output: []string{"scores"}},
						{Name: proto.String("r6"), OpType: proto.String("Reshape"), Input: []string{"scores", "s4"}, Output: []string{"r6_out"}},
						{Name: proto.String("add1"), OpType: proto.String("Add"), Input: []string{"r6_out", "causal"}, Output: []string{"a1_out"}},
						{Name: proto.String("r7"), OpType: proto.String("Reshape"), Input: []string{"a1_out", "s3"}, Output: []string{"r7_out"}},
						{Name: proto.String("r8"), OpType: proto.String("Reshape"), Input: []string{"r7_out", "s4"}, Output: []string{"r8_out"}},
						{Name: proto.String("add2"), OpType: proto.String("Add"), Input: []string{"r8_out", "pad"}, Output: []string{"a2_out"}},
						{Name: proto.String("r9"), OpType: proto.String("Reshape"), Input: []string{"a2_out", "s3"}, Output: []string{"r9_out"}},
						{
							Name: proto.String("sm"), OpType: proto.String("Softmax"), Input: []string{"r9_out"}, Output: []string{"probs"},
							Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
						},
						{Name: proto.String("mm2"), OpType: proto.String("MatMul"), Input: []string{"probs", "v"}, Output: []string{"y"}},
					},
				},
			}

			causalVals := make([]float32, seq*seq)
			for r := int64(0); r < seq; r++ {
				for c := r + 1; c < seq; c++ {
					causalVals[r*seq+c] = -3.4028235e+38
				}
			}
			// Distinct per-batch padding lengths (batch 0: 5 valid tokens, batch 1: 11 valid tokens).
			padVals := make([]float32, batch*seq)
			for c := int64(5); c < seq; c++ {
				padVals[c] = -3.4028235e+38
			}
			for c := int64(11); c < seq; c++ {
				padVals[seq+c] = -3.4028235e+38
			}

			data := modelBytes(t, wire)
			qVals := deterministicFloats(int(bh*seq*headDim), 1501)
			for i := range qVals {
				qVals[i] *= 0.1767767
			}
			inputs := map[string]*Tensor{
				"q":      floatTensor(t, []int64{bh, seq, headDim}, qVals),
				"k_raw":  floatTensor(t, []int64{bh, seq, headDim}, deterministicFloats(int(bh*seq*headDim), 1502)),
				"v":      floatTensor(t, []int64{bh, seq, headDim}, deterministicFloats(int(bh*seq*headDim), 1503)),
				"causal": floatTensor(t, []int64{1, 1, seq, seq}, causalVals),
				"pad":    floatTensor(t, []int64{batch, 1, 1, seq}, padVals),
			}

			cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			execOpts := ExecutionOptions{Device: DeviceMetal}
			tol := 1e-4
			if fp16 {
				execOpts.WeightPrecision = WeightFloat16
				execOpts.ActivationPrecision = ActivationFloat16
				tol = 5e-3
			}

			gpuModel := loadedModel(t, data, Options{Execution: execOpts})
			if len(gpuModel.plan.metal.fusedSDPA) != 1 || len(gpuModel.plan.metal.fusedSDPATransposeSkip) != 1 {
				t.Fatalf("expected 1 fused SDPA + 1 transpose skip, got fused=%d trSkip=%d",
					len(gpuModel.plan.metal.fusedSDPA), len(gpuModel.plan.metal.fusedSDPATransposeSkip))
			}

			gpuSess := modelSession(t, gpuModel)
			gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			stats, err := gpuSess.GPUStats()
			if err != nil || stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
				t.Fatalf("expected 1 ScopeSubmit and 0 HostFallbackOps, got %+v err=%v", stats, err)
			}
			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tol, tol)
		})
	}
}

func TestMetalQDQConstantFoldingAndParity(t *testing.T) {
	requireMetal(t)

	convW := make([]int32, 3*2*3*3)
	for i := range convW {
		convW[i] = int32(((i * 17) % 41) - 20)
	}

	mmW := make([]int32, 12*4)
	for i := range mmW {
		mmW[i] = int32(((i * 13) % 31) - 15)
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("qdq_conv_relu_matmul"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{1, 2, 4, 4}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("y", []int64{1, 4}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("act_scale", nil, []float32{0.05}),
				{Name: proto.String("act_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)), RawData: []byte{128}},
				{Name: proto.String("conv_w_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{3, 2, 3, 3}, Int32Data: convW},
				makeFloatInitializer("conv_w_scale", []int64{3}, []float32{0.05, 0.08, 0.06}),
				{Name: proto.String("conv_w_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{3}, Int32Data: []int32{0, 1, -2}},
				makeFloatInitializer("conv_b", []int64{3}, []float32{0.1, -0.2, 0.05}),
				{Name: proto.String("reshape_shape"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{2}, Int64Data: []int64{1, 12}},
				{Name: proto.String("mm_w_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{12, 4}, Int32Data: mmW},
				makeFloatInitializer("mm_w_scale", nil, []float32{0.04}),
				{Name: proto.String("mm_w_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Int32Data: []int32{0}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("q_act"), OpType: proto.String("QuantizeLinear"), Input: []string{"x", "act_scale", "act_zp"}, Output: []string{"x_q"}},
				{Name: proto.String("dq_act"), OpType: proto.String("DequantizeLinear"), Input: []string{"x_q", "act_scale", "act_zp"}, Output: []string{"x_dq"}},
				{
					Name:   proto.String("dq_conv_w"),
					OpType: proto.String("DequantizeLinear"),
					Input:  []string{"conv_w_q", "conv_w_scale", "conv_w_zp"},
					Output: []string{"conv_w_f32"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
				{Name: proto.String("conv"), OpType: proto.String("Conv"), Input: []string{"x_dq", "conv_w_f32", "conv_b"}, Output: []string{"conv_out"}},
				{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"conv_out"}, Output: []string{"relu_out"}},
				{Name: proto.String("reshape"), OpType: proto.String("Reshape"), Input: []string{"relu_out", "reshape_shape"}, Output: []string{"flat"}},
				{Name: proto.String("dq_mm_w"), OpType: proto.String("DequantizeLinear"), Input: []string{"mm_w_q", "mm_w_scale", "mm_w_zp"}, Output: []string{"mm_w_f32"}},
				{Name: proto.String("matmul"), OpType: proto.String("MatMul"), Input: []string{"flat", "mm_w_f32"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuModel := loadedModel(t, data, Options{})
	countQDQ := func(m *Model) (qCount, dqCount int) {
		for _, step := range m.plan.steps {
			switch step.Operator {
			case "QuantizeLinear":
				qCount++
			case "DequantizeLinear":
				dqCount++
			}
		}

		return qCount, dqCount
	}

	if q, dq := countQDQ(cpuModel); q != 1 || dq != 1 {
		t.Fatalf("expected weight DequantizeLinear nodes folded (want 1 Q, 1 DQ), got %d Q, %d DQ", q, dq)
	}

	inputs := map[string]*Tensor{
		"x": floatTensor(t, []int64{1, 2, 4, 4}, deterministicFloats(2*4*4, 2025)),
	}
	cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name string
		wp   WeightPrecision
		ap   ActivationPrecision
		tol  float64
	}{
		{"FP32", WeightFloat32, ActivationFloat32, 1e-4},
		{"FP16", WeightFloat16, ActivationFloat32, 1e-2},
		{"FP16_ActFP16", WeightFloat16, ActivationFloat16, 2e-2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gpuModel := loadedModel(t, data, Options{Execution: ExecutionOptions{
				Device:              DeviceMetal,
				WeightPrecision:     tc.wp,
				ActivationPrecision: tc.ap,
			}})
			if q, dq := countQDQ(gpuModel); q != 1 || dq != 1 {
				t.Fatalf("Metal model expected weight DequantizeLinear folded (want 1 Q, 1 DQ), got %d Q, %d DQ", q, dq)
			}

			gpuSess := modelSession(t, gpuModel)
			gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			stats, statsErr := gpuSess.GPUStats()
			if statsErr != nil {
				t.Fatal(statsErr)
			}

			if stats.HostFallbackOps != 0 || stats.DeviceOps < 4 || stats.ScopeSubmits != 1 {
				t.Fatalf("unexpected Metal QDQ stats (want 0 fallback, >=4 device ops, 1 submit): %+v", stats)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.tol, tc.tol)
		})
	}
}

func TestMetalConv1DParity(t *testing.T) {
	requireMetal(t)

	for _, tc := range []struct {
		name     string
		xShape   []int64
		wShape   []int64
		stride   int64
		pads     []int64
		dilation int64
		group    int64
		withBias bool
	}{
		{"stride1_pad1", []int64{1, 4, 12}, []int64{6, 4, 3}, 1, []int64{1, 1}, 1, 1, true},
		{"stride2_group2_dil2", []int64{2, 4, 15}, []int64{6, 2, 3}, 2, []int64{2, 2}, 2, 2, true},
		{"stride2_nobias", []int64{1, 3, 11}, []int64{5, 3, 3}, 2, []int64{1, 1}, 1, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			xVals := deterministicFloats(int(tc.xShape[0]*tc.xShape[1]*tc.xShape[2]), 101)
			wVals := deterministicFloats(int(tc.wShape[0]*tc.wShape[1]*tc.wShape[2]), 203)
			inNames := []string{"x", "w"}
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tc.wShape, wVals),
			}
			if tc.withBias {
				inNames = append(inNames, "b")
				inits = append(inits, makeFloatInitializer("b", []int64{tc.wShape[0]}, deterministicFloats(int(tc.wShape[0]), 307)))
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(7),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("metal_conv1d_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.xShape)},
					Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_FLOAT), nil, false)},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{{
						Name:   proto.String("conv1d"),
						OpType: proto.String("Conv"),
						Input:  inNames,
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{tc.stride}},
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.pads},
							{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{tc.dilation}},
							{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.group)},
						},
					}},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{"x": floatTensor(t, tc.xShape, xVals)}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			for _, prec := range []struct {
				name string
				wp   WeightPrecision
				tol  float64
			}{
				{"FP32", WeightFloat32, 1e-4},
				{"FP16", WeightFloat16, 1e-2},
			} {
				t.Run(prec.name, func(t *testing.T) {
					sess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: prec.wp}}))
					gpuOut, runErr := sess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					stats, statsErr := sess.GPUStats()
					if statsErr != nil {
						t.Fatal(statsErr)
					}

					if stats.HostFallbackOps != 0 || stats.DeviceOps < 1 || stats.ScopeSubmits != 1 {
						t.Fatalf("expected GPU-resident 1D Conv, got stats=%+v", stats)
					}

					compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
				})
			}
		})
	}
}

func TestMetalFusedQDQParity(t *testing.T) {
	requireMetal(t)

	for _, tc := range []struct {
		name        string
		opset       int64
		qDType      DataType
		omitZP      bool
		zpVal       int32
		outputDType int64
		qScale      float32
		dqScale     float32
		dqZPVal     int32
		multiUse    bool
		wantFused   bool
	}{
		{"uint8_scalar_zp", 13, Uint8, false, 128, 0, 0.05, 0.05, 128, false, true},
		{"uint8_omitted_zp", 13, Uint8, true, 0, 0, 0.04, 0.04, 0, false, true},
		{"int8_scalar_zp", 13, Int8, false, -5, 0, 0.06, 0.06, -5, false, true},
		{"int8_omitted_zp_output_dtype", 21, Int8, true, 0, 3, 0.03, 0.03, 0, false, true},
		{"mismatch_scale_fallback", 13, Uint8, false, 128, 0, 0.05, 0.06, 128, false, false},
		{"mismatch_zp_fallback", 13, Int8, false, -5, 0, 0.05, 0.05, 3, false, false},
		{"multi_consumer_fallback", 13, Uint8, false, 128, 0, 0.05, 0.05, 128, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			shape := []int64{1, 3, 4, 4}
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("q_scale", []int64{1}, []float32{tc.qScale}),
				makeFloatInitializer("dq_scale", []int64{1}, []float32{tc.dqScale}),
			}
			qInputs := []string{"x", "q_scale"}
			dqInputs := []string{"x_q", "dq_scale"}
			if !tc.omitZP {
				zpProtoType := int32(onnxpb.TensorProto_UINT8)
				if tc.qDType == Int8 {
					zpProtoType = int32(onnxpb.TensorProto_INT8)
				}

				inits = append(inits,
					&onnxpb.TensorProto{Name: proto.String("q_zp"), DataType: proto.Int32(zpProtoType), Dims: []int64{1}, Int32Data: []int32{tc.zpVal}},
					&onnxpb.TensorProto{Name: proto.String("dq_zp"), DataType: proto.Int32(zpProtoType), Dims: []int64{1}, Int32Data: []int32{tc.dqZPVal}},
				)
				qInputs = append(qInputs, "q_zp")
				dqInputs = append(dqInputs, "dq_zp")
			}

			var qAttrs []*onnxpb.AttributeProto
			if tc.outputDType != 0 {
				qAttrs = append(qAttrs, &onnxpb.AttributeProto{
					Name: proto.String("output_dtype"),
					Type: onnxpb.AttributeProto_INT.Enum(),
					I:    proto.Int64(tc.outputDType),
				})
			}

			nodes := []*onnxpb.NodeProto{
				{Name: proto.String("q"), OpType: proto.String("QuantizeLinear"), Input: qInputs, Output: []string{"x_q"}, Attribute: qAttrs},
				{Name: proto.String("dq"), OpType: proto.String("DequantizeLinear"), Input: dqInputs, Output: []string{"x_dq"}},
			}
			outName := "x_dq"
			if tc.multiUse {
				nodes = append(nodes,
					&onnxpb.NodeProto{Name: proto.String("dq2"), OpType: proto.String("DequantizeLinear"), Input: dqInputs, Output: []string{"x_dq2"}},
					&onnxpb.NodeProto{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"x_dq", "x_dq2"}, Output: []string{"y"}},
				)
				outName = "y"
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(tc.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("fused_qdq_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", shape)},
					Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo(outName, shape)},
					Initializer: inits,
					Node:        nodes,
				},
			}

			data := modelBytes(t, wire)
			// Avoid exact half-integer multiples of scale so FP32/FP16 rounding is unambiguous.
			raw := deterministicFloats(3*4*4, 3031)
			for i, v := range raw {
				raw[i] = v + 0.0013
			}

			inputs := map[string]*Tensor{"x": floatTensor(t, shape, raw)}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			for _, prec := range []struct {
				name string
				wp   WeightPrecision
				ap   ActivationPrecision
				tol  float64
			}{
				{"FP32", WeightFloat32, ActivationFloat32, 1e-5},
				{"ActFP16", WeightFloat16, ActivationFloat16, 1e-1},
			} {
				t.Run(prec.name, func(t *testing.T) {
					sess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{
						Device:              DeviceMetal,
						WeightPrecision:     prec.wp,
						ActivationPrecision: prec.ap,
					}}))
					gpuOut, runErr := sess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					stats, statsErr := sess.GPUStats()
					if statsErr != nil {
						t.Fatal(statsErr)
					}

					if tc.wantFused {
						if stats.HostFallbackOps != 0 || stats.DeviceOps != 1 || stats.ScopeSubmits != 1 {
							t.Fatalf("expected fused QDQ stats (0 fallback, 1 device, 1 submit), got %+v", stats)
						}
					} else if stats.HostFallbackOps == 0 {
						t.Fatalf("expected fallback for %s, got %+v", tc.name, stats)
					}

					compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
				})
			}
		})
	}
}

func TestMetalResizeBilinearAndBicubicParity(t *testing.T) {
	requireMetal(t)

	for _, tc := range []struct {
		name       string
		mode       string
		coordMode  string
		useSizes   bool
		constInput bool
		inShape    []int64
		outShape   []int64
	}{
		{"linear_half_pixel_sizes", "linear", "half_pixel", true, false, []int64{1, 3, 5, 7}, []int64{1, 3, 12, 15}},
		{"linear_half_pixel_scales", "linear", "half_pixel", false, false, []int64{2, 2, 4, 6}, []int64{2, 2, 8, 12}},
		{"linear_align_corners", "linear", "align_corners", true, false, []int64{1, 4, 6, 6}, []int64{1, 4, 15, 11}},
		{"cubic_half_pixel_const", "cubic", "half_pixel", true, true, []int64{1, 2, 6, 6}, []int64{1, 2, 16, 16}},
		{"cubic_align_corners", "cubic", "align_corners", true, false, []int64{1, 3, 5, 5}, []int64{1, 3, 13, 13}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inLen := int(tc.inShape[0] * tc.inShape[1] * tc.inShape[2] * tc.inShape[3])
			xVals := deterministicFloats(inLen, 4109)

			var (
				graphInputs []*onnxpb.ValueInfoProto
				inits       []*onnxpb.TensorProto
				resizeIn    = []string{"x", ""}
				runInputs   map[string]*Tensor
			)

			if tc.constInput {
				posVals := deterministicFloats(inLen, 5113)
				inits = append(inits, makeFloatInitializer("pos_embed", tc.inShape, posVals))
				resizeIn[0] = "pos_embed"
				graphInputs = []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.outShape)}
				runInputs = map[string]*Tensor{"x": floatTensor(t, tc.outShape, deterministicFloats(int(tc.outShape[0]*tc.outShape[1]*tc.outShape[2]*tc.outShape[3]), 6117))}
			} else {
				graphInputs = []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.inShape)}
				runInputs = map[string]*Tensor{"x": floatTensor(t, tc.inShape, xVals)}
			}

			if tc.useSizes {
				inits = append(inits, &onnxpb.TensorProto{
					Name:      proto.String("sizes"),
					DataType:  proto.Int32(int32(onnxpb.TensorProto_INT64)),
					Dims:      []int64{4},
					Int64Data: tc.outShape,
				})
				resizeIn = append(resizeIn, "", "sizes")
			} else {
				inits = append(inits, makeFloatInitializer("scales", []int64{4}, []float32{
					1, 1,
					float32(tc.outShape[2]) / float32(tc.inShape[2]),
					float32(tc.outShape[3]) / float32(tc.inShape[3]),
				}))
				resizeIn = append(resizeIn, "scales")
			}

			attrs := []*onnxpb.AttributeProto{
				{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tc.mode)},
				{Name: proto.String("coordinate_transformation_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tc.coordMode)},
			}
			if tc.mode == "cubic" {
				attrs = append(attrs, &onnxpb.AttributeProto{
					Name: proto.String("cubic_coeff_a"),
					Type: onnxpb.AttributeProto_FLOAT.Enum(),
					F:    proto.Float32(-0.75),
				})
			}

			nodes := []*onnxpb.NodeProto{
				{
					Name:      proto.String("resize"),
					OpType:    proto.String("Resize"),
					Input:     resizeIn,
					Output:    []string{"r_out"},
					Attribute: attrs,
				},
			}
			outName := "r_out"
			if tc.constInput {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name:   proto.String("add"),
					OpType: proto.String("Add"),
					Input:  []string{"x", "r_out"},
					Output: []string{"y"},
				})
				outName = "y"
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("metal_resize_" + tc.name),
					Input:       graphInputs,
					Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo(outName, tc.outShape)},
					Initializer: inits,
					Node:        nodes,
				},
			}

			data := modelBytes(t, wire)
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), runInputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			for _, prec := range []struct {
				name string
				wp   WeightPrecision
				ap   ActivationPrecision
				tol  float64
			}{
				{"FP32", WeightFloat32, ActivationFloat32, 1e-5},
				{"ActFP16", WeightFloat16, ActivationFloat16, 1e-2},
			} {
				t.Run(prec.name, func(t *testing.T) {
					sess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{
						Device:              DeviceMetal,
						WeightPrecision:     prec.wp,
						ActivationPrecision: prec.ap,
					}}))
					gpuOut, runErr := sess.Run(context.Background(), runInputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					stats, statsErr := sess.GPUStats()
					if statsErr != nil {
						t.Fatal(statsErr)
					}

					if stats.HostFallbackOps != 0 || stats.DeviceOps < 1 || stats.ScopeSubmits != 1 {
						t.Fatalf("expected GPU-resident Resize (%s), got stats=%+v", tc.name, stats)
					}

					compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
				})
			}
		})
	}
}

func TestMetalConvTranspose2DParity(t *testing.T) {
	requireMetal(t)

	for _, tc := range []struct {
		name      string
		xShape    []int64
		wShape    []int64
		strides   []int64
		pads      []int64
		dilations []int64
		outPad    []int64
		group     int64
		withBias  bool
	}{
		{"stride2_pad0_bias", []int64{1, 4, 6, 6}, []int64{4, 8, 2, 2}, []int64{2, 2}, []int64{0, 0, 0, 0}, []int64{1, 1}, []int64{0, 0}, 1, true},
		{"stride4_pad1_outpad1_nobias", []int64{2, 3, 5, 5}, []int64{3, 4, 4, 4}, []int64{4, 4}, []int64{1, 1, 1, 1}, []int64{1, 1}, []int64{1, 1}, 1, false},
		{"stride2_group2_dil2_bias", []int64{1, 4, 5, 6}, []int64{4, 3, 3, 3}, []int64{2, 2}, []int64{1, 1, 1, 1}, []int64{2, 2}, []int64{0, 0}, 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			xLen := int(tc.xShape[0] * tc.xShape[1] * tc.xShape[2] * tc.xShape[3])
			wLen := int(tc.wShape[0] * tc.wShape[1] * tc.wShape[2] * tc.wShape[3])
			xVals := deterministicFloats(xLen, 7103)
			wVals := deterministicFloats(wLen, 7207)

			inNames := []string{"x", "w"}
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tc.wShape, wVals),
			}
			if tc.withBias {
				outC := tc.wShape[1] * tc.group
				inNames = append(inNames, "b")
				inits = append(inits, makeFloatInitializer("b", []int64{outC}, deterministicFloats(int(outC), 7309)))
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("metal_conv_transpose_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.xShape)},
					Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_FLOAT), nil, false)},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{{
						Name:   proto.String("ct"),
						OpType: proto.String("ConvTranspose"),
						Input:  inNames,
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.strides},
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.pads},
							{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.dilations},
							{Name: proto.String("output_padding"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.outPad},
							{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.group)},
						},
					}},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{"x": floatTensor(t, tc.xShape, xVals)}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			for _, prec := range []struct {
				name string
				wp   WeightPrecision
				ap   ActivationPrecision
				tol  float64
			}{
				{"FP32", WeightFloat32, ActivationFloat32, 1e-4},
				{"WeightFP16", WeightFloat16, ActivationFloat32, 1e-2},
				{"ActFP16", WeightFloat16, ActivationFloat16, 2e-2},
			} {
				t.Run(prec.name, func(t *testing.T) {
					sess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{
						Device:              DeviceMetal,
						WeightPrecision:     prec.wp,
						ActivationPrecision: prec.ap,
					}}))
					gpuOut, runErr := sess.Run(context.Background(), inputs, RunOptions{})
					if runErr != nil {
						t.Fatal(runErr)
					}

					stats, statsErr := sess.GPUStats()
					if statsErr != nil {
						t.Fatal(statsErr)
					}

					if stats.HostFallbackOps != 0 || stats.DeviceOps != 1 || stats.ScopeSubmits != 1 {
						t.Fatalf("expected GPU-resident ConvTranspose (%s), got stats=%+v", prec.name, stats)
					}

					compareOutputsAgainstCPU(t, cpuOut, gpuOut, prec.tol, prec.tol)
				})
			}
		})
	}
}

func TestZeroExtentKVCacheMetalSafety(t *testing.T) {
	requireMetal(t)

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(15)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("metal_zero_extent_kv_safety"),
			Input: []*onnxpb.ValueInfoProto{
				tensorValueInfoFixedProto("past", onnxpb.TensorProto_FLOAT, []int64{1, 6, 0, 64}),
				tensorValueInfoFixedProto("cur", onnxpb.TensorProto_FLOAT, []int64{1, 6, 2, 64}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("cat_empty", 1, nil, false),
				makeONNX12ValueInfo("cat_mixed", 1, nil, false),
				makeONNX12ValueInfo("tr_empty", 1, nil, false),
				makeONNX12ValueInfo("shp_empty", 7, nil, false),
				makeONNX12ValueInfo("shp_empty_slice", 7, nil, false),
				makeONNX12ValueInfo("sl_from_empty", 1, nil, false),
				makeONNX12ValueInfo("sl_to_empty", 1, nil, false),
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("sl_starts"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("sl_ends_0"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("sl_ends_2"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{2}},
				{Name: proto.String("sl_axes_2"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{2}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("relu_cur"), OpType: proto.String("Relu"), Input: []string{"cur"}, Output: []string{"cur_gpu"}},
				{
					Name:      proto.String("cat_empty_node"),
					OpType:    proto.String("Concat"),
					Input:     []string{"past", "past"},
					Output:    []string{"cat_empty"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				},
				{
					Name:      proto.String("cat_mixed_node"),
					OpType:    proto.String("Concat"),
					Input:     []string{"past", "cur_gpu"},
					Output:    []string{"cat_mixed"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				},
				{
					Name:      proto.String("tr_empty_node"),
					OpType:    proto.String("Transpose"),
					Input:     []string{"past"},
					Output:    []string{"tr_empty"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}},
				},
				{
					Name:   proto.String("shp_empty_node"),
					OpType: proto.String("Shape"),
					Input:  []string{"past"},
					Output: []string{"shp_empty"},
				},
				{
					Name:   proto.String("shp_slice_node"),
					OpType: proto.String("Shape"),
					Input:  []string{"cur_gpu"},
					Output: []string{"shp_empty_slice"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("start"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
						{Name: proto.String("end"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
					},
				},
				{
					Name:   proto.String("sl_from_empty_node"),
					OpType: proto.String("Slice"),
					Input:  []string{"past", "sl_starts", "sl_ends_2", "sl_axes_2"},
					Output: []string{"sl_from_empty"},
				},
				{
					Name:   proto.String("sl_to_empty_node"),
					OpType: proto.String("Slice"),
					Input:  []string{"cur_gpu", "sl_starts", "sl_ends_0", "sl_axes_2"},
					Output: []string{"sl_to_empty"},
				},
			},
		},
	}

	data := modelBytes(t, wire)
	inputs := map[string]*Tensor{
		"past": floatTensor(t, []int64{1, 6, 0, 64}, nil),
		"cur":  floatTensor(t, []int64{1, 6, 2, 64}, deterministicFloats(1*6*2*64, 4242)),
	}

	cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuOut, err := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for i := range cpuOut {
		if cpuOut[i].Tensor.DataType() == Int64 {
			wantVals, wErr := cpuOut[i].Tensor.Int64Values()
			if wErr != nil {
				t.Fatal(wErr)
			}

			assertInt64s(t, gpuOut[i].Tensor, cpuOut[i].Tensor.Shape(), wantVals)
			continue
		}

		compareOutputsAgainstCPU(t, cpuOut[i:i+1], gpuOut[i:i+1], 1e-5, 1e-5)
	}
}

func TestMetalAbsExpErfPowHalfParity(t *testing.T) {
	requireMetal(t)

	t.Run("abs_exp_erf_pow_half_single_scope", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_abs_exp_erf_pow_half"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4, 8})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4, 8})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("half_scalar", nil, []float32{0.5}),
					makeFloatInitializer("half_vec1", []int64{1}, []float32{0.5}),
					makeFloatInitializer("bias", []int64{1}, []float32{0.25}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("n_abs"), OpType: proto.String("Abs"), Input: []string{"x"}, Output: []string{"a"}},
					{Name: proto.String("n_add"), OpType: proto.String("Add"), Input: []string{"a", "bias"}, Output: []string{"pos"}},
					{Name: proto.String("n_pow_s"), OpType: proto.String("Pow"), Input: []string{"pos", "half_scalar"}, Output: []string{"p1"}},
					{Name: proto.String("n_pow_v"), OpType: proto.String("Pow"), Input: []string{"p1", "half_vec1"}, Output: []string{"p2"}},
					{Name: proto.String("n_exp"), OpType: proto.String("Exp"), Input: []string{"p2"}, Output: []string{"e"}},
					{Name: proto.String("n_erf"), OpType: proto.String("Erf"), Input: []string{"e"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 4, 8}, deterministicFloats(2*4*8, 9901)),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, tc := range []struct {
			name string
			wp   WeightPrecision
			act  ActivationPrecision
			tol  float64
		}{
			{"FP32", WeightFloat32, ActivationFloat32, 1e-5},
			{"FP16", WeightFloat16, ActivationFloat16, 2e-2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				gpuSess := modelSession(t, loadedModel(t, data, Options{
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tc.wp, ActivationPrecision: tc.act},
				}))

				var gpuOut []NamedTensor
				for repeat := range 2 {
					gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
					if err != nil {
						t.Fatalf("repeat %d failed: %v", repeat, err)
					}
				}

				stats, statsErr := gpuSess.GPUStats()
				if statsErr != nil || stats.DeviceOps != 6 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("unexpected stats (%s): %+v err=%v", tc.name, stats, statsErr)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.tol, tc.tol)
			})
		}
	})

	t.Run("pow_non_half_fallback", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_pow_three_fallback"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("three", nil, []float32{3.0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("n_pow"), OpType: proto.String("Pow"), Input: []string{"x", "three"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 4}, deterministicFloats(8, 9902)),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 0 || stats.HostFallbackOps != 1 || stats.ScopeSubmits != 0 {
			t.Fatalf("unexpected fallback stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})

	t.Run("pow_one_and_two_fp32_fp16", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_pow_one_two"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("one", nil, []float32{1.0}),
					makeFloatInitializer("two", nil, []float32{2.0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("p1"), OpType: proto.String("Pow"), Input: []string{"x", "one"}, Output: []string{"a"}},
					{Name: proto.String("p2"), OpType: proto.String("Pow"), Input: []string{"a", "two"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 4}, deterministicFloats(8, 9903)),
		}

		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, tc := range []struct {
			name string
			wp   WeightPrecision
			act  ActivationPrecision
			tol  float64
		}{
			{"FP32", WeightFloat32, ActivationFloat32, 1e-5},
			{"FP16", WeightFloat16, ActivationFloat16, 2e-2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				gpuSess := modelSession(t, loadedModel(t, data, Options{
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tc.wp, ActivationPrecision: tc.act},
				}))

				gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				stats, statsErr := gpuSess.GPUStats()
				if statsErr != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("unexpected stats (%s): %+v err=%v", tc.name, stats, statsErr)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.tol, tc.tol)
			})
		}
	})

	t.Run("scalar_gpu_resident_chain", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_scalar_gpu_chain"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{6})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", nil)},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("axes", []int64{1}, []int64{0}),
					makeFloatInitializer("half", nil, []float32{0.5}),
					makeFloatInitializer("two", nil, []float32{2.0}),
					makeFloatInitializer("one", nil, []float32{1.0}),
					makeFloatInitializer("bias", nil, []float32{0.25}),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("rs"),
						OpType:    proto.String("ReduceSum"),
						Input:     []string{"x", "axes"},
						Output:    []string{"s"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
					},
					{Name: proto.String("abs"), OpType: proto.String("Abs"), Input: []string{"s"}, Output: []string{"a"}},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"a", "bias"}, Output: []string{"pos"}},
					{Name: proto.String("p_half"), OpType: proto.String("Pow"), Input: []string{"pos", "half"}, Output: []string{"p1"}},
					{Name: proto.String("p_two"), OpType: proto.String("Pow"), Input: []string{"p1", "two"}, Output: []string{"p2"}},
					{Name: proto.String("p_one"), OpType: proto.String("Pow"), Input: []string{"p2", "one"}, Output: []string{"p3"}},
					{Name: proto.String("exp"), OpType: proto.String("Exp"), Input: []string{"p3"}, Output: []string{"e"}},
					{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"e"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{6}, deterministicFloats(6, 9904))}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 8 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected scalar chain stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})

	t.Run("dynamic_pow_exponent_and_fallbacks", func(t *testing.T) {
		dynWire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("metal_dyn_pow"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 4}),
					makeFixedFloatValueInfo("exp", []int64{1}),
				},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 4})},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("abs"), OpType: proto.String("Abs"), Input: []string{"x"}, Output: []string{"pos"}},
					{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"pos", "exp"}, Output: []string{"y"}},
				},
			},
		}

		dynData := modelBytes(t, dynWire)
		xPos := floatTensor(t, []int64{2, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		cpuSess := modelSession(t, loadedModel(t, dynData, Options{}))
		gpuSess := modelSession(t, loadedModel(t, dynData, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))

		for _, tc := range []struct {
			expVal       float32
			wantDevice   int
			wantFallback int
		}{
			{0.5, 2, 0},
			{2.0, 2, 0},
			{3.0, 1, 1},
		} {
			inputs := map[string]*Tensor{"x": xPos, "exp": floatTensor(t, []int64{1}, []float32{tc.expVal})}
			cpuOut, runErr := cpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			stats, statsErr := gpuSess.GPUStats()
			if statsErr != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback {
				t.Fatalf("exp=%v stats=%+v want=(%d, %d) err=%v", tc.expVal, stats, tc.wantDevice, tc.wantFallback, statsErr)
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-4, 1e-4)
		}

		// Host scalar and zero-extent fallbacks for Abs and Pow.
		hostScalarWire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_host_scalar_fallback"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", nil)},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", nil)},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("two", nil, []float32{2.0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("abs"), OpType: proto.String("Abs"), Input: []string{"x"}, Output: []string{"a"}},
					{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"a", "two"}, Output: []string{"y"}},
				},
			},
		}

		hsSess := modelSession(t, loadedModel(t, modelBytes(t, hostScalarWire), Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		hsOut, err := hsSess.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, nil, []float32{-3.0})}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		if got, fErr := hsOut[0].Tensor.Float32Values(); fErr != nil || len(got) != 1 || math.Abs(float64(got[0]-9.0)) > 1e-5 {
			t.Fatalf("host scalar Abs+Pow = %v, err=%v", got, fErr)
		}

		emptyWire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_empty_abs_pow"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{0, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{0, 4})},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("two", nil, []float32{2.0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("abs"), OpType: proto.String("Abs"), Input: []string{"x"}, Output: []string{"a"}},
					{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"a", "two"}, Output: []string{"y"}},
				},
			},
		}

		emptySess := modelSession(t, loadedModel(t, modelBytes(t, emptyWire), Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		if _, err = emptySess.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, []int64{0, 4}, nil)}, RunOptions{}); err != nil {
			t.Fatal(err)
		}

		int64Wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("metal_int64_abs"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedInt64ValueInfo("x", []int64{3})},
				Output: []*onnxpb.ValueInfoProto{makeFixedInt64ValueInfo("y", []int64{3})},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("abs"), OpType: proto.String("Abs"), Input: []string{"x"}, Output: []string{"y"}},
				},
			},
		}

		i64Sess := modelSession(t, loadedModel(t, modelBytes(t, int64Wire), Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		i64Out, err := i64Sess.Run(context.Background(), map[string]*Tensor{"x": intTensor(t, []int64{3}, []int64{-2, 0, 3})}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt64s(t, i64Out[0].Tensor, []int64{3}, []int64{2, 0, 3})
	})
}

func TestMetalReduceSumParity(t *testing.T) {
	requireMetal(t)

	type testcase struct {
		name              string
		opset             int64
		inShape           []int64
		axes              []int64
		hasAxesInput      bool
		keepdims          int64
		noopWithEmptyAxes int64
		outShape          []int64
		isInt64           bool
		wantDevice        int
		wantFallback      int
		wantSubmits       int
	}

	tests := []testcase{
		{
			name:         "opset11_attr_axis1_keepdims0",
			opset:        11,
			inShape:      []int64{2, 4, 8},
			axes:         []int64{1},
			keepdims:     0,
			outShape:     []int64{2, 8},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset11_attr_neg_axis_keepdims1",
			opset:        11,
			inShape:      []int64{2, 4, 8},
			axes:         []int64{-1},
			keepdims:     1,
			outShape:     []int64{2, 4, 1},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset11_attr_multi_axis_keepdims0",
			opset:        11,
			inShape:      []int64{2, 3, 4, 5},
			axes:         []int64{0, -2},
			keepdims:     0,
			outShape:     []int64{3, 5},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset11_attr_omitted_all_axes_keepdims0",
			opset:        11,
			inShape:      []int64{2, 3, 4},
			keepdims:     0,
			outShape:     nil,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset13_input_single_axis_keepdims0",
			opset:        13,
			inShape:      []int64{2, 5, 6},
			axes:         []int64{1},
			hasAxesInput: true,
			keepdims:     0,
			outShape:     []int64{2, 6},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset13_input_multi_axis_keepdims1",
			opset:        13,
			inShape:      []int64{2, 3, 4, 5},
			axes:         []int64{1, 3},
			hasAxesInput: true,
			keepdims:     1,
			outShape:     []int64{2, 1, 4, 1},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "opset13_input_neg_axes_keepdims0",
			opset:        13,
			inShape:      []int64{2, 3, 4, 5},
			axes:         []int64{-1, -3},
			hasAxesInput: true,
			keepdims:     0,
			outShape:     []int64{2, 4},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:              "opset13_empty_axes_noop",
			opset:             13,
			inShape:           []int64{2, 3, 4},
			axes:              []int64{},
			hasAxesInput:      true,
			keepdims:          1,
			noopWithEmptyAxes: 1,
			outShape:          []int64{2, 3, 4},
			wantDevice:        1,
			wantFallback:      0,
			wantSubmits:       1,
		},
		{
			name:              "opset13_omitted_axes_reduce_all_keepdims1",
			opset:             13,
			inShape:           []int64{2, 3, 4},
			hasAxesInput:      false,
			keepdims:          1,
			noopWithEmptyAxes: 0,
			outShape:          []int64{1, 1, 1},
			wantDevice:        1,
			wantFallback:      0,
			wantSubmits:       1,
		},
		{
			name:         "opset13_1d_to_scalar",
			opset:        13,
			inShape:      []int64{8},
			axes:         []int64{0},
			hasAxesInput: true,
			keepdims:     0,
			outShape:     nil,
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
		{
			name:         "fallback_int64",
			opset:        13,
			inShape:      []int64{2, 4},
			axes:         []int64{1},
			hasAxesInput: true,
			keepdims:     0,
			outShape:     []int64{2},
			isInt64:      true,
			wantDevice:   0,
			wantFallback: 1,
			wantSubmits:  0,
		},
		{
			name:              "opset13_omitted_axes_noop",
			opset:             13,
			inShape:           []int64{2, 3, 4},
			keepdims:          1,
			noopWithEmptyAxes: 1,
			outShape:          []int64{2, 3, 4},
			wantDevice:        1,
			wantFallback:      0,
			wantSubmits:       1,
		},
		{
			name:         "opset13_all_axes_keepdims1",
			opset:        13,
			inShape:      []int64{2, 3, 4},
			axes:         []int64{0, 1, 2},
			hasAxesInput: true,
			keepdims:     1,
			outShape:     []int64{1, 1, 1},
			wantDevice:   1,
			wantFallback: 0,
			wantSubmits:  1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				inInfo  *onnxpb.ValueInfoProto
				outInfo *onnxpb.ValueInfoProto
				xTensor *Tensor
				inits   []*onnxpb.TensorProto
				nodeIns = []string{"x"}
				attrs   = []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.keepdims)}}
				elems   = int(metalShapeElements(tc.inShape))
			)

			if tc.isInt64 {
				inInfo = makeFixedInt64ValueInfo("x", tc.inShape)
				outInfo = makeFixedInt64ValueInfo("y", tc.outShape)
				vals := make([]int64, elems)
				for i := range vals {
					vals[i] = int64(i) - 3
				}

				xTensor = intTensor(t, tc.inShape, vals)
			} else {
				inInfo = makeFixedFloatValueInfo("x", tc.inShape)
				outInfo = makeFixedFloatValueInfo("y", tc.outShape)
				xTensor = floatTensor(t, tc.inShape, deterministicFloats(elems, 9951))
			}

			if tc.opset >= 13 {
				if tc.noopWithEmptyAxes != 0 {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.noopWithEmptyAxes)})
				}

				if tc.hasAxesInput {
					inits = append(inits, makeInt64Initializer("axes", []int64{int64(len(tc.axes))}, tc.axes))
					nodeIns = append(nodeIns, "axes")
				}
			} else {
				if tc.noopWithEmptyAxes != 0 {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.noopWithEmptyAxes)})
				}

				if len(tc.axes) > 0 {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tc.axes})
				}
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tc.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("reducesum_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{inInfo},
					Output:      []*onnxpb.ValueInfoProto{outInfo},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("rs"), OpType: proto.String("ReduceSum"), Input: nodeIns, Output: []string{"y"}, Attribute: attrs},
					},
				},
			}

			data := modelBytes(t, wire)
			inputs := map[string]*Tensor{"x": xTensor}
			cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32},
			}))

			var gpuOut []NamedTensor
			for repeat := range 2 {
				gpuOut, err = gpuSess.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					t.Fatalf("repeat %d failed: %v", repeat, err)
				}
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback || stats.ScopeSubmits != tc.wantSubmits {
				t.Fatalf("unexpected ReduceSum stats (%s): %+v err=%v", tc.name, stats, err)
			}

			if tc.isInt64 {
				gotVals, gotErr := gpuOut[0].Tensor.Int64Values()
				if gotErr != nil {
					t.Fatal(gotErr)
				}

				wantVals, wantErr := cpuOut[0].Tensor.Int64Values()
				if wantErr != nil {
					t.Fatal(wantErr)
				}

				if !slices.Equal(gotVals, wantVals) {
					t.Fatalf("int64 mismatch: got %v want %v", gotVals, wantVals)
				}

				return
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
		})
	}

	t.Run("scalar_output_stays_gpu_resident", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("reducesum_scalar_chain"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{8})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", nil)},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("axes", []int64{1}, []int64{0}),
					makeFloatInitializer("one", nil, []float32{1.0}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"r"}},
					{
						Name:      proto.String("rs"),
						OpType:    proto.String("ReduceSum"),
						Input:     []string{"r", "axes"},
						Output:    []string{"s"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
					},
					{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"s", "one"}, Output: []string{"y"}},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{8}, deterministicFloats(8, 9952))}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected scalar chain stats: %+v err=%v", stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	})

	t.Run("scalar_noop_and_fp16_and_fallbacks", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("reducesum_scalar_noop"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{8})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", nil)},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("axes", []int64{1}, []int64{0}),
					makeInt64Initializer("empty_axes", []int64{0}, nil),
				},
				Node: []*onnxpb.NodeProto{
					{
						Name:      proto.String("rs1"),
						OpType:    proto.String("ReduceSum"),
						Input:     []string{"x", "axes"},
						Output:    []string{"s"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
					},
					{
						Name:   proto.String("rs2"),
						OpType: proto.String("ReduceSum"),
						Input:  []string{"s", "empty_axes"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
							{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						},
					},
				},
			},
		}

		data := modelBytes(t, wire)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{8}, deterministicFloats(8, 9953))}
		cpuOut, err := modelSession(t, loadedModel(t, data, Options{})).Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, tc := range []struct {
			name string
			wp   WeightPrecision
			act  ActivationPrecision
			tol  float64
		}{
			{"FP32", WeightFloat32, ActivationFloat32, 1e-5},
			{"FP16", WeightFloat16, ActivationFloat16, 2e-2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				gpuSess := modelSession(t, loadedModel(t, data, Options{
					Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: tc.wp, ActivationPrecision: tc.act},
				}))

				gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}

				stats, statsErr := gpuSess.GPUStats()
				if statsErr != nil || stats.DeviceOps != 2 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("unexpected stats (%s): %+v err=%v", tc.name, stats, statsErr)
				}

				compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.tol, tc.tol)
			})
		}

		// Host scalar and zero-extent fallbacks.
		for _, tc := range []struct {
			name  string
			shape []int64
			vals  []float32
		}{
			{"host_scalar", nil, []float32{3.5}},
			{"zero_extent", []int64{0, 4}, nil},
		} {
			t.Run(tc.name, func(t *testing.T) {
				fbWire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(9),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
					Graph: &onnxpb.GraphProto{
						Name:   proto.String("reducesum_fb_" + tc.name),
						Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.shape)},
						Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", tc.shape)},
						Node: []*onnxpb.NodeProto{
							{
								Name:      proto.String("rs"),
								OpType:    proto.String("ReduceSum"),
								Input:     []string{"x"},
								Output:    []string{"y"},
								Attribute: []*onnxpb.AttributeProto{{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
							},
						},
					},
				}

				fbSess := modelSession(t, loadedModel(t, modelBytes(t, fbWire), Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
				if _, runErr := fbSess.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, tc.shape, tc.vals)}, RunOptions{}); runErr != nil {
					t.Fatal(runErr)
				}

				stats, statsErr := fbSess.GPUStats()
				if statsErr != nil || stats.DeviceOps != 0 || stats.HostFallbackOps != 1 {
					t.Fatalf("unexpected fallback stats: %+v err=%v", stats, statsErr)
				}
			})
		}
	})
}

func TestMetalSliceEdgeAndFallbackParity(t *testing.T) {
	requireMetal(t)

	type sliceCase struct {
		name         string
		inShape      []int64
		starts       []int64
		ends         []int64
		axes         []int64
		steps        []int64
		omitAxes     bool
		omitSteps    bool
		act          ActivationPrecision
		wantDevice   int
		wantFallback int
	}

	cases := []sliceCase{
		{
			name:         "identity_full_axis",
			inShape:      []int64{2, 4, 6},
			starts:       []int64{0},
			ends:         []int64{4},
			axes:         []int64{1},
			steps:        []int64{1},
			wantDevice:   1,
			wantFallback: 0,
		},
		{
			name:         "neg_starts_ends_axes_omit_steps",
			inShape:      []int64{2, 5, 6},
			starts:       []int64{-4},
			ends:         []int64{-1},
			axes:         []int64{-2},
			omitSteps:    true,
			wantDevice:   1,
			wantFallback: 0,
		},
		{
			name:         "neg_step_reverse",
			inShape:      []int64{2, 6, 4},
			starts:       []int64{-1},
			ends:         []int64{-7},
			axes:         []int64{1},
			steps:        []int64{-1},
			wantDevice:   1,
			wantFallback: 0,
		},
		{
			name:         "strided_step2_omit_axes_fp16",
			inShape:      []int64{6, 4},
			starts:       []int64{1},
			ends:         []int64{6},
			steps:        []int64{2},
			omitAxes:     true,
			act:          ActivationFloat16,
			wantDevice:   1,
			wantFallback: 0,
		},
		{
			name:         "rank7_gather_rows_fallback",
			inShape:      []int64{1, 1, 5, 2, 1, 1, 2},
			starts:       []int64{1},
			ends:         []int64{4},
			axes:         []int64{2},
			steps:        []int64{1},
			wantDevice:   1,
			wantFallback: 0,
		},
		{
			name:         "rank7_outer_gt_1_cpu_fallback",
			inShape:      []int64{2, 1, 4, 2, 1, 1, 2},
			starts:       []int64{1},
			ends:         []int64{3},
			axes:         []int64{2},
			steps:        []int64{1},
			wantDevice:   0,
			wantFallback: 1,
		},
		{
			name:         "multi_axis_gpu",
			inShape:      []int64{3, 4, 5},
			starts:       []int64{1, 1},
			ends:         []int64{3, 4},
			axes:         []int64{0, 2},
			steps:        []int64{1, 1},
			wantDevice:   1,
			wantFallback: 0,
		},
		{
			name:         "empty_output_in_scope",
			inShape:      []int64{2, 4},
			starts:       []int64{2},
			ends:         []int64{2},
			axes:         []int64{1},
			steps:        []int64{1},
			wantDevice:   1,
			wantFallback: 0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inits := []*onnxpb.TensorProto{
				makeInt64Initializer("starts", []int64{int64(len(tc.starts))}, tc.starts),
				makeInt64Initializer("ends", []int64{int64(len(tc.ends))}, tc.ends),
			}

			nodeIns := []string{"x", "starts", "ends"}
			if !tc.omitAxes {
				inits = append(inits, makeInt64Initializer("axes", []int64{int64(len(tc.axes))}, tc.axes))
				nodeIns = append(nodeIns, "axes")
			}

			if !tc.omitSteps {
				if tc.omitAxes {
					inits = append(inits, makeInt64Initializer("axes", []int64{int64(len(tc.starts))}, []int64{0}))
					nodeIns = append(nodeIns, "axes")
				}

				inits = append(inits, makeInt64Initializer("steps", []int64{int64(len(tc.steps))}, tc.steps))
				nodeIns = append(nodeIns, "steps")
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("slice_" + tc.name),
					Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", tc.inShape)},
					Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{
						{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: nodeIns, Output: []string{"y"}},
					},
				},
			}

			data := modelBytes(t, wire)
			elems := int(metalShapeElements(tc.inShape))
			inputs := map[string]*Tensor{"x": floatTensor(t, tc.inShape, deterministicFloats(elems, 9971))}

			cpuOut, err := modelSession(t, loadedModel(t, data, Options{Limits: largeModelLimits()})).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			wp := WeightFloat32
			if tc.act == ActivationFloat16 {
				wp = WeightFloat16
			}

			gpuSess := modelSession(t, loadedModel(t, data, Options{
				Limits:    largeModelLimits(),
				Execution: ExecutionOptions{Device: DeviceMetal, WeightPrecision: wp, ActivationPrecision: tc.act},
			}))

			gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			stats, err := gpuSess.GPUStats()
			if err != nil || stats.DeviceOps != tc.wantDevice || stats.HostFallbackOps != tc.wantFallback {
				t.Fatalf("unexpected Slice stats (%s): %+v want=(%d, %d) err=%v", tc.name, stats, tc.wantDevice, tc.wantFallback, err)
			}

			tol := 1e-5
			if tc.act == ActivationFloat16 {
				tol = 2e-2
			}

			compareOutputsAgainstCPU(t, cpuOut, gpuOut, tol, tol)
		})
	}

	t.Run("int64_slice_fallback", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("slice_int64"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedInt64ValueInfo("x", []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedInt64ValueInfo("y", []int64{2, 2})},
				Initializer: []*onnxpb.TensorProto{
					makeInt64Initializer("starts", []int64{1}, []int64{1}),
					makeInt64Initializer("ends", []int64{1}, []int64{3}),
					makeInt64Initializer("axes", []int64{1}, []int64{1}),
				},
				Node: []*onnxpb.NodeProto{
					{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: []string{"x", "starts", "ends", "axes"}, Output: []string{"y"}},
				},
			},
		}

		gpuSess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
		out, err := gpuSess.Run(context.Background(), map[string]*Tensor{"x": intTensor(t, []int64{2, 4}, []int64{1, 2, 3, 4, 5, 6, 7, 8})}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt64s(t, out[0].Tensor, []int64{2, 2}, []int64{2, 3, 6, 7})
	})
}

func TestMetalIfBranchSliceOuterGt1Parity(t *testing.T) {
	requireMetal(t)

	thenGraph := &onnxpb.GraphProto{
		Name: proto.String("then_slice"),
		Node: []*onnxpb.NodeProto{
			{Name: proto.String("t_slice"), OpType: proto.String("Slice"), Input: []string{"h", "starts", "ends", "axes"}, Output: []string{"t_out"}},
		},
		Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("t_out", []int64{1, 1, 2, 2})},
	}

	elseGraph := &onnxpb.GraphProto{
		Name: proto.String("else_slice"),
		Node: []*onnxpb.NodeProto{
			{Name: proto.String("e_slice"), OpType: proto.String("Slice"), Input: []string{"h", "starts", "ends_alt", "axes", "steps_alt"}, Output: []string{"e_out"}},
		},
		Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("e_out", []int64{1, 1, 2, 2})},
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("if_branch_slice_outer_gt_1"),
			Input: []*onnxpb.ValueInfoProto{
				tensorValueInfoFixedProto("cond", onnxpb.TensorProto_BOOL, []int64{1}),
				makeFixedFloatValueInfo("x", []int64{1, 1, 2, 3}),
			},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 1, 2, 2})},
			Initializer: []*onnxpb.TensorProto{
				makeInt64Initializer("starts", []int64{1}, []int64{0}),
				makeInt64Initializer("ends", []int64{1}, []int64{2}),
				makeInt64Initializer("ends_alt", []int64{1}, []int64{3}),
				makeInt64Initializer("axes", []int64{1}, []int64{3}),
				makeInt64Initializer("steps_alt", []int64{1}, []int64{2}),
				makeFloatInitializer("bias", []int64{1}, []float32{0.5}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("pre_relu"), OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"h"}},
				{
					Name:   proto.String("branch"),
					OpType: proto.String("If"),
					Input:  []string{"cond"},
					Output: []string{"sliced"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenGraph},
						{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseGraph},
					},
				},
				{Name: proto.String("post_add"), OpType: proto.String("Add"), Input: []string{"sliced", "bias"}, Output: []string{"y"}},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	gpuSess := modelSession(t, loadedModel(t, data, Options{Execution: ExecutionOptions{Device: DeviceMetal}}))
	xTensor := floatTensor(t, []int64{1, 1, 2, 3}, deterministicFloats(6, 9961))

	for _, condVal := range []bool{true, false} {
		condTensor, err := NewBool([]int64{1}, []bool{condVal})
		if err != nil {
			t.Fatal(err)
		}

		inputs := map[string]*Tensor{"cond": condTensor, "x": xTensor}
		cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		stats, err := gpuSess.GPUStats()
		if err != nil || stats.DeviceOps != 3 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected If+Slice stats (cond=%v): %+v err=%v", condVal, stats, err)
		}

		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 1e-5, 1e-5)
	}
}

func TestMetalFP16ExtremeAttentionMaskNoNaN(t *testing.T) {
	requireMetal(t)

	// Reproduces Whisper decoder_with_past mask: ConstantOfShape(-FLT_MAX) * Cast(bool->f32).
	// Previously overflowed to -Inf in FP16 so (-Inf)*0.0 produced NaN logits.
	makeDyn4DFloat := func(name string) *onnxpb.ValueInfoProto {
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
						Shape: &onnxpb.TensorShapeProto{
							Dim: []*onnxpb.TensorShapeProto_Dimension{
								{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}},
								{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 4}},
							},
						},
					},
				},
			},
		}
	}
	makeFixedBool := func(name string, dims []int64) *onnxpb.ValueInfoProto {
		shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}

		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(onnxpb.TensorProto_BOOL)),
						Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
					},
				},
			},
		}
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(14)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("fp16_extreme_mask_no_nan"),
			Input: []*onnxpb.ValueInfoProto{
				makeDyn4DFloat("scores"),
				makeFixedBool("mask_cond", []int64{1, 1, 1, 4}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeDyn4DFloat("out"),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("shape"), OpType: proto.String("Shape"), Input: []string{"mask_cond"}, Output: []string{"mask_shape"}},
				{
					Name:   proto.String("cos"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"mask_shape"},
					Output: []string{"neg_max"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("fill", []int64{1}, []float32{-math.MaxFloat32})},
					},
				},
				{
					Name:      proto.String("cast_bool"),
					OpType:    proto.String("Cast"),
					Input:     []string{"mask_cond"},
					Output:    []string{"mask_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
				{Name: proto.String("mul_mask"), OpType: proto.String("Mul"), Input: []string{"neg_max", "mask_f32"}, Output: []string{"add_mask"}},
				{Name: proto.String("add_scores"), OpType: proto.String("Add"), Input: []string{"scores", "add_mask"}, Output: []string{"masked"}},
				{
					Name:      proto.String("sm"),
					OpType:    proto.String("Softmax"),
					Input:     []string{"masked"},
					Output:    []string{"out"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
				},
			},
		},
	}

	data := modelBytes(t, wire)
	cpuSess := modelSession(t, loadedModel(t, data, Options{}))
	gpuSess := modelSession(t, loadedModel(t, data, Options{
		Execution: ExecutionOptions{
			Device:              DeviceMetal,
			WeightPrecision:     WeightFloat16,
			ActivationPrecision: ActivationFloat16,
		},
	}))

	condTensor, err := NewBool([]int64{1, 1, 1, 4}, []bool{false, false, true, true})
	if err != nil {
		t.Fatal(err)
	}

	inputs := map[string]*Tensor{
		"scores":    floatTensor(t, []int64{1, 2, 1, 4}, []float32{0.5, 1.2, -0.3, 0.8, -0.2, 0.4, 1.5, -0.7}),
		"mask_cond": condTensor,
	}

	cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuOut, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	vals, err := gpuOut[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	for i, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("output[%d] is %v (want finite)", i, v)
		}
	}

	stats, err := gpuSess.GPUStats()
	if err != nil || stats.ScopeSubmits != 1 {
		t.Fatalf("unexpected FP16 mask stats: %+v err=%v", stats, err)
	}

	compareOutputsAgainstCPU(t, cpuOut, gpuOut, 5e-3, 5e-3)
}
