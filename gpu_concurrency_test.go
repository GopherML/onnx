package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
)

func TestMultiSessionConcurrentExecutionAndWeightSharing(t *testing.T) {
	raw := buildSyntheticAddMatMulReluModel(t)
	ctx := context.Background()

	const (
		numWorkers = 4
		numIters   = 8
	)

	// Build distinct inputs and CPU reference outputs per worker so any
	// cross-session buffer aliasing or corruption is immediately caught.
	inputs := make([]*Tensor, numWorkers)
	expected := make([][]float32, numWorkers)

	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatalf("load CPU reference model: %v", err)
	}
	defer func() {
		if err := cpuModel.Close(); err != nil {
			t.Errorf("close CPU reference model: %v", err)
		}
	}()
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatalf("CPU reference session: %v", err)
	}
	defer func() {
		if err := cpuSess.Close(); err != nil {
			t.Errorf("close CPU reference session: %v", err)
		}
	}()

	for w := 0; w < numWorkers; w++ {
		scale := float32(w + 1)
		in, err := NewFloat32([]int64{2, 2}, []float32{
			1.0 * scale, -0.5 * scale,
			-2.0 * scale, 1.5 * scale,
		})
		if err != nil {
			t.Fatalf("NewFloat32 worker %d: %v", w, err)
		}
		inputs[w] = in

		outs, err := cpuSess.Run(ctx, map[string]*Tensor{"x": in}, RunOptions{})
		if err != nil {
			t.Fatalf("CPU reference run worker %d: %v", w, err)
		}
		vals, err := outs[0].Tensor.Float32Values()
		if err != nil {
			t.Fatalf("CPU reference values worker %d: %v", w, err)
		}
		expected[w] = vals
	}

	configs := []struct {
		name string
		exec ExecutionOptions
		tol  float64
	}{
		{name: "cpu_fp32", exec: ExecutionOptions{Device: DeviceCPU}, tol: 1e-6},
		{name: "gpu_fp32", exec: ExecutionOptions{Device: DeviceGPU}, tol: 1e-4},
		{name: "gpu_fp16", exec: ExecutionOptions{Device: DeviceGPU, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16}, tol: 2e-2},
		{name: "vulkan_fp32", exec: ExecutionOptions{Device: DeviceVulkan}, tol: 1e-4},
		{name: "vulkan_fp16", exec: ExecutionOptions{Device: DeviceVulkan, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16}, tol: 2e-2},
	}

	for _, cfg := range configs {
		t.Run(cfg.name, func(t *testing.T) {
			model, err := LoadBytes(ctx, raw, Options{Execution: cfg.exec})
			if errors.Is(err, ErrUnavailable) {
				t.Skipf("%s unavailable: %v", cfg.name, err)
			}
			if err != nil {
				t.Fatalf("LoadBytes(%s): %v", cfg.name, err)
			}

			isGPU := cfg.exec.Device.isGPU()
			modelStats := model.GPUStats()
			desc := model.DeviceDescription()
			if isGPU {
				if !modelStats.Active || modelStats.WeightBytes == 0 || modelStats.WeightTensors == 0 {
					t.Fatalf("unexpected GPUStats: %+v", modelStats)
				}
				if desc == "" {
					t.Fatalf("expected non-empty DeviceDescription() for active GPU model")
				}
				t.Logf("%s device=%q driver=%q weight_tensors=%d weight_bytes=%d",
					cfg.name, desc, modelStats.DriverInfo, modelStats.WeightTensors, modelStats.WeightBytes)
			}

			sessions := make([]*Session, numWorkers)
			for w := 0; w < numWorkers; w++ {
				sess, err := model.NewSession()
				if err != nil {
					t.Fatalf("NewSession(%d): %v", w, err)
				}
				sessions[w] = sess
			}

			// Verify all sessions share the exact same immutable plan and GPU weight tensors
			// while maintaining independent private activation caches.
			for w := 1; w < numWorkers; w++ {
				if sessions[w].plan != sessions[0].plan {
					t.Fatalf("session %d has distinct executionPlan pointer", w)
				}
				if isGPU {
					if sessions[w].plan.metal != sessions[0].plan.metal {
						t.Fatalf("session %d has distinct metalPlan pointer", w)
					}
					if sessions[w].metalCache == sessions[0].metalCache {
						t.Fatalf("session %d aliases session 0 metalCache", w)
					}
				}
			}

			var (
				wg    sync.WaitGroup
				errCh = make(chan error, numWorkers)
			)

			for w := 0; w < numWorkers; w++ {
				wg.Add(1)
				go func(worker int, sess *Session) {
					defer wg.Done()
					for iter := 0; iter < numIters; iter++ {
						outs, runErr := sess.Run(ctx, map[string]*Tensor{"x": inputs[worker]}, RunOptions{})
						if runErr != nil {
							errCh <- fmt.Errorf("worker %d iter %d Run: %w", worker, iter, runErr)
							return
						}
						got, valErr := outs[0].Tensor.Float32Values()
						if valErr != nil {
							errCh <- fmt.Errorf("worker %d iter %d values: %w", worker, iter, valErr)
							return
						}
						want := expected[worker]
						if len(got) != len(want) {
							errCh <- fmt.Errorf("worker %d iter %d len=%d want=%d", worker, iter, len(got), len(want))
							return
						}
						for i := range want {
							if diff := math.Abs(float64(got[i] - want[i])); diff > cfg.tol {
								errCh <- fmt.Errorf("worker %d iter %d idx=%d got=%g want=%g diff=%g", worker, iter, i, got[i], want[i], diff)
								return
							}
						}
						if isGPU {
							st, stErr := sess.GPUStats()
							if stErr != nil {
								errCh <- fmt.Errorf("worker %d iter %d GPUStats: %w", worker, iter, stErr)
								return
							}
							if !st.Active || st.ScopeSubmits != 1 || st.HostFallbackOps != 0 {
								errCh <- fmt.Errorf("worker %d iter %d stats=%+v, want Active=true ScopeSubmits=1 HostFallbackOps=0", worker, iter, st)
								return
							}
						}
					}
				}(w, sessions[w])
			}

			wg.Wait()
			close(errCh)
			for runErr := range errCh {
				t.Fatal(runErr)
			}

			for w, sess := range sessions {
				if err := sess.Close(); err != nil {
					t.Fatalf("close session %d: %v", w, err)
				}
			}
			if err := model.Close(); err != nil {
				t.Fatalf("close model (possible leaked GPU child): %v", err)
			}
			if isGPU && model.DeviceDescription() != desc {
				t.Fatalf("DeviceDescription() after Close = %q, want %q", model.DeviceDescription(), desc)
			}
		})
	}
}

func TestGPUSessionLifecycleCreateRunCloseNoLeak(t *testing.T) {
	raw := buildSyntheticAddMatMulReluModel(t)
	ctx := context.Background()
	x, err := NewFloat32([]int64{2, 2}, []float32{1, 2, -3, 4})
	if err != nil {
		t.Fatalf("NewFloat32: %v", err)
	}

	for _, dev := range []Device{DeviceCPU, DeviceGPU, DeviceVulkan} {
		t.Run(dev.String(), func(t *testing.T) {
			model, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: dev}})
			if errors.Is(err, ErrUnavailable) {
				t.Skipf("%s unavailable: %v", dev, err)
			}
			if err != nil {
				t.Fatalf("LoadBytes(%s): %v", dev, err)
			}

			var firstActivationBytes uint64
			for cycle := 0; cycle < 20; cycle++ {
				sess, err := model.NewSession()
				if err != nil {
					t.Fatalf("cycle %d NewSession: %v", cycle, err)
				}
				if _, err := sess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{}); err != nil {
					_ = sess.Close()
					t.Fatalf("cycle %d Run: %v", cycle, err)
				}
				if dev.isGPU() {
					st, err := sess.GPUStats()
					if err != nil {
						_ = sess.Close()
						t.Fatalf("cycle %d GPUStats: %v", cycle, err)
					}
					if !st.Active || st.ScopeSubmits != 1 {
						_ = sess.Close()
						t.Fatalf("cycle %d stats=%+v", cycle, st)
					}
					if cycle == 0 {
						firstActivationBytes = st.ActivationBytes
					} else if st.ActivationBytes != firstActivationBytes {
						_ = sess.Close()
						t.Fatalf("cycle %d ActivationBytes=%d, want steady %d", cycle, st.ActivationBytes, firstActivationBytes)
					}
				}
				if err := sess.Close(); err != nil {
					t.Fatalf("cycle %d Close: %v", cycle, err)
				}
			}

			// Concurrent create/run/close cycles on the same model.
			var (
				wg    sync.WaitGroup
				errCh = make(chan error, 4)
			)
			for w := 0; w < 4; w++ {
				wg.Add(1)
				go func(worker int) {
					defer wg.Done()
					for cycle := 0; cycle < 5; cycle++ {
						sess, sErr := model.NewSession()
						if sErr != nil {
							errCh <- fmt.Errorf("worker %d cycle %d NewSession: %w", worker, cycle, sErr)
							return
						}
						if _, rErr := sess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{}); rErr != nil {
							_ = sess.Close()
							errCh <- fmt.Errorf("worker %d cycle %d Run: %w", worker, cycle, rErr)
							return
						}
						if cErr := sess.Close(); cErr != nil {
							errCh <- fmt.Errorf("worker %d cycle %d Close: %w", worker, cycle, cErr)
							return
						}
					}
				}(w)
			}
			wg.Wait()
			close(errCh)
			for cycleErr := range errCh {
				t.Fatal(cycleErr)
			}

			if err := model.Close(); err != nil {
				t.Fatalf("model.Close() err = %v (leaked GPU resources?)", err)
			}
		})
	}
}
