//go:build cgo && vulkan && !purego && (linux || darwin)

package onnx

import (
	"archive/zip"
	"context"
	"errors"
	"math"
	"os"
	"sort"
	"sync"
	"testing"
	"time"
)

func TestVulkanPlanDETRBenchmarkParity(t *testing.T) {
	modelPath := ".benchmarks/gauntlet6/rf-detr-medium.onnx"
	goldenPath := ".benchmarks/gauntlet6/rf-detr-medium_golden.npz"
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("benchmark model not present: %v", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden npz not present: %v", err)
	}

	zr, err := zip.OpenReader(goldenPath)
	if err != nil {
		t.Fatalf("open golden npz: %v", err)
	}
	defer closeForTest(t, zr)

	inData := readNpyFloat32FromZip(t, zr, "input_input.npy")
	inTensor, err := NewFloat32([]int64{1, 3, 576, 576}, inData)
	if err != nil {
		t.Fatalf("input tensor: %v", err)
	}
	inputs := map[string]*Tensor{"input": inTensor}
	ctx := context.Background()

	runMode := func(name string, wp WeightPrecision, ap ActivationPrecision) (map[string][]float32, SessionGPUStats, time.Duration, int, int, int) {
		opts := Options{}.WithLargeModelLimits()
		opts.Execution = ExecutionOptions{Device: DeviceVulkan, WeightPrecision: wp, ActivationPrecision: ap}
		m, err := LoadFile(ctx, modelPath, opts)
		if errors.Is(err, ErrUnavailable) {
			t.Skipf("Vulkan unavailable: %v", err)
		}
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		defer func() { _ = m.Close() }()

		totalSteps := len(m.plan.steps)
		fp32Steps := 0
		fp32Weights := 0
		if m.plan.metal != nil {
			fp32Steps = len(m.plan.metal.stepNeedsFloat32)
			fp32Weights = m.plan.metal.stats.WeightTensors - m.plan.metal.stats.ReducedPrecisionTensors
		}

		sess, err := m.NewSession()
		if err != nil {
			t.Fatalf("session %s: %v", name, err)
		}
		defer func() { _ = sess.Close() }()

		out, err := sess.Run(ctx, inputs, RunOptions{})
		if err != nil {
			t.Fatalf("warmup %s: %v", name, err)
		}
		stats, err := sess.GPUStats()
		if err != nil {
			t.Fatalf("stats %s: %v", name, err)
		}

		times := make([]time.Duration, 5)
		for i := range times {
			t0 := time.Now()
			out, err = sess.Run(ctx, inputs, RunOptions{})
			if err != nil {
				t.Fatalf("run %s: %v", name, err)
			}
			times[i] = time.Since(t0)
		}
		sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })

		res := make(map[string][]float32, len(out))
		for _, nt := range out {
			vals, err := nt.Tensor.Float32Values()
			if err != nil {
				t.Fatalf("vals %s %s: %v", name, nt.Name, err)
			}
			cp := make([]float32, len(vals))
			copy(cp, vals)
			res[nt.Name] = cp
		}
		return res, stats, times[len(times)/2], totalSteps, fp32Steps, fp32Weights
	}

	diffStats := func(a, b []float32) (maxAbs, meanAbs float64, nans int) {
		for i := range a {
			if math.IsNaN(float64(b[i])) || math.IsInf(float64(b[i]), 0) {
				nans++
				continue
			}
			d := math.Abs(float64(a[i] - b[i]))
			if d > maxAbs {
				maxAbs = d
			}
			meanAbs += d
		}
		meanAbs /= float64(len(a))
		return
	}

	top1BoxErr := func(refBoxes, refLogits, gotBoxes []float32) float64 {
		// pred_logits: [1, 300, 91], pred_boxes: [1, 300, 4]
		bestQ := 0
		bestScore := float32(-math.MaxFloat32)
		numClasses := len(refLogits) / 300
		for q := range 300 {
			for c := range numClasses {
				if v := refLogits[q*numClasses+c]; v > bestScore {
					bestScore = v
					bestQ = q
				}
			}
		}
		var maxErr float64
		for k := range 4 {
			d := math.Abs(float64(refBoxes[bestQ*4+k] - gotBoxes[bestQ*4+k]))
			if d > maxErr {
				maxErr = d
			}
		}
		return maxErr
	}

	refOut, refStats, refMed, totalSteps, _, _ := runMode("FP32", WeightFloat32, ActivationFloat32)
	if refStats.ScopeSubmits != 1 || refStats.HostFallbackOps != 0 {
		t.Fatalf("FP32 stats = %+v, want ScopeSubmits=1 HostFallbackOps=0", refStats)
	}
	t.Logf("Vulkan FP32:   med=%v ScopeSubmits=%d DeviceOps=%d totalSteps=%d", refMed, refStats.ScopeSubmits, refStats.DeviceOps, totalSteps)

	for _, tc := range []struct {
		name string
		wp   WeightPrecision
		ap   ActivationPrecision
	}{
		{"W16A32", WeightFloat16, ActivationFloat32},
		{"FP16", WeightFloat16, ActivationFloat16},
	} {
		gotOut, stats, med, total, fp32Steps, fp32Weights := runMode(tc.name, tc.wp, tc.ap)
		if stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
			t.Fatalf("%s stats = %+v, want ScopeSubmits=1 HostFallbackOps=0", tc.name, stats)
		}

		bMax, bMean, bNan := diffStats(refOut["pred_boxes"], gotOut["pred_boxes"])
		lMax, lMean, lNan := diffStats(refOut["pred_logits"], gotOut["pred_logits"])
		top1Err := top1BoxErr(refOut["pred_boxes"], refOut["pred_logits"], gotOut["pred_boxes"])
		if bNan != 0 || lNan != 0 {
			t.Fatalf("%s produced NaN/Inf: boxes=%d logits=%d", tc.name, bNan, lNan)
		}

		t.Logf("Vulkan %s vs FP32: med=%v ScopeSubmits=%d DeviceOps=%d fp32Steps=%d/%d fp32Weights=%d | top1_box_err=%.6f pred_boxes max=%.6f mean=%.6f nan=%d | pred_logits max=%.6f mean=%.6f nan=%d",
			tc.name, med, stats.ScopeSubmits, stats.DeviceOps, fp32Steps, total, fp32Weights, top1Err, bMax, bMean, bNan, lMax, lMean, lNan)
	}

	// Optional concurrent throughput sweep when GOPHERML_BENCH_WORKERS=1 is set.
	if os.Getenv("GOPHERML_BENCH_WORKERS") == "1" {
		for _, tc := range []struct {
			name string
			wp   WeightPrecision
			ap   ActivationPrecision
		}{
			{"FP32", WeightFloat32, ActivationFloat32},
			{"W16A32", WeightFloat16, ActivationFloat32},
			{"FP16", WeightFloat16, ActivationFloat16},
		} {
			opts := Options{}.WithLargeModelLimits()
			opts.Execution = ExecutionOptions{Device: DeviceVulkan, WeightPrecision: tc.wp, ActivationPrecision: tc.ap}
			m, err := LoadFile(ctx, modelPath, opts)
			if err != nil {
				t.Fatalf("load %s: %v", tc.name, err)
			}
			for _, workers := range []int{1, 4, 6} {
				sessions := make([]*Session, workers)
				for w := range workers {
					s, err := m.NewSession()
					if err != nil {
						t.Fatalf("session: %v", err)
					}
					if _, err := s.Run(ctx, inputs, RunOptions{}); err != nil {
						t.Fatalf("warmup: %v", err)
					}
					sessions[w] = s
				}
				itersPerWorker := 8
				if workers == 1 {
					itersPerWorker = 10
				}
				start := time.Now()
				var wg sync.WaitGroup
				errCh := make(chan error, workers)
				latencies := make([][]time.Duration, workers)
				for w := range workers {
					wg.Add(1)
					go func(idx int) {
						defer wg.Done()
						lats := make([]time.Duration, itersPerWorker)
						for i := range itersPerWorker {
							t0 := time.Now()
							if _, err := sessions[idx].Run(ctx, inputs, RunOptions{}); err != nil {
								errCh <- err
								return
							}
							lats[i] = time.Since(t0)
						}
						latencies[idx] = lats
					}(w)
				}
				wg.Wait()
				elapsed := time.Since(start)
				close(errCh)
				for err := range errCh {
					t.Fatalf("worker err: %v", err)
				}
				for _, s := range sessions {
					_ = s.Close()
				}
				all := make([]time.Duration, 0, workers*itersPerWorker)
				for _, l := range latencies {
					all = append(all, l...)
				}
				sort.Slice(all, func(i, j int) bool { return all[i] < all[j] })
				rps := float64(len(all)) / elapsed.Seconds()
				t.Logf("BENCH_THROUGHPUT mode=%s w=%d rps=%.2f p50=%v elapsed=%v", tc.name, workers, rps, all[len(all)/2], elapsed)
			}
			_ = m.Close()
		}
	}
}

func TestVulkanPlanYOLOv8nBenchmark(t *testing.T) {
	if os.Getenv("GOPHERML_BENCH_WORKERS") != "1" {
		t.Skip("set GOPHERML_BENCH_WORKERS=1 to run YOLOv8n Vulkan benchmark")
	}
	modelPath := ".benchmarks/gauntlet2/models/yolov8n.onnx"
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("yolov8n model not present: %v", err)
	}
	ctx := context.Background()
	inVals := make([]float32, 1*3*640*640)
	for i := range inVals {
		inVals[i] = float32(i%255) / 255.0
	}
	inT, err := NewFloat32([]int64{1, 3, 640, 640}, inVals)
	if err != nil {
		t.Fatalf("NewFloat32: %v", err)
	}
	inputs := map[string]*Tensor{"images": inT}

	for _, tc := range []struct {
		name string
		wp   WeightPrecision
		ap   ActivationPrecision
	}{
		{"FP32", WeightFloat32, ActivationFloat32},
		{"W16A32", WeightFloat16, ActivationFloat32},
		{"FP16", WeightFloat16, ActivationFloat16},
	} {
		opts := Options{}.WithLargeModelLimits()
		opts.Execution = ExecutionOptions{Device: DeviceVulkan, WeightPrecision: tc.wp, ActivationPrecision: tc.ap}
		m, err := LoadFile(ctx, modelPath, opts)
		if errors.Is(err, ErrUnavailable) {
			t.Skipf("Vulkan unavailable: %v", err)
		}
		if err != nil {
			t.Fatalf("load yolov8n %s: %v", tc.name, err)
		}
		sess, err := m.NewSession()
		if err != nil {
			_ = m.Close()
			t.Fatalf("session yolov8n %s: %v", tc.name, err)
		}
		for range 5 {
			if _, err := sess.Run(ctx, inputs, RunOptions{}); err != nil {
				_ = sess.Close()
				_ = m.Close()
				t.Fatalf("warmup yolov8n %s: %v", tc.name, err)
			}
		}
		stats, _ := sess.GPUStats()
		times := make([]time.Duration, 20)
		for i := range times {
			t0 := time.Now()
			if _, err := sess.Run(ctx, inputs, RunOptions{}); err != nil {
				_ = sess.Close()
				_ = m.Close()
				t.Fatalf("run yolov8n %s: %v", tc.name, err)
			}
			times[i] = time.Since(t0)
		}
		sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
		t.Logf("BENCH_YOLOV8N mode=%s w=1 p50=%v DeviceOps=%d ScopeSubmits=%d HostFallbackOps=%d",
			tc.name, times[len(times)/2], stats.DeviceOps, stats.ScopeSubmits, stats.HostFallbackOps)
		_ = sess.Close()
		_ = m.Close()
	}
}
