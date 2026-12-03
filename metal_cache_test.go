package onnx

import (
	"slices"
	"testing"

	"github.com/itsmontoya/neuralnetwork/gpu"
)

func Test_metalCache_PoolReuseAndTrim(t *testing.T) {
	requireMetal(t)

	var (
		device *gpu.Device
		err    error
	)

	if device, err = gpu.OpenDefault(); err != nil {
		t.Fatalf("open Metal device: %v", err)
	}

	defer func() {
		if closeErr := device.Close(); closeErr != nil {
			t.Errorf("close Metal device: %v", closeErr)
		}
	}()

	cache := newMetalCache(device)
	defer func() {
		if closeErr := cache.close(); closeErr != nil {
			t.Errorf("close metalCache: %v", closeErr)
		}
	}()

	cache.beginRun()

	var (
		bufA *gpu.Tensor
		bufB *gpu.Tensor
	)

	if bufA, err = cache.acquire([]int64{2, 4}); err != nil {
		t.Fatalf("acquire bufA: %v", err)
	}

	if bufB, err = cache.acquire([]int64{4, 2}); err != nil {
		t.Fatalf("acquire bufB: %v", err)
	}

	if bufA == bufB {
		t.Fatal("expected distinct buffers for concurrent acquisitions")
	}

	cache.release(bufA)
	cache.release(bufB)

	// Exact shape match must be preferred over another shape with the same element count.
	var exact *gpu.Tensor
	if exact, err = cache.acquire([]int64{2, 4}); err != nil {
		t.Fatalf("acquire exact shape: %v", err)
	}

	if exact != bufA {
		t.Fatalf("expected exact-shape buffer %p, got %p", bufA, exact)
	}

	// Same-element-count fallback should reuse bufB ([4, 2]) for [1, 8].
	var reshaped *gpu.Tensor
	if reshaped, err = cache.acquire([]int64{1, 8}); err != nil {
		t.Fatalf("acquire same-element-count shape: %v", err)
	}

	if reshaped != bufB {
		t.Fatalf("expected same-element-count buffer %p, got %p", bufB, reshaped)
	}

	cache.release(exact)
	cache.release(reshaped)

	// acquireForUpload must skip buffers leased by an open scope.
	skip := map[*gpu.Tensor]bool{bufA: true, bufB: true}
	var uploaded *gpu.Tensor
	if uploaded, err = cache.acquireForUpload([]int64{2, 4}, skip); err != nil {
		t.Fatalf("acquireForUpload with skipped leased buffers: %v", err)
	}

	if uploaded == bufA || uploaded == bufB {
		t.Fatalf("acquireForUpload returned leased buffer %p", uploaded)
	}

	if !slices.Equal(uploaded.Shape(), []int64{2, 4}) {
		t.Fatalf("unexpected uploaded shape %v", uploaded.Shape())
	}

	cache.release(uploaded)
	bufs, bytes := cache.stats()
	if bufs != 3 || bytes != 3*8*4 {
		t.Fatalf("expected 3 buffers / 96 bytes before trim, got %d / %d", bufs, bytes)
	}

	// Next run uses only a new shape; trimUnused must close all 3 stale buffers.
	cache.beginRun()

	var nextBuf *gpu.Tensor
	if nextBuf, err = cache.acquire([]int64{3, 5}); err != nil {
		t.Fatalf("acquire next shape: %v", err)
	}

	cache.release(nextBuf)
	if err = cache.trimUnused(); err != nil {
		t.Fatalf("trimUnused: %v", err)
	}

	bufs, bytes = cache.stats()
	if bufs != 1 || bytes != 15*4 {
		t.Fatalf("expected 1 buffer / 60 bytes after trim, got %d / %d", bufs, bytes)
	}

	// Close resets cache cleanly and leaves it usable for subsequent acquisitions.
	if err = cache.close(); err != nil {
		t.Fatalf("close cache: %v", err)
	}

	bufs, bytes = cache.stats()
	if bufs != 0 || bytes != 0 {
		t.Fatalf("expected 0 buffers / 0 bytes after close, got %d / %d", bufs, bytes)
	}

	cache.beginRun()

	var afterReset *gpu.Tensor
	if afterReset, err = cache.acquire([]int64{2, 2}); err != nil {
		t.Fatalf("acquire after close reset: %v", err)
	}

	cache.release(afterReset)
	bufs, bytes = cache.stats()
	if bufs != 1 || bytes != 4*4 {
		t.Fatalf("expected 1 buffer / 16 bytes after reuse, got %d / %d", bufs, bytes)
	}
}

func Test_metalCache_MultiDTypePooling(t *testing.T) {
	requireMetal(t)

	var (
		device *gpu.Device
		err    error
	)

	if device, err = gpu.OpenDefault(); err != nil {
		t.Fatalf("open Metal device: %v", err)
	}

	defer func() {
		if closeErr := device.Close(); closeErr != nil {
			t.Errorf("close Metal device: %v", closeErr)
		}
	}()

	cache := newMetalCache(device)
	defer func() {
		if closeErr := cache.close(); closeErr != nil {
			t.Errorf("close metalCache: %v", closeErr)
		}
	}()

	cache.beginRun()

	var (
		f32Buf *gpu.Tensor
		f16Buf *gpu.Tensor
	)

	if f32Buf, err = cache.acquire([]int64{2, 8}); err != nil {
		t.Fatalf("acquire f32Buf: %v", err)
	}

	if f32Buf.DType() != gpu.Float32 || f32Buf.Bytes() != 64 {
		t.Fatalf("unexpected f32Buf dtype/bytes: %s / %d", f32Buf.DType(), f32Buf.Bytes())
	}

	cache.release(f32Buf)

	// Same element count in Float16 must not reuse the Float32 buffer.
	if f16Buf, err = cache.acquireDType(gpu.Float16, []int64{2, 8}); err != nil {
		t.Fatalf("acquire f16Buf: %v", err)
	}

	if f16Buf == f32Buf {
		t.Fatal("Float16 acquisition reused Float32 buffer")
	}

	if f16Buf.DType() != gpu.Float16 || f16Buf.Bytes() != 32 {
		t.Fatalf("unexpected f16Buf dtype/bytes: %s / %d", f16Buf.DType(), f16Buf.Bytes())
	}

	cache.release(f16Buf)

	// Re-acquiring Float16 with reshaped same element count reuses f16Buf.
	var f16Reused *gpu.Tensor
	if f16Reused, err = cache.acquireDType(gpu.Float16, []int64{4, 4}); err != nil {
		t.Fatalf("re-acquire f16Buf: %v", err)
	}

	if f16Reused != f16Buf {
		t.Fatalf("expected Float16 pool reuse %p, got %p", f16Buf, f16Reused)
	}

	cache.release(f16Reused)

	bufs, bytes := cache.stats()
	if bufs != 2 || bytes != 96 {
		t.Fatalf("expected 2 buffers / 96 bytes, got %d / %d", bufs, bytes)
	}

	// Next run uses only Float16; trimUnused must drop the Float32 buffer cleanly.
	cache.beginRun()
	if f16Reused, err = cache.acquireDType(gpu.Float16, []int64{2, 8}); err != nil {
		t.Fatalf("acquire f16Buf next run: %v", err)
	}

	cache.release(f16Reused)
	if err = cache.trimUnused(); err != nil {
		t.Fatalf("trimUnused: %v", err)
	}

	bufs, bytes = cache.stats()
	if bufs != 1 || bytes != 32 {
		t.Fatalf("expected 1 buffer / 32 bytes after trim, got %d / %d", bufs, bytes)
	}

	if err = cache.close(); err != nil {
		t.Fatalf("close cache: %v", err)
	}

	bufs, bytes = cache.stats()
	if bufs != 0 || bytes != 0 {
		t.Fatalf("expected 0 buffers / 0 bytes after close, got %d / %d", bufs, bytes)
	}
}
