package onnx

import (
	"errors"
	"slices"

	"github.com/GopherML/neuralnetwork/gpu"
)

func newMetalCache(device *gpu.Device) (out *metalCache) {
	var c metalCache
	c.device = device
	c.free = make(map[metalCacheKey][]*gpu.Tensor)
	c.all = make(map[*gpu.Tensor]metalCacheKey)
	c.shapes = make(map[*gpu.Tensor][]int64)
	c.used = make(map[*gpu.Tensor]bool)
	return &c
}

type metalCacheKey struct {
	dtype gpu.DType
	elems int64
}

// metalCache retains session-private Metal activation buffers pooled by
// (DType, element count) across runs and reused within a run via lifetime
// retirement. Exact-shape matches are preferred; same-element-count buffers
// of the same dtype may be reshaped via zero-copy Tensor.View.
type metalCache struct {
	device *gpu.Device
	free   map[metalCacheKey][]*gpu.Tensor
	all    map[*gpu.Tensor]metalCacheKey
	shapes map[*gpu.Tensor][]int64
	used   map[*gpu.Tensor]bool
	bytes  uint64
}

func (c *metalCache) rootShape(buf *gpu.Tensor) []int64 {
	if c == nil || buf == nil {
		return nil
	}

	if s, ok := c.shapes[buf]; ok {
		return s
	}

	return buf.Shape()
}

func (c *metalCache) beginRun() {
	if c == nil {
		return
	}

	clear(c.used)
}

func (c *metalCache) acquire(shape []int64) (out *gpu.Tensor, err error) {
	return c.acquireDType(gpu.Float32, shape)
}

func (c *metalCache) acquireDType(dtype gpu.DType, shape []int64) (out *gpu.Tensor, err error) {
	return c.acquireFiltered(dtype, shape, nil)
}

func (c *metalCache) acquireForUpload(shape []int64, skip map[*gpu.Tensor]bool) (out *gpu.Tensor, err error) {
	return c.acquireFiltered(gpu.Float32, shape, skip)
}

func (c *metalCache) acquireDTypeForUpload(dtype gpu.DType, shape []int64, skip map[*gpu.Tensor]bool) (out *gpu.Tensor, err error) {
	return c.acquireFiltered(dtype, shape, skip)
}

func (c *metalCache) acquireFiltered(dtype gpu.DType, shape []int64, skip map[*gpu.Tensor]bool) (out *gpu.Tensor, err error) {
	key := metalCacheKey{
		dtype: dtype,
		elems: metalShapeElements(shape),
	}

	if list := c.free[key]; len(list) > 0 {
		match := -1
		for i := len(list) - 1; i >= 0; i-- {
			candidate := list[i]
			if skip != nil && skip[candidate] {
				continue
			}

			if slices.Equal(c.rootShape(candidate), shape) {
				match = i
				break
			}

			if match < 0 {
				match = i
			}
		}

		if match >= 0 {
			out = list[match]
			last := len(list) - 1
			list[match] = list[last]
			list[last] = nil
			c.free[key] = list[:last]
			c.used[out] = true
			return out, nil
		}
	}

	if dtype == gpu.Float32 {
		out, err = c.device.NewFloat32(shape)
	} else {
		out, err = c.device.NewTensorWithDType(shape, dtype)
	}

	if err != nil {
		return nil, err
	}

	c.all[out] = key
	c.shapes[out] = slices.Clone(shape)
	c.used[out] = true
	c.bytes += out.Bytes()
	return out, nil
}

func (c *metalCache) release(buf *gpu.Tensor) {
	if c == nil || buf == nil {
		return
	}

	key, ok := c.all[buf]
	if !ok {
		return
	}

	c.free[key] = append(c.free[key], buf)
}

func (c *metalCache) trimUnused() (err error) {
	if c == nil || len(c.used) == len(c.all) {
		return nil
	}

	for key, list := range c.free {
		kept := list[:0]
		for _, buf := range list {
			if c.used[buf] {
				kept = append(kept, buf)
				continue
			}

			c.bytes -= buf.Bytes()
			delete(c.all, buf)
			delete(c.shapes, buf)
			err = errors.Join(err, buf.Close())
		}

		if len(kept) == 0 {
			delete(c.free, key)
		} else {
			clear(list[len(kept):])
			c.free[key] = kept
		}
	}

	return err
}

func (c *metalCache) stats() (buffers int, bytes uint64) {
	if c == nil {
		return 0, 0
	}

	return len(c.all), c.bytes
}

func (c *metalCache) close() (err error) {
	if c == nil {
		return nil
	}

	for buf := range c.all {
		if buf != nil {
			err = errors.Join(err, buf.Close())
		}

		delete(c.all, buf)
		delete(c.shapes, buf)
	}

	clear(c.free)
	clear(c.used)
	c.bytes = 0
	return err
}

func metalShapeElements(shape []int64) (total int64) {
	total = 1
	for _, dim := range shape {
		total *= dim
	}

	return total
}
