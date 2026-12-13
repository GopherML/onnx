package onnx

import "github.com/GopherML/neuralnetwork/tensor"

const (
	shapeVectorCacheMaxLen     = 8
	shapeVectorCacheMaxEntries = 128
)

type shapeVectorKey struct {
	length uint8
	values [shapeVectorCacheMaxLen]int64
}

// shapeVectorCache caches immutable 1D Int64 shape tensors within a Session so
// repeated Shape evaluations on identical dimensions avoid per-run allocations.
type shapeVectorCache struct {
	entries map[shapeVectorKey]*tensor.Tensor
}

func (c *shapeVectorCache) getOrCreate(values []int64) (out *tensor.Tensor, cached bool, err error) {
	if c == nil || len(values) > shapeVectorCacheMaxLen {
		out, err = tensor.FromInt64([]int64{int64(len(values))}, values)
		return out, false, err
	}

	var key shapeVectorKey
	key.length = uint8(len(values))
	copy(key.values[:], values)

	if c.entries != nil {
		if existing, ok := c.entries[key]; ok {
			return existing, true, nil
		}
	}

	if out, err = tensor.FromInt64([]int64{int64(len(values))}, values); err != nil {
		return nil, false, err
	}

	if len(c.entries) < shapeVectorCacheMaxEntries {
		if c.entries == nil {
			c.entries = make(map[shapeVectorKey]*tensor.Tensor, 16)
		}

		c.entries[key] = out
		return out, true, nil
	}

	return out, false, nil
}
