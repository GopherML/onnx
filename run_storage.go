package onnx

import (
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
)

func newRunStorage(lifetimes *valueLifetimes, budget *runBudget) (out runStorage) {
	var s runStorage
	s.reset(lifetimes, budget)
	return s
}

func (s *runStorage) reset(lifetimes *valueLifetimes, budget *runBudget) {
	s.lifetimes = lifetimes
	s.budget = budget
	if len(s.values) == len(lifetimes.owners) {
		clear(s.values)
	} else {
		s.values = make([]*tensor.Tensor, len(lifetimes.owners))
	}
	if len(s.ext) > 0 {
		clear(s.ext)
	}
	if len(s.borrowedF32) > 0 {
		clear(s.borrowedF32)
	}
	if len(s.shared) > 0 {
		clear(s.shared)
	}
	s.free = nil
	s.reuses = 0
	s.destinations = nil
	s.slot = 0
	s.fresh = false
}

// runStorage keeps one disjoint private destination for reuse within a call.
// The candidate keeps its invocation charge until borrowed or dropped. Optional
// Session retention has a separate residency charge that retirement never releases.
type runStorage struct {
	lifetimes    *valueLifetimes
	budget       *runBudget
	values       []*tensor.Tensor
	ext          []extValue
	borrowedF32  []*borrowedFloat32
	shared       []bool
	free         *tensor.Tensor
	reuses       int
	destinations *destinationStorage
	slot         int
	fresh        bool
}

func (s *runStorage) markShared(index int) {
	if s.shared == nil {
		s.shared = make([]bool, len(s.values))
	}

	s.shared[index] = true
}

func (s *runStorage) setExt(index int, value extValue) {
	if s.ext == nil {
		s.ext = make([]extValue, len(s.values))
	}

	s.ext[index] = value
}

func (s *runStorage) setBorrowedF32(index int, value *borrowedFloat32) {
	if s.borrowedF32 == nil {
		s.borrowedF32 = make([]*borrowedFloat32, len(s.values))
	}

	s.borrowedF32[index] = value
}

func (s *runStorage) destination(dataType DataType, shape []int64, bytes, workspace int64) (out *tensor.Tensor, err error) {
	candidate := s.free
	if candidate != nil {
		s.free = nil
		if candidate.DataType() == dataType && slices.Equal(candidate.Shape(), shape) {
			if err = s.reserve(0, workspace); err != nil {
				s.budget.release(candidate.ByteSize())
				return nil, err
			}

			s.reuses++
			return candidate, nil
		}

		s.budget.release(candidate.ByteSize())
	}

	if err = s.reserve(bytes, workspace); err != nil {
		return nil, err
	}

	if out = s.destinations.get(s.slot, dataType, shape); out != nil {
		return out, nil
	}

	s.fresh = true
	return nil, nil
}

func (s *runStorage) reserve(bytes, workspace int64) (err error) {
	if err = s.budget.reserve(bytes, workspace); err == nil {
		return nil
	}

	// A free buffer must not cause a false destination or scratch limit failure.
	s.trim()
	return s.budget.reserve(bytes, workspace)
}

func (s *runStorage) after(position int) {
	for _, owner := range s.lifetimes.retire[position] {
		s.trim()
		retired := s.values[owner]
		isShared := s.shared != nil && s.shared[owner]
		if !isShared {
			s.free = retired
		} else if retired != nil {
			s.budget.release(retired.ByteSize())
		}
		var retiredExt extValue
		if s.ext != nil {
			retiredExt = s.ext[owner]
		}
		var retiredBorrowed *borrowedFloat32
		if s.borrowedF32 != nil {
			retiredBorrowed = s.borrowedF32[owner]
		}

		for _, index := range s.lifetimes.members[owner] {
			s.values[index] = nil
			if s.ext != nil {
				s.ext[index] = extValue{}
			}
			if s.borrowedF32 != nil {
				s.borrowedF32[index] = nil
			}
			if s.shared != nil {
				s.shared[index] = false
			}
		}

		if !retiredExt.isZero() && retired == nil {
			s.budget.release(retiredExt.byteSize())
			if !isShared {
				retiredExt.recycle()
			}
		} else if retiredBorrowed != nil && retired == nil {
			s.budget.release(retiredBorrowed.byteSize())
		}
	}
}

func (s *runStorage) trim() {
	if s.free == nil {
		return
	}

	s.budget.release(s.free.ByteSize())
	s.free = nil
}

func (s *runStorage) recycleExt() {
	if s.ext == nil {
		return
	}

	for index := range s.ext {
		if !s.ext[index].isZero() && (s.shared == nil || !s.shared[index]) {
			s.ext[index].recycle()
		}

		s.ext[index] = extValue{}
	}
}
