package onnx

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func Test_cpuWorkerPool_Dispatch(t *testing.T) {
	pool := newCPUWorkerPool()
	defer pool.close()

	for _, workers := range []int{0, 1, 2, 3, 4, 8, 16} {
		counts := make([]atomic.Int32, workers)
		pool.dispatch(workers, func(id int) {
			counts[id].Add(1)
		})

		for id := 0; id < workers; id++ {
			if got := counts[id].Load(); got != 1 {
				t.Fatalf("workers=%d id=%d: got count %d, want 1", workers, id, got)
			}
		}
	}
}

func Test_cpuWorkerPool_NestedFallback(t *testing.T) {
	pool := newCPUWorkerPool()
	defer pool.close()

	const (
		outerWorkers = 4
		innerWorkers = 4
	)

	var total atomic.Int64
	pool.dispatch(outerWorkers, func(outerID int) {
		var innerSum atomic.Int64
		pool.dispatch(innerWorkers, func(innerID int) {
			innerSum.Add(int64(outerID*10 + innerID + 1))
		})

		total.Add(innerSum.Load())
	})

	var want int64
	for o := 0; o < outerWorkers; o++ {
		for i := 0; i < innerWorkers; i++ {
			want += int64(o*10 + i + 1)
		}
	}

	if got := total.Load(); got != want {
		t.Fatalf("nested dispatch total = %d, want %d", got, want)
	}
}

func Test_cpuWorkerPool_ConcurrentCallers(t *testing.T) {
	pool := newCPUWorkerPool()
	defer pool.close()

	const (
		callers = 16
		rounds  = 25
	)

	var wg sync.WaitGroup
	for c := 0; c < callers; c++ {
		wg.Add(1)
		go func(caller int) {
			defer wg.Done()
			for r := 0; r < rounds; r++ {
				workers := (caller+r)%8 + 1
				var sum atomic.Int64
				pool.dispatch(workers, func(id int) {
					sum.Add(int64(id + 1))
				})

				want := int64(workers * (workers + 1) / 2)
				if got := sum.Load(); got != want {
					t.Errorf("caller=%d round=%d workers=%d: got %d, want %d", caller, r, workers, got, want)
				}
			}
		}(c)
	}

	wg.Wait()
}

func Test_cpuWorkerPool_ParkWakeAndClose(t *testing.T) {
	pool := newCPUWorkerPool()

	var sum atomic.Int64
	pool.dispatch(4, func(id int) {
		sum.Add(int64(id + 1))
	})

	if got := sum.Load(); got != 10 {
		t.Fatalf("initial dispatch sum = %d, want 10", got)
	}

	// Let background workers finish spinning and park on their channels.
	time.Sleep(5 * time.Millisecond)

	sum.Store(0)
	pool.dispatch(4, func(id int) {
		sum.Add(int64(id + 1))
	})

	if got := sum.Load(); got != 10 {
		t.Fatalf("post-park dispatch sum = %d, want 10", got)
	}

	pool.close()
	// Calling close again is a no-op, and post-close dispatch executes inline.
	pool.close()

	sum.Store(0)
	pool.dispatch(4, func(id int) {
		sum.Add(int64(id + 1))
	})

	if got := sum.Load(); got != 10 {
		t.Fatalf("post-close inline dispatch sum = %d, want 10", got)
	}
}

func Test_runParallelRows_And_Steal(t *testing.T) {
	ctx := context.Background()

	t.Run("rows_all_covered", func(t *testing.T) {
		const total = 100
		seen := make([]atomic.Int32, total)
		err := runParallelRows(ctx, 8, total, func(start, end int) error {
			for i := start; i < end; i++ {
				seen[i].Add(1)
			}

			return nil
		})
		if err != nil {
			t.Fatalf("runParallelRows error: %v", err)
		}

		for i := range seen {
			if got := seen[i].Load(); got != 1 {
				t.Fatalf("index %d seen %d times, want 1", i, got)
			}
		}
	})

	t.Run("rows_error_and_cancel", func(t *testing.T) {
		wantErr := errors.New("boom")
		err := runParallelRows(ctx, 4, 16, func(start, _ int) error {
			if start == 0 {
				return wantErr
			}

			return nil
		})
		if !errors.Is(err, wantErr) {
			t.Fatalf("got err %v, want %v", err, wantErr)
		}

		canceled, cancel := context.WithCancel(ctx)
		cancel()
		err = runParallelRows(canceled, 4, 16, func(_, _ int) error {
			return nil
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("got err %v, want context.Canceled", err)
		}
	})

	t.Run("steal_all_covered_and_error", func(t *testing.T) {
		const total = 64
		seen := make([]atomic.Int32, total)
		err := runParallelSteal(ctx, 4, total, func(next *atomic.Int64) error {
			for {
				idx := int(next.Add(1) - 1)
				if idx >= total {
					return nil
				}

				seen[idx].Add(1)
			}
		})
		if err != nil {
			t.Fatalf("runParallelSteal error: %v", err)
		}

		for i := range seen {
			if got := seen[i].Load(); got != 1 {
				t.Fatalf("task %d seen %d times, want 1", i, got)
			}
		}

		wantErr := errors.New("steal boom")
		err = runParallelSteal(ctx, 4, 16, func(next *atomic.Int64) error {
			if next.Add(1) == 1 {
				return wantErr
			}

			return nil
		})
		if !errors.Is(err, wantErr) {
			t.Fatalf("got err %v, want %v", err, wantErr)
		}

		canceled, cancel := context.WithCancel(ctx)
		cancel()
		err = runParallelSteal(canceled, 4, 16, func(_ *atomic.Int64) error {
			return nil
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("got err %v, want context.Canceled", err)
		}
	})

	t.Run("single_proc_fallback", func(t *testing.T) {
		prev := runtime.GOMAXPROCS(1)
		defer runtime.GOMAXPROCS(prev)

		var got int
		err := runParallelRows(ctx, 4, 12, func(start, end int) error {
			got += end - start
			return nil
		})
		if err != nil || got != 12 {
			t.Fatalf("got=(%d, %v), want=(12, nil)", got, err)
		}
	})
}
