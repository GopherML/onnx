package onnx

import (
	"context"
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	cpuWorkerSpinIters = 512
	cpuCallerSpinIters = 512
)

var defaultCPUWorkerPool = newCPUWorkerPool()

// newCPUWorkerPool constructs a persistent CPU worker pool that spawns
// background goroutines lazily on first parallel dispatch.
func newCPUWorkerPool() (out *cpuWorkerPool) {
	var p cpuWorkerPool
	p.done = make(chan struct{}, 1)
	return &p
}

type cpuWorkerSlot struct {
	parked atomic.Bool
	wake   chan struct{}
	_      [48]byte // pad to avoid false sharing across worker slots
}

// cpuWorkerJob describes one parallel dispatch across worker IDs [0, workers).
// Worker 0 executes on the calling goroutine; workers [1, workers) execute on
// persistent background goroutines.
type cpuWorkerJob struct {
	gen       uint64
	workers   int
	remaining atomic.Int32
	fn        func(workerID int)
}

// cpuWorkerPool coordinates persistent background workers for CPU operator
// parallelism with sub-microsecond intra-inference dispatch and 0% idle CPU.
type cpuWorkerPool struct {
	active       atomic.Bool
	closed       atomic.Bool
	callerParked atomic.Bool
	job          atomic.Pointer[cpuWorkerJob]
	nextGen      uint64
	slots        []*cpuWorkerSlot
	done         chan struct{}
}

// dispatch invokes fn(w) exactly once for every w in [0, workers). If
// workers <= 1, GOMAXPROCS <= 1, the pool is closed, or another dispatch is
// already active (including nested calls), dispatch executes all worker IDs
// inline on the caller goroutine without deadlock.
func (p *cpuWorkerPool) dispatch(workers int, fn func(workerID int)) {
	if workers <= 0 {
		return
	}

	if workers == 1 {
		fn(0)
		return
	}

	maxProcs := runtime.GOMAXPROCS(0)
	if maxProcs <= 1 || p.closed.Load() || !p.active.CompareAndSwap(false, true) {
		for w := 0; w < workers; w++ {
			fn(w)
		}

		return
	}

	defer p.active.Store(false)

	activeWorkers := min(workers, maxProcs)
	bgNeeded := activeWorkers - 1
	if len(p.slots) < bgNeeded {
		p.spawnWorkers(bgNeeded)
	}

	runFn := fn
	if activeWorkers < workers {
		runFn = func(id int) {
			for w := id; w < workers; w += activeWorkers {
				fn(w)
			}
		}
	}

	p.nextGen++
	job := &cpuWorkerJob{
		gen:     p.nextGen,
		workers: activeWorkers,
		fn:      runFn,
	}
	job.remaining.Store(int32(bgNeeded))

	p.job.Store(job)
	for i := 0; i < bgNeeded; i++ {
		slot := p.slots[i]
		if slot.parked.Load() {
			select {
			case slot.wake <- struct{}{}:
			default:
			}
		}
	}

	runFn(0)

	p.waitDone(job)
	p.job.Store(nil)
}

func (p *cpuWorkerPool) waitDone(job *cpuWorkerJob) {
	for spin := 0; spin < cpuCallerSpinIters; spin++ {
		if job.remaining.Load() == 0 {
			return
		}
	}

	for job.remaining.Load() != 0 {
		p.callerParked.Store(true)
		if job.remaining.Load() == 0 {
			p.callerParked.Store(false)
			return
		}

		<-p.done
		p.callerParked.Store(false)
	}
}

func (p *cpuWorkerPool) spawnWorkers(target int) {
	for id := len(p.slots) + 1; id <= target; id++ {
		slot := &cpuWorkerSlot{
			wake: make(chan struct{}, 1),
		}
		p.slots = append(p.slots, slot)
		go p.workerLoop(id, slot)
	}
}

func (p *cpuWorkerPool) workerLoop(workerID int, slot *cpuWorkerSlot) {
	var lastGen uint64
	for {
		job := p.waitForJob(lastGen, slot)
		if job == nil {
			return
		}

		lastGen = job.gen
		if workerID >= job.workers {
			continue
		}

		job.fn(workerID)
		if job.remaining.Add(-1) == 0 && p.callerParked.Load() {
			select {
			case p.done <- struct{}{}:
			default:
			}
		}
	}
}

func (p *cpuWorkerPool) waitForJob(lastGen uint64, slot *cpuWorkerSlot) (out *cpuWorkerJob) {
	for {
		for spin := 0; spin < cpuWorkerSpinIters; spin++ {
			if job := p.job.Load(); job != nil && job.gen != lastGen {
				return job
			}
		}

		slot.parked.Store(true)
		if p.closed.Load() {
			slot.parked.Store(false)
			return nil
		}

		if job := p.job.Load(); job != nil && job.gen != lastGen {
			slot.parked.Store(false)
			return job
		}

		<-slot.wake
		slot.parked.Store(false)
	}
}

func (p *cpuWorkerPool) close() {
	if !p.closed.CompareAndSwap(false, true) {
		return
	}

	// Acquire active briefly or read slots safely only when idle; tests call
	// close after all dispatches complete.
	for _, slot := range p.slots {
		select {
		case slot.wake <- struct{}{}:
		default:
		}
	}
}

func runParallelRows(ctx context.Context, workers, total int, fn func(start, end int) error) (err error) {
	if workers <= 1 || total <= 1 {
		return fn(0, total)
	}

	workers = min(workers, min(total, runtime.GOMAXPROCS(0)))
	if workers <= 1 {
		return fn(0, total)
	}

	chunk := (total + workers - 1) / workers
	activeWorkers := (total + chunk - 1) / chunk
	if activeWorkers <= 1 {
		return fn(0, total)
	}

	var (
		errOnce  sync.Once
		firstErr error
	)

	defaultCPUWorkerPool.dispatch(activeWorkers, func(workerID int) {
		start := workerID * chunk
		if start >= total {
			return
		}

		if ctxErr := ctx.Err(); ctxErr != nil {
			errOnce.Do(func() { firstErr = ctxErr })
			return
		}

		end := min(start+chunk, total)
		if callErr := fn(start, end); callErr != nil {
			errOnce.Do(func() { firstErr = callErr })
		}
	})

	return firstErr
}

func runParallelSteal(ctx context.Context, workers, total int, workerFn func(next *atomic.Int64) error) (err error) {
	if workers <= 1 || total <= 1 {
		var next atomic.Int64
		return workerFn(&next)
	}

	workers = min(workers, min(total, runtime.GOMAXPROCS(0)))
	if workers <= 1 {
		var next atomic.Int64
		return workerFn(&next)
	}

	var (
		next     atomic.Int64
		errOnce  sync.Once
		firstErr error
	)

	defaultCPUWorkerPool.dispatch(workers, func(_ int) {
		if ctxErr := ctx.Err(); ctxErr != nil {
			errOnce.Do(func() { firstErr = ctxErr })
			return
		}

		if callErr := workerFn(&next); callErr != nil {
			errOnce.Do(func() { firstErr = callErr })
		}
	})

	return firstErr
}
