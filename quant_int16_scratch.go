package onnx

import (
	"context"
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	quantGemmKCTile     = 256
	quantGemmMatMulKC   = 512
	quantGemmNCTileCols = 64
	quantGemmMCTileBlks = 8
	quantGemmNCTileBlks = 8
)

var (
	quantInt16Pool = sync.Pool{
		New: func() any {
			return new(int16Scratch)
		},
	}
	quantInt32Pool   sync.Pool
	quantFloat32Pool sync.Pool
	quantUint8Pool   sync.Pool
)

func acquireInt16Scratch(n int) (out *int16Scratch, buf []int16) {
	out = quantInt16Pool.Get().(*int16Scratch)
	if cap(out.buf) < n {
		out.buf = make([]int16, n)
	} else {
		out.buf = out.buf[:n]
	}

	return out, out.buf
}

func acquireInt32ScratchSlice(n int) (out []int32) {
	if raw := quantInt32Pool.Get(); raw != nil {
		ptr := raw.(*[]int32)
		if cap(*ptr) >= n {
			return (*ptr)[:n]
		}
	}

	return make([]int32, n)
}

func releaseInt32ScratchSlice(buf []int32) {
	if cap(buf) == 0 || cap(buf) > 16<<20 {
		return
	}

	ptr := new([]int32)
	*ptr = buf[:0]
	quantInt32Pool.Put(ptr)
}

func acquireFloat32ScratchSlice(n int) (out []float32) {
	if raw := quantFloat32Pool.Get(); raw != nil {
		ptr := raw.(*[]float32)
		if cap(*ptr) >= n {
			return (*ptr)[:n]
		}
	}

	return make([]float32, n)
}

func releaseFloat32ScratchSlice(buf []float32) {
	if cap(buf) == 0 || cap(buf) > 16<<20 {
		return
	}

	ptr := new([]float32)
	*ptr = buf[:0]
	quantFloat32Pool.Put(ptr)
}

func acquireUint8ScratchSlice(n int) (out []uint8) {
	if raw := quantUint8Pool.Get(); raw != nil {
		ptr := raw.(*[]uint8)
		if cap(*ptr) >= n {
			return (*ptr)[:n]
		}
	}

	return make([]uint8, n)
}

func releaseUint8ScratchSlice(buf []uint8) {
	if cap(buf) == 0 || cap(buf) > 64<<20 {
		return
	}

	ptr := new([]uint8)
	*ptr = buf[:0]
	quantUint8Pool.Put(ptr)
}

// int16Scratch provides reusable int16 scratch storage pooled across CPU
// dynamic-quantization kernels.
type int16Scratch struct {
	buf []int16
}

func (s *int16Scratch) release() {
	if s == nil {
		return
	}

	if cap(s.buf) > 32<<20 {
		s.buf = nil
	}

	quantInt16Pool.Put(s)
}

func quantWorkers(maxWork int) (workers int) {
	if maxWork <= 1 {
		return 1
	}

	capWorkers := min(8, runtime.GOMAXPROCS(0))
	if capWorkers <= 1 {
		return 1
	}

	return min(capWorkers, maxWork)
}

func runParallelSteal(ctx context.Context, workers, total int, workerFn func(next *atomic.Int64) error) (err error) {
	if workers <= 1 || total <= 1 {
		var next atomic.Int64
		return workerFn(&next)
	}

	var (
		next     atomic.Int64
		wg       sync.WaitGroup
		errOnce  sync.Once
		firstErr error
	)

	workers = min(workers, total)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if ctxErr := ctx.Err(); ctxErr != nil {
				errOnce.Do(func() { firstErr = ctxErr })
				return
			}

			if callErr := workerFn(&next); callErr != nil {
				errOnce.Do(func() { firstErr = callErr })
			}
		}()
	}

	wg.Wait()
	return firstErr
}

func packMatMulAInt16[T uint8 | int8](
	ctx context.Context,
	src []T,
	aZP []int16,
	mDim, kDim int,
	dst []int16,
) (err error) {
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	scalarZP := int16(0)
	hasScalarZP := len(aZP) == 1
	if hasScalarZP {
		scalarZP = aZP[0]
	}

	workers := 1
	if int64(mDim)*int64(kDim) >= 262144 {
		workers = quantWorkers(mBlocks)
	}

	return runParallelRows(ctx, workers, mBlocks, func(mbStart, mbEnd int) error {
		for mb := mbStart; mb < mbEnd; mb++ {
			if (mb-mbStart)&15 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			mStart := mb * quantGemmTile
			mCount := min(quantGemmTile, mDim-mStart)
			dstBlock := dst[mb*kDim*quantGemmTile:]

			var zp0, zp1, zp2, zp3 int16
			if len(aZP) > 0 {
				if hasScalarZP {
					zp0, zp1, zp2, zp3 = scalarZP, scalarZP, scalarZP, scalarZP
				} else {
					if mCount > 0 {
						zp0 = aZP[mStart]
					}

					if mCount > 1 {
						zp1 = aZP[mStart+1]
					}

					if mCount > 2 {
						zp2 = aZP[mStart+2]
					}

					if mCount > 3 {
						zp3 = aZP[mStart+3]
					}
				}
			}

			r0 := mStart * kDim
			if mCount == 4 {
				r1 := r0 + kDim
				r2 := r1 + kDim
				r3 := r2 + kDim
				s0 := src[r0 : r0+kDim]
				s1 := src[r1 : r1+kDim]
				s2 := src[r2 : r2+kDim]
				s3 := src[r3 : r3+kDim]
				_ = s0[kDim-1]
				_ = s1[kDim-1]
				_ = s2[kDim-1]
				_ = s3[kDim-1]
				_ = dstBlock[kDim*quantGemmTile-1]
				for k := 0; k < kDim; k++ {
					d := dstBlock[k*quantGemmTile : k*quantGemmTile+quantGemmTile]
					d[0] = int16(s0[k]) - zp0
					d[1] = int16(s1[k]) - zp1
					d[2] = int16(s2[k]) - zp2
					d[3] = int16(s3[k]) - zp3
				}

				continue
			}

			zps := [4]int16{zp0, zp1, zp2, zp3}
			for k := 0; k < kDim; k++ {
				d := dstBlock[k*quantGemmTile : k*quantGemmTile+quantGemmTile]
				for i := 0; i < mCount; i++ {
					d[i] = int16(src[(mStart+i)*kDim+k]) - zps[i]
				}

				for i := mCount; i < quantGemmTile; i++ {
					d[i] = 0
				}
			}
		}

		return nil
	})
}

func gemmMicro4x4Edge(a, b []int16, kc, mCount, nCount int, out []int32, ldc int, addToC bool) {
	var tmp [16]int32
	if addToC {
		for r := 0; r < mCount; r++ {
			copy(tmp[r*4:r*4+nCount], out[r*ldc:r*ldc+nCount])
		}
	}

	gemmMicro4x4Full(a, b, kc, tmp[:], 4, addToC)
	for r := 0; r < mCount; r++ {
		copy(out[r*ldc:r*ldc+nCount], tmp[r*4:r*4+nCount])
	}
}

func gemmMatMulSmallM(
	ctx context.Context,
	aRow []int16,
	kDim int,
	bPacked []int16,
	nDim int,
	out []int32,
) (err error) {
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	workers := 1
	if int64(kDim)*int64(nDim) >= 1<<20 {
		workers = quantWorkers(nBlocks)
	}

	return runParallelRows(ctx, workers, nBlocks, func(jbStart, jbEnd int) error {
		for jb := jbStart; jb < jbEnd; jb++ {
			if (jb-jbStart)&63 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			nStart := jb * quantGemmTile
			nCount := min(quantGemmTile, nDim-nStart)
			gemmMicro1x4(aRow, bPacked[jb*kDim*quantGemmTile:], kDim, out[nStart:], nCount)
		}

		return nil
	})
}

func gemmMatMulSmallMEpilogue(
	ctx context.Context,
	aRow []int16,
	kDim int,
	bPacked []int16,
	nDim int,
	out []float32,
	epilogue *quantEpilogue,
) (err error) {
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	workers := 1
	if int64(kDim)*int64(nDim) >= 1<<20 {
		workers = quantWorkers(nBlocks)
	}

	return runParallelRows(ctx, workers, nBlocks, func(jbStart, jbEnd int) error {
		var tmp [quantGemmTile]int32
		for jb := jbStart; jb < jbEnd; jb++ {
			if (jb-jbStart)&63 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			nStart := jb * quantGemmTile
			nCount := min(quantGemmTile, nDim-nStart)
			gemmMicro1x4(aRow, bPacked[jb*kDim*quantGemmTile:], kDim, tmp[:], nCount)
			epilogue.applyRowPerCol(tmp[:nCount], out[nStart:nStart+nCount], nStart)
		}

		return nil
	})
}

func gemmPackedMatMul4x4(
	ctx context.Context,
	aPacked []int16,
	mDim, kDim int,
	bPacked []int16,
	nDim int,
	out []int32,
) (err error) {
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)

	runRange := func(mbStart, mbEnd, jbStart, jbEnd int) error {
		for k0 := 0; k0 < kDim; k0 += quantGemmMatMulKC {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return ctxErr
			}

			kc := min(quantGemmMatMulKC, kDim-k0)
			addToC := k0 > 0
			for mb0 := mbStart; mb0 < mbEnd; mb0 += quantGemmMCTileBlks {
				mb1 := min(mb0+quantGemmMCTileBlks, mbEnd)
				for jb0 := jbStart; jb0 < jbEnd; jb0 += quantGemmNCTileBlks {
					jb1 := min(jb0+quantGemmNCTileBlks, jbEnd)
					for mb := mb0; mb < mb1; mb++ {
						mStart := mb * quantGemmTile
						mCount := min(quantGemmTile, mDim-mStart)
						aSlice := aPacked[mb*kDim*quantGemmTile+k0*quantGemmTile:]
						jb := jb0
						if mCount == quantGemmTile {
							for ; jb+1 < jb1; jb += 2 {
								nStart := jb * quantGemmTile
								if nDim-nStart < 8 {
									break
								}

								b0 := bPacked[jb*kDim*quantGemmTile+k0*quantGemmTile:]
								b1 := bPacked[(jb+1)*kDim*quantGemmTile+k0*quantGemmTile:]
								outTile := out[mStart*nDim+nStart:]
								gemmMicro4x8Full(aSlice, b0, b1, kc, outTile, nDim, addToC)
							}
						}

						for ; jb < jb1; jb++ {
							nStart := jb * quantGemmTile
							nCount := min(quantGemmTile, nDim-nStart)
							bSlice := bPacked[jb*kDim*quantGemmTile+k0*quantGemmTile:]
							outTile := out[mStart*nDim+nStart:]
							if mCount == quantGemmTile && nCount == quantGemmTile {
								gemmMicro4x4Full(aSlice, bSlice, kc, outTile, nDim, addToC)
							} else {
								gemmMicro4x4Edge(aSlice, bSlice, kc, mCount, nCount, outTile, nDim, addToC)
							}
						}
					}
				}
			}
		}

		return nil
	}

	if totalMACs < 4<<20 {
		return runRange(0, mBlocks, 0, nBlocks)
	}

	if nBlocks >= mBlocks {
		const taskBlks = 8
		tasks := (nBlocks + taskBlks - 1) / taskBlks
		workers := quantWorkers(tasks)
		return runParallelSteal(ctx, workers, tasks, func(next *atomic.Int64) error {
			for {
				t := int(next.Add(1) - 1)
				if t >= tasks {
					return nil
				}

				jbStart := t * taskBlks
				jbEnd := min(jbStart+taskBlks, nBlocks)
				if callErr := runRange(0, mBlocks, jbStart, jbEnd); callErr != nil {
					return callErr
				}
			}
		})
	}

	const taskBlks = 4
	tasks := (mBlocks + taskBlks - 1) / taskBlks
	workers := quantWorkers(tasks)
	return runParallelSteal(ctx, workers, tasks, func(next *atomic.Int64) error {
		for {
			t := int(next.Add(1) - 1)
			if t >= tasks {
				return nil
			}

			mbStart := t * taskBlks
			mbEnd := min(mbStart+taskBlks, mBlocks)
			if callErr := runRange(mbStart, mbEnd, 0, nBlocks); callErr != nil {
				return callErr
			}
		}
	})
}

func gemmPackedMatMul4x4Epilogue(
	ctx context.Context,
	aPacked []int16,
	mDim, kDim int,
	bPacked []int16,
	nDim int,
	out []float32,
	epilogue *quantEpilogue,
) (err error) {
	const (
		tileM = quantGemmMCTileBlks * quantGemmTile
		tileN = quantGemmNCTileBlks * quantGemmTile
	)

	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)

	runRange := func(mbStart, mbEnd, jbStart, jbEnd int) error {
		var tile [tileM * tileN]int32
		for mb0 := mbStart; mb0 < mbEnd; mb0 += quantGemmMCTileBlks {
			mb1 := min(mb0+quantGemmMCTileBlks, mbEnd)
			mBase := mb0 * quantGemmTile
			mRows := min(mb1*quantGemmTile, mDim) - mBase
			for jb0 := jbStart; jb0 < jbEnd; jb0 += quantGemmNCTileBlks {
				jb1 := min(jb0+quantGemmNCTileBlks, jbEnd)
				nBase := jb0 * quantGemmTile
				nCols := min(jb1*quantGemmTile, nDim) - nBase
				for k0 := 0; k0 < kDim; k0 += quantGemmMatMulKC {
					if ctxErr := ctx.Err(); ctxErr != nil {
						return ctxErr
					}

					kc := min(quantGemmMatMulKC, kDim-k0)
					addToC := k0 > 0
					for mb := mb0; mb < mb1; mb++ {
						localRow := (mb - mb0) * quantGemmTile
						aSlice := aPacked[mb*kDim*quantGemmTile+k0*quantGemmTile:]
						jb := jb0
						for ; jb+1 < jb1; jb += 2 {
							localCol := (jb - jb0) * quantGemmTile
							b0 := bPacked[jb*kDim*quantGemmTile+k0*quantGemmTile:]
							b1 := bPacked[(jb+1)*kDim*quantGemmTile+k0*quantGemmTile:]
							gemmMicro4x8Full(aSlice, b0, b1, kc, tile[localRow*tileN+localCol:], tileN, addToC)
						}

						for ; jb < jb1; jb++ {
							localCol := (jb - jb0) * quantGemmTile
							bSlice := bPacked[jb*kDim*quantGemmTile+k0*quantGemmTile:]
							gemmMicro4x4Full(aSlice, bSlice, kc, tile[localRow*tileN+localCol:], tileN, addToC)
						}
					}
				}

				epilogue.applyTile(tile[:], tileN, out, nDim, mBase, mRows, nBase, nCols)
			}
		}

		return nil
	}

	if totalMACs < 4<<20 {
		return runRange(0, mBlocks, 0, nBlocks)
	}

	if nBlocks >= mBlocks {
		const taskBlks = 8
		tasks := (nBlocks + taskBlks - 1) / taskBlks
		workers := quantWorkers(tasks)
		return runParallelSteal(ctx, workers, tasks, func(next *atomic.Int64) error {
			for {
				t := int(next.Add(1) - 1)
				if t >= tasks {
					return nil
				}

				jbStart := t * taskBlks
				jbEnd := min(jbStart+taskBlks, nBlocks)
				if callErr := runRange(0, mBlocks, jbStart, jbEnd); callErr != nil {
					return callErr
				}
			}
		})
	}

	const taskBlks = 4
	tasks := (mBlocks + taskBlks - 1) / taskBlks
	workers := quantWorkers(tasks)
	return runParallelSteal(ctx, workers, tasks, func(next *atomic.Int64) error {
		for {
			t := int(next.Add(1) - 1)
			if t >= tasks {
				return nil
			}

			mbStart := t * taskBlks
			mbEnd := min(mbStart+taskBlks, mBlocks)
			if callErr := runRange(mbStart, mbEnd, 0, nBlocks); callErr != nil {
				return callErr
			}
		}
	})
}

func packRHSPanelInt16(rhs []int16, nDim, k0, kc, n0, nCount int, dst []int16) {
	fullBlocks := nCount / quantGemmTile
	tailCols := nCount % quantGemmTile
	for kk := 0; kk < kc; kk++ {
		src := rhs[(k0+kk)*nDim+n0 : (k0+kk)*nDim+n0+nCount]
		dstKOff := kk * quantGemmTile
		for jb := 0; jb < fullBlocks; jb++ {
			s := src[jb*quantGemmTile : jb*quantGemmTile+quantGemmTile]
			d := dst[jb*kc*quantGemmTile+dstKOff : jb*kc*quantGemmTile+dstKOff+quantGemmTile]
			_ = s[3]
			_ = d[3]
			d[0], d[1], d[2], d[3] = s[0], s[1], s[2], s[3]
		}

		if tailCols > 0 {
			s := src[fullBlocks*quantGemmTile:]
			d := dst[fullBlocks*kc*quantGemmTile+dstKOff : fullBlocks*kc*quantGemmTile+dstKOff+quantGemmTile]
			for c := 0; c < tailCols; c++ {
				d[c] = s[c]
			}

			for c := tailCols; c < quantGemmTile; c++ {
				d[c] = 0
			}
		}
	}
}

func gemmConvPackedLHS(
	ctx context.Context,
	lhsPacked []int16,
	mDim, kDim int,
	rhs []int16,
	nDim int,
	out []int32,
) (err error) {
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nChunks := (nDim + quantGemmNCTileCols - 1) / quantGemmNCTileCols
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)
	panelCap := ((quantGemmNCTileCols + quantGemmTile - 1) / quantGemmTile) * quantGemmKCTile * quantGemmTile

	runTile := func(panelBuf []int16, mbStart, mbEnd, ncStart, ncEnd int) error {
		for nc := ncStart; nc < ncEnd; nc++ {
			n0 := nc * quantGemmNCTileCols
			nCount := min(quantGemmNCTileCols, nDim-n0)
			nbPanel := (nCount + quantGemmTile - 1) / quantGemmTile
			for k0 := 0; k0 < kDim; k0 += quantGemmKCTile {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				kc := min(quantGemmKCTile, kDim-k0)
				addToC := k0 > 0
				packRHSPanelInt16(rhs, nDim, k0, kc, n0, nCount, panelBuf[:nbPanel*kc*quantGemmTile])
				for mb := mbStart; mb < mbEnd; mb++ {
					mStart := mb * quantGemmTile
					mCount := min(quantGemmTile, mDim-mStart)
					lhsSlice := lhsPacked[mb*kDim*quantGemmTile+k0*quantGemmTile:]
					outRowBase := mStart*nDim + n0
					jb := 0
					if mCount == quantGemmTile {
						for ; jb+1 < nbPanel; jb += 2 {
							if nCount-jb*quantGemmTile < 8 {
								break
							}

							b0 := panelBuf[jb*kc*quantGemmTile:]
							b1 := panelBuf[(jb+1)*kc*quantGemmTile:]
							outTile := out[outRowBase+jb*quantGemmTile:]
							gemmMicro4x8Full(lhsSlice, b0, b1, kc, outTile, nDim, addToC)
						}
					}

					for ; jb < nbPanel; jb++ {
						colCount := min(quantGemmTile, nCount-jb*quantGemmTile)
						rhsSlice := panelBuf[jb*kc*quantGemmTile:]
						outTile := out[outRowBase+jb*quantGemmTile:]
						if mCount == quantGemmTile && colCount == quantGemmTile {
							gemmMicro4x4Full(lhsSlice, rhsSlice, kc, outTile, nDim, addToC)
						} else {
							gemmMicro4x4Edge(lhsSlice, rhsSlice, kc, mCount, colCount, outTile, nDim, addToC)
						}
					}
				}
			}
		}

		return nil
	}

	if totalMACs < 2<<20 {
		panelScratch, panelBuf := acquireInt16Scratch(panelCap)
		defer panelScratch.release()
		return runTile(panelBuf, 0, mBlocks, 0, nChunks)
	}

	if nChunks >= 8 {
		workers := quantWorkers(nChunks)
		return runParallelSteal(ctx, workers, nChunks, func(next *atomic.Int64) error {
			panelScratch, panelBuf := acquireInt16Scratch(panelCap)
			defer panelScratch.release()
			for {
				nc := int(next.Add(1) - 1)
				if nc >= nChunks {
					return nil
				}

				if callErr := runTile(panelBuf, 0, mBlocks, nc, nc+1); callErr != nil {
					return callErr
				}
			}
		})
	}

	if mBlocks >= 2 {
		nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
		rhsScratch, rhsPacked := acquireInt16Scratch(nBlocks * kDim * quantGemmTile)
		defer rhsScratch.release()
		packRHSPanelInt16(rhs, nDim, 0, kDim, 0, nDim, rhsPacked)
		return gemmPackedMatMul4x4(ctx, lhsPacked, mDim, kDim, rhsPacked, nDim, out)
	}

	panelScratch, panelBuf := acquireInt16Scratch(panelCap)
	defer panelScratch.release()
	return runTile(panelBuf, 0, mBlocks, 0, nChunks)
}

func gemmConvPackedLHSEpilogue(
	ctx context.Context,
	lhsPacked []int16,
	mDim, kDim int,
	rhs []int16,
	nDim int,
	out []float32,
	epilogue *quantEpilogue,
) (err error) {
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nChunks := (nDim + quantGemmNCTileCols - 1) / quantGemmNCTileCols
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)
	panelCap := ((quantGemmNCTileCols + quantGemmTile - 1) / quantGemmTile) * quantGemmKCTile * quantGemmTile

	runTile := func(panelBuf []int16, mbStart, mbEnd, ncStart, ncEnd int) error {
		if kDim <= quantGemmKCTile {
			var strip [quantGemmTile * quantGemmNCTileCols]int32
			for nc := ncStart; nc < ncEnd; nc++ {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				n0 := nc * quantGemmNCTileCols
				nCount := min(quantGemmNCTileCols, nDim-n0)
				nbPanel := (nCount + quantGemmTile - 1) / quantGemmTile
				packRHSPanelInt16(rhs, nDim, 0, kDim, n0, nCount, panelBuf[:nbPanel*kDim*quantGemmTile])
				for mb := mbStart; mb < mbEnd; mb++ {
					mStart := mb * quantGemmTile
					mCount := min(quantGemmTile, mDim-mStart)
					lhsSlice := lhsPacked[mb*kDim*quantGemmTile:]
					jb := 0
					for ; jb+1 < nbPanel; jb += 2 {
						b0 := panelBuf[jb*kDim*quantGemmTile:]
						b1 := panelBuf[(jb+1)*kDim*quantGemmTile:]
						gemmMicro4x8Full(lhsSlice, b0, b1, kDim, strip[jb*quantGemmTile:], quantGemmNCTileCols, false)
					}

					for ; jb < nbPanel; jb++ {
						rhsSlice := panelBuf[jb*kDim*quantGemmTile:]
						gemmMicro4x4Full(lhsSlice, rhsSlice, kDim, strip[jb*quantGemmTile:], quantGemmNCTileCols, false)
					}

					epilogue.applyTile(strip[:], quantGemmNCTileCols, out, nDim, mStart, mCount, n0, nCount)
				}
			}

			return nil
		}

		mBase := mbStart * quantGemmTile
		mRows := min(mbEnd*quantGemmTile, mDim) - mBase
		tileI32 := acquireInt32ScratchSlice((mbEnd - mbStart) * quantGemmTile * quantGemmNCTileCols)
		defer releaseInt32ScratchSlice(tileI32)

		for nc := ncStart; nc < ncEnd; nc++ {
			n0 := nc * quantGemmNCTileCols
			nCount := min(quantGemmNCTileCols, nDim-n0)
			nbPanel := (nCount + quantGemmTile - 1) / quantGemmTile
			for k0 := 0; k0 < kDim; k0 += quantGemmKCTile {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				kc := min(quantGemmKCTile, kDim-k0)
				addToC := k0 > 0
				packRHSPanelInt16(rhs, nDim, k0, kc, n0, nCount, panelBuf[:nbPanel*kc*quantGemmTile])
				for mb := mbStart; mb < mbEnd; mb++ {
					localRow := (mb - mbStart) * quantGemmTile
					lhsSlice := lhsPacked[mb*kDim*quantGemmTile+k0*quantGemmTile:]
					tileRowBase := localRow * quantGemmNCTileCols
					jb := 0
					for ; jb+1 < nbPanel; jb += 2 {
						b0 := panelBuf[jb*kc*quantGemmTile:]
						b1 := panelBuf[(jb+1)*kc*quantGemmTile:]
						gemmMicro4x8Full(lhsSlice, b0, b1, kc, tileI32[tileRowBase+jb*quantGemmTile:], quantGemmNCTileCols, addToC)
					}

					for ; jb < nbPanel; jb++ {
						rhsSlice := panelBuf[jb*kc*quantGemmTile:]
						gemmMicro4x4Full(lhsSlice, rhsSlice, kc, tileI32[tileRowBase+jb*quantGemmTile:], quantGemmNCTileCols, addToC)
					}
				}
			}

			epilogue.applyTile(tileI32, quantGemmNCTileCols, out, nDim, mBase, mRows, n0, nCount)
		}

		return nil
	}

	if totalMACs < 2<<20 {
		panelScratch, panelBuf := acquireInt16Scratch(panelCap)
		defer panelScratch.release()
		return runTile(panelBuf, 0, mBlocks, 0, nChunks)
	}

	if nChunks >= 8 {
		workers := quantWorkers(nChunks)
		return runParallelSteal(ctx, workers, nChunks, func(next *atomic.Int64) error {
			panelScratch, panelBuf := acquireInt16Scratch(panelCap)
			defer panelScratch.release()
			for {
				nc := int(next.Add(1) - 1)
				if nc >= nChunks {
					return nil
				}

				if callErr := runTile(panelBuf, 0, mBlocks, nc, nc+1); callErr != nil {
					return callErr
				}
			}
		})
	}

	if mBlocks >= 2 {
		nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
		rhsScratch, rhsPacked := acquireInt16Scratch(nBlocks * kDim * quantGemmTile)
		defer rhsScratch.release()
		packRHSPanelInt16(rhs, nDim, 0, kDim, 0, nDim, rhsPacked)
		return gemmPackedMatMul4x4Epilogue(ctx, lhsPacked, mDim, kDim, rhsPacked, nDim, out, epilogue)
	}

	panelScratch, panelBuf := acquireInt16Scratch(panelCap)
	defer panelScratch.release()
	return runTile(panelBuf, 0, mBlocks, 0, nChunks)
}

func im2colInt16(
	ctx context.Context,
	xGroup []int16,
	cPerGroup, inH, inW int,
	kH, kW int,
	outH, outW int,
	strideH, strideW int,
	dilH, dilW int,
	padTop, padLeft int,
	col []int16,
) (err error) {
	kDim := cPerGroup * kH * kW
	outSpatial := outH * outW
	inSpatial := inH * inW
	khw := kH * kW
	workers := 1
	if int64(kDim)*int64(outSpatial) >= 262144 {
		workers = quantWorkers(kDim)
	}

	return runParallelRows(ctx, workers, kDim, func(kStart, kEnd int) error {
		for kIdx := kStart; kIdx < kEnd; kIdx++ {
			if (kIdx-kStart)&15 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			ic := kIdx / khw
			rem := kIdx % khw
			kh := rem / kW
			kw := rem % kW
			xChan := xGroup[ic*inSpatial : (ic+1)*inSpatial]
			colBase := kIdx * outSpatial
			khOff := kh*dilH - padTop
			kwOff := kw*dilW - padLeft
			owMin, owMax := convWBounds(inW, outW, kwOff, strideW)
			for oh := 0; oh < outH; oh++ {
				colRow := col[colBase+oh*outW : colBase+(oh+1)*outW]
				ih := oh*strideH + khOff
				if ih < 0 || ih >= inH || owMin >= owMax {
					clear(colRow)
					continue
				}

				if owMin > 0 {
					clear(colRow[:owMin])
				}

				if owMax < outW {
					clear(colRow[owMax:])
				}

				xRow := xChan[ih*inW:]
				if strideW == 1 {
					copy(colRow[owMin:owMax], xRow[owMin+kwOff:owMax+kwOff])
					continue
				}

				xOff := owMin*strideW + kwOff
				for ow := owMin; ow < owMax; ow++ {
					colRow[ow] = xRow[xOff]
					xOff += strideW
				}
			}
		}

		return nil
	})
}
