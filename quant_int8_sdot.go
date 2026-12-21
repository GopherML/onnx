package onnx

import (
	"context"
	"sync"
	"sync/atomic"
)

var quantInt8Pool = sync.Pool{
	New: func() any {
		return new(int8Scratch)
	},
}

func acquireInt8Scratch(n int) (out *int8Scratch, buf []int8) {
	out = quantInt8Pool.Get().(*int8Scratch)
	if cap(out.buf) < n {
		out.buf = make([]int8, n)
	} else {
		out.buf = out.buf[:n]
	}

	return out, out.buf
}

// int8Scratch provides reusable int8 scratch storage pooled across CPU
// SDOT quantized kernels.
type int8Scratch struct {
	buf []int8
}

func (s *int8Scratch) release() {
	if s == nil {
		return
	}

	if cap(s.buf) > 64<<20 {
		s.buf = nil
	}

	quantInt8Pool.Put(s)
}

func effectiveZeroPointInt32(dataType DataType, zp int16) (eff int32) {
	if dataType == Uint8 {
		return int32(zp) - 128
	}

	return int32(zp)
}

func buildEffectiveZeroPoints(dataType DataType, zps []int16) (eff []int32, hasNonZero bool) {
	if len(zps) == 0 {
		v := effectiveZeroPointInt32(dataType, 0)
		return []int32{v}, v != 0
	}

	eff = make([]int32, len(zps))
	for i, zp := range zps {
		v := effectiveZeroPointInt32(dataType, zp)
		eff[i] = v
		if v != 0 {
			hasNonZero = true
		}
	}

	return eff, hasNonZero
}

func toSignedInt8[T uint8 | int8](v T, isUint8 bool) (out int8) {
	if isUint8 {
		return int8(uint8(v) ^ 0x80)
	}

	return int8(v)
}

func packMatMulBInt8SDOT[T uint8 | int8](
	src []T,
	isUint8 bool,
	batchCount, kDim, nDim int,
	dst []int8,
	colSums []int32,
) {
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	k4 := (kDim + 3) / 4
	blockStride := k4 * 16
	batchStride := nBlocks * blockStride
	matElems := kDim * nDim

	for b := 0; b < batchCount; b++ {
		srcBase := b * matElems
		dstBase := b * batchStride
		sumBase := b * nDim
		for jb := 0; jb < nBlocks; jb++ {
			nStart := jb * quantGemmTile
			nCount := min(quantGemmTile, nDim-nStart)
			dstBlock := dst[dstBase+jb*blockStride:]

			var s0, s1, s2, s3 int32
			for kb := 0; kb < k4; kb++ {
				k0 := kb * 4
				kRem := min(4, kDim-k0)
				d := dstBlock[kb*16 : kb*16+16]
				clear(d)
				for kr := 0; kr < kRem; kr++ {
					srcRow := src[srcBase+(k0+kr)*nDim+nStart:]
					if nCount == 4 {
						v0 := toSignedInt8(srcRow[0], isUint8)
						v1 := toSignedInt8(srcRow[1], isUint8)
						v2 := toSignedInt8(srcRow[2], isUint8)
						v3 := toSignedInt8(srcRow[3], isUint8)
						d[kr] = v0
						d[4+kr] = v1
						d[8+kr] = v2
						d[12+kr] = v3
						s0 += int32(v0)
						s1 += int32(v1)
						s2 += int32(v2)
						s3 += int32(v3)
						continue
					}

					for j := 0; j < nCount; j++ {
						v := toSignedInt8(srcRow[j], isUint8)
						d[j*4+kr] = v
						switch j {
						case 0:
							s0 += int32(v)
						case 1:
							s1 += int32(v)
						case 2:
							s2 += int32(v)
						case 3:
							s3 += int32(v)
						}
					}
				}
			}

			sums := [4]int32{s0, s1, s2, s3}
			for j := 0; j < nCount; j++ {
				colSums[sumBase+nStart+j] = sums[j]
			}
		}
	}
}

func packConvWInt8SDOT[T uint8 | int8](
	src []T,
	isUint8 bool,
	groups, outPerGroup, kDim int,
	dst []int8,
	rowSums []int32,
) {
	mBlocks := (outPerGroup + quantGemmTile - 1) / quantGemmTile
	k4 := (kDim + 3) / 4
	blockStride := k4 * 16
	groupStride := mBlocks * blockStride

	for g := 0; g < groups; g++ {
		gOutBase := g * outPerGroup
		dstGroup := dst[g*groupStride:]
		for mb := 0; mb < mBlocks; mb++ {
			mStart := mb * quantGemmTile
			mCount := min(quantGemmTile, outPerGroup-mStart)
			dstBlock := dstGroup[mb*blockStride:]

			var s0, s1, s2, s3 int32
			r0 := (gOutBase + mStart) * kDim
			if mCount == 4 {
				src0 := src[r0 : r0+kDim]
				src1 := src[r0+kDim : r0+2*kDim]
				src2 := src[r0+2*kDim : r0+3*kDim]
				src3 := src[r0+3*kDim : r0+4*kDim]
				for kb := 0; kb < k4; kb++ {
					k0 := kb * 4
					kRem := min(4, kDim-k0)
					d := dstBlock[kb*16 : kb*16+16]
					if kRem == 4 {
						for kr := 0; kr < 4; kr++ {
							v0 := toSignedInt8(src0[k0+kr], isUint8)
							v1 := toSignedInt8(src1[k0+kr], isUint8)
							v2 := toSignedInt8(src2[k0+kr], isUint8)
							v3 := toSignedInt8(src3[k0+kr], isUint8)
							d[kr] = v0
							d[4+kr] = v1
							d[8+kr] = v2
							d[12+kr] = v3
							s0 += int32(v0)
							s1 += int32(v1)
							s2 += int32(v2)
							s3 += int32(v3)
						}

						continue
					}

					clear(d)
					for kr := 0; kr < kRem; kr++ {
						v0 := toSignedInt8(src0[k0+kr], isUint8)
						v1 := toSignedInt8(src1[k0+kr], isUint8)
						v2 := toSignedInt8(src2[k0+kr], isUint8)
						v3 := toSignedInt8(src3[k0+kr], isUint8)
						d[kr] = v0
						d[4+kr] = v1
						d[8+kr] = v2
						d[12+kr] = v3
						s0 += int32(v0)
						s1 += int32(v1)
						s2 += int32(v2)
						s3 += int32(v3)
					}
				}

				rowSums[gOutBase+mStart] = s0
				rowSums[gOutBase+mStart+1] = s1
				rowSums[gOutBase+mStart+2] = s2
				rowSums[gOutBase+mStart+3] = s3
				continue
			}

			for kb := 0; kb < k4; kb++ {
				k0 := kb * 4
				kRem := min(4, kDim-k0)
				d := dstBlock[kb*16 : kb*16+16]
				clear(d)
				for i := 0; i < mCount; i++ {
					srcRow := src[(gOutBase+mStart+i)*kDim+k0:]
					for kr := 0; kr < kRem; kr++ {
						v := toSignedInt8(srcRow[kr], isUint8)
						d[i*4+kr] = v
						switch i {
						case 0:
							s0 += int32(v)
						case 1:
							s1 += int32(v)
						case 2:
							s2 += int32(v)
						case 3:
							s3 += int32(v)
						}
					}
				}
			}

			sums := [4]int32{s0, s1, s2, s3}
			for i := 0; i < mCount; i++ {
				rowSums[gOutBase+mStart+i] = sums[i]
			}
		}
	}
}

func packMatMulAInt8SDOT[T uint8 | int8](
	ctx context.Context,
	src []T,
	isUint8 bool,
	mDim, kDim int,
	dst []int8,
	rowSums []int32,
) (err error) {
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	k4 := (kDim + 3) / 4
	blockStride := k4 * 16

	workers := 1
	if int64(mDim)*int64(kDim) >= 262144 {
		workers = quantWorkers(mBlocks)
	}

	needSums := len(rowSums) >= mDim
	return runParallelRows(ctx, workers, mBlocks, func(mbStart, mbEnd int) error {
		for mb := mbStart; mb < mbEnd; mb++ {
			if (mb-mbStart)&15 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			mStart := mb * quantGemmTile
			mCount := min(quantGemmTile, mDim-mStart)
			dstBlock := dst[mb*blockStride:]

			var s0, s1, s2, s3 int32
			r0 := mStart * kDim
			if mCount == 4 {
				src0 := src[r0 : r0+kDim]
				src1 := src[r0+kDim : r0+2*kDim]
				src2 := src[r0+2*kDim : r0+3*kDim]
				src3 := src[r0+3*kDim : r0+4*kDim]
				for kb := 0; kb < k4; kb++ {
					k0 := kb * 4
					kRem := min(4, kDim-k0)
					d := dstBlock[kb*16 : kb*16+16]
					if kRem == 4 {
						for kr := 0; kr < 4; kr++ {
							v0 := toSignedInt8(src0[k0+kr], isUint8)
							v1 := toSignedInt8(src1[k0+kr], isUint8)
							v2 := toSignedInt8(src2[k0+kr], isUint8)
							v3 := toSignedInt8(src3[k0+kr], isUint8)
							d[kr] = v0
							d[4+kr] = v1
							d[8+kr] = v2
							d[12+kr] = v3
							if needSums {
								s0 += int32(v0)
								s1 += int32(v1)
								s2 += int32(v2)
								s3 += int32(v3)
							}
						}

						continue
					}

					clear(d)
					for kr := 0; kr < kRem; kr++ {
						v0 := toSignedInt8(src0[k0+kr], isUint8)
						v1 := toSignedInt8(src1[k0+kr], isUint8)
						v2 := toSignedInt8(src2[k0+kr], isUint8)
						v3 := toSignedInt8(src3[k0+kr], isUint8)
						d[kr] = v0
						d[4+kr] = v1
						d[8+kr] = v2
						d[12+kr] = v3
						if needSums {
							s0 += int32(v0)
							s1 += int32(v1)
							s2 += int32(v2)
							s3 += int32(v3)
						}
					}
				}

				if needSums {
					rowSums[mStart] = s0
					rowSums[mStart+1] = s1
					rowSums[mStart+2] = s2
					rowSums[mStart+3] = s3
				}

				continue
			}

			for kb := 0; kb < k4; kb++ {
				k0 := kb * 4
				kRem := min(4, kDim-k0)
				d := dstBlock[kb*16 : kb*16+16]
				clear(d)
				for i := 0; i < mCount; i++ {
					srcRow := src[(mStart+i)*kDim+k0:]
					for kr := 0; kr < kRem; kr++ {
						v := toSignedInt8(srcRow[kr], isUint8)
						d[i*4+kr] = v
						if needSums {
							switch i {
							case 0:
								s0 += int32(v)
							case 1:
								s1 += int32(v)
							case 2:
								s2 += int32(v)
							case 3:
								s3 += int32(v)
							}
						}
					}
				}
			}

			if needSums {
				sums := [4]int32{s0, s1, s2, s3}
				for i := 0; i < mCount; i++ {
					rowSums[mStart+i] = sums[i]
				}
			}
		}

		return nil
	})
}

func shiftUint8ToSignedInt8(ctx context.Context, src []uint8, dst []int8) (err error) {
	n := len(src)
	if n == 0 {
		return ctx.Err()
	}

	workers := 1
	if n >= 262144 {
		workers = quantWorkers(n / 65536)
	}

	return runParallelRows(ctx, workers, n, func(start, end int) error {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}

		s := src[start:end]
		d := dst[start:end]
		m := len(s)
		_ = s[m-1]
		_ = d[m-1]
		i := 0
		for ; i+7 < m; i += 8 {
			d[i] = int8(s[i] ^ 0x80)
			d[i+1] = int8(s[i+1] ^ 0x80)
			d[i+2] = int8(s[i+2] ^ 0x80)
			d[i+3] = int8(s[i+3] ^ 0x80)
			d[i+4] = int8(s[i+4] ^ 0x80)
			d[i+5] = int8(s[i+5] ^ 0x80)
			d[i+6] = int8(s[i+6] ^ 0x80)
			d[i+7] = int8(s[i+7] ^ 0x80)
		}

		for ; i < m; i++ {
			d[i] = int8(s[i] ^ 0x80)
		}

		return nil
	})
}

func fillInt8(dst []int8, v int8) {
	if len(dst) == 0 {
		return
	}

	if v == 0 {
		clear(dst)
		return
	}

	dst[0] = v
	for filled := 1; filled < len(dst); filled *= 2 {
		copy(dst[filled:], dst[:filled])
	}
}

func im2colInt8(
	ctx context.Context,
	xGroup []int8,
	cPerGroup, inH, inW int,
	kH, kW int,
	outH, outW int,
	strideH, strideW int,
	dilH, dilW int,
	padTop, padLeft int,
	padVal int8,
	col []int8,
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
					fillInt8(colRow, padVal)
					continue
				}

				if owMin > 0 {
					fillInt8(colRow[:owMin], padVal)
				}

				if owMax < outW {
					fillInt8(colRow[owMax:], padVal)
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

func packRHSPanelInt8SDOT(rhs []int8, nDim, k0, kc, n0, nCount int, dst []int8, colSums []int32) {
	k4 := (kc + 3) / 4
	blockStride := k4 * 16
	fullBlocks := nCount / quantGemmTile
	tailCols := nCount % quantGemmTile
	needSums := len(colSums) >= nCount

	for kb := 0; kb < k4; kb++ {
		kk := k0 + kb*4
		kRem := min(4, kc-kb*4)
		kbOff := kb * 16
		if kRem == 4 {
			r0 := rhs[kk*nDim+n0 : kk*nDim+n0+nCount]
			r1 := rhs[(kk+1)*nDim+n0 : (kk+1)*nDim+n0+nCount]
			r2 := rhs[(kk+2)*nDim+n0 : (kk+2)*nDim+n0+nCount]
			r3 := rhs[(kk+3)*nDim+n0 : (kk+3)*nDim+n0+nCount]
			if !needSums && fullBlocks > 0 {
				packRHSPanel4x4FullSDOT(r0, r1, r2, r3, dst[kbOff:], blockStride, fullBlocks)
			} else {
				for jb := 0; jb < fullBlocks; jb++ {
					c := jb * 4
					d := dst[jb*blockStride+kbOff : jb*blockStride+kbOff+16]
					_ = d[15]
					d[0], d[1], d[2], d[3] = r0[c], r1[c], r2[c], r3[c]
					d[4], d[5], d[6], d[7] = r0[c+1], r1[c+1], r2[c+1], r3[c+1]
					d[8], d[9], d[10], d[11] = r0[c+2], r1[c+2], r2[c+2], r3[c+2]
					d[12], d[13], d[14], d[15] = r0[c+3], r1[c+3], r2[c+3], r3[c+3]
					if needSums {
						colSums[c] += int32(d[0]) + int32(d[1]) + int32(d[2]) + int32(d[3])
						colSums[c+1] += int32(d[4]) + int32(d[5]) + int32(d[6]) + int32(d[7])
						colSums[c+2] += int32(d[8]) + int32(d[9]) + int32(d[10]) + int32(d[11])
						colSums[c+3] += int32(d[12]) + int32(d[13]) + int32(d[14]) + int32(d[15])
					}
				}
			}

			if tailCols > 0 {
				cBase := fullBlocks * 4
				d := dst[fullBlocks*blockStride+kbOff : fullBlocks*blockStride+kbOff+16]
				clear(d)
				for j := 0; j < tailCols; j++ {
					c := cBase + j
					v0, v1, v2, v3 := r0[c], r1[c], r2[c], r3[c]
					d[j*4] = v0
					d[j*4+1] = v1
					d[j*4+2] = v2
					d[j*4+3] = v3
					if needSums {
						colSums[c] += int32(v0) + int32(v1) + int32(v2) + int32(v3)
					}
				}
			}

			continue
		}

		for jb := 0; jb < fullBlocks; jb++ {
			c := jb * 4
			d := dst[jb*blockStride+kbOff : jb*blockStride+kbOff+16]
			clear(d)
			for kr := 0; kr < kRem; kr++ {
				row := rhs[(kk+kr)*nDim+n0+c:]
				v0, v1, v2, v3 := row[0], row[1], row[2], row[3]
				d[kr] = v0
				d[4+kr] = v1
				d[8+kr] = v2
				d[12+kr] = v3
				if needSums {
					colSums[c] += int32(v0)
					colSums[c+1] += int32(v1)
					colSums[c+2] += int32(v2)
					colSums[c+3] += int32(v3)
				}
			}
		}

		if tailCols > 0 {
			cBase := fullBlocks * 4
			d := dst[fullBlocks*blockStride+kbOff : fullBlocks*blockStride+kbOff+16]
			clear(d)
			for kr := 0; kr < kRem; kr++ {
				row := rhs[(kk+kr)*nDim+n0+cBase:]
				for j := 0; j < tailCols; j++ {
					v := row[j]
					d[j*4+kr] = v
					if needSums {
						colSums[cBase+j] += int32(v)
					}
				}
			}
		}
	}
}

func gemmMicro4x4SDOTEdge(a, b []int8, k4, mCount, nCount int, out []int32, ldc int, addToC bool) {
	var tmp [16]int32
	if addToC {
		for r := 0; r < mCount; r++ {
			copy(tmp[r*4:r*4+nCount], out[r*ldc:r*ldc+nCount])
		}
	}

	gemmMicro4x4SDOT(a, b, k4, tmp[:], 4, addToC)
	for r := 0; r < mCount; r++ {
		copy(out[r*ldc:r*ldc+nCount], tmp[r*4:r*4+nCount])
	}
}

func applyConvSDOTBiasTile(
	tile []int32,
	tileStride int,
	rowStart, rowCount int,
	colCount int,
	rowBias []int32,
	wEffZP []int32,
	wHasNonZeroZP bool,
	colSums []int32,
) {
	if !wHasNonZeroZP {
		for r := 0; r < rowCount; r++ {
			rb := rowBias[rowStart+r]
			if rb == 0 {
				continue
			}

			row := tile[r*tileStride : r*tileStride+colCount]
			_ = row[colCount-1]
			i := 0
			for ; i+3 < colCount; i += 4 {
				row[i] += rb
				row[i+1] += rb
				row[i+2] += rb
				row[i+3] += rb
			}

			for ; i < colCount; i++ {
				row[i] += rb
			}
		}

		return
	}

	scalarWZP := len(wEffZP) == 1
	for r := 0; r < rowCount; r++ {
		mIdx := rowStart + r
		rb := rowBias[mIdx]
		wzp := wEffZP[0]
		if !scalarWZP {
			wzp = wEffZP[mIdx]
		}

		row := tile[r*tileStride : r*tileStride+colCount]
		for c := 0; c < colCount; c++ {
			row[c] += rb - wzp*colSums[c]
		}
	}
}

func applyMatMulSDOTBiasTile(
	tile []int32,
	tileStride int,
	rowStart, rowCount int,
	colStart, colCount int,
	kDim int,
	aEffZP []int32,
	aRowSums []int32,
	bColSums []int32,
	bEffZP []int32,
	bHasNonZeroZP bool,
) {
	scalarAZP := len(aEffZP) == 1
	scalarBZP := len(bEffZP) == 1
	kI32 := int32(kDim)
	bSums := bColSums[colStart : colStart+colCount]

	for r := 0; r < rowCount; r++ {
		mIdx := rowStart + r
		az := aEffZP[0]
		if !scalarAZP {
			az = aEffZP[mIdx]
		}

		row := tile[r*tileStride : r*tileStride+colCount]
		if !bHasNonZeroZP {
			if az == 0 {
				continue
			}

			for c := 0; c < colCount; c++ {
				row[c] -= az * bSums[c]
			}

			continue
		}

		aTerm := kI32*az - aRowSums[mIdx]
		if scalarBZP {
			bConst := aTerm * bEffZP[0]
			if az == 0 {
				if bConst != 0 {
					for c := 0; c < colCount; c++ {
						row[c] += bConst
					}
				}

				continue
			}

			for c := 0; c < colCount; c++ {
				row[c] += bConst - az*bSums[c]
			}

			continue
		}

		bzSlice := bEffZP[colStart : colStart+colCount]
		for c := 0; c < colCount; c++ {
			row[c] += aTerm*bzSlice[c] - az*bSums[c]
		}
	}
}

func gemmMatMulSmallMSDOT(
	ctx context.Context,
	aRow []int8,
	kDim int,
	aEffZP int32,
	aRowSum int32,
	bPacked []int8,
	bColSums []int32,
	bEffZP []int32,
	bHasNonZeroZP bool,
	nDim int,
	out []int32,
) (err error) {
	k4 := (kDim + 3) / 4
	blockStride := k4 * 16
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	workers := 1
	if int64(kDim)*int64(nDim) >= 1<<20 {
		workers = quantWorkers(nBlocks)
	}

	aZP := [1]int32{aEffZP}
	aSums := [1]int32{aRowSum}
	return runParallelRows(ctx, workers, nBlocks, func(jbStart, jbEnd int) error {
		for jb := jbStart; jb < jbEnd; jb++ {
			if (jb-jbStart)&63 == 0 {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
			}

			nStart := jb * quantGemmTile
			nCount := min(quantGemmTile, nDim-nStart)
			gemmMicro1x4SDOT(aRow, bPacked[jb*blockStride:], k4, out[nStart:], nCount)
			applyMatMulSDOTBiasTile(out[nStart:], nCount, 0, 1, nStart, nCount, kDim, aZP[:], aSums[:], bColSums, bEffZP, bHasNonZeroZP)
		}

		return nil
	})
}

func gemmMatMulSmallMSDOTEpilogue(
	ctx context.Context,
	aRow []int8,
	kDim int,
	aEffZP int32,
	aRowSum int32,
	bPacked []int8,
	bColSums []int32,
	bEffZP []int32,
	bHasNonZeroZP bool,
	nDim int,
	out []float32,
	epilogue *quantEpilogue,
) (err error) {
	k4 := (kDim + 3) / 4
	blockStride := k4 * 16
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	workers := 1
	if int64(kDim)*int64(nDim) >= 1<<20 {
		workers = quantWorkers(nBlocks)
	}

	aZP := [1]int32{aEffZP}
	aSums := [1]int32{aRowSum}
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
			gemmMicro1x4SDOT(aRow, bPacked[jb*blockStride:], k4, tmp[:], nCount)
			applyMatMulSDOTBiasTile(tmp[:], nCount, 0, 1, nStart, nCount, kDim, aZP[:], aSums[:], bColSums, bEffZP, bHasNonZeroZP)
			epilogue.applyRowPerCol(tmp[:nCount], out[nStart:nStart+nCount], nStart)
		}

		return nil
	})
}

func gemmPackedMatMul4x4SDOT(
	ctx context.Context,
	aPacked []int8,
	mDim, kDim int,
	aEffZP []int32,
	aRowSums []int32,
	bPacked []int8,
	bColSums []int32,
	bEffZP []int32,
	bHasNonZeroZP bool,
	nDim int,
	out []int32,
) (err error) {
	k4Total := (kDim + 3) / 4
	blockStride := k4Total * 16
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)

	runRange := func(mbStart, mbEnd, jbStart, jbEnd int) error {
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
					k4 := (kc + 3) / 4
					kOff := (k0 / 4) * 16
					addToC := k0 > 0
					for mb := mb0; mb < mb1; mb++ {
						mStart := mb * quantGemmTile
						mCount := min(quantGemmTile, mDim-mStart)
						aSlice := aPacked[mb*blockStride+kOff:]
						jb := jb0
						if mCount == quantGemmTile {
							for ; jb+1 < jb1; jb += 2 {
								nStart := jb * quantGemmTile
								if nDim-nStart < 8 {
									break
								}

								b0 := bPacked[jb*blockStride+kOff:]
								b1 := bPacked[(jb+1)*blockStride+kOff:]
								gemmMicro4x8SDOT(aSlice, b0, b1, k4, out[mStart*nDim+nStart:], nDim, addToC)
							}
						}

						for ; jb < jb1; jb++ {
							nStart := jb * quantGemmTile
							nCount := min(quantGemmTile, nDim-nStart)
							bSlice := bPacked[jb*blockStride+kOff:]
							outTile := out[mStart*nDim+nStart:]
							if mCount == quantGemmTile && nCount == quantGemmTile {
								gemmMicro4x4SDOT(aSlice, bSlice, k4, outTile, nDim, addToC)
							} else {
								gemmMicro4x4SDOTEdge(aSlice, bSlice, k4, mCount, nCount, outTile, nDim, addToC)
							}
						}
					}
				}

				applyMatMulSDOTBiasTile(
					out[mBase*nDim+nBase:], nDim,
					mBase, mRows, nBase, nCols,
					kDim, aEffZP, aRowSums, bColSums, bEffZP, bHasNonZeroZP,
				)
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

func gemmPackedMatMul4x4SDOTEpilogue(
	ctx context.Context,
	aPacked []int8,
	mDim, kDim int,
	aEffZP []int32,
	aRowSums []int32,
	bPacked []int8,
	bColSums []int32,
	bEffZP []int32,
	bHasNonZeroZP bool,
	nDim int,
	out []float32,
	epilogue *quantEpilogue,
) (err error) {
	const (
		tileM = quantGemmMCTileBlks * quantGemmTile
		tileN = quantGemmNCTileBlks * quantGemmTile
	)

	k4Total := (kDim + 3) / 4
	blockStride := k4Total * 16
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
					k4 := (kc + 3) / 4
					kOff := (k0 / 4) * 16
					addToC := k0 > 0
					for mb := mb0; mb < mb1; mb++ {
						localRow := (mb - mb0) * quantGemmTile
						aSlice := aPacked[mb*blockStride+kOff:]
						jb := jb0
						for ; jb+1 < jb1; jb += 2 {
							localCol := (jb - jb0) * quantGemmTile
							b0 := bPacked[jb*blockStride+kOff:]
							b1 := bPacked[(jb+1)*blockStride+kOff:]
							gemmMicro4x8SDOT(aSlice, b0, b1, k4, tile[localRow*tileN+localCol:], tileN, addToC)
						}

						for ; jb < jb1; jb++ {
							localCol := (jb - jb0) * quantGemmTile
							bSlice := bPacked[jb*blockStride+kOff:]
							gemmMicro4x4SDOT(aSlice, bSlice, k4, tile[localRow*tileN+localCol:], tileN, addToC)
						}
					}
				}

				applyMatMulSDOTBiasTile(
					tile[:], tileN,
					mBase, mRows, nBase, nCols,
					kDim, aEffZP, aRowSums, bColSums, bEffZP, bHasNonZeroZP,
				)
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

func buildConvRowBias(kDim int, xEffZP int32, wRowSums, wEffZP []int32) (rowBias []int32) {
	mDim := len(wRowSums)
	rowBias = make([]int32, mDim)
	if xEffZP == 0 {
		return rowBias
	}

	kI32 := int32(kDim)
	scalarWZP := len(wEffZP) == 1
	for m := 0; m < mDim; m++ {
		wzp := wEffZP[0]
		if !scalarWZP {
			wzp = wEffZP[m]
		}

		rowBias[m] = (kI32*wzp - wRowSums[m]) * xEffZP
	}

	return rowBias
}

func gemmConvPackedLHSSDOT(
	ctx context.Context,
	lhsPacked []int8,
	mDim, kDim int,
	rowBias []int32,
	wEffZP []int32,
	wHasNonZeroZP bool,
	rhs []int8,
	nDim int,
	out []int32,
) (err error) {
	k4Total := (kDim + 3) / 4
	lhsBlockStride := k4Total * 16
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nChunks := (nDim + quantGemmNCTileCols - 1) / quantGemmNCTileCols
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)
	panelK4Cap := (quantGemmKCTile + 3) / 4
	panelCap := ((quantGemmNCTileCols + quantGemmTile - 1) / quantGemmTile) * panelK4Cap * 16

	runTile := func(panelBuf []int8, mbStart, mbEnd, ncStart, ncEnd int) error {
		var colSumsBuf [quantGemmNCTileCols]int32
		mBase := mbStart * quantGemmTile
		mRows := min(mbEnd*quantGemmTile, mDim) - mBase
		for nc := ncStart; nc < ncEnd; nc++ {
			n0 := nc * quantGemmNCTileCols
			nCount := min(quantGemmNCTileCols, nDim-n0)
			nbPanel := (nCount + quantGemmTile - 1) / quantGemmTile
			var colSums []int32
			if wHasNonZeroZP {
				colSums = colSumsBuf[:nCount]
				clear(colSums)
			}

			for k0 := 0; k0 < kDim; k0 += quantGemmKCTile {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				kc := min(quantGemmKCTile, kDim-k0)
				k4 := (kc + 3) / 4
				kOff := (k0 / 4) * 16
				addToC := k0 > 0
				rhsBlockStride := k4 * 16
				packRHSPanelInt8SDOT(rhs, nDim, k0, kc, n0, nCount, panelBuf[:nbPanel*rhsBlockStride], colSums)
				for mb := mbStart; mb < mbEnd; mb++ {
					mStart := mb * quantGemmTile
					mCount := min(quantGemmTile, mDim-mStart)
					lhsSlice := lhsPacked[mb*lhsBlockStride+kOff:]
					outRowBase := mStart*nDim + n0
					jb := 0
					if mCount == quantGemmTile {
						for ; jb+1 < nbPanel; jb += 2 {
							if nCount-jb*quantGemmTile < 8 {
								break
							}

							b0 := panelBuf[jb*rhsBlockStride:]
							b1 := panelBuf[(jb+1)*rhsBlockStride:]
							gemmMicro4x8SDOT(lhsSlice, b0, b1, k4, out[outRowBase+jb*quantGemmTile:], nDim, addToC)
						}
					}

					for ; jb < nbPanel; jb++ {
						colCount := min(quantGemmTile, nCount-jb*quantGemmTile)
						rhsSlice := panelBuf[jb*rhsBlockStride:]
						outTile := out[outRowBase+jb*quantGemmTile:]
						if mCount == quantGemmTile && colCount == quantGemmTile {
							gemmMicro4x4SDOT(lhsSlice, rhsSlice, k4, outTile, nDim, addToC)
						} else {
							gemmMicro4x4SDOTEdge(lhsSlice, rhsSlice, k4, mCount, colCount, outTile, nDim, addToC)
						}
					}
				}
			}

			applyConvSDOTBiasTile(out[mBase*nDim+n0:], nDim, mBase, mRows, nCount, rowBias, wEffZP, wHasNonZeroZP, colSums)
		}

		return nil
	}

	if totalMACs < 2<<20 {
		panelScratch, panelBuf := acquireInt8Scratch(panelCap)
		defer panelScratch.release()
		return runTile(panelBuf, 0, mBlocks, 0, nChunks)
	}

	if nChunks >= 8 {
		workers := quantWorkers(nChunks)
		return runParallelSteal(ctx, workers, nChunks, func(next *atomic.Int64) error {
			panelScratch, panelBuf := acquireInt8Scratch(panelCap)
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
		rhsBlockStride := k4Total * 16
		rhsScratch, rhsPacked := acquireInt8Scratch(nBlocks * rhsBlockStride)
		defer rhsScratch.release()

		var colSums []int32
		if wHasNonZeroZP {
			colSums = acquireInt32ScratchSlice(nDim)
			defer releaseInt32ScratchSlice(colSums)
			clear(colSums)
		}

		packRHSPanelInt8SDOT(rhs, nDim, 0, kDim, 0, nDim, rhsPacked, colSums)

		runPrepacked := func(mbStart, mbEnd int) error {
			mBase := mbStart * quantGemmTile
			mRows := min(mbEnd*quantGemmTile, mDim) - mBase
			for k0 := 0; k0 < kDim; k0 += quantGemmKCTile {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				kc := min(quantGemmKCTile, kDim-k0)
				k4 := (kc + 3) / 4
				kOff := (k0 / 4) * 16
				addToC := k0 > 0
				for mb := mbStart; mb < mbEnd; mb++ {
					mStart := mb * quantGemmTile
					mCount := min(quantGemmTile, mDim-mStart)
					lhsSlice := lhsPacked[mb*lhsBlockStride+kOff:]
					outRowBase := mStart * nDim
					jb := 0
					if mCount == quantGemmTile {
						for ; jb+1 < nBlocks; jb += 2 {
							if nDim-jb*quantGemmTile < 8 {
								break
							}

							b0 := rhsPacked[jb*rhsBlockStride+kOff:]
							b1 := rhsPacked[(jb+1)*rhsBlockStride+kOff:]
							gemmMicro4x8SDOT(lhsSlice, b0, b1, k4, out[outRowBase+jb*quantGemmTile:], nDim, addToC)
						}
					}

					for ; jb < nBlocks; jb++ {
						colCount := min(quantGemmTile, nDim-jb*quantGemmTile)
						rhsSlice := rhsPacked[jb*rhsBlockStride+kOff:]
						outTile := out[outRowBase+jb*quantGemmTile:]
						if mCount == quantGemmTile && colCount == quantGemmTile {
							gemmMicro4x4SDOT(lhsSlice, rhsSlice, k4, outTile, nDim, addToC)
						} else {
							gemmMicro4x4SDOTEdge(lhsSlice, rhsSlice, k4, mCount, colCount, outTile, nDim, addToC)
						}
					}
				}
			}

			applyConvSDOTBiasTile(out[mBase*nDim:], nDim, mBase, mRows, nDim, rowBias, wEffZP, wHasNonZeroZP, colSums)
			return nil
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
				if callErr := runPrepacked(mbStart, mbEnd); callErr != nil {
					return callErr
				}
			}
		})
	}

	panelScratch, panelBuf := acquireInt8Scratch(panelCap)
	defer panelScratch.release()
	return runTile(panelBuf, 0, mBlocks, 0, nChunks)
}

func gemmConvPackedLHSSDOTEpilogue(
	ctx context.Context,
	lhsPacked []int8,
	mDim, kDim int,
	rowBias []int32,
	wEffZP []int32,
	wHasNonZeroZP bool,
	rhs []int8,
	nDim int,
	out []float32,
	epilogue *quantEpilogue,
) (err error) {
	k4Total := (kDim + 3) / 4
	lhsBlockStride := k4Total * 16
	mBlocks := (mDim + quantGemmTile - 1) / quantGemmTile
	nChunks := (nDim + quantGemmNCTileCols - 1) / quantGemmNCTileCols
	totalMACs := int64(mDim) * int64(kDim) * int64(nDim)
	panelK4Cap := (quantGemmKCTile + 3) / 4
	panelCap := ((quantGemmNCTileCols + quantGemmTile - 1) / quantGemmTile) * panelK4Cap * 16

	runTile := func(panelBuf []int8, mbStart, mbEnd, ncStart, ncEnd int) error {
		var colSumsBuf [quantGemmNCTileCols]int32
		if kDim <= quantGemmKCTile {
			var strip [quantGemmTile * quantGemmNCTileCols]int32
			rhsBlockStride := k4Total * 16
			for nc := ncStart; nc < ncEnd; nc++ {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				n0 := nc * quantGemmNCTileCols
				nCount := min(quantGemmNCTileCols, nDim-n0)
				nbPanel := (nCount + quantGemmTile - 1) / quantGemmTile
				var colSums []int32
				if wHasNonZeroZP {
					colSums = colSumsBuf[:nCount]
					clear(colSums)
				}

				packRHSPanelInt8SDOT(rhs, nDim, 0, kDim, n0, nCount, panelBuf[:nbPanel*rhsBlockStride], colSums)
				for mb := mbStart; mb < mbEnd; mb++ {
					mStart := mb * quantGemmTile
					mCount := min(quantGemmTile, mDim-mStart)
					lhsSlice := lhsPacked[mb*lhsBlockStride:]
					jb := 0
					for ; jb+1 < nbPanel; jb += 2 {
						b0 := panelBuf[jb*rhsBlockStride:]
						b1 := panelBuf[(jb+1)*rhsBlockStride:]
						gemmMicro4x8SDOT(lhsSlice, b0, b1, k4Total, strip[jb*quantGemmTile:], quantGemmNCTileCols, false)
					}

					for ; jb < nbPanel; jb++ {
						rhsSlice := panelBuf[jb*rhsBlockStride:]
						gemmMicro4x4SDOT(lhsSlice, rhsSlice, k4Total, strip[jb*quantGemmTile:], quantGemmNCTileCols, false)
					}

					applyConvSDOTBiasTile(strip[:], quantGemmNCTileCols, mStart, mCount, nCount, rowBias, wEffZP, wHasNonZeroZP, colSums)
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
			var colSums []int32
			if wHasNonZeroZP {
				colSums = colSumsBuf[:nCount]
				clear(colSums)
			}

			for k0 := 0; k0 < kDim; k0 += quantGemmKCTile {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				kc := min(quantGemmKCTile, kDim-k0)
				k4 := (kc + 3) / 4
				kOff := (k0 / 4) * 16
				addToC := k0 > 0
				rhsBlockStride := k4 * 16
				packRHSPanelInt8SDOT(rhs, nDim, k0, kc, n0, nCount, panelBuf[:nbPanel*rhsBlockStride], colSums)
				for mb := mbStart; mb < mbEnd; mb++ {
					localRow := (mb - mbStart) * quantGemmTile
					lhsSlice := lhsPacked[mb*lhsBlockStride+kOff:]
					tileRowBase := localRow * quantGemmNCTileCols
					jb := 0
					for ; jb+1 < nbPanel; jb += 2 {
						b0 := panelBuf[jb*rhsBlockStride:]
						b1 := panelBuf[(jb+1)*rhsBlockStride:]
						gemmMicro4x8SDOT(lhsSlice, b0, b1, k4, tileI32[tileRowBase+jb*quantGemmTile:], quantGemmNCTileCols, addToC)
					}

					for ; jb < nbPanel; jb++ {
						rhsSlice := panelBuf[jb*rhsBlockStride:]
						gemmMicro4x4SDOT(lhsSlice, rhsSlice, k4, tileI32[tileRowBase+jb*quantGemmTile:], quantGemmNCTileCols, addToC)
					}
				}
			}

			applyConvSDOTBiasTile(tileI32, quantGemmNCTileCols, mBase, mRows, nCount, rowBias, wEffZP, wHasNonZeroZP, colSums)
			epilogue.applyTile(tileI32, quantGemmNCTileCols, out, nDim, mBase, mRows, n0, nCount)
		}

		return nil
	}

	if totalMACs < 2<<20 {
		panelScratch, panelBuf := acquireInt8Scratch(panelCap)
		defer panelScratch.release()
		return runTile(panelBuf, 0, mBlocks, 0, nChunks)
	}

	if nChunks >= 8 {
		workers := quantWorkers(nChunks)
		return runParallelSteal(ctx, workers, nChunks, func(next *atomic.Int64) error {
			panelScratch, panelBuf := acquireInt8Scratch(panelCap)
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
		rhsBlockStride := k4Total * 16
		rhsScratch, rhsPacked := acquireInt8Scratch(nBlocks * rhsBlockStride)
		defer rhsScratch.release()

		var colSums []int32
		if wHasNonZeroZP {
			colSums = acquireInt32ScratchSlice(nDim)
			defer releaseInt32ScratchSlice(colSums)
			clear(colSums)
		}

		packRHSPanelInt8SDOT(rhs, nDim, 0, kDim, 0, nDim, rhsPacked, colSums)

		const taskBlks = 4
		tasks := (mBlocks + taskBlks - 1) / taskBlks
		workers := quantWorkers(tasks)
		nPadded := nBlocks * quantGemmTile
		return runParallelSteal(ctx, workers, tasks, func(next *atomic.Int64) error {
			tileI32 := acquireInt32ScratchSlice(taskBlks * quantGemmTile * nPadded)
			defer releaseInt32ScratchSlice(tileI32)
			for {
				t := int(next.Add(1) - 1)
				if t >= tasks {
					return nil
				}

				mbStart := t * taskBlks
				mbEnd := min(mbStart+taskBlks, mBlocks)
				mBase := mbStart * quantGemmTile
				mRows := min(mbEnd*quantGemmTile, mDim) - mBase
				for k0 := 0; k0 < kDim; k0 += quantGemmKCTile {
					if ctxErr := ctx.Err(); ctxErr != nil {
						return ctxErr
					}

					kc := min(quantGemmKCTile, kDim-k0)
					k4 := (kc + 3) / 4
					kOff := (k0 / 4) * 16
					addToC := k0 > 0
					for mb := mbStart; mb < mbEnd; mb++ {
						localRow := (mb - mbStart) * quantGemmTile
						lhsSlice := lhsPacked[mb*lhsBlockStride+kOff:]
						tileRowBase := localRow * nPadded
						jb := 0
						for ; jb+1 < nBlocks; jb += 2 {
							b0 := rhsPacked[jb*rhsBlockStride+kOff:]
							b1 := rhsPacked[(jb+1)*rhsBlockStride+kOff:]
							gemmMicro4x8SDOT(lhsSlice, b0, b1, k4, tileI32[tileRowBase+jb*quantGemmTile:], nPadded, addToC)
						}

						for ; jb < nBlocks; jb++ {
							rhsSlice := rhsPacked[jb*rhsBlockStride+kOff:]
							gemmMicro4x4SDOT(lhsSlice, rhsSlice, k4, tileI32[tileRowBase+jb*quantGemmTile:], nPadded, addToC)
						}
					}
				}

				applyConvSDOTBiasTile(tileI32, nPadded, mBase, mRows, nDim, rowBias, wEffZP, wHasNonZeroZP, colSums)
				epilogue.applyTile(tileI32, nPadded, out, nDim, mBase, mRows, 0, nDim)
			}
		})
	}

	panelScratch, panelBuf := acquireInt8Scratch(panelCap)
	defer panelScratch.release()
	return runTile(panelBuf, 0, mBlocks, 0, nChunks)
}

func packRowInt8SDOT(aU8 []uint8, aI8 []int8, off, kDim int, dst []int8, needSum bool) (rowSum int32) {
	kPad := ((kDim + 3) / 4) * 4
	if aU8 != nil {
		src := aU8[off : off+kDim]
		for i, v := range src {
			sv := int8(v ^ 0x80)
			dst[i] = sv
			if needSum {
				rowSum += int32(sv)
			}
		}
	} else {
		src := aI8[off : off+kDim]
		copy(dst[:kDim], src)
		if needSum {
			for _, v := range src {
				rowSum += int32(v)
			}
		}
	}

	clear(dst[kDim:kPad])
	return rowSum
}

func runPreparedMatMulIntegerSDOT(
	ctx context.Context,
	aU8 []uint8,
	aI8 []int8,
	aZP []int16,
	prepared *preparedQuantWeight,
	batchCount int,
	outBatch []int64,
	aStrides, bStrides []int,
	m, k, n int,
	outVals []int32,
) (err error) {
	aType := Int8
	if aU8 != nil {
		aType = Uint8
	}

	aEffZP, _ := buildEffectiveZeroPoints(aType, aZP)
	bPacked := prepared.sdotValues
	bStride := prepared.sdotBlockStride
	bSums := prepared.sdotSums
	bEffZP := prepared.sdotEffZP
	bHasNonZeroZP := prepared.sdotHasNonZeroZP
	aMatElems := m * k
	outMatElems := m * n
	k4 := (k + 3) / 4

	if batchCount > 1 && allZeroStrides(bStrides) && allContiguousAStrides(aStrides, outBatch) && len(aZP) <= 1 {
		totalM := batchCount * m
		mBlocks := (totalM + quantGemmTile - 1) / quantGemmTile
		aScratch, aPacked := acquireInt8Scratch(mBlocks * k4 * 16)
		defer aScratch.release()

		var aRowSums []int32
		if bHasNonZeroZP {
			aRowSums = acquireInt32ScratchSlice(totalM)
			defer releaseInt32ScratchSlice(aRowSums)
		}

		if aU8 != nil {
			err = packMatMulAInt8SDOT(ctx, aU8, true, totalM, k, aPacked, aRowSums)
		} else {
			err = packMatMulAInt8SDOT(ctx, aI8, false, totalM, k, aPacked, aRowSums)
		}

		if err != nil {
			return err
		}

		return gemmPackedMatMul4x4SDOT(ctx, aPacked, totalM, k, aEffZP, aRowSums, bPacked, bSums, bEffZP, bHasNonZeroZP, n, outVals)
	}

	if m == 1 {
		aScratch, aRow := acquireInt8Scratch(k4 * 4)
		defer aScratch.release()

		az := aEffZP[0]
		for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
			aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
			aOff := aBatchOff * aMatElems
			bOff := bBatchOff * bStride
			bSumOff := bBatchOff * n
			outOff := batchIdx * outMatElems
			aSum := packRowInt8SDOT(aU8, aI8, aOff, k, aRow, bHasNonZeroZP)
			if err = gemmMatMulSmallMSDOT(
				ctx, aRow, k, az, aSum,
				bPacked[bOff:], bSums[bSumOff:bSumOff+n], bEffZP, bHasNonZeroZP,
				n, outVals[outOff:outOff+n],
			); err != nil {
				return err
			}
		}

		return nil
	}

	mBlocks := (m + quantGemmTile - 1) / quantGemmTile
	aScratch, aPacked := acquireInt8Scratch(mBlocks * k4 * 16)
	defer aScratch.release()

	var aRowSums []int32
	if bHasNonZeroZP {
		aRowSums = acquireInt32ScratchSlice(m)
		defer releaseInt32ScratchSlice(aRowSums)
	}

	for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
		aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
		aOff := aBatchOff * aMatElems
		bOff := bBatchOff * bStride
		bSumOff := bBatchOff * n
		outOff := batchIdx * outMatElems
		if aU8 != nil {
			err = packMatMulAInt8SDOT(ctx, aU8[aOff:aOff+aMatElems], true, m, k, aPacked, aRowSums)
		} else {
			err = packMatMulAInt8SDOT(ctx, aI8[aOff:aOff+aMatElems], false, m, k, aPacked, aRowSums)
		}

		if err != nil {
			return err
		}

		if err = gemmPackedMatMul4x4SDOT(
			ctx, aPacked, m, k, aEffZP, aRowSums,
			bPacked[bOff:], bSums[bSumOff:bSumOff+n], bEffZP, bHasNonZeroZP,
			n, outVals[outOff:outOff+outMatElems],
		); err != nil {
			return err
		}
	}

	return nil
}

func runPreparedMatMulIntegerSDOTEpilogue(
	ctx context.Context,
	aU8 []uint8,
	aI8 []int8,
	aZP []int16,
	prepared *preparedQuantWeight,
	batchCount int,
	outBatch []int64,
	aStrides, bStrides []int,
	m, k, n int,
	outVals []float32,
	epilogue *quantEpilogue,
) (err error) {
	aType := Int8
	if aU8 != nil {
		aType = Uint8
	}

	aEffZP, _ := buildEffectiveZeroPoints(aType, aZP)
	bPacked := prepared.sdotValues
	bStride := prepared.sdotBlockStride
	bSums := prepared.sdotSums
	bEffZP := prepared.sdotEffZP
	bHasNonZeroZP := prepared.sdotHasNonZeroZP
	aMatElems := m * k
	outMatElems := m * n
	k4 := (k + 3) / 4

	if batchCount > 1 && allZeroStrides(bStrides) && allContiguousAStrides(aStrides, outBatch) && len(aZP) <= 1 {
		totalM := batchCount * m
		mBlocks := (totalM + quantGemmTile - 1) / quantGemmTile
		aScratch, aPacked := acquireInt8Scratch(mBlocks * k4 * 16)
		defer aScratch.release()

		var aRowSums []int32
		if bHasNonZeroZP {
			aRowSums = acquireInt32ScratchSlice(totalM)
			defer releaseInt32ScratchSlice(aRowSums)
		}

		if aU8 != nil {
			err = packMatMulAInt8SDOT(ctx, aU8, true, totalM, k, aPacked, aRowSums)
		} else {
			err = packMatMulAInt8SDOT(ctx, aI8, false, totalM, k, aPacked, aRowSums)
		}

		if err != nil {
			return err
		}

		return gemmPackedMatMul4x4SDOTEpilogue(ctx, aPacked, totalM, k, aEffZP, aRowSums, bPacked, bSums, bEffZP, bHasNonZeroZP, n, outVals, epilogue)
	}

	if m == 1 {
		aScratch, aRow := acquireInt8Scratch(k4 * 4)
		defer aScratch.release()

		az := aEffZP[0]
		for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
			aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
			aOff := aBatchOff * aMatElems
			bOff := bBatchOff * bStride
			bSumOff := bBatchOff * n
			outOff := batchIdx * outMatElems
			aSum := packRowInt8SDOT(aU8, aI8, aOff, k, aRow, bHasNonZeroZP)
			if err = gemmMatMulSmallMSDOTEpilogue(
				ctx, aRow, k, az, aSum,
				bPacked[bOff:], bSums[bSumOff:bSumOff+n], bEffZP, bHasNonZeroZP,
				n, outVals[outOff:outOff+n], epilogue,
			); err != nil {
				return err
			}
		}

		return nil
	}

	mBlocks := (m + quantGemmTile - 1) / quantGemmTile
	aScratch, aPacked := acquireInt8Scratch(mBlocks * k4 * 16)
	defer aScratch.release()

	var aRowSums []int32
	if bHasNonZeroZP {
		aRowSums = acquireInt32ScratchSlice(m)
		defer releaseInt32ScratchSlice(aRowSums)
	}

	for batchIdx := 0; batchIdx < batchCount; batchIdx++ {
		aBatchOff, bBatchOff := batchOffsets(batchIdx, outBatch, aStrides, bStrides)
		aOff := aBatchOff * aMatElems
		bOff := bBatchOff * bStride
		bSumOff := bBatchOff * n
		outOff := batchIdx * outMatElems
		if aU8 != nil {
			err = packMatMulAInt8SDOT(ctx, aU8[aOff:aOff+aMatElems], true, m, k, aPacked, aRowSums)
		} else {
			err = packMatMulAInt8SDOT(ctx, aI8[aOff:aOff+aMatElems], false, m, k, aPacked, aRowSums)
		}

		if err != nil {
			return err
		}

		if err = gemmPackedMatMul4x4SDOTEpilogue(
			ctx, aPacked, m, k, aEffZP, aRowSums,
			bPacked[bOff:], bSums[bSumOff:bSumOff+n], bEffZP, bHasNonZeroZP,
			n, outVals[outOff:outOff+outMatElems], epilogue,
		); err != nil {
			return err
		}
	}

	return nil
}

func sliceConvWEffZP(wEffZP []int32, offset, count int) (out []int32) {
	if len(wEffZP) <= 1 {
		return wEffZP
	}

	return wEffZP[offset : offset+count]
}

func runPreparedConvIntegerSDOT(
	ctx context.Context,
	xU8 []uint8,
	xI8 []int8,
	xZP int16,
	xType DataType,
	prepared *preparedQuantWeight,
	nBatch, inC, outC, cPerGroup, outPerGroup, groups int,
	inH, inW, kH, kW, outH, outW int,
	strideH, strideW, dilH, dilW, padTop, padLeft int,
	isPointwise bool,
	outVals []int32,
) (err error) {
	xEffZP := effectiveZeroPointInt32(xType, xZP)
	padVal := int8(xEffZP)

	var (
		xBuf     []int8
		xScratch *int8Scratch
	)

	if xU8 != nil {
		xScratch, xBuf = acquireInt8Scratch(len(xU8))
		defer xScratch.release()
		if err = shiftUint8ToSignedInt8(ctx, xU8, xBuf); err != nil {
			return err
		}
	} else {
		xBuf = xI8
	}

	wKernelElems := cPerGroup * kH * kW
	wPacked := prepared.sdotValues
	wGroupStride := prepared.sdotBlockStride
	rowBias := buildConvRowBias(wKernelElems, xEffZP, prepared.sdotSums, prepared.sdotEffZP)
	inSpatial := inH * inW
	outSpatial := outH * outW

	if isPointwise {
		for n := 0; n < nBatch; n++ {
			xBatchBase := n * inC * inSpatial
			for g := 0; g < groups; g++ {
				gOutBase := g * outPerGroup
				xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
				wGroup := wPacked[g*wGroupStride:]
				yGroup := outVals[(n*outC+gOutBase)*outSpatial:]
				gBias := rowBias[gOutBase : gOutBase+outPerGroup]
				gWZP := sliceConvWEffZP(prepared.sdotEffZP, gOutBase, outPerGroup)
				if err = gemmConvPackedLHSSDOT(ctx, wGroup, outPerGroup, wKernelElems, gBias, gWZP, prepared.sdotHasNonZeroZP, xGroup, outSpatial, yGroup); err != nil {
					return err
				}
			}
		}

		return nil
	}

	colScratch, colBuf := acquireInt8Scratch(wKernelElems * outSpatial)
	defer colScratch.release()

	for n := 0; n < nBatch; n++ {
		xBatchBase := n * inC * inSpatial
		for g := 0; g < groups; g++ {
			gOutBase := g * outPerGroup
			xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
			if err = im2colInt8(
				ctx, xGroup,
				cPerGroup, inH, inW,
				kH, kW, outH, outW,
				strideH, strideW, dilH, dilW,
				padTop, padLeft, padVal, colBuf,
			); err != nil {
				return err
			}

			wGroup := wPacked[g*wGroupStride:]
			yGroup := outVals[(n*outC+gOutBase)*outSpatial:]
			gBias := rowBias[gOutBase : gOutBase+outPerGroup]
			gWZP := sliceConvWEffZP(prepared.sdotEffZP, gOutBase, outPerGroup)
			if err = gemmConvPackedLHSSDOT(ctx, wGroup, outPerGroup, wKernelElems, gBias, gWZP, prepared.sdotHasNonZeroZP, colBuf, outSpatial, yGroup); err != nil {
				return err
			}
		}
	}

	return nil
}

func runPreparedConvIntegerSDOTEpilogue(
	ctx context.Context,
	xU8 []uint8,
	xI8 []int8,
	xZP int16,
	xType DataType,
	prepared *preparedQuantWeight,
	nBatch, inC, outC, cPerGroup, outPerGroup, groups int,
	inH, inW, kH, kW, outH, outW int,
	strideH, strideW, dilH, dilW, padTop, padLeft int,
	isPointwise bool,
	outVals []float32,
	epilogue *quantEpilogue,
) (err error) {
	xEffZP := effectiveZeroPointInt32(xType, xZP)
	padVal := int8(xEffZP)

	var (
		xBuf     []int8
		xScratch *int8Scratch
	)

	if xU8 != nil {
		xScratch, xBuf = acquireInt8Scratch(len(xU8))
		defer xScratch.release()
		if err = shiftUint8ToSignedInt8(ctx, xU8, xBuf); err != nil {
			return err
		}
	} else {
		xBuf = xI8
	}

	wKernelElems := cPerGroup * kH * kW
	wPacked := prepared.sdotValues
	wGroupStride := prepared.sdotBlockStride
	rowBias := buildConvRowBias(wKernelElems, xEffZP, prepared.sdotSums, prepared.sdotEffZP)
	inSpatial := inH * inW
	outSpatial := outH * outW

	if isPointwise {
		for n := 0; n < nBatch; n++ {
			xBatchBase := n * inC * inSpatial
			for g := 0; g < groups; g++ {
				gOutBase := g * outPerGroup
				xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
				wGroup := wPacked[g*wGroupStride:]
				yGroup := outVals[(n*outC+gOutBase)*outSpatial:]
				gBias := rowBias[gOutBase : gOutBase+outPerGroup]
				gWZP := sliceConvWEffZP(prepared.sdotEffZP, gOutBase, outPerGroup)
				groupEp := epilogue.sliceRows(gOutBase, outPerGroup)
				if err = gemmConvPackedLHSSDOTEpilogue(ctx, wGroup, outPerGroup, wKernelElems, gBias, gWZP, prepared.sdotHasNonZeroZP, xGroup, outSpatial, yGroup, &groupEp); err != nil {
					return err
				}
			}
		}

		return nil
	}

	colScratch, colBuf := acquireInt8Scratch(wKernelElems * outSpatial)
	defer colScratch.release()

	for n := 0; n < nBatch; n++ {
		xBatchBase := n * inC * inSpatial
		for g := 0; g < groups; g++ {
			gOutBase := g * outPerGroup
			xGroup := xBuf[xBatchBase+g*cPerGroup*inSpatial:]
			if err = im2colInt8(
				ctx, xGroup,
				cPerGroup, inH, inW,
				kH, kW, outH, outW,
				strideH, strideW, dilH, dilW,
				padTop, padLeft, padVal, colBuf,
			); err != nil {
				return err
			}

			wGroup := wPacked[g*wGroupStride:]
			yGroup := outVals[(n*outC+gOutBase)*outSpatial:]
			gBias := rowBias[gOutBase : gOutBase+outPerGroup]
			gWZP := sliceConvWEffZP(prepared.sdotEffZP, gOutBase, outPerGroup)
			groupEp := epilogue.sliceRows(gOutBase, outPerGroup)
			if err = gemmConvPackedLHSSDOTEpilogue(ctx, wGroup, outPerGroup, wKernelElems, gBias, gWZP, prepared.sdotHasNonZeroZP, colBuf, outSpatial, yGroup, &groupEp); err != nil {
				return err
			}
		}
	}

	return nil
}
