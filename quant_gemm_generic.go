//go:build !arm64 || purego || race

package onnx

import "math"

var quantHasSDOT = false

func gemmMicro4x4Full(a, b []int16, kc int, out []int32, ldc int, addToC bool) {
	var (
		c00, c01, c02, c03 int32
		c10, c11, c12, c13 int32
		c20, c21, c22, c23 int32
		c30, c31, c32, c33 int32
	)

	row0 := out[0:4]
	row1 := out[ldc : ldc+4]
	row2 := out[2*ldc : 2*ldc+4]
	row3 := out[3*ldc : 3*ldc+4]
	if addToC {
		c00, c01, c02, c03 = row0[0], row0[1], row0[2], row0[3]
		c10, c11, c12, c13 = row1[0], row1[1], row1[2], row1[3]
		c20, c21, c22, c23 = row2[0], row2[1], row2[2], row2[3]
		c30, c31, c32, c33 = row3[0], row3[1], row3[2], row3[3]
	}

	nElems := kc * quantGemmTile
	_ = a[nElems-1]
	_ = b[nElems-1]

	off := 0
	for ; off+7 < nElems; off += 8 {
		a0, a1, a2, a3 := int32(a[off]), int32(a[off+1]), int32(a[off+2]), int32(a[off+3])
		b0, b1, b2, b3 := int32(b[off]), int32(b[off+1]), int32(b[off+2]), int32(b[off+3])
		c00 += a0 * b0
		c01 += a0 * b1
		c02 += a0 * b2
		c03 += a0 * b3
		c10 += a1 * b0
		c11 += a1 * b1
		c12 += a1 * b2
		c13 += a1 * b3
		c20 += a2 * b0
		c21 += a2 * b1
		c22 += a2 * b2
		c23 += a2 * b3
		c30 += a3 * b0
		c31 += a3 * b1
		c32 += a3 * b2
		c33 += a3 * b3

		a4, a5, a6, a7 := int32(a[off+4]), int32(a[off+5]), int32(a[off+6]), int32(a[off+7])
		b4, b5, b6, b7 := int32(b[off+4]), int32(b[off+5]), int32(b[off+6]), int32(b[off+7])
		c00 += a4 * b4
		c01 += a4 * b5
		c02 += a4 * b6
		c03 += a4 * b7
		c10 += a5 * b4
		c11 += a5 * b5
		c12 += a5 * b6
		c13 += a5 * b7
		c20 += a6 * b4
		c21 += a6 * b5
		c22 += a6 * b6
		c23 += a6 * b7
		c30 += a7 * b4
		c31 += a7 * b5
		c32 += a7 * b6
		c33 += a7 * b7
	}

	for ; off < nElems; off += 4 {
		a0, a1, a2, a3 := int32(a[off]), int32(a[off+1]), int32(a[off+2]), int32(a[off+3])
		b0, b1, b2, b3 := int32(b[off]), int32(b[off+1]), int32(b[off+2]), int32(b[off+3])
		c00 += a0 * b0
		c01 += a0 * b1
		c02 += a0 * b2
		c03 += a0 * b3
		c10 += a1 * b0
		c11 += a1 * b1
		c12 += a1 * b2
		c13 += a1 * b3
		c20 += a2 * b0
		c21 += a2 * b1
		c22 += a2 * b2
		c23 += a2 * b3
		c30 += a3 * b0
		c31 += a3 * b1
		c32 += a3 * b2
		c33 += a3 * b3
	}

	row0[0], row0[1], row0[2], row0[3] = c00, c01, c02, c03
	row1[0], row1[1], row1[2], row1[3] = c10, c11, c12, c13
	row2[0], row2[1], row2[2], row2[3] = c20, c21, c22, c23
	row3[0], row3[1], row3[2], row3[3] = c30, c31, c32, c33
}

func gemmMicro4x8Full(a, b0, b1 []int16, kc int, out []int32, ldc int, addToC bool) {
	gemmMicro4x4Full(a, b0, kc, out, ldc, addToC)
	gemmMicro4x4Full(a, b1, kc, out[4:], ldc, addToC)
}

func gemmMicro1x4(aRow, bPacked []int16, kDim int, out []int32, nCount int) {
	var c0, c1, c2, c3 int32
	_ = aRow[kDim-1]
	_ = bPacked[kDim*quantGemmTile-1]

	k := 0
	for ; k+3 < kDim; k += 4 {
		bOff := k * quantGemmTile
		a0, a1, a2, a3 := int32(aRow[k]), int32(aRow[k+1]), int32(aRow[k+2]), int32(aRow[k+3])
		c0 += a0*int32(bPacked[bOff]) + a1*int32(bPacked[bOff+4]) + a2*int32(bPacked[bOff+8]) + a3*int32(bPacked[bOff+12])
		c1 += a0*int32(bPacked[bOff+1]) + a1*int32(bPacked[bOff+5]) + a2*int32(bPacked[bOff+9]) + a3*int32(bPacked[bOff+13])
		c2 += a0*int32(bPacked[bOff+2]) + a1*int32(bPacked[bOff+6]) + a2*int32(bPacked[bOff+10]) + a3*int32(bPacked[bOff+14])
		c3 += a0*int32(bPacked[bOff+3]) + a1*int32(bPacked[bOff+7]) + a2*int32(bPacked[bOff+11]) + a3*int32(bPacked[bOff+15])
	}

	for ; k < kDim; k++ {
		ak := int32(aRow[k])
		bOff := k * quantGemmTile
		c0 += ak * int32(bPacked[bOff])
		c1 += ak * int32(bPacked[bOff+1])
		c2 += ak * int32(bPacked[bOff+2])
		c3 += ak * int32(bPacked[bOff+3])
	}

	switch nCount {
	case 4:
		_ = out[3]
		out[0], out[1], out[2], out[3] = c0, c1, c2, c3
	case 3:
		_ = out[2]
		out[0], out[1], out[2] = c0, c1, c2
	case 2:
		_ = out[1]
		out[0], out[1] = c0, c1
	case 1:
		out[0] = c0
	}
}

func scanMinMaxChunk(vals []float32) (minV, maxV float32) {
	n := len(vals)
	if n == 0 {
		return 0, 0
	}

	_ = vals[n-1]
	var min0, min1, min2, min3 float32
	var max0, max1, max2, max3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		v0, v1, v2, v3 := vals[i], vals[i+1], vals[i+2], vals[i+3]
		if v0 < min0 {
			min0 = v0
		} else if v0 > max0 {
			max0 = v0
		}

		if v1 < min1 {
			min1 = v1
		} else if v1 > max1 {
			max1 = v1
		}

		if v2 < min2 {
			min2 = v2
		} else if v2 > max2 {
			max2 = v2
		}

		if v3 < min3 {
			min3 = v3
		} else if v3 > max3 {
			max3 = v3
		}
	}

	minV = min(min0, min(min1, min(min2, min3)))
	maxV = max(max0, max(max1, max(max2, max3)))
	for ; i < n; i++ {
		v := vals[i]
		if v < minV {
			minV = v
		} else if v > maxV {
			maxV = v
		}
	}

	return minV, maxV
}

func quantizeChunkFloat32ToUint8(xs []float32, ys []uint8, yScale, zpF32 float32) {
	m := len(xs)
	if m == 0 {
		return
	}

	_ = xs[m-1]
	_ = ys[m-1]
	zpF64 := float64(zpF32)
	i := 0
	for ; i+3 < m; i += 4 {
		ys[i] = saturateUint8(math.RoundToEven(float64(xs[i]/yScale)) + zpF64)
		ys[i+1] = saturateUint8(math.RoundToEven(float64(xs[i+1]/yScale)) + zpF64)
		ys[i+2] = saturateUint8(math.RoundToEven(float64(xs[i+2]/yScale)) + zpF64)
		ys[i+3] = saturateUint8(math.RoundToEven(float64(xs[i+3]/yScale)) + zpF64)
	}

	for ; i < m; i++ {
		ys[i] = saturateUint8(math.RoundToEven(float64(xs[i]/yScale)) + zpF64)
	}
}

func gemmMicro4x4SDOT(a, b []int8, k4 int, out []int32, ldc int, addToC bool) {
	if k4 == 0 {
		return
	}

	var acc [16]int32
	if addToC {
		for r := 0; r < 4; r++ {
			copy(acc[r*4:r*4+4], out[r*ldc:r*ldc+4])
		}
	}

	for kb := 0; kb < k4; kb++ {
		aBlk := a[kb*16 : kb*16+16]
		bBlk := b[kb*16 : kb*16+16]
		for r := 0; r < 4; r++ {
			a0, a1, a2, a3 := int32(aBlk[r*4]), int32(aBlk[r*4+1]), int32(aBlk[r*4+2]), int32(aBlk[r*4+3])
			for c := 0; c < 4; c++ {
				acc[r*4+c] += a0*int32(bBlk[c*4]) + a1*int32(bBlk[c*4+1]) + a2*int32(bBlk[c*4+2]) + a3*int32(bBlk[c*4+3])
			}
		}
	}

	for r := 0; r < 4; r++ {
		copy(out[r*ldc:r*ldc+4], acc[r*4:r*4+4])
	}
}

func gemmMicro4x8SDOT(a, b0, b1 []int8, k4 int, out []int32, ldc int, addToC bool) {
	gemmMicro4x4SDOT(a, b0, k4, out, ldc, addToC)
	gemmMicro4x4SDOT(a, b1, k4, out[4:], ldc, addToC)
}

func gemmMicro1x4SDOT(aRow, bPacked []int8, k4 int, out []int32, nCount int) {
	var c0, c1, c2, c3 int32
	for kb := 0; kb < k4; kb++ {
		a0, a1, a2, a3 := int32(aRow[kb*4]), int32(aRow[kb*4+1]), int32(aRow[kb*4+2]), int32(aRow[kb*4+3])
		bBlk := bPacked[kb*16 : kb*16+16]
		c0 += a0*int32(bBlk[0]) + a1*int32(bBlk[1]) + a2*int32(bBlk[2]) + a3*int32(bBlk[3])
		c1 += a0*int32(bBlk[4]) + a1*int32(bBlk[5]) + a2*int32(bBlk[6]) + a3*int32(bBlk[7])
		c2 += a0*int32(bBlk[8]) + a1*int32(bBlk[9]) + a2*int32(bBlk[10]) + a3*int32(bBlk[11])
		c3 += a0*int32(bBlk[12]) + a1*int32(bBlk[13]) + a2*int32(bBlk[14]) + a3*int32(bBlk[15])
	}

	switch nCount {
	case 4:
		_ = out[3]
		out[0], out[1], out[2], out[3] = c0, c1, c2, c3
	case 3:
		_ = out[2]
		out[0], out[1], out[2] = c0, c1, c2
	case 2:
		_ = out[1]
		out[0], out[1] = c0, c1
	case 1:
		out[0] = c0
	}
}

func quantEpilogueUniformChunk(src []int32, dst []float32, scale, bias float32, hasBias, relu bool) {
	n := len(src)
	if n == 0 {
		return
	}

	_ = src[n-1]
	_ = dst[n-1]
	if !hasBias {
		if !relu {
			i := 0
			for ; i+3 < n; i += 4 {
				dst[i] = float32(src[i]) * scale
				dst[i+1] = float32(src[i+1]) * scale
				dst[i+2] = float32(src[i+2]) * scale
				dst[i+3] = float32(src[i+3]) * scale
			}

			for ; i < n; i++ {
				dst[i] = float32(src[i]) * scale
			}

			return
		}

		for i, v := range src {
			x := float32(v) * scale
			if x < 0 {
				x = 0
			}

			dst[i] = x
		}

		return
	}

	if !relu {
		i := 0
		for ; i+3 < n; i += 4 {
			dst[i] = float32(float32(src[i])*scale) + bias
			dst[i+1] = float32(float32(src[i+1])*scale) + bias
			dst[i+2] = float32(float32(src[i+2])*scale) + bias
			dst[i+3] = float32(float32(src[i+3])*scale) + bias
		}

		for ; i < n; i++ {
			dst[i] = float32(float32(src[i])*scale) + bias
		}

		return
	}

	for i, v := range src {
		x := float32(float32(v)*scale) + bias
		if x < 0 {
			x = 0
		}

		dst[i] = x
	}
}

func packRHSPanel4x4FullSDOT(r0, r1, r2, r3, dst []int8, blockStride, fullBlocks int) {
	for jb := 0; jb < fullBlocks; jb++ {
		c := jb * 4
		d := dst[jb*blockStride : jb*blockStride+16]
		_ = d[15]
		d[0], d[1], d[2], d[3] = r0[c], r1[c], r2[c], r3[c]
		d[4], d[5], d[6], d[7] = r0[c+1], r1[c+1], r2[c+1], r3[c+1]
		d[8], d[9], d[10], d[11] = r0[c+2], r1[c+2], r2[c+2], r3[c+2]
		d[12], d[13], d[14], d[15] = r0[c+3], r1[c+3], r2[c+3], r3[c+3]
	}
}
