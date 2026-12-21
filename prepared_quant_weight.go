package onnx

import (
	"fmt"
	"math"

	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

const quantGemmTile = 4

func newPreparedMatMulQuantWeight(
	dataType DataType,
	bShape []int64,
	bU8 []uint8,
	bI8 []int8,
	bZP []int16,
) (out *preparedQuantWeight) {
	var (
		batchCount = 1
		kDim       int
		nDim       int
	)

	if len(bShape) == 1 {
		kDim = int(bShape[0])
		nDim = 1
	} else {
		for _, dim := range bShape[:len(bShape)-2] {
			batchCount *= int(dim)
		}

		kDim = int(bShape[len(bShape)-2])
		nDim = int(bShape[len(bShape)-1])
	}

	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	var w preparedQuantWeight
	w.operator = "MatMulInteger"
	w.dataType = dataType
	w.kDim = kDim
	w.nDim = nDim
	w.packedBlocks = nBlocks

	if quantHasSDOT {
		k4 := (kDim + 3) / 4
		sdotStride := nBlocks * k4 * 16
		sdotPacked := make([]int8, batchCount*sdotStride)
		colSums := make([]int32, batchCount*nDim)
		if bU8 != nil {
			packMatMulBInt8SDOT(bU8, true, batchCount, kDim, nDim, sdotPacked, colSums)
		} else {
			packMatMulBInt8SDOT(bI8, false, batchCount, kDim, nDim, sdotPacked, colSums)
		}

		effZP, hasNonZero := buildEffectiveZeroPoints(dataType, bZP)
		w.sdotValues = sdotPacked
		w.sdotSums = colSums
		w.sdotEffZP = effZP
		w.sdotHasNonZeroZP = hasNonZero
		w.sdotBlockStride = sdotStride
		return &w
	}

	batchStride := nBlocks * kDim * quantGemmTile
	packed := make([]int16, batchCount*batchStride)
	if bU8 != nil {
		packMatMulBInt16(bU8, bZP, batchCount, kDim, nDim, packed)
	} else {
		packMatMulBInt16(bI8, bZP, batchCount, kDim, nDim, packed)
	}

	w.values = packed
	w.blockStride = batchStride
	return &w
}

func newPreparedConvQuantWeight(
	dataType DataType,
	wShape []int64,
	groups int,
	wU8 []uint8,
	wI8 []int8,
	wZP []int16,
) (out *preparedQuantWeight) {
	outC := int(wShape[0])
	cPerGroup := int(wShape[1])
	kH := 1
	kW := int(wShape[2])
	if len(wShape) == 4 {
		kH = int(wShape[2])
		kW = int(wShape[3])
	}

	kDim := cPerGroup * kH * kW
	outPerGroup := outC / groups

	var (
		packed      []int16
		mBlocks     int
		groupStride int
	)

	if outPerGroup != 1 && quantHasSDOT {
		mBlocks = (outPerGroup + quantGemmTile - 1) / quantGemmTile
		k4 := (kDim + 3) / 4
		sdotStride := mBlocks * k4 * 16
		sdotPacked := make([]int8, groups*sdotStride)
		rowSums := make([]int32, outC)
		if wU8 != nil {
			packConvWInt8SDOT(wU8, true, groups, outPerGroup, kDim, sdotPacked, rowSums)
		} else {
			packConvWInt8SDOT(wI8, false, groups, outPerGroup, kDim, sdotPacked, rowSums)
		}

		effZP, hasNonZero := buildEffectiveZeroPoints(dataType, wZP)
		var w preparedQuantWeight
		w.operator = "ConvInteger"
		w.dataType = dataType
		w.sdotValues = sdotPacked
		w.sdotSums = rowSums
		w.sdotEffZP = effZP
		w.sdotHasNonZeroZP = hasNonZero
		w.sdotBlockStride = sdotStride
		w.mDim = outPerGroup
		w.kDim = kDim
		w.groups = groups
		w.packedBlocks = mBlocks
		return &w
	}

	if outPerGroup == 1 {
		packed = make([]int16, outC*kDim)
		shiftConvWFlatInt16(wU8, wI8, wZP, outC, kDim, packed)
		mBlocks = 1
		groupStride = kDim
	} else {
		mBlocks = (outPerGroup + quantGemmTile - 1) / quantGemmTile
		groupStride = mBlocks * kDim * quantGemmTile
		packed = make([]int16, groups*groupStride)
		if wU8 != nil {
			packConvWInt16(wU8, wZP, groups, outPerGroup, kDim, packed)
		} else {
			packConvWInt16(wI8, wZP, groups, outPerGroup, kDim, packed)
		}
	}

	var w preparedQuantWeight
	w.operator = "ConvInteger"
	w.dataType = dataType
	w.values = packed
	w.mDim = outPerGroup
	w.kDim = kDim
	w.groups = groups
	w.packedBlocks = mBlocks
	w.blockStride = groupStride
	w.flat = outPerGroup == 1
	return &w
}

// preparedQuantWeight stores load-time zero-point-shifted and packed int16
// (or int8 SDOT) weights for MatMulInteger and ConvInteger CPU execution.
type preparedQuantWeight struct {
	operator         string
	dataType         DataType
	values           []int16
	sdotValues       []int8
	sdotSums         []int32
	sdotEffZP        []int32
	sdotHasNonZeroZP bool
	sdotBlockStride  int
	mDim             int
	kDim             int
	nDim             int
	groups           int
	packedBlocks     int
	blockStride      int
	flat             bool
}

func packMatMulBInt16[T uint8 | int8](
	src []T,
	bZP []int16,
	batchCount, kDim, nDim int,
	dst []int16,
) {
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	batchStride := nBlocks * kDim * quantGemmTile
	matElems := kDim * nDim
	scalarZP := int16(0)
	hasScalarZP := len(bZP) == 1
	if hasScalarZP {
		scalarZP = bZP[0]
	}

	for b := 0; b < batchCount; b++ {
		srcBase := b * matElems
		dstBase := b * batchStride
		for jb := 0; jb < nBlocks; jb++ {
			nStart := jb * quantGemmTile
			nCount := min(quantGemmTile, nDim-nStart)
			dstBlock := dst[dstBase+jb*kDim*quantGemmTile:]

			var zp0, zp1, zp2, zp3 int16
			if len(bZP) > 0 {
				if hasScalarZP {
					zp0, zp1, zp2, zp3 = scalarZP, scalarZP, scalarZP, scalarZP
				} else {
					if nCount > 0 {
						zp0 = bZP[nStart]
					}

					if nCount > 1 {
						zp1 = bZP[nStart+1]
					}

					if nCount > 2 {
						zp2 = bZP[nStart+2]
					}

					if nCount > 3 {
						zp3 = bZP[nStart+3]
					}
				}
			}

			for k := 0; k < kDim; k++ {
				srcRow := src[srcBase+k*nDim+nStart:]
				dstRow := dstBlock[k*quantGemmTile : k*quantGemmTile+quantGemmTile]
				if nCount == 4 {
					_ = srcRow[3]
					_ = dstRow[3]
					dstRow[0] = int16(srcRow[0]) - zp0
					dstRow[1] = int16(srcRow[1]) - zp1
					dstRow[2] = int16(srcRow[2]) - zp2
					dstRow[3] = int16(srcRow[3]) - zp3
					continue
				}

				zps := [4]int16{zp0, zp1, zp2, zp3}
				for j := 0; j < nCount; j++ {
					dstRow[j] = int16(srcRow[j]) - zps[j]
				}

				for j := nCount; j < quantGemmTile; j++ {
					dstRow[j] = 0
				}
			}
		}
	}
}

func shiftConvWFlatInt16(
	wU8 []uint8,
	wI8 []int8,
	wZP []int16,
	outC, kDim int,
	dst []int16,
) {
	scalarZP := int16(0)
	hasScalarZP := len(wZP) == 1
	if hasScalarZP {
		scalarZP = wZP[0]
	}

	for m := 0; m < outC; m++ {
		zp := scalarZP
		if !hasScalarZP && len(wZP) > 0 {
			zp = wZP[m]
		}

		off := m * kDim
		if wU8 != nil {
			shiftSubToInt16(wU8[off:off+kDim], dst[off:off+kDim], zp)
		} else {
			shiftSubToInt16(wI8[off:off+kDim], dst[off:off+kDim], zp)
		}
	}
}

func packConvWInt16[T uint8 | int8](
	src []T,
	wZP []int16,
	groups, outPerGroup, kDim int,
	dst []int16,
) {
	mBlocks := (outPerGroup + quantGemmTile - 1) / quantGemmTile
	groupStride := mBlocks * kDim * quantGemmTile
	scalarZP := int16(0)
	hasScalarZP := len(wZP) == 1
	if hasScalarZP {
		scalarZP = wZP[0]
	}

	for g := 0; g < groups; g++ {
		gOutBase := g * outPerGroup
		dstGroup := dst[g*groupStride:]
		for mb := 0; mb < mBlocks; mb++ {
			mStart := mb * quantGemmTile
			mCount := min(quantGemmTile, outPerGroup-mStart)
			dstBlock := dstGroup[mb*kDim*quantGemmTile:]

			var zp0, zp1, zp2, zp3 int16
			if len(wZP) > 0 {
				if hasScalarZP {
					zp0, zp1, zp2, zp3 = scalarZP, scalarZP, scalarZP, scalarZP
				} else {
					if mCount > 0 {
						zp0 = wZP[gOutBase+mStart]
					}

					if mCount > 1 {
						zp1 = wZP[gOutBase+mStart+1]
					}

					if mCount > 2 {
						zp2 = wZP[gOutBase+mStart+2]
					}

					if mCount > 3 {
						zp3 = wZP[gOutBase+mStart+3]
					}
				}
			}

			r0 := (gOutBase + mStart) * kDim
			if mCount == 4 {
				r1 := r0 + kDim
				r2 := r1 + kDim
				r3 := r2 + kDim
				s0 := src[r0 : r0+kDim]
				s1 := src[r1 : r1+kDim]
				s2 := src[r2 : r2+kDim]
				s3 := src[r3 : r3+kDim]
				for k := 0; k < kDim; k++ {
					d := dstBlock[k*quantGemmTile : k*quantGemmTile+quantGemmTile]
					_ = d[3]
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
					d[i] = int16(src[(gOutBase+mStart+i)*kDim+k]) - zps[i]
				}

				for i := mCount; i < quantGemmTile; i++ {
					d[i] = 0
				}
			}
		}
	}
}

func shiftSubToInt16[T uint8 | int8](src []T, dst []int16, zp int16) {
	n := len(dst)
	if n == 0 {
		return
	}

	_ = src[n-1]
	_ = dst[n-1]
	i := 0
	for ; i+7 < n; i += 8 {
		dst[i] = int16(src[i]) - zp
		dst[i+1] = int16(src[i+1]) - zp
		dst[i+2] = int16(src[i+2]) - zp
		dst[i+3] = int16(src[i+3]) - zp
		dst[i+4] = int16(src[i+4]) - zp
		dst[i+5] = int16(src[i+5]) - zp
		dst[i+6] = int16(src[i+6]) - zp
		dst[i+7] = int16(src[i+7]) - zp
	}

	for ; i < n; i++ {
		dst[i] = int16(src[i]) - zp
	}
}

func readConstantZeroPointsInt16(zpConst *graph.Constant) (out []int16, err error) {
	if zpConst == nil {
		return nil, nil
	}

	switch zpConst.DataType() {
	case Uint8:
		vals, readErr := zpConst.Uint8Values()
		if readErr != nil {
			return nil, readErr
		}

		out = make([]int16, len(vals))
		for i, v := range vals {
			out[i] = int16(v)
		}

		return out, nil
	case Int8:
		vals, readErr := zpConst.Int8Values()
		if readErr != nil {
			return nil, readErr
		}

		out = make([]int16, len(vals))
		for i, v := range vals {
			out[i] = int16(v)
		}

		return out, nil
	default:
		return nil, fmt.Errorf("unsupported zero point dtype %v", zpConst.DataType())
	}
}

func readConstantInt8OrUint8(constant *graph.Constant) (u8 []uint8, i8 []int8, err error) {
	switch constant.DataType() {
	case Uint8:
		u8, err = constant.Uint8Values()
		return u8, nil, err
	case Int8:
		i8, err = constant.Int8Values()
		return nil, i8, err
	default:
		return nil, nil, fmt.Errorf("unsupported weight dtype %v", constant.DataType())
	}
}

func validateConvConstantZP(wType DataType, wShape []int64, zpConst *graph.Constant) (ok bool) {
	if zpConst == nil {
		return true
	}

	if zpConst.DataType() != wType {
		return false
	}

	zpShape := zpConst.Shape()
	if len(zpShape) > 1 {
		return false
	}

	if len(zpShape) == 1 && zpShape[0] != 1 && zpShape[0] != wShape[0] {
		return false
	}

	return true
}

func validateMatMulConstantZP(bType DataType, bShape []int64, nDim int64, zpConst *graph.Constant) (ok bool) {
	if zpConst == nil {
		return true
	}

	if zpConst.DataType() != bType {
		return false
	}

	return validateMatMulZPShape("b_zero_point", zpConst.Shape(), len(bShape), nDim) == nil
}

func quantConvPackedElems(step operators.Step, wShape []int64) (elems int64, ok bool) {
	if len(wShape) != 3 && len(wShape) != 4 {
		return 0, false
	}

	groups := step.CNN.Conv.Groups
	if groups <= 0 || wShape[0] <= 0 || wShape[1] <= 0 || wShape[0]%groups != 0 {
		return 0, false
	}

	if wShape[2] <= 0 || wShape[1] > math.MaxInt64/wShape[2] {
		return 0, false
	}

	kDim := wShape[1] * wShape[2]
	if len(wShape) == 4 {
		if wShape[3] <= 0 || kDim > math.MaxInt64/wShape[3] {
			return 0, false
		}

		kDim *= wShape[3]
	}

	outPerGroup := wShape[0] / groups
	if outPerGroup == 1 {
		if wShape[0] > math.MaxInt64/kDim {
			return 0, false
		}

		return wShape[0] * kDim, true
	}

	if outPerGroup > math.MaxInt64-quantGemmTile+1 {
		return 0, false
	}

	mBlocks := (outPerGroup + quantGemmTile - 1) / quantGemmTile
	if mBlocks > math.MaxInt64/quantGemmTile || kDim > math.MaxInt64/(mBlocks*quantGemmTile) {
		return 0, false
	}

	groupStride := mBlocks * kDim * quantGemmTile
	if groups > math.MaxInt64/groupStride {
		return 0, false
	}

	return groups * groupStride, true
}

func quantMatMulPackedElems(bShape []int64) (elems int64, nDim int64, ok bool) {
	if len(bShape) == 0 {
		return 0, 0, false
	}

	var (
		batchCount int64 = 1
		kDim       int64
	)

	if len(bShape) == 1 {
		kDim = bShape[0]
		nDim = 1
	} else {
		for _, dim := range bShape[:len(bShape)-2] {
			if dim <= 0 || batchCount > math.MaxInt64/dim {
				return 0, 0, false
			}

			batchCount *= dim
		}

		kDim = bShape[len(bShape)-2]
		nDim = bShape[len(bShape)-1]
	}

	if kDim <= 0 || nDim <= 0 || nDim > math.MaxInt64-quantGemmTile+1 {
		return 0, 0, false
	}

	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	if nBlocks > math.MaxInt64/quantGemmTile || kDim > math.MaxInt64/(nBlocks*quantGemmTile) {
		return 0, 0, false
	}

	batchStride := nBlocks * kDim * quantGemmTile
	if batchCount > math.MaxInt64/batchStride {
		return 0, 0, false
	}

	return batchCount * batchStride, nDim, true
}
