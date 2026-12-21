package onnx

import (
	"context"
	"math"
	"testing"
)

func refMatMulInt32(
	aU8 []uint8, aI8 []int8, aZP []int16,
	bU8 []uint8, bI8 []int8, bZP []int16,
	m, k, n int,
) (out []int32) {
	out = make([]int32, m*n)
	for i := 0; i < m; i++ {
		var az int32
		if len(aZP) == 1 {
			az = int32(aZP[0])
		} else if len(aZP) > 1 {
			az = int32(aZP[i])
		}

		for j := 0; j < n; j++ {
			var bz int32
			if len(bZP) == 1 {
				bz = int32(bZP[0])
			} else if len(bZP) > 1 {
				bz = int32(bZP[j])
			}

			var acc int32
			for kk := 0; kk < k; kk++ {
				var av, bv int32
				if aU8 != nil {
					av = int32(aU8[i*k+kk])
				} else {
					av = int32(aI8[i*k+kk])
				}

				if bU8 != nil {
					bv = int32(bU8[kk*n+j])
				} else {
					bv = int32(bI8[kk*n+j])
				}

				acc += (av - az) * (bv - bz)
			}

			out[i*n+j] = acc
		}
	}

	return out
}

func refConvInt32(
	xU8 []uint8, xI8 []int8, xZP int16,
	wU8 []uint8, wI8 []int8, wZP []int16,
	nBatch, inC, outC, groups int,
	inH, inW, kH, kW, outH, outW int,
	strideH, strideW, dilH, dilW, padTop, padLeft int,
) (out []int32) {
	cPerGroup := inC / groups
	outPerGroup := outC / groups
	out = make([]int32, nBatch*outC*outH*outW)
	xz := int32(xZP)

	for n := 0; n < nBatch; n++ {
		for g := 0; g < groups; g++ {
			for om := 0; om < outPerGroup; om++ {
				oc := g*outPerGroup + om
				var wz int32
				if len(wZP) == 1 {
					wz = int32(wZP[0])
				} else if len(wZP) > 1 {
					wz = int32(wZP[oc])
				}

				for oh := 0; oh < outH; oh++ {
					for ow := 0; ow < outW; ow++ {
						var acc int32
						for ic := 0; ic < cPerGroup; ic++ {
							cIdx := g*cPerGroup + ic
							for kh := 0; kh < kH; kh++ {
								ih := oh*strideH + kh*dilH - padTop
								if ih < 0 || ih >= inH {
									continue
								}

								for kw := 0; kw < kW; kw++ {
									iw := ow*strideW + kw*dilW - padLeft
									if iw < 0 || iw >= inW {
										continue
									}

									xIdx := ((n*inC+cIdx)*inH+ih)*inW + iw
									wIdx := ((oc*cPerGroup+ic)*kH+kh)*kW + kw
									var xv, wv int32
									if xU8 != nil {
										xv = int32(xU8[xIdx])
									} else {
										xv = int32(xI8[xIdx])
									}

									if wU8 != nil {
										wv = int32(wU8[wIdx])
									} else {
										wv = int32(wI8[wIdx])
									}

									acc += (xv - xz) * (wv - wz)
								}
							}
						}

						out[((n*outC+oc)*outH+oh)*outW+ow] = acc
					}
				}
			}
		}
	}

	return out
}

func makeDeterministicU8(n int, seed int) (out []uint8) {
	out = make([]uint8, n)
	for i := range out {
		out[i] = uint8((i*37 + seed*13 + 7) & 0xff)
	}

	return out
}

func makeDeterministicI8(n int, seed int) (out []int8) {
	out = make([]int8, n)
	for i := range out {
		out[i] = int8(((i*41 + seed*17 + 11) & 0xff) - 128)
	}

	return out
}

func buildSDOTMatMulWeight(
	bType DataType,
	batchCount, kDim, nDim int,
	bU8 []uint8, bI8 []int8, bZP []int16,
) (out *preparedQuantWeight) {
	nBlocks := (nDim + quantGemmTile - 1) / quantGemmTile
	k4 := (kDim + 3) / 4
	sdotStride := nBlocks * k4 * 16
	sdotPacked := make([]int8, batchCount*sdotStride)
	colSums := make([]int32, batchCount*nDim)
	if bU8 != nil {
		packMatMulBInt8SDOT(bU8, true, batchCount, kDim, nDim, sdotPacked, colSums)
	} else {
		packMatMulBInt8SDOT(bI8, false, batchCount, kDim, nDim, sdotPacked, colSums)
	}

	effZP, hasNonZero := buildEffectiveZeroPoints(bType, bZP)
	var w preparedQuantWeight
	w.operator = "MatMulInteger"
	w.dataType = bType
	w.sdotValues = sdotPacked
	w.sdotSums = colSums
	w.sdotEffZP = effZP
	w.sdotHasNonZeroZP = hasNonZero
	w.sdotBlockStride = sdotStride
	w.kDim = kDim
	w.nDim = nDim
	w.packedBlocks = nBlocks
	return &w
}

func buildSDOTConvWeight(
	wType DataType,
	groups, outPerGroup, kDim int,
	wU8 []uint8, wI8 []int8, wZP []int16,
) (out *preparedQuantWeight) {
	outC := groups * outPerGroup
	mBlocks := (outPerGroup + quantGemmTile - 1) / quantGemmTile
	k4 := (kDim + 3) / 4
	sdotStride := mBlocks * k4 * 16
	sdotPacked := make([]int8, groups*sdotStride)
	rowSums := make([]int32, outC)
	if wU8 != nil {
		packConvWInt8SDOT(wU8, true, groups, outPerGroup, kDim, sdotPacked, rowSums)
	} else {
		packConvWInt8SDOT(wI8, false, groups, outPerGroup, kDim, sdotPacked, rowSums)
	}

	effZP, hasNonZero := buildEffectiveZeroPoints(wType, wZP)
	var w preparedQuantWeight
	w.operator = "ConvInteger"
	w.dataType = wType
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

func Test_SDOT_MatMulInteger_Parity(t *testing.T) {
	type testcase struct {
		name      string
		aType     DataType
		bType     DataType
		batch     int
		broadcast bool
		m, k, n   int
		aZP       []int16
		bZP       []int16
		perRowAZP bool
		perColBZP bool
	}

	tests := []testcase{
		{name: "u8xi8_k1_m1_n1", aType: Uint8, bType: Int8, batch: 1, m: 1, k: 1, n: 1, aZP: []int16{128}, bZP: []int16{0}},
		{name: "u8xi8_k3_m1_n7", aType: Uint8, bType: Int8, batch: 1, m: 1, k: 3, n: 7, aZP: []int16{0}, bZP: []int16{0}},
		{name: "u8xi8_k5_m3_n5_zp255", aType: Uint8, bType: Int8, batch: 1, m: 3, k: 5, n: 5, aZP: []int16{255}, bZP: []int16{-128}},
		{name: "u8xu8_k7_m5_n9_zp128", aType: Uint8, bType: Uint8, batch: 1, m: 5, k: 7, n: 9, aZP: []int16{73}, bZP: []int16{128}},
		{name: "u8xu8_k15_m4_n8_percol", aType: Uint8, bType: Uint8, batch: 1, m: 4, k: 15, n: 8, aZP: []int16{200}, perColBZP: true},
		{name: "i8xi8_k17_m7_n17_perrow_percol", aType: Int8, bType: Int8, batch: 1, m: 7, k: 17, n: 17, perRowAZP: true, perColBZP: true},
		{name: "u8xi8_k65_m9_n35_sym", aType: Uint8, bType: Int8, batch: 1, m: 9, k: 65, n: 35, aZP: []int16{111}, bZP: []int16{0}},
		{name: "u8xi8_k520_multi_kc", aType: Uint8, bType: Int8, batch: 1, m: 5, k: 520, n: 13, aZP: []int16{95}, bZP: []int16{12}},
		{name: "batched_broadcast_flatten", aType: Uint8, bType: Int8, batch: 3, broadcast: true, m: 5, k: 19, n: 11, aZP: []int16{140}, bZP: []int16{0}},
		{name: "batched_nonbroadcast", aType: Uint8, bType: Uint8, batch: 2, broadcast: false, m: 6, k: 13, n: 10, aZP: []int16{64}, bZP: []int16{192}},
		{name: "parallel_n_major", aType: Uint8, bType: Int8, batch: 1, m: 64, k: 257, n: 260, aZP: []int16{127}, bZP: []int16{0}},
		{name: "parallel_m_major", aType: Uint8, bType: Uint8, batch: 1, m: 260, k: 257, n: 64, aZP: []int16{100}, bZP: []int16{150}},
	}

	ctx := context.Background()
	for idx, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bBatches := tt.batch
			if tt.broadcast {
				bBatches = 1
			}

			var (
				aU8 []uint8
				aI8 []int8
				bU8 []uint8
				bI8 []int8
			)

			if tt.aType == Uint8 {
				aU8 = makeDeterministicU8(tt.batch*tt.m*tt.k, idx+1)
			} else {
				aI8 = makeDeterministicI8(tt.batch*tt.m*tt.k, idx+1)
			}

			if tt.bType == Uint8 {
				bU8 = makeDeterministicU8(bBatches*tt.k*tt.n, idx+101)
			} else {
				bI8 = makeDeterministicI8(bBatches*tt.k*tt.n, idx+101)
			}

			aZP := tt.aZP
			if tt.perRowAZP {
				aZP = make([]int16, tt.m)
				for i := range aZP {
					if tt.aType == Uint8 {
						aZP[i] = int16((i*29 + 13) % 256)
					} else {
						aZP[i] = int16((i*29+13)%256 - 128)
					}
				}
			}

			bZP := tt.bZP
			if tt.perColBZP {
				bZP = make([]int16, tt.n)
				for j := range bZP {
					if tt.bType == Uint8 {
						bZP[j] = int16((j*31 + 17) % 256)
					} else {
						bZP[j] = int16((j*31+17)%256 - 128)
					}
				}
			}

			prepared := buildSDOTMatMulWeight(tt.bType, bBatches, tt.k, tt.n, bU8, bI8, bZP)

			var (
				outBatch []int64
				aStrides []int
				bStrides []int
			)

			if tt.batch > 1 {
				outBatch = []int64{int64(tt.batch)}
				aStrides = []int{1}
				if tt.broadcast {
					bStrides = []int{0}
				} else {
					bStrides = []int{1}
				}
			}

			gotI32 := make([]int32, tt.batch*tt.m*tt.n)
			if err := runPreparedMatMulIntegerSDOT(
				ctx, aU8, aI8, aZP, prepared,
				tt.batch, outBatch, aStrides, bStrides,
				tt.m, tt.k, tt.n, gotI32,
			); err != nil {
				t.Fatalf("runPreparedMatMulIntegerSDOT failed: %v", err)
			}

			wantI32 := make([]int32, tt.batch*tt.m*tt.n)
			for b := 0; b < tt.batch; b++ {
				bIdx := b
				if tt.broadcast {
					bIdx = 0
				}

				var (
					aSliceU8 []uint8
					aSliceI8 []int8
					bSliceU8 []uint8
					bSliceI8 []int8
				)

				if aU8 != nil {
					aSliceU8 = aU8[b*tt.m*tt.k : (b+1)*tt.m*tt.k]
				} else {
					aSliceI8 = aI8[b*tt.m*tt.k : (b+1)*tt.m*tt.k]
				}

				if bU8 != nil {
					bSliceU8 = bU8[bIdx*tt.k*tt.n : (bIdx+1)*tt.k*tt.n]
				} else {
					bSliceI8 = bI8[bIdx*tt.k*tt.n : (bIdx+1)*tt.k*tt.n]
				}

				ref := refMatMulInt32(aSliceU8, aSliceI8, aZP, bSliceU8, bSliceI8, bZP, tt.m, tt.k, tt.n)
				copy(wantI32[b*tt.m*tt.n:], ref)
			}

			for i := range wantI32 {
				if gotI32[i] != wantI32[i] {
					t.Fatalf("int32 mismatch at %d: got %d, want %d", i, gotI32[i], wantI32[i])
				}
			}

			// Verify fused epilogue path produces bit-exact float32 parity.
			scales := make([]float32, tt.n)
			biases := make([]float32, tt.n)
			for j := range scales {
				scales[j] = 0.005 * float32(j%7+1)
				biases[j] = float32(j%5) - 2.0
			}

			ep := &quantEpilogue{
				scale:   scales,
				bias:    biases,
				hasBias: true,
				relu:    idx%2 == 0,
				perRow:  false,
			}

			gotF32 := make([]float32, tt.batch*tt.m*tt.n)
			if err := runPreparedMatMulIntegerSDOTEpilogue(
				ctx, aU8, aI8, aZP, prepared,
				tt.batch, outBatch, aStrides, bStrides,
				tt.m, tt.k, tt.n, gotF32, ep,
			); err != nil {
				t.Fatalf("runPreparedMatMulIntegerSDOTEpilogue failed: %v", err)
			}

			wantF32 := make([]float32, tt.batch*tt.m*tt.n)
			for r := 0; r < tt.batch*tt.m; r++ {
				ep.applyRowPerCol(wantI32[r*tt.n:(r+1)*tt.n], wantF32[r*tt.n:(r+1)*tt.n], 0)
			}

			for i := range wantF32 {
				if gotF32[i] != wantF32[i] {
					t.Fatalf("float32 mismatch at %d: got %v, want %v", i, gotF32[i], wantF32[i])
				}
			}
		})
	}
}

func Test_SDOT_ConvInteger_Parity(t *testing.T) {
	type testcase struct {
		name                string
		xType               DataType
		wType               DataType
		nBatch, inC, outC   int
		groups              int
		inH, inW, kH, kW    int
		strideH, strideW    int
		dilH, dilW          int
		padTop, padLeft     int
		padBottom, padRight int
		xZP                 int16
		wZP                 []int16
		perChanWZP          bool
	}

	tests := []testcase{
		{
			name: "1x1_pointwise_u8xi8_k3", xType: Uint8, wType: Int8,
			nBatch: 1, inC: 3, outC: 5, groups: 1, inH: 4, inW: 5, kH: 1, kW: 1,
			strideH: 1, strideW: 1, dilH: 1, dilW: 1, xZP: 128, wZP: []int16{0},
		},
		{
			name: "3x3_padded_u8xi8_nonzero_xzp", xType: Uint8, wType: Int8,
			nBatch: 1, inC: 3, outC: 7, groups: 1, inH: 5, inW: 6, kH: 3, kW: 3,
			strideH: 1, strideW: 1, dilH: 1, dilW: 1, padTop: 1, padLeft: 1, padBottom: 1, padRight: 1,
			xZP: 73, wZP: []int16{0},
		},
		{
			name: "3x3_padded_strided_u8xu8_perchan_wzp", xType: Uint8, wType: Uint8,
			nBatch: 2, inC: 4, outC: 6, groups: 1, inH: 7, inW: 7, kH: 3, kW: 3,
			strideH: 2, strideW: 2, dilH: 1, dilW: 1, padTop: 1, padLeft: 1, padBottom: 1, padRight: 1,
			xZP: 255, perChanWZP: true,
		},
		{
			name: "grouped_dilated_i8xi8", xType: Int8, wType: Int8,
			nBatch: 1, inC: 6, outC: 10, groups: 2, inH: 6, inW: 6, kH: 2, kW: 2,
			strideH: 1, strideW: 1, dilH: 2, dilW: 2, padTop: 1, padLeft: 1, padBottom: 1, padRight: 1,
			xZP: -45, wZP: []int16{19},
		},
		{
			name: "multi_kc_over_256", xType: Uint8, wType: Int8,
			nBatch: 1, inC: 31, outC: 9, groups: 1, inH: 4, inW: 4, kH: 3, kW: 3,
			strideH: 1, strideW: 1, dilH: 1, dilW: 1, padTop: 1, padLeft: 1, padBottom: 1, padRight: 1,
			xZP: 99, wZP: []int16{-12},
		},
		{
			name: "parallel_large_spatial", xType: Uint8, wType: Int8,
			nBatch: 1, inC: 16, outC: 32, groups: 1, inH: 24, inW: 24, kH: 3, kW: 3,
			strideH: 1, strideW: 1, dilH: 1, dilW: 1, padTop: 1, padLeft: 1, padBottom: 1, padRight: 1,
			xZP: 120, wZP: []int16{0},
		},
		{
			name: "parallel_small_spatial_m_blocks", xType: Uint8, wType: Uint8,
			nBatch: 1, inC: 128, outC: 64, groups: 1, inH: 7, inW: 7, kH: 3, kW: 3,
			strideH: 1, strideW: 1, dilH: 1, dilW: 1, padTop: 1, padLeft: 1, padBottom: 1, padRight: 1,
			xZP: 80, wZP: []int16{140},
		},
	}

	ctx := context.Background()
	for idx, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cPerGroup := tt.inC / tt.groups
			outPerGroup := tt.outC / tt.groups
			kDim := cPerGroup * tt.kH * tt.kW
			effKH := (tt.kH-1)*tt.dilH + 1
			effKW := (tt.kW-1)*tt.dilW + 1
			outH := (tt.inH+tt.padTop+tt.padBottom-effKH)/tt.strideH + 1
			outW := (tt.inW+tt.padLeft+tt.padRight-effKW)/tt.strideW + 1
			isPointwise := tt.kH == 1 && tt.kW == 1 && tt.strideH == 1 && tt.strideW == 1 && tt.padTop == 0 && tt.padLeft == 0 && tt.padBottom == 0 && tt.padRight == 0

			var (
				xU8 []uint8
				xI8 []int8
				wU8 []uint8
				wI8 []int8
			)

			if tt.xType == Uint8 {
				xU8 = makeDeterministicU8(tt.nBatch*tt.inC*tt.inH*tt.inW, idx+1)
			} else {
				xI8 = makeDeterministicI8(tt.nBatch*tt.inC*tt.inH*tt.inW, idx+1)
			}

			if tt.wType == Uint8 {
				wU8 = makeDeterministicU8(tt.outC*kDim, idx+51)
			} else {
				wI8 = makeDeterministicI8(tt.outC*kDim, idx+51)
			}

			wZP := tt.wZP
			if tt.perChanWZP {
				wZP = make([]int16, tt.outC)
				for c := range wZP {
					if tt.wType == Uint8 {
						wZP[c] = int16((c*37 + 9) % 256)
					} else {
						wZP[c] = int16((c*37+9)%256 - 128)
					}
				}
			}

			prepared := buildSDOTConvWeight(tt.wType, tt.groups, outPerGroup, kDim, wU8, wI8, wZP)

			gotI32 := make([]int32, tt.nBatch*tt.outC*outH*outW)
			if err := runPreparedConvIntegerSDOT(
				ctx, xU8, xI8, tt.xZP, tt.xType, prepared,
				tt.nBatch, tt.inC, tt.outC, cPerGroup, outPerGroup, tt.groups,
				tt.inH, tt.inW, tt.kH, tt.kW, outH, outW,
				tt.strideH, tt.strideW, tt.dilH, tt.dilW, tt.padTop, tt.padLeft,
				isPointwise, gotI32,
			); err != nil {
				t.Fatalf("runPreparedConvIntegerSDOT failed: %v", err)
			}

			wantI32 := refConvInt32(
				xU8, xI8, tt.xZP, wU8, wI8, wZP,
				tt.nBatch, tt.inC, tt.outC, tt.groups,
				tt.inH, tt.inW, tt.kH, tt.kW, outH, outW,
				tt.strideH, tt.strideW, tt.dilH, tt.dilW, tt.padTop, tt.padLeft,
			)

			for i := range wantI32 {
				if gotI32[i] != wantI32[i] {
					t.Fatalf("int32 mismatch at %d: got %d, want %d", i, gotI32[i], wantI32[i])
				}
			}

			scales := make([]float32, tt.outC)
			biases := make([]float32, tt.outC)
			for c := range scales {
				scales[c] = 0.0025 * float32(c%5+1)
				biases[c] = float32(c%7) - 3.0
			}

			ep := &quantEpilogue{
				scale:   scales,
				bias:    biases,
				hasBias: true,
				relu:    idx%2 == 1,
				perRow:  true,
			}

			gotF32 := make([]float32, len(wantI32))
			if err := runPreparedConvIntegerSDOTEpilogue(
				ctx, xU8, xI8, tt.xZP, tt.xType, prepared,
				tt.nBatch, tt.inC, tt.outC, cPerGroup, outPerGroup, tt.groups,
				tt.inH, tt.inW, tt.kH, tt.kW, outH, outW,
				tt.strideH, tt.strideW, tt.dilH, tt.dilW, tt.padTop, tt.padLeft,
				isPointwise, gotF32, ep,
			); err != nil {
				t.Fatalf("runPreparedConvIntegerSDOTEpilogue failed: %v", err)
			}

			outSpatial := outH * outW
			wantF32 := make([]float32, len(wantI32))
			for n := 0; n < tt.nBatch; n++ {
				for c := 0; c < tt.outC; c++ {
					off := (n*tt.outC + c) * outSpatial
					ep.applyRowUniform(wantI32[off:off+outSpatial], wantF32[off:off+outSpatial], c)
				}
			}

			for i := range wantF32 {
				if gotF32[i] != wantF32[i] {
					t.Fatalf("float32 mismatch at %d: got %v, want %v", i, gotF32[i], wantF32[i])
				}
			}
		})
	}
}

func Test_quantEpilogueUniformChunk_Parity(t *testing.T) {
	lengths := []int{0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33}
	for _, n := range lengths {
		src := make([]int32, n)
		for i := range src {
			src[i] = int32((i*73)%200 - 100)
		}

		for _, hasBias := range []bool{false, true} {
			for _, relu := range []bool{false, true} {
				got := make([]float32, n)
				scale := float32(0.125)
				bias := float32(-0.75)
				quantEpilogueUniformChunk(src, got, scale, bias, hasBias, relu)
				for i, v := range src {
					want := float32(v) * scale
					if hasBias {
						want = float32(want) + bias
					}

					if relu && want < 0 {
						want = 0
					}

					if math.Abs(float64(got[i]-want)) != 0 {
						t.Fatalf("n=%d hasBias=%v relu=%v i=%d: got %v, want %v", n, hasBias, relu, i, got[i], want)
					}
				}
			}
		}
	}
}

func Test_packRHSPanel4x4FullSDOT_Parity(t *testing.T) {
	for _, fullBlocks := range []int{1, 2, 3, 4, 5, 8, 9} {
		cols := fullBlocks * 4
		r0 := makeDeterministicI8(cols, 1)
		r1 := makeDeterministicI8(cols, 2)
		r2 := makeDeterministicI8(cols, 3)
		r3 := makeDeterministicI8(cols, 4)

		const blockStride = 32
		got := make([]int8, fullBlocks*blockStride)
		packRHSPanel4x4FullSDOT(r0, r1, r2, r3, got, blockStride, fullBlocks)

		for jb := 0; jb < fullBlocks; jb++ {
			c := jb * 4
			d := got[jb*blockStride : jb*blockStride+16]
			want := [16]int8{
				r0[c], r1[c], r2[c], r3[c],
				r0[c+1], r1[c+1], r2[c+1], r3[c+1],
				r0[c+2], r1[c+2], r2[c+2], r3[c+2],
				r0[c+3], r1[c+3], r2[c+3], r3[c+3],
			}
			for i := 0; i < 16; i++ {
				if d[i] != want[i] {
					t.Fatalf("fullBlocks=%d jb=%d i=%d: got %d, want %d", fullBlocks, jb, i, d[i], want[i])
				}
			}
		}
	}
}
