//go:build arm64 && !purego && !race

#include "textflag.h"

// gemmMicro4x4Full computes C[0:4, 0:4] += A_packed[0:kc, 0:4] * B_packed[0:kc, 0:4]^T
// using ARM64 NEON SMLAL/SMLAL2 (exact int16 x int16 -> int32 accumulation).
TEXT ·gemmMicro4x4Full(SB), NOSPLIT, $0-89
	MOVD a_base+0(FP), R0
	MOVD b_base+24(FP), R1
	MOVD kc+48(FP), R4
	MOVD out_base+56(FP), R2
	MOVD ldc+80(FP), R3
	MOVBU addToC+88(FP), R5
	LSL $2, R3, R3

	CBZ R4, done4x4

	CBZ R5, zero_acc4x4
	MOVD R2, R6
	VLD1 (R6), [V0.S4]
	ADD R3, R6, R6
	VLD1 (R6), [V1.S4]
	ADD R3, R6, R6
	VLD1 (R6), [V2.S4]
	ADD R3, R6, R6
	VLD1 (R6), [V3.S4]
	B loop4_check

zero_acc4x4:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop4_check:
	CMP $4, R4
	BLT loop2_check

loop4:
	VLD1.P 16(R0), [V8.H8]
	VLD1.P 16(R1), [V9.H8]
	VLD1.P 16(R0), [V10.H8]
	VLD1.P 16(R1), [V11.H8]
	WORD $0x0f482120 // smlal  v0.4s, v9.4h, v8.h[0]
	WORD $0x0f582121 // smlal  v1.4s, v9.4h, v8.h[1]
	WORD $0x0f682122 // smlal  v2.4s, v9.4h, v8.h[2]
	WORD $0x0f782123 // smlal  v3.4s, v9.4h, v8.h[3]
	WORD $0x4f482920 // smlal2 v0.4s, v9.8h, v8.h[4]
	WORD $0x4f582921 // smlal2 v1.4s, v9.8h, v8.h[5]
	WORD $0x4f682922 // smlal2 v2.4s, v9.8h, v8.h[6]
	WORD $0x4f782923 // smlal2 v3.4s, v9.8h, v8.h[7]
	WORD $0x0f4a2160 // smlal  v0.4s, v11.4h, v10.h[0]
	WORD $0x0f5a2161 // smlal  v1.4s, v11.4h, v10.h[1]
	WORD $0x0f6a2162 // smlal  v2.4s, v11.4h, v10.h[2]
	WORD $0x0f7a2163 // smlal  v3.4s, v11.4h, v10.h[3]
	WORD $0x4f4a2960 // smlal2 v0.4s, v11.8h, v10.h[4]
	WORD $0x4f5a2961 // smlal2 v1.4s, v11.8h, v10.h[5]
	WORD $0x4f6a2962 // smlal2 v2.4s, v11.8h, v10.h[6]
	WORD $0x4f7a2963 // smlal2 v3.4s, v11.8h, v10.h[7]
	SUB $4, R4, R4
	CMP $4, R4
	BGE loop4

loop2_check:
	CMP $2, R4
	BLT loop1_check
	VLD1.P 16(R0), [V8.H8]
	VLD1.P 16(R1), [V9.H8]
	WORD $0x0f482120 // smlal  v0.4s, v9.4h, v8.h[0]
	WORD $0x0f582121 // smlal  v1.4s, v9.4h, v8.h[1]
	WORD $0x0f682122 // smlal  v2.4s, v9.4h, v8.h[2]
	WORD $0x0f782123 // smlal  v3.4s, v9.4h, v8.h[3]
	WORD $0x4f482920 // smlal2 v0.4s, v9.8h, v8.h[4]
	WORD $0x4f582921 // smlal2 v1.4s, v9.8h, v8.h[5]
	WORD $0x4f682922 // smlal2 v2.4s, v9.8h, v8.h[6]
	WORD $0x4f782923 // smlal2 v3.4s, v9.8h, v8.h[7]
	SUB $2, R4, R4

loop1_check:
	CBZ R4, store4x4
	VLD1 (R0), [V8.H4]
	VLD1 (R1), [V9.H4]
	WORD $0x0f482120 // smlal v0.4s, v9.4h, v8.h[0]
	WORD $0x0f582121 // smlal v1.4s, v9.4h, v8.h[1]
	WORD $0x0f682122 // smlal v2.4s, v9.4h, v8.h[2]
	WORD $0x0f782123 // smlal v3.4s, v9.4h, v8.h[3]

store4x4:
	VST1 [V0.S4], (R2)
	ADD R3, R2, R2
	VST1 [V1.S4], (R2)
	ADD R3, R2, R2
	VST1 [V2.S4], (R2)
	ADD R3, R2, R2
	VST1 [V3.S4], (R2)

done4x4:
	RET

// gemmMicro4x8Full computes C[0:4, 0:8] += A_packed[0:kc, 0:4] * [B0, B1]^T
// using ARM64 NEON SMLAL/SMLAL2 across 8 columns at once.
TEXT ·gemmMicro4x8Full(SB), NOSPLIT, $0-113
	MOVD a_base+0(FP), R0
	MOVD b0_base+24(FP), R1
	MOVD b1_base+48(FP), R6
	MOVD kc+72(FP), R4
	MOVD out_base+80(FP), R2
	MOVD ldc+104(FP), R3
	MOVBU addToC+112(FP), R5
	LSL $2, R3, R3

	CBZ R4, done4x8

	CBZ R5, zero_acc4x8
	MOVD R2, R7
	VLD1 (R7), [V0.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V4.S4]
	ADD R3, R7, R7
	VLD1 (R7), [V1.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V5.S4]
	ADD R3, R7, R7
	VLD1 (R7), [V2.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V6.S4]
	ADD R3, R7, R7
	VLD1 (R7), [V3.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V7.S4]
	B loop4x8_2_check

zero_acc4x8:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

loop4x8_2_check:
	CMP $2, R4
	BLT loop4x8_1_check

loop4x8_2:
	VLD1.P 16(R0), [V8.H8]
	VLD1.P 16(R1), [V9.H8]
	VLD1.P 16(R6), [V10.H8]
	WORD $0x0f482120 // smlal  v0.4s, v9.4h, v8.h[0]
	WORD $0x0f582121 // smlal  v1.4s, v9.4h, v8.h[1]
	WORD $0x0f682122 // smlal  v2.4s, v9.4h, v8.h[2]
	WORD $0x0f782123 // smlal  v3.4s, v9.4h, v8.h[3]
	WORD $0x0f482144 // smlal  v4.4s, v10.4h, v8.h[0]
	WORD $0x0f582145 // smlal  v5.4s, v10.4h, v8.h[1]
	WORD $0x0f682146 // smlal  v6.4s, v10.4h, v8.h[2]
	WORD $0x0f782147 // smlal  v7.4s, v10.4h, v8.h[3]
	WORD $0x4f482920 // smlal2 v0.4s, v9.8h, v8.h[4]
	WORD $0x4f582921 // smlal2 v1.4s, v9.8h, v8.h[5]
	WORD $0x4f682922 // smlal2 v2.4s, v9.8h, v8.h[6]
	WORD $0x4f782923 // smlal2 v3.4s, v9.8h, v8.h[7]
	WORD $0x4f482944 // smlal2 v4.4s, v10.8h, v8.h[4]
	WORD $0x4f582945 // smlal2 v5.4s, v10.8h, v8.h[5]
	WORD $0x4f682946 // smlal2 v6.4s, v10.8h, v8.h[6]
	WORD $0x4f782947 // smlal2 v7.4s, v10.8h, v8.h[7]
	SUB $2, R4, R4
	CMP $2, R4
	BGE loop4x8_2

loop4x8_1_check:
	CBZ R4, store4x8
	VLD1 (R0), [V8.H4]
	VLD1 (R1), [V9.H4]
	VLD1 (R6), [V10.H4]
	WORD $0x0f482120 // smlal v0.4s, v9.4h, v8.h[0]
	WORD $0x0f582121 // smlal v1.4s, v9.4h, v8.h[1]
	WORD $0x0f682122 // smlal v2.4s, v9.4h, v8.h[2]
	WORD $0x0f782123 // smlal v3.4s, v9.4h, v8.h[3]
	WORD $0x0f482144 // smlal v4.4s, v10.4h, v8.h[0]
	WORD $0x0f582145 // smlal v5.4s, v10.4h, v8.h[1]
	WORD $0x0f682146 // smlal v6.4s, v10.4h, v8.h[2]
	WORD $0x0f782147 // smlal v7.4s, v10.4h, v8.h[3]

store4x8:
	VST1 [V0.S4], (R2)
	ADD $16, R2, R8
	VST1 [V4.S4], (R8)
	ADD R3, R2, R2
	VST1 [V1.S4], (R2)
	ADD $16, R2, R8
	VST1 [V5.S4], (R8)
	ADD R3, R2, R2
	VST1 [V2.S4], (R2)
	ADD $16, R2, R8
	VST1 [V6.S4], (R8)
	ADD R3, R2, R2
	VST1 [V3.S4], (R2)
	ADD $16, R2, R8
	VST1 [V7.S4], (R8)

done4x8:
	RET

// scanMinMaxChunk computes (min(0, min(vals)), max(0, max(vals))) using ARM64 NEON.
TEXT ·scanMinMaxChunk(SB), NOSPLIT, $0-32
	MOVD vals_base+0(FP), R0
	MOVD vals_len+8(FP), R1

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	CMP $8, R1
	BLT mm_reduce

mm_loop8:
	VLD1.P 32(R0), [V4.S4, V5.S4]
	VFMINNM V4.S4, V0.S4, V0.S4
	VFMINNM V5.S4, V1.S4, V1.S4
	VFMAXNM V4.S4, V2.S4, V2.S4
	VFMAXNM V5.S4, V3.S4, V3.S4
	SUB $8, R1, R1
	CMP $8, R1
	BGE mm_loop8

	VFMINNM V1.S4, V0.S4, V0.S4
	VFMAXNM V3.S4, V2.S4, V2.S4

mm_reduce:
	VEXT $8, V0.B16, V0.B16, V4.B16
	VFMINNM V4.S4, V0.S4, V0.S4
	VEXT $4, V0.B16, V0.B16, V4.B16
	VFMINNM V4.S4, V0.S4, V0.S4

	VEXT $8, V2.B16, V2.B16, V5.B16
	VFMAXNM V5.S4, V2.S4, V2.S4
	VEXT $4, V2.B16, V2.B16, V5.B16
	VFMAXNM V5.S4, V2.S4, V2.S4

	CBZ R1, mm_store

mm_loop1:
	FMOVS.P 4(R0), F4
	FMINNMS F4, F0, F0
	FMAXNMS F4, F2, F2
	SUB $1, R1, R1
	CBNZ R1, mm_loop1

mm_store:
	FMOVS F0, minV+24(FP)
	FMOVS F2, maxV+28(FP)
	RET

// quantizeChunkFloat32ToUint8 computes ys[i] = clamp_u8(round_to_even(xs[i]/yScale) + zpF32).
TEXT ·quantizeChunkFloat32ToUint8(SB), NOSPLIT, $0-56
	MOVD xs_base+0(FP), R0
	MOVD xs_len+8(FP), R2
	MOVD ys_base+24(FP), R1
	FMOVS yScale+48(FP), F2
	FMOVS zpF32+52(FP), F3
	VDUP V2.S[0], V2.S4
	VDUP V3.S[0], V3.S4
	MOVD $255, R5
	VDUP R5, V4.S4

	CMP $8, R2
	BLT q_loop1_check

q_loop8:
	VLD1.P 32(R0), [V0.S4, V1.S4]
	VFDIV V2.S4, V0.S4, V0.S4
	VFDIV V2.S4, V1.S4, V1.S4
	VFRINTN V0.S4, V0.S4
	VFRINTN V1.S4, V1.S4
	VFADD V3.S4, V0.S4, V0.S4
	VFADD V3.S4, V1.S4, V1.S4
	VFCVTZU V0.S4, V0.S4
	VFCVTZU V1.S4, V1.S4
	VUMIN V4.S4, V0.S4, V0.S4
	VUMIN V4.S4, V1.S4, V1.S4
	VUZP1 V1.H8, V0.H8, V0.H8
	VUZP1 V0.B16, V0.B16, V0.B16
	VST1.P [V0.B8], 8(R1)
	SUB $8, R2, R2
	CMP $8, R2
	BGE q_loop8

q_loop1_check:
	CBZ R2, q_done

q_loop1:
	FMOVS.P 4(R0), F0
	FDIVS F2, F0, F0
	VFRINTN V0.S4, V0.S4
	FADDS F3, F0, F0
	VFCVTZU V0.S4, V0.S4
	VUMIN V4.S4, V0.S4, V0.S4
	VMOV V0.B[0], R5
	MOVB.P R5, 1(R1)
	SUB $1, R2, R2
	CBNZ R2, q_loop1

q_done:
	RET

// gemmMicro1x4 computes C[0:nCount] = aRow[0:kDim] * bPacked[0:kDim, 0:4]
// for nCount in [1, 4].
TEXT ·gemmMicro1x4(SB), NOSPLIT, $0-88
	MOVD aRow_base+0(FP), R0
	MOVD bPacked_base+24(FP), R1
	MOVD kDim+48(FP), R4
	MOVD out_base+56(FP), R2
	MOVD nCount+80(FP), R3

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

	CMP $4, R4
	BLT m1_loop1_check

m1_loop4:
	VLD1.P 8(R0), [V8.H4]
	VLD1.P 16(R1), [V9.H8]
	VLD1.P 16(R1), [V10.H8]
	WORD $0x0f482120 // smlal  v0.4s, v9.4h, v8.h[0]
	WORD $0x4f582120 // smlal2 v0.4s, v9.8h, v8.h[1]
	WORD $0x0f682141 // smlal  v1.4s, v10.4h, v8.h[2]
	WORD $0x4f782141 // smlal2 v1.4s, v10.8h, v8.h[3]
	SUB $4, R4, R4
	CMP $4, R4
	BGE m1_loop4

	VADD V0.S4, V1.S4, V0.S4

m1_loop1_check:
	CBZ R4, m1_store

m1_loop1:
	MOVH.P 2(R0), R5
	VMOV R5, V8.H[0]
	VLD1.P 8(R1), [V9.H4]
	WORD $0x0f482120 // smlal v0.4s, v9.4h, v8.h[0]
	SUB $1, R4, R4
	CBNZ R4, m1_loop1

m1_store:
	CMP $4, R3
	BNE m1_store_tail
	VST1 [V0.S4], (R2)
	RET

m1_store_tail:
	CMP $1, R3
	BLT m1_done
	VMOV V0.S[0], R5
	MOVW R5, (R2)
	CMP $2, R3
	BLT m1_done
	VMOV V0.S[1], R5
	MOVW R5, 4(R2)
	CMP $3, R3
	BLT m1_done
	VMOV V0.S[2], R5
	MOVW R5, 8(R2)

m1_done:
	RET

// gemmMicro4x4SDOT computes C[0:4, 0:4] += A_packed[0:k4, 0:4, 0:4] * B_packed[0:k4, 0:4, 0:4]^T
// using ARM64 NEON SDOT (exact int8 x int8 -> int32 dot-product accumulation).
TEXT ·gemmMicro4x4SDOT(SB), NOSPLIT, $0-89
	MOVD a_base+0(FP), R0
	MOVD b_base+24(FP), R1
	MOVD k4+48(FP), R4
	MOVD out_base+56(FP), R2
	MOVD ldc+80(FP), R3
	MOVBU addToC+88(FP), R5
	LSL $2, R3, R3

	CBZ R4, sdot4x4_done

	CBZ R5, sdot4x4_zero
	MOVD R2, R6
	VLD1 (R6), [V0.S4]
	ADD R3, R6, R6
	VLD1 (R6), [V1.S4]
	ADD R3, R6, R6
	VLD1 (R6), [V2.S4]
	ADD R3, R6, R6
	VLD1 (R6), [V3.S4]
	B sdot4x4_loop2_check

sdot4x4_zero:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

sdot4x4_loop2_check:
	CMP $2, R4
	BLT sdot4x4_loop1_check

sdot4x4_loop2:
	VLD1.P 16(R0), [V8.B16]
	VLD1.P 16(R1), [V10.B16]
	VLD1.P 16(R0), [V9.B16]
	VLD1.P 16(R1), [V12.B16]
	WORD $0x4f88e140 // sdot v0.4s, v10.16b, v8.4b[0]
	WORD $0x4fa8e141 // sdot v1.4s, v10.16b, v8.4b[1]
	WORD $0x4f88e942 // sdot v2.4s, v10.16b, v8.4b[2]
	WORD $0x4fa8e943 // sdot v3.4s, v10.16b, v8.4b[3]
	WORD $0x4f89e180 // sdot v0.4s, v12.16b, v9.4b[0]
	WORD $0x4fa9e181 // sdot v1.4s, v12.16b, v9.4b[1]
	WORD $0x4f89e982 // sdot v2.4s, v12.16b, v9.4b[2]
	WORD $0x4fa9e983 // sdot v3.4s, v12.16b, v9.4b[3]
	SUB $2, R4, R4
	CMP $2, R4
	BGE sdot4x4_loop2

sdot4x4_loop1_check:
	CBZ R4, sdot4x4_store
	VLD1 (R0), [V8.B16]
	VLD1 (R1), [V10.B16]
	WORD $0x4f88e140 // sdot v0.4s, v10.16b, v8.4b[0]
	WORD $0x4fa8e141 // sdot v1.4s, v10.16b, v8.4b[1]
	WORD $0x4f88e942 // sdot v2.4s, v10.16b, v8.4b[2]
	WORD $0x4fa8e943 // sdot v3.4s, v10.16b, v8.4b[3]

sdot4x4_store:
	VST1 [V0.S4], (R2)
	ADD R3, R2, R2
	VST1 [V1.S4], (R2)
	ADD R3, R2, R2
	VST1 [V2.S4], (R2)
	ADD R3, R2, R2
	VST1 [V3.S4], (R2)

sdot4x4_done:
	RET

// gemmMicro4x8SDOT computes C[0:4, 0:8] += A_packed[0:k4] * [B0, B1]^T
// using ARM64 NEON SDOT across 8 output columns at once (256 MACs/iter).
TEXT ·gemmMicro4x8SDOT(SB), NOSPLIT, $0-113
	MOVD a_base+0(FP), R0
	MOVD b0_base+24(FP), R1
	MOVD b1_base+48(FP), R6
	MOVD k4+72(FP), R4
	MOVD out_base+80(FP), R2
	MOVD ldc+104(FP), R3
	MOVBU addToC+112(FP), R5
	LSL $2, R3, R3

	CBZ R4, sdot4x8_done

	CBZ R5, sdot4x8_zero
	MOVD R2, R7
	VLD1 (R7), [V0.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V4.S4]
	ADD R3, R7, R7
	VLD1 (R7), [V1.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V5.S4]
	ADD R3, R7, R7
	VLD1 (R7), [V2.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V6.S4]
	ADD R3, R7, R7
	VLD1 (R7), [V3.S4]
	ADD $16, R7, R8
	VLD1 (R8), [V7.S4]
	B sdot4x8_loop2_check

sdot4x8_zero:
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

sdot4x8_loop2_check:
	CMP $2, R4
	BLT sdot4x8_loop1_check

sdot4x8_loop2:
	VLD1.P 16(R0), [V8.B16]
	VLD1.P 16(R1), [V10.B16]
	VLD1.P 16(R6), [V11.B16]
	WORD $0x4f88e140 // sdot v0.4s, v10.16b, v8.4b[0]
	WORD $0x4fa8e141 // sdot v1.4s, v10.16b, v8.4b[1]
	WORD $0x4f88e942 // sdot v2.4s, v10.16b, v8.4b[2]
	WORD $0x4fa8e943 // sdot v3.4s, v10.16b, v8.4b[3]
	WORD $0x4f88e164 // sdot v4.4s, v11.16b, v8.4b[0]
	WORD $0x4fa8e165 // sdot v5.4s, v11.16b, v8.4b[1]
	WORD $0x4f88e966 // sdot v6.4s, v11.16b, v8.4b[2]
	WORD $0x4fa8e967 // sdot v7.4s, v11.16b, v8.4b[3]
	VLD1.P 16(R0), [V9.B16]
	VLD1.P 16(R1), [V12.B16]
	VLD1.P 16(R6), [V13.B16]
	WORD $0x4f89e180 // sdot v0.4s, v12.16b, v9.4b[0]
	WORD $0x4fa9e181 // sdot v1.4s, v12.16b, v9.4b[1]
	WORD $0x4f89e982 // sdot v2.4s, v12.16b, v9.4b[2]
	WORD $0x4fa9e983 // sdot v3.4s, v12.16b, v9.4b[3]
	WORD $0x4f89e1a4 // sdot v4.4s, v13.16b, v9.4b[0]
	WORD $0x4fa9e1a5 // sdot v5.4s, v13.16b, v9.4b[1]
	WORD $0x4f89e9a6 // sdot v6.4s, v13.16b, v9.4b[2]
	WORD $0x4fa9e9a7 // sdot v7.4s, v13.16b, v9.4b[3]
	SUB $2, R4, R4
	CMP $2, R4
	BGE sdot4x8_loop2

sdot4x8_loop1_check:
	CBZ R4, sdot4x8_store
	VLD1 (R0), [V8.B16]
	VLD1 (R1), [V10.B16]
	VLD1 (R6), [V11.B16]
	WORD $0x4f88e140 // sdot v0.4s, v10.16b, v8.4b[0]
	WORD $0x4fa8e141 // sdot v1.4s, v10.16b, v8.4b[1]
	WORD $0x4f88e942 // sdot v2.4s, v10.16b, v8.4b[2]
	WORD $0x4fa8e943 // sdot v3.4s, v10.16b, v8.4b[3]
	WORD $0x4f88e164 // sdot v4.4s, v11.16b, v8.4b[0]
	WORD $0x4fa8e165 // sdot v5.4s, v11.16b, v8.4b[1]
	WORD $0x4f88e966 // sdot v6.4s, v11.16b, v8.4b[2]
	WORD $0x4fa8e967 // sdot v7.4s, v11.16b, v8.4b[3]

sdot4x8_store:
	VST1 [V0.S4], (R2)
	ADD $16, R2, R8
	VST1 [V4.S4], (R8)
	ADD R3, R2, R2
	VST1 [V1.S4], (R2)
	ADD $16, R2, R8
	VST1 [V5.S4], (R8)
	ADD R3, R2, R2
	VST1 [V2.S4], (R2)
	ADD $16, R2, R8
	VST1 [V6.S4], (R8)
	ADD R3, R2, R2
	VST1 [V3.S4], (R2)
	ADD $16, R2, R8
	VST1 [V7.S4], (R8)

sdot4x8_done:
	RET

// gemmMicro1x4SDOT computes C[0:nCount] = aRow[0:k4*4] * bPacked[0:k4, 0:4, 0:4]
// for nCount in [1, 4] using ARM64 NEON SDOT.
TEXT ·gemmMicro1x4SDOT(SB), NOSPLIT, $0-88
	MOVD aRow_base+0(FP), R0
	MOVD bPacked_base+24(FP), R1
	MOVD k4+48(FP), R4
	MOVD out_base+56(FP), R2
	MOVD nCount+80(FP), R3

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

	CMP $4, R4
	BLT sdot1x4_loop1_check

sdot1x4_loop4:
	VLD1.P 16(R0), [V8.B16]
	VLD1.P 64(R1), [V9.B16, V10.B16, V11.B16, V12.B16]
	WORD $0x4f88e120 // sdot v0.4s, v9.16b, v8.4b[0]
	WORD $0x4fa8e141 // sdot v1.4s, v10.16b, v8.4b[1]
	WORD $0x4f88e960 // sdot v0.4s, v11.16b, v8.4b[2]
	WORD $0x4fa8e981 // sdot v1.4s, v12.16b, v8.4b[3]
	SUB $4, R4, R4
	CMP $4, R4
	BGE sdot1x4_loop4

	VADD V0.S4, V1.S4, V0.S4

sdot1x4_loop1_check:
	CBZ R4, sdot1x4_store

sdot1x4_loop1:
	MOVW.P 4(R0), R5
	VMOV R5, V8.S[0]
	VLD1.P 16(R1), [V9.B16]
	WORD $0x4f88e120 // sdot v0.4s, v9.16b, v8.4b[0]
	SUB $1, R4, R4
	CBNZ R4, sdot1x4_loop1

sdot1x4_store:
	CMP $4, R3
	BNE sdot1x4_store_tail
	VST1 [V0.S4], (R2)
	RET

sdot1x4_store_tail:
	CMP $1, R3
	BLT sdot1x4_done
	VMOV V0.S[0], R5
	MOVW R5, (R2)
	CMP $2, R3
	BLT sdot1x4_done
	VMOV V0.S[1], R5
	MOVW R5, 4(R2)
	CMP $3, R3
	BLT sdot1x4_done
	VMOV V0.S[2], R5
	MOVW R5, 8(R2)

sdot1x4_done:
	RET

// quantEpilogueUniformChunk converts src[i] (int32) to float32(src[i])*scale
// [+ bias] [-> max(0, v)] using ARM64 NEON.
TEXT ·quantEpilogueUniformChunk(SB), NOSPLIT, $0-58
	MOVD src_base+0(FP), R0
	MOVD src_len+8(FP), R2
	MOVD dst_base+24(FP), R1
	FMOVS scale+48(FP), F2
	FMOVS bias+52(FP), F3
	MOVBU hasBias+56(FP), R3
	MOVBU relu+57(FP), R4

	CBZ R2, ep_done

	VDUP V2.S[0], V2.S4
	VDUP V3.S[0], V3.S4
	VEOR V4.B16, V4.B16, V4.B16

	CBNZ R3, ep_has_bias

	// No bias path.
	CBNZ R4, ep_nobias_relu

	// No bias, no relu.
	CMP $8, R2
	BLT ep_nb_nr_1_check
ep_nb_nr_8:
	VLD1.P 32(R0), [V0.S4, V1.S4]
	WORD $0x4e21d800 // scvtf v0.4s, v0.4s
	WORD $0x4e21d821 // scvtf v1.4s, v1.4s
	VFMUL V2.S4, V0.S4, V0.S4
	VFMUL V2.S4, V1.S4, V1.S4
	VST1.P [V0.S4, V1.S4], 32(R1)
	SUB $8, R2, R2
	CMP $8, R2
	BGE ep_nb_nr_8
ep_nb_nr_1_check:
	CBZ R2, ep_done
ep_nb_nr_1:
	MOVW.P 4(R0), R5
	SCVTFWS R5, F0
	FMULS F2, F0, F0
	FMOVS.P F0, 4(R1)
	SUB $1, R2, R2
	CBNZ R2, ep_nb_nr_1
	RET

ep_nobias_relu:
	CMP $8, R2
	BLT ep_nb_r_1_check
ep_nb_r_8:
	VLD1.P 32(R0), [V0.S4, V1.S4]
	WORD $0x4e21d800 // scvtf v0.4s, v0.4s
	WORD $0x4e21d821 // scvtf v1.4s, v1.4s
	VFMUL V2.S4, V0.S4, V0.S4
	VFMUL V2.S4, V1.S4, V1.S4
	VFMAXNM V4.S4, V0.S4, V0.S4
	VFMAXNM V4.S4, V1.S4, V1.S4
	VST1.P [V0.S4, V1.S4], 32(R1)
	SUB $8, R2, R2
	CMP $8, R2
	BGE ep_nb_r_8
ep_nb_r_1_check:
	CBZ R2, ep_done
ep_nb_r_1:
	MOVW.P 4(R0), R5
	SCVTFWS R5, F0
	FMULS F2, F0, F0
	FMAXNMS F4, F0, F0
	FMOVS.P F0, 4(R1)
	SUB $1, R2, R2
	CBNZ R2, ep_nb_r_1
	RET

ep_has_bias:
	CBNZ R4, ep_bias_relu

	// Bias, no relu.
	CMP $8, R2
	BLT ep_b_nr_1_check
ep_b_nr_8:
	VLD1.P 32(R0), [V0.S4, V1.S4]
	WORD $0x4e21d800 // scvtf v0.4s, v0.4s
	WORD $0x4e21d821 // scvtf v1.4s, v1.4s
	VFMUL V2.S4, V0.S4, V0.S4
	VFMUL V2.S4, V1.S4, V1.S4
	VFADD V3.S4, V0.S4, V0.S4
	VFADD V3.S4, V1.S4, V1.S4
	VST1.P [V0.S4, V1.S4], 32(R1)
	SUB $8, R2, R2
	CMP $8, R2
	BGE ep_b_nr_8
ep_b_nr_1_check:
	CBZ R2, ep_done
ep_b_nr_1:
	MOVW.P 4(R0), R5
	SCVTFWS R5, F0
	FMULS F2, F0, F0
	FADDS F3, F0, F0
	FMOVS.P F0, 4(R1)
	SUB $1, R2, R2
	CBNZ R2, ep_b_nr_1
	RET

ep_bias_relu:
	CMP $8, R2
	BLT ep_b_r_1_check
ep_b_r_8:
	VLD1.P 32(R0), [V0.S4, V1.S4]
	WORD $0x4e21d800 // scvtf v0.4s, v0.4s
	WORD $0x4e21d821 // scvtf v1.4s, v1.4s
	VFMUL V2.S4, V0.S4, V0.S4
	VFMUL V2.S4, V1.S4, V1.S4
	VFADD V3.S4, V0.S4, V0.S4
	VFADD V3.S4, V1.S4, V1.S4
	VFMAXNM V4.S4, V0.S4, V0.S4
	VFMAXNM V4.S4, V1.S4, V1.S4
	VST1.P [V0.S4, V1.S4], 32(R1)
	SUB $8, R2, R2
	CMP $8, R2
	BGE ep_b_r_8
ep_b_r_1_check:
	CBZ R2, ep_done
ep_b_r_1:
	MOVW.P 4(R0), R5
	SCVTFWS R5, F0
	FMULS F2, F0, F0
	FADDS F3, F0, F0
	FMAXNMS F4, F0, F0
	FMOVS.P F0, 4(R1)
	SUB $1, R2, R2
	CBNZ R2, ep_b_r_1

ep_done:
	RET

// packRHSPanel4x4FullSDOT transposes 4 contiguous rows (r0..r3) of length
// fullBlocks*4 into dst[jb*blockStride : jb*blockStride+16] using NEON ZIP.
TEXT ·packRHSPanel4x4FullSDOT(SB), NOSPLIT, $0-136
	MOVD r0_base+0(FP), R0
	MOVD r1_base+24(FP), R1
	MOVD r2_base+48(FP), R2
	MOVD r3_base+72(FP), R3
	MOVD dst_base+96(FP), R4
	MOVD blockStride+120(FP), R5
	MOVD fullBlocks+128(FP), R6

	CMP $4, R6
	BLT pack4_tail_check

pack4_loop4:
	VLD1.P 16(R0), [V0.B16]
	VLD1.P 16(R1), [V1.B16]
	VLD1.P 16(R2), [V2.B16]
	VLD1.P 16(R3), [V3.B16]
	VZIP1 V1.B16, V0.B16, V4.B16
	VZIP2 V1.B16, V0.B16, V5.B16
	VZIP1 V3.B16, V2.B16, V6.B16
	VZIP2 V3.B16, V2.B16, V7.B16
	VZIP1 V6.H8, V4.H8, V8.H8
	VZIP2 V6.H8, V4.H8, V9.H8
	VZIP1 V7.H8, V5.H8, V10.H8
	VZIP2 V7.H8, V5.H8, V11.H8
	VST1 [V8.B16], (R4)
	ADD R5, R4, R4
	VST1 [V9.B16], (R4)
	ADD R5, R4, R4
	VST1 [V10.B16], (R4)
	ADD R5, R4, R4
	VST1 [V11.B16], (R4)
	ADD R5, R4, R4
	SUB $4, R6, R6
	CMP $4, R6
	BGE pack4_loop4

pack4_tail_check:
	CBZ R6, pack4_done

pack4_tail:
	MOVW.P 4(R0), R7
	VMOV R7, V0.S[0]
	MOVW.P 4(R1), R7
	VMOV R7, V1.S[0]
	MOVW.P 4(R2), R7
	VMOV R7, V2.S[0]
	MOVW.P 4(R3), R7
	VMOV R7, V3.S[0]
	VZIP1 V1.B8, V0.B8, V4.B8
	VZIP1 V3.B8, V2.B8, V6.B8
	VZIP1 V6.H8, V4.H8, V8.H8
	VST1 [V8.B16], (R4)
	ADD R5, R4, R4
	SUB $1, R6, R6
	CBNZ R6, pack4_tail

pack4_done:
	RET
