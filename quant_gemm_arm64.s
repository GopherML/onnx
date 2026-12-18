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
