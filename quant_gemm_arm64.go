//go:build arm64 && !purego && !race

package onnx

import (
	"runtime"

	"golang.org/x/sys/cpu"
)

var quantHasSDOT = runtime.GOOS == "darwin" || cpu.ARM64.HasASIMDDP

//go:noescape
func gemmMicro4x4Full(a, b []int16, kc int, out []int32, ldc int, addToC bool)

//go:noescape
func gemmMicro4x8Full(a, b0, b1 []int16, kc int, out []int32, ldc int, addToC bool)

//go:noescape
func gemmMicro1x4(aRow, bPacked []int16, kDim int, out []int32, nCount int)

//go:noescape
func gemmMicro4x4SDOT(a, b []int8, k4 int, out []int32, ldc int, addToC bool)

//go:noescape
func gemmMicro4x8SDOT(a, b0, b1 []int8, k4 int, out []int32, ldc int, addToC bool)

//go:noescape
func gemmMicro1x4SDOT(aRow, bPacked []int8, k4 int, out []int32, nCount int)

//go:noescape
func scanMinMaxChunk(vals []float32) (minV, maxV float32)

//go:noescape
func quantizeChunkFloat32ToUint8(xs []float32, ys []uint8, yScale, zpF32 float32)

//go:noescape
func quantEpilogueUniformChunk(src []int32, dst []float32, scale, bias float32, hasBias, relu bool)

//go:noescape
func packRHSPanel4x4FullSDOT(r0, r1, r2, r3, dst []int8, blockStride, fullBlocks int)
