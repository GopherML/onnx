//go:build arm64 && !purego && !race

package onnx

//go:noescape
func gemmMicro4x4Full(a, b []int16, kc int, out []int32, ldc int, addToC bool)

//go:noescape
func gemmMicro4x8Full(a, b0, b1 []int16, kc int, out []int32, ldc int, addToC bool)

//go:noescape
func gemmMicro1x4(aRow, bPacked []int16, kDim int, out []int32, nCount int)

//go:noescape
func scanMinMaxChunk(vals []float32) (minV, maxV float32)

//go:noescape
func quantizeChunkFloat32ToUint8(xs []float32, ys []uint8, yScale, zpF32 float32)
