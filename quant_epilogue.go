package onnx

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
)

func newQuantEpilogue(
	operator string,
	outShape []int64,
	rightVector bool,
	scaleTensor *tensor.Tensor,
	biasTensor *tensor.Tensor,
	hasRelu bool,
) (out *quantEpilogue, ok bool, err error) {
	if scaleTensor == nil || scaleTensor.DataType() != Float32 {
		return nil, false, nil
	}

	scaleScalar, scaleOK := matchQuantEpilogueShape(operator, outShape, rightVector, scaleTensor.Shape())
	if !scaleOK {
		return nil, false, nil
	}

	var (
		biasScalar bool
		hasBias    bool
	)

	if biasTensor != nil {
		if biasTensor.DataType() != Float32 {
			return nil, false, nil
		}

		var biasOK bool
		biasScalar, biasOK = matchQuantEpilogueShape(operator, outShape, rightVector, biasTensor.Shape())
		if !biasOK {
			return nil, false, nil
		}

		hasBias = true
	}

	var ep quantEpilogue
	if ep.scale, err = scaleTensor.Float32Values(); err != nil {
		return nil, false, fmt.Errorf("read quantized epilogue scale: %w", err)
	}

	if len(ep.scale) == 0 {
		return nil, false, nil
	}

	if hasBias {
		if ep.bias, err = biasTensor.Float32Values(); err != nil {
			return nil, false, fmt.Errorf("read quantized epilogue bias: %w", err)
		}

		if len(ep.bias) == 0 {
			return nil, false, nil
		}
	}

	ep.scaleScalar = scaleScalar || len(ep.scale) == 1
	ep.biasScalar = biasScalar || len(ep.bias) == 1
	ep.hasBias = hasBias
	ep.relu = hasRelu
	ep.perRow = operator == "ConvInteger"
	return &ep, true, nil
}

// quantEpilogue holds validated CPU post-op epilogue parameters fused onto
// ConvInteger or MatMulInteger: float32(acc) * scale [+ bias] [-> Relu].
type quantEpilogue struct {
	scale       []float32
	bias        []float32
	scaleScalar bool
	biasScalar  bool
	hasBias     bool
	relu        bool
	perRow      bool
}

func (e *quantEpilogue) sliceRows(offset, count int) (out quantEpilogue) {
	out = *e
	if !e.scaleScalar {
		out.scale = e.scale[offset : offset+count]
	}

	if e.hasBias && !e.biasScalar {
		out.bias = e.bias[offset : offset+count]
	}

	return out
}

func (e *quantEpilogue) applyRowUniform(src []int32, dst []float32, row int) {
	n := len(src)
	if n == 0 {
		return
	}

	s := e.scale[0]
	if !e.scaleScalar {
		s = e.scale[row]
	}

	_ = src[n-1]
	_ = dst[n-1]

	if !e.hasBias {
		if !e.relu {
			i := 0
			for ; i+3 < n; i += 4 {
				dst[i] = float32(src[i]) * s
				dst[i+1] = float32(src[i+1]) * s
				dst[i+2] = float32(src[i+2]) * s
				dst[i+3] = float32(src[i+3]) * s
			}

			for ; i < n; i++ {
				dst[i] = float32(src[i]) * s
			}

			return
		}

		i := 0
		for ; i+3 < n; i += 4 {
			v0 := float32(src[i]) * s
			v1 := float32(src[i+1]) * s
			v2 := float32(src[i+2]) * s
			v3 := float32(src[i+3]) * s
			if v0 < 0 {
				v0 = 0
			}

			if v1 < 0 {
				v1 = 0
			}

			if v2 < 0 {
				v2 = 0
			}

			if v3 < 0 {
				v3 = 0
			}

			dst[i], dst[i+1], dst[i+2], dst[i+3] = v0, v1, v2, v3
		}

		for ; i < n; i++ {
			v := float32(src[i]) * s
			if v < 0 {
				v = 0
			}

			dst[i] = v
		}

		return
	}

	b := e.bias[0]
	if !e.biasScalar {
		b = e.bias[row]
	}

	if !e.relu {
		i := 0
		for ; i+3 < n; i += 4 {
			dst[i] = float32(float32(src[i])*s) + b
			dst[i+1] = float32(float32(src[i+1])*s) + b
			dst[i+2] = float32(float32(src[i+2])*s) + b
			dst[i+3] = float32(float32(src[i+3])*s) + b
		}

		for ; i < n; i++ {
			dst[i] = float32(float32(src[i])*s) + b
		}

		return
	}

	i := 0
	for ; i+3 < n; i += 4 {
		v0 := float32(float32(src[i])*s) + b
		v1 := float32(float32(src[i+1])*s) + b
		v2 := float32(float32(src[i+2])*s) + b
		v3 := float32(float32(src[i+3])*s) + b
		if v0 < 0 {
			v0 = 0
		}

		if v1 < 0 {
			v1 = 0
		}

		if v2 < 0 {
			v2 = 0
		}

		if v3 < 0 {
			v3 = 0
		}

		dst[i], dst[i+1], dst[i+2], dst[i+3] = v0, v1, v2, v3
	}

	for ; i < n; i++ {
		v := float32(float32(src[i])*s) + b
		if v < 0 {
			v = 0
		}

		dst[i] = v
	}
}

func (e *quantEpilogue) applyRowPerCol(src []int32, dst []float32, colStart int) {
	n := len(src)
	if n == 0 {
		return
	}

	_ = src[n-1]
	_ = dst[n-1]

	if e.scaleScalar {
		s := e.scale[0]
		if !e.hasBias {
			if !e.relu {
				for i, v := range src {
					dst[i] = float32(v) * s
				}

				return
			}

			for i, v := range src {
				x := float32(v) * s
				if x < 0 {
					x = 0
				}

				dst[i] = x
			}

			return
		}

		if e.biasScalar {
			b := e.bias[0]
			if !e.relu {
				for i, v := range src {
					dst[i] = float32(float32(v)*s) + b
				}

				return
			}

			for i, v := range src {
				x := float32(float32(v)*s) + b
				if x < 0 {
					x = 0
				}

				dst[i] = x
			}

			return
		}

		bi := e.bias[colStart : colStart+n]
		_ = bi[n-1]
		if !e.relu {
			for i, v := range src {
				dst[i] = float32(float32(v)*s) + bi[i]
			}

			return
		}

		for i, v := range src {
			x := float32(float32(v)*s) + bi[i]
			if x < 0 {
				x = 0
			}

			dst[i] = x
		}

		return
	}

	sc := e.scale[colStart : colStart+n]
	_ = sc[n-1]
	if !e.hasBias {
		if !e.relu {
			for i, v := range src {
				dst[i] = float32(v) * sc[i]
			}

			return
		}

		for i, v := range src {
			x := float32(v) * sc[i]
			if x < 0 {
				x = 0
			}

			dst[i] = x
		}

		return
	}

	if e.biasScalar {
		b := e.bias[0]
		if !e.relu {
			for i, v := range src {
				dst[i] = float32(float32(v)*sc[i]) + b
			}

			return
		}

		for i, v := range src {
			x := float32(float32(v)*sc[i]) + b
			if x < 0 {
				x = 0
			}

			dst[i] = x
		}

		return
	}

	bi := e.bias[colStart : colStart+n]
	_ = bi[n-1]
	if !e.relu {
		i := 0
		for ; i+3 < n; i += 4 {
			dst[i] = float32(float32(src[i])*sc[i]) + bi[i]
			dst[i+1] = float32(float32(src[i+1])*sc[i+1]) + bi[i+1]
			dst[i+2] = float32(float32(src[i+2])*sc[i+2]) + bi[i+2]
			dst[i+3] = float32(float32(src[i+3])*sc[i+3]) + bi[i+3]
		}

		for ; i < n; i++ {
			dst[i] = float32(float32(src[i])*sc[i]) + bi[i]
		}

		return
	}

	for i, v := range src {
		x := float32(float32(v)*sc[i]) + bi[i]
		if x < 0 {
			x = 0
		}

		dst[i] = x
	}
}

func (e *quantEpilogue) applyTile(
	tile []int32,
	tileStride int,
	dst []float32,
	dstStride int,
	rowStart, rowCount int,
	colStart, colCount int,
) {
	if e.perRow {
		for r := 0; r < rowCount; r++ {
			srcRow := tile[r*tileStride : r*tileStride+colCount]
			dstRow := dst[(rowStart+r)*dstStride+colStart : (rowStart+r)*dstStride+colStart+colCount]
			e.applyRowUniform(srcRow, dstRow, rowStart+r)
		}

		return
	}

	for r := 0; r < rowCount; r++ {
		srcRow := tile[r*tileStride : r*tileStride+colCount]
		dstRow := dst[(rowStart+r)*dstStride+colStart : (rowStart+r)*dstStride+colStart+colCount]
		e.applyRowPerCol(srcRow, dstRow, colStart)
	}
}

func (e *quantEpilogue) applyZeros(dst []float32, rows, cols int) {
	if rows == 0 || cols == 0 {
		return
	}

	zeros := make([]int32, cols)
	if e.perRow {
		for r := 0; r < rows; r++ {
			e.applyRowUniform(zeros, dst[r*cols:(r+1)*cols], r)
		}

		return
	}

	for r := 0; r < rows; r++ {
		e.applyRowPerCol(zeros, dst[r*cols:(r+1)*cols], 0)
	}
}

func matchQuantEpilogueShape(operator string, outShape []int64, rightVector bool, paramShape []int64) (isScalar, ok bool) {
	if len(paramShape) > len(outShape) {
		return false, false
	}

	allOnes := true
	for _, dim := range paramShape {
		if dim == 0 {
			return false, false
		}

		if dim != 1 {
			allOnes = false
		}
	}

	if allOnes {
		return true, true
	}

	if operator == "ConvInteger" {
		if len(outShape) != 3 && len(outShape) != 4 {
			return false, false
		}

		outC := outShape[1]
		if len(outShape) == 4 {
			if len(paramShape) == 4 && paramShape[0] == 1 && paramShape[1] == outC && paramShape[2] == 1 && paramShape[3] == 1 {
				return false, true
			}

			if len(paramShape) == 3 && paramShape[0] == outC && paramShape[1] == 1 && paramShape[2] == 1 {
				return false, true
			}

			return false, false
		}

		if len(paramShape) == 3 && paramShape[0] == 1 && paramShape[1] == outC && paramShape[2] == 1 {
			return false, true
		}

		if len(paramShape) == 2 && paramShape[0] == outC && paramShape[1] == 1 {
			return false, true
		}

		return false, false
	}

	if rightVector || len(outShape) == 0 || len(paramShape) == 0 {
		return false, false
	}

	nDim := outShape[len(outShape)-1]
	if paramShape[len(paramShape)-1] != nDim {
		return false, false
	}

	for i := 0; i < len(paramShape)-1; i++ {
		if paramShape[i] != 1 {
			return false, false
		}
	}

	return false, true
}
