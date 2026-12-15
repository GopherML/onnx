package onnx

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestConvTranspose2DReferenceAndErrors(t *testing.T) {
	convTransposeRef := func(
		x, w, b []float32,
		xShape, wShape []int64,
		strides, dilations, outPadding []int64,
		pads []int64,
		group int64,
	) ([]float32, []int64) {
		n, cIn, inH, inW := xShape[0], xShape[1], xShape[2], xShape[3]
		outPerGroup, kH, kW := wShape[1], wShape[2], wShape[3]
		cOut := outPerGroup * group
		inPerGroup := cIn / group

		outH := strides[0]*(inH-1) + outPadding[0] + ((kH-1)*dilations[0] + 1) - pads[0] - pads[2]
		outW := strides[1]*(inW-1) + outPadding[1] + ((kW-1)*dilations[1] + 1) - pads[1] - pads[3]

		out := make([]float32, int(n*cOut*outH*outW))
		for batch := int64(0); batch < n; batch++ {
			for g := int64(0); g < group; g++ {
				for oc := int64(0); oc < outPerGroup; oc++ {
					outC := g*outPerGroup + oc
					if len(b) > 0 {
						for h := int64(0); h < outH; h++ {
							for wIdx := int64(0); wIdx < outW; wIdx++ {
								out[((batch*cOut+outC)*outH+h)*outW+wIdx] = b[outC]
							}
						}
					}

					for ic := int64(0); ic < inPerGroup; ic++ {
						inC := g*inPerGroup + ic
						for ih := int64(0); ih < inH; ih++ {
							for iw := int64(0); iw < inW; iw++ {
								xv := x[((batch*cIn+inC)*inH+ih)*inW+iw]
								for kh := int64(0); kh < kH; kh++ {
									oh := ih*strides[0] + kh*dilations[0] - pads[0]
									if oh < 0 || oh >= outH {
										continue
									}

									for kw := int64(0); kw < kW; kw++ {
										ow := iw*strides[1] + kw*dilations[1] - pads[1]
										if ow < 0 || ow >= outW {
											continue
										}

										wv := w[((inC*outPerGroup+oc)*kH+kh)*kW+kw]
										out[((batch*cOut+outC)*outH+oh)*outW+ow] += xv * wv
									}
								}
							}
						}
					}
				}
			}
		}

		return out, []int64{n, cOut, outH, outW}
	}

	tests := []struct {
		name       string
		opset      int64
		xShape     []int64
		wShape     []int64
		withBias   bool
		strides    []int64
		pads       []int64
		dilations  []int64
		outPadding []int64
		group      int64
	}{
		{
			name:       "stride2_kernel2_bias",
			opset:      14,
			xShape:     []int64{1, 3, 4, 5},
			wShape:     []int64{3, 2, 2, 2},
			withBias:   true,
			strides:    []int64{2, 2},
			pads:       []int64{0, 0, 0, 0},
			dilations:  []int64{1, 1},
			outPadding: []int64{0, 0},
			group:      1,
		},
		{
			name:       "stride4_kernel4_pads_output_padding",
			opset:      11,
			xShape:     []int64{2, 2, 3, 3},
			wShape:     []int64{2, 3, 4, 4},
			withBias:   true,
			strides:    []int64{4, 4},
			pads:       []int64{1, 2, 1, 2},
			dilations:  []int64{1, 1},
			outPadding: []int64{1, 2},
			group:      1,
		},
		{
			name:       "group2_dilation2_nobias",
			opset:      21,
			xShape:     []int64{1, 4, 3, 4},
			wShape:     []int64{4, 2, 3, 3},
			withBias:   false,
			strides:    []int64{2, 1},
			pads:       []int64{1, 1, 2, 1},
			dilations:  []int64{2, 2},
			outPadding: []int64{0, 0},
			group:      2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			xElems := int(tt.xShape[0] * tt.xShape[1] * tt.xShape[2] * tt.xShape[3])
			wElems := int(tt.wShape[0] * tt.wShape[1] * tt.wShape[2] * tt.wShape[3])
			xVals := deterministicFloats(xElems, 17)
			wVals := deterministicFloats(wElems, 31)
			cOut := tt.wShape[1] * tt.group
			var bVals []float32
			inNames := []string{"x", "w"}
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tt.wShape, wVals),
			}
			if tt.withBias {
				bVals = deterministicFloats(int(cOut), 53)
				inNames = append(inNames, "b")
				inits = append(inits, makeFloatInitializer("b", []int64{cOut}, bVals))
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("ct_" + tt.name),
					Input:       []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, tt.xShape)},
					Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_FLOAT), nil, false)},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{{
						Name:   proto.String("ct"),
						OpType: proto.String("ConvTranspose"),
						Input:  inNames,
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tt.strides},
							{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tt.pads},
							{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tt.dilations},
							{Name: proto.String("output_padding"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: tt.outPadding},
							{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.group)},
						},
					}},
				},
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outputs, err := sess.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, tt.xShape, xVals),
			}, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			wantVals, wantShape := convTransposeRef(xVals, wVals, bVals, tt.xShape, tt.wShape, tt.strides, tt.dilations, tt.outPadding, tt.pads, tt.group)
			got := outputs[0].Tensor
			if !slices.Equal(got.Shape(), wantShape) {
				t.Fatalf("shape = %v, want %v", got.Shape(), wantShape)
			}

			gotVals, err := got.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			for i := range wantVals {
				if diff := math.Abs(float64(gotVals[i] - wantVals[i])); diff > 1e-5 {
					t.Fatalf("index %d: got %g, want %g (diff=%g)", i, gotVals[i], wantVals[i], diff)
				}
			}
		})
	}

	t.Run("float16_and_empty_input", func(t *testing.T) {
		f16Bits := func(vals []float32) []uint16 {
			out := make([]uint16, len(vals))
			for i, v := range vals {
				out[i] = float32ToFloat16(v)
			}

			return out
		}

		xShape := []int64{1, 2, 2, 2}
		wShape := []int64{2, 2, 2, 2}
		xF32 := []float32{1, 2, 3, 4, -1, 0.5, 1.5, -2}
		wF32 := []float32{
			1, 0.5, -0.5, 1,
			0.25, -0.25, 0.5, 0.5,
			-1, 1, 0.5, -0.5,
			0.5, 0.25, -0.25, 1,
		}

		rawBytes := func(bits []uint16) []byte {
			b := make([]byte, len(bits)*2)
			for i, v := range bits {
				b[2*i] = byte(v)
				b[2*i+1] = byte(v >> 8)
			}

			return b
		}

		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ct_f16"),
				Input:  []*onnxpb.ValueInfoProto{tensorValueInfoDynamicProto("x", onnxpb.TensorProto_FLOAT16, []string{"N", "2", "2", "2"})},
				Output: []*onnxpb.ValueInfoProto{tensorValueInfoDynamicProto("y", onnxpb.TensorProto_FLOAT16, []string{"N", "2", "4", "4"})},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("w"), DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT16)), Dims: wShape, RawData: rawBytes(f16Bits(wF32))},
				},
				Node: []*onnxpb.NodeProto{{
					Name:   proto.String("ct"),
					OpType: proto.String("ConvTranspose"),
					Input:  []string{"x", "w"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				}},
			},
		}

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		xTen, err := NewFloat16(xShape, f16Bits(xF32))
		if err != nil {
			t.Fatal(err)
		}

		outputs, err := sess.Run(context.Background(), map[string]*Tensor{"x": xTen}, RunOptions{})
		if err != nil {
			t.Fatalf("Run(float16) err = %v", err)
		}

		gotBits, err := outputs[0].Tensor.Float16Values()
		if err != nil {
			t.Fatal(err)
		}

		wantVals, _ := convTransposeRef(xF32, wF32, nil, xShape, wShape, []int64{2, 2}, []int64{1, 1}, []int64{0, 0}, []int64{0, 0, 0, 0}, 1)
		for i, w := range wantVals {
			gotVal := float16ToFloat32(gotBits[i])
			if diff := math.Abs(float64(gotVal - w)); diff > 1e-2 {
				t.Fatalf("f16 index %d: got %g, want %g", i, gotVal, w)
			}
		}

		emptyX, err := NewFloat16([]int64{0, 2, 2, 2}, []uint16{})
		if err != nil {
			t.Fatal(err)
		}

		emptyOut, err := sess.Run(context.Background(), map[string]*Tensor{"x": emptyX}, RunOptions{})
		if err != nil || !slices.Equal(emptyOut[0].Tensor.Shape(), []int64{0, 2, 4, 4}) {
			t.Fatalf("empty f16 = (%v, %v)", emptyOut, err)
		}
	})
}
