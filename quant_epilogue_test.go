package onnx

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func quantEpilogueFloat32Initializer(name string, dims []int64, vals []float32) (out *onnxpb.TensorProto) {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(1), // FLOAT
		Dims:      dims,
		FloatData: vals,
	}
}

func quantEpilogueInt8Initializer(name string, dims []int64, vals []int8) (out *onnxpb.TensorProto) {
	raw := make([]byte, len(vals))
	for i, v := range vals {
		raw[i] = byte(v)
	}

	return &onnxpb.TensorProto{
		Name:     proto.String(name),
		DataType: proto.Int32(3), // INT8
		Dims:     dims,
		RawData:  raw,
	}
}

func quantEpilogueValueInfo(name string, elemType int32, dims []int64) (out *onnxpb.ValueInfoProto) {
	var shape *onnxpb.TensorShapeProto
	if dims != nil {
		shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			if d > 0 {
				shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
					Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
				}
			} else {
				shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
					Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: fmt.Sprintf("d%d", i)},
				}
			}
		}

		shape = &onnxpb.TensorShapeProto{Dim: shapeDims}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(elemType),
					Shape:    shape,
				},
			},
		},
	}
}

func assertQuantEpilogueParity(t *testing.T, modelProto *onnxpb.ModelProto, inputs map[string]*Tensor, wantFused int, wantBias, wantRelu bool) {
	t.Helper()

	raw, err := proto.Marshal(modelProto)
	if err != nil {
		t.Fatalf("marshal model: %v", err)
	}

	ctx := context.Background()
	fusedModel, err := LoadBytes(ctx, raw, Options{})
	if err != nil {
		t.Fatalf("load fused model: %v", err)
	}

	defer closeForTest(t, fusedModel)

	if len(fusedModel.plan.cpuQuantEpilogueRun) != wantFused {
		t.Fatalf("cpuQuantEpilogueRun count = %d, want %d", len(fusedModel.plan.cpuQuantEpilogueRun), wantFused)
	}

	if wantFused == 1 {
		for _, info := range fusedModel.plan.cpuQuantEpilogueRun {
			if (info.addPos >= 0) != wantBias {
				t.Fatalf("fused addPos = %d, wantBias = %v", info.addPos, wantBias)
			}

			if info.hasRelu != wantRelu {
				t.Fatalf("fused hasRelu = %v, want %v", info.hasRelu, wantRelu)
			}
		}
	}

	unfusedModel, err := LoadBytes(ctx, raw, Options{})
	if err != nil {
		t.Fatalf("load unfused model: %v", err)
	}

	defer closeForTest(t, unfusedModel)
	unfusedModel.plan.cpuQuantEpilogueSkip = nil
	unfusedModel.plan.cpuQuantEpilogueRun = nil

	fusedSess, err := fusedModel.NewSession()
	if err != nil {
		t.Fatalf("new fused session: %v", err)
	}

	defer closeForTest(t, fusedSess)

	unfusedSess, err := unfusedModel.NewSession()
	if err != nil {
		t.Fatalf("new unfused session: %v", err)
	}

	defer closeForTest(t, unfusedSess)

	fusedOut, err := fusedSess.Run(ctx, inputs, RunOptions{})
	if err != nil {
		t.Fatalf("run fused: %v", err)
	}

	unfusedOut, err := unfusedSess.Run(ctx, inputs, RunOptions{})
	if err != nil {
		t.Fatalf("run unfused: %v", err)
	}

	if len(fusedOut) != len(unfusedOut) {
		t.Fatalf("output count mismatch: fused=%d unfused=%d", len(fusedOut), len(unfusedOut))
	}

	for oi := range fusedOut {
		if fusedOut[oi].Tensor.DataType() != unfusedOut[oi].Tensor.DataType() {
			t.Fatalf("output[%d] dtype mismatch: fused=%v unfused=%v", oi, fusedOut[oi].Tensor.DataType(), unfusedOut[oi].Tensor.DataType())
		}

		if fusedOut[oi].Tensor.DataType() != Float32 {
			continue
		}

		got, err := fusedOut[oi].Tensor.Float32Values()
		if err != nil {
			t.Fatalf("read fused output[%d]: %v", oi, err)
		}

		want, err := unfusedOut[oi].Tensor.Float32Values()
		if err != nil {
			t.Fatalf("read unfused output[%d]: %v", oi, err)
		}

		if len(got) != len(want) {
			t.Fatalf("output[%d] len mismatch: got=%d want=%d", oi, len(got), len(want))
		}

		var maxAbs float64
		for i := range want {
			diff := math.Abs(float64(got[i] - want[i]))
			if diff > maxAbs {
				maxAbs = diff
			}
		}

		if maxAbs > 1e-6 {
			t.Fatalf("output[%d] max_abs = %.3e exceeds 1e-6", oi, maxAbs)
		}
	}
}

func Test_CPUQuantEpilogue_ConvInteger(t *testing.T) {
	type testcase struct {
		name        string
		xShape      []int64
		wShape      []int64
		groups      int64
		pads        []int64
		strides     []int64
		scaleShape  []int64
		scaleVals   []float32
		reverseMul  bool
		biasShape   []int64
		biasVals    []float32
		reverseAdd  bool
		withRelu    bool
		scaleAfterQ bool
	}

	tests := []testcase{
		{
			name:       "pointwise_scalar_scale_bias_relu",
			xShape:     []int64{1, 6, 4, 4},
			wShape:     []int64{8, 6, 1, 1},
			groups:     1,
			scaleShape: nil,
			scaleVals:  []float32{0.05},
			biasShape:  []int64{1, 8, 1, 1},
			biasVals:   []float32{-0.5, 0.25, -0.1, 0.4, 0.0, -0.3, 0.7, -0.2},
			withRelu:   true,
		},
		{
			name:        "conv3x3_per_channel_scale_bias_relu_reversed_order",
			xShape:      []int64{2, 4, 5, 5},
			wShape:      []int64{6, 4, 3, 3},
			groups:      1,
			pads:        []int64{1, 1, 1, 1},
			strides:     []int64{1, 1},
			scaleShape:  []int64{1, 6, 1, 1},
			scaleVals:   []float32{0.02, 0.03, 0.04, 0.05, 0.06, 0.07},
			reverseMul:  true,
			biasShape:   []int64{6, 1, 1},
			biasVals:    []float32{-0.2, 0.1, -0.3, 0.5, -0.4, 0.2},
			reverseAdd:  true,
			withRelu:    true,
			scaleAfterQ: true,
		},
		{
			name:       "grouped_conv_per_channel_scale_no_bias_relu",
			xShape:     []int64{1, 4, 4, 4},
			wShape:     []int64{6, 2, 3, 3},
			groups:     2,
			pads:       []int64{1, 1, 1, 1},
			strides:    []int64{2, 2},
			scaleShape: []int64{1, 6, 1, 1},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06},
			withRelu:   true,
		},
		{
			name:       "depthwise_conv_scalar_scale_bias",
			xShape:     []int64{1, 5, 4, 4},
			wShape:     []int64{5, 1, 3, 3},
			groups:     5,
			pads:       []int64{1, 1, 1, 1},
			strides:    []int64{1, 1},
			scaleShape: []int64{1},
			scaleVals:  []float32{0.03},
			biasShape:  []int64{1, 5, 1, 1},
			biasVals:   []float32{-0.4, 0.1, -0.2, 0.3, 0.0},
			withRelu:   false,
		},
		{
			name:       "conv1d_per_channel_scale_bias_relu",
			xShape:     []int64{1, 3, 7},
			wShape:     []int64{5, 3, 3},
			groups:     1,
			pads:       []int64{1, 1},
			strides:    []int64{1},
			scaleShape: []int64{1, 5, 1},
			scaleVals:  []float32{0.02, 0.04, 0.03, 0.05, 0.01},
			biasShape:  []int64{5, 1},
			biasVals:   []float32{-0.1, 0.2, -0.3, 0.4, -0.2},
			withRelu:   true,
		},
		{
			name:       "conv3x3_large_k_multi_ktile",
			xShape:     []int64{1, 32, 4, 4},
			wShape:     []int64{8, 32, 3, 3},
			groups:     1,
			pads:       []int64{1, 1, 1, 1},
			strides:    []int64{1, 1},
			scaleShape: nil,
			scaleVals:  []float32{0.01},
			biasShape:  []int64{1, 8, 1, 1},
			biasVals:   []float32{-0.2, 0.1, -0.3, 0.4, 0.0, -0.1, 0.2, -0.4},
			withRelu:   true,
		},
		{
			name:       "conv2d_scalar_scale_no_bias_no_relu_odd_spatial",
			xShape:     []int64{1, 4, 5, 5},
			wShape:     []int64{6, 4, 3, 3},
			groups:     1,
			pads:       []int64{1, 1, 1, 1},
			strides:    []int64{1, 1},
			scaleShape: nil,
			scaleVals:  []float32{0.02},
			withRelu:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			xElems := int64(1)
			for _, d := range tt.xShape {
				xElems *= d
			}

			xVals := make([]float32, xElems)
			for i := range xVals {
				xVals[i] = float32((i%19)-9) * 0.25
			}

			wElems := int64(1)
			for _, d := range tt.wShape {
				wElems *= d
			}

			wVals := make([]int8, wElems)
			for i := range wVals {
				wVals[i] = int8((i % 13) - 6)
			}

			inits := []*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", tt.wShape, wVals),
				quantEpilogueInt8Initializer("w_zp", nil, []int8{0}),
				quantEpilogueFloat32Initializer("w_scale", tt.scaleShape, tt.scaleVals),
			}

			convAttrs := []*onnxpb.AttributeProto{
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.groups)},
			}

			if len(tt.pads) > 0 {
				convAttrs = append(convAttrs, &onnxpb.AttributeProto{
					Name: proto.String("pads"),
					Type: onnxpb.AttributeProto_INTS.Enum(),
					Ints: tt.pads,
				})
			}

			if len(tt.strides) > 0 {
				convAttrs = append(convAttrs, &onnxpb.AttributeProto{
					Name: proto.String("strides"),
					Type: onnxpb.AttributeProto_INTS.Enum(),
					Ints: tt.strides,
				})
			}

			nodes := []*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_scale", "x_zp"}},
			}

			if !tt.scaleAfterQ {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("scale_mul"), OpType: proto.String("Mul"), Input: []string{"x_scale", "w_scale"}, Output: []string{"comb_scale"},
				})
			}

			nodes = append(nodes,
				&onnxpb.NodeProto{
					Name: proto.String("conv"), OpType: proto.String("ConvInteger"),
					Input: []string{"x_q", "w", "x_zp", "w_zp"}, Output: []string{"y_i32"},
					Attribute: convAttrs,
				},
				&onnxpb.NodeProto{
					Name: proto.String("cast"), OpType: proto.String("Cast"),
					Input: []string{"y_i32"}, Output: []string{"y_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
			)

			if tt.scaleAfterQ {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("scale_mul"), OpType: proto.String("Mul"), Input: []string{"x_scale", "w_scale"}, Output: []string{"comb_scale"},
				})
			}

			mulInputs := []string{"y_f32", "comb_scale"}
			if tt.reverseMul {
				mulInputs = []string{"comb_scale", "y_f32"}
			}

			curOut := "y_mul"
			nodes = append(nodes, &onnxpb.NodeProto{
				Name: proto.String("mul"), OpType: proto.String("Mul"), Input: mulInputs, Output: []string{curOut},
			})

			hasBias := len(tt.biasVals) > 0
			if hasBias {
				inits = append(inits, quantEpilogueFloat32Initializer("bias", tt.biasShape, tt.biasVals))
				addInputs := []string{curOut, "bias"}
				if tt.reverseAdd {
					addInputs = []string{"bias", curOut}
				}

				curOut = "y_add"
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("add"), OpType: proto.String("Add"), Input: addInputs, Output: []string{curOut},
				})
			}

			if tt.withRelu {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{curOut}, Output: []string{"y"},
				})
			} else {
				nodes[len(nodes)-1].Output[0] = "y"
			}

			modelProto := buildDynamicQuantGraphModel(
				13,
				[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, tt.xShape)},
				[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 1, nil)},
				inits,
				nodes,
			)

			xTensor, err := NewFloat32(tt.xShape, xVals)
			if err != nil {
				t.Fatalf("NewFloat32: %v", err)
			}

			assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 1, hasBias, tt.withRelu)
		})
	}
}

func Test_CPUQuantEpilogue_MatMulInteger(t *testing.T) {
	type testcase struct {
		name        string
		xShape      []int64
		wShape      []int64
		scaleShape  []int64
		scaleVals   []float32
		reverseMul  bool
		biasShape   []int64
		biasVals    []float32
		reverseAdd  bool
		withRelu    bool
		scaleAfterQ bool
	}

	tests := []testcase{
		{
			name:       "small_m1_per_col_scale_bias",
			xShape:     []int64{1, 16},
			wShape:     []int64{16, 10},
			scaleShape: []int64{10},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10},
			biasShape:  []int64{10},
			biasVals:   []float32{-0.5, 0.1, -0.2, 0.3, -0.4, 0.2, 0.0, -0.1, 0.4, -0.3},
			withRelu:   false,
		},
		{
			name:        "batched_3d_per_col_scale_bias_relu",
			xShape:      []int64{2, 6, 12},
			wShape:      []int64{12, 9},
			scaleShape:  []int64{9},
			scaleVals:   []float32{0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10},
			reverseMul:  true,
			biasShape:   []int64{1, 9},
			biasVals:    []float32{-0.3, 0.2, -0.1, 0.5, -0.4, 0.1, 0.0, -0.2, 0.3},
			reverseAdd:  true,
			withRelu:    true,
			scaleAfterQ: true,
		},
		{
			name:       "scalar_scale_no_bias_relu",
			xShape:     []int64{5, 16},
			wShape:     []int64{16, 12},
			scaleShape: nil,
			scaleVals:  []float32{0.05},
			withRelu:   true,
		},
		{
			name:       "scalar_scale_scalar_bias",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: []int64{1},
			scaleVals:  []float32{0.04},
			biasShape:  nil,
			biasVals:   []float32{-0.25},
			withRelu:   false,
		},
		{
			name:       "large_k_multi_ktile_per_col_scale_bias_relu",
			xShape:     []int64{6, 520},
			wShape:     []int64{520, 10},
			scaleShape: []int64{10},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10},
			biasShape:  []int64{10},
			biasVals:   []float32{-0.5, 0.2, -0.1, 0.3, -0.4, 0.1, 0.0, -0.2, 0.4, -0.3},
			withRelu:   true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			xElems := int64(1)
			for _, d := range tt.xShape {
				xElems *= d
			}

			xVals := make([]float32, xElems)
			for i := range xVals {
				xVals[i] = float32((i%23)-11) * 0.2
			}

			wElems := int64(1)
			for _, d := range tt.wShape {
				wElems *= d
			}

			wVals := make([]int8, wElems)
			for i := range wVals {
				wVals[i] = int8((i % 15) - 7)
			}

			inits := []*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", tt.wShape, wVals),
				quantEpilogueInt8Initializer("w_zp", nil, []int8{0}),
				quantEpilogueFloat32Initializer("w_scale", tt.scaleShape, tt.scaleVals),
			}

			nodes := []*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_scale", "x_zp"}},
			}

			if !tt.scaleAfterQ {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("scale_mul"), OpType: proto.String("Mul"), Input: []string{"x_scale", "w_scale"}, Output: []string{"comb_scale"},
				})
			}

			nodes = append(nodes,
				&onnxpb.NodeProto{
					Name: proto.String("mm"), OpType: proto.String("MatMulInteger"),
					Input: []string{"x_q", "w", "x_zp", "w_zp"}, Output: []string{"y_i32"},
				},
				&onnxpb.NodeProto{
					Name: proto.String("cast"), OpType: proto.String("Cast"),
					Input: []string{"y_i32"}, Output: []string{"y_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
			)

			if tt.scaleAfterQ {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("scale_mul"), OpType: proto.String("Mul"), Input: []string{"x_scale", "w_scale"}, Output: []string{"comb_scale"},
				})
			}

			mulInputs := []string{"y_f32", "comb_scale"}
			if tt.reverseMul {
				mulInputs = []string{"comb_scale", "y_f32"}
			}

			curOut := "y_mul"
			nodes = append(nodes, &onnxpb.NodeProto{
				Name: proto.String("mul"), OpType: proto.String("Mul"), Input: mulInputs, Output: []string{curOut},
			})

			hasBias := len(tt.biasVals) > 0
			if hasBias {
				inits = append(inits, quantEpilogueFloat32Initializer("bias", tt.biasShape, tt.biasVals))
				addInputs := []string{curOut, "bias"}
				if tt.reverseAdd {
					addInputs = []string{"bias", curOut}
				}

				curOut = "y_add"
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("add"), OpType: proto.String("Add"), Input: addInputs, Output: []string{curOut},
				})
			}

			if tt.withRelu {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{curOut}, Output: []string{"y"},
				})
			} else {
				nodes[len(nodes)-1].Output[0] = "y"
			}

			modelProto := buildDynamicQuantGraphModel(
				13,
				[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, tt.xShape)},
				[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 1, nil)},
				inits,
				nodes,
			)

			xTensor, err := NewFloat32(tt.xShape, xVals)
			if err != nil {
				t.Fatalf("NewFloat32: %v", err)
			}

			assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 1, hasBias, tt.withRelu)
		})
	}
}

func Test_CPUQuantEpilogue_Guards(t *testing.T) {
	xShape := []int64{1, 4, 3, 3}
	wShape := []int64{4, 4, 1, 1}
	xVals := make([]float32, 36)
	for i := range xVals {
		xVals[i] = float32((i%11)-5) * 0.2
	}

	wVals := make([]int8, 16)
	for i := range wVals {
		wVals[i] = int8((i % 7) - 3)
	}

	xTensor, err := NewFloat32(xShape, xVals)
	if err != nil {
		t.Fatalf("NewFloat32: %v", err)
	}

	t.Run("multi_consumer_cast_not_fused", func(t *testing.T) {
		modelProto := buildDynamicQuantGraphModel(
			13,
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, xShape)},
			[]*onnxpb.ValueInfoProto{
				quantEpilogueValueInfo("y1", 1, nil),
				quantEpilogueValueInfo("y2", 1, nil),
			},
			[]*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", wShape, wVals),
				quantEpilogueFloat32Initializer("scale", nil, []float32{0.05}),
			},
			[]*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
				{Name: proto.String("conv"), OpType: proto.String("ConvInteger"), Input: []string{"x_q", "w", "x_zp"}, Output: []string{"y_i32"}},
				{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
				{Name: proto.String("mul1"), OpType: proto.String("Mul"), Input: []string{"y_f32", "scale"}, Output: []string{"y1"}},
				{Name: proto.String("mul2"), OpType: proto.String("Mul"), Input: []string{"y_f32", "scale"}, Output: []string{"y2"}},
			},
		)

		assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 0, false, false)
	})

	t.Run("graph_output_intermediate_not_fused", func(t *testing.T) {
		modelProto := buildDynamicQuantGraphModel(
			13,
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, xShape)},
			[]*onnxpb.ValueInfoProto{
				quantEpilogueValueInfo("y_i32", 6, nil),
				quantEpilogueValueInfo("y", 1, nil),
			},
			[]*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", wShape, wVals),
				quantEpilogueFloat32Initializer("scale", nil, []float32{0.05}),
			},
			[]*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
				{Name: proto.String("conv"), OpType: proto.String("ConvInteger"), Input: []string{"x_q", "w", "x_zp"}, Output: []string{"y_i32"}},
				{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
				{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"y_f32", "scale"}, Output: []string{"y"}},
			},
		)

		assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 0, false, false)
	})

	t.Run("residual_add_not_fused_into_epilogue", func(t *testing.T) {
		modelProto := buildDynamicQuantGraphModel(
			13,
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, xShape)},
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 1, nil)},
			[]*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", wShape, wVals),
				quantEpilogueFloat32Initializer("scale", nil, []float32{0.05}),
			},
			[]*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
				{Name: proto.String("conv"), OpType: proto.String("ConvInteger"), Input: []string{"x_q", "w", "x_zp"}, Output: []string{"y_i32"}},
				{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
				{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"y_f32", "scale"}, Output: []string{"y_mul"}},
				{Name: proto.String("res_add"), OpType: proto.String("Add"), Input: []string{"y_mul", "x"}, Output: []string{"y_add"}},
				{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"y_add"}, Output: []string{"y"}},
			},
		)

		// ConvInteger->Cast->Mul IS fused, but residual Add(x) + Relu MUST NOT be fused.
		assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 1, false, false)
	})

	t.Run("non_float32_cast_not_fused", func(t *testing.T) {
		modelProto := buildDynamicQuantGraphModel(
			13,
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, xShape)},
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 7, nil)},
			[]*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", wShape, wVals),
				{Name: proto.String("scale_i64"), DataType: proto.Int32(7), Int64Data: []int64{2}},
			},
			[]*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
				{Name: proto.String("conv"), OpType: proto.String("ConvInteger"), Input: []string{"x_q", "w", "x_zp"}, Output: []string{"y_i32"}},
				{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_i64"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}}},
				{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"y_i64", "scale_i64"}, Output: []string{"y"}},
			},
		)

		assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 0, false, false)
	})

	t.Run("dynamic_non_broadcast_scale_runtime_fallback", func(t *testing.T) {
		scaleFull := make([]float32, 36)
		for i := range scaleFull {
			scaleFull[i] = 0.01 * float32(i+1)
		}

		scaleTensor, err := NewFloat32(xShape, scaleFull)
		if err != nil {
			t.Fatalf("NewFloat32 scale: %v", err)
		}

		modelProto := buildDynamicQuantGraphModel(
			13,
			[]*onnxpb.ValueInfoProto{
				quantEpilogueValueInfo("x", 1, xShape),
				quantEpilogueValueInfo("dyn_scale", 1, []int64{0, 0, 0, 0}),
			},
			[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 1, nil)},
			[]*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w", wShape, wVals),
			},
			[]*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},
				{Name: proto.String("conv"), OpType: proto.String("ConvInteger"), Input: []string{"x_q", "w", "x_zp"}, Output: []string{"y_i32"}},
				{Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
				{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"y_f32", "dyn_scale"}, Output: []string{"y"}},
			},
		)

		assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor, "dyn_scale": scaleTensor}, 1, false, false)
	})
}

func Test_CPUQuantEpilogue_MatMulInteger_Variants(t *testing.T) {
	type testcase struct {
		name       string
		xShape     []int64
		wShape     []int64
		dynamicB   bool
		scaleShape []int64
		scaleVals  []float32
		biasShape  []int64
		biasVals   []float32
		withRelu   bool
	}

	tests := []testcase{
		{
			name:       "scalar_scale_no_bias_no_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: nil,
			scaleVals:  []float32{0.04},
			withRelu:   false,
		},
		{
			name:       "scalar_scale_scalar_bias_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: []int64{1},
			scaleVals:  []float32{0.04},
			biasShape:  nil,
			biasVals:   []float32{-0.2},
			withRelu:   true,
		},
		{
			name:       "scalar_scale_per_col_bias_no_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: nil,
			scaleVals:  []float32{0.03},
			biasShape:  []int64{7},
			biasVals:   []float32{-0.3, 0.1, -0.2, 0.4, 0.0, -0.1, 0.2},
			withRelu:   false,
		},
		{
			name:       "scalar_scale_per_col_bias_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: nil,
			scaleVals:  []float32{0.03},
			biasShape:  []int64{1, 7},
			biasVals:   []float32{-0.3, 0.1, -0.2, 0.4, 0.0, -0.1, 0.2},
			withRelu:   true,
		},
		{
			name:       "per_col_scale_no_bias_no_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: []int64{7},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07},
			withRelu:   false,
		},
		{
			name:       "per_col_scale_no_bias_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: []int64{7},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07},
			withRelu:   true,
		},
		{
			name:       "per_col_scale_scalar_bias_no_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: []int64{7},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07},
			biasShape:  nil,
			biasVals:   []float32{-0.25},
			withRelu:   false,
		},
		{
			name:       "per_col_scale_scalar_bias_relu",
			xShape:     []int64{3, 8},
			wShape:     []int64{8, 7},
			scaleShape: []int64{7},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07},
			biasShape:  []int64{1},
			biasVals:   []float32{-0.25},
			withRelu:   true,
		},
		{
			name:       "dynamic_b_packed_4x4_epilogue",
			xShape:     []int64{8, 32},
			wShape:     []int64{32, 20},
			dynamicB:   true,
			scaleShape: []int64{20},
			scaleVals:  []float32{0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10},
			biasShape:  []int64{20},
			biasVals:   []float32{-0.5, 0.1, -0.2, 0.3, -0.4, 0.2, 0.0, -0.1, 0.4, -0.3, -0.5, 0.1, -0.2, 0.3, -0.4, 0.2, 0.0, -0.1, 0.4, -0.3},
			withRelu:   true,
		},
		{
			name:       "wide_m1_parallel_n_epilogue",
			xShape:     []int64{1, 1024},
			wShape:     []int64{1024, 96},
			dynamicB:   true,
			scaleShape: nil,
			scaleVals:  []float32{0.02},
			biasShape:  nil,
			biasVals:   []float32{-0.1},
			withRelu:   true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			xElems := tt.xShape[0] * tt.xShape[1]
			xVals := make([]float32, xElems)
			for i := range xVals {
				xVals[i] = float32((i%17)-8) * 0.25
			}

			wElems := tt.wShape[0] * tt.wShape[1]
			wVals := make([]int8, wElems)
			for i := range wVals {
				wVals[i] = int8((i % 13) - 6)
			}

			inits := []*onnxpb.TensorProto{
				quantEpilogueInt8Initializer("w_zp", nil, []int8{0}),
				quantEpilogueFloat32Initializer("w_scale", tt.scaleShape, tt.scaleVals),
			}

			graphInputs := []*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 1, tt.xShape)}
			inputs := make(map[string]*Tensor)

			xTensor, err := NewFloat32(tt.xShape, xVals)
			if err != nil {
				t.Fatalf("NewFloat32: %v", err)
			}

			inputs["x"] = xTensor

			if tt.dynamicB {
				graphInputs = append(graphInputs, quantEpilogueValueInfo("w", 3, tt.wShape))
				wTensor, wErr := NewInt8(tt.wShape, wVals)
				if wErr != nil {
					t.Fatalf("NewInt8: %v", wErr)
				}

				inputs["w"] = wTensor
			} else {
				inits = append(inits, quantEpilogueInt8Initializer("w", tt.wShape, wVals))
			}

			nodes := []*onnxpb.NodeProto{
				{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_scale", "x_zp"}},
				{Name: proto.String("scale_mul"), OpType: proto.String("Mul"), Input: []string{"x_scale", "w_scale"}, Output: []string{"comb_scale"}},
				{Name: proto.String("mm"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w", "x_zp", "w_zp"}, Output: []string{"y_i32"}},
				{
					Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				},
			}

			curOut := "y_mul"
			nodes = append(nodes, &onnxpb.NodeProto{
				Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"y_f32", "comb_scale"}, Output: []string{curOut},
			})

			hasBias := len(tt.biasVals) > 0
			if hasBias {
				inits = append(inits, quantEpilogueFloat32Initializer("bias", tt.biasShape, tt.biasVals))
				curOut = "y_add"
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"y_mul", "bias"}, Output: []string{curOut},
				})
			}

			if tt.withRelu {
				nodes = append(nodes, &onnxpb.NodeProto{
					Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{curOut}, Output: []string{"y"},
				})
			} else {
				nodes[len(nodes)-1].Output[0] = "y"
			}

			modelProto := buildDynamicQuantGraphModel(
				13,
				graphInputs,
				[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 1, nil)},
				inits,
				nodes,
			)

			assertQuantEpilogueParity(t, modelProto, inputs, 1, hasBias, tt.withRelu)
		})
	}

	t.Run("zero_k_and_zero_m_epilogue", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			xShape []int64
			wShape []int64
		}{
			{"zero_k", []int64{2, 0}, []int64{0, 5}},
			{"zero_m", []int64{0, 4}, []int64{4, 5}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				xTensor, xErr := NewInt8(tc.xShape, nil)
				if xErr != nil {
					t.Fatal(xErr)
				}

				wVals := make([]int8, tc.wShape[0]*tc.wShape[1])
				modelProto := buildDynamicQuantGraphModel(
					13,
					[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("x", 3, tc.xShape)},
					[]*onnxpb.ValueInfoProto{quantEpilogueValueInfo("y", 1, nil)},
					[]*onnxpb.TensorProto{
						quantEpilogueInt8Initializer("w", tc.wShape, wVals),
						quantEpilogueFloat32Initializer("scale", []int64{5}, []float32{0.1, 0.2, 0.3, 0.4, 0.5}),
						quantEpilogueFloat32Initializer("bias", []int64{5}, []float32{-0.5, 0.25, -0.1, 0.4, 0.0}),
					},
					[]*onnxpb.NodeProto{
						{Name: proto.String("mm"), OpType: proto.String("MatMulInteger"), Input: []string{"x", "w"}, Output: []string{"y_i32"}},
						{
							Name: proto.String("cast"), OpType: proto.String("Cast"), Input: []string{"y_i32"}, Output: []string{"y_f32"},
							Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
						},
						{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"y_f32", "scale"}, Output: []string{"y_mul"}},
						{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"y_mul", "bias"}, Output: []string{"y_add"}},
						{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"y_add"}, Output: []string{"y"}},
					},
				)

				assertQuantEpilogueParity(t, modelProto, map[string]*Tensor{"x": xTensor}, 1, true, true)
			})
		}
	})
}

func Test_CPUQuantEpilogue_Helpers(t *testing.T) {
	fScalar, err := tensor.FromFloat32(nil, []float32{0.5})
	if err != nil {
		t.Fatal(err)
	}

	fEmpty, err := tensor.FromFloat32([]int64{0}, nil)
	if err != nil {
		t.Fatal(err)
	}

	iScalar, err := tensor.FromInt64(nil, []int64{1})
	if err != nil {
		t.Fatal(err)
	}

	fVec3, err := tensor.FromFloat32([]int64{3}, []float32{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}

	type epilogueGuardCase struct {
		name        string
		op          string
		outShape    []int64
		rightVector bool
		scale       *tensor.Tensor
		bias        *tensor.Tensor
	}

	cases := []epilogueGuardCase{
		{"nil_scale", "MatMulInteger", []int64{2, 3}, false, nil, nil},
		{"non_float32_scale", "MatMulInteger", []int64{2, 3}, false, iScalar, nil},
		{"scale_shape_mismatch", "MatMulInteger", []int64{2, 4}, false, fVec3, fScalar},
		{"empty_scale", "MatMulInteger", []int64{0, 3}, false, fEmpty, nil},
		{"non_float32_bias", "MatMulInteger", []int64{2, 3}, false, fScalar, iScalar},
		{"bias_shape_mismatch", "MatMulInteger", []int64{2, 4}, false, fScalar, fVec3},
		{"empty_bias", "MatMulInteger", []int64{0, 3}, false, fScalar, fEmpty},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ep, ok, epErr := newQuantEpilogue(tc.op, tc.outShape, tc.rightVector, tc.scale, tc.bias, false)
			if ep != nil || ok || epErr != nil {
				t.Fatalf("newQuantEpilogue = (%v, %v, %v), want (nil, false, nil)", ep, ok, epErr)
			}
		})
	}

	shapeCases := []struct {
		name        string
		op          string
		outShape    []int64
		rightVector bool
		paramShape  []int64
		wantScalar  bool
		wantOK      bool
	}{
		{"param_rank_gt_out", "MatMulInteger", []int64{4}, false, []int64{1, 4}, false, false},
		{"param_zero_dim", "MatMulInteger", []int64{0, 4}, false, []int64{0}, false, false},
		{"conv_bad_rank", "ConvInteger", []int64{2, 4}, false, []int64{4, 1}, false, false},
		{"conv4d_bad_c", "ConvInteger", []int64{1, 4, 3, 3}, false, []int64{1, 5, 1, 1}, false, false},
		{"conv3d_1xCx1", "ConvInteger", []int64{1, 4, 3}, false, []int64{1, 4, 1}, false, true},
		{"conv3d_bad_c", "ConvInteger", []int64{1, 4, 3}, false, []int64{5, 1}, false, false},
		{"matmul_right_vector", "MatMulInteger", []int64{4}, true, []int64{4}, false, false},
		{"matmul_bad_ndim", "MatMulInteger", []int64{2, 4}, false, []int64{3}, false, false},
		{"matmul_non_one_lead", "MatMulInteger", []int64{2, 4}, false, []int64{2, 4}, false, false},
	}

	for _, tc := range shapeCases {
		t.Run(tc.name, func(t *testing.T) {
			isScalar, ok := matchQuantEpilogueShape(tc.op, tc.outShape, tc.rightVector, tc.paramShape)
			if isScalar != tc.wantScalar || ok != tc.wantOK {
				t.Fatalf("matchQuantEpilogueShape = (%v, %v), want (%v, %v)", isScalar, ok, tc.wantScalar, tc.wantOK)
			}
		})
	}

	epPerRow := quantEpilogue{
		scale:   []float32{0.5, 2.0},
		bias:    []float32{-1.0, 1.0},
		hasBias: true,
		relu:    true,
		perRow:  true,
	}
	epPerRow.applyZeros(nil, 0, 2)
	dst := make([]float32, 6)
	epPerRow.applyZeros(dst, 2, 3)
	wantRow := []float32{0, 0, 0, 1, 1, 1}
	for i := range wantRow {
		if dst[i] != wantRow[i] {
			t.Fatalf("applyZeros perRow[%d] = %v, want %v", i, dst[i], wantRow[i])
		}
	}

	epPerCol := quantEpilogue{
		scale:   []float32{1, 1, 1},
		bias:    []float32{-2, 0, 3},
		hasBias: true,
		relu:    true,
		perRow:  false,
	}
	clear(dst)
	epPerCol.applyZeros(dst, 2, 3)
	wantCol := []float32{0, 0, 3, 0, 0, 3}
	for i := range wantCol {
		if dst[i] != wantCol[i] {
			t.Fatalf("applyZeros perCol[%d] = %v, want %v", i, dst[i], wantCol[i])
		}
	}
}
