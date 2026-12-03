package onnx

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/itsmontoya/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

// BenchmarkMetalVsCPU compares warm CPU and opt-in Metal execution across
// FP32, FP16, and BF16 resident weights on checked-in inference fixtures
// (mlp.onnx), a 100%-resident FFN graph, a fully resident MLP graph
// (Gemm -> Relu -> Gemm, formerly hybrid in ONNX-01), and a complete
// resident Transformer encoder block.
func BenchmarkMetalVsCPU(b *testing.B) {
	const (
		vocab  int64 = 4096
		hidden int64 = 1024
		ffn    int64 = 4096
	)

	residentGraph := buildResidentTransformerFFNLikeGraph(b, vocab, hidden, ffn)
	hybridGraph := buildHybridMLPONNXGraph(b, hidden, ffn)

	modes := []struct {
		name      string
		execution ExecutionOptions
	}{
		{"CPU", ExecutionOptions{Device: DeviceCPU}},
		{"Metal_FP32", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32}},
		{"Metal_FP16", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16}},
		{"Metal_BF16", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightBFloat16}},
	}

	cnnModes := []struct {
		name      string
		execution ExecutionOptions
	}{
		{"CPU", ExecutionOptions{Device: DeviceCPU}},
		{"Metal_FP32", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat32}},
		{"Metal_FP16", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16}},
		{"Metal_FP16_ActFP16", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16}},
		{"Metal_BF16", ExecutionOptions{Device: DeviceMetal, WeightPrecision: WeightBFloat16}},
	}

	for _, fixture := range inferenceFixtures(b) {
		if fixture.Model.Path != "inference/models/mlp.onnx" {
			continue
		}

		b.Run("Fixture_"+fixture.Name, func(group *testing.B) {
			modelData, readErr := fixture.Model.read()
			if readErr != nil {
				group.Fatal(readErr)
			}

			inputs, inputErr := fixture.readInputs()
			if inputErr != nil {
				group.Fatal(inputErr)
			}

			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, modelData, inputs, mode.execution)
				})
			}
		})
	}

	for _, batch := range []int64{1, 32} {
		b.Run(fmt.Sprintf("ResidentFFN_M%d", batch), func(group *testing.B) {
			rows := make([]int64, batch)
			for i := range rows {
				rows[i] = int64(i*7) % vocab
			}

			indices, err := NewInt64([]int64{batch}, rows)
			if err != nil {
				group.Fatal(err)
			}

			residual, err := NewFloat32([]int64{batch, hidden}, deterministicFloats(int(batch*hidden), 101))
			if err != nil {
				group.Fatal(err)
			}

			scale, err := NewFloat32([]int64{batch, ffn}, deterministicFloats(int(batch*ffn), 202))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{
				"indices":  indices,
				"residual": residual,
				"scale":    scale,
			}

			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, residentGraph, inputs, mode.execution)
				})
			}
		})

		b.Run(fmt.Sprintf("HybridMLP_M%d", batch), func(group *testing.B) {
			features, err := NewFloat32([]int64{batch, hidden}, deterministicFloats(int(batch*hidden), 303))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"features": features}
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, hybridGraph, inputs, mode.execution)
				})
			}
		})
	}

	transformerConfigs := []struct {
		name    string
		batch   int64
		seqLen  int64
		heads   int64
		headDim int64
		ffn     int64
	}{
		{"TransformerBlock_B1_S16", 1, 16, 8, 64, 2048},
		{"TransformerBlock_B4_S32", 4, 32, 8, 64, 2048},
	}

	for _, cfg := range transformerConfigs {
		b.Run(cfg.name, func(group *testing.B) {
			graph := buildTransformerEncoderBlockGraph(group, cfg.batch, cfg.seqLen, cfg.heads, cfg.headDim, cfg.ffn)
			hiddenDim := cfg.heads * cfg.headDim
			x, err := NewFloat32([]int64{cfg.batch, cfg.seqLen, hiddenDim}, deterministicFloats(int(cfg.batch*cfg.seqLen*hiddenDim), 1201))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"x": x}
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, graph, inputs, mode.execution)
				})
			}
		})
	}

	geluTransformerConfigs := []struct {
		name        string
		batch       int64
		seqLen      int64
		heads       int64
		headDim     int64
		ffn         int64
		approximate string
	}{
		{"GeluTransformerBlock_B1_S16", 1, 16, 8, 64, 2048, "none"},
		{"GeluTransformerBlock_B4_S32", 4, 32, 8, 64, 2048, "none"},
		{"GeluTanhTransformerBlock_B4_S32", 4, 32, 8, 64, 2048, "tanh"},
	}

	for _, cfg := range geluTransformerConfigs {
		b.Run(cfg.name, func(group *testing.B) {
			graph := buildGeluTransformerEncoderBlockGraph(group, cfg.batch, cfg.seqLen, cfg.heads, cfg.headDim, cfg.ffn, cfg.approximate)
			hiddenDim := cfg.heads * cfg.headDim
			x, err := NewFloat32([]int64{cfg.batch, cfg.seqLen, hiddenDim}, deterministicFloats(int(cfg.batch*cfg.seqLen*hiddenDim), 1251))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"x": x}
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, graph, inputs, mode.execution)
				})
			}
		})
	}

	pytorchStyleConfigs := []struct {
		name    string
		batch   int64
		seqLen  int64
		heads   int64
		headDim int64
		ffn     int64
	}{
		{"PyTorchStyleBlock_B1_S16", 1, 16, 8, 64, 2048},
		{"PyTorchStyleBlock_B4_S32", 4, 32, 8, 64, 2048},
	}

	for _, cfg := range pytorchStyleConfigs {
		b.Run(cfg.name, func(group *testing.B) {
			graph := buildPyTorchStyleBlockGraph(group, cfg.batch, cfg.seqLen, cfg.heads, cfg.headDim, cfg.ffn)
			hiddenDim := cfg.heads * cfg.headDim
			x, err := NewFloat32([]int64{cfg.batch, cfg.seqLen, hiddenDim}, deterministicFloats(int(cfg.batch*cfg.seqLen*hiddenDim), 1301))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"x": x}
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, graph, inputs, mode.execution)
				})
			}
		})
	}

	for _, batch := range []int64{1, 32} {
		b.Run(fmt.Sprintf("MNIST_CNN_B%d", batch), func(group *testing.B) {
			graph := buildMNISTCNNGraph(group, batch)
			x, err := NewFloat32([]int64{batch, 1, 28, 28}, deterministicFloats(int(batch*28*28), 1401))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"x": x}
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, graph, inputs, mode.execution)
				})
			}
		})
	}

	for _, batch := range []int64{1, 16} {
		b.Run(fmt.Sprintf("ResNetBottleneck_B%d", batch), func(group *testing.B) {
			graph := buildResNetBottleneckConcatGraph(group, batch, 64, 32, 32)
			x, err := NewFloat32([]int64{batch, 64, 32, 32}, deterministicFloats(int(batch*64*32*32), 1501))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"x": x}
			for _, mode := range cnnModes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, graph, inputs, mode.execution)
				})
			}
		})
	}

	b.Run("AttentionQKTranspose_B4_S32", func(group *testing.B) {
		const (
			batch   int64 = 4
			heads   int64 = 8
			seqLen  int64 = 32
			headDim int64 = 64
		)

		graph := buildAttentionQKTransposeGraph(group, batch, heads, seqLen, headDim)
		elemCount := int(batch * heads * seqLen * headDim)
		q, err := NewFloat32([]int64{batch, heads, seqLen, headDim}, deterministicFloats(elemCount, 1601))
		if err != nil {
			group.Fatal(err)
		}

		k, err := NewFloat32([]int64{batch, heads, seqLen, headDim}, deterministicFloats(elemCount, 1602))
		if err != nil {
			group.Fatal(err)
		}

		v, err := NewFloat32([]int64{batch, heads, seqLen, headDim}, deterministicFloats(elemCount, 1603))
		if err != nil {
			group.Fatal(err)
		}

		inputs := map[string]*Tensor{"q": q, "k": k, "v": v}
		for _, mode := range modes {
			group.Run(mode.name, func(sub *testing.B) {
				if mode.execution.Device == DeviceMetal && !metalAvailable() {
					sub.Skip("Metal device unavailable in this build or host")
				}

				benchmarkModelMode(sub, graph, inputs, mode.execution)
			})
		}
	})

	matMulAddMLPGraph := buildMatMulAddMLPGraph(b, hidden, ffn)
	for _, batch := range []int64{1, 32} {
		b.Run(fmt.Sprintf("MatMulAddMLP_M%d", batch), func(group *testing.B) {
			features, err := NewFloat32([]int64{batch, hidden}, deterministicFloats(int(batch*hidden), 1701))
			if err != nil {
				group.Fatal(err)
			}

			inputs := map[string]*Tensor{"features": features}
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, matMulAddMLPGraph, inputs, mode.execution)
				})
			}
		})
	}

	b.Run("DecomposedGeluLN_B4_S32", func(group *testing.B) {
		const (
			batch  int64 = 4
			seqLen int64 = 32
			dim    int64 = 512
			ffnDim int64 = 2048
		)

		graph := buildDecomposedGeluLNGraph(group, batch, seqLen, dim, ffnDim)
		x, err := NewFloat32([]int64{batch, seqLen, dim}, deterministicFloats(int(batch*seqLen*dim), 1801))
		if err != nil {
			group.Fatal(err)
		}

		inputs := map[string]*Tensor{"x": x}
		for _, mode := range modes {
			group.Run(mode.name, func(sub *testing.B) {
				if mode.execution.Device == DeviceMetal && !metalAvailable() {
					sub.Skip("Metal device unavailable in this build or host")
				}

				benchmarkModelMode(sub, graph, inputs, mode.execution)
			})
		}
	})

	b.Run("DecomposedTransformerBlock_B4_S32", func(group *testing.B) {
		const (
			batch   int64 = 4
			seqLen  int64 = 32
			heads   int64 = 8
			headDim int64 = 64
			ffnDim  int64 = 2048
		)

		graph := buildDecomposedTransformerBlockGraph(group, batch, seqLen, heads, headDim, ffnDim)
		hiddenDim := heads * headDim
		x, err := NewFloat32([]int64{batch, seqLen, hiddenDim}, deterministicFloats(int(batch*seqLen*hiddenDim), 1803))
		if err != nil {
			group.Fatal(err)
		}

		inputs := map[string]*Tensor{"x": x}
		for _, mode := range modes {
			group.Run(mode.name, func(sub *testing.B) {
				if mode.execution.Device == DeviceMetal && !metalAvailable() {
					sub.Skip("Metal device unavailable in this build or host")
				}

				benchmarkModelMode(sub, graph, inputs, mode.execution)
			})
		}
	})

	b.Run("ClipLeakyReluMLP_M32", func(group *testing.B) {
		const batch int64 = 32
		graph := buildClipLeakyReluMLPGraph(group, batch, hidden, ffn)
		features, err := NewFloat32([]int64{batch, hidden}, deterministicFloats(int(batch*hidden), 1802))
		if err != nil {
			group.Fatal(err)
		}

		inputs := map[string]*Tensor{"features": features}
		for _, mode := range modes {
			group.Run(mode.name, func(sub *testing.B) {
				if mode.execution.Device == DeviceMetal && !metalAvailable() {
					sub.Skip("Metal device unavailable in this build or host")
				}

				benchmarkModelMode(sub, graph, inputs, mode.execution)
			})
		}
	})

	b.Run("ONNX15SliceSplitHybrid_B4_S32", func(group *testing.B) {
		const (
			batch  int64 = 4
			seqLen int64 = 32
			dim    int64 = 512
		)

		graph := buildONNX15SliceSplitHybridGraph(group, seqLen, dim)
		x, err := NewFloat32([]int64{batch, seqLen, dim}, deterministicFloats(int(batch*seqLen*dim), 1821))
		if err != nil {
			group.Fatal(err)
		}

		inputs := map[string]*Tensor{"x": x}
		for _, mode := range modes {
			group.Run(mode.name, func(sub *testing.B) {
				if mode.execution.Device == DeviceMetal && !metalAvailable() {
					sub.Skip("Metal device unavailable in this build or host")
				}

				benchmarkModelMode(sub, graph, inputs, mode.execution)
			})
		}
	})

	b.Run("ONNX16CastPadExpandHybrid_B4_S32", func(group *testing.B) {
		const (
			batch  int64 = 4
			seqLen int64 = 32
			dim    int64 = 512
		)

		graph := buildONNX16CastPadExpandHybridGraph(group, seqLen, dim)
		x, err := NewFloat32([]int64{batch, seqLen, dim}, deterministicFloats(int(batch*seqLen*dim), 1921))
		if err != nil {
			group.Fatal(err)
		}

		inputs := map[string]*Tensor{"x": x}
		for _, mode := range modes {
			group.Run(mode.name, func(sub *testing.B) {
				if mode.execution.Device == DeviceMetal && !metalAvailable() {
					sub.Skip("Metal device unavailable in this build or host")
				}

				benchmarkModelMode(sub, graph, inputs, mode.execution)
			})
		}
	})

	mobileNetGraph := buildMobileNetV2StageGraph(b)
	for _, batch := range []int64{1, 16} {
		b.Run(fmt.Sprintf("MobileNetV2Stage_B%d", batch), func(group *testing.B) {
			inputs := makeMobileNetV2StageInputs(group, batch)
			for _, mode := range cnnModes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, mobileNetGraph, inputs, mode.execution)
				})
			}
		})
	}

	miniLMGraph := buildMiniLMEncoderGraph(b, 32)
	for _, batch := range []int64{1, 4} {
		b.Run(fmt.Sprintf("MiniLMEncoder_B%d_S32", batch), func(group *testing.B) {
			inputs := makeMiniLMEncoderInputs(group, batch, 32)
			for _, mode := range modes {
				group.Run(mode.name, func(sub *testing.B) {
					if mode.execution.Device == DeviceMetal && !metalAvailable() {
						sub.Skip("Metal device unavailable in this build or host")
					}

					benchmarkModelMode(sub, miniLMGraph, inputs, mode.execution)
				})
			}
		})
	}
}

func buildONNX16CastPadExpandHybridGraph(tb testing.TB, seqLen, dim int64) (data []byte) {
	tb.Helper()
	wInVals := deterministicFloats(int(dim*dim), 1922)
	for index := range wInVals {
		wInVals[index] *= 0.02
	}

	shiftVals := make([]float32, dim)
	for index := range shiftVals {
		shiftVals[index] = 2.5
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("onnx16_cast_pad_expand_hybrid"),
			Input: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}},
						}},
					}}},
				},
			},
			Output: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}},
						}},
					}}},
				},
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w_in", []int64{dim, dim}, wInVals),
				makeFloatInitializer("shift_25", []int64{1, 1, dim}, shiftVals),
				makeFloatInitializer("bias_vec", []int64{1, 1, dim}, deterministicFloats(int(dim), 1923)),
				makeFloatInitializer("w_out", []int64{dim, dim}, deterministicFloats(int(dim*dim), 1924)),
				{Name: proto.String("pads_reflect"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{1, 1}},
				{Name: proto.String("pads_crop"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{-1, -1}},
				{Name: proto.String("ax1"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm_in"), OpType: proto.String("MatMul"), Input: []string{"x", "w_in"}, Output: []string{"h_raw"}},
				{Name: proto.String("h_shift"), OpType: proto.String("Add"), Input: []string{"h_raw", "shift_25"}, Output: []string{"h_in"}},
				{Name: proto.String("h_shape"), OpType: proto.String("Shape"), Input: []string{"h_in"}, Output: []string{"h_dims"}},
				{Name: proto.String("expand_bias"), OpType: proto.String("Expand"), Input: []string{"bias_vec", "h_dims"}, Output: []string{"bias_exp"}},
				{Name: proto.String("cast_i64"), OpType: proto.String("Cast"), Input: []string{"h_in"}, Output: []string{"h_i64"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(7)}}},
				{Name: proto.String("cast_f32"), OpType: proto.String("Cast"), Input: []string{"h_i64"}, Output: []string{"h_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
				{Name: proto.String("pad_reflect"), OpType: proto.String("Pad"), Input: []string{"h_in", "pads_reflect", "", "ax1"}, Output: []string{"h_pad"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("reflect")}}},
				{Name: proto.String("pad_crop"), OpType: proto.String("Pad"), Input: []string{"h_pad", "pads_crop", "", "ax1"}, Output: []string{"h_crop"}},
				{Name: proto.String("add_cast"), OpType: proto.String("Add"), Input: []string{"h_crop", "h_f32"}, Output: []string{"h_sum"}},
				{Name: proto.String("add_bias"), OpType: proto.String("Add"), Input: []string{"h_sum", "bias_exp"}, Output: []string{"h_biased"}},
				{Name: proto.String("mm_out"), OpType: proto.String("MatMul"), Input: []string{"h_biased", "w_out"}, Output: []string{"proj"}},
				{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"proj"}, Output: []string{"y"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildONNX15SliceSplitHybridGraph(tb testing.TB, seqLen, dim int64) (data []byte) {
	tb.Helper()
	halfSeq := seqLen / 2
	halfDim := dim / 2
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("onnx15_slice_split_hybrid"),
			Input: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: seqLen}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: dim}},
						}},
					}}},
				},
			},
			Output: []*onnxpb.ValueInfoProto{
				{
					Name: proto.String("y"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(1),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: halfSeq}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: halfDim}},
						}},
					}}},
				},
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w_in", []int64{dim, dim}, deterministicFloats(int(dim*dim), 1822)),
				makeFloatInitializer("w_a", []int64{halfDim, halfDim}, deterministicFloats(int(halfDim*halfDim), 1823)),
				makeFloatInitializer("w_b", []int64{halfDim, halfDim}, deterministicFloats(int(halfDim*halfDim), 1824)),
				{Name: proto.String("s_front"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("e_front"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{halfSeq}},
				{Name: proto.String("s_back"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{halfSeq}},
				{Name: proto.String("e_back"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{seqLen}},
				{Name: proto.String("ax1"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("mm_in"), OpType: proto.String("MatMul"), Input: []string{"x", "w_in"}, Output: []string{"h_in"}},
				{
					Name:      proto.String("split"),
					OpType:    proto.String("Split"),
					Input:     []string{"h_in"},
					Output:    []string{"h_a", "h_b"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}, {Name: proto.String("num_outputs"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				},
				{Name: proto.String("slice_a"), OpType: proto.String("Slice"), Input: []string{"h_a", "s_front", "e_front", "ax1"}, Output: []string{"a_slice"}},
				{Name: proto.String("slice_b"), OpType: proto.String("Slice"), Input: []string{"h_b", "s_back", "e_back", "ax1"}, Output: []string{"b_slice"}},
				{Name: proto.String("b_shape"), OpType: proto.String("Shape"), Input: []string{"b_slice"}, Output: []string{"b_dims"}},
				{
					Name:   proto.String("cos_offset"),
					OpType: proto.String("ConstantOfShape"),
					Input:  []string{"b_dims"},
					Output: []string{"offset"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: makeFloatInitializer("fill", []int64{1}, []float32{0.25})},
					},
				},
				{Name: proto.String("b_shift"), OpType: proto.String("Add"), Input: []string{"b_slice", "offset"}, Output: []string{"b_shifted"}},
				{Name: proto.String("mm_a"), OpType: proto.String("MatMul"), Input: []string{"a_slice", "w_a"}, Output: []string{"a_proj"}},
				{Name: proto.String("mm_b"), OpType: proto.String("MatMul"), Input: []string{"b_shifted", "w_b"}, Output: []string{"b_proj"}},
				{Name: proto.String("merge"), OpType: proto.String("Add"), Input: []string{"a_proj", "b_proj"}, Output: []string{"sum"}},
				{Name: proto.String("act"), OpType: proto.String("Relu"), Input: []string{"sum"}, Output: []string{"y"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildClipLeakyReluMLPGraph(tb testing.TB, batch, hidden, ffn int64) (data []byte) {
	tb.Helper()
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("clip_leakyrelu_mlp"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("features", []int64{batch, hidden})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("output", []int64{batch, hidden})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w1", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 1811)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 1812)),
				makeFloatInitializer("w2", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 1813)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 1814)),
				makeFloatInitializer("cmin", nil, []float32{-6}),
				makeFloatInitializer("cmax", nil, []float32{6}),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("gemm1"), OpType: proto.String("Gemm"), Input: []string{"features", "w1", "b1"}, Output: []string{"h1"}},
				{
					Name:      proto.String("lrelu"),
					OpType:    proto.String("LeakyRelu"),
					Input:     []string{"h1"},
					Output:    []string{"h2"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.01)}},
				},
				{Name: proto.String("gemm2"), OpType: proto.String("Gemm"), Input: []string{"h2", "w2", "b2"}, Output: []string{"h3"}},
				{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"h3", "cmin", "cmax"}, Output: []string{"output"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(wire); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildAttentionQKTransposeGraph(tb testing.TB, batch, heads, seqLen, headDim int64) (data []byte) {
	tb.Helper()
	invSqrtD := float32(1.0 / math.Sqrt(float64(headDim)))
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-bench"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(17)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("attention_qk_transpose"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("q", []int64{batch, heads, seqLen, headDim}),
				makeFixedFloatValueInfo("k", []int64{batch, heads, seqLen, headDim}),
				makeFixedFloatValueInfo("v", []int64{batch, heads, seqLen, headDim}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("out", []int64{batch, heads, seqLen, headDim}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("attn_scale", nil, []float32{invSqrtD}),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("k_tr"),
					OpType: proto.String("Transpose"),
					Input:  []string{"k"},
					Output: []string{"k_t"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 3, 2}},
					},
				},
				{Name: proto.String("scores_mm"), OpType: proto.String("MatMul"), Input: []string{"q", "k_t"}, Output: []string{"scores"}},
				{Name: proto.String("scores_scale"), OpType: proto.String("Mul"), Input: []string{"scores", "attn_scale"}, Output: []string{"scaled"}},
				{
					Name:   proto.String("scores_sm"),
					OpType: proto.String("Softmax"),
					Input:  []string{"scaled"},
					Output: []string{"probs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
					},
				},
				{Name: proto.String("ctx_mm"), OpType: proto.String("MatMul"), Input: []string{"probs", "v"}, Output: []string{"out"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func buildMatMulAddMLPGraph(tb testing.TB, hidden, ffn int64) (data []byte) {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gpu-bench"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(17)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("matmul_add_mlp"),
			Input: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("features", "batch", hidden),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeDynamicFloatValueInfo("logits", "batch", hidden),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("w1", []int64{hidden, ffn}, deterministicFloats(int(hidden*ffn), 1711)),
				makeFloatInitializer("b1", []int64{ffn}, deterministicFloats(int(ffn), 1712)),
				makeFloatInitializer("w2", []int64{ffn, hidden}, deterministicFloats(int(ffn*hidden), 1713)),
				makeFloatInitializer("b2", []int64{hidden}, deterministicFloats(int(hidden), 1714)),
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("fc1_mm"), OpType: proto.String("MatMul"), Input: []string{"features", "w1"}, Output: []string{"h1_mm"}},
				{Name: proto.String("fc1_add"), OpType: proto.String("Add"), Input: []string{"h1_mm", "b1"}, Output: []string{"h1"}},
				{Name: proto.String("fc1_relu"), OpType: proto.String("Relu"), Input: []string{"h1"}, Output: []string{"h1_act"}},
				{Name: proto.String("fc2_mm"), OpType: proto.String("MatMul"), Input: []string{"h1_act", "w2"}, Output: []string{"h2_mm"}},
				{Name: proto.String("fc2_add"), OpType: proto.String("Add"), Input: []string{"h2_mm", "b2"}, Output: []string{"logits"}},
			},
		},
	}

	var err error
	if data, err = proto.Marshal(model); err != nil {
		tb.Fatal(err)
	}

	return data
}

func benchmarkModelMode(b *testing.B, modelBytesData []byte, inputs map[string]*Tensor, execution ExecutionOptions) {
	b.Helper()
	ctx := context.Background()
	model, err := LoadBytes(ctx, modelBytesData, Options{
		Limits:    largeModelLimits(),
		Execution: execution,
	})
	if err != nil {
		b.Fatal(err)
	}

	b.Cleanup(func() {
		if closeErr := model.Close(); closeErr != nil {
			b.Error(closeErr)
		}
	})

	session, err := model.NewSession()
	if err != nil {
		b.Fatal(err)
	}

	b.Cleanup(func() {
		if closeErr := session.Close(); closeErr != nil {
			b.Error(closeErr)
		}
	})

	// Warmup outside timed loop.
	if _, err = session.Run(ctx, inputs, RunOptions{}); err != nil {
		b.Fatal(err)
	}

	modelStats := model.GPUStats()
	sessStats, err := session.GPUStats()
	if err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err = session.Run(ctx, inputs, RunOptions{}); err != nil {
			b.Fatal(err)
		}
	}

	b.ReportMetric(float64(modelStats.WeightBytes), "gpu_wt_B")
	b.ReportMetric(float64(sessStats.DeviceOps), "device_ops")
	b.ReportMetric(float64(sessStats.HostFallbackOps), "fallback_ops")
	b.ReportMetric(float64(sessStats.ActivationBuffers), "gpu_act_bufs")
	b.ReportMetric(float64(sessStats.ActivationBytes), "gpu_act_B")
	b.ReportMetric(float64(sessStats.ScopeSubmits), "submits/op")
}
