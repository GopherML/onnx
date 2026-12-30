//go:build vulkan

package onnx

import (
	"context"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func requireVulkan(t *testing.T) {
	t.Helper()
	device, err := gpu.OpenVulkan()
	if err != nil {
		t.Skipf("Vulkan device unavailable in this build or host: %v", err)
	}
	_ = device.Close()
}

func assertNoNaNOutputs(t *testing.T, outputs []NamedTensor) {
	t.Helper()
	for _, out := range outputs {
		if out.Tensor.DataType() != Float32 {
			continue
		}
		vals, err := out.Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range vals {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("output %q[%d] is non-finite: %g", out.Name, i, v)
			}
		}
	}
}

func buildVulkanTwoLayerTransformerGraph(tb testing.TB, batch, seqLen, heads, headDim, ffn int64, approximate string) []byte {
	tb.Helper()
	layerData := buildGeluTransformerEncoderBlockGraph(tb, batch, seqLen, heads, headDim, ffn, approximate)
	var base onnxpb.ModelProto
	if err := proto.Unmarshal(layerData, &base); err != nil {
		tb.Fatal(err)
	}

	hidden := heads * headDim
	combined := &onnxpb.ModelProto{
		IrVersion:    base.IrVersion,
		ProducerName: proto.String("onnx-vulkan-test"),
		OpsetImport:  base.OpsetImport,
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("two_layer_gelu_transformer"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seqLen, hidden})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{batch, seqLen, hidden})},
		},
	}

	inName := base.Graph.Input[0].GetName()
	outName := base.Graph.Output[0].GetName()

	for layer := 0; layer < 2; layer++ {
		prefix := "l0_"
		prevOut := "x"
		nextOut := "l0_out"
		if layer == 1 {
			prefix = "l1_"
			prevOut = "l0_out"
			nextOut = "y"
		}
		rename := func(name string) string {
			if name == "" {
				return ""
			}
			if name == inName {
				return prevOut
			}
			if name == outName {
				return nextOut
			}
			return prefix + name
		}

		for _, init := range base.Graph.Initializer {
			cloned := proto.Clone(init).(*onnxpb.TensorProto)
			cloned.Name = proto.String(rename(init.GetName()))
			combined.Graph.Initializer = append(combined.Graph.Initializer, cloned)
		}
		for _, node := range base.Graph.Node {
			cloned := proto.Clone(node).(*onnxpb.NodeProto)
			cloned.Name = proto.String(prefix + node.GetName())
			for i, in := range cloned.Input {
				cloned.Input[i] = rename(in)
			}
			for i, out := range cloned.Output {
				cloned.Output[i] = rename(out)
			}
			combined.Graph.Node = append(combined.Graph.Node, cloned)
		}
	}

	raw, err := proto.Marshal(combined)
	if err != nil {
		tb.Fatal(err)
	}
	return raw
}

func buildVulkanCNNBlockGraph(tb testing.TB, batch int64) []byte {
	tb.Helper()
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-vulkan-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(18)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("vulkan_cnn_bn_gap_gemm"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, 3, 16, 16})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("logits", []int64{batch, 6})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("c1_w", []int64{8, 3, 3, 3}, deterministicFloats(8*3*3*3, 8101)),
				makeFloatInitializer("c1_b", []int64{8}, deterministicFloats(8, 8102)),
				makeFloatInitializer("bn1_scale", []int64{8}, []float32{0.9, 1.1, 0.8, 1.2, 1.0, 0.7, 1.3, 0.95}),
				makeFloatInitializer("bn1_bias", []int64{8}, deterministicFloats(8, 8103)),
				makeFloatInitializer("bn1_mean", []int64{8}, deterministicFloats(8, 8104)),
				makeFloatInitializer("bn1_var", []int64{8}, []float32{0.8, 1.1, 0.9, 1.3, 0.7, 1.2, 1.0, 0.85}),
				makeFloatInitializer("c2_w", []int64{12, 8, 3, 3}, deterministicFloats(12*8*3*3, 8105)),
				makeFloatInitializer("c2_b", []int64{12}, deterministicFloats(12, 8106)),
				makeFloatInitializer("bn2_scale", []int64{12}, []float32{1.0, 0.85, 1.15, 0.9, 1.05, 0.8, 1.2, 0.95, 1.1, 0.75, 1.25, 0.92}),
				makeFloatInitializer("bn2_bias", []int64{12}, deterministicFloats(12, 8107)),
				makeFloatInitializer("bn2_mean", []int64{12}, deterministicFloats(12, 8108)),
				makeFloatInitializer("bn2_var", []int64{12}, []float32{0.9, 1.0, 1.2, 0.8, 1.1, 0.95, 1.3, 0.85, 1.05, 0.75, 1.15, 0.88}),
				makeFloatInitializer("fc_w", []int64{12, 6}, deterministicFloats(12*6, 8109)),
				makeFloatInitializer("fc_b", []int64{6}, deterministicFloats(6, 8110)),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("conv1"),
					OpType: proto.String("Conv"),
					Input:  []string{"x", "c1_w", "c1_b"},
					Output: []string{"c1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
					},
				},
				{
					Name:   proto.String("bn1"),
					OpType: proto.String("BatchNormalization"),
					Input:  []string{"c1", "bn1_scale", "bn1_bias", "bn1_mean", "bn1_var"},
					Output: []string{"b1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				{Name: proto.String("relu1"), OpType: proto.String("Relu"), Input: []string{"b1"}, Output: []string{"r1"}},
				{
					Name:   proto.String("pool1"),
					OpType: proto.String("MaxPool"),
					Input:  []string{"r1"},
					Output: []string{"p1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
						{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}},
					},
				},
				{
					Name:   proto.String("conv2"),
					OpType: proto.String("Conv"),
					Input:  []string{"p1", "c2_w", "c2_b"},
					Output: []string{"c2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
					},
				},
				{
					Name:   proto.String("bn2"),
					OpType: proto.String("BatchNormalization"),
					Input:  []string{"c2", "bn2_scale", "bn2_bias", "bn2_mean", "bn2_var"},
					Output: []string{"b2"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				{Name: proto.String("relu2"), OpType: proto.String("Relu"), Input: []string{"b2"}, Output: []string{"r2"}},
				{Name: proto.String("gap"), OpType: proto.String("GlobalAveragePool"), Input: []string{"r2"}, Output: []string{"g"}},
				{Name: proto.String("flat"), OpType: proto.String("Flatten"), Input: []string{"g"}, Output: []string{"f"}},
				{Name: proto.String("fc"), OpType: proto.String("Gemm"), Input: []string{"f", "fc_w", "fc_b"}, Output: []string{"logits"}},
			},
		},
	}

	raw, err := proto.Marshal(model)
	if err != nil {
		tb.Fatal(err)
	}
	return raw
}

func buildVulkanRFDETRCompositeGraph(tb testing.TB) []byte {
	tb.Helper()
	gridVals := []float32{
		-0.7, -0.5, 0.2, -0.3,
		-0.1, 0.4, 0.6, 0.8,
	}
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(9),
		ProducerName: proto.String("onnx-vulkan-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(18)}},
		Graph: &onnxpb.GraphProto{
			Name:  proto.String("vulkan_rfdetr_composite"),
			Input: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{1, 4, 4, 4})},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("topk_gathered", []int64{1, 8, 4, 2}),
				makeFixedFloatValueInfo("rmax", []int64{1, 4, 2}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("conv_w", []int64{4, 4, 1, 1}, deterministicFloats(4*4, 9201)),
				makeFloatInitializer("conv_b", []int64{4}, deterministicFloats(4, 9202)),
				makeFloatInitializer("ln_scale", []int64{4}, []float32{1.0, 0.9, 1.1, 1.05}),
				makeFloatInitializer("ln_bias", []int64{4}, deterministicFloats(4, 9203)),
				makeInt64Initializer("repeats", []int64{4}, []int64{1, 2, 1, 1}),
				makeInt64Initializer("topk_k", []int64{1}, []int64{2}),
				makeFloatInitializer("grid", []int64{1, 2, 2, 2}, gridVals),
				makeFloatInitializer("ein_w", []int64{4, 4}, deterministicFloats(4*4, 9204)),
				makeInt64Initializer("rmax_axes", []int64{1}, []int64{-1}),
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("conv"),
					OpType: proto.String("Conv"),
					Input:  []string{"x", "conv_w", "conv_b"},
					Output: []string{"c"},
				},
				{
					Name:   proto.String("ln"),
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"c", "ln_scale", "ln_bias"},
					Output: []string{"ln_out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				{
					Name:   proto.String("tile"),
					OpType: proto.String("Tile"),
					Input:  []string{"ln_out", "repeats"},
					Output: []string{"tiled"},
				},
				{
					Name:   proto.String("topk"),
					OpType: proto.String("TopK"),
					Input:  []string{"tiled", "topk_k"},
					Output: []string{"topk_vals", "topk_idxs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("largest"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
						{Name: proto.String("sorted"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					Name:   proto.String("gather_elems"),
					OpType: proto.String("GatherElements"),
					Input:  []string{"tiled", "topk_idxs"},
					Output: []string{"gathered"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
					},
				},
				{
					Name:   proto.String("add_tg"),
					OpType: proto.String("Add"),
					Input:  []string{"topk_vals", "gathered"},
					Output: []string{"topk_gathered"},
				},
				{
					Name:   proto.String("grid_sample"),
					OpType: proto.String("GridSample"),
					Input:  []string{"ln_out", "grid"},
					Output: []string{"gs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bilinear")},
						{Name: proto.String("padding_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("zeros")},
						{Name: proto.String("align_corners"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
				{
					Name:   proto.String("einsum"),
					OpType: proto.String("Einsum"),
					Input:  []string{"gs", "ein_w"},
					Output: []string{"ein"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("equation"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bchw,cd->bdhw")},
					},
				},
				{
					Name:   proto.String("sin"),
					OpType: proto.String("Sin"),
					Input:  []string{"ein"},
					Output: []string{"sin_out"},
				},
				{
					Name:   proto.String("cos"),
					OpType: proto.String("Cos"),
					Input:  []string{"ein"},
					Output: []string{"cos_out"},
				},
				{
					Name:   proto.String("add_sc"),
					OpType: proto.String("Add"),
					Input:  []string{"sin_out", "cos_out"},
					Output: []string{"sc"},
				},
				{
					Name:   proto.String("reduce_max"),
					OpType: proto.String("ReduceMax"),
					Input:  []string{"sc", "rmax_axes"},
					Output: []string{"rmax"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
			},
		},
	}

	raw, err := proto.Marshal(model)
	if err != nil {
		tb.Fatal(err)
	}
	return raw
}

type vulkanPrecisionCase struct {
	name string
	wp   WeightPrecision
	ap   ActivationPrecision
	atol float64
	rtol float64
}

func runVulkanParityCase(t *testing.T, graphBytes []byte, cpuOutputs []NamedTensor, inputs map[string]*Tensor, dev Device, prec vulkanPrecisionCase) SessionGPUStats {
	t.Helper()
	gpuModel := loadedModel(t, graphBytes, Options{
		Limits: largeModelLimits(),
		Execution: ExecutionOptions{
			Device:              dev,
			WeightPrecision:     prec.wp,
			ActivationPrecision: prec.ap,
		},
	})
	gpuSess := modelSession(t, gpuModel)
	gpuOutputs, err := gpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertNoNaNOutputs(t, gpuOutputs)
	stats, err := gpuSess.GPUStats()
	if err != nil {
		t.Fatal(err)
	}
	if !stats.Active || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
		t.Fatalf("%s/%s stats = %+v, want Active=true HostFallbackOps=0 ScopeSubmits=1", dev, prec.name, stats)
	}

	dist := compareOutputsAgainstCPU(t, cpuOutputs, gpuOutputs, prec.atol, prec.rtol)
	t.Logf("%s/%s: ops=%d fallback=%d submits=%d downloads=%d p50=%.3e p95=%.3e maxAbs=%.3e",
		dev, prec.name, stats.DeviceOps, stats.HostFallbackOps, stats.ScopeSubmits, stats.HostDownloads,
		dist.p50, dist.p95, dist.maxAbs)
	return stats
}

func TestVulkanTransformerBlockParity(t *testing.T) {
	requireVulkan(t)
	const (
		batch   int64 = 2
		seqLen  int64 = 8
		heads   int64 = 4
		headDim int64 = 16
		ffn     int64 = 128
	)

	hidden := heads * headDim
	x, err := NewFloat32([]int64{batch, seqLen, hidden}, deterministicFloats(int(batch*seqLen*hidden), 7201))
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": x}

	graphBytes := buildVulkanTwoLayerTransformerGraph(t, batch, seqLen, heads, headDim, ffn, "tanh")
	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []vulkanPrecisionCase{
		{name: "fp32", wp: WeightFloat32, ap: ActivationFloat32, atol: 1e-4, rtol: 1e-4},
		{name: "fp16", wp: WeightFloat16, ap: ActivationFloat16, atol: 2e-2, rtol: 2e-2},
	}

	for _, dev := range []Device{DeviceVulkan, DeviceGPU} {
		for _, tc := range cases {
			t.Run(dev.String()+"_"+tc.name, func(t *testing.T) {
				runVulkanParityCase(t, graphBytes, cpuOutputs, inputs, dev, tc)
			})
		}
	}
}

func TestVulkanCNNBlockParity(t *testing.T) {
	requireVulkan(t)
	const batch int64 = 2
	x, err := NewFloat32([]int64{batch, 3, 16, 16}, deterministicFloats(int(batch*3*16*16), 8201))
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": x}

	graphBytes := buildVulkanCNNBlockGraph(t, batch)
	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []vulkanPrecisionCase{
		{name: "fp32", wp: WeightFloat32, ap: ActivationFloat32, atol: 1e-4, rtol: 1e-4},
		{name: "fp16", wp: WeightFloat16, ap: ActivationFloat16, atol: 2e-2, rtol: 2e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVulkanParityCase(t, graphBytes, cpuOutputs, inputs, DeviceVulkan, tc)
		})
	}
}

func TestVulkanRFDETRCompositeParity(t *testing.T) {
	requireVulkan(t)
	x, err := NewFloat32([]int64{1, 4, 4, 4}, deterministicFloats(1*4*4*4, 9301))
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": x}

	graphBytes := buildVulkanRFDETRCompositeGraph(t)
	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []vulkanPrecisionCase{
		{name: "fp32", wp: WeightFloat32, ap: ActivationFloat32, atol: 1e-4, rtol: 1e-4},
		{name: "fp16", wp: WeightFloat16, ap: ActivationFloat16, atol: 2e-2, rtol: 2e-2},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVulkanParityCase(t, graphBytes, cpuOutputs, inputs, DeviceVulkan, tc)
		})
	}
}

func TestVulkanBatchedEinsumParity(t *testing.T) {
	requireVulkan(t)
	model := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-vulkan-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(18)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("vulkan_batched_einsum"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("a", []int64{2, 3, 4}),
				makeFixedFloatValueInfo("b", []int64{2, 4, 5}),
			},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 3, 5})},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("einsum3d"),
					OpType: proto.String("Einsum"),
					Input:  []string{"a", "b"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("equation"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("bmk,bkn->bmn")},
					},
				},
			},
		},
	}
	graphBytes, err := proto.Marshal(model)
	if err != nil {
		t.Fatal(err)
	}
	a, err := NewFloat32([]int64{2, 3, 4}, deterministicFloats(2*3*4, 9401))
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewFloat32([]int64{2, 4, 5}, deterministicFloats(2*4*5, 9402))
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"a": a, "b": b}
	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cases := []vulkanPrecisionCase{
		{name: "fp32", wp: WeightFloat32, ap: ActivationFloat32, atol: 1e-4, rtol: 1e-4},
		{name: "fp16", wp: WeightFloat16, ap: ActivationFloat16, atol: 2e-2, rtol: 2e-2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVulkanParityCase(t, graphBytes, cpuOutputs, inputs, DeviceVulkan, tc)
		})
	}
}

func TestVulkanQDQParity(t *testing.T) {
	requireVulkan(t)

	convW := make([]int32, 3*2*3*3)
	for i := range convW {
		convW[i] = int32(((i * 17) % 41) - 20)
	}
	mmW := make([]int32, 12*4)
	for i := range mmW {
		mmW[i] = int32(((i * 13) % 31) - 15)
	}

	wire := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-vulkan-test"),
		OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("vulkan_qdq_conv_relu_matmul"),
			Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{1, 2, 4, 4})},
			Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 4})},
			Initializer: []*onnxpb.TensorProto{
				makeFloatInitializer("act_scale", nil, []float32{0.05}),
				{Name: proto.String("act_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)), RawData: []byte{128}},
				{Name: proto.String("conv_w_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{3, 2, 3, 3}, Int32Data: convW},
				makeFloatInitializer("conv_w_scale", []int64{3}, []float32{0.05, 0.08, 0.06}),
				{Name: proto.String("conv_w_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{3}, Int32Data: []int32{0, 1, -2}},
				makeFloatInitializer("conv_b", []int64{3}, []float32{0.1, -0.2, 0.05}),
				makeInt64Initializer("reshape_shape", []int64{2}, []int64{1, 12}),
				{Name: proto.String("mm_w_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{12, 4}, Int32Data: mmW},
				makeFloatInitializer("mm_w_scale", nil, []float32{0.04}),
				{Name: proto.String("mm_w_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Int32Data: []int32{0}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("q_act"), OpType: proto.String("QuantizeLinear"), Input: []string{"x", "act_scale", "act_zp"}, Output: []string{"x_q"}},
				{Name: proto.String("dq_act"), OpType: proto.String("DequantizeLinear"), Input: []string{"x_q", "act_scale", "act_zp"}, Output: []string{"x_dq"}},
				{
					Name:   proto.String("dq_conv_w"),
					OpType: proto.String("DequantizeLinear"),
					Input:  []string{"conv_w_q", "conv_w_scale", "conv_w_zp"},
					Output: []string{"conv_w_f32"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				},
				{Name: proto.String("conv"), OpType: proto.String("Conv"), Input: []string{"x_dq", "conv_w_f32", "conv_b"}, Output: []string{"conv_out"}},
				{Name: proto.String("relu"), OpType: proto.String("Relu"), Input: []string{"conv_out"}, Output: []string{"relu_out"}},
				{Name: proto.String("reshape"), OpType: proto.String("Reshape"), Input: []string{"relu_out", "reshape_shape"}, Output: []string{"flat"}},
				{Name: proto.String("dq_mm_w"), OpType: proto.String("DequantizeLinear"), Input: []string{"mm_w_q", "mm_w_scale", "mm_w_zp"}, Output: []string{"mm_w_f32"}},
				{Name: proto.String("matmul"), OpType: proto.String("MatMul"), Input: []string{"flat", "mm_w_f32"}, Output: []string{"y"}},
			},
		},
	}

	graphBytes, err := proto.Marshal(wire)
	if err != nil {
		t.Fatal(err)
	}

	x, err := NewFloat32([]int64{1, 2, 4, 4}, deterministicFloats(2*4*4, 9501))
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": x}

	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []vulkanPrecisionCase{
		{name: "fp32", wp: WeightFloat32, ap: ActivationFloat32, atol: 1e-4, rtol: 1e-4},
		{name: "fp16", wp: WeightFloat16, ap: ActivationFloat16, atol: 2e-2, rtol: 2e-2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVulkanParityCase(t, graphBytes, cpuOutputs, inputs, DeviceVulkan, tc)
		})
	}
}

func TestVulkanDynamicQuantParity(t *testing.T) {
	requireVulkan(t)

	const (
		batch = 1
		seq   = 4
		kDim  = 8
		nDim  = 6
	)

	wQ := make([]byte, kDim*nDim)
	wK := make([]byte, kDim*nDim)
	wV := make([]byte, kDim*nDim)
	for i := range kDim * nDim {
		wQ[i] = byte(int8((i*7)%19 - 9))
		wK[i] = byte(int8((i*11)%23 - 11))
		wV[i] = byte(uint8(100 + (i*13)%50))
	}

	zpKPerCol := []byte{0xfe, 0, 3, 0xff, 2, 1} // int8: -2, 0, 3, -1, 2, 1
	biasQ := []float32{0.1, -0.2, 0.3, -0.4, 0.5, -0.6}
	biasK := []float32{-0.15, 0.25, -0.35, 0.45, -0.55, 0.65}
	biasV := []float32{0.05, 0.1, -0.05, -0.1, 0.2, -0.2}

	wire := buildDynamicQuantGraphModel(
		11,
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{batch, seq, kDim})},
		[]*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("out", []int64{batch, seq, nDim})},
		[]*onnxpb.TensorProto{
			{Name: proto.String("w_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{kDim, nDim}, RawData: wQ},
			{Name: proto.String("zp_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), RawData: []byte{1}},
			makeFloatInitializer("s_q", nil, []float32{0.025}),
			makeFloatInitializer("b_q", []int64{nDim}, biasQ),

			{Name: proto.String("w_k"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{kDim, nDim}, RawData: wK},
			{Name: proto.String("zp_k"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{nDim}, RawData: zpKPerCol},
			makeFloatInitializer("s_k", nil, []float32{0.03}),
			makeFloatInitializer("b_k", []int64{nDim}, biasK),

			{Name: proto.String("w_v"), DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)), Dims: []int64{kDim, nDim}, RawData: wV},
			{Name: proto.String("zp_v"), DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)), RawData: []byte{120}},
			makeFloatInitializer("s_v", nil, []float32{0.02}),
			makeFloatInitializer("b_v", []int64{nDim}, biasV),
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("dql"), OpType: proto.String("DynamicQuantizeLinear"), Input: []string{"x"}, Output: []string{"x_q", "x_s", "x_zp"}},

			{Name: proto.String("mm_q"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w_q", "x_zp", "zp_q"}, Output: []string{"q_i32"}},
			{Name: proto.String("cast_q"), OpType: proto.String("Cast"), Input: []string{"q_i32"}, Output: []string{"q_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_sq"), OpType: proto.String("Mul"), Input: []string{"x_s", "s_q"}, Output: []string{"sc_q"}},
			{Name: proto.String("mul_q"), OpType: proto.String("Mul"), Input: []string{"q_f32", "sc_q"}, Output: []string{"q_scaled"}},
			{Name: proto.String("add_q"), OpType: proto.String("Add"), Input: []string{"q_scaled", "b_q"}, Output: []string{"q_out"}},

			{Name: proto.String("mm_k"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w_k", "x_zp", "zp_k"}, Output: []string{"k_i32"}},
			{Name: proto.String("cast_k"), OpType: proto.String("Cast"), Input: []string{"k_i32"}, Output: []string{"k_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_sk"), OpType: proto.String("Mul"), Input: []string{"x_s", "s_k"}, Output: []string{"sc_k"}},
			{Name: proto.String("mul_k"), OpType: proto.String("Mul"), Input: []string{"k_f32", "sc_k"}, Output: []string{"k_scaled"}},
			{Name: proto.String("add_k"), OpType: proto.String("Add"), Input: []string{"k_scaled", "b_k"}, Output: []string{"k_out"}},

			{Name: proto.String("mm_v"), OpType: proto.String("MatMulInteger"), Input: []string{"x_q", "w_v", "x_zp", "zp_v"}, Output: []string{"v_i32"}},
			{Name: proto.String("cast_v"), OpType: proto.String("Cast"), Input: []string{"v_i32"}, Output: []string{"v_f32"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
			{Name: proto.String("mul_sv"), OpType: proto.String("Mul"), Input: []string{"x_s", "s_v"}, Output: []string{"sc_v"}},
			{Name: proto.String("mul_v"), OpType: proto.String("Mul"), Input: []string{"v_f32", "sc_v"}, Output: []string{"v_scaled"}},
			{Name: proto.String("add_v"), OpType: proto.String("Add"), Input: []string{"v_scaled", "b_v"}, Output: []string{"v_out"}},

			{Name: proto.String("add_qk"), OpType: proto.String("Add"), Input: []string{"q_out", "k_out"}, Output: []string{"qk"}},
			{Name: proto.String("add_qkv"), OpType: proto.String("Add"), Input: []string{"qk", "v_out"}, Output: []string{"out"}},
		},
	)

	graphBytes, err := proto.Marshal(wire)
	if err != nil {
		t.Fatal(err)
	}

	// Use an asymmetric range whose integer span (11 - (-8) = 19) is odd and
	// coprime to 255 = 3*5*17 so neither zp nor src[idx]/scale can land on an
	// exact .5 quantization tie (a span of 18 shares factor 3 with 255 and puts
	// multiples of 3 on exact .5 ties that flip across hardware FMA/rcp rounding).
	xVals := make([]float32, batch*seq*kDim)
	for i := range xVals {
		xVals[i] = float32((i*7)%20-8) * 0.13
	}
	x, err := NewFloat32([]int64{batch, seq, kDim}, xVals)
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": x}

	cpuModel := loadedModel(t, graphBytes, Options{Limits: largeModelLimits()})
	cpuOutputs, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	cases := []vulkanPrecisionCase{
		{name: "fp32", wp: WeightFloat32, ap: ActivationFloat32, atol: 1e-4, rtol: 1e-4},
		{name: "fp16", wp: WeightFloat16, ap: ActivationFloat16, atol: 2e-2, rtol: 2e-2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			runVulkanParityCase(t, graphBytes, cpuOutputs, inputs, DeviceVulkan, tc)
		})
	}
}

func TestVulkanDETRProposalValidityMaskSingleScope(t *testing.T) {
	requireVulkan(t)
	verifyDETRProposalValidityMaskSingleScope(t, DeviceVulkan)
}

func TestVulkanDETRZeroElemAndMultiAxisSliceSingleScope(t *testing.T) {
	requireVulkan(t)
	verifyDETRZeroElemAndMultiAxisSliceSingleScope(t, DeviceVulkan)
}
