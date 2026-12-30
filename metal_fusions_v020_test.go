package onnx

import (
	"context"
	"errors"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func makeConstFloat32(t *testing.T, shape []int64, vals []float32) *graph.Constant {
	t.Helper()
	tt, err := tensor.New(tensor.Float32, shape)
	if err != nil {
		t.Fatalf("tensor.New: %v", err)
	}
	dst, err := tt.Float32Values()
	if err != nil {
		t.Fatalf("Float32Values: %v", err)
	}
	copy(dst, vals)
	return graph.NewConstant("c", tt)
}

func makeTestLifetimes(t *testing.T, values []operators.Value, steps []operators.Step, outputNames map[string]int) *valueLifetimes {
	t.Helper()
	lt := &valueLifetimes{
		owners:    make([]int, len(values)),
		consumers: make([]int, len(values)),
		pinned:    make([]bool, len(values)),
	}
	for i, v := range values {
		lt.owners[i] = i
		if v.Input || v.Producer < 0 {
			lt.pinned[i] = true
		}
		if _, isOut := outputNames[v.Name]; isOut {
			lt.pinned[i] = true
		}
	}
	for _, st := range steps {
		for _, inIdx := range st.Inputs {
			if inIdx >= 0 && inIdx < len(values) {
				lt.consumers[inIdx]++
			}
		}
	}
	return lt
}

// TestDetectFusedLinearAndAddLayerNormPlanner directly tests F2 & F3 planner rules
// (including single-consumer, multi-consumer, precision-bridge, availability, and
// non-fusable guard cases) independent of GPU hardware for high patch coverage.
func TestDetectFusedLinearAndAddLayerNormPlanner(t *testing.T) {
	newEmptyPlan := func() *metalPlan {
		return &metalPlan{
			fusedSDPA:           make(map[int]fusedSDPAInfo),
			fusedSDPASkip:       make(map[int]int),
			fusedSDPAFinal:      make(map[int]int),
			fusedLNChFirst:      make(map[int]fusedLNChFirstInfo),
			fusedLNChFirstSkip:  make(map[int]int),
			fusedLNChFirstFinal: make(map[int]int),
			fusedQDQSkip:        make(map[int]fusedQDQInfo),
			fusedQDQFinal:       make(map[int]fusedQDQInfo),
			fusedGatherDQSkip:   make(map[int]fusedGatherDQInfo),
			fusedGatherDQFinal:  make(map[int]fusedGatherDQInfo),
			dynQuantSteps:       make(map[int]bool),
			fusedLinear:         make(map[int]fusedLinearInfo),
			fusedLinearSkip:     make(map[int]int),
			fusedLinearFinal:    make(map[int]int),
			fusedAddLN:          make(map[int]fusedAddLNInfo),
			fusedAddLNFinal:     make(map[int]int),
			stepNeedsFloat32:    make(map[int]bool),
		}
	}

	w2D := makeConstFloat32(t, []int64{4, 8}, make([]float32, 32))
	w3D := makeConstFloat32(t, []int64{2, 4, 8}, make([]float32, 64))
	b1D := makeConstFloat32(t, []int64{8}, make([]float32, 8))
	lnW := makeConstFloat32(t, []int64{8}, make([]float32, 8))
	lnB := makeConstFloat32(t, []int64{8}, make([]float32, 8))

	t.Run("f2_matmul_add_gelu_and_relu_and_gemm", func(t *testing.T) {
		values := []operators.Value{
			{Name: "x", Input: true, Producer: -1}, // 0
			{Name: "w1", Producer: -1},             // 1
			{Name: "b1", Producer: -1},             // 2
			{Name: "mm1", Producer: 0},             // 3
			{Name: "add1", Producer: 1},            // 4
			{Name: "gelu1", Producer: 2},           // 5
			{Name: "w2", Producer: -1},             // 6
			{Name: "mm2", Producer: 3},             // 7
			{Name: "relu2", Producer: 4},           // 8
			{Name: "w3", Producer: -1},             // 9
			{Name: "b3", Producer: -1},             // 10
			{Name: "gemm3", Producer: 5},           // 11
			{Name: "gelut3", Producer: 6},          // 12
		}
		steps := []operators.Step{
			{Index: 0, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{3}},
			{Index: 1, Operator: "Add", Inputs: []int{2, 3}, Outputs: []int{4}}, // reversed operand order
			{Index: 2, Operator: "Gelu", Inputs: []int{4}, Outputs: []int{5}, Approximate: "none"},
			{Index: 3, Operator: "MatMul", Inputs: []int{5, 6}, Outputs: []int{7}},
			{Index: 4, Operator: "Relu", Inputs: []int{7}, Outputs: []int{8}},
			{Index: 5, Operator: "Gemm", Inputs: []int{8, 9, 10}, Outputs: []int{11}, Gemm: tensor.GemmConfig{Alpha: 1, Beta: 1}},
			{Index: 6, Operator: "Gelu", Inputs: []int{11}, Outputs: []int{12}, Approximate: "tanh"},
		}
		constants := make([]*graph.Constant, len(values))
		constants[1], constants[2], constants[6], constants[9], constants[10] = w2D, b1D, w2D, w2D, b1D
		outputNames := map[string]int{"gelut3": 12}
		lt := makeTestLifetimes(t, values, steps, outputNames)
		p := newEmptyPlan()
		p.detectFusedLinear(values, steps, constants, lt, outputNames)

		info0, ok := p.fusedLinear[0]
		if !ok || info0.addStepIndex != 1 || info0.actStepIndex != 2 || info0.biasIndex != 2 || info0.activation != gpu.MatMulActivationGELU {
			t.Fatalf("unexpected fusedLinear[0]: %+v ok=%v", info0, ok)
		}
		if p.fusedLinearSkip[1] != 0 || p.fusedLinearFinal[2] != 0 {
			t.Fatalf("unexpected skip/final for step 0: skip=%v final=%v", p.fusedLinearSkip, p.fusedLinearFinal)
		}
		info3, ok := p.fusedLinear[3]
		if !ok || info3.addStepIndex != -1 || info3.actStepIndex != 4 || info3.biasIndex != -1 || info3.activation != gpu.MatMulActivationReLU {
			t.Fatalf("unexpected fusedLinear[3]: %+v ok=%v", info3, ok)
		}
		info5, ok := p.fusedLinear[5]
		if !ok || info5.actStepIndex != 6 || info5.biasIndex != 10 || info5.activation != gpu.MatMulActivationGELUTanh {
			t.Fatalf("unexpected fusedLinear[5]: %+v ok=%v", info5, ok)
		}
	})

	t.Run("f2_guards_multi_consumer_precision_batched_late_bias", func(t *testing.T) {
		values := []operators.Value{
			{Name: "x", Input: true, Producer: -1}, // 0
			{Name: "w", Producer: -1},              // 1
			{Name: "b", Producer: -1},              // 2
			{Name: "mm_multi", Producer: 0},        // 3 (2 consumers -> NOT fused)
			{Name: "add_multi", Producer: 1},       // 4
			{Name: "relu_side", Producer: 2},       // 5
			{Name: "mm_prec", Producer: 3},         // 6 (precision mismatch -> NOT fused)
			{Name: "add_prec", Producer: 4},        // 7
			{Name: "w3d", Producer: -1},            // 8 (3D batched right -> NOT fused)
			{Name: "mm_batched", Producer: 5},      // 9
			{Name: "add_batched", Producer: 6},     // 10
			{Name: "mm_late", Producer: 7},         // 11
			{Name: "late_bias", Producer: 8, Info: graph.ValueInfo{ShapeKnown: true, Dimensions: []graph.Dimension{{Value: 8}}}}, // 12 (produced AFTER mm_late -> NOT fused)
			{Name: "add_late", Producer: 9},     // 13
			{Name: "gemm_alpha", Producer: 10},  // 14 (Alpha != 1 -> NOT fused)
			{Name: "relu_alpha", Producer: 11},  // 15
			{Name: "mm_add_only", Producer: 12}, // 16
			{Name: "add_2cons", Producer: 13},   // 17 (Add has 2 consumers -> fuse MatMul+Add only, NOT Relu)
			{Name: "relu_a", Producer: 14},      // 18
			{Name: "relu_b", Producer: 15},      // 19
		}
		steps := []operators.Step{
			{Index: 0, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{3}},
			{Index: 1, Operator: "Add", Inputs: []int{3, 2}, Outputs: []int{4}},
			{Index: 2, Operator: "Relu", Inputs: []int{3}, Outputs: []int{5}},
			{Index: 3, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{6}},
			{Index: 4, Operator: "Add", Inputs: []int{6, 2}, Outputs: []int{7}},
			{Index: 5, Operator: "MatMul", Inputs: []int{0, 8}, Outputs: []int{9}},
			{Index: 6, Operator: "Add", Inputs: []int{9, 2}, Outputs: []int{10}},
			{Index: 7, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{11}},
			{Index: 8, Operator: "Relu", Inputs: []int{2}, Outputs: []int{12}},
			{Index: 9, Operator: "Add", Inputs: []int{11, 12}, Outputs: []int{13}},
			{Index: 10, Operator: "Gemm", Inputs: []int{0, 1, 2}, Outputs: []int{14}, Gemm: tensor.GemmConfig{Alpha: 2, Beta: 1}},
			{Index: 11, Operator: "Relu", Inputs: []int{14}, Outputs: []int{15}},
			{Index: 12, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{16}},
			{Index: 13, Operator: "Add", Inputs: []int{16, 2}, Outputs: []int{17}},
			{Index: 14, Operator: "Relu", Inputs: []int{17}, Outputs: []int{18}},
			{Index: 15, Operator: "Relu", Inputs: []int{17}, Outputs: []int{19}},
		}
		constants := make([]*graph.Constant, len(values))
		constants[1], constants[2], constants[8] = w2D, b1D, w3D
		outputNames := map[string]int{"add_multi": 4, "relu_side": 5, "add_prec": 7, "add_batched": 10, "add_late": 13, "relu_alpha": 15, "relu_a": 18, "relu_b": 19}
		lt := makeTestLifetimes(t, values, steps, outputNames)
		p := newEmptyPlan()
		p.stepNeedsFloat32[4] = true // precision mismatch with step 3!
		p.detectFusedLinear(values, steps, constants, lt, outputNames)

		for _, blocked := range []int{0, 3, 5, 7, 10} {
			if _, ok := p.fusedLinear[blocked]; ok {
				t.Fatalf("step %d should NOT have been fused: %+v", blocked, p.fusedLinear[blocked])
			}
		}
		info12, ok := p.fusedLinear[12]
		if !ok || info12.addStepIndex != 13 || info12.actStepIndex != -1 || info12.activation != gpu.MatMulActivationNone {
			t.Fatalf("step 12 should fuse MatMul+Add only, got %+v ok=%v", info12, ok)
		}
	})

	t.Run("f3_add_layernorm_postnorm_prenorm_and_guards", func(t *testing.T) {
		values := []operators.Value{
			{Name: "a", Input: true, Producer: -1}, // 0
			{Name: "b", Input: true, Producer: -1}, // 1
			{Name: "w", Producer: -1},              // 2
			{Name: "bias", Producer: -1},           // 3
			{Name: "sum_post", Producer: 0},        // 4 (single consumer -> needResOut=false)
			{Name: "ln_post", Producer: 1},         // 5
			{Name: "sum_pre", Producer: 2},         // 6 (2 consumers -> needResOut=true)
			{Name: "ln_pre", Producer: 3},          // 7
			{Name: "next_add", Producer: 4},        // 8
			{Name: "sum_prec", Producer: 5},        // 9 (precision mismatch -> NOT fused)
			{Name: "ln_prec", Producer: 6},         // 10
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Add", Inputs: []int{0, 1}, Outputs: []int{4}},
			{Index: 1, Operator: "LayerNormalization", Inputs: []int{4, 2, 3}, Outputs: []int{5}, Axis: -1, Epsilon: 1e-5},
			{Index: 2, Operator: "Add", Inputs: []int{5, 1}, Outputs: []int{6}},
			{Index: 3, Operator: "LayerNormalization", Inputs: []int{6, 2, 3}, Outputs: []int{7}, Axis: -1, Epsilon: 1e-5},
			{Index: 4, Operator: "Add", Inputs: []int{6, 7}, Outputs: []int{8}},
			{Index: 5, Operator: "Add", Inputs: []int{8, 1}, Outputs: []int{9}},
			{Index: 6, Operator: "LayerNormalization", Inputs: []int{9, 2, 3}, Outputs: []int{10}, Axis: -1, Epsilon: 1e-5},
		}
		constants := make([]*graph.Constant, len(values))
		constants[2], constants[3] = lnW, lnB
		outputNames := map[string]int{"ln_prec": 10}
		lt := makeTestLifetimes(t, values, steps, outputNames)
		p := newEmptyPlan()
		p.stepNeedsFloat32[6] = true // precision mismatch with step 5!
		p.detectFusedAddLayerNorm(values, steps, constants, lt, outputNames)

		post, ok := p.fusedAddLN[0]
		if !ok || post.lnStepIndex != 1 || post.needResOut {
			t.Fatalf("expected post-norm fusion with needResOut=false, got %+v ok=%v", post, ok)
		}
		pre, ok := p.fusedAddLN[2]
		if !ok || pre.lnStepIndex != 3 || !pre.needResOut {
			t.Fatalf("expected pre-norm fusion with needResOut=true, got %+v ok=%v", pre, ok)
		}
		if _, ok := p.fusedAddLN[5]; ok {
			t.Fatalf("precision-mismatched Add+LN step 5 should NOT fuse: %+v", p.fusedAddLN[5])
		}
	})

	t.Run("f2_f3_additional_planner_guards", func(t *testing.T) {
		p := newEmptyPlan()
		// nil lifetimes early return
		p.detectFusedLinear(nil, nil, nil, nil, nil)
		p.detectFusedAddLayerNorm(nil, nil, nil, nil, nil)

		values := []operators.Value{
			{Name: "x", Input: true, Producer: -1}, // 0
			{Name: "w_info3d", Producer: -1, Info: graph.ValueInfo{ShapeKnown: true, Dimensions: make([]graph.Dimension, 3)}},    // 1
			{Name: "b_info1d", Producer: -1, Info: graph.ValueInfo{ShapeKnown: true, Dimensions: []graph.Dimension{{Value: 8}}}}, // 2
			{Name: "mm_3d", Producer: 0},       // 3
			{Name: "add_3d", Producer: 1},      // 4
			{Name: "sum_axis0", Producer: 2},   // 5
			{Name: "ln_axis0", Producer: 3},    // 6
			{Name: "sum_latew", Producer: 4},   // 7
			{Name: "late_w", Producer: 5},      // 8 (produced AFTER step 4)
			{Name: "ln_latew", Producer: 6},    // 9
			{Name: "sum_claimed", Producer: 7}, // 10
			{Name: "ln_claimed", Producer: 8},  // 11
			{Name: "sum_2out", Producer: 9},    // 12
			{Name: "ln_2out_a", Producer: 10},  // 13
			{Name: "ln_2out_b", Producer: 10},  // 14
		}
		steps := []operators.Step{
			{Index: 0, Operator: "MatMul", Inputs: []int{0, 1}, Outputs: []int{3}},
			{Index: 1, Operator: "Add", Inputs: []int{3, 2}, Outputs: []int{4}},
			{Index: 2, Operator: "Add", Inputs: []int{0, 0}, Outputs: []int{5}},
			{Index: 3, Operator: "LayerNormalization", Inputs: []int{5, 2}, Outputs: []int{6}, Axis: 0, Epsilon: 1e-5},
			{Index: 4, Operator: "Add", Inputs: []int{0, 0}, Outputs: []int{7}},
			{Index: 5, Operator: "Relu", Inputs: []int{2}, Outputs: []int{8}},
			{Index: 6, Operator: "LayerNormalization", Inputs: []int{7, 8}, Outputs: []int{9}, Axis: -1, Epsilon: 1e-5},
			{Index: 7, Operator: "Add", Inputs: []int{0, 0}, Outputs: []int{10}},
			{Index: 8, Operator: "LayerNormalization", Inputs: []int{10, 2}, Outputs: []int{11}, Axis: -1, Epsilon: 1e-5},
			{Index: 9, Operator: "Add", Inputs: []int{0, 0}, Outputs: []int{12}},
			{Index: 10, Operator: "LayerNormalization", Inputs: []int{12, 2}, Outputs: []int{13, 14}, Axis: -1, Epsilon: 1e-5},
		}
		constants := make([]*graph.Constant, len(values))
		outputNames := map[string]int{"add_3d": 4, "ln_axis0": 6, "ln_latew": 9, "ln_claimed": 11, "ln_2out_a": 13}
		lt := makeTestLifetimes(t, values, steps, outputNames)
		p.fusedLinearSkip[7] = 0 // claim Add step 7
		p.detectFusedLinear(values, steps, constants, lt, outputNames)
		p.detectFusedAddLayerNorm(values, steps, constants, lt, outputNames)
		if len(p.fusedLinear) != 0 {
			t.Fatalf("expected no fusedLinear, got %+v", p.fusedLinear)
		}
		if _, ok := p.fusedAddLN[2]; !ok || len(p.fusedAddLN) != 1 {
			t.Fatalf("expected only axis=0 step 2 (checked at runtime) in fusedAddLN, got %+v", p.fusedAddLN)
		}
	})
}

// TestMetalFusedLinearAndAddLayerNormParity exercises live Metal & Vulkan execution of
// pre-norm ViT-style blocks (Add -> (Add, LayerNorm), MatMul -> Add(1D) -> Gelu,
// MatMul -> Add(1D) -> Relu, and post-norm DETR Add -> LayerNorm) in FP32, W16A32, and FP16.
func TestMetalFusedLinearAndAddLayerNormParity(t *testing.T) {
	const (
		S = 16
		C = 32
		H = 64
	)
	makeVals := func(n int, scale float32, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((((i*13 + seed*7) % 31) - 15)) * scale
		}
		return out
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("fused_transformer_f2_f3"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{1, S, C}),
				makeFixedFloatValueInfo("res", []int64{1, S, C}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("out", []int64{1, S, C}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeFloatTensorProto("ln1_w", []int64{C}, makeVals(C, 0.05, 1)),
				makeFloatTensorProto("ln1_b", []int64{C}, makeVals(C, 0.02, 2)),
				makeFloatTensorProto("w1", []int64{C, H}, makeVals(C*H, 0.04, 3)),
				makeFloatTensorProto("b1", []int64{H}, makeVals(H, 0.03, 4)),
				makeFloatTensorProto("w2", []int64{H, C}, makeVals(H*C, 0.04, 5)),
				makeFloatTensorProto("b2", []int64{C}, makeVals(C, 0.02, 6)),
				makeFloatTensorProto("ln2_w", []int64{C}, makeVals(C, 0.05, 7)),
				makeFloatTensorProto("ln2_b", []int64{C}, makeVals(C, 0.02, 8)),
			},
			Node: []*onnxpb.NodeProto{
				// Pre-norm: sum1 = Add(x, res) has 2 consumers (ln1 and sum2) -> AddLayerNorm(needResOut=true)
				{OpType: proto.String("Add"), Input: []string{"x", "res"}, Output: []string{"sum1"}},
				{
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"sum1", "ln1_w", "ln1_b"},
					Output: []string{"ln1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
				// F2: 3D MatMul + 1D Bias + Gelu
				{OpType: proto.String("MatMul"), Input: []string{"ln1", "w1"}, Output: []string{"mm1"}},
				{OpType: proto.String("Add"), Input: []string{"mm1", "b1"}, Output: []string{"add1"}},
				{OpType: proto.String("Gelu"), Input: []string{"add1"}, Output: []string{"act1"}},
				// F2: 3D MatMul + 1D Bias + Relu
				{OpType: proto.String("MatMul"), Input: []string{"act1", "w2"}, Output: []string{"mm2"}},
				{OpType: proto.String("Add"), Input: []string{"mm2", "b2"}, Output: []string{"add2"}},
				{OpType: proto.String("Relu"), Input: []string{"add2"}, Output: []string{"act2"}},
				// Post-norm: sum2 = Add(sum1, act2) has 1 consumer (ln2) -> AddLayerNorm(needResOut=false)
				{OpType: proto.String("Add"), Input: []string{"sum1", "act2"}, Output: []string{"sum2"}},
				{
					OpType: proto.String("LayerNormalization"),
					Input:  []string{"sum2", "ln2_w", "ln2_b"},
					Output: []string{"out"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
						{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
					},
				},
			},
		},
	}

	data, err := proto.Marshal(wire)
	if err != nil {
		t.Fatal(err)
	}
	xT, err := NewFloat32([]int64{1, S, C}, makeVals(S*C, 0.1, 10))
	if err != nil {
		t.Fatal(err)
	}
	resT, err := NewFloat32([]int64{1, S, C}, makeVals(S*C, 0.1, 11))
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": xT, "res": resT}

	cpuModel := loadedModel(t, data, Options{})
	cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	for _, dev := range []Device{DeviceMetal, DeviceVulkan} {
		for _, tc := range []struct {
			name string
			wp   WeightPrecision
			ap   ActivationPrecision
			tol  float64
		}{
			{"FP32", WeightFloat32, ActivationFloat32, 1e-4},
			{"W16A32", WeightFloat16, ActivationFloat32, 5e-3},
			{"FP16", WeightFloat16, ActivationFloat16, 2e-2},
		} {
			t.Run(dev.String()+"_"+tc.name, func(t *testing.T) {
				gpuModel, loadErr := LoadBytes(context.Background(), data, Options{
					Execution: ExecutionOptions{Device: dev, WeightPrecision: tc.wp, ActivationPrecision: tc.ap},
				})
				if errors.Is(loadErr, ErrUnavailable) {
					t.Skipf("%s unavailable: %v", dev, loadErr)
				}
				if loadErr != nil {
					t.Fatalf("load %s: %v", dev, loadErr)
				}
				defer func() { _ = gpuModel.Close() }()
				sess := modelSession(t, gpuModel)
				gpuOut, runErr := sess.Run(context.Background(), inputs, RunOptions{})
				if runErr != nil {
					t.Fatal(runErr)
				}
				stats, statsErr := sess.GPUStats()
				if statsErr != nil {
					t.Fatal(statsErr)
				}
				// 10 ONNX ops -> fused into 4 GPU dispatches:
				// 1. AddLayerNorm(needResOut=true)
				// 2. MatMulBiasAct(GELU)
				// 3. MatMulBiasAct(ReLU)
				// 4. AddLayerNorm(needResOut=false)
				if stats.DeviceOps != 4 || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
					t.Fatalf("expected 4 fused DeviceOps, 0 fallback, 1 submit; got %+v", stats)
				}
				compareOutputsAgainstCPU(t, cpuOut, gpuOut, tc.tol, tc.tol)
			})
		}
	}
}

// TestMetalFusedLinearAndAddLayerNormEdgeCases exercises Gemm(NN/NT) + bias + act,
// non-constant dynamic right MatMul + bias, deferred Transpose + MatMul + bias + Relu,
// AddLayerNorm without bias, broadcast Add fallback, and stepAlreadyClaimedByPhaseB.
func TestMetalFusedLinearAndAddLayerNormEdgeCases(t *testing.T) {
	// Unit-test all stepAlreadyClaimedByPhaseB branches directly.
	p := &metalPlan{
		fusedSDPA:           map[int]fusedSDPAInfo{1: {}},
		fusedSDPASkip:       map[int]int{2: 1},
		fusedSDPAFinal:      map[int]int{3: 1},
		fusedLNChFirst:      map[int]fusedLNChFirstInfo{4: {}},
		fusedLNChFirstSkip:  map[int]int{5: 4},
		fusedLNChFirstFinal: map[int]int{6: 4},
		fusedQDQSkip:        map[int]fusedQDQInfo{7: {}},
		fusedQDQFinal:       map[int]fusedQDQInfo{8: {}},
		fusedGatherDQSkip:   map[int]fusedGatherDQInfo{9: {}},
		fusedGatherDQFinal:  map[int]fusedGatherDQInfo{10: {}},
		dynQuantSteps:       map[int]bool{11: true},
	}
	for id := 1; id <= 11; id++ {
		if !p.stepAlreadyClaimedByPhaseB(id) {
			t.Fatalf("expected step %d to be claimed", id)
		}
	}
	if p.stepAlreadyClaimedByPhaseB(99) {
		t.Fatal("step 99 should not be claimed")
	}

	makeVals := func(n int, scale float32, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((((i*11 + seed*5) % 29) - 14)) * scale
		}
		return out
	}

	for _, dev := range []Device{DeviceMetal, DeviceVulkan} {
		t.Run(dev.String()+"_gemm_nt_nn_dynamic_nobias_bcast_and_scope_promote", func(t *testing.T) {
			const (
				M = 8
				K = 16
				N = 16
			)
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("fused_edge_cases"),
					Input: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("x", []int64{M, K}),
						makeFixedFloatValueInfo("w_dyn", []int64{K, N}),
						makeFixedFloatValueInfo("b_row", []int64{1, N}),
					},
					Output: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("out", []int64{M, N}),
						{
							Name: proto.String("shp"),
							Type: &onnxpb.TypeProto{
								Value: &onnxpb.TypeProto_TensorType{
									TensorType: &onnxpb.TypeProto_Tensor{
										ElemType: proto.Int32(int32(onnxpb.TensorProto_INT64)),
										Shape: &onnxpb.TensorShapeProto{
											Dim: []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}}},
										},
									},
								},
							},
						},
						{
							Name: proto.String("shp2"),
							Type: &onnxpb.TypeProto{
								Value: &onnxpb.TypeProto_TensorType{
									TensorType: &onnxpb.TypeProto_Tensor{
										ElemType: proto.Int32(int32(onnxpb.TensorProto_INT64)),
										Shape: &onnxpb.TensorShapeProto{
											Dim: []*onnxpb.TensorShapeProto_Dimension{{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}}},
										},
									},
								},
							},
						},
					},
					Initializer: []*onnxpb.TensorProto{
						makeFloatTensorProto("w_nt", []int64{N, K}, makeVals(N*K, 0.05, 1)),
						makeFloatTensorProto("b_nt", []int64{N}, makeVals(N, 0.03, 2)),
						makeFloatTensorProto("w_nn", []int64{K, N}, makeVals(K*N, 0.05, 3)),
						makeFloatTensorProto("b_nn", []int64{N}, makeVals(N, 0.03, 4)),
						makeFloatTensorProto("b_dyn", []int64{N}, makeVals(N, 0.02, 5)),
						makeFloatTensorProto("ln_w", []int64{N}, makeVals(N, 0.05, 6)),
						makeFloatTensorProto("ln_w2", []int64{N}, makeVals(N, 0.05, 7)),
					},
					Node: []*onnxpb.NodeProto{
						// 1. Gemm(TransB=1) + 1D bias + Relu (F2 Gemm+Act NT)
						{
							OpType: proto.String("Gemm"),
							Input:  []string{"x", "w_nt", "b_nt"},
							Output: []string{"g1"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("transB"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
							},
						},
						// Host op between fused start and final forces promoteScopeViews with active fusedLinearOut!
						{OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"shp"}},
						{OpType: proto.String("Relu"), Input: []string{"g1"}, Output: []string{"g1_act"}},
						// 2. Standalone Gemm(TransB=0, pre-transposed const) + 1D bias (tryGemm fused bias fast-path)
						{OpType: proto.String("Gemm"), Input: []string{"g1_act", "w_nn", "b_nn"}, Output: []string{"g2"}},
						// 3. Dynamic MatMul(Transpose(w_dyn)) + 1D bias + Gelu (F2 deferred transpose + dynamic right)
						{
							OpType: proto.String("Transpose"),
							Input:  []string{"w_dyn"},
							Output: []string{"w_dyn_t"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}},
							},
						},
						{OpType: proto.String("MatMul"), Input: []string{"g2", "w_dyn_t"}, Output: []string{"mm_dyn"}},
						{OpType: proto.String("Add"), Input: []string{"mm_dyn", "b_dyn"}, Output: []string{"add_dyn"}},
						{OpType: proto.String("Gelu"), Input: []string{"add_dyn"}, Output: []string{"gelu_dyn"}},
						// 4. AddLayerNorm without bias (single consumer) with intervening host Shape op to exercise promoteScopeViews on fusedAddLNOut!
						{OpType: proto.String("Add"), Input: []string{"g2", "gelu_dyn"}, Output: []string{"res_nb"}},
						{OpType: proto.String("Shape"), Input: []string{"g2"}, Output: []string{"shp2"}},
						{
							OpType: proto.String("LayerNormalization"),
							Input:  []string{"res_nb", "ln_w"},
							Output: []string{"ln_nb"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
								{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
							},
						},
						// 5. Broadcast Add([M,N] + [1,N]) -> LayerNorm (F3 runtime shape fallback!)
						{OpType: proto.String("Add"), Input: []string{"ln_nb", "b_row"}, Output: []string{"bcast_sum"}},
						{
							OpType: proto.String("LayerNormalization"),
							Input:  []string{"bcast_sum", "ln_w2"},
							Output: []string{"out"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
								{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
							},
						},
					},
				},
			}

			data, err := proto.Marshal(wire)
			if err != nil {
				t.Fatal(err)
			}
			xT, err := NewFloat32([]int64{M, K}, makeVals(M*K, 0.1, 10))
			if err != nil {
				t.Fatal(err)
			}
			wDynT, err := NewFloat32([]int64{K, N}, makeVals(K*N, 0.05, 11))
			if err != nil {
				t.Fatal(err)
			}
			bRowT, err := NewFloat32([]int64{1, N}, makeVals(N, 0.04, 12))
			if err != nil {
				t.Fatal(err)
			}
			inputs := map[string]*Tensor{"x": xT, "w_dyn": wDynT, "b_row": bRowT}

			gpuModel, loadErr := LoadBytes(context.Background(), data, Options{
				Execution: ExecutionOptions{Device: dev, WeightPrecision: WeightFloat32},
			})
			if errors.Is(loadErr, ErrUnavailable) {
				t.Skipf("%s unavailable: %v", dev, loadErr)
			}
			if loadErr != nil {
				t.Fatalf("load %s: %v", dev, loadErr)
			}
			defer func() { _ = gpuModel.Close() }()

			cpuModel := loadedModel(t, data, Options{})
			cpuOut, err := modelSession(t, cpuModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			gpuOut, err := modelSession(t, gpuModel).Run(context.Background(), inputs, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			compareOutputsAgainstCPU(t, cpuOut[:1], gpuOut[:1], 1e-4, 1e-4)

			// Also verify dynamic NN Gemm (non-transposed non-constant right) + bias path.
			wireNN := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("gemm_nn_dyn"),
					Input: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("x", []int64{M, K}),
						makeFixedFloatValueInfo("w_dyn", []int64{K, N}),
					},
					Output: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("out", []int64{M, N}),
					},
					Initializer: []*onnxpb.TensorProto{
						makeFloatTensorProto("b1", []int64{N}, makeVals(N, 0.03, 1)),
						makeFloatTensorProto("b2", []int64{N}, makeVals(N, 0.02, 2)),
					},
					Node: []*onnxpb.NodeProto{
						{OpType: proto.String("Gemm"), Input: []string{"x", "w_dyn", "b1"}, Output: []string{"g1"}},
						{OpType: proto.String("Gemm"), Input: []string{"g1", "w_dyn", "b2"}, Output: []string{"g2"}},
						{OpType: proto.String("Relu"), Input: []string{"g2"}, Output: []string{"out"}},
					},
				},
			}
			dataNN, err := proto.Marshal(wireNN)
			if err != nil {
				t.Fatal(err)
			}
			inNN := map[string]*Tensor{"x": xT, "w_dyn": wDynT}
			cpuNN, err := modelSession(t, loadedModel(t, dataNN, Options{})).Run(context.Background(), inNN, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			gpuNNModel, err := LoadBytes(context.Background(), dataNN, Options{
				Execution: ExecutionOptions{Device: dev, WeightPrecision: WeightFloat32},
			})
			if err != nil {
				t.Fatalf("load NN %s: %v", dev, err)
			}
			defer func() { _ = gpuNNModel.Close() }()
			gpuNN, err := modelSession(t, gpuNNModel).Run(context.Background(), inNN, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			compareOutputsAgainstCPU(t, cpuNN, gpuNN, 1e-4, 1e-4)

			// Exercise FP16 activations with FP32 weights (triggers target=Float32 fallback in tryFusedLinearStart)
			// and Add -> LayerNormalization(axis=0) on 2D input (triggers axis != last-axis fallback in tryFusedAddLayerNormStart).
			wireFB := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(20)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("fused_runtime_fallbacks"),
					Input: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("x", []int64{M, K}),
						makeFixedFloatValueInfo("y", []int64{M, K}),
					},
					Output: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("out", []int64{M, N}),
					},
					Initializer: []*onnxpb.TensorProto{
						makeFloatTensorProto("w", []int64{K, N}, makeVals(K*N, 0.05, 1)),
						makeFloatTensorProto("b", []int64{N}, makeVals(N, 0.02, 2)),
						makeFloatTensorProto("ln_w0", []int64{M, N}, makeVals(M*N, 0.05, 3)),
						makeFloatTensorProto("ln_b0", []int64{M, N}, makeVals(M*N, 0.02, 4)),
					},
					Node: []*onnxpb.NodeProto{
						{OpType: proto.String("MatMul"), Input: []string{"x", "w"}, Output: []string{"mm"}},
						{OpType: proto.String("Add"), Input: []string{"mm", "b"}, Output: []string{"mmb"}},
						{OpType: proto.String("Gelu"), Input: []string{"mmb"}, Output: []string{"act"}},
						{OpType: proto.String("Add"), Input: []string{"act", "y"}, Output: []string{"sum"}},
						{
							OpType: proto.String("LayerNormalization"),
							Input:  []string{"sum", "ln_w0", "ln_b0"},
							Output: []string{"out"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
								{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
							},
						},
					},
				},
			}
			dataFB, err := proto.Marshal(wireFB)
			if err != nil {
				t.Fatal(err)
			}
			inFB := map[string]*Tensor{"x": xT, "y": xT}
			cpuFB, err := modelSession(t, loadedModel(t, dataFB, Options{})).Run(context.Background(), inFB, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			gpuFBModel, err := LoadBytes(context.Background(), dataFB, Options{
				Execution: ExecutionOptions{Device: dev, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16},
			})
			if err != nil {
				t.Fatalf("load FB %s: %v", dev, err)
			}
			defer func() { _ = gpuFBModel.Close() }()
			gpuFB, err := modelSession(t, gpuFBModel).Run(context.Background(), inFB, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			compareOutputsAgainstCPU(t, cpuFB, gpuFB, 2e-2, 2e-2)
		})
	}
}
