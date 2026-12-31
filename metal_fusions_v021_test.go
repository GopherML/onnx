package onnx

import (
	"context"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func v021FixedInfo(dt DataType, dims ...int64) graph.ValueInfo {
	dd := make([]graph.Dimension, len(dims))
	for i, d := range dims {
		dd[i] = graph.Dimension{Kind: graph.FixedDimension, Value: d}
	}
	return graph.ValueInfo{DataType: dt, ShapeKnown: true, Dimensions: dd}
}

func makeConstInt64(t *testing.T, shape []int64, vals []int64) *graph.Constant {
	t.Helper()
	tt, err := tensor.FromInt64(shape, vals)
	if err != nil {
		t.Fatalf("FromInt64: %v", err)
	}
	return graph.NewConstant("ci64", tt)
}

func makeV021TestPlan() *metalPlan {
	return &metalPlan{
		fusedConvAct:              make(map[int]fusedConvActInfo),
		fusedConvActStep:          make(map[int]int),
		fusedSDPA:                 make(map[int]fusedSDPAInfo),
		fusedSDPASkip:             make(map[int]int),
		fusedSDPAFinal:            make(map[int]int),
		fusedSDPATransposeSkip:    make(map[int]int),
		fusedSDPATransposeRewrite: make(map[int][]int64),
		fusedSDPAPreSkip:          make(map[int]int),
		fusedLNChFirst:            make(map[int]fusedLNChFirstInfo),
		fusedLNChFirstSkip:        make(map[int]int),
		fusedLNChFirstFinal:       make(map[int]int),
		fusedQDQSkip:              make(map[int]fusedQDQInfo),
		fusedQDQFinal:             make(map[int]fusedQDQInfo),
		fusedGatherDQSkip:         make(map[int]fusedGatherDQInfo),
		fusedGatherDQFinal:        make(map[int]fusedGatherDQInfo),
		dynQuantSteps:             make(map[int]bool),
		fusedLinear:               make(map[int]fusedLinearInfo),
		fusedLinearSkip:           make(map[int]int),
		fusedLinearFinal:          make(map[int]int),
		fusedAddLN:                make(map[int]fusedAddLNInfo),
		fusedAddLNFinal:           make(map[int]int),
		fusedLayerScale:           make(map[int]fusedLayerScaleInfo),
		fusedLayerScaleSkip:       make(map[int]int),
		fusedLayerScaleFinal:      make(map[int]int),
		fusedSplitQKV:             make(map[int]fusedSplitQKVInfo),
		fusedSplitQKVSkip:         make(map[int]int),
		fusedSplitQKVFinal:        make(map[int]fusedSplitQKVOut),
		fusedGridSample:           make(map[int]fusedGridSampleInfo),
		fusedGridSampleSkip:       make(map[int]int),
		fusedGridSampleFinal:      make(map[int]int),
		fusedGridSampleAffineSkip: make(map[int]int),
		fusedInvSigAddSig:         make(map[int]fusedInvSigAddSigInfo),
		fusedInvSigAddSigSkip:     make(map[int]int),
		fusedInvSigAddSigFinal:    make(map[int]int),
		scalarFloat32Constants:    make(map[int]float32),
		stepNeedsFloat32:          make(map[int]bool),
	}
}

func TestV021PlannerRulesAndGuards(t *testing.T) {
	// 1. matchMatMulActivation SiLU & isIdentityTransposeForShape
	if act, ok := matchMatMulActivation(operators.Step{Operator: "Silu"}); !ok || act != gpu.MatMulActivationSiLU {
		t.Fatalf("matchMatMulActivation(Silu) = (%v, %v)", act, ok)
	}
	if !isIdentityTransposeForShape([]int64{1, 300, 256}, []int64{1, 0, 2}) {
		t.Fatal("expected [1,300,256] perm [1,0,2] to be identity transpose")
	}
	if isIdentityTransposeForShape([]int64{2, 300, 256}, []int64{1, 0, 2}) {
		t.Fatal("expected [2,300,256] perm [1,0,2] NOT to be identity transpose")
	}
	if isIdentityTransposeForShape([]int64{1, 4}, []int64{0, 5}) {
		t.Fatal("expected out-of-range perm to return false")
	}

	// 2. W1 LayerScale: ChannelScaleResidualAdd, ChannelScaleAddLayerNorm, and precision/multi-consumer guards
	t.Run("LayerScale_Planner", func(t *testing.T) {
		scaleC := makeConstFloat32(t, []int64{8}, make([]float32, 8))
		lnW := makeConstFloat32(t, []int64{8}, make([]float32, 8))
		lnB := makeConstFloat32(t, []int64{8}, make([]float32, 8))
		values := []operators.Value{
			{Name: "res", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 2, 8)}, // 0
			{Name: "x", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 2, 8)},   // 1
			{Name: "sc", Producer: -1, Info: v021FixedInfo(Float32, 8)},                  // 2
			{Name: "scaled1", Producer: 0, Info: v021FixedInfo(Float32, 2, 8)},           // 3
			{Name: "sum1", Producer: 1, Info: v021FixedInfo(Float32, 2, 8)},              // 4
			{Name: "w", Producer: -1, Info: v021FixedInfo(Float32, 8)},                   // 5
			{Name: "b", Producer: -1, Info: v021FixedInfo(Float32, 8)},                   // 6
			{Name: "norm1", Producer: 2, Info: v021FixedInfo(Float32, 2, 8)},             // 7
			{Name: "scaled2", Producer: 3, Info: v021FixedInfo(Float32, 2, 8)},           // 8
			{Name: "sum2", Producer: 4, Info: v021FixedInfo(Float32, 2, 8)},              // 9
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Mul", Inputs: []int{1, 2}, Outputs: []int{3}},
			{Index: 1, Operator: "Add", Inputs: []int{0, 3}, Outputs: []int{4}},
			{Index: 2, Operator: "LayerNormalization", Inputs: []int{4, 5, 6}, Outputs: []int{7}, Axis: -1, Epsilon: 1e-5},
			{Index: 3, Operator: "Mul", Inputs: []int{2, 7}, Outputs: []int{8}}, // reversed operand order
			{Index: 4, Operator: "Add", Inputs: []int{8, 4}, Outputs: []int{9}}, // consumes sum1 -> needResOut=true!
		}
		constants := make([]*graph.Constant, len(values))
		constants[2], constants[5], constants[6] = scaleC, lnW, lnB
		outNames := map[string]int{"sum2": 9}
		lt := makeTestLifetimes(t, values, steps, outNames)
		p := makeV021TestPlan()
		p.detectFusedLayerScale(values, steps, constants, lt, outNames)

		info0, ok0 := p.fusedLayerScale[0]
		if !ok0 || info0.lnStepIndex != 2 || !info0.needResOut {
			t.Fatalf("expected fused LayerScale+Add+LN with needResOut=true, got %+v ok=%v", info0, ok0)
		}
		info3, ok3 := p.fusedLayerScale[3]
		if !ok3 || info3.lnStepIndex != -1 {
			t.Fatalf("expected fused LayerScale+ResidualAdd only, got %+v ok=%v", info3, ok3)
		}
		if !p.stepAlreadyClaimedByPhaseB(0) || !p.stepAlreadyClaimedByPhaseB(1) || !p.stepAlreadyClaimedByPhaseB(2) {
			t.Fatal("expected LayerScale steps to be claimed by Phase B")
		}

		// Precision mismatch must prevent fusing
		p2 := makeV021TestPlan()
		p2.stepNeedsFloat32[1] = true
		p2.detectFusedLayerScale(values, steps, constants, lt, outNames)
		if _, ok := p2.fusedLayerScale[0]; ok {
			t.Fatal("expected precision mismatch to block LayerScale fusion")
		}
	})

	// 3. W2 SDPA pre-scaling + TransposeOut & SplitQKV planner rules
	t.Run("SDPA_PreScale_TransposeOut_And_SplitQKV", func(t *testing.T) {
		cScale := makeConstFloat32(t, []int64{1}, []float32{0.5})
		values := []operators.Value{
			{Name: "qkv", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 1, 8, 96)}, // 0
			{Name: "q0", Producer: 0, Info: v021FixedInfo(Float32, 1, 8, 32)},                // 1
			{Name: "k0", Producer: 0, Info: v021FixedInfo(Float32, 1, 8, 32)},                // 2
			{Name: "v0", Producer: 0, Info: v021FixedInfo(Float32, 1, 8, 32)},                // 3
			{Name: "qr", Producer: 1, Info: v021FixedInfo(Float32, 1, 8, 2, 16)},             // 4
			{Name: "kr", Producer: 2, Info: v021FixedInfo(Float32, 1, 8, 2, 16)},             // 5
			{Name: "vr", Producer: 3, Info: v021FixedInfo(Float32, 1, 8, 2, 16)},             // 6
			{Name: "qt", Producer: 4, Info: v021FixedInfo(Float32, 1, 2, 8, 16)},             // 7
			{Name: "kt", Producer: 5, Info: v021FixedInfo(Float32, 1, 2, 16, 8)},             // 8
			{Name: "vt", Producer: 6, Info: v021FixedInfo(Float32, 1, 2, 8, 16)},             // 9
			{Name: "sc", Producer: -1, Info: v021FixedInfo(Float32, 1)},                      // 10
			{Name: "qs", Producer: 7, Info: v021FixedInfo(Float32, 1, 2, 8, 16)},             // 11
			{Name: "ks", Producer: 8, Info: v021FixedInfo(Float32, 1, 2, 16, 8)},             // 12
			{Name: "scores", Producer: 9, Info: v021FixedInfo(Float32, 1, 2, 8, 8)},          // 13
			{Name: "probs", Producer: 10, Info: v021FixedInfo(Float32, 1, 2, 8, 8)},          // 14
			{Name: "attn", Producer: 11, Info: v021FixedInfo(Float32, 1, 2, 8, 16)},          // 15
			{Name: "out", Producer: 12, Info: v021FixedInfo(Float32, 1, 8, 2, 16)},           // 16
			{Name: "sh4", Producer: -1, Info: v021FixedInfo(Int64, 4)},                       // 17
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Split", Inputs: []int{0}, Outputs: []int{1, 2, 3}, Axis: -1},
			{Index: 1, Operator: "Reshape", Inputs: []int{1, 17}, Outputs: []int{4}},
			{Index: 2, Operator: "Reshape", Inputs: []int{2, 17}, Outputs: []int{5}},
			{Index: 3, Operator: "Reshape", Inputs: []int{3, 17}, Outputs: []int{6}},
			{Index: 4, Operator: "Transpose", Inputs: []int{4}, Outputs: []int{7}, Permutation: []int64{0, 2, 1, 3}, PermutationSet: true},
			{Index: 5, Operator: "Transpose", Inputs: []int{5}, Outputs: []int{8}, Permutation: []int64{0, 2, 3, 1}, PermutationSet: true},
			{Index: 6, Operator: "Transpose", Inputs: []int{6}, Outputs: []int{9}, Permutation: []int64{0, 2, 1, 3}, PermutationSet: true},
			{Index: 7, Operator: "Mul", Inputs: []int{7, 10}, Outputs: []int{11}},
			{Index: 8, Operator: "Mul", Inputs: []int{8, 10}, Outputs: []int{12}},
			{Index: 9, Operator: "MatMul", Inputs: []int{11, 12}, Outputs: []int{13}},
			{Index: 10, Operator: "Softmax", Inputs: []int{13}, Outputs: []int{14}, Axis: -1},
			{Index: 11, Operator: "MatMul", Inputs: []int{14, 9}, Outputs: []int{15}},
			{Index: 12, Operator: "Transpose", Inputs: []int{15}, Outputs: []int{16}, Permutation: []int64{0, 2, 1, 3}, PermutationSet: true},
		}
		constants := make([]*graph.Constant, len(values))
		constants[10] = cScale
		outNames := map[string]int{"out": 16}
		lt := makeTestLifetimes(t, values, steps, outNames)
		p := makeV021TestPlan()
		p.scalarFloat32Constants[10] = 0.5
		p.detectFusedSDPA(values, steps, lt, outNames)
		if err := p.detectFusedSplitQKV(context.Background(), values, steps, constants, lt, outNames); err != nil {
			t.Fatalf("detectFusedSplitQKV: %v", err)
		}

		sdpa, ok := p.fusedSDPA[9]
		if !ok || !sdpa.transposeOut || sdpa.kNeedsTrans || math.Abs(float64(sdpa.scale-0.25)) > 1e-6 {
			t.Fatalf("unexpected SDPA info: %+v ok=%v", sdpa, ok)
		}
		if _, ok := p.fusedSDPAPreSkip[7]; !ok {
			t.Fatal("expected Q pre-scale Mul to be skipped")
		}
		if _, ok := p.fusedSDPAPreSkip[8]; !ok {
			t.Fatal("expected K pre-scale Mul to be skipped")
		}
		if _, ok := p.fusedSplitQKV[0]; !ok {
			t.Fatal("expected SplitQKV to be fused")
		}
	})

	// 4. W3 GridSample2DWeightedReduce planner (with upstream Mul(2)->Sub(1) & trailing Reshape->Transpose)
	t.Run("GridSample_Planner", func(t *testing.T) {
		axC := makeConstInt64(t, []int64{1}, []int64{-1})
		values := []operators.Value{
			{Name: "val", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 4, 4, 8, 8)},  // 0
			{Name: "rawG", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 4, 6, 2, 2)}, // 1
			{Name: "wt", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 4, 1, 6, 2)},   // 2
			{Name: "c2", Producer: -1, Info: v021FixedInfo(Float32)},                            // 3
			{Name: "c1", Producer: -1, Info: v021FixedInfo(Float32)},                            // 4
			{Name: "g2", Producer: 0, Info: v021FixedInfo(Float32, 4, 6, 2, 2)},                 // 5
			{Name: "gn", Producer: 1, Info: v021FixedInfo(Float32, 4, 6, 2, 2)},                 // 6
			{Name: "gs", Producer: 2, Info: v021FixedInfo(Float32, 4, 4, 6, 2)},                 // 7
			{Name: "wm", Producer: 3, Info: v021FixedInfo(Float32, 4, 4, 6, 2)},                 // 8
			{Name: "ax", Producer: -1, Default: axC, Info: v021FixedInfo(Int64, 1)},             // 9
			{Name: "rs", Producer: 4, Info: v021FixedInfo(Float32, 4, 4, 6)},                    // 10
			{Name: "sh3", Producer: -1, Info: v021FixedInfo(Int64, 3)},                          // 11
			{Name: "fl", Producer: 5, Info: v021FixedInfo(Float32, 1, 16, 6)},                   // 12
			{Name: "out", Producer: 6, Info: v021FixedInfo(Float32, 1, 6, 16)},                  // 13
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Mul", Inputs: []int{1, 3}, Outputs: []int{5}},
			{Index: 1, Operator: "Sub", Inputs: []int{5, 4}, Outputs: []int{6}},
			{Index: 2, Operator: "GridSample", Inputs: []int{0, 6}, Outputs: []int{7}, GridSampleMode: "linear", GridSamplePaddingMode: "zeros"},
			{Index: 3, Operator: "Mul", Inputs: []int{7, 2}, Outputs: []int{8}},
			{Index: 4, Operator: "ReduceSum", Inputs: []int{8, 9}, Outputs: []int{10}, KeepDims: false},
			{Index: 5, Operator: "Reshape", Inputs: []int{10, 11}, Outputs: []int{12}},
			{Index: 6, Operator: "Transpose", Inputs: []int{12}, Outputs: []int{13}, Permutation: []int64{0, 2, 1}, PermutationSet: true},
		}
		constants := make([]*graph.Constant, len(values))
		outNames := map[string]int{"out": 13}
		lt := makeTestLifetimes(t, values, steps, outNames)
		p := makeV021TestPlan()
		p.scalarFloat32Constants[3] = 2.0
		p.scalarFloat32Constants[4] = 1.0
		p.detectFusedGridSampleWeightedReduce(values, steps, constants, lt, outNames)

		info, ok := p.fusedGridSample[2]
		if !ok || !info.transposeOut || info.gridScale != 2.0 || info.gridBias != -1.0 || info.finalStepIndex != 6 {
			t.Fatalf("unexpected fusedGridSample info: %+v ok=%v", info, ok)
		}
		if _, ok := p.fusedGridSampleAffineSkip[0]; !ok {
			t.Fatal("expected Mul(2.0) to be affine-skipped")
		}
		if _, ok := p.fusedGridSampleAffineSkip[1]; !ok {
			t.Fatal("expected Sub(1.0) to be affine-skipped")
		}
	})

	// 5. W4 Conv+GELU (none vs tanh) and InverseSigmoidAddSigmoid planner
	t.Run("ConvGELU_And_InvSigmoid_Planner", func(t *testing.T) {
		values := []operators.Value{
			{Name: "x", Input: true, Producer: -1}, // 0
			{Name: "w", Producer: -1},              // 1
			{Name: "c1", Producer: 0},              // 2
			{Name: "g1", Producer: 1},              // 3
			{Name: "c2", Producer: 2},              // 4
			{Name: "g2", Producer: 3},              // 5
		}
		steps := []operators.Step{
			{Index: 0, Operator: "Conv", Inputs: []int{0, 1}, Outputs: []int{2}},
			{Index: 1, Operator: "Gelu", Inputs: []int{2}, Outputs: []int{3}, Approximate: "none"},
			{Index: 2, Operator: "Conv", Inputs: []int{3, 1}, Outputs: []int{4}},
			{Index: 3, Operator: "Gelu", Inputs: []int{4}, Outputs: []int{5}, Approximate: "tanh"},
		}
		outNames := map[string]int{"g2": 5}
		lt := makeTestLifetimes(t, values, steps, outNames)
		p := makeV021TestPlan()
		p.detectFusedConvActivation(values, steps, lt, outNames)
		if info, ok := p.fusedConvAct[0]; !ok || info.activation != gpu.Conv2DActivationGELU {
			t.Fatalf("expected Conv+Gelu(none) to fuse, got %+v ok=%v", info, ok)
		}
		if _, ok := p.fusedConvAct[2]; ok {
			t.Fatal("expected Conv+Gelu(tanh) NOT to fuse into exact Conv2DActivationGELU")
		}

		// InverseSigmoidAddSigmoid
		iv := []operators.Value{
			{Name: "ref", Input: true, Producer: -1},   // 0
			{Name: "delta", Input: true, Producer: -1}, // 1
			{Name: "eps", Producer: -1},                // 2
			{Name: "oneME", Producer: -1},              // 3
			{Name: "one", Producer: -1},                // 4
			{Name: "cl", Producer: 0},                  // 5
			{Name: "omc", Producer: 1},                 // 6
			{Name: "rat", Producer: 2},                 // 7
			{Name: "lg", Producer: 3},                  // 8
			{Name: "sm", Producer: 4},                  // 9
			{Name: "out", Producer: 5},                 // 10
		}
		is := []operators.Step{
			{Index: 0, Operator: "Clip", Inputs: []int{0, 2, 3}, Outputs: []int{5}},
			{Index: 1, Operator: "Sub", Inputs: []int{4, 5}, Outputs: []int{6}},
			{Index: 2, Operator: "Div", Inputs: []int{5, 6}, Outputs: []int{7}},
			{Index: 3, Operator: "Log", Inputs: []int{7}, Outputs: []int{8}},
			{Index: 4, Operator: "Add", Inputs: []int{8, 1}, Outputs: []int{9}},
			{Index: 5, Operator: "Sigmoid", Inputs: []int{9}, Outputs: []int{10}},
		}
		iConsts := make([]*graph.Constant, len(iv))
		iOuts := map[string]int{"out": 10}
		iLT := makeTestLifetimes(t, iv, is, iOuts)
		pI := makeV021TestPlan()
		pI.scalarFloat32Constants[2] = 1e-4
		pI.scalarFloat32Constants[3] = 1.0 - 1e-4
		pI.scalarFloat32Constants[4] = 1.0
		pI.detectFusedInverseSigmoidAddSigmoid(iv, is, iConsts, iLT, iOuts)
		if info, ok := pI.fusedInvSigAddSig[0]; !ok || info.finalStepIndex != 5 || info.deltaIndex != 1 {
			t.Fatalf("expected fused InverseSigmoidAddSigmoid, got %+v ok=%v", info, ok)
		}
	})
}

func TestV021GraphOptimizerFusions(t *testing.T) {
	ctx := context.Background()

	// 1. Decomposed Erf-GELU with Mul(1/sqrt(2)), Tanh-GELU (Pow3 and Mul-Mul), and Cast/Transpose optimizations
	t.Run("Gelu_MulInvSqrt2_And_Tanh", func(t *testing.T) {
		f32Scalar := func(name string, v float32) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(1), FloatData: []float32{v}}
		}
		// Build a model with Erf-GELU via Mul(1/sqrt(2)) followed by Tanh-GELU via Mul(Mul(x,x),x)
		// and a redundant Cast(Float32->Float32) + canceling Transpose([0,2,1]) -> Transpose([0,2,1]).
		modelBytes, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("v021_opt_test"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("x", []int64{2, 3, 4}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("y", []int64{2, 3, 4}),
				},
				Initializer: []*onnxpb.TensorProto{
					f32Scalar("inv_sqrt2", float32(1.0/math.Sqrt2)),
					f32Scalar("one", 1.0),
					f32Scalar("half", 0.5),
					f32Scalar("c044715", 0.044715),
					f32Scalar("sqrt2pi", 0.79788456),
				},
				Node: []*onnxpb.NodeProto{
					// Consecutive redundant Cast F32 -> F32 -> F32 (collapses to 1 Cast)
					{OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"x_cast0"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
					{OpType: proto.String("Cast"), Input: []string{"x_cast0"}, Output: []string{"x_cast"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}}},
					// Erf-GELU via Mul(1/sqrt(2))
					{OpType: proto.String("Mul"), Input: []string{"x_cast", "inv_sqrt2"}, Output: []string{"e0"}},
					{OpType: proto.String("Erf"), Input: []string{"e0"}, Output: []string{"e1"}},
					{OpType: proto.String("Add"), Input: []string{"e1", "one"}, Output: []string{"e2"}},
					{OpType: proto.String("Mul"), Input: []string{"x_cast", "half"}, Output: []string{"e3"}},
					{OpType: proto.String("Mul"), Input: []string{"e3", "e2"}, Output: []string{"g_erf"}},
					// Tanh-GELU via Mul(Mul(g_erf, g_erf), g_erf)
					{OpType: proto.String("Mul"), Input: []string{"g_erf", "g_erf"}, Output: []string{"t_sq"}},
					{OpType: proto.String("Mul"), Input: []string{"t_sq", "g_erf"}, Output: []string{"t_cb"}},
					{OpType: proto.String("Mul"), Input: []string{"t_cb", "c044715"}, Output: []string{"t_c"}},
					{OpType: proto.String("Add"), Input: []string{"g_erf", "t_c"}, Output: []string{"t_sum"}},
					{OpType: proto.String("Mul"), Input: []string{"t_sum", "sqrt2pi"}, Output: []string{"t_in"}},
					{OpType: proto.String("Tanh"), Input: []string{"t_in"}, Output: []string{"t_th"}},
					{OpType: proto.String("Add"), Input: []string{"t_th", "one"}, Output: []string{"t_add"}},
					{OpType: proto.String("Mul"), Input: []string{"g_erf", "t_add"}, Output: []string{"t_m1"}},
					{OpType: proto.String("Mul"), Input: []string{"t_m1", "half"}, Output: []string{"g_tanh"}},
					// Two canceling transposes
					{OpType: proto.String("Transpose"), Input: []string{"g_tanh"}, Output: []string{"tr1"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1}}}},
					{OpType: proto.String("Transpose"), Input: []string{"tr1"}, Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1}}}},
				},
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		m, err := LoadBytes(ctx, modelBytes, Options{})
		if err != nil {
			t.Fatalf("LoadBytes: %v", err)
		}
		defer func() { _ = m.Close() }()

		// Should collapse 17 nodes down to 2 Gelu steps (+ optional Identity for graph output)!
		geluNone, geluTanh, transposes, casts := 0, 0, 0, 0
		for _, s := range m.plan.steps {
			switch s.Operator {
			case "Gelu":
				if s.Approximate == "tanh" {
					geluTanh++
				} else {
					geluNone++
				}
			case "Transpose":
				transposes++
			case "Cast":
				casts++
			}
		}
		if geluNone != 1 || geluTanh != 1 || transposes != 0 || casts != 1 {
			t.Fatalf("unexpected optimized ops: geluNone=%d geluTanh=%d transposes=%d casts=%d", geluNone, geluTanh, transposes, casts)
		}

		// Verify numerical accuracy on CPU
		inVals := make([]float32, 24)
		for i := range inVals {
			inVals[i] = float32(i-12) * 0.25
		}
		inT, err := NewFloat32([]int64{2, 3, 4}, inVals)
		if err != nil {
			t.Fatalf("NewFloat32: %v", err)
		}
		sess, err := m.NewSession()
		if err != nil {
			t.Fatalf("NewSession: %v", err)
		}
		defer func() { _ = sess.Close() }()
		outList, err := sess.Run(ctx, map[string]*Tensor{"x": inT}, RunOptions{})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		got, err := outList[0].Tensor.Float32Values()
		if err != nil {
			t.Fatalf("Float32Values: %v", err)
		}
		for i, v := range inVals {
			xf := float64(v)
			g1 := 0.5 * xf * (1.0 + math.Erf(xf/math.Sqrt2))
			want := 0.5 * g1 * (1.0 + math.Tanh(0.7978845608028654*(g1+0.044715*g1*g1*g1)))
			if diff := math.Abs(float64(got[i]) - want); diff > 1e-4 {
				t.Fatalf("idx %d: got=%g want=%g diff=%g", i, got[i], want, diff)
			}
		}
	})

	// 2. DINOv2 window unpartition collapse: Transpose([0,2,1,3,4]) -> Reshape([1,a*c,b*d,e]) -> Transpose([0,3,1,2])
	t.Run("DINOv2_WindowUnpartition_And_TransposeCompose", func(t *testing.T) {
		shape4 := &onnxpb.TensorProto{Name: proto.String("sh4"), DataType: proto.Int32(7), Dims: []int64{4}, Int64Data: []int64{1, 6, 6, 4}}
		modelBytes, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:        proto.String("v021_unpart_test"),
				Input:       []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 2, 3, 3, 4})},
				Output:      []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{1, 4, 6, 6})},
				Initializer: []*onnxpb.TensorProto{shape4},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Transpose"), Input: []string{"x"}, Output: []string{"t1"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3, 4}}}},
					{OpType: proto.String("Reshape"), Input: []string{"t1", "sh4"}, Output: []string{"r1"}},
					{OpType: proto.String("Transpose"), Input: []string{"r1"}, Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 3, 1, 2}}}},
				},
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		m, err := LoadBytes(ctx, modelBytes, Options{})
		if err != nil {
			t.Fatalf("LoadBytes: %v", err)
		}
		defer func() { _ = m.Close() }()

		transposes := 0
		for _, s := range m.plan.steps {
			if s.Operator == "Transpose" {
				transposes++
			}
		}
		if transposes != 1 {
			t.Fatalf("expected DINOv2 window unpartition to collapse to 1 Transpose, got %d", transposes)
		}

		// Verify exact numerical equivalence against naive reference
		inVals := make([]float32, 2*2*3*3*4)
		for i := range inVals {
			inVals[i] = float32(i)
		}
		inT, _ := NewFloat32([]int64{2, 2, 3, 3, 4}, inVals)
		sess, err := m.NewSession()
		if err != nil {
			t.Fatalf("NewSession: %v", err)
		}
		defer func() { _ = sess.Close() }()
		outList, err := sess.Run(ctx, map[string]*Tensor{"x": inT}, RunOptions{})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		got, _ := outList[0].Tensor.Float32Values()
		for a := range 2 {
			for b := range 2 {
				for c := range 3 {
					for d := range 3 {
						for e := range 4 {
							want := inVals[(((a*2+b)*3+c)*3+d)*4+e]
							row := a*3 + c
							col := b*3 + d
							gotV := got[(e*6+row)*6+col]
							if gotV != want {
								t.Fatalf("unpartition mismatch at [%d,%d,%d,%d,%d]: got=%g want=%g", a, b, c, d, e, gotV, want)
							}
						}
					}
				}
			}
		}
	})
}

func TestV021EndToEndGPUFusionsParity(t *testing.T) {
	ctx := context.Background()

	// Pick available GPU device (Metal or Vulkan); skip cleanly if pure CPU build.
	var dev Device
	for _, cand := range []Device{DeviceMetal, DeviceVulkan} {
		probeBytes, _ := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("probe"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 2})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 2})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"y"}}},
			},
		})
		pm, err := LoadBytes(ctx, probeBytes, Options{Execution: ExecutionOptions{Device: cand}})
		if err == nil && pm.plan.metal != nil {
			_ = pm.Close()
			dev = cand
			break
		}
		if pm != nil {
			_ = pm.Close()
		}
	}
	if dev == DeviceCPU {
		t.Skip("no Metal or Vulkan GPU available in this build")
	}

	runParity := func(t *testing.T, modelBytes []byte, feeds map[string]*Tensor, tol float64) (*Model, SessionGPUStats) {
		t.Helper()
		mCPU, err := LoadBytes(ctx, modelBytes, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
		if err != nil {
			t.Fatalf("CPU LoadBytes: %v", err)
		}
		defer func() { _ = mCPU.Close() }()
		sCPU, err := mCPU.NewSession()
		if err != nil {
			t.Fatalf("CPU NewSession: %v", err)
		}
		defer func() { _ = sCPU.Close() }()
		wantList, err := sCPU.Run(ctx, feeds, RunOptions{})
		if err != nil {
			t.Fatalf("CPU Run: %v", err)
		}
		want, _ := wantList[0].Tensor.Float32Values()

		mGPU, err := LoadBytes(ctx, modelBytes, Options{Execution: ExecutionOptions{Device: dev}})
		if err != nil {
			t.Fatalf("GPU LoadBytes: %v", err)
		}
		sGPU, err := mGPU.NewSession()
		if err != nil {
			_ = mGPU.Close()
			t.Fatalf("GPU NewSession: %v", err)
		}
		defer func() { _ = sGPU.Close() }()
		gotList, err := sGPU.Run(ctx, feeds, RunOptions{})
		if err != nil {
			_ = mGPU.Close()
			t.Fatalf("GPU Run: %v", err)
		}
		got, _ := gotList[0].Tensor.Float32Values()
		stats, err := sGPU.GPUStats()
		if err != nil {
			_ = mGPU.Close()
			t.Fatalf("GPUStats: %v", err)
		}
		if stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			_ = mGPU.Close()
			t.Fatalf("expected HostFallbackOps=0 ScopeSubmits=1, got %+v", stats)
		}
		if len(got) != len(want) {
			_ = mGPU.Close()
			t.Fatalf("len mismatch: got=%d want=%d", len(got), len(want))
		}
		for i := range want {
			if diff := math.Abs(float64(got[i] - want[i])); diff > tol || math.IsNaN(float64(got[i])) {
				_ = mGPU.Close()
				t.Fatalf("parity mismatch at %d: got=%g want=%g diff=%g", i, got[i], want[i], diff)
			}
		}
		return mGPU, stats
	}

	// End-to-end 1: W1 LayerScale+Add+LN + W2 SplitQKV + PreScale + SDPA TransposeOut + W4 Transpose-LN-Transpose + InvSigmoidAddSigmoid
	t.Run("W1_W2_W4_E2E_Parity", func(t *testing.T) {
		seq := func(n int) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(((i*13)%23)-11) * 0.04
			}
			return out
		}
		f32T := func(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(1), Dims: dims, FloatData: vals}
		}
		i64T := func(name string, vals []int64) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(7), Dims: []int64{int64(len(vals))}, Int64Data: vals}
		}

		// Model: SplitQKV(bias) -> PreScale Q,K -> SDPA TransposeOut -> Reshape -> LayerScale+Add+LN -> LayerScale+Add -> InvSigmoidAddSigmoid
		modelBytes, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("v021_w1_w2_w4"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("qkv", []int64{1, 6, 96}),
					makeFixedFloatValueInfo("res", []int64{1, 6, 32}),
					makeFixedFloatValueInfo("ref", []int64{1, 6, 32}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("out", []int64{1, 6, 32}),
				},
				Initializer: []*onnxpb.TensorProto{
					f32T("bq", []int64{32}, seq(32)),
					f32T("bk", []int64{32}, seq(32)),
					f32T("bv", []int64{32}, seq(32)),
					i64T("sh4", []int64{1, 6, 2, 16}),
					i64T("sh3", []int64{1, 6, 32}),
					f32T("sc_half", []int64{1}, []float32{0.5}),
					f32T("ls1", []int64{32}, seq(32)),
					f32T("lnw", []int64{32}, seq(32)),
					f32T("lnb", []int64{32}, seq(32)),
					f32T("ls2", []int64{32}, seq(32)),
					f32T("eps", nil, []float32{1e-4}),
					f32T("oneME", nil, []float32{1.0 - 1e-4}),
					f32T("one", nil, []float32{1.0}),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Split"), Input: []string{"qkv"}, Output: []string{"q0", "k0", "v0"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}}},
					{OpType: proto.String("Add"), Input: []string{"q0", "bq"}, Output: []string{"q1"}},
					{OpType: proto.String("Add"), Input: []string{"k0", "bk"}, Output: []string{"k1"}},
					{OpType: proto.String("Add"), Input: []string{"v0", "bv"}, Output: []string{"v1"}},
					{OpType: proto.String("Reshape"), Input: []string{"q1", "sh4"}, Output: []string{"qr"}},
					{OpType: proto.String("Reshape"), Input: []string{"k1", "sh4"}, Output: []string{"kr"}},
					{OpType: proto.String("Reshape"), Input: []string{"v1", "sh4"}, Output: []string{"vr"}},
					{OpType: proto.String("Transpose"), Input: []string{"qr"}, Output: []string{"qt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
					{OpType: proto.String("Transpose"), Input: []string{"kr"}, Output: []string{"kt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}}}},
					{OpType: proto.String("Transpose"), Input: []string{"vr"}, Output: []string{"vt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
					{OpType: proto.String("Mul"), Input: []string{"qt", "sc_half"}, Output: []string{"qs"}},
					{OpType: proto.String("Mul"), Input: []string{"kt", "sc_half"}, Output: []string{"ks"}},
					{OpType: proto.String("MatMul"), Input: []string{"qs", "ks"}, Output: []string{"scores"}},
					{OpType: proto.String("Softmax"), Input: []string{"scores"}, Output: []string{"probs"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}}},
					{OpType: proto.String("MatMul"), Input: []string{"probs", "vt"}, Output: []string{"attn"}},
					{OpType: proto.String("Transpose"), Input: []string{"attn"}, Output: []string{"attn_t"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
					{OpType: proto.String("Reshape"), Input: []string{"attn_t", "sh3"}, Output: []string{"attn_f"}},
					// LayerScale + Add + LN (with needResOut=true because sum1 is reused below!)
					{OpType: proto.String("Mul"), Input: []string{"attn_f", "ls1"}, Output: []string{"lsc1"}},
					{OpType: proto.String("Add"), Input: []string{"res", "lsc1"}, Output: []string{"sum1"}},
					{OpType: proto.String("LayerNormalization"), Input: []string{"sum1", "lnw", "lnb"}, Output: []string{"ln1"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
							{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
						}},
					// LayerScale + Add (no LN)
					{OpType: proto.String("Mul"), Input: []string{"ln1", "ls2"}, Output: []string{"lsc2"}},
					{OpType: proto.String("Add"), Input: []string{"sum1", "lsc2"}, Output: []string{"delta"}},
					// InverseSigmoidAddSigmoid
					{OpType: proto.String("Clip"), Input: []string{"ref", "eps", "oneME"}, Output: []string{"cl"}},
					{OpType: proto.String("Sub"), Input: []string{"one", "cl"}, Output: []string{"omc"}},
					{OpType: proto.String("Div"), Input: []string{"cl", "omc"}, Output: []string{"rat"}},
					{OpType: proto.String("Log"), Input: []string{"rat"}, Output: []string{"lg"}},
					{OpType: proto.String("Add"), Input: []string{"lg", "delta"}, Output: []string{"sm"}},
					{OpType: proto.String("Sigmoid"), Input: []string{"sm"}, Output: []string{"out"}},
				},
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		qkvT, _ := NewFloat32([]int64{1, 6, 96}, seq(1*6*96))
		resT, _ := NewFloat32([]int64{1, 6, 32}, seq(1*6*32))
		refVals := make([]float32, 1*6*32)
		for i := range refVals {
			refVals[i] = 0.1 + 0.8*float32(i%10)/9.0
		}
		refT, _ := NewFloat32([]int64{1, 6, 32}, refVals)
		mGPU, stats := runParity(t, modelBytes, map[string]*Tensor{"qkv": qkvT, "res": resT, "ref": refT}, 1e-3)
		defer func() { _ = mGPU.Close() }()
		if len(mGPU.plan.metal.fusedSplitQKV) != 1 || len(mGPU.plan.metal.fusedSDPA) != 1 ||
			len(mGPU.plan.metal.fusedLayerScale) != 2 || len(mGPU.plan.metal.fusedInvSigAddSig) != 1 {
			t.Fatalf("expected all fusions active, got split=%d sdpa=%d ls=%d invsig=%d",
				len(mGPU.plan.metal.fusedSplitQKV), len(mGPU.plan.metal.fusedSDPA), len(mGPU.plan.metal.fusedLayerScale), len(mGPU.plan.metal.fusedInvSigAddSig))
		}
		// 28 ONNX ops collapsed to ~6 DeviceOps!
		if stats.DeviceOps > 8 {
			t.Fatalf("expected <=8 DeviceOps after fusion, got %d", stats.DeviceOps)
		}
	})

	// End-to-end 2: W3 GridSample2DWeightedReduce + W4 Transpose-LN-Transpose + Conv+GELU + W5 zero-copy ops
	t.Run("W3_W4_W5_E2E_Parity", func(t *testing.T) {
		seq := func(n int) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(((i*11)%19)-9) * 0.05
			}
			return out
		}
		f32T := func(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(1), Dims: dims, FloatData: vals}
		}
		i64T := func(name string, vals []int64) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(7), Dims: []int64{int64(len(vals))}, Int64Data: vals}
		}
		modelBytes, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(20)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("v021_w3_w4_w5"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("img", []int64{1, 4, 4, 4}),
					makeFixedFloatValueInfo("raw_grid", []int64{1, 5, 2, 1, 2, 2}),
					makeFixedFloatValueInfo("wt", []int64{2, 1, 5, 2}),
				},
				Output: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("out", []int64{1, 5, 4}),
				},
				Initializer: []*onnxpb.TensorProto{
					f32T("cw", []int64{4, 4, 1, 1}, seq(16)),
					f32T("cb", []int64{4}, seq(4)),
					f32T("lnw", []int64{4}, seq(4)),
					f32T("lnb", []int64{4}, seq(4)),
					i64T("sh_val", []int64{2, 2, 4, 4}),
					f32T("two", nil, []float32{2.0}),
					f32T("one", nil, []float32{1.0}),
					{Name: proto.String("idx0"), DataType: proto.Int32(7), Int64Data: []int64{0}},
					i64T("sh_g4", []int64{2, 5, 2, 2}),
					i64T("ax_m1", []int64{-1}),
					i64T("sh_fl", []int64{1, 4, 5}),
					i64T("sl0", []int64{0}),
					i64T("sl5", []int64{5}),
					i64T("sl_ax", []int64{1}),
					i64T("sl_st", []int64{1}),
				},
				Node: []*onnxpb.NodeProto{
					// Conv + Gelu (W4)
					{OpType: proto.String("Conv"), Input: []string{"img", "cw", "cb"}, Output: []string{"c_out"}},
					{OpType: proto.String("Gelu"), Input: []string{"c_out"}, Output: []string{"g_out"}},
					// Transpose([0,2,3,1]) -> LN -> Transpose([0,3,1,2]) (W4)
					{OpType: proto.String("Transpose"), Input: []string{"g_out"}, Output: []string{"nhwc"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}}}},
					{OpType: proto.String("LayerNormalization"), Input: []string{"nhwc", "lnw", "lnb"}, Output: []string{"ln_nhwc"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
							{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
						}},
					{OpType: proto.String("Transpose"), Input: []string{"ln_nhwc"}, Output: []string{"nchw"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 3, 1, 2}}}},
					{OpType: proto.String("Reshape"), Input: []string{"nchw", "sh_val"}, Output: []string{"val4"}},
					// W3 deformable grid affine + size-1 Gather + Transpose + Reshape + GridSample + Mul + ReduceSum + Reshape + Transpose
					{OpType: proto.String("Mul"), Input: []string{"raw_grid", "two"}, Output: []string{"rg2"}},
					{OpType: proto.String("Sub"), Input: []string{"rg2", "one"}, Output: []string{"rgn"}},
					{OpType: proto.String("Gather"), Input: []string{"rgn", "idx0"}, Output: []string{"rg5"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}}},
					{OpType: proto.String("Transpose"), Input: []string{"rg5"}, Output: []string{"rgt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3, 4}}}},
					{OpType: proto.String("Reshape"), Input: []string{"rgt", "sh_g4"}, Output: []string{"g4"}},
					{OpType: proto.String("GridSample"), Input: []string{"val4", "g4"}, Output: []string{"gs_out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("linear")},
							{Name: proto.String("padding_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("zeros")},
						}},
					{OpType: proto.String("Mul"), Input: []string{"gs_out", "wt"}, Output: []string{"gs_w"}},
					{OpType: proto.String("ReduceSum"), Input: []string{"gs_w", "ax_m1"}, Output: []string{"gs_r"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					{OpType: proto.String("Reshape"), Input: []string{"gs_r", "sh_fl"}, Output: []string{"gs_fl"}},
					{OpType: proto.String("Transpose"), Input: []string{"gs_fl"}, Output: []string{"gs_tr"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1}}}},
					// W5 zero-copy identity Slice + size-1 Transpose [1,5,4] -> [5,1,4] -> [1,5,4]
					{OpType: proto.String("Slice"), Input: []string{"gs_tr", "sl0", "sl5", "sl_ax", "sl_st"}, Output: []string{"sl_out"}},
					{OpType: proto.String("Transpose"), Input: []string{"sl_out"}, Output: []string{"s1_tr"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0, 2}}}},
					{OpType: proto.String("Add"), Input: []string{"s1_tr", "one"}, Output: []string{"s1_add"}},
					{OpType: proto.String("Transpose"), Input: []string{"s1_add"}, Output: []string{"out"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0, 2}}}},
				},
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		imgT, _ := NewFloat32([]int64{1, 4, 4, 4}, seq(64))
		gridVals := make([]float32, 1*5*2*1*2*2)
		for i := range gridVals {
			gridVals[i] = float32((i*7)%19) / 18.0
		}
		gridT, _ := NewFloat32([]int64{1, 5, 2, 1, 2, 2}, gridVals)
		wtVals := make([]float32, 2*1*5*2)
		for i := range wtVals {
			wtVals[i] = 0.5
		}
		wtT, _ := NewFloat32([]int64{2, 1, 5, 2}, wtVals)
		mGPU, _ := runParity(t, modelBytes, map[string]*Tensor{"img": imgT, "raw_grid": gridT, "wt": wtT}, 1e-3)
		defer func() { _ = mGPU.Close() }()
		if len(mGPU.plan.metal.fusedConvAct) != 1 || len(mGPU.plan.metal.fusedLNChFirst) != 1 || len(mGPU.plan.metal.fusedGridSample) != 1 {
			t.Fatalf("expected W3/W4 fusions active, got conv=%d ln=%d gs=%d",
				len(mGPU.plan.metal.fusedConvAct), len(mGPU.plan.metal.fusedLNChFirst), len(mGPU.plan.metal.fusedGridSample))
		}
	})
}

func TestV021CoverageAndEdgeCases(t *testing.T) {
	ctx := context.Background()

	// 1. Tanh-GELU with Pow(x, 3) + non-identity Transpose composition ([0,2,1] -> [2,1,0] == [1,2,0])
	t.Run("GeluTanh_Pow3_And_NonIdentityTransposeCompose", func(t *testing.T) {
		f32S := func(name string, v float32) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(1), FloatData: []float32{v}}
		}
		modelBytes, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("tanh_pow3_tr"),
				Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 3, 4})},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{3, 4, 2})},
				Initializer: []*onnxpb.TensorProto{
					f32S("three", 3.0),
					f32S("c044715", 0.044715),
					f32S("sqrt2pi", 0.79788456),
					f32S("one", 1.0),
					f32S("half", 0.5),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Pow"), Input: []string{"x", "three"}, Output: []string{"cb"}},
					{OpType: proto.String("Mul"), Input: []string{"c044715", "cb"}, Output: []string{"mc"}},
					{OpType: proto.String("Add"), Input: []string{"mc", "x"}, Output: []string{"sm"}},
					{OpType: proto.String("Mul"), Input: []string{"sqrt2pi", "sm"}, Output: []string{"sc"}},
					{OpType: proto.String("Tanh"), Input: []string{"sc"}, Output: []string{"th"}},
					{OpType: proto.String("Add"), Input: []string{"one", "th"}, Output: []string{"ad"}},
					{OpType: proto.String("Mul"), Input: []string{"half", "x"}, Output: []string{"hx"}},
					{OpType: proto.String("Mul"), Input: []string{"hx", "ad"}, Output: []string{"g"}},
					{OpType: proto.String("Transpose"), Input: []string{"g"}, Output: []string{"t1"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1}}}},
					{OpType: proto.String("Transpose"), Input: []string{"t1"}, Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 1, 0}}}},
				},
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		m, err := LoadBytes(ctx, modelBytes, Options{})
		if err != nil {
			t.Fatalf("LoadBytes: %v", err)
		}
		defer func() { _ = m.Close() }()
		geluTanh, trCount := 0, 0
		for _, s := range m.plan.steps {
			if s.Operator == "Gelu" && s.Approximate == "tanh" {
				geluTanh++
			}
			if s.Operator == "Transpose" {
				trCount++
			}
		}
		if geluTanh != 1 || trCount != 1 {
			t.Fatalf("expected 1 Gelu(tanh) and 1 composed Transpose, got geluTanh=%d tr=%d", geluTanh, trCount)
		}
	})

	// 2. FP16 E2E coverage: SplitQKV (FP16 bias upload), SDPA perm [2,0,1,3] (B==1),
	// LayerScale+Add+LN (needResOut=false, bias=nil), GridSample nearest/border/reflection + Unsqueeze,
	// and pending fusion cleanup/promoteScopeViews paths.
	t.Run("FP16_And_Perm2013_And_GridSampleModes_GPU", func(t *testing.T) {
		var dev Device
		for _, cand := range []Device{DeviceMetal, DeviceVulkan} {
			probeBytes, _ := proto.Marshal(&onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("probe2"),
					Input:  []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("x", []int64{2, 2})},
					Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("y", []int64{2, 2})},
					Node:   []*onnxpb.NodeProto{{OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"y"}}},
				},
			})
			pm, err := LoadBytes(ctx, probeBytes, Options{Execution: ExecutionOptions{Device: cand}})
			if err == nil && pm.plan.metal != nil {
				_ = pm.Close()
				dev = cand
				break
			}
			if pm != nil {
				_ = pm.Close()
			}
		}
		if dev == DeviceCPU {
			t.Skip("no GPU available")
		}

		seq := func(n int) []float32 {
			out := make([]float32, n)
			for i := range out {
				out[i] = float32(((i*7)%17)-8) * 0.05
			}
			return out
		}
		f32T := func(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(1), Dims: dims, FloatData: vals}
		}
		i64T := func(name string, vals []int64) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(7), Dims: []int64{int64(len(vals))}, Int64Data: vals}
		}

		// Model with FP16 SplitQKV (with bias), SDPA perm [2,0,1,3] (B==1), LayerScale+Add+LN (no bias, needResOut=false)
		m1Bytes, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("fp16_perm2013"),
				Input: []*onnxpb.ValueInfoProto{
					makeFixedFloatValueInfo("qkv", []int64{1, 6, 96}),
					makeFixedFloatValueInfo("res", []int64{6, 1, 32}),
				},
				Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("out", []int64{6, 1, 32})},
				Initializer: []*onnxpb.TensorProto{
					f32T("bq", []int64{32}, seq(32)),
					f32T("bk", []int64{32}, seq(32)),
					f32T("bv", []int64{32}, seq(32)),
					i64T("sh4", []int64{1, 6, 2, 16}),
					i64T("sh3", []int64{6, 1, 32}),
					f32T("div_c", []int64{1}, []float32{2.0}),
					f32T("ls", []int64{32}, seq(32)),
					f32T("lnw", []int64{32}, seq(32)),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Split"), Input: []string{"qkv"}, Output: []string{"q0", "k0", "v0"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}}},
					{OpType: proto.String("Add"), Input: []string{"q0", "bq"}, Output: []string{"q1"}},
					{OpType: proto.String("Add"), Input: []string{"k0", "bk"}, Output: []string{"k1"}},
					{OpType: proto.String("Add"), Input: []string{"v0", "bv"}, Output: []string{"v1"}},
					{OpType: proto.String("Reshape"), Input: []string{"q1", "sh4"}, Output: []string{"qr"}},
					{OpType: proto.String("Reshape"), Input: []string{"k1", "sh4"}, Output: []string{"kr"}},
					{OpType: proto.String("Reshape"), Input: []string{"v1", "sh4"}, Output: []string{"vr"}},
					{OpType: proto.String("Transpose"), Input: []string{"qr"}, Output: []string{"qt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
					{OpType: proto.String("Transpose"), Input: []string{"kr"}, Output: []string{"kt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 3, 1}}}},
					{OpType: proto.String("Transpose"), Input: []string{"vr"}, Output: []string{"vt"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2, 1, 3}}}},
					{OpType: proto.String("Div"), Input: []string{"qt", "div_c"}, Output: []string{"qs"}},
					{OpType: proto.String("Div"), Input: []string{"kt", "div_c"}, Output: []string{"ks"}},
					{OpType: proto.String("MatMul"), Input: []string{"qs", "ks"}, Output: []string{"scores"}},
					{OpType: proto.String("Softmax"), Input: []string{"scores"}, Output: []string{"probs"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}}},
					{OpType: proto.String("MatMul"), Input: []string{"probs", "vt"}, Output: []string{"attn"}},
					{OpType: proto.String("Transpose"), Input: []string{"attn"}, Output: []string{"attn_t"},
						Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 0, 1, 3}}}},
					{OpType: proto.String("Reshape"), Input: []string{"attn_t", "sh3"}, Output: []string{"attn_f"}},
					{OpType: proto.String("Mul"), Input: []string{"attn_f", "ls"}, Output: []string{"lsc"}},
					{OpType: proto.String("Add"), Input: []string{"res", "lsc"}, Output: []string{"sum"}},
					{OpType: proto.String("LayerNormalization"), Input: []string{"sum", "lnw"}, Output: []string{"out"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
							{Name: proto.String("epsilon"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1e-5)},
						}},
				},
			},
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		qkvT, _ := NewFloat32([]int64{1, 6, 96}, seq(1*6*96))
		resT, _ := NewFloat32([]int64{6, 1, 32}, seq(6*1*32))
		feeds := map[string]*Tensor{"qkv": qkvT, "res": resT}

		cpuOut, err := modelSession(t, loadedModel(t, m1Bytes, Options{})).Run(ctx, feeds, RunOptions{})
		if err != nil {
			t.Fatalf("CPU run: %v", err)
		}
		gpuM, err := LoadBytes(ctx, m1Bytes, Options{Execution: ExecutionOptions{
			Device: dev, WeightPrecision: WeightFloat16, ActivationPrecision: ActivationFloat16,
		}})
		if err != nil {
			t.Fatalf("GPU load FP16: %v", err)
		}
		defer func() { _ = gpuM.Close() }()
		gpuOut, err := modelSession(t, gpuM).Run(ctx, feeds, RunOptions{})
		if err != nil {
			t.Fatalf("GPU run FP16: %v", err)
		}
		compareOutputsAgainstCPU(t, cpuOut, gpuOut, 2e-2, 2e-2)

		// GridSample2DWeightedReduce with nearest/border & reflection modes + Unsqueeze + transposeOut=false
		for _, tc := range []struct{ mode, pad string }{
			{"nearest", "border"},
			{"linear", "reflection"},
		} {
			m2Bytes, err := proto.Marshal(&onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("gs_" + tc.mode + "_" + tc.pad),
					Input: []*onnxpb.ValueInfoProto{
						makeFixedFloatValueInfo("val", []int64{2, 2, 4, 4}),
						makeFixedFloatValueInfo("grid", []int64{2, 3, 2, 2}),
						makeFixedFloatValueInfo("wt", []int64{2, 1, 3, 2}),
					},
					Output: []*onnxpb.ValueInfoProto{makeFixedFloatValueInfo("out", []int64{2, 2, 3})},
					Initializer: []*onnxpb.TensorProto{
						i64T("u_ax", []int64{3}),
						i64T("sh4", []int64{2, 2, 3, 2}),
						i64T("r_ax", []int64{-1}),
					},
					Node: []*onnxpb.NodeProto{
						{OpType: proto.String("GridSample"), Input: []string{"val", "grid"}, Output: []string{"gs"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tc.mode)},
								{Name: proto.String("padding_mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tc.pad)},
							}},
						{OpType: proto.String("Unsqueeze"), Input: []string{"gs", "u_ax"}, Output: []string{"gsu"}},
						{OpType: proto.String("Reshape"), Input: []string{"gsu", "sh4"}, Output: []string{"gsr"}},
						{OpType: proto.String("Mul"), Input: []string{"gsr", "wt"}, Output: []string{"gsw"}},
						{OpType: proto.String("ReduceSum"), Input: []string{"gsw", "r_ax"}, Output: []string{"out"},
							Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
					},
				},
			})
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			valT, _ := NewFloat32([]int64{2, 2, 4, 4}, seq(64))
			gridT, _ := NewFloat32([]int64{2, 3, 2, 2}, seq(24))
			wtT, _ := NewFloat32([]int64{2, 1, 3, 2}, seq(12))
			f2 := map[string]*Tensor{"val": valT, "grid": gridT, "wt": wtT}
			c2, err := modelSession(t, loadedModel(t, m2Bytes, Options{})).Run(ctx, f2, RunOptions{})
			if err != nil {
				t.Fatalf("CPU %s/%s: %v", tc.mode, tc.pad, err)
			}
			gm2, err := LoadBytes(ctx, m2Bytes, Options{Execution: ExecutionOptions{Device: dev}})
			if err != nil {
				t.Fatalf("GPU load %s/%s: %v", tc.mode, tc.pad, err)
			}
			g2, err := modelSession(t, gm2).Run(ctx, f2, RunOptions{})
			_ = gm2.Close()
			if err != nil {
				t.Fatalf("GPU run %s/%s: %v", tc.mode, tc.pad, err)
			}
			compareOutputsAgainstCPU(t, c2, g2, 1e-4, 1e-4)
		}
	})
}

func TestV021CoverageGuardsAndPromotion(t *testing.T) {
	// 1. Exercise negative/guard branches in v0.21.0 planners (nil lifetimes, canceled ctx, mismatched shapes/perms/biases)
	t.Run("PlannerGuards", func(t *testing.T) {
		p := makeV021TestPlan()
		canceledCtx, cancel := context.WithCancel(context.Background())
		cancel()

		// Nil lifetimes
		if err := p.detectFusedSplitQKV(context.Background(), nil, nil, nil, nil, nil); err != nil {
			t.Fatalf("nil lifetimes SplitQKV: %v", err)
		}
		p.detectFusedLayerScale(nil, nil, nil, nil, nil)
		p.detectFusedGridSampleWeightedReduce(nil, nil, nil, nil, nil)
		p.detectFusedInverseSigmoidAddSigmoid(nil, nil, nil, nil, nil)

		// Canceled context
		dummySteps := []operators.Step{{Index: 0, Operator: "Split", Inputs: []int{0}, Outputs: []int{1, 2, 3}}}
		dummyVals := make([]operators.Value, 4)
		dummyLT := makeTestLifetimes(t, dummyVals, dummySteps, map[string]int{})
		if err := p.detectFusedLayerNormChannelFirstTranspose(canceledCtx, dummyVals, dummySteps, make([]*graph.Constant, 4), dummyLT, map[string]int{}); err == nil {
			t.Fatal("expected canceled ctx error in LNChFirstTranspose")
		}
		if err := p.detectFusedSplitQKV(canceledCtx, dummyVals, dummySteps, make([]*graph.Constant, 4), dummyLT, map[string]int{}); err == nil {
			t.Fatal("expected canceled ctx error in SplitQKV")
		}

		// SplitQKV guard matrix: wrong axis, not divisible by 3, bad split sizes, multi-consumer, bad bias, non-Reshape, bad 4D shape, mismatched heads, bad perm, partial bias
		badSplitSizes := makeConstInt64(t, []int64{3}, []int64{10, 10, 12})
		bGood := makeConstFloat32(t, []int64{16}, make([]float32, 16))
		bBad := makeConstFloat32(t, []int64{15}, make([]float32, 15))
		for _, tc := range []struct {
			name    string
			qkvDim  int64
			axis    int64
			spC     *graph.Constant
			bias0   *graph.Constant
			bias1   *graph.Constant
			r1H     int64
			r1D     int64
			perm0   []int64
			permSet bool
			op1     string
		}{
			{"bad_axis", 48, 0, nil, nil, nil, 2, 8, []int64{0, 2, 1, 3}, true, "Reshape"},
			{"not_div3", 50, -1, nil, nil, nil, 2, 8, []int64{0, 2, 1, 3}, true, "Reshape"},
			{"bad_split_const", 48, -1, badSplitSizes, nil, nil, 2, 8, []int64{0, 2, 1, 3}, true, "Reshape"},
			{"bad_bias_len", 48, -1, nil, bBad, bGood, 2, 8, []int64{0, 2, 1, 3}, true, "Reshape"},
			{"partial_bias", 48, -1, nil, bGood, nil, 2, 8, []int64{0, 2, 1, 3}, true, "Reshape"},
			{"not_reshape", 48, -1, nil, nil, nil, 2, 8, []int64{0, 2, 1, 3}, true, "Relu"},
			{"mismatched_heads", 48, -1, nil, nil, nil, 4, 4, []int64{0, 2, 1, 3}, true, "Reshape"},
			{"bad_perm", 48, -1, nil, nil, nil, 2, 8, []int64{0, 1, 2, 3}, true, "Reshape"},
			{"no_perm_set", 48, -1, nil, nil, nil, 2, 8, nil, false, "Reshape"},
		} {
			vals := []operators.Value{
				{Name: "qkv", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 1, 4, tc.qkvDim)}, // 0
				{Name: "sp", Producer: -1, Info: v021FixedInfo(Int64, 3)},                               // 1
				{Name: "q0", Producer: 0, Info: v021FixedInfo(Float32, 1, 4, 16)},                       // 2
				{Name: "k0", Producer: 0, Info: v021FixedInfo(Float32, 1, 4, 16)},                       // 3
				{Name: "v0", Producer: 0, Info: v021FixedInfo(Float32, 1, 4, 16)},                       // 4
				{Name: "b0", Producer: -1, Info: v021FixedInfo(Float32, 16)},                            // 5
				{Name: "b1", Producer: -1, Info: v021FixedInfo(Float32, 16)},                            // 6
				{Name: "q1", Producer: 1, Info: v021FixedInfo(Float32, 1, 4, 16)},                       // 7
				{Name: "k1", Producer: 2, Info: v021FixedInfo(Float32, 1, 4, 16)},                       // 8
				{Name: "qr", Producer: 3, Info: v021FixedInfo(Float32, 1, 4, 2, 8)},                     // 9
				{Name: "kr", Producer: 4, Info: v021FixedInfo(Float32, 1, 4, tc.r1H, tc.r1D)},           // 10
				{Name: "vr", Producer: 5, Info: v021FixedInfo(Float32, 1, 4, 2, 8)},                     // 11
				{Name: "qt", Producer: 6, Info: v021FixedInfo(Float32, 1, 2, 4, 8)},                     // 12
				{Name: "kt", Producer: 7, Info: v021FixedInfo(Float32, 1, 2, 4, 8)},                     // 13
				{Name: "vt", Producer: 8, Info: v021FixedInfo(Float32, 1, 2, 4, 8)},                     // 14
				{Name: "sh", Producer: -1, Info: v021FixedInfo(Int64, 4)},                               // 15
			}
			consts := make([]*graph.Constant, len(vals))
			consts[1] = tc.spC
			splitIns := []int{0}
			if tc.spC != nil {
				splitIns = []int{0, 1}
			}
			steps := []operators.Step{
				{Index: 0, Operator: "Split", Inputs: splitIns, Outputs: []int{2, 3, 4}, Axis: tc.axis},
			}
			qIn, kIn := 2, 3
			if tc.bias0 != nil {
				consts[5] = tc.bias0
				steps = append(steps, operators.Step{Index: 1, Operator: "Add", Inputs: []int{2, 5}, Outputs: []int{7}})
				qIn = 7
			}
			if tc.bias1 != nil {
				consts[6] = tc.bias1
				steps = append(steps, operators.Step{Index: 2, Operator: "Add", Inputs: []int{3, 6}, Outputs: []int{8}})
				kIn = 8
			}
			steps = append(steps,
				operators.Step{Index: 3, Operator: tc.op1, Inputs: []int{qIn, 15}, Outputs: []int{9}},
				operators.Step{Index: 4, Operator: "Reshape", Inputs: []int{kIn, 15}, Outputs: []int{10}},
				operators.Step{Index: 5, Operator: "Reshape", Inputs: []int{4, 15}, Outputs: []int{11}},
				operators.Step{Index: 6, Operator: "Transpose", Inputs: []int{9}, Outputs: []int{12}, Permutation: tc.perm0, PermutationSet: tc.permSet},
				operators.Step{Index: 7, Operator: "Transpose", Inputs: []int{10}, Outputs: []int{13}, Permutation: []int64{0, 2, 1, 3}, PermutationSet: true},
				operators.Step{Index: 8, Operator: "Transpose", Inputs: []int{11}, Outputs: []int{14}, Permutation: []int64{0, 2, 1, 3}, PermutationSet: true},
			)
			outs := map[string]int{"qt": 12, "kt": 13, "vt": 14}
			lt := makeTestLifetimes(t, vals, steps, outs)
			tp := makeV021TestPlan()
			if err := tp.detectFusedSplitQKV(context.Background(), vals, steps, consts, lt, outs); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			if len(tp.fusedSplitQKV) != 0 {
				t.Fatalf("%s: expected 0 fusedSplitQKV, got %d", tc.name, len(tp.fusedSplitQKV))
			}
		}

		// LNChFirstTranspose guards (non-LN, bad axis, bad perm2, non-1D weight)
		lnVals := []operators.Value{
			{Name: "x", Input: true, Producer: -1}, // 0
			{Name: "t1", Producer: 0},              // 1
			{Name: "w", Producer: -1},              // 2
			{Name: "ln", Producer: 1},              // 3
			{Name: "t2", Producer: 2},              // 4
		}
		lnSteps := []operators.Step{
			{Index: 0, Operator: "Transpose", Inputs: []int{0}, Outputs: []int{1}, Permutation: []int64{0, 2, 3, 1}, PermutationSet: true},
			{Index: 1, Operator: "LayerNormalization", Inputs: []int{1, 2}, Outputs: []int{3}, Axis: 1, Epsilon: 1e-5}, // bad axis
			{Index: 2, Operator: "Transpose", Inputs: []int{3}, Outputs: []int{4}, Permutation: []int64{0, 3, 1, 2}, PermutationSet: true},
		}
		lnLT := makeTestLifetimes(t, lnVals, lnSteps, map[string]int{"t2": 4})
		tpLN := makeV021TestPlan()
		_ = tpLN.detectFusedLayerNormChannelFirstTranspose(context.Background(), lnVals, lnSteps, make([]*graph.Constant, 5), lnLT, map[string]int{"t2": 4})
		if len(tpLN.fusedLNChFirst) != 0 {
			t.Fatal("expected bad axis LNChFirstTranspose to be rejected")
		}
		lnSteps[1].Axis = -1
		lnSteps[2].Permutation = []int64{0, 1, 2, 3} // bad perm2
		_ = tpLN.detectFusedLayerNormChannelFirstTranspose(context.Background(), lnVals, lnSteps, make([]*graph.Constant, 5), lnLT, map[string]int{"t2": 4})
		if len(tpLN.fusedLNChFirst) != 0 {
			t.Fatal("expected bad perm2 LNChFirstTranspose to be rejected")
		}

		// InverseSigmoidAddSigmoid guards (bad eps, bad one constant, reversed Sub/Div order)
		iv := []operators.Value{
			{Name: "ref", Input: true, Producer: -1}, {Name: "delta", Input: true, Producer: -1},
			{Name: "eps", Producer: -1}, {Name: "oneME", Producer: -1}, {Name: "one", Producer: -1},
			{Name: "cl", Producer: 0}, {Name: "omc", Producer: 1}, {Name: "rat", Producer: 2},
			{Name: "lg", Producer: 3}, {Name: "sm", Producer: 4}, {Name: "out", Producer: 5},
		}
		is := []operators.Step{
			{Index: 0, Operator: "Clip", Inputs: []int{0, 2, 3}, Outputs: []int{5}},
			{Index: 1, Operator: "Div", Inputs: []int{5, 6}, Outputs: []int{7}},
			{Index: 2, Operator: "Sub", Inputs: []int{4, 5}, Outputs: []int{6}},
			{Index: 3, Operator: "Log", Inputs: []int{7}, Outputs: []int{8}},
			{Index: 4, Operator: "Add", Inputs: []int{1, 8}, Outputs: []int{9}},
			{Index: 5, Operator: "Sigmoid", Inputs: []int{9}, Outputs: []int{10}},
		}
		iLT := makeTestLifetimes(t, iv, is, map[string]int{"out": 10})
		tpI := makeV021TestPlan()
		tpI.scalarFloat32Constants[2] = 0.6 // invalid eps >= 0.5
		tpI.scalarFloat32Constants[3] = 0.4
		tpI.scalarFloat32Constants[4] = 1.0
		tpI.detectFusedInverseSigmoidAddSigmoid(iv, is, make([]*graph.Constant, len(iv)), iLT, map[string]int{"out": 10})
		if len(tpI.fusedInvSigAddSig) != 0 {
			t.Fatal("expected invalid eps to reject InvSigAddSig")
		}
		tpI.scalarFloat32Constants[2] = 1e-4
		tpI.scalarFloat32Constants[3] = 1.0 - 1e-4
		tpI.detectFusedInverseSigmoidAddSigmoid(iv, is, make([]*graph.Constant, len(iv)), iLT, map[string]int{"out": 10})
		if len(tpI.fusedInvSigAddSig) != 1 {
			t.Fatal("expected reversed Div/Sub order + reversed Add order to match InvSigAddSig")
		}

		// GridSample invalid mode/padding + LayerScale dynamic 1D scale & rank mismatch guards
		gsBadVals := []operators.Value{
			{Name: "v", Input: true, Producer: -1},
			{Name: "g", Input: true, Producer: -1},
			{Name: "o", Producer: 0},
		}
		for _, tc := range []struct{ mode, pad string }{
			{"bicubic", "zeros"},
			{"linear", "bogus"},
		} {
			st := []operators.Step{{Index: 0, Operator: "GridSample", Inputs: []int{0, 1}, Outputs: []int{2}, GridSampleMode: tc.mode, GridSamplePaddingMode: tc.pad}}
			lt := makeTestLifetimes(t, gsBadVals, st, map[string]int{"o": 2})
			tpG := makeV021TestPlan()
			tpG.detectFusedGridSampleWeightedReduce(gsBadVals, st, make([]*graph.Constant, 3), lt, map[string]int{"o": 2})
			if len(tpG.fusedGridSample) != 0 {
				t.Fatalf("expected %s/%s to be rejected", tc.mode, tc.pad)
			}
		}

		// SplitQKV rank-2 [S, 3*H*D] input without bias (covers rank-2 path in tryFusedSplitQKVStart)
		lsBadVals := []operators.Value{
			{Name: "x", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 2, 8)},
			{Name: "sc", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 8)},
			{Name: "res3", Input: true, Producer: -1, Info: v021FixedInfo(Float32, 1, 2, 8)},
			{Name: "m", Producer: 0, Info: v021FixedInfo(Float32, 2, 8)},
			{Name: "a", Producer: 1, Info: v021FixedInfo(Float32, 1, 2, 8)},
		}
		lsBadSteps := []operators.Step{
			{Index: 0, Operator: "Mul", Inputs: []int{0, 1}, Outputs: []int{3}},
			{Index: 1, Operator: "Add", Inputs: []int{3, 2}, Outputs: []int{4}}, // rank mismatch 2 vs 3
		}
		lsLT := makeTestLifetimes(t, lsBadVals, lsBadSteps, map[string]int{"a": 4})
		tpLS := makeV021TestPlan()
		tpLS.detectFusedLayerScale(lsBadVals, lsBadSteps, make([]*graph.Constant, 5), lsLT, map[string]int{"a": 4})
		if len(tpLS.fusedLayerScale) != 0 {
			t.Fatal("expected rank mismatch to reject LayerScale fusion")
		}
	})

	// 2. Exercise promoteScopeViews & releasePendingV021Fusions across all v0.21.0 maps
	t.Run("PromoteAndReleasePendingFusions", func(t *testing.T) {
		var dev *gpu.Device
		var err error
		if dev, err = gpu.OpenDefault(); err != nil {
			if dev, err = gpu.OpenVulkan(); err != nil {
				t.Skip("no GPU available for promoteScopeViews test")
			}
		}
		defer func() { _ = dev.Close() }()

		t1, err := dev.NewFloat32([]int64{4})
		if err != nil {
			t.Fatalf("NewFloat32: %v", err)
		}
		sc, err := dev.NewScope()
		if err != nil {
			_ = t1.Close()
			t.Fatalf("NewScope: %v", err)
		}
		v1, err := sc.View(t1, []int64{2, 2})
		if err != nil {
			_ = sc.Close()
			_ = t1.Close()
			t.Fatalf("Scope.View: %v", err)
		}
		cache := newMetalCache(dev)
		defer func() { _ = cache.close() }()

		me := &metalEvaluation{
			cache:                 cache,
			scope:                 sc,
			refs:                  map[*gpu.Tensor]int{t1: 10},
			scopeOwnedViews:       map[*gpu.Tensor]struct{}{v1: {}},
			fusedSDPAOut:          map[int]fusedLNResult{0: {tensor: v1, root: t1}},
			fusedLayerScaleOut:    map[int]fusedLNResult{0: {tensor: v1, root: t1}},
			fusedLayerScaleResOut: map[int]fusedLNResult{0: {tensor: v1, root: t1}},
			fusedSplitQKVOut: map[int]*fusedSplitQKVResult{
				0: {tensors: [3]*gpu.Tensor{v1, nil, nil}, roots: [3]*gpu.Tensor{t1, nil, nil}},
				1: nil,
			},
			fusedGridSampleHeld: map[int]*fusedGridSampleHeld{
				0: {input: v1, grid: v1, inputRoot: t1, gridRoot: t1},
				1: nil,
			},
			fusedGridSampleOut: map[int]fusedLNResult{0: {tensor: v1, root: t1}},
			fusedInvSigHeld: map[int]*fusedInvSigHeld{
				0: {ref: v1, refRoot: t1},
				1: nil,
			},
			fusedInvSigOut: map[int]fusedLNResult{0: {tensor: v1, root: t1}},
		}
		if err = me.promoteScopeViews(); err != nil {
			t.Fatalf("promoteScopeViews: %v", err)
		}
		me.releasePendingV021Fusions(me)
		for _, v := range me.views {
			_ = v.Close()
		}
		_ = sc.Close()
		_ = t1.Close()
	})
}
