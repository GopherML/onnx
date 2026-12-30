package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func TestDETRShapeMemoPreservingOpsAndRange(t *testing.T) {
	ops := []string{
		"Log", "Sin", "Cos", "Reciprocal", "Sign", "Round",
		"HardSigmoid", "HardSwish", "ReduceMax", "ReduceMin",
		"Einsum", "GatherElements", "GridSample",
		"ScatterND", "ScatterElements", "CumSum",
	}
	for _, op := range ops {
		step := operators.Step{Operator: op, Inputs: []int{0}}
		if !isShapePreservingValueOp(step, []bool{true}) {
			t.Errorf("isShapePreservingValueOp(%q) = false, want true", op)
		}
	}

	// TopK is shape-preserving when k (slot 1) is NOT value-dependent.
	topKConst := operators.Step{Operator: "TopK", Inputs: []int{0, 1}}
	if !isShapePreservingValueOp(topKConst, []bool{true, false}) {
		t.Error("TopK with constant k should be shape-preserving")
	}
	if isShapePreservingValueOp(topKConst, []bool{true, true}) {
		t.Error("TopK with value-dependent k should NOT be shape-preserving")
	}

	// Range with Float32 output dtype must be memoized even though general
	// Float32 shape-derived ops stay on GPU.
	values := []operators.Value{
		{Name: "feat", Input: true, Info: graph.ValueInfo{DataType: Float32}},
		{Name: "start", Info: graph.ValueInfo{DataType: Float32}},
		{Name: "delta", Info: graph.ValueInfo{DataType: Float32}},
		{Name: "axis_idx", Info: graph.ValueInfo{DataType: Int64}},
		{Name: "feat_shape", Info: graph.ValueInfo{DataType: Int64}},
		{Name: "h_i64", Info: graph.ValueInfo{DataType: Int64}},
		{Name: "h_f32", Info: graph.ValueInfo{DataType: Float32}},
		{Name: "grid_r", Info: graph.ValueInfo{DataType: Float32}},
		{Name: "grid_log", Info: graph.ValueInfo{DataType: Float32}},
	}
	steps := []operators.Step{
		{Index: 0, Operator: "Shape", Inputs: []int{0}, Outputs: []int{4}},
		{Index: 1, Operator: "Gather", Inputs: []int{4, 3}, Outputs: []int{5}},
		{Index: 2, Operator: "Cast", Inputs: []int{5}, Outputs: []int{6}},
		{Index: 3, Operator: "Range", Inputs: []int{1, 6, 2}, Outputs: []int{7}},
		{Index: 4, Operator: "Log", Inputs: []int{7}, Outputs: []int{8}},
	}
	plan := computeShapeMemoPlan(values, steps, map[string]int{"grid_log": 8}, nil)
	if !plan.active {
		t.Fatal("expected shapeMemoPlan to be active")
	}
	if !plan.isStepMemoized(3) {
		t.Fatalf("expected Range (Float32 output) step to be memoized, stepMemoized=%v", plan.stepMemoized)
	}
}

func buildDETRDynamicGridModel() *onnxpb.ModelProto {
	f32 := int32(onnxpb.TensorProto_FLOAT)
	i64 := int32(onnxpb.TensorProto_INT64)
	intAttr := onnxpb.AttributeProto_INT
	intsAttr := onnxpb.AttributeProto_INTS

	vi := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
		shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shape[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elem),
						Shape:    &onnxpb.TensorShapeProto{Dim: shape},
					},
				},
			},
		}
	}

	initF32 := func(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(f32), Dims: dims, FloatData: vals}
	}
	initI64 := func(name string, dims []int64, vals []int64) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(i64), Dims: dims, Int64Data: vals}
	}

	// Deterministic 1x1 conv weight over 2 channels -> 2 channels.
	convW := []float32{0.75, -0.25, 0.35, 0.90}
	convB := []float32{0.1, -0.05}
	// Grid for GridSample [1, 2, 2, 2].
	sampleGrid := []float32{
		-0.5, -0.5, 0.5, -0.5,
		-0.5, 0.5, 0.5, 0.5,
	}

	return &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("dynamic_grid_two_stage_detr_synthetic"),
			Input:  []*onnxpb.ValueInfoProto{vi("x", f32, 1, 2, 4, 4)},
			Output: []*onnxpb.ValueInfoProto{vi("out", f32, 1, 4, 2)},
			Initializer: []*onnxpb.TensorProto{
				initF32("conv_w", []int64{2, 2, 1, 1}, convW),
				initF32("conv_b", []int64{2}, convB),
				initI64("idx_h", nil, []int64{2}),
				initF32("zero_f", nil, []float32{0.0}),
				initF32("one_f", nil, []float32{1.0}),
				initF32("half_f", nil, []float32{0.5}),
				initI64("shape_11h1", []int64{4}, []int64{1, 1, 4, 1}),
				initI64("shape_11hw", []int64{4}, []int64{1, 1, 4, 4}),
				initI64("shape_flat", []int64{3}, []int64{1, 2, 16}),
				initI64("shape_1k2", []int64{3}, []int64{1, 4, 2}),
				initI64("k_val", []int64{1}, []int64{4}),
				initI64("ax2", []int64{1}, []int64{2}),
				initF32("sample_grid", []int64{1, 2, 2, 2}, sampleGrid),
				initI64("shape_141", []int64{3}, []int64{1, 4, 1}),
			},
			Node: []*onnxpb.NodeProto{
				// Stage 1: Conv feature map [1, 2, 4, 4]
				{OpType: proto.String("Conv"), Input: []string{"x", "conv_w", "conv_b"}, Output: []string{"feat"}},
				// Dynamic spatial proposal grid derived from Shape(feat)
				{OpType: proto.String("Shape"), Input: []string{"feat"}, Output: []string{"feat_shape"}},
				{OpType: proto.String("Gather"), Input: []string{"feat_shape", "idx_h"}, Output: []string{"h_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(0)}}},
				{OpType: proto.String("Cast"), Input: []string{"h_i64"}, Output: []string{"h_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))}}},
				{OpType: proto.String("Range"), Input: []string{"zero_f", "h_f32", "one_f"}, Output: []string{"coord_r"}},
				{OpType: proto.String("Add"), Input: []string{"coord_r", "half_f"}, Output: []string{"coord_shift"}},
				{OpType: proto.String("Div"), Input: []string{"coord_shift", "h_f32"}, Output: []string{"coord_norm"}},
				{OpType: proto.String("Log"), Input: []string{"coord_norm"}, Output: []string{"coord_log"}},
				{OpType: proto.String("Reshape"), Input: []string{"coord_log", "shape_11h1"}, Output: []string{"grid_col"}},
				{OpType: proto.String("Expand"), Input: []string{"grid_col", "shape_11hw"}, Output: []string{"grid_2d"}},
				{OpType: proto.String("Add"), Input: []string{"feat", "grid_2d"}, Output: []string{"feat_pos"}},
				// Flatten to [1, 2, 16] and transpose to [1, 16, 2]
				{OpType: proto.String("Reshape"), Input: []string{"feat_pos", "shape_flat"}, Output: []string{"tokens_ct"}},
				{OpType: proto.String("Transpose"), Input: []string{"tokens_ct"}, Output: []string{"tokens"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: &intsAttr, Ints: []int64{0, 2, 1}}}},
				// TopK on scores [1, 16] -> values/indices [1, 4] (int64AsInt32 on GPU)
				{OpType: proto.String("ReduceMax"), Input: []string{"tokens"}, Output: []string{"scores"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: &intsAttr, Ints: []int64{2}}, {Name: proto.String("keepdims"), Type: &intAttr, I: proto.Int64(0)}}},
				{OpType: proto.String("TopK"), Input: []string{"scores", "k_val"}, Output: []string{"topk_vals", "topk_idx"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)}, {Name: proto.String("largest"), Type: &intAttr, I: proto.Int64(1)}, {Name: proto.String("sorted"), Type: &intAttr, I: proto.Int64(1)}}},
				// Unsqueeze -> Expand on int64AsInt32 indices -> GatherElements
				{OpType: proto.String("Unsqueeze"), Input: []string{"topk_idx", "ax2"}, Output: []string{"topk_idx_u"}},
				{OpType: proto.String("Expand"), Input: []string{"topk_idx_u", "shape_1k2"}, Output: []string{"topk_idx_exp"}},
				{OpType: proto.String("GatherElements"), Input: []string{"tokens", "topk_idx_exp"}, Output: []string{"gathered"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)}}},
				// GridSample on feat [1, 2, 4, 4] with [1, 2, 2, 2] -> [1, 2, 2, 2] -> reshape [1, 4, 2]
				{OpType: proto.String("GridSample"), Input: []string{"feat", "sample_grid"}, Output: []string{"sampled"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("align_corners"), Type: &intAttr, I: proto.Int64(0)}}},
				{OpType: proto.String("Reshape"), Input: []string{"sampled", "shape_1k2"}, Output: []string{"sampled_seq"}},
				// Combine gathered proposals + sampled features + topk_vals
				{OpType: proto.String("Add"), Input: []string{"gathered", "sampled_seq"}, Output: []string{"combined"}},
				{OpType: proto.String("Reshape"), Input: []string{"topk_vals", "shape_141"}, Output: []string{"vals_col"}},
				{OpType: proto.String("Add"), Input: []string{"combined", "vals_col"}, Output: []string{"out"}},
			},
		},
	}
}

func TestDETRDynamicGridSingleScopeParity(t *testing.T) {
	raw, err := proto.Marshal(buildDETRDynamicGridModel())
	if err != nil {
		t.Fatalf("marshal model: %v", err)
	}

	xData := make([]float32, 1*2*4*4)
	for i := range xData {
		xData[i] = float32(i%11-5) * 0.17
	}
	x, err := NewFloat32([]int64{1, 2, 4, 4}, xData)
	if err != nil {
		t.Fatalf("new input: %v", err)
	}

	ctx := context.Background()
	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatalf("load CPU: %v", err)
	}
	defer func() { _ = cpuModel.Close() }()
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatalf("CPU session: %v", err)
	}
	defer func() { _ = cpuSess.Close() }()
	cpuOuts, err := cpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatalf("CPU run: %v", err)
	}
	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("CPU values: %v", err)
	}

	for _, dev := range []Device{DeviceMetal, DeviceVulkan} {
		t.Run(dev.String(), func(t *testing.T) {
			gpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: dev}})
			if errors.Is(err, ErrUnavailable) {
				t.Skipf("%s unavailable: %v", dev, err)
			}
			if err != nil {
				t.Fatalf("load %s: %v", dev, err)
			}
			defer func() { _ = gpuModel.Close() }()
			gpuSess, err := gpuModel.NewSession()
			if err != nil {
				t.Fatalf("%s session: %v", dev, err)
			}
			defer func() { _ = gpuSess.Close() }()
			gpuOuts, err := gpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
			if err != nil {
				t.Fatalf("%s run: %v", dev, err)
			}
			got, err := gpuOuts[0].Tensor.Float32Values()
			if err != nil {
				t.Fatalf("%s values: %v", dev, err)
			}
			if len(got) != len(want) {
				t.Fatalf("len mismatch: got %d want %d", len(got), len(want))
			}
			for i := range want {
				if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
					t.Errorf("idx %d: got %g want %g (diff %g)", i, got[i], want[i], diff)
				}
			}
			stats, err := gpuSess.GPUStats()
			if err != nil || !stats.Active || stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
				t.Fatalf("%s stats = (%+v, %v), want Active=true HostFallbackOps=0 ScopeSubmits=1", dev, stats, err)
			}
			t.Logf("%s stats: DeviceOps=%d HostFallbackOps=%d ScopeSubmits=%d HostUploads=%d HostDownloads=%d",
				dev, stats.DeviceOps, stats.HostFallbackOps, stats.ScopeSubmits, stats.HostUploads, stats.HostDownloads)
		})
	}
}

func TestDETRShapeMemoConstOfShapeCastAndBoolWhereSingleScope(t *testing.T) {
	f32 := int32(onnxpb.TensorProto_FLOAT)
	i64 := int32(onnxpb.TensorProto_INT64)
	intAttr := onnxpb.AttributeProto_INT

	viDynamic := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
		shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			if d < 0 {
				shape[i] = &onnxpb.TensorShapeProto_Dimension{
					Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "dyn"},
				}
			} else {
				shape[i] = &onnxpb.TensorShapeProto_Dimension{
					Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
				}
			}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elem),
						Shape:    &onnxpb.TensorShapeProto{Dim: shape},
					},
				},
			},
		}
	}

	initF32 := func(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(f32), Dims: dims, FloatData: vals}
	}
	initI64 := func(name string, dims []int64, vals []int64) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(i64), Dims: dims, Int64Data: vals}
	}

	fillVal := &onnxpb.TensorProto{DataType: proto.Int32(f32), Dims: []int64{1}, FloatData: []float32{2.0}}
	tensorAttr := onnxpb.AttributeProto_TENSOR

	model := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("shape_memo_const_of_shape_cast_bool_where"),
			Input:  []*onnxpb.ValueInfoProto{viDynamic("x", f32, 1, 2, -1, -1)},
			Output: []*onnxpb.ValueInfoProto{viDynamic("out", f32, 1, 2, -1, -1)},
			Initializer: []*onnxpb.TensorProto{
				initF32("conv_w", []int64{2, 2, 1, 1}, []float32{0.5, -0.25, 0.75, 1.0}),
				initF32("conv_b", []int64{2}, []float32{0.1, -0.1}),
				initI64("idx_h", []int64{1}, []int64{2}),
				initI64("ref_dim", []int64{1}, []int64{4}),
				initI64("ax0", []int64{1}, []int64{0}),
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("Conv"), Input: []string{"x", "conv_w", "conv_b"}, Output: []string{"feat"}},
				// Dynamic pure shape-derived chain:
				// Shape(feat) -> Gather -> ConstantOfShape(f32) -> Cast(f32->i64)
				// + Equal -> Not -> And -> Or -> Where(i64) -> ReduceSum(i64) -> Unsqueeze
				{OpType: proto.String("Shape"), Input: []string{"feat"}, Output: []string{"feat_shape"}},
				{OpType: proto.String("Gather"), Input: []string{"feat_shape", "idx_h"}, Output: []string{"h_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(0)}}},
				{OpType: proto.String("ConstantOfShape"), Input: []string{"idx_h"}, Output: []string{"cos_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value"), Type: &tensorAttr, T: fillVal}}},
				{OpType: proto.String("Cast"), Input: []string{"cos_f32"}, Output: []string{"cos_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_INT64))}}},
				{OpType: proto.String("Equal"), Input: []string{"h_i64", "ref_dim"}, Output: []string{"eq_b"}},
				{OpType: proto.String("Not"), Input: []string{"eq_b"}, Output: []string{"not_b"}},
				{OpType: proto.String("And"), Input: []string{"eq_b", "eq_b"}, Output: []string{"and_b"}},
				{OpType: proto.String("Or"), Input: []string{"and_b", "not_b"}, Output: []string{"or_b"}},
				{OpType: proto.String("Where"), Input: []string{"or_b", "h_i64", "cos_i64"}, Output: []string{"sel_i64"}},
				{OpType: proto.String("ReduceSum"), Input: []string{"sel_i64"}, Output: []string{"sum_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: &intAttr, I: proto.Int64(1)}}},
				{OpType: proto.String("Unsqueeze"), Input: []string{"sum_i64", "ax0"}, Output: []string{"sum_u"}},
				{OpType: proto.String("Cast"), Input: []string{"sum_u"}, Output: []string{"sum_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))}}},
				{OpType: proto.String("Add"), Input: []string{"feat", "sum_f32"}, Output: []string{"out"}},
			},
		},
	}

	raw, err := proto.Marshal(model)
	if err != nil {
		t.Fatalf("marshal model: %v", err)
	}

	xData := make([]float32, 1*2*4*4)
	for i := range xData {
		xData[i] = float32(i%7-3) * 0.25
	}
	x, err := NewFloat32([]int64{1, 2, 4, 4}, xData)
	if err != nil {
		t.Fatalf("new input: %v", err)
	}

	ctx := context.Background()
	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatalf("load CPU: %v", err)
	}
	defer func() { _ = cpuModel.Close() }()
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatalf("CPU session: %v", err)
	}
	defer func() { _ = cpuSess.Close() }()
	cpuOuts, err := cpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatalf("CPU run: %v", err)
	}
	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("CPU values: %v", err)
	}

	gpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("metal unavailable: %v", err)
	}
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer func() { _ = gpuModel.Close() }()
	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		t.Fatalf("metal session: %v", err)
	}
	defer func() { _ = gpuSess.Close() }()

	// Run 1 (cache miss / recording): must stay single-scope (no premature GPU flush).
	outs1, err := gpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatalf("metal run 1: %v", err)
	}
	stats1, err := gpuSess.GPUStats()
	if err != nil || !stats1.Active || stats1.ScopeSubmits != 1 {
		t.Fatalf("run 1 stats = (%+v, %v), want Active=true ScopeSubmits=1", stats1, err)
	}
	t.Logf("run 1 (miss): DeviceOps=%d HostFallbackOps=%d ScopeSubmits=%d HostDownloads=%d active=%v memoized=%d cached=%d",
		stats1.DeviceOps, stats1.HostFallbackOps, stats1.ScopeSubmits, stats1.HostDownloads,
		gpuModel.plan.metal.shapeMemo.active, gpuModel.plan.metal.shapeMemo.memoizedStepCnt,
		len(gpuSess.shapeMemo.entries))

	// Run 2 (cache hit): must be single-scope with zero host fallbacks.
	outs2, err := gpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatalf("metal run 2: %v", err)
	}
	stats2, err := gpuSess.GPUStats()
	if err != nil || !stats2.Active || stats2.ScopeSubmits != 1 || stats2.HostFallbackOps != 0 {
		t.Fatalf("run 2 stats = (%+v, %v), want Active=true ScopeSubmits=1 HostFallbackOps=0", stats2, err)
	}
	t.Logf("run 2 (hit):  DeviceOps=%d HostFallbackOps=%d ScopeSubmits=%d HostDownloads=%d",
		stats2.DeviceOps, stats2.HostFallbackOps, stats2.ScopeSubmits, stats2.HostDownloads)

	for runIdx, outs := range [][]NamedTensor{outs1, outs2} {
		got, err := outs[0].Tensor.Float32Values()
		if err != nil {
			t.Fatalf("run %d values: %v", runIdx+1, err)
		}
		if len(got) != len(want) {
			t.Fatalf("run %d len mismatch: got %d want %d", runIdx+1, len(got), len(want))
		}
		for i := range want {
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-4 {
				t.Errorf("run %d idx %d: got %g want %g (diff %g)", runIdx+1, i, got[i], want[i], diff)
			}
		}
	}
}

func buildDETRProposalValidityMaskModel() *onnxpb.ModelProto {
	f32 := int32(onnxpb.TensorProto_FLOAT)
	i64 := int32(onnxpb.TensorProto_INT64)
	intAttr := onnxpb.AttributeProto_INT
	tensorAttr := onnxpb.AttributeProto_TENSOR

	vi := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
		shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shape[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elem),
						Shape:    &onnxpb.TensorShapeProto{Dim: shape},
					},
				},
			},
		}
	}

	initF32 := func(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(f32), Dims: dims, FloatData: vals}
	}
	initI64 := func(name string, dims []int64, vals []int64) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(i64), Dims: dims, Int64Data: vals}
	}

	fillThree := &onnxpb.TensorProto{DataType: proto.Int32(f32), Dims: []int64{1}, FloatData: []float32{3.0}}

	return &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("two_stage_detr_proposal_validity_mask"),
			Input: []*onnxpb.ValueInfoProto{
				vi("boxes", f32, 1, 2500, 4),
				vi("scores", f32, 1, 2500, 4),
			},
			Output: []*onnxpb.ValueInfoProto{
				vi("topk_vals", f32, 1, 300, 4),
				vi("topk_idx", i64, 1, 300, 4),
			},
			Initializer: []*onnxpb.TensorProto{
				initI64("shape_1", []int64{1}, []int64{1}),
				initF32("lo", nil, []float32{0.01}),
				initF32("hi", nil, []float32{0.99}),
				initF32("neg_inf", nil, []float32{-1e4}),
				initI64("ax_neg1", []int64{1}, []int64{-1}),
				initI64("k_300", []int64{1}, []int64{300}),
			},
			Node: []*onnxpb.NodeProto{
				// ConstantOfShape(float32) -> Cast(float32->int64) produces threshold 3
				{OpType: proto.String("ConstantOfShape"), Input: []string{"shape_1"}, Output: []string{"thresh_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value"), Type: &tensorAttr, T: fillThree}}},
				{OpType: proto.String("Cast"), Input: []string{"thresh_f32"}, Output: []string{"thresh_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_INT64))}}},
				// boxes [1, 2500, 4] -> Greater(> 0.01) & Less(< 0.99) -> And
				{OpType: proto.String("Greater"), Input: []string{"boxes", "lo"}, Output: []string{"gt_lo"}},
				{OpType: proto.String("Less"), Input: []string{"boxes", "hi"}, Output: []string{"lt_hi"}},
				{OpType: proto.String("And"), Input: []string{"gt_lo", "lt_hi"}, Output: []string{"in_bounds"}},
				// Cast(bool->int64) -> ReduceSum(axis=-1, keepdims=1) -> Greater(> 3) -> Not -> Not
				{OpType: proto.String("Cast"), Input: []string{"in_bounds"}, Output: []string{"in_bounds_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_INT64))}}},
				{OpType: proto.String("ReduceSum"), Input: []string{"in_bounds_i64", "ax_neg1"}, Output: []string{"valid_cnt"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: &intAttr, I: proto.Int64(1)}}},
				{OpType: proto.String("Greater"), Input: []string{"valid_cnt", "thresh_i64"}, Output: []string{"valid_gt3"}},
				{OpType: proto.String("Not"), Input: []string{"valid_gt3"}, Output: []string{"invalid_mask"}},
				{OpType: proto.String("Not"), Input: []string{"invalid_mask"}, Output: []string{"valid_mask"}},
				// Where(mask, scores, -1e4) -> TopK(axis=1, k=300)
				{OpType: proto.String("Where"), Input: []string{"valid_mask", "scores", "neg_inf"}, Output: []string{"masked_scores"}},
				{OpType: proto.String("TopK"), Input: []string{"masked_scores", "k_300"}, Output: []string{"topk_vals", "topk_idx"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)},
						{Name: proto.String("largest"), Type: &intAttr, I: proto.Int64(1)},
						{Name: proto.String("sorted"), Type: &intAttr, I: proto.Int64(1)},
					}},
			},
		},
	}
}

func makeDETRProposalValidityInputs(t *testing.T) (boxes, scores *Tensor) {
	t.Helper()
	boxData := make([]float32, 1*2500*4)
	scoreData := make([]float32, 1*2500*4)
	for i := 0; i < 2500; i++ {
		for c := 0; c < 4; c++ {
			idx := i*4 + c
			// Make ~65% of proposals have all 4 coords strictly in (0.01, 0.99).
			switch {
			case i%7 == 0 && c == 0:
				boxData[idx] = 0.005
			case i%11 == 0 && c == 2:
				boxData[idx] = 0.995
			default:
				boxData[idx] = 0.05 + 0.90*float32((i*31+c*17)%997)/997.0
			}
			// Unique deterministic scores so TopK ordering has zero ties.
			scoreData[idx] = float32(((i*131+c*19)%2500)-1250)*0.01 + float32(i)*1e-5 + float32(c)*1e-4
		}
	}
	var err error
	if boxes, err = NewFloat32([]int64{1, 2500, 4}, boxData); err != nil {
		t.Fatalf("new boxes: %v", err)
	}
	if scores, err = NewFloat32([]int64{1, 2500, 4}, scoreData); err != nil {
		t.Fatalf("new scores: %v", err)
	}
	return boxes, scores
}

func verifyDETRProposalValidityMaskSingleScope(t *testing.T, device Device) {
	t.Helper()
	raw, err := proto.Marshal(buildDETRProposalValidityMaskModel())
	if err != nil {
		t.Fatalf("marshal model: %v", err)
	}
	boxes, scores := makeDETRProposalValidityInputs(t)
	inputs := map[string]*Tensor{"boxes": boxes, "scores": scores}

	ctx := context.Background()
	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatalf("load CPU: %v", err)
	}
	defer func() { _ = cpuModel.Close() }()
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatalf("CPU session: %v", err)
	}
	defer func() { _ = cpuSess.Close() }()
	cpuOuts, err := cpuSess.Run(ctx, inputs, RunOptions{})
	if err != nil {
		t.Fatalf("CPU run: %v", err)
	}
	wantVals, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("CPU topk_vals: %v", err)
	}
	wantIdx, err := cpuOuts[1].Tensor.Int64Values()
	if err != nil {
		t.Fatalf("CPU topk_idx: %v", err)
	}

	gpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: device}})
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("device %v unavailable: %v", device, err)
	}
	if err != nil {
		t.Fatalf("load GPU (%v): %v", device, err)
	}
	defer func() { _ = gpuModel.Close() }()
	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		t.Fatalf("GPU session: %v", err)
	}
	defer func() { _ = gpuSess.Close() }()

	// Run 1 (shape memo record) + Run 2 (warm single-scope steady state).
	if _, err := gpuSess.Run(ctx, inputs, RunOptions{}); err != nil {
		t.Fatalf("GPU run 1: %v", err)
	}
	gpuOuts, err := gpuSess.Run(ctx, inputs, RunOptions{})
	if err != nil {
		t.Fatalf("GPU run 2: %v", err)
	}
	stats, err := gpuSess.GPUStats()
	if err != nil || !stats.Active {
		t.Fatalf("GPUStats = (%+v, %v), want Active=true", stats, err)
	}
	if stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
		t.Fatalf("device=%v stats=%+v, want ScopeSubmits=1 HostFallbackOps=0", device, stats)
	}

	gotVals, err := gpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("GPU topk_vals: %v", err)
	}
	gotIdx, err := gpuOuts[1].Tensor.Int64Values()
	if err != nil {
		t.Fatalf("GPU topk_idx: %v", err)
	}
	var maxAbsErr float64
	nanCount := 0
	for i := range wantVals {
		if math.IsNaN(float64(gotVals[i])) || math.IsInf(float64(gotVals[i]), 0) {
			nanCount++
			continue
		}
		if d := math.Abs(float64(gotVals[i] - wantVals[i])); d > maxAbsErr {
			maxAbsErr = d
		}
	}
	if nanCount != 0 {
		t.Fatalf("device=%v got %d NaN/Inf values", device, nanCount)
	}
	if maxAbsErr > 1e-5 {
		t.Fatalf("device=%v maxAbsErr=%g exceeds 1e-5", device, maxAbsErr)
	}
	for i := range wantIdx {
		if gotIdx[i] != wantIdx[i] {
			t.Fatalf("device=%v topk_idx[%d]=%d want %d", device, i, gotIdx[i], wantIdx[i])
		}
	}
	t.Logf("device=%v ScopeSubmits=%d HostFallbackOps=%d DeviceOps=%d NaN=%d maxAbsErr=%g",
		device, stats.ScopeSubmits, stats.HostFallbackOps, stats.DeviceOps, nanCount, maxAbsErr)
}

func TestDETRProposalValidityMaskSingleScopeMetal(t *testing.T) {
	verifyDETRProposalValidityMaskSingleScope(t, DeviceMetal)
}

func TestGPUCompareLogicalCastReduceOutputsMetal(t *testing.T) {
	f32 := int32(onnxpb.TensorProto_FLOAT)
	i64 := int32(onnxpb.TensorProto_INT64)
	i32 := int32(onnxpb.TensorProto_INT32)
	bl := int32(onnxpb.TensorProto_BOOL)
	intAttr := onnxpb.AttributeProto_INT

	vi := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
		shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shape[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elem),
						Shape:    &onnxpb.TensorShapeProto{Dim: shape},
					},
				},
			},
		}
	}

	model := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph: &onnxpb.GraphProto{
			Name:  proto.String("gpu_compare_logical_cast_outputs"),
			Input: []*onnxpb.ValueInfoProto{vi("x", f32, 2, 4)},
			Output: []*onnxpb.ValueInfoProto{
				vi("out_bool", bl, 2, 4),
				vi("out_i64", i64, 2, 4),
				vi("out_i32", i32, 2, 4),
				vi("out_f32", f32, 2, 4),
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("c_lo"), DataType: proto.Int32(f32), FloatData: []float32{0.0}},
				{Name: proto.String("c_hi"), DataType: proto.Int32(f32), FloatData: []float32{2.0}},
				{Name: proto.String("c_two"), DataType: proto.Int32(i64), Int64Data: []int64{2}},
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("GreaterOrEqual"), Input: []string{"x", "c_lo"}, Output: []string{"ge"}},
				{OpType: proto.String("LessOrEqual"), Input: []string{"x", "c_hi"}, Output: []string{"le"}},
				{OpType: proto.String("Or"), Input: []string{"ge", "le"}, Output: []string{"or_b"}},
				{OpType: proto.String("Equal"), Input: []string{"ge", "or_b"}, Output: []string{"out_bool"}},
				{OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"out_i64"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_INT64))}}},
				{OpType: proto.String("Cast"), Input: []string{"x"}, Output: []string{"out_i32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_INT32))}}},
				{OpType: proto.String("Equal"), Input: []string{"out_i64", "c_two"}, Output: []string{"eq_i64"}},
				{OpType: proto.String("Cast"), Input: []string{"eq_i64"}, Output: []string{"eq_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))}}},
				{OpType: proto.String("Cast"), Input: []string{"out_i64"}, Output: []string{"i64_f32"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))}}},
				{OpType: proto.String("Add"), Input: []string{"eq_f32", "i64_f32"}, Output: []string{"out_f32"}},
			},
		},
	}

	raw, err := proto.Marshal(model)
	if err != nil {
		t.Fatal(err)
	}
	x, err := NewFloat32([]int64{2, 4}, []float32{-1.0, 0.0, 1.0, 2.0, 2.0, 3.0, -0.5, 1.5})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cpuModel.Close() }()
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cpuSess.Close() }()
	cpuOuts, err := cpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	gpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("metal unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gpuModel.Close() }()
	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gpuSess.Close() }()
	gpuOuts, err := gpuSess.Run(ctx, map[string]*Tensor{"x": x}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	stats, err := gpuSess.GPUStats()
	if err != nil || !stats.Active || stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
		t.Fatalf("stats = (%+v, %v), want ScopeSubmits=1 HostFallbackOps=0", stats, err)
	}

	wantBool, _ := cpuOuts[0].Tensor.BoolValues()
	gotBool, _ := gpuOuts[0].Tensor.BoolValues()
	for i := range wantBool {
		if gotBool[i] != wantBool[i] {
			t.Errorf("out_bool[%d]=%v want %v", i, gotBool[i], wantBool[i])
		}
	}
	wantI64, _ := cpuOuts[1].Tensor.Int64Values()
	gotI64, _ := gpuOuts[1].Tensor.Int64Values()
	for i := range wantI64 {
		if gotI64[i] != wantI64[i] {
			t.Errorf("out_i64[%d]=%d want %d", i, gotI64[i], wantI64[i])
		}
	}
	wantI32, _ := cpuOuts[2].Tensor.Int32Values()
	gotI32, _ := gpuOuts[2].Tensor.Int32Values()
	for i := range wantI32 {
		if gotI32[i] != wantI32[i] {
			t.Errorf("out_i32[%d]=%d want %d", i, gotI32[i], wantI32[i])
		}
	}
	wantF32, _ := cpuOuts[3].Tensor.Float32Values()
	gotF32, _ := gpuOuts[3].Tensor.Float32Values()
	for i := range wantF32 {
		if math.Abs(float64(gotF32[i]-wantF32[i])) > 1e-5 {
			t.Errorf("out_f32[%d]=%g want %g", i, gotF32[i], wantF32[i])
		}
	}
}

func buildDETRZeroElemAndMultiAxisSliceModel() *onnxpb.ModelProto {
	f32 := int32(onnxpb.TensorProto_FLOAT)
	i64 := int32(onnxpb.TensorProto_INT64)
	intAttr := onnxpb.AttributeProto_INT
	intsAttr := onnxpb.AttributeProto_INTS

	vi := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
		shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shape[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elem),
						Shape:    &onnxpb.TensorShapeProto{Dim: shape},
					},
				},
			},
		}
	}

	i64Init := func(name string, vals ...int64) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{
			Name:      proto.String(name),
			DataType:  proto.Int32(i64),
			Dims:      []int64{int64(len(vals))},
			Int64Data: vals,
		}
	}
	f32Init := func(name string, vals ...float32) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{
			Name:      proto.String(name),
			DataType:  proto.Int32(f32),
			Dims:      []int64{int64(len(vals))},
			FloatData: vals,
		}
	}

	graph := &onnxpb.GraphProto{
		Name: proto.String("detr_zero_elem_and_multiaxis_slice"),
		Input: []*onnxpb.ValueInfoProto{
			vi("x", f32, 1, 300, 4),
		},
		Output: []*onnxpb.ValueInfoProto{
			vi("out", f32, 1, 150, 2),
		},
		Initializer: []*onnxpb.TensorProto{
			f32Init("bias", 0.5),
			// 1-axis zero-element slice [1, 300, 4] -> [1, 0, 4]
			i64Init("z1_starts", 0),
			i64Init("z1_ends", 0),
			i64Init("z1_axes", 1),
			i64Init("z1_steps", 1),
			// Zero-element consumer shapes
			i64Init("z_reshape_4d", 1, 0, 2, 2),
			i64Init("z_reshape_3d", 1, 0, 4),
			i64Init("z_expand_shape", 1, 0, 4),
			// 2-axis empty slice [1, 300, 4] -> [1, 0, 2]
			i64Init("z2_starts", 0, 0),
			i64Init("z2_ends", 0, 2),
			i64Init("z2_axes", 1, 2),
			i64Init("z2_steps", 1, 1),
			// 2-axis non-empty slice [1, 300, 4] -> [1, 200, 2]
			i64Init("m2_starts", 10, 1),
			i64Init("m2_ends", 210, 3),
			i64Init("m2_axes", 1, 2),
			i64Init("m2_steps", 1, 1),
			// 2-axis identity slice [1, 200, 2] -> [1, 200, 2]
			i64Init("id2_starts", 0, 0),
			i64Init("id2_ends", 200, 2),
			i64Init("id2_axes", 1, 2),
			i64Init("id2_steps", 1, 1),
			// 2-axis with 1 full-span no-op + 1 active axis [1, 200, 2] -> [1, 150, 2]
			i64Init("s1_starts", 10, 0),
			i64Init("s1_ends", 160, 2),
			i64Init("s1_axes", 1, 2),
			i64Init("s1_steps", 1, 1),
		},
		Node: []*onnxpb.NodeProto{
			// Force x onto GPU inside m.scope.
			{OpType: proto.String("Add"), Input: []string{"x", "bias"}, Output: []string{"gpu_x"}},
			// 1-axis zero-element Slice [1, 300, 4] -> [1, 0, 4].
			{OpType: proto.String("Slice"), Input: []string{"gpu_x", "z1_starts", "z1_ends", "z1_axes", "z1_steps"}, Output: []string{"empty_1d"}},
			// Zero-element downstream consumers (must not flush or fallback).
			{OpType: proto.String("Reshape"), Input: []string{"empty_1d", "z_reshape_4d"}, Output: []string{"empty_4d"}},
			{OpType: proto.String("Reshape"), Input: []string{"empty_4d", "z_reshape_3d"}, Output: []string{"empty_3d"}},
			{OpType: proto.String("Transpose"), Input: []string{"empty_3d"}, Output: []string{"empty_tr1"}, Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("perm"), Type: &intsAttr, Ints: []int64{0, 2, 1}},
			}},
			{OpType: proto.String("Transpose"), Input: []string{"empty_tr1"}, Output: []string{"empty_tr2"}, Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("perm"), Type: &intsAttr, Ints: []int64{0, 2, 1}},
			}},
			{OpType: proto.String("Expand"), Input: []string{"empty_tr2", "z_expand_shape"}, Output: []string{"empty_exp"}},
			{OpType: proto.String("Cast"), Input: []string{"empty_exp"}, Output: []string{"empty_cast"}, Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))},
			}},
			{OpType: proto.String("Concat"), Input: []string{"empty_cast", "empty_1d"}, Output: []string{"empty_cat"}, Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)},
			}},
			// Concat([1, 0, 4], [1, 300, 4]) -> [1, 300, 4] in-scope.
			{OpType: proto.String("Concat"), Input: []string{"empty_cat", "gpu_x"}, Output: []string{"merged"}, Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)},
			}},
			// 2-axis empty Slice [1, 300, 4] -> [1, 0, 2].
			{OpType: proto.String("Slice"), Input: []string{"merged", "z2_starts", "z2_ends", "z2_axes", "z2_steps"}, Output: []string{"empty_2d"}},
			// 2-axis non-empty Slice [1, 300, 4] -> [1, 200, 2].
			{OpType: proto.String("Slice"), Input: []string{"merged", "m2_starts", "m2_ends", "m2_axes", "m2_steps"}, Output: []string{"sliced_2d"}},
			// 2-axis identity Slice [1, 200, 2] -> [1, 200, 2].
			{OpType: proto.String("Slice"), Input: []string{"sliced_2d", "id2_starts", "id2_ends", "id2_axes", "id2_steps"}, Output: []string{"sliced_id"}},
			// 2-axis with 1 full-span no-op elided -> 1 active SliceAxis [1, 150, 2].
			{OpType: proto.String("Slice"), Input: []string{"sliced_id", "s1_starts", "s1_ends", "s1_axes", "s1_steps"}, Output: []string{"sliced_1a"}},
			// Concat([1, 0, 2], [1, 150, 2]) -> [1, 150, 2].
			{OpType: proto.String("Concat"), Input: []string{"empty_2d", "sliced_1a"}, Output: []string{"out"}, Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)},
			}},
		},
	}

	return &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
		Graph:       graph,
	}
}

func verifyDETRZeroElemAndMultiAxisSliceSingleScope(t *testing.T, device Device) {
	t.Helper()
	raw, err := proto.Marshal(buildDETRZeroElemAndMultiAxisSliceModel())
	if err != nil {
		t.Fatalf("marshal model: %v", err)
	}

	xData := make([]float32, 1*300*4)
	for i := range xData {
		xData[i] = float32(i%97)*0.03125 - 1.25
	}
	x, err := NewFloat32([]int64{1, 300, 4}, xData)
	if err != nil {
		t.Fatalf("new input: %v", err)
	}
	inputs := map[string]*Tensor{"x": x}
	ctx := context.Background()

	cpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
	if err != nil {
		t.Fatalf("load CPU: %v", err)
	}
	defer func() { _ = cpuModel.Close() }()
	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatalf("CPU session: %v", err)
	}
	defer func() { _ = cpuSess.Close() }()
	cpuOuts, err := cpuSess.Run(ctx, inputs, RunOptions{})
	if err != nil {
		t.Fatalf("CPU run: %v", err)
	}
	want, err := cpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("CPU out: %v", err)
	}

	gpuModel, err := LoadBytes(ctx, raw, Options{Execution: ExecutionOptions{Device: device}})
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("device %v unavailable: %v", device, err)
	}
	if err != nil {
		t.Fatalf("load GPU (%v): %v", device, err)
	}
	defer func() { _ = gpuModel.Close() }()
	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		t.Fatalf("GPU session: %v", err)
	}
	defer func() { _ = gpuSess.Close() }()
	gpuOuts, err := gpuSess.Run(ctx, inputs, RunOptions{})
	if err != nil {
		t.Fatalf("GPU run: %v", err)
	}
	stats, err := gpuSess.GPUStats()
	if err != nil || !stats.Active {
		t.Fatalf("GPUStats = (%+v, %v), want Active=true", stats, err)
	}
	if stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 || stats.HostDownloads != 1 {
		t.Fatalf("device=%v stats=%+v, want ScopeSubmits=1 HostFallbackOps=0 HostDownloads=1", device, stats)
	}

	got, err := gpuOuts[0].Tensor.Float32Values()
	if err != nil {
		t.Fatalf("GPU out: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d want %d", len(got), len(want))
	}
	var maxAbsErr float64
	nanCount := 0
	for i := range want {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			nanCount++
			continue
		}
		if d := math.Abs(float64(got[i] - want[i])); d > maxAbsErr {
			maxAbsErr = d
		}
	}
	if nanCount != 0 || maxAbsErr > 1e-5 {
		t.Fatalf("device=%v nan=%d maxAbsErr=%g", device, nanCount, maxAbsErr)
	}
	t.Logf("device=%v submits=%d fb_ops=%d host_downloads=%d nan=%d max_abs_err=%.3e",
		device, stats.ScopeSubmits, stats.HostFallbackOps, stats.HostDownloads, nanCount, maxAbsErr)

	// Also verify rank-7 outer==1 Slice (GatherRows path) and GPU Bool/Int64 multi-axis Slice.
	t.Run("rank7_and_bool_int64_slice", func(t *testing.T) {
		f32 := int32(onnxpb.TensorProto_FLOAT)
		i64 := int32(onnxpb.TensorProto_INT64)
		boolT := int32(onnxpb.TensorProto_BOOL)
		intAttr := onnxpb.AttributeProto_INT

		vi := func(name string, elem int32, dims ...int64) *onnxpb.ValueInfoProto {
			shape := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
			for i, d := range dims {
				shape[i] = &onnxpb.TensorShapeProto_Dimension{
					Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
				}
			}
			return &onnxpb.ValueInfoProto{
				Name: proto.String(name),
				Type: &onnxpb.TypeProto{
					Value: &onnxpb.TypeProto_TensorType{
						TensorType: &onnxpb.TypeProto_Tensor{
							ElemType: proto.Int32(elem),
							Shape:    &onnxpb.TensorShapeProto{Dim: shape},
						},
					},
				},
			}
		}
		i64Init := func(name string, vals ...int64) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(i64), Dims: []int64{int64(len(vals))}, Int64Data: vals}
		}
		f32Init := func(name string, vals ...float32) *onnxpb.TensorProto {
			return &onnxpb.TensorProto{Name: proto.String(name), DataType: proto.Int32(f32), Dims: []int64{int64(len(vals))}, FloatData: vals}
		}

		m2 := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("rank7_and_bool_int64_slice"),
				Input: []*onnxpb.ValueInfoProto{
					vi("r7", f32, 1, 4, 2, 1, 1, 1, 1),
					vi("m", f32, 1, 4, 4),
				},
				Output: []*onnxpb.ValueInfoProto{
					vi("r7_out", f32, 1, 2, 2, 1, 1, 1, 1),
					vi("b_out", boolT, 1, 2, 2),
					vi("i_out", i64, 1, 2, 2),
				},
				Initializer: []*onnxpb.TensorProto{
					f32Init("zero", 0.0),
					i64Init("r7_s", 1),
					i64Init("r7_e", 3),
					i64Init("r7_a", 1),
					i64Init("m_s", 1, 1),
					i64Init("m_e", 3, 3),
					i64Init("m_a", 1, 2),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Slice"), Input: []string{"r7", "r7_s", "r7_e", "r7_a"}, Output: []string{"r7_out"}},
					{OpType: proto.String("Greater"), Input: []string{"m", "zero"}, Output: []string{"mask"}},
					{OpType: proto.String("Slice"), Input: []string{"mask", "m_s", "m_e", "m_a"}, Output: []string{"b_out"}},
					{OpType: proto.String("Cast"), Input: []string{"mask"}, Output: []string{"mask_i64"}, Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: &intAttr, I: proto.Int64(int64(onnxpb.TensorProto_INT64))},
					}},
					{OpType: proto.String("Slice"), Input: []string{"mask_i64", "m_s", "m_e", "m_a"}, Output: []string{"i_out"}},
				},
			},
		}
		raw2, err := proto.Marshal(m2)
		if err != nil {
			t.Fatal(err)
		}
		r7In, _ := NewFloat32([]int64{1, 4, 2, 1, 1, 1, 1}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
		mIn, _ := NewFloat32([]int64{1, 4, 4}, []float32{-1, 2, -3, 4, 5, -6, 7, -8, -9, 10, -11, 12, 13, -14, 15, -16})
		in2 := map[string]*Tensor{"r7": r7In, "m": mIn}

		cm2, err := LoadBytes(ctx, raw2, Options{Execution: ExecutionOptions{Device: DeviceCPU}})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = cm2.Close() }()
		cs2, err := cm2.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = cs2.Close() }()
		cout2, err := cs2.Run(ctx, in2, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gm2, err := LoadBytes(ctx, raw2, Options{Execution: ExecutionOptions{Device: device}})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = gm2.Close() }()
		gs2, err := gm2.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = gs2.Close() }()
		gout2, err := gs2.Run(ctx, in2, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		st2, err := gs2.GPUStats()
		if err != nil || st2.ScopeSubmits != 1 || st2.HostFallbackOps != 0 {
			t.Fatalf("device=%v rank7/bool/int64 slice stats = (%+v, %v), want ScopeSubmits=1 HostFallbackOps=0", device, st2, err)
		}
		wF32, _ := cout2[0].Tensor.Float32Values()
		gF32, _ := gout2[0].Tensor.Float32Values()
		if !slices.Equal(wF32, gF32) {
			t.Fatalf("r7_out mismatch: got %v want %v", gF32, wF32)
		}
		wB, _ := cout2[1].Tensor.BoolValues()
		gB, _ := gout2[1].Tensor.BoolValues()
		if !slices.Equal(wB, gB) {
			t.Fatalf("b_out mismatch: got %v want %v", gB, wB)
		}
		wI, _ := cout2[2].Tensor.Int64Values()
		gI, _ := gout2[2].Tensor.Int64Values()
		if !slices.Equal(wI, gI) {
			t.Fatalf("i_out mismatch: got %v want %v", gI, wI)
		}
	})
}

func TestDETRZeroElemAndMultiAxisSliceSingleScopeMetal(t *testing.T) {
	verifyDETRZeroElemAndMultiAxisSliceSingleScope(t, DeviceMetal)
}
