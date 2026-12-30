package onnx

import (
	"context"
	"errors"
	"math"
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
