package onnx

import (
	"context"
	"math"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func availableGPUDevice(t *testing.T) Device {
	t.Helper()
	if dev, err := gpu.OpenDefault(); err == nil {
		_ = dev.Close()
		return DeviceGPU
	}
	if dev, err := gpu.OpenVulkan(); err == nil {
		_ = dev.Close()
		return DeviceVulkan
	}
	t.Skip("no GPU backend available in this build or host")
	return DeviceCPU
}

func makeScopeTestFloat32Init(name string, dims []int64, vals []float32) *onnxpb.TensorProto {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
		Dims:      dims,
		FloatData: vals,
	}
}

func makeScopeTestInt64Init(name string, dims []int64, vals []int64) *onnxpb.TensorProto {
	return &onnxpb.TensorProto{
		Name:      proto.String(name),
		DataType:  proto.Int32(int32(onnxpb.TensorProto_INT64)),
		Dims:      dims,
		Int64Data: vals,
	}
}

func TestMetalScopeViewNilScopeFallbackAndPromoteNoop(t *testing.T) {
	var m metalEvaluation
	m.reset(context.Background(), nil, nil, 4)

	if out, err := m.promoteScopeView(nil); err != nil || out != nil {
		t.Fatalf("promoteScopeView(nil) = (%v, %v), want (nil, nil)", out, err)
	}

	if err := m.promoteScopeViews(); err != nil {
		t.Fatalf("promoteScopeViews() empty = %v", err)
	}

	dummy := &gpu.Tensor{}
	if out, err := m.promoteScopeView(dummy); err != nil || out != dummy {
		t.Fatalf("promoteScopeView(untracked) = (%p, %v), want (%p, nil)", out, err, dummy)
	}

	if _, err := m.scopeView(nil, []int64{1}); err == nil {
		t.Fatalf("scopeView(nil) with nil scope expected error")
	}

	if _, err := m.scopeValueView(nil, []int64{1}); err == nil {
		t.Fatalf("scopeValueView(nil) with nil scope expected error")
	}

	m.scopeOwnedViews = map[*gpu.Tensor]struct{}{dummy: {}}
	m.parent = &metalEvaluation{}
	if err := m.close(); err != nil {
		t.Fatalf("close() = %v", err)
	}
	if len(m.scopeOwnedViews) != 0 {
		t.Fatalf("close() left %d scopeOwnedViews", len(m.scopeOwnedViews))
	}
	if m.parent != nil {
		t.Fatalf("close() left non-nil parent")
	}
}

func TestGPUScopeViewPromoteAllHoldersAndNilScopeFallback(t *testing.T) {
	dev, err := gpu.OpenDefault()
	if err != nil {
		dev, err = gpu.OpenVulkan()
		if err != nil {
			t.Skip("no GPU backend available in this build or host")
		}
	}
	defer func() { _ = dev.Close() }()

	root, err := dev.NewFloat32([]int64{4})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	if err = root.Upload([]float32{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}

	// Nil-scope fallback paths on a valid tensor.
	var m metalEvaluation
	m.reset(context.Background(), nil, nil, 2)
	vNil1, err := m.scopeView(root, []int64{2, 2})
	if err != nil {
		t.Fatalf("scopeView nil scope = %v", err)
	}
	vNil2, err := m.scopeValueView(root, []int64{2, 2})
	if err != nil {
		t.Fatalf("scopeValueView nil scope = %v", err)
	}
	if len(m.views) != 2 || vNil1 == nil || vNil2 == nil {
		t.Fatalf("nil-scope views len = %d, want 2", len(m.views))
	}
	if err = m.close(); err != nil {
		t.Fatalf("close nil-scope = %v", err)
	}

	// Live-scope promotion across values, fusedLNOut, fusedSDPAHeld,
	// fusedGatherDQOut, deferredTransposes, and parent chain.
	scope, err := dev.NewScope()
	if err != nil {
		t.Fatal(err)
	}

	var parent metalEvaluation
	parent.reset(context.Background(), nil, nil, 2)
	var child metalEvaluation
	child.reset(context.Background(), nil, nil, 2)
	child.scope = scope
	child.parent = &parent

	mkView := func() *gpu.Tensor {
		v, vErr := child.scopeValueView(root, []int64{2, 2})
		if vErr != nil {
			t.Fatalf("scopeValueView = %v", vErr)
		}
		return v
	}

	parent.values[0] = mkView()
	child.values[0] = mkView()
	child.fusedLNOut = map[int]fusedLNResult{0: {tensor: mkView()}}
	child.fusedSDPAHeld = map[int]*fusedSDPAHeld{
		0: nil,
		1: {q: mkView(), k: mkView(), mask: mkView()},
	}
	child.fusedGatherDQOut = map[int]fusedGatherDQResult{0: {tensor: mkView()}}
	child.deferredTransposes = map[int]deferredTranspose{0: {srcTensor: mkView()}}

	if err = child.promoteScopeViews(); err != nil {
		t.Fatalf("promoteScopeViews = %v", err)
	}
	if err = scope.Close(); err != nil {
		t.Fatalf("scope.Close = %v", err)
	}
	child.scope = nil

	// Every promoted view must still be open and readable after scope.Close().
	var buf [4]float32
	for name, tv := range map[string]*gpu.Tensor{
		"parent.values[0]":   parent.values[0],
		"child.values[0]":    child.values[0],
		"fusedLNOut":         child.fusedLNOut[0].tensor,
		"fusedSDPAHeld.q":    child.fusedSDPAHeld[1].q,
		"fusedSDPAHeld.k":    child.fusedSDPAHeld[1].k,
		"fusedSDPAHeld.mask": child.fusedSDPAHeld[1].mask,
		"fusedGatherDQOut":   child.fusedGatherDQOut[0].tensor,
		"deferredTransposes": child.deferredTransposes[0].srcTensor,
	} {
		if dlErr := tv.DownloadInto(buf[:]); dlErr != nil {
			t.Fatalf("promoted %s DownloadInto after scope.Close = %v", name, dlErr)
		}
	}

	// Clean up tracked standalone views.
	child.fusedLNOut = nil
	child.fusedSDPAHeld = nil
	child.fusedGatherDQOut = nil
	if err = child.close(); err != nil {
		t.Fatalf("child.close = %v", err)
	}
	if err = parent.close(); err != nil {
		t.Fatalf("parent.close = %v", err)
	}
}

func TestGPUScopeViewMidGraphFlushPromotion(t *testing.T) {
	dev := availableGPUDevice(t)

	// y1 = Reshape(Add(x, bias), [3, 4]) is a scope-owned view that stays live
	// across a CPU fallback op (Ceil forces a mid-graph m.flush() / Scope.Close()),
	// then is consumed by Add(y1, ceiled) in a second scope, and finally reshaped
	// to [4, 3] as the graph output. This exercises promoteScopeViews() for both
	// mid-graph flush survival and end-of-run output download.
	bias := make([]float32, 12)
	for i := range bias {
		bias[i] = float32(i+1) * 0.25
	}

	modelProto := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-scope-view-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(17)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("scope_view_mid_flush"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{2, 6}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("out", []int64{4, 3}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeScopeTestFloat32Init("bias", []int64{2, 6}, bias),
				makeScopeTestInt64Init("shape_3x4", []int64{2}, []int64{3, 4}),
				makeScopeTestInt64Init("shape_4x3", []int64{2}, []int64{4, 3}),
			},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("Add"),
					Input:  []string{"x", "bias"},
					Output: []string{"sum1"},
				},
				{
					OpType: proto.String("Reshape"),
					Input:  []string{"sum1", "shape_3x4"},
					Output: []string{"r1"},
				},
				{
					OpType: proto.String("Floor"),
					Input:  []string{"r1"},
					Output: []string{"ceiled"},
				},
				{
					OpType: proto.String("Add"),
					Input:  []string{"r1", "ceiled"},
					Output: []string{"sum2"},
				},
				{
					OpType: proto.String("Reshape"),
					Input:  []string{"sum2", "shape_4x3"},
					Output: []string{"out"},
				},
			},
		},
	}

	data, err := proto.Marshal(modelProto)
	if err != nil {
		t.Fatal(err)
	}

	cpuModel, err := LoadBytes(context.Background(), data, Options{})
	if err != nil {
		t.Fatal(err)
	}
	gpuModel, err := LoadBytes(context.Background(), data, Options{Execution: ExecutionOptions{Device: dev}})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gpuModel.Close() }()

	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gpuSess.Close() }()

	xVals := make([]float32, 12)
	for i := range xVals {
		xVals[i] = float32(i)*0.3 - 1.5
	}
	xTensor, err := NewFloat32([]int64{2, 6}, xVals)
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": xTensor}

	cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	wantVals, err := cpuOut[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	for iter := range 3 {
		gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if runErr != nil {
			t.Fatalf("iter %d gpuSess.Run() = %v", iter, runErr)
		}
		gotVals, valErr := gpuOut[0].Tensor.Float32Values()
		if valErr != nil {
			t.Fatal(valErr)
		}
		if len(gotVals) != len(wantVals) {
			t.Fatalf("iter %d len = %d, want %d", iter, len(gotVals), len(wantVals))
		}
		for i := range wantVals {
			if math.Abs(float64(gotVals[i]-wantVals[i])) > 1e-4 {
				t.Fatalf("iter %d out[%d] = %g, want %g", iter, i, gotVals[i], wantVals[i])
			}
		}
		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil {
			t.Fatal(statsErr)
		}
		if !stats.Active || stats.ScopeSubmits < 2 || stats.HostFallbackOps < 1 {
			t.Fatalf("iter %d unexpected stats: %+v", iter, stats)
		}
	}
}

func TestGPUScopeViewSingleScopeReshapeSliceSplit(t *testing.T) {
	dev := availableGPUDevice(t)

	// Single-scope view-heavy graph exercising Reshape, Unsqueeze, Squeeze,
	// Flatten, Split, and Slice in one scope across multiple runs.
	modelProto := &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-scope-view-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(17)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("scope_view_single_scope"),
			Input: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("x", []int64{2, 4, 4}),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeFixedFloatValueInfo("out", []int64{2, 2, 2}),
			},
			Initializer: []*onnxpb.TensorProto{
				makeScopeTestInt64Init("axes_0", []int64{1}, []int64{0}),
				makeScopeTestInt64Init("shape_2_4_4", []int64{3}, []int64{2, 4, 4}),
				makeScopeTestInt64Init("splits_2", []int64{2}, []int64{2, 2}),
				makeScopeTestInt64Init("starts", []int64{1}, []int64{0}),
				makeScopeTestInt64Init("ends", []int64{1}, []int64{2}),
				makeScopeTestInt64Init("slice_axes", []int64{1}, []int64{2}),
			},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("Relu"),
					Input:  []string{"x"},
					Output: []string{"r0"},
				},
				{
					OpType: proto.String("Unsqueeze"),
					Input:  []string{"r0", "axes_0"},
					Output: []string{"u0"},
				},
				{
					OpType: proto.String("Squeeze"),
					Input:  []string{"u0", "axes_0"},
					Output: []string{"s0"},
				},
				{
					OpType: proto.String("Flatten"),
					Input:  []string{"s0"},
					Output: []string{"f0"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					OpType: proto.String("Reshape"),
					Input:  []string{"f0", "shape_2_4_4"},
					Output: []string{"rs0"},
				},
				{
					OpType: proto.String("Split"),
					Input:  []string{"rs0", "splits_2"},
					Output: []string{"sp0", "sp1"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{
					OpType: proto.String("Add"),
					Input:  []string{"sp0", "sp1"},
					Output: []string{"added"},
				},
				{
					OpType: proto.String("Slice"),
					Input:  []string{"added", "starts", "ends", "slice_axes"},
					Output: []string{"out"},
				},
			},
		},
	}

	data, err := proto.Marshal(modelProto)
	if err != nil {
		t.Fatal(err)
	}

	cpuModel, err := LoadBytes(context.Background(), data, Options{})
	if err != nil {
		t.Fatal(err)
	}
	gpuModel, err := LoadBytes(context.Background(), data, Options{Execution: ExecutionOptions{Device: dev}})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gpuModel.Close() }()

	cpuSess, err := cpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	gpuSess, err := gpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = gpuSess.Close() }()

	xVals := make([]float32, 32)
	for i := range xVals {
		xVals[i] = float32(i)*0.5 - 4.0
	}
	xTensor, err := NewFloat32([]int64{2, 4, 4}, xVals)
	if err != nil {
		t.Fatal(err)
	}
	inputs := map[string]*Tensor{"x": xTensor}

	cpuOut, err := cpuSess.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}
	wantVals, err := cpuOut[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	for iter := range 4 {
		gpuOut, runErr := gpuSess.Run(context.Background(), inputs, RunOptions{})
		if runErr != nil {
			t.Fatalf("iter %d gpuSess.Run() = %v", iter, runErr)
		}
		gotVals, valErr := gpuOut[0].Tensor.Float32Values()
		if valErr != nil {
			t.Fatal(valErr)
		}
		for i := range wantVals {
			if math.Abs(float64(gotVals[i]-wantVals[i])) > 1e-4 {
				t.Fatalf("iter %d out[%d] = %g, want %g", iter, i, gotVals[i], wantVals[i])
			}
		}
		stats, statsErr := gpuSess.GPUStats()
		if statsErr != nil {
			t.Fatal(statsErr)
		}
		if !stats.Active || stats.ScopeSubmits != 1 || stats.HostFallbackOps != 0 {
			t.Fatalf("iter %d unexpected stats: %+v", iter, stats)
		}
	}
}
