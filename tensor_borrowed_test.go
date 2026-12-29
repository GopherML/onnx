package onnx

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func TestNewFloat32Borrowed(t *testing.T) {
	t.Run("basic and defensive copies", func(t *testing.T) {
		shape := []int64{2, 3}
		values := []float32{1, 2, 3, 4, 5, 6}
		tensorVal, err := NewFloat32Borrowed(shape, values)
		if err != nil {
			t.Fatalf("NewFloat32Borrowed: %v", err)
		}

		// Mutating caller shape after construction must not affect the tensor.
		shape[0] = 99

		if err := tensorVal.Validate(); err != nil {
			t.Fatalf("Validate: %v", err)
		}
		if got := tensorVal.DataType(); got != Float32 {
			t.Fatalf("DataType = %v, want %v", got, Float32)
		}
		if got := tensorVal.Shape(); !slices.Equal(got, []int64{2, 3}) {
			t.Fatalf("Shape = %v, want [2 3]", got)
		}
		if got := tensorVal.Rank(); got != 2 {
			t.Fatalf("Rank = %d, want 2", got)
		}
		if got := tensorVal.Len(); got != 6 {
			t.Fatalf("Len = %d, want 6", got)
		}
		if got := tensorVal.ByteSize(); got != 24 {
			t.Fatalf("ByteSize = %d, want 24", got)
		}

		// Mutating returned shape must not affect the tensor.
		returnedShape := tensorVal.Shape()
		returnedShape[1] = 42
		if got := tensorVal.Shape(); !slices.Equal(got, []int64{2, 3}) {
			t.Fatalf("Shape mutated via returned slice: %v", got)
		}

		// Float32Values must return a defensive copy.
		copied, err := tensorVal.Float32Values()
		if err != nil {
			t.Fatalf("Float32Values: %v", err)
		}
		if !slices.Equal(copied, values) {
			t.Fatalf("Float32Values = %v, want %v", copied, values)
		}
		copied[0] = -999
		if values[0] != 1 {
			t.Fatalf("mutating Float32Values result mutated caller slice: %v", values)
		}

		// Clone must produce an independent owned tensor.
		cloned, err := tensorVal.Clone()
		if err != nil {
			t.Fatalf("Clone: %v", err)
		}
		values[0] = 777
		clonedVals, err := cloned.Float32Values()
		if err != nil {
			t.Fatalf("cloned.Float32Values: %v", err)
		}
		if clonedVals[0] != 1 {
			t.Fatalf("mutating caller slice affected Clone: got %v, want 1", clonedVals[0])
		}

		// Wrong-type accessors must reject borrowed float32 tensor.
		if _, err := tensorVal.Int64Values(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Int64Values err = %v, want ErrInvalidArgument", err)
		}
		if _, err := tensorVal.BoolValues(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("BoolValues err = %v, want ErrInvalidArgument", err)
		}
		if _, err := tensorVal.Int32Values(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Int32Values err = %v, want ErrInvalidArgument", err)
		}
		if _, err := tensorVal.Float16Values(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Float16Values err = %v, want ErrInvalidArgument", err)
		}
		if _, err := tensorVal.Int8Values(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Int8Values err = %v, want ErrInvalidArgument", err)
		}
		if _, err := tensorVal.Uint8Values(); !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("Uint8Values err = %v, want ErrInvalidArgument", err)
		}
	})

	t.Run("scalar and empty", func(t *testing.T) {
		scalar, err := NewFloat32Borrowed(nil, []float32{3.5})
		if err != nil {
			t.Fatalf("scalar: %v", err)
		}
		if scalar.Rank() != 0 || scalar.Len() != 1 || scalar.ByteSize() != 4 {
			t.Fatalf("scalar metadata mismatch: rank=%d len=%d bytes=%d", scalar.Rank(), scalar.Len(), scalar.ByteSize())
		}

		empty, err := NewFloat32Borrowed([]int64{0, 3}, nil)
		if err != nil {
			t.Fatalf("empty: %v", err)
		}
		if empty.Rank() != 2 || empty.Len() != 0 || empty.ByteSize() != 0 {
			t.Fatalf("empty metadata mismatch: rank=%d len=%d bytes=%d", empty.Rank(), empty.Len(), empty.ByteSize())
		}
		if got := empty.Shape(); !slices.Equal(got, []int64{0, 3}) {
			t.Fatalf("empty Shape = %v, want [0 3]", got)
		}
	})

	t.Run("rank above inline shape capacity", func(t *testing.T) {
		shape := []int64{1, 1, 1, 1, 1, 1, 1, 1, 2, 3}
		values := []float32{1, 2, 3, 4, 5, 6}
		tensorVal, err := NewFloat32Borrowed(shape, values)
		if err != nil {
			t.Fatalf("high rank: %v", err)
		}
		shape[9] = 99
		if tensorVal.Rank() != 10 || tensorVal.Len() != 6 {
			t.Fatalf("high rank metadata mismatch: rank=%d len=%d", tensorVal.Rank(), tensorVal.Len())
		}
		if got := tensorVal.Shape(); !slices.Equal(got, []int64{1, 1, 1, 1, 1, 1, 1, 1, 2, 3}) {
			t.Fatalf("high rank Shape = %v", got)
		}
	})
}

func TestNewFloat32BorrowedErrors(t *testing.T) {
	tests := []struct {
		name   string
		shape  []int64
		values []float32
	}{
		{name: "negative dimension", shape: []int64{2, -1}, values: nil},
		{name: "too few values", shape: []int64{2, 3}, values: []float32{1, 2, 3}},
		{name: "too many values", shape: []int64{2, 2}, values: []float32{1, 2, 3, 4, 5}},
		{name: "nil values for non-empty shape", shape: []int64{1}, values: nil},
		{name: "non-empty values for empty shape", shape: []int64{0, 3}, values: []float32{1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := NewFloat32Borrowed(tt.shape, tt.values)
			if got != nil || !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("NewFloat32Borrowed(%v, len=%d) = (%v, %v), want (nil, ErrInvalidArgument)", tt.shape, len(tt.values), got, err)
			}
		})
	}

	var uninit borrowedFloat32
	bad := Tensor{float32s: &uninit}
	if err := bad.Validate(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("uninitialized borrowedFloat32 Validate = %v, want ErrInvalidArgument", err)
	}
	if bad.DataType() != Invalid || bad.Shape() != nil || bad.Rank() != 0 || bad.Len() != 0 || bad.ByteSize() != 0 {
		t.Fatal("uninitialized borrowedFloat32 returned valid metadata")
	}
}

func TestNewUint8Borrowed(t *testing.T) {
	shape := []int64{2, 2}
	values := []uint8{10, 20, 30, 40}
	tensorVal, err := NewUint8Borrowed(shape, values)
	if err != nil {
		t.Fatalf("NewUint8Borrowed: %v", err)
	}
	shape[0] = 99
	if got := tensorVal.Shape(); !slices.Equal(got, []int64{2, 2}) {
		t.Fatalf("Shape = %v, want [2 2]", got)
	}
	copied, err := tensorVal.Uint8Values()
	if err != nil {
		t.Fatalf("Uint8Values: %v", err)
	}
	copied[0] = 255
	if values[0] != 10 {
		t.Fatalf("mutating Uint8Values result mutated caller slice: %v", values)
	}
	if _, err := NewUint8Borrowed([]int64{2, 2}, []uint8{1}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("length mismatch err = %v, want ErrInvalidArgument", err)
	}
}

func TestNewFloat32BorrowedSessionRun(t *testing.T) {
	t.Run("direct output", func(t *testing.T) {
		model := loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{})
		session := modelSession(t, model)

		xVals := []float32{3.0, -4.0}
		xBorrowed, err := NewFloat32Borrowed([]int64{1, 2}, xVals)
		if err != nil {
			t.Fatalf("NewFloat32Borrowed: %v", err)
		}

		outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": xBorrowed}, RunOptions{Outputs: []string{"x"}})
		if err != nil {
			t.Fatalf("Session.Run with borrowed input: %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("got %d outputs, want 1", len(outputs))
		}
		assertFloats(t, outputs[0].Tensor, []int64{1, 2}, xVals)
	})

	t.Run("bind is zero-copy and reset clears borrowedF32", func(t *testing.T) {
		model := loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{})
		eval, err := newEvaluation(context.Background(), model.plan)
		if err != nil {
			t.Fatalf("newEvaluation: %v", err)
		}

		xVals := []float32{1.5, -2.5}
		xBorrowed, err := NewFloat32Borrowed([]int64{1, 2}, xVals)
		if err != nil {
			t.Fatalf("NewFloat32Borrowed: %v", err)
		}
		if err := eval.bind(map[string]*Tensor{"x": xBorrowed}); err != nil {
			t.Fatalf("bind: %v", err)
		}

		xIdx := model.plan.inputIndices["x"]
		if eval.storage.values[xIdx] != nil {
			t.Fatalf("bind materialized borrowed input into storage.values[%d]", xIdx)
		}
		if eval.storage.borrowedF32 == nil || eval.storage.borrowedF32[xIdx] != xBorrowed.float32s {
			t.Fatalf("bind did not store borrowedF32[%d]", xIdx)
		}

		var m metalEvaluation
		m.values = make([]*gpu.Tensor, len(model.plan.values))
		dt, shape := m.valueMeta(eval, xIdx)
		if dt != Float32 || !slices.Equal(shape, []int64{1, 2}) {
			t.Fatalf("valueMeta = (%v, %v), want (Float32, [1 2])", dt, shape)
		}

		keyBorrowed := encodeInputShapeKeyWithGPU(&eval.storage, nil, []int{xIdx})
		if _, err := eval.ensureHostTensor(xIdx); err != nil {
			t.Fatalf("ensureHostTensor: %v", err)
		}
		if eval.storage.values[xIdx] == nil || eval.storage.borrowedF32[xIdx] != nil {
			t.Fatal("ensureHostTensor did not lazily materialize and clear borrowedF32")
		}
		keyOwned := encodeInputShapeKeyWithGPU(&eval.storage, nil, []int{xIdx})
		if keyBorrowed != keyOwned {
			t.Fatalf("shape memo key mismatch: borrowed=%x owned=%x", keyBorrowed, keyOwned)
		}

		eval.storage.reset(model.plan.lifetimes, eval.budget)
		if eval.storage.borrowedF32[xIdx] != nil {
			t.Fatal("reset did not clear borrowedF32")
		}
	})

	t.Run("cpu op lazy materialization parity", func(t *testing.T) {
		bytes := buildBinaryOpTestModel(t, "Add", []int64{2, 4})
		model, err := LoadBytes(context.Background(), bytes, Options{})
		if err != nil {
			t.Fatalf("LoadBytes: %v", err)
		}
		defer func() { _ = model.Close() }()

		session := modelSession(t, model)
		aVals := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		bVals := []float32{10, 20, 30, 40, 50, 60, 70, 80}

		aOwned, err := NewFloat32([]int64{2, 4}, aVals)
		if err != nil {
			t.Fatal(err)
		}
		bOwned, err := NewFloat32([]int64{2, 4}, bVals)
		if err != nil {
			t.Fatal(err)
		}
		aBorrowed, err := NewFloat32Borrowed([]int64{2, 4}, aVals)
		if err != nil {
			t.Fatal(err)
		}
		bBorrowed, err := NewFloat32Borrowed([]int64{2, 4}, bVals)
		if err != nil {
			t.Fatal(err)
		}

		wantOut, err := session.Run(context.Background(), map[string]*Tensor{"a": aOwned, "b": bOwned}, RunOptions{})
		if err != nil {
			t.Fatalf("CPU owned run: %v", err)
		}
		gotOut, err := session.Run(context.Background(), map[string]*Tensor{"a": aBorrowed, "b": bBorrowed}, RunOptions{})
		if err != nil {
			t.Fatalf("CPU borrowed run: %v", err)
		}

		wantVals, err := wantOut[0].Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}
		assertFloats(t, gotOut[0].Tensor, []int64{2, 4}, wantVals)
	})
}

func TestNewFloat32BorrowedMetalSessionRun(t *testing.T) {
	requireMetal(t)

	shape := []int64{1024, 256}
	n := 1024 * 256
	aVals := make([]float32, n)
	bVals := make([]float32, n)
	for i := range n {
		aVals[i] = float32(i%17) - 8
		bVals[i] = float32(i%13) * 0.5
	}

	bytes := buildBinaryOpTestModel(t, "Add", shape)
	cpuModel, err := LoadBytes(context.Background(), bytes, Options{})
	if err != nil {
		t.Fatalf("LoadBytes CPU: %v", err)
	}
	defer func() { _ = cpuModel.Close() }()

	metalModel, err := LoadBytes(context.Background(), bytes, Options{
		Execution: ExecutionOptions{Device: DeviceMetal},
	})
	if err != nil {
		t.Fatalf("LoadBytes Metal: %v", err)
	}
	defer func() { _ = metalModel.Close() }()

	cpuSession := modelSession(t, cpuModel)
	metalSession := modelSession(t, metalModel)

	aOwned, err := NewFloat32(shape, aVals)
	if err != nil {
		t.Fatal(err)
	}
	bOwned, err := NewFloat32(shape, bVals)
	if err != nil {
		t.Fatal(err)
	}
	aBorrowed, err := NewFloat32Borrowed(shape, aVals)
	if err != nil {
		t.Fatal(err)
	}
	bBorrowed, err := NewFloat32Borrowed(shape, bVals)
	if err != nil {
		t.Fatal(err)
	}

	wantOut, err := cpuSession.Run(context.Background(), map[string]*Tensor{"a": aOwned, "b": bOwned}, RunOptions{})
	if err != nil {
		t.Fatalf("CPU run: %v", err)
	}
	wantVals, err := wantOut[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	gotOut, err := metalSession.Run(context.Background(), map[string]*Tensor{"a": aBorrowed, "b": bBorrowed}, RunOptions{})
	if err != nil {
		t.Fatalf("Metal borrowed run: %v", err)
	}
	stats, err := metalSession.GPUStats()
	if err != nil {
		t.Fatalf("GPUStats: %v", err)
	}
	if !stats.Active {
		t.Fatal("expected Metal session to be active")
	}
	if stats.HostUploads != 2 || stats.HostFallbackOps != 0 {
		t.Fatalf("unexpected GPU stats: %+v", stats)
	}
	assertFloats(t, gotOut[0].Tensor, shape, wantVals)

	// Verify Metal evaluation never materializes borrowed inputs into host storage.values.
	eval, err := newEvaluation(context.Background(), metalModel.plan)
	if err != nil {
		t.Fatalf("newEvaluation: %v", err)
	}
	m := newMetalEvaluation(context.Background(), metalModel.plan.metal, metalSession.metalCache, len(metalModel.plan.values))
	eval.metal = m
	out, err := eval.run(map[string]*Tensor{"a": aBorrowed, "b": bBorrowed}, RunOptions{})
	if err != nil {
		t.Fatalf("Metal eval.run borrowed: %v", err)
	}
	assertFloats(t, out[0].Tensor, shape, wantVals)
	for _, name := range []string{"a", "b"} {
		idx := metalModel.plan.inputIndices[name]
		if eval.storage.values[idx] != nil {
			t.Fatalf("Metal run unexpectedly materialized borrowed input %q into host storage.values[%d]", name, idx)
		}
	}
}

func buildBinaryOpTestModel(t *testing.T, op string, shape []int64) []byte {
	t.Helper()
	valueInfo := func(name string) *onnxpb.ValueInfoProto {
		dims := make([]*onnxpb.TensorShapeProto_Dimension, len(shape))
		for i, d := range shape {
			dims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			}
		}
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
						Shape:    &onnxpb.TensorShapeProto{Dim: dims},
					},
				},
			},
		}
	}
	model := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(7),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("borrowed_binary_op"),
			Input:  []*onnxpb.ValueInfoProto{valueInfo("a"), valueInfo("b")},
			Output: []*onnxpb.ValueInfoProto{valueInfo("y")},
			Node: []*onnxpb.NodeProto{{
				OpType: proto.String(op),
				Input:  []string{"a", "b"},
				Output: []string{"y"},
			}},
		},
	}
	raw, err := proto.Marshal(model)
	if err != nil {
		t.Fatalf("proto.Marshal: %v", err)
	}
	return raw
}

func BenchmarkNewFloat32(b *testing.B) {
	shape := []int64{10, 3, 384, 384}
	buf := make([]float32, 10*3*384*384)
	b.ResetTimer()
	b.ReportAllocs()
	for range b.N {
		t, err := NewFloat32(shape, buf)
		if err != nil {
			b.Fatal(err)
		}
		_ = t
	}
}

func BenchmarkNewFloat32Borrowed(b *testing.B) {
	shape := []int64{10, 3, 384, 384}
	buf := make([]float32, 10*3*384*384)
	b.ResetTimer()
	b.ReportAllocs()
	for range b.N {
		t, err := NewFloat32Borrowed(shape, buf)
		if err != nil {
			b.Fatal(err)
		}
		_ = t
	}
}

func TestBorrowedFloat32EvaluationAndStoragePaths(t *testing.T) {
	t.Run("publish borrowed input directly with zero-node graph", func(t *testing.T) {
		raw, err := proto.Marshal(&onnxpb.ModelProto{
			IrVersion:   proto.Int64(7),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("borrowed_passthrough"),
				Input: []*onnxpb.ValueInfoProto{{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
						}},
					}}},
				}},
				Output: []*onnxpb.ValueInfoProto{{
					Name: proto.String("x"),
					Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}},
						}},
					}}},
				}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		model, err := LoadBytes(context.Background(), raw, Options{})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = model.Close() }()

		xBorrowed, err := NewFloat32Borrowed([]int64{2, 2}, []float32{1, 2, 3, 4})
		if err != nil {
			t.Fatal(err)
		}
		eval, err := newEvaluation(context.Background(), model.plan)
		if err != nil {
			t.Fatal(err)
		}
		if err := eval.bind(map[string]*Tensor{"x": xBorrowed}); err != nil {
			t.Fatal(err)
		}
		outs, err := eval.publish([]int{model.plan.inputIndices["x"]})
		if err != nil {
			t.Fatalf("publish borrowed: %v", err)
		}
		assertFloats(t, outs[0].Tensor, []int64{2, 2}, []float32{1, 2, 3, 4})

		// Budget limit error path in publish.
		eval.budget.limits.MaxLiveBytes = 4
		if _, err := eval.publish([]int{model.plan.inputIndices["x"]}); err == nil {
			t.Fatal("expected publish reserve error")
		}
		eval.budget.limits.MaxLiveBytes = 1 << 20

		// Canceled context error path in publish.
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		eval.ctx = ctx
		if _, err := eval.publish([]int{model.plan.inputIndices["x"]}); !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	})

	t.Run("bind shape error, ensureHostTensor edges, nodeError, evalIf, runStorage retire", func(t *testing.T) {
		f32Info := graph.ValueInfo{
			DataType:   Float32,
			ShapeKnown: true,
			Dimensions: []graph.Dimension{
				{Kind: graph.FixedDimension, Value: 2},
				{Kind: graph.FixedDimension, Value: 2},
			},
		}
		boolInfo := graph.ValueInfo{DataType: Bool}
		plan := &executionPlan{
			values: []operators.Value{
				{Name: "x", Info: f32Info, Input: true, Producer: -1},     // 0
				{Name: "cond", Info: boolInfo, Input: true, Producer: -1}, // 1
				{Name: "out", Info: f32Info, Producer: 0},                 // 2
			},
			inputs:       []graph.ValueInfo{{Name: "x", DataType: Float32, ShapeKnown: true, Dimensions: f32Info.Dimensions}},
			inputIndices: map[string]int{"x": 0, "cond": 1},
			limits:       Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 1 << 20, MaxLiveBytes: 1 << 20},
			lifetimes: &valueLifetimes{
				owners:  []int{0, 1, 2},
				pinned:  []bool{false, false, false},
				members: [][]int{{0}, {1}, {2}},
				retire:  [][]int{{0}},
			},
		}
		eval, err := newEvaluation(context.Background(), plan)
		if err != nil {
			t.Fatal(err)
		}

		// bind invalid shape error.
		wrongShape, err := NewFloat32Borrowed([]int64{1, 4}, []float32{1, 2, 3, 4})
		if err != nil {
			t.Fatal(err)
		}
		if err := eval.bind(map[string]*Tensor{"x": wrongShape}); err == nil {
			t.Fatal("expected bind shape mismatch error")
		}

		// ensureHostTensor edge cases.
		if got, err := eval.ensureHostTensor(-1); got != nil || err != nil {
			t.Fatalf("ensureHostTensor(-1) = (%v, %v)", got, err)
		}
		if got, err := eval.ensureHostTensor(0); got != nil || err != nil {
			t.Fatalf("ensureHostTensor(empty) = (%v, %v)", got, err)
		}

		// Corrupted borrowedF32 triggers ensureHostTensor error in execute and publish.
		corrupt := &borrowedFloat32{values: []float32{1}, rankLen: 1, inlineShape: [8]int64{2}, initialized: true}
		eval.storage.setBorrowedF32(0, corrupt)
		if _, err := eval.ensureHostTensor(0); err == nil {
			t.Fatal("expected ensureHostTensor error for corrupted borrowedF32")
		}
		if err := eval.execute(0, operators.Step{Operator: "Relu", Inputs: []int{0}}); err == nil {
			t.Fatal("expected execute error for corrupted borrowedF32")
		}
		if _, err := eval.publish([]int{0}); err == nil {
			t.Fatal("expected publish error for corrupted borrowedF32")
		}

		// ensureHostTensor returns existing host tensor without re-materializing.
		existingHost := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
		eval.storage.values[2] = existingHost
		if got, err := eval.ensureHostTensor(2); err != nil || got != existingHost {
			t.Fatalf("ensureHostTensor(existing) = (%v, %v)", got, err)
		}
		eval.storage.values[2] = nil

		// nodeError records borrowedF32 shape.
		valid, err := NewFloat32Borrowed([]int64{2, 2}, []float32{1, 2, 3, 4})
		if err != nil {
			t.Fatal(err)
		}
		eval.storage.setBorrowedF32(0, valid.float32s)
		nodeErr := eval.nodeError(operators.Step{Index: 0, Operator: "Relu", Inputs: []int{0}}, errors.New("boom"))
		if nodeErr == nil || len(nodeErr.Shapes) != 1 || !slices.Equal(nodeErr.Shapes[0], []int64{2, 2}) {
			t.Fatalf("nodeError shapes = %+v, want [[2 2]]", nodeErr)
		}

		// evalIf captures borrowedF32 into subgraph.
		bt, err := newBoolTensor([]int64{1}, []bool{true})
		if err != nil {
			t.Fatal(err)
		}
		eval.storage.setExt(1, extValue{bools: bt})
		subPlan := &executionPlan{
			values:        []operators.Value{{Name: "cap_x", Info: f32Info, Input: false, Producer: -1}},
			outputs:       []graph.ValueInfo{{Name: "cap_x", DataType: Float32, ShapeKnown: true, Dimensions: f32Info.Dimensions}},
			outputIndices: []int{0},
			limits:        plan.limits,
			lifetimes:     &valueLifetimes{owners: []int{0}, pinned: []bool{false}, members: [][]int{{0}}},
		}
		plan.ifPlans = []*ifBranchPlan{{thenPlan: subPlan, elsePlan: subPlan}}
		if err := eval.evalIf(0, operators.Step{
			Index:        0,
			Operator:     "If",
			Inputs:       []int{1},
			Outputs:      []int{2},
			ThenCaptures: []operators.CaptureBinding{{ParentIndex: 0, SubgraphIndex: 0}},
		}); err == nil {
			t.Fatalf("expected evalIf error for unmaterialized borrowed output")
		}

		// runStorage.after releases unmaterialized borrowedF32 budget.
		eval.storage.setBorrowedF32(0, valid.float32s)
		if err := eval.storage.reserve(valid.float32s.byteSize(), 0); err != nil {
			t.Fatal(err)
		}
		beforeLive := eval.budget.live
		eval.storage.after(0)
		if eval.storage.borrowedF32[0] != nil {
			t.Fatal("expected retire to clear borrowedF32[0]")
		}
		if eval.budget.live != beforeLive-valid.float32s.byteSize() {
			t.Fatalf("budget.live = %d, want %d", eval.budget.live, beforeLive-valid.float32s.byteSize())
		}
	})
}
