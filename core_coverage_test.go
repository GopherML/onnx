package onnx

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
)

func TestWeightPrecisionGPUDType(t *testing.T) {
	type testcase struct {
		name      string
		precision WeightPrecision
		want      gpu.DType
	}

	tests := []testcase{
		{name: "float32", precision: WeightFloat32, want: gpu.Float32},
		{name: "float16", precision: WeightFloat16, want: gpu.Float16},
		{name: "bfloat16", precision: WeightBFloat16, want: gpu.BFloat16},
		{name: "invalid_defaults_float32", precision: WeightPrecision(99), want: gpu.Float32},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.precision.gpuDType(); got != tt.want {
				t.Fatalf("gpuDType() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestExecutionOptionsActivationOnCPU(t *testing.T) {
	opts := ExecutionOptions{
		Device:              DeviceCPU,
		ActivationPrecision: ActivationFloat16,
	}

	if _, err := opts.normalized(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("normalized() = %v, want ErrInvalidArgument", err)
	}
}

func TestFloat16TinyUnderflow(t *testing.T) {
	if got := float32ToFloat16(1e-10); got != 0 {
		t.Fatalf("positive underflow = %#x, want 0", got)
	}

	if got := float32ToFloat16(-1e-10); got != 0x8000 {
		t.Fatalf("negative underflow = %#x, want 0x8000", got)
	}
}

func TestValueLifetimesExtendBounds(t *testing.T) {
	var nilLifetimes *valueLifetimes
	nilLifetimes.extendLifetime(0, 1)

	lt := &valueLifetimes{
		owners:  []int{0},
		pinned:  []bool{false},
		retire:  [][]int{{0}, nil},
		members: [][]int{{0}},
	}

	lt.extendLifetime(-1, 1)
	lt.extendLifetime(5, 1)
	lt.extendLifetime(0, -1)
	lt.extendLifetime(0, 5)
	lt.extendLifetime(0, 1)

	if len(lt.retire[0]) != 0 || !slices.Equal(lt.retire[1], []int{0}) {
		t.Fatalf("retire = %v", lt.retire)
	}
}

func TestDestinationStorageKeepGuards(t *testing.T) {
	val, err := tensor.FromFloat32([]int64{2}, []float32{1, 2})
	if err != nil {
		t.Fatal(err)
	}

	defaultLimits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	budgetLimits := defaultLimits
	budgetLimits.MaxLiveBytes = 100
	storage := newDestinationStorage(4, 4, 1)
	budget := &runBudget{limits: budgetLimits}
	storage.keep(0, val, budget)
	if storage.get(0, Float32, []int64{2}) != nil {
		t.Fatal("kept tensor exceeding destination limit")
	}

	budgetLimits.MaxLiveBytes = 4
	storage = newDestinationStorage(100, 4, 1)
	budget = &runBudget{limits: budgetLimits}
	storage.keep(0, val, budget)
	if storage.get(0, Float32, []int64{2}) != nil {
		t.Fatal("kept tensor when budget reservation failed")
	}

	budgetLimits.MaxLiveBytes = 100
	storage = newDestinationStorage(100, 4, 1)
	budget = &runBudget{limits: budgetLimits}
	storage.keep(0, val, budget)
	if storage.get(0, Float32, []int64{2}) != val {
		t.Fatal("expected kept tensor")
	}

	// Second keep on same slot is a no-op.
	storage.keep(0, val, budget)
}

func TestDirectoryResolverNonRegularAndClose(t *testing.T) {
	dir := t.TempDir()
	sub := filepath.Join(dir, "subdir")
	if err := os.Mkdir(sub, 0o755); err != nil {
		t.Fatal(err)
	}

	resolver, err := NewDirectoryResolver(dir)
	if err != nil {
		t.Fatal(err)
	}

	defer func() {
		if closeErr := resolver.Close(); closeErr != nil {
			t.Errorf("close resolver: %v", closeErr)
		}
	}()

	if _, err = resolver.Resolve(context.Background(), "subdir", 0, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("resolve directory = %v, want ErrInvalidArgument", err)
	}
}

func TestExtValueZeroAndCorruptedTensors(t *testing.T) {
	var zero extValue
	if !zero.isZero() {
		t.Fatal("expected zero extValue")
	}

	if zero.dataType() != Invalid || zero.shape() != nil || zero.shapeCopy() != nil || zero.byteSize() != 0 {
		t.Fatal("zero extValue returned non-zero metadata")
	}

	if _, err := zero.cloneTensor(); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("zero.cloneTensor() = %v, want ErrInvalidModel", err)
	}

	if zero.toConstant("empty") != nil {
		t.Fatal("zero.toConstant() != nil")
	}

	if dt, shape, bytes := valueSlotMeta(nil, zero); dt != Invalid || shape != nil || bytes != 0 {
		t.Fatalf("valueSlotMeta(nil, zero) = (%v, %v, %d)", dt, shape, bytes)
	}

	if !extAt(nil, -1).isZero() || !extAt(nil, 2).isZero() {
		t.Fatal("extAt out-of-bounds should return zero")
	}

	// Test toConstant for Bool, Int32, Float16.
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}
	if c := boolExt.toConstant("b"); c == nil || c.DataType() != Bool {
		t.Fatalf("boolExt.toConstant() = %v", c)
	}

	int32Ext := extValue{int32s: newOwnedScalarTensor(Int32, []int64{2}, []int32{1, 2})}
	if c := int32Ext.toConstant("i32"); c == nil || c.DataType() != Int32 {
		t.Fatalf("int32Ext.toConstant() = %v", c)
	}

	f16Ext := extValue{float16s: newOwnedScalarTensor(Float16, []int64{2}, []uint16{0x3c00, 0x4000})}
	if c := f16Ext.toConstant("f16"); c == nil || c.DataType() != Float16 {
		t.Fatalf("f16Ext.toConstant() = %v", c)
	}

	if !slices.Equal(f16Ext.shapeCopy(), []int64{2}) {
		t.Fatalf("f16Ext.shapeCopy() = %v", f16Ext.shapeCopy())
	}

	// Corrupted boolTensor and scalarTensor metadata & clone guards.
	badBool := &boolTensor{shape: []int64{2}, values: []bool{true}, identity: new(byte)}
	if badBool.validate() == nil {
		t.Fatal("expected length mismatch error on badBool")
	}

	if _, err := badBool.clone(); err == nil {
		t.Fatal("expected clone error on badBool")
	}

	badShapeBool := &boolTensor{shape: []int64{-1}, values: []bool{}, identity: new(byte)}
	if badShapeBool.validate() == nil {
		t.Fatal("expected invalid shape error on badShapeBool")
	}

	badScalar := &scalarTensor[int32]{dataType: Int32, shape: []int64{2}, values: []int32{1}, identity: new(byte)}
	if badScalar.validate() == nil {
		t.Fatal("expected length mismatch error on badScalar")
	}

	if _, err := badScalar.clone(); err == nil {
		t.Fatal("expected clone error on badScalar")
	}

	badShapeScalar := &scalarTensor[uint16]{dataType: Float16, shape: []int64{-1}, values: []uint16{}, identity: new(byte)}
	if badShapeScalar.validate() == nil {
		t.Fatal("expected invalid shape error on badShapeScalar")
	}

	// Corrupted Tensor wrapper accessors.
	corruptBoolTensor := &Tensor{bools: badBool}
	if corruptBoolTensor.DataType() != Invalid || corruptBoolTensor.Shape() != nil || corruptBoolTensor.Rank() != 0 || corruptBoolTensor.Len() != 0 || corruptBoolTensor.ByteSize() != 0 {
		t.Fatal("corrupt bool Tensor returned valid metadata")
	}

	corruptInt32Tensor := &Tensor{int32s: badScalar}
	if corruptInt32Tensor.DataType() != Invalid || corruptInt32Tensor.Shape() != nil || corruptInt32Tensor.Rank() != 0 || corruptInt32Tensor.Len() != 0 || corruptInt32Tensor.ByteSize() != 0 {
		t.Fatal("corrupt int32 Tensor returned valid metadata")
	}

	corruptF16Tensor := &Tensor{float16s: badShapeScalar}
	if corruptF16Tensor.DataType() != Invalid || corruptF16Tensor.Shape() != nil || corruptF16Tensor.Rank() != 0 || corruptF16Tensor.Len() != 0 || corruptF16Tensor.ByteSize() != 0 {
		t.Fatal("corrupt float16 Tensor returned valid metadata")
	}

	// Clone with corrupted extended storage and Float16Values wrong dtype.
	badBoolOwned := &Tensor{bools: &boolTensor{shape: []int64{1}, values: []bool{true}, identity: new(byte)}}
	if _, err := badBoolOwned.Float16Values(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("badBoolOwned.Float16Values() = %v, want ErrInvalidArgument", err)
	}

	badBoolOwned.bools.values = []bool{true, false}
	if _, err := badBoolOwned.Clone(); err == nil {
		t.Fatal("expected Clone error on mismatched bool tensor")
	}

	// Force scalar clone errors via bad length after Validate? Validate catches it first,
	// so verify extValue.cloneTensor wraps errors cleanly.
	if _, err := (extValue{bools: badBool}).cloneTensor(); err == nil {
		t.Fatal("expected cloneTensor error for bad bools")
	}

	if _, err := (extValue{int32s: badScalar}).cloneTensor(); err == nil {
		t.Fatal("expected cloneTensor error for bad int32s")
	}

	if _, err := (extValue{float16s: badShapeScalar}).cloneTensor(); err == nil {
		t.Fatal("expected cloneTensor error for bad float16s")
	}
}

func TestModelAndSessionInternalGuards(t *testing.T) {
	// Model with nil plan closes cleanly.
	m := &Model{initialized: true}
	if err := m.Close(); err != nil {
		t.Fatalf("Model.Close() with nil plan = %v", err)
	}

	// newModel copies metal stats if present.
	plan := &executionPlan{
		metal: &metalPlan{
			stats: GPUStats{
				Active:        true,
				WeightTensors: 3,
			},
		},
	}
	metalModel := newModel(plan)
	if !metalModel.GPUStats().Active || metalModel.GPUStats().WeightTensors != 3 {
		t.Fatalf("metalModel.GPUStats() = %+v", metalModel.GPUStats())
	}

	// Session.GPUStats returns ErrBusy when mutex is held.
	sess := &Session{initialized: true}
	sess.mu.Lock()
	if _, err := sess.GPUStats(); !errors.Is(err, ErrBusy) {
		sess.mu.Unlock()
		t.Fatalf("GPUStats while locked = %v, want ErrBusy", err)
	}
	sess.mu.Unlock()

	// Session with non-nil metalCache closes cleanly.
	sessWithCache := &Session{
		initialized: true,
		metalCache:  newMetalCache(nil),
	}
	if stats, err := sessWithCache.GPUStats(); err != nil || stats.ActivationBuffers != 0 {
		t.Fatalf("GPUStats with empty cache = (%+v, %v)", stats, err)
	}
	if err := sessWithCache.Close(); err != nil {
		t.Fatalf("Close with empty metalCache = %v", err)
	}
}
