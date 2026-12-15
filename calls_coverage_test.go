package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
)

func mustTensorF32(t *testing.T, shape []int64, vals []float32) (out *tensor.Tensor) {
	t.Helper()
	var err error
	if out, err = tensor.FromFloat32(shape, vals); err != nil {
		t.Fatal(err)
	}

	return out
}

func mustTensorI64(t *testing.T, shape []int64, vals []int64) (out *tensor.Tensor) {
	t.Helper()
	var err error
	if out, err = tensor.FromInt64(shape, vals); err != nil {
		t.Fatal(err)
	}

	return out
}

func defaultTestLimits(t *testing.T) (out Limits) {
	t.Helper()
	var err error
	if out, err = (Limits{}).normalized(); err != nil {
		t.Fatal(err)
	}

	return out
}

func TestCNNCallValidationAndErrors(t *testing.T) {
	f32 := mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})
	wF32 := mustTensorF32(t, []int64{1, 1, 1, 1}, []float32{1})
	i64 := mustTensorI64(t, []int64{1, 1, 2, 2}, []int64{1, 2, 3, 4})
	convStep := operators.Step{
		Operator: "Conv",
		CNN: operators.CNNConfig{
			Conv: tensor.Conv2DConfig{
				Strides:   [2]int64{1, 1},
				Dilations: [2]int64{1, 1},
				Groups:    1,
			},
		},
	}

	limits := defaultTestLimits(t)
	if _, err := newCNNCall(convStep, []*tensor.Tensor{i64, wF32}, limits); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("non-float32 CNN input = %v, want ErrInvalidModel", err)
	}

	// nil optional slot (bias = nil) should succeed.
	call, err := newCNNCall(convStep, []*tensor.Tensor{f32, wF32, nil}, limits)
	if err != nil {
		t.Fatalf("newCNNCall with nil optional bias = %v", err)
	}

	// run with nil destination allocates output.
	out, err := call.run(context.Background(), nil)
	if err != nil {
		t.Fatalf("call.run(nil) = %v", err)
	}

	if !slices.Equal(out.Shape(), []int64{1, 1, 2, 2}) {
		t.Fatalf("out shape = %v, want [1 1 2 2]", out.Shape())
	}

	// Kernel error when destination shape mismatches.
	wrongDst := mustTensorF32(t, []int64{1, 1, 1, 1}, []float32{0})
	if _, err = call.run(context.Background(), wrongDst); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("kernel error = %v, want ErrInvalidModel", err)
	}

	// Prepared CNN call fails cleanly when limits reject shape.
	lowRank := limits
	lowRank.MaxRank = 2
	if got := newPreparedCNNCall(convStep, [][]int64{{1, 1, 2, 2}, {1, 1, 1, 1}}, lowRank); got != nil {
		t.Fatal("expected nil preparedCNNCall on rank limit")
	}

	if err = call.plan([][]int64{{1, 1, 2, 2}, {1, 1, 1, 1}}, lowRank); !errors.Is(err, ErrLimit) {
		t.Fatalf("plan rank limit = %v, want ErrLimit", err)
	}

	lowDim := limits
	lowDim.MaxDimension = 1
	if err = call.plan([][]int64{{1, 1, 2, 2}, {1, 1, 1, 1}}, lowDim); !errors.Is(err, ErrLimit) {
		t.Fatalf("plan dim limit = %v, want ErrLimit", err)
	}
}

func TestNormalizationCallValidationAndCancellation(t *testing.T) {
	f32 := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	scale := mustTensorF32(t, []int64{2}, []float32{1, 1})
	badScale := mustTensorF32(t, []int64{3}, []float32{1, 1, 1})
	i64 := mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})
	limits := defaultTestLimits(t)
	step := operators.Step{Operator: "LayerNormalization", Axis: -1, Epsilon: 1e-5}

	type testcase struct {
		name    string
		step    operators.Step
		inputs  []*tensor.Tensor
		limits  Limits
		wantErr error
	}

	tests := []testcase{
		{
			name:    "non_float32",
			step:    step,
			inputs:  []*tensor.Tensor{i64, scale},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "invalid_axis",
			step:    operators.Step{Operator: "LayerNormalization", Axis: 5},
			inputs:  []*tensor.Tensor{f32, scale},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "broadcast_mismatch",
			step:    step,
			inputs:  []*tensor.Tensor{f32, badScale},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "max_tensor_bytes_under_4",
			step:    step,
			inputs:  []*tensor.Tensor{f32, scale},
			limits:  Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 2, MaxWorkspaceBytes: 1 << 20},
			wantErr: ErrLimit,
		},
		{
			name:    "data_bytes_over_limit",
			step:    step,
			inputs:  []*tensor.Tensor{f32, scale},
			limits:  Limits{MaxRank: 8, MaxDimension: 1024, MaxTensorBytes: 8, MaxWorkspaceBytes: 1 << 20},
			wantErr: ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := newNormalizationCall(tt.step, tt.inputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newNormalizationCall() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	call, err := newNormalizationCall(step, []*tensor.Tensor{f32, scale}, limits)
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err = call.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("run(cancelled) = %v, want context.Canceled", err)
	}
}

func TestPreparedCallGuards(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	values := []operators.Value{
		{Name: "x", Info: graph.ValueInfo{DataType: Float32, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
		{Name: "y"},
	}

	step := operators.Step{Operator: "Relu", Inputs: []int{0}, Outputs: []int{1}}
	if got := newPreparedCall(cancelled, step, values, nil, defaultTestLimits(t)); got != nil {
		t.Fatal("expected nil preparedCall on cancelled ctx")
	}

	if got := newPreparedCall(context.Background(), operators.Step{Operator: "UnsupportedOp", Inputs: []int{0}, Outputs: []int{1}}, values, nil, defaultTestLimits(t)); got != nil {
		t.Fatal("expected nil preparedCall on unsupported operator")
	}

	extValues := []operators.Value{
		{Name: "x", Info: graph.ValueInfo{DataType: Bool, ShapeKnown: true, Dimensions: []graph.Dimension{{Kind: graph.FixedDimension, Value: 2}}}},
	}
	if got := newPreparedCall(context.Background(), step, extValues, nil, defaultTestLimits(t)); got != nil {
		t.Fatal("expected nil preparedCall on ext dtype")
	}

	badCNN := operators.Step{Operator: "Conv", Inputs: []int{0, 0}, Outputs: []int{1}}
	if got := newPreparedCall(context.Background(), badCNN, values, nil, defaultTestLimits(t)); got != nil {
		t.Fatal("expected nil preparedCall when CNN planning fails")
	}

	if _, err := preparedCallConstants(cancelled, values, []operators.Step{step}); !errors.Is(err, context.Canceled) {
		t.Fatalf("preparedCallConstants(cancelled) = %v, want context.Canceled", err)
	}

	// Retained shape preparedCall checks cancellation.
	retainedTensor := mustTensorF32(t, []int64{2}, []float32{1, 2})
	pc := &preparedCall{
		shape: &shapeCall{
			dataType: Float32,
			shape:    []int64{2},
			bytes:    8,
		},
		retained: retainedTensor,
	}
	budgetLimits := defaultTestLimits(t)
	budgetLimits.MaxLiveBytes = 1024
	budgetLimits.MaxWorkspaceBytes = 1024
	eval := &evaluation{
		ctx: cancelled,
		budget: &runBudget{
			limits: budgetLimits,
		},
	}
	eval.storage.budget = eval.budget
	eval.storage.destinations = &destinationStorage{}
	if _, err := pc.run(eval, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("retained preparedCall on cancelled ctx = %v, want context.Canceled", err)
	}

	// Destination budget error path.
	budgetLimits.MaxLiveBytes = 4
	evalLive := &evaluation{
		ctx: context.Background(),
		budget: &runBudget{
			limits: budgetLimits,
		},
	}
	evalLive.storage.budget = evalLive.budget
	evalLive.storage.destinations = &destinationStorage{}
	if _, err := pc.run(evalLive, nil); !errors.Is(err, ErrLimit) {
		t.Fatalf("retained preparedCall destination limit = %v, want ErrLimit", err)
	}
}

func TestEqualCallValidationAndBroadcast(t *testing.T) {
	f32 := mustTensorF32(t, []int64{2}, []float32{1, 2})
	i64 := mustTensorI64(t, []int64{2}, []int64{1, 2})
	f32Scalar := mustTensorF32(t, []int64{1}, []float32{1})
	f32Matrix := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 1, 2})
	bBad := mustTensorF32(t, []int64{3}, []float32{1, 2, 3})
	limits := defaultTestLimits(t)

	type testcase struct {
		name      string
		inputs    []*tensor.Tensor
		extInputs []extValue
		limits    Limits
		wantErr   error
	}

	tests := []testcase{
		{name: "wrong_arity", inputs: []*tensor.Tensor{f32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "missing_input", inputs: []*tensor.Tensor{f32, nil}, limits: limits, wantErr: ErrInvalidModel},
		{name: "dtype_mismatch", inputs: []*tensor.Tensor{f32, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "broadcast_mismatch", inputs: []*tensor.Tensor{f32, bBad}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:    "rank_limit",
			inputs:  []*tensor.Tensor{f32Matrix, f32Matrix},
			limits:  Limits{MaxRank: 1, MaxDimension: 100, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "dim_limit",
			inputs:  []*tensor.Tensor{f32, f32},
			limits:  Limits{MaxRank: 4, MaxDimension: 1, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "bytes_limit",
			inputs:  []*tensor.Tensor{f32, f32},
			limits:  Limits{MaxRank: 4, MaxDimension: 100, MaxTensorBytes: 1, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := newEqualCall(operators.Step{Operator: "Equal"}, tt.inputs, tt.extInputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newEqualCall() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// Left len==1 broadcast and cancelled ctx.
	call, err := newEqualCall(operators.Step{Operator: "Equal"}, []*tensor.Tensor{f32Scalar, f32Matrix}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	out, err := call.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(out.boolValues(), []bool{true, false, true, false}) {
		t.Fatalf("left scalar broadcast = %v", out.boolValues())
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err = call.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("run(cancelled) = %v, want context.Canceled", err)
	}

	if _, err = broadcastBoolBinary(cancelled, []float32{1}, []float32{1, 2}, []int64{1}, []int64{2}, []int64{2}, 2, func(a, b float32) bool { return a == b }); !errors.Is(err, context.Canceled) {
		t.Fatalf("broadcastBoolBinary(cancelled) = %v, want context.Canceled", err)
	}

	if _, err = broadcastBoolBinary(cancelled, []float32{1, 2}, []float32{1, 2}, []int64{2}, []int64{2}, []int64{2}, 2, func(a, b float32) bool { return a == b }); !errors.Is(err, context.Canceled) {
		t.Fatalf("broadcastBoolBinary equal(cancelled) = %v, want context.Canceled", err)
	}

	if _, err = broadcastBoolBinary(cancelled, []float32{1, 2}, []float32{1}, []int64{2}, []int64{1}, []int64{2}, 2, func(a, b float32) bool { return a == b }); !errors.Is(err, context.Canceled) {
		t.Fatalf("broadcastBoolBinary right1(cancelled) = %v, want context.Canceled", err)
	}

	if _, err = broadcastBoolBinary(cancelled, []float32{1, 2}, []float32{1, 2}, []int64{2, 1}, []int64{1, 2}, []int64{2, 2}, 4, func(a, b float32) bool { return a == b }); !errors.Is(err, context.Canceled) {
		t.Fatalf("broadcastBoolBinary general(cancelled) = %v, want context.Canceled", err)
	}
}

func TestLogicCallValidationAndZeroSized(t *testing.T) {
	f32 := mustTensorF32(t, []int64{2}, []float32{1, 2})
	i64 := mustTensorI64(t, []int64{2}, []int64{1, 2})
	f32Bad := mustTensorF32(t, []int64{3}, []float32{1, 2, 3})
	f16Ext := extValue{float16s: newOwnedScalarTensor(Float16, []int64{2}, []uint16{0, 0})}
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}
	zeroBoolExt := extValue{bools: newOwnedBoolTensor([]int64{0, 2}, []bool{})}
	limits := defaultTestLimits(t)

	type testcase struct {
		name      string
		op        string
		inputs    []*tensor.Tensor
		extInputs []extValue
		limits    Limits
		wantErr   error
	}

	tests := []testcase{
		{name: "not_wrong_arity", op: "Not", inputs: []*tensor.Tensor{nil, nil}, limits: limits, wantErr: ErrInvalidModel},
		{name: "not_non_bool", op: "Not", inputs: []*tensor.Tensor{f32}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:      "not_limit",
			op:        "Not",
			inputs:    []*tensor.Tensor{nil},
			extInputs: []extValue{boolExt},
			limits:    Limits{MaxRank: 4, MaxDimension: 1, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr:   ErrLimit,
		},
		{name: "binary_wrong_arity", op: "Less", inputs: []*tensor.Tensor{f32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "binary_missing", op: "Less", inputs: []*tensor.Tensor{f32, nil}, limits: limits, wantErr: ErrInvalidModel},
		{name: "binary_mismatch", op: "Less", inputs: []*tensor.Tensor{f32, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "and_non_bool", op: "And", inputs: []*tensor.Tensor{f32, f32}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:      "less_unsupported_dtype",
			op:        "Less",
			inputs:    []*tensor.Tensor{nil, nil},
			extInputs: []extValue{f16Ext, f16Ext},
			limits:    limits,
			wantErr:   ErrInvalidModel,
		},
		{name: "binary_broadcast_err", op: "Less", inputs: []*tensor.Tensor{f32, f32Bad}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:    "binary_rank_limit",
			op:      "Less",
			inputs:  []*tensor.Tensor{f32, f32},
			limits:  Limits{MaxRank: 0, MaxDimension: 10, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "binary_bytes_limit",
			op:      "Less",
			inputs:  []*tensor.Tensor{f32, f32},
			limits:  Limits{MaxRank: 4, MaxDimension: 10, MaxTensorBytes: 1, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := newLogicCall(operators.Step{Operator: tt.op}, tt.inputs, tt.extInputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newLogicCall() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// Zero-sized Not and cancelled Not.
	zeroCall, err := newLogicCall(operators.Step{Operator: "Not"}, []*tensor.Tensor{nil}, []extValue{zeroBoolExt}, limits)
	if err != nil {
		t.Fatal(err)
	}

	out, err := zeroCall.run(context.Background())
	if err != nil || !slices.Equal(out.shape, []int64{0, 2}) {
		t.Fatalf("zero Not = (%v, %v)", out, err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	notCall, err := newLogicCall(operators.Step{Operator: "Not"}, []*tensor.Tensor{nil}, []extValue{boolExt}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = notCall.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("notCall.run(cancelled) = %v", err)
	}

	if _, err = (&logicCall{step: operators.Step{Operator: "Not"}, extInputs: []extValue{boolExt}, shape: []int64{2}, bytes: 2}).run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("notCall pre-cancelled = %v", err)
	}
}

func TestWhereCallValidationZeroAndBroadcast(t *testing.T) {
	f32 := mustTensorF32(t, []int64{2}, []float32{1, 2})
	f32Zero := mustTensorF32(t, []int64{0, 2}, nil)
	i64 := mustTensorI64(t, []int64{2}, []int64{1, 2})
	f32Bad := mustTensorF32(t, []int64{3}, []float32{1, 2, 3})
	boolScalar := extValue{bools: newOwnedBoolTensor(nil, []bool{true})}
	boolVec := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}
	boolZero := extValue{bools: newOwnedBoolTensor([]int64{0, 2}, []bool{})}
	i32Zero := extValue{int32s: newOwnedScalarTensor(Int32, []int64{0, 2}, []int32{})}
	f16Zero := extValue{float16s: newOwnedScalarTensor(Float16, []int64{0, 2}, []uint16{})}
	limits := defaultTestLimits(t)

	type testcase struct {
		name      string
		inputs    []*tensor.Tensor
		extInputs []extValue
		limits    Limits
		wantErr   error
	}

	tests := []testcase{
		{name: "wrong_arity", inputs: []*tensor.Tensor{f32, f32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "non_bool_cond", inputs: []*tensor.Tensor{f32, f32, f32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "missing_xy", inputs: []*tensor.Tensor{nil, nil, f32}, extInputs: []extValue{boolVec, {}, {}}, limits: limits, wantErr: ErrInvalidModel},
		{name: "dtype_mismatch", inputs: []*tensor.Tensor{nil, f32, i64}, extInputs: []extValue{boolVec, {}, {}}, limits: limits, wantErr: ErrInvalidModel},
		{name: "broadcast_err", inputs: []*tensor.Tensor{nil, f32, f32Bad}, extInputs: []extValue{boolVec, {}, {}}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:      "rank_limit",
			inputs:    []*tensor.Tensor{nil, f32, f32},
			extInputs: []extValue{boolVec, {}, {}},
			limits:    Limits{MaxRank: 0, MaxDimension: 10, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr:   ErrLimit,
		},
		{
			name:      "dim_limit",
			inputs:    []*tensor.Tensor{nil, f32, f32},
			extInputs: []extValue{boolVec, {}, {}},
			limits:    Limits{MaxRank: 4, MaxDimension: 1, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr:   ErrLimit,
		},
		{
			name:      "bytes_limit",
			inputs:    []*tensor.Tensor{nil, f32, f32},
			extInputs: []extValue{boolVec, {}, {}},
			limits:    Limits{MaxRank: 4, MaxDimension: 10, MaxTensorBytes: 4, MaxWorkspaceBytes: 1024},
			wantErr:   ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := newWhereCall(operators.Step{Operator: "Where"}, tt.inputs, tt.extInputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newWhereCall() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// Zero-element Where across Bool, Int32, Float16, Float32.
	for _, zc := range []struct {
		name string
		in   []*tensor.Tensor
		ext  []extValue
	}{
		{name: "bool_zero", in: []*tensor.Tensor{nil, nil, nil}, ext: []extValue{boolZero, boolZero, boolZero}},
		{name: "int32_zero", in: []*tensor.Tensor{nil, nil, nil}, ext: []extValue{boolZero, i32Zero, i32Zero}},
		{name: "float16_zero", in: []*tensor.Tensor{nil, nil, nil}, ext: []extValue{boolZero, f16Zero, f16Zero}},
		{name: "float32_zero", in: []*tensor.Tensor{nil, f32Zero, f32Zero}, ext: []extValue{boolZero, {}, {}}},
	} {
		t.Run(zc.name, func(t *testing.T) {
			call, err := newWhereCall(operators.Step{Operator: "Where"}, zc.in, zc.ext, limits)
			if err != nil {
				t.Fatal(err)
			}

			if _, _, err = call.run(context.Background()); err != nil {
				t.Fatalf("zero Where.run() = %v", err)
			}
		})
	}

	// Scalar false condition fast path.
	boolScalarFalse := extValue{bools: newOwnedBoolTensor(nil, []bool{false})}
	yF32 := mustTensorF32(t, []int64{2}, []float32{10, 20})
	callFalse, err := newWhereCall(operators.Step{Operator: "Where"}, []*tensor.Tensor{nil, f32, yF32}, []extValue{boolScalarFalse, {}, {}}, limits)
	if err != nil {
		t.Fatal(err)
	}

	numOut, _, err := callFalse.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	got, _ := numOut.Float32Values()
	if !slices.Equal(got, []float32{10, 20}) {
		t.Fatalf("scalar false where = %v, want [10 20]", got)
	}

	// Scalar true condition fast path.
	callTrue, err := newWhereCall(operators.Step{Operator: "Where"}, []*tensor.Tensor{nil, f32, yF32}, []extValue{boolScalar, {}, {}}, limits)
	if err != nil {
		t.Fatal(err)
	}

	numOut, _, err = callTrue.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	got, _ = numOut.Float32Values()
	if !slices.Equal(got, []float32{1, 2}) {
		t.Fatalf("scalar true where = %v, want [1 2]", got)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err = callTrue.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("whereCall.run(cancelled) = %v", err)
	}

	if _, err = whereSlices(cancelled, []bool{true, false}, []float32{1, 2}, []float32{3, 4}, []int64{2}, []int64{2}, []int64{2}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("whereSlices same-shape(cancelled) = %v", err)
	}

	if _, err = whereSlices(cancelled, []bool{true, false}, []float32{1}, []float32{3, 4}, []int64{2}, []int64{1}, []int64{2}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("whereSlices broadcast(cancelled) = %v", err)
	}
}

func TestSplitCallValidationAndEdges(t *testing.T) {
	f32 := mustTensorF32(t, []int64{2, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	f32Zero := mustTensorF32(t, []int64{0, 4}, nil)
	f32Scalar := mustTensorF32(t, nil, []float32{1})
	badSplitF32 := mustTensorF32(t, []int64{2}, []float32{2, 2})
	badSplitRank := mustTensorI64(t, []int64{1, 2}, []int64{2, 2})
	badSplitLen := mustTensorI64(t, []int64{3}, []int64{1, 1, 2})
	goodSplit := mustTensorI64(t, []int64{2}, []int64{2, 2})
	limits := defaultTestLimits(t)
	baseStep := operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 1, Outputs: []int{1, 2}}

	type testcase struct {
		name      string
		step      operators.Step
		inputs    []*tensor.Tensor
		extInputs []extValue
		limits    Limits
		wantErr   error
	}

	tests := []testcase{
		{name: "missing_input", step: baseStep, inputs: nil, limits: limits, wantErr: ErrInvalidModel},
		{name: "rank_zero", step: baseStep, inputs: []*tensor.Tensor{f32Scalar}, limits: limits, wantErr: ErrInvalidModel},
		{name: "bad_axis", step: operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 9, Outputs: []int{1, 2}}, inputs: []*tensor.Tensor{f32}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:    "split18_both_input_and_num_outputs",
			step:    operators.Step{Operator: "Split", SchemaVersion: 18, Axis: 1, NumOutputs: 2, NumOutputsSet: true, Outputs: []int{1, 2}},
			inputs:  []*tensor.Tensor{f32, goodSplit},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{name: "split_non_int64", step: baseStep, inputs: []*tensor.Tensor{f32, badSplitF32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "split_bad_rank", step: baseStep, inputs: []*tensor.Tensor{f32, badSplitRank}, limits: limits, wantErr: ErrInvalidModel},
		{name: "split_bad_len", step: baseStep, inputs: []*tensor.Tensor{f32, badSplitLen}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:    "split18_bad_num_outputs",
			step:    operators.Step{Operator: "Split", SchemaVersion: 18, Axis: 1, NumOutputs: 3, NumOutputsSet: true, Outputs: []int{1, 2}},
			inputs:  []*tensor.Tensor{f32},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "rank_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32},
			limits:  Limits{MaxRank: 1, MaxDimension: 10, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "dim_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32},
			limits:  Limits{MaxRank: 4, MaxDimension: 1, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "bytes_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32},
			limits:  Limits{MaxRank: 4, MaxDimension: 10, MaxTensorBytes: 4, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := newSplitCall(tt.step, tt.inputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newSplitCall() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// newSplitCall + run on numeric outer>1.
	call, err := newSplitCall(baseStep, []*tensor.Tensor{f32, goodSplit}, limits)
	if err != nil {
		t.Fatal(err)
	}

	outs, err := call.run(context.Background())
	if err != nil || len(outs) != 2 {
		t.Fatalf("call.run() = (%v, %v)", outs, err)
	}

	// Zero-byte numeric Split.
	zeroCall, err := newSplitCall(baseStep, []*tensor.Tensor{f32Zero}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if outs, err = zeroCall.run(context.Background()); err != nil || len(outs) != 2 {
		t.Fatalf("zeroCall.run() = (%v, %v)", outs, err)
	}

	// run() rejects extended outputs.
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2, 2}, []bool{true, false, true, false})}
	extCall, err := newSplitCallWithExt(baseStep, []*tensor.Tensor{nil}, []extValue{boolExt}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = extCall.run(context.Background()); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("extCall.run() = %v, want ErrInvalidModel", err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, _, err = call.runValues(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("call.runValues(cancelled) = %v", err)
	}

	if _, _, err = zeroCall.runValues(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("zeroCall.runValues(cancelled) = %v", err)
	}

	if _, err = splitCopy(cancelled, []float32{1, 2, 3, 4}, [][]int64{{2, 1}, {2, 1}}, []int64{1, 1}, 2, 2, 1,
		func(s []int64) (*tensor.Tensor, error) { return tensor.New(Float32, s) },
		tensor.FromFloat32,
	); !errors.Is(err, context.Canceled) {
		t.Fatalf("splitCopy(cancelled) = %v", err)
	}
}

func TestResizeCallValidationSeparableAndModes(t *testing.T) {
	f32 := mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})
	f32Zero := mustTensorF32(t, []int64{0, 1, 2, 2}, nil)
	f32Scalar := mustTensorF32(t, nil, []float32{1})
	i64 := mustTensorI64(t, []int64{1, 1, 2, 2}, []int64{1, 2, 3, 4})
	roiBadRank := mustTensorF32(t, []int64{1, 2}, []float32{0, 0})
	roiNonEmpty := mustTensorF32(t, []int64{2}, []float32{0, 1})
	scalesBadRank := mustTensorF32(t, []int64{1, 4}, []float32{1, 1, 2, 2})
	scalesGood := mustTensorF32(t, []int64{4}, []float32{1, 1, 2, 2})
	sizesBadRank := mustTensorI64(t, []int64{1, 4}, []int64{1, 1, 2, 2})
	sizesGood := mustTensorI64(t, []int64{4}, []int64{1, 1, 4, 4})
	limits := defaultTestLimits(t)
	baseStep := operators.Step{
		Operator:          "Resize",
		ResizeMode:        "nearest",
		ResizeCoordMode:   "half_pixel",
		ResizeNearestMode: "round_prefer_floor",
	}

	type testcase struct {
		name    string
		step    operators.Step
		inputs  []*tensor.Tensor
		limits  Limits
		wantErr error
	}

	tests := []testcase{
		{name: "missing_x", step: baseStep, inputs: nil, limits: limits, wantErr: ErrInvalidModel},
		{name: "non_f32_x", step: baseStep, inputs: []*tensor.Tensor{i64, nil, scalesGood}, limits: limits, wantErr: ErrInvalidModel},
		{name: "scalar_x", step: baseStep, inputs: []*tensor.Tensor{f32Scalar, nil, scalesGood}, limits: limits, wantErr: ErrInvalidModel},
		{name: "roi_non_f32", step: baseStep, inputs: []*tensor.Tensor{f32, i64, scalesGood}, limits: limits, wantErr: ErrInvalidModel},
		{name: "roi_bad_rank", step: baseStep, inputs: []*tensor.Tensor{f32, roiBadRank, scalesGood}, limits: limits, wantErr: ErrInvalidModel},
		{name: "roi_non_empty", step: baseStep, inputs: []*tensor.Tensor{f32, roiNonEmpty, scalesGood}, limits: limits, wantErr: ErrInvalidModel},
		{name: "scales_non_f32", step: baseStep, inputs: []*tensor.Tensor{f32, nil, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "scales_bad_rank", step: baseStep, inputs: []*tensor.Tensor{f32, nil, scalesBadRank}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:    "scales_bytes_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32, nil, scalesGood},
			limits:  Limits{MaxRank: 8, MaxDimension: 100, MaxTensorBytes: 8, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{name: "sizes_non_i64", step: baseStep, inputs: []*tensor.Tensor{f32, nil, nil, f32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "sizes_bad_rank", step: baseStep, inputs: []*tensor.Tensor{f32, nil, nil, sizesBadRank}, limits: limits, wantErr: ErrInvalidModel},
		{
			name:    "sizes_bytes_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32, nil, nil, sizesGood},
			limits:  Limits{MaxRank: 8, MaxDimension: 100, MaxTensorBytes: 8, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "output_rank_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32, nil, scalesGood},
			limits:  Limits{MaxRank: 2, MaxDimension: 100, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "output_bytes_limit",
			step:    baseStep,
			inputs:  []*tensor.Tensor{f32, nil, scalesGood},
			limits:  Limits{MaxRank: 8, MaxDimension: 100, MaxTensorBytes: 32, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := newResizeCall(tt.step, tt.inputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newResizeCall() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// Zero-element Resize.
	zeroCall, err := newResizeCall(baseStep, []*tensor.Tensor{f32Zero, nil, scalesGood}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if out, err := zeroCall.run(context.Background()); err != nil || !slices.Equal(out.Shape(), []int64{0, 1, 4, 4}) {
		t.Fatalf("zero Resize = (%v, %v)", out, err)
	}

	// Unsupported ResizeMode in run().
	badModeCall, err := newResizeCall(operators.Step{Operator: "Resize", ResizeMode: "bogus"}, []*tensor.Tensor{f32, nil, scalesGood}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = badModeCall.run(context.Background()); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("unsupported resize mode = %v, want ErrUnsupported", err)
	}

	// Cancelled ctx.
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	goodCall, err := newResizeCall(baseStep, []*tensor.Tensor{f32, nil, scalesGood}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = goodCall.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("goodCall.run(cancelled) = %v", err)
	}

	if _, err = resizeNearest(cancelled, []float32{1, 2, 3, 4}, []int64{1, 1, 2, 2}, []int64{1, 1, 4, 4}, []float64{1, 1, 2, 2}, []bool{false, false, true, true}, "half_pixel", "floor", 16); !errors.Is(err, context.Canceled) {
		t.Fatalf("resizeNearest(cancelled) = %v", err)
	}

	if _, err = resizeLinear(cancelled, []float32{1, 2, 3, 4}, []int64{1, 1, 2, 2}, []int64{1, 1, 4, 4}, []float64{1, 1, 2, 2}, []bool{false, false, true, true}, "half_pixel", 16); !errors.Is(err, context.Canceled) {
		t.Fatalf("resizeLinear(cancelled) = %v", err)
	}

	// Separable linear resize (>12 interpolated axes -> 13 axes of size 2 -> 3).
	in13 := make([]float32, 1<<13)
	for i := range in13 {
		in13[i] = float32(i)
	}

	inShape13 := make([]int64, 13)
	outShape13 := make([]int64, 13)
	scales13 := make([]float64, 13)
	resized13 := make([]bool, 13)
	outLen13 := 1
	for i := range 13 {
		inShape13[i] = 2
		outShape13[i] = 2
		if i < 13 {
			// Scale 1.5 -> size 3 for first 13 axes? Keep outLen small: size 2->2 with scale 1.0 wouldn't interpolate, so make last axis size 3 and others size 2->1? No, 2->1 has w1=0.5!
			outShape13[i] = 1
			scales13[i] = 0.5
			resized13[i] = true
			outLen13 *= 1
		}
	}

	sepOut, err := resizeLinear(context.Background(), in13, inShape13, outShape13, scales13, resized13, "half_pixel", outLen13)
	if err != nil || len(sepOut) != 1 {
		t.Fatalf("resizeLinearSeparable = (%v, %v)", sepOut, err)
	}

	// transformResizeCoord and roundNearestCoord edge branches.
	if c := transformResizeCoord(0, 1.0, 4, 1, "pytorch_half_pixel"); c != 0 {
		t.Fatalf("pytorch_half_pixel outLen=1 = %v, want 0", c)
	}

	if c := transformResizeCoord(1, 2.0, 2, 4, "pytorch_half_pixel"); c != 0.25 {
		t.Fatalf("pytorch_half_pixel outLen=4 = %v, want 0.25", c)
	}

	if c := transformResizeCoord(0, 1.0, 4, 1, "align_corners"); c != 0 {
		t.Fatalf("align_corners outLen=1 = %v, want 0", c)
	}

	if c := transformResizeCoord(1, 2.0, 2, 4, "half_pixel_symmetric"); math.IsNaN(c) {
		t.Fatal("half_pixel_symmetric returned NaN")
	}

	if c := transformResizeCoord(0, 1.0, 4, 4, "unknown"); c != 0 {
		t.Fatalf("default coord mode = %v, want 0", c)
	}

	if idx := roundNearestCoord(-5.0, 4, "unknown"); idx != 0 {
		t.Fatalf("roundNearestCoord negative clamp = %d, want 0", idx)
	}

	if idx := roundNearestCoord(10.0, 4, "round_prefer_floor"); idx != 3 {
		t.Fatalf("roundNearestCoord upper clamp = %d, want 3", idx)
	}

	if idx := roundNearestCoord(1.8, 4, "unknown"); idx != 2 {
		t.Fatalf("roundNearestCoord default ceil = %d, want 2", idx)
	}
}

func TestCallsCancelledAndZeroChunkEdges(t *testing.T) {
	limits := defaultTestLimits(t)
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	f32 := mustTensorF32(t, []int64{2}, []float32{1, 2})
	i64 := mustTensorI64(t, []int64{2}, []int64{1, 2})
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2}, []bool{true, false})}
	i32Ext := extValue{int32s: newOwnedScalarTensor(Int32, []int64{2}, []int32{1, 2})}
	f16Ext := extValue{float16s: newOwnedScalarTensor(Float16, []int64{2}, []uint16{0x3c00, 0x4000})}

	// Split zero-size chunks across Bool, Int32, Float16 and cancelled run().
	splitStep := operators.Step{Operator: "Split", SchemaVersion: 13, Axis: 1, Split: []int64{0, 2}, SplitSet: true, Outputs: []int{1, 2}}
	for _, tc := range []struct {
		name string
		ext  extValue
	}{
		{name: "bool", ext: extValue{bools: newOwnedBoolTensor([]int64{2, 2}, []bool{true, false, true, false})}},
		{name: "int32", ext: extValue{int32s: newOwnedScalarTensor(Int32, []int64{2, 2}, []int32{1, 2, 3, 4})}},
		{name: "float16", ext: extValue{float16s: newOwnedScalarTensor(Float16, []int64{2, 2}, []uint16{1, 2, 3, 4})}},
	} {
		t.Run("split_zero_chunk_"+tc.name, func(t *testing.T) {
			c, err := newSplitCallWithExt(splitStep, []*tensor.Tensor{nil}, []extValue{tc.ext}, limits)
			if err != nil {
				t.Fatal(err)
			}

			_, extOuts, err := c.runValues(context.Background())
			if err != nil || len(extOuts) != 2 {
				t.Fatalf("split zero chunk = (%v, %v)", extOuts, err)
			}
		})
	}

	numSplit, err := newSplitCall(splitStep, []*tensor.Tensor{mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = numSplit.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("numSplit.run(cancelled) = %v", err)
	}

	// Where non-zero cancelled ctx across Float32, Int64, Int32, Float16, Bool.
	for _, tc := range []struct {
		name string
		in   []*tensor.Tensor
		ext  []extValue
	}{
		{name: "f32", in: []*tensor.Tensor{nil, f32, f32}, ext: []extValue{boolExt, {}, {}}},
		{name: "i64", in: []*tensor.Tensor{nil, i64, i64}, ext: []extValue{boolExt, {}, {}}},
		{name: "i32", in: []*tensor.Tensor{nil, nil, nil}, ext: []extValue{boolExt, i32Ext, i32Ext}},
		{name: "f16", in: []*tensor.Tensor{nil, nil, nil}, ext: []extValue{boolExt, f16Ext, f16Ext}},
		{name: "bool", in: []*tensor.Tensor{nil, nil, nil}, ext: []extValue{boolExt, boolExt, boolExt}},
	} {
		t.Run("where_cancel_"+tc.name, func(t *testing.T) {
			c, cErr := newWhereCall(operators.Step{Operator: "Where"}, tc.in, tc.ext, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			if _, _, rErr := c.run(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatalf("whereCall.run(cancelled) = %v", rErr)
			}

			// Test pre-cancelled inside whereSlices by invoking run on valid call with nil? No,
			// test cancelled after first check via direct whereSlices call already done;
			// test valid non-zero execution for all 5 types too.
			if _, _, rErr := c.run(context.Background()); rErr != nil {
				t.Fatalf("whereCall.run() = %v", rErr)
			}
		})
	}

	// Equal and Logic non-zero cancelled ctx inside run() after type switch.
	eqCall, err := newEqualCall(operators.Step{Operator: "Equal"}, []*tensor.Tensor{f32, f32}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = eqCall.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("eqCall.run(cancelled) = %v", err)
	}

	logicCallObj, err := newLogicCall(operators.Step{Operator: "Less"}, []*tensor.Tensor{f32, f32}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = logicCallObj.run(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("logicCall.run(cancelled) = %v", err)
	}
}
