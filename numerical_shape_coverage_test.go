package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func TestNumericalCallValidationAndPlanning(t *testing.T) {
	f32 := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	f32Scalar := mustTensorF32(t, nil, []float32{1})
	i64 := mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})
	i64BadRank := mustTensorI64(t, []int64{1, 1}, []int64{0})
	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2, 2}, []bool{true, false, true, false})}
	i32Ext := extValue{int32s: newOwnedScalarTensor(Int32, []int64{2, 2}, []int32{1, 2, 3, 4})}
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	type testcase struct {
		name      string
		step      operators.Step
		inputs    []*tensor.Tensor
		extInputs []extValue
		limits    Limits
		wantErr   error
	}

	tests := []testcase{
		{
			name:    "reduce_axes_non_int64",
			step:    operators.Step{Operator: "ReduceSum", SchemaVersion: 13},
			inputs:  []*tensor.Tensor{f32, f32},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "reduce_axes_bad_rank",
			step:    operators.Step{Operator: "ReduceSum", SchemaVersion: 13},
			inputs:  []*tensor.Tensor{f32, i64BadRank},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:      "int64_op_rejects_bool",
			step:      operators.Step{Operator: "ReduceSum", SchemaVersion: 13},
			inputs:    []*tensor.Tensor{nil},
			extInputs: []extValue{boolExt},
			limits:    limits,
			wantErr:   ErrInvalidModel,
		},
		{
			name:      "float_only_op_rejects_int32",
			step:      operators.Step{Operator: "Relu"},
			inputs:    []*tensor.Tensor{nil},
			extInputs: []extValue{i32Ext},
			limits:    limits,
			wantErr:   ErrInvalidModel,
		},
		{
			name:    "matching_multi_input_dtype_mismatch",
			step:    operators.Step{Operator: "Add"},
			inputs:  []*tensor.Tensor{f32, i64},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "clip_non_scalar_min",
			step:    operators.Step{Operator: "Clip"},
			inputs:  []*tensor.Tensor{f32, f32, f32Scalar},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "clip_non_scalar_max",
			step:    operators.Step{Operator: "Clip"},
			inputs:  []*tensor.Tensor{f32, f32Scalar, f32},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "reduce_invalid_axes",
			step:    operators.Step{Operator: "ReduceMean", SchemaVersion: 11, Axes: []int64{5}},
			inputs:  []*tensor.Tensor{f32},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "softmax_invalid_axis",
			step:    operators.Step{Operator: "Softmax", SchemaVersion: 13, Axis: 5},
			inputs:  []*tensor.Tensor{f32},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "rank_limit",
			step:    operators.Step{Operator: "Relu"},
			inputs:  []*tensor.Tensor{f32},
			limits:  Limits{MaxRank: 1, MaxDimension: 100, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "dim_limit",
			step:    operators.Step{Operator: "Relu"},
			inputs:  []*tensor.Tensor{f32},
			limits:  Limits{MaxRank: 4, MaxDimension: 1, MaxTensorBytes: 1024, MaxWorkspaceBytes: 1024},
			wantErr: ErrLimit,
		},
		{
			name:    "range_wrong_arity",
			step:    operators.Step{Operator: "Range"},
			inputs:  []*tensor.Tensor{f32Scalar, f32Scalar},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
		{
			name:    "range_non_scalar",
			step:    operators.Step{Operator: "Range"},
			inputs:  []*tensor.Tensor{f32, f32Scalar, f32Scalar},
			limits:  limits,
			wantErr: ErrInvalidModel,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err = newNumericalCallWithExt(tt.step, tt.inputs, tt.extInputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newNumericalCallWithExt() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// Prepared numerical call returns nil on invalid plan.
	if got := newPreparedNumericalCall(operators.Step{Operator: "Unknown"}, [][]int64{{2, 2}}, limits); got != nil {
		t.Fatal("expected nil newPreparedNumericalCall for unknown operator")
	}

	// Unsupported operator in plan directly.
	if err = (&numericalCall{step: operators.Step{Operator: "Unknown"}}).plan([]int64{2}, nil, nil, false, false, nil, limits); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("plan unknown = %v, want ErrUnsupported", err)
	}

	// run() rejects extended output.
	i32Call, err := newNumericalCallWithExt(operators.Step{Operator: "Neg"}, []*tensor.Tensor{nil}, []extValue{i32Ext}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = i32Call.run(context.Background(), nil); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("i32Call.run() = %v, want ErrInvalidModel", err)
	}

	// MatMul with K=0 scratch is 0.
	mmZeroK, err := newNumericalCall(operators.Step{Operator: "MatMul"}, []*tensor.Tensor{mustTensorF32(t, []int64{2, 0}, nil), mustTensorF32(t, []int64{0, 3}, nil)}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if mmZeroK.workspace != 0 {
		t.Fatalf("MatMul K=0 workspace = %d, want 0", mmZeroK.workspace)
	}
}

func TestNumericalCallKernelsZeroCancelledAndEdgePaths(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	f32Zero := mustTensorF32(t, []int64{0, 2}, nil)
	f32Scalar := mustTensorF32(t, nil, []float32{1})
	f32Vec := mustTensorF32(t, []int64{2}, []float32{1, 4})
	f32Mat := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	i64Zero := mustTensorI64(t, []int64{0, 2}, nil)
	i64Scalar := mustTensorI64(t, nil, []int64{1})
	i32Zero := extValue{int32s: newOwnedScalarTensor(Int32, []int64{0, 2}, []int32{})}

	// Softmax opset 11 non-trailing axis (both non-empty and empty).
	smCall, err := newNumericalCall(operators.Step{Operator: "Softmax", SchemaVersion: 11, Axis: 0}, []*tensor.Tensor{mustTensorF32(t, []int64{2, 2, 2}, []float32{1, 2, 3, 4, 5, 6, 7, 8})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = smCall.run(context.Background(), mustTensorF32(t, []int64{2, 2, 2}, make([]float32, 8))); err != nil {
		t.Fatalf("softmax 2D coerced = %v", err)
	}

	if err = runSoftmax2DCoerced(f32Zero, f32Zero, 0); err != nil {
		t.Fatalf("runSoftmax2DCoerced empty = %v", err)
	}

	// Prepared MatMul with rank 3 left input.
	prepared, err := tensor.PrepareRightTranspose([]int64{2, 3}, []float32{1, 0, 0, 1, 0, 0})
	if err != nil {
		t.Fatal(err)
	}

	prepCall := &numericalCall{
		step:           operators.Step{Operator: "MatMul"},
		inputs:         []*tensor.Tensor{mustTensorF32(t, []int64{2, 2, 3}, make([]float32, 12))},
		dataType:       Float32,
		preparedWeight: prepared,
		shape:          []int64{2, 2, 2},
		bytes:          32,
	}
	if _, err = prepCall.run(context.Background(), mustTensorF32(t, []int64{2, 2, 2}, make([]float32, 8))); err != nil {
		t.Fatalf("runPreparedMatMul rank 3 = %v", err)
	}

	// runTransposedRightMatMul: rank 2 nil dst, rank 3 batched, rank 4 broadcast, cancelled.
	left2 := mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	right2 := mustTensorF32(t, []int64{2, 3}, []float32{1, 0, 0, 0, 1, 0})
	if out, err := runTransposedRightMatMul(context.Background(), left2, right2, nil, []int64{2, 2}); err != nil || !slices.Equal(out.Shape(), []int64{2, 2}) {
		t.Fatalf("runTransposedRightMatMul rank2 nil dst = (%v, %v)", out, err)
	}

	left4 := mustTensorF32(t, []int64{2, 1, 2, 3}, make([]float32, 12))
	right3 := mustTensorF32(t, []int64{1, 2, 4, 3}, make([]float32, 24))
	if out, err := runTransposedRightMatMul(context.Background(), left4, right3, nil, []int64{2, 2, 2, 4}); err != nil || !slices.Equal(out.Shape(), []int64{2, 2, 2, 4}) {
		t.Fatalf("runTransposedRightMatMul rank4 broadcast = (%v, %v)", out, err)
	}

	if _, err = runTransposedRightMatMul(cancelled, left2, right2, nil, []int64{2, 2}); !errors.Is(err, context.Canceled) {
		t.Fatalf("runTransposedRightMatMul(cancelled) = %v", err)
	}

	// Zero-byte and cancelled float32 unary/activation ops.
	for _, op := range []string{"Relu", "Gelu", "Clip", "LeakyRelu", "Erf", "Sqrt", "Neg", "Reciprocal", "Abs", "Exp", "Log", "Floor", "Sin", "Cos", "HardSigmoid", "HardSwish"} {
		t.Run("zero_cancel_"+op, func(t *testing.T) {
			in := []*tensor.Tensor{f32Zero}
			if op == "Clip" {
				in = []*tensor.Tensor{f32Zero, f32Scalar, f32Scalar}
			}

			c, cErr := newNumericalCall(operators.Step{Operator: op, Alpha: 0.1, Beta: 0.5}, in, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			if _, rErr := c.run(context.Background(), mustTensorF32(t, []int64{0, 2}, nil)); rErr != nil {
				t.Fatalf("zero %s = %v", op, rErr)
			}

			if _, rErr := c.run(cancelled, nil); !errors.Is(rErr, context.Canceled) {
				t.Fatalf("cancelled %s = %v", op, rErr)
			}

			// Also test non-zero cancelled unary loops.
			inNonZero := []*tensor.Tensor{f32Vec}
			if op == "Clip" {
				inNonZero = []*tensor.Tensor{f32Vec, f32Scalar, mustTensorF32(t, nil, []float32{3})}
			}

			c2, c2Err := newNumericalCall(operators.Step{Operator: op, Alpha: 0.1, Beta: 0.5}, inNonZero, limits)
			if c2Err != nil {
				t.Fatal(c2Err)
			}

			if _, _, rErr := c2.runValue(cancelled, mustTensorF32(t, []int64{2}, make([]float32, 2))); !errors.Is(rErr, context.Canceled) {
				t.Fatalf("cancelled runValue %s = %v", op, rErr)
			}
		})
	}

	// Pow zero-byte & cancelled.
	powZero, err := newNumericalCall(operators.Step{Operator: "Pow"}, []*tensor.Tensor{f32Zero, f32Zero}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = powZero.run(context.Background(), f32Zero); err != nil {
		t.Fatal(err)
	}

	if _, err = powZero.run(cancelled, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	// Reduce* with reduceCount == 0 (empty reduced dimension) & reduceCount == 1 & non-trailing & int64!
	for _, op := range []string{"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"} {
		t.Run("reduce_empty_"+op, func(t *testing.T) {
			c, cErr := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{0}, KeepDims: true}, []*tensor.Tensor{f32Zero}, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			out, rErr := c.run(context.Background(), nil)
			if rErr != nil {
				t.Fatalf("reduceCount=0 %s = %v", op, rErr)
			}

			vals, _ := out.Float32Values()
			if op == "ReduceMean" && (!math.IsNaN(float64(vals[0]))) {
				t.Fatalf("ReduceMean empty = %v, want NaN", vals)
			}

			// reduceCount == 1 fast path (reducing axis of size 1).
			oneAxis := mustTensorF32(t, []int64{1, 2}, []float32{5, 6})
			c1, c1Err := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{0}, KeepDims: false}, []*tensor.Tensor{oneAxis}, limits)
			if c1Err != nil {
				t.Fatal(c1Err)
			}

			if _, rErr = c1.run(context.Background(), nil); rErr != nil {
				t.Fatalf("reduceCount=1 %s = %v", op, rErr)
			}

			// Non-trailing axis (axis 0 of [2, 2]).
			cNonTrail, ntErr := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{0}, KeepDims: false}, []*tensor.Tensor{f32Mat}, limits)
			if ntErr != nil {
				t.Fatal(ntErr)
			}

			if _, rErr = cNonTrail.run(context.Background(), nil); rErr != nil {
				t.Fatalf("non-trailing %s = %v", op, rErr)
			}
		})
	}

	// Int64 reductions: reduceCount=0, reduceCount=1, trailing, non-trailing.
	i64Mat := mustTensorI64(t, []int64{2, 2}, []int64{1, 5, 3, 2})
	i64One := mustTensorI64(t, []int64{1, 2}, []int64{7, 8})
	for _, op := range []string{"ReduceSum", "ReduceMax", "ReduceMin"} {
		t.Run("reduce_int64_"+op, func(t *testing.T) {
			c0, _ := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{0}, KeepDims: true}, []*tensor.Tensor{i64Zero}, limits)
			if _, rErr := c0.run(context.Background(), nil); rErr != nil {
				t.Fatalf("int64 reduceCount=0 %s = %v", op, rErr)
			}

			c1, _ := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{0}, KeepDims: false}, []*tensor.Tensor{i64One}, limits)
			if _, rErr := c1.run(context.Background(), nil); rErr != nil {
				t.Fatalf("int64 reduceCount=1 %s = %v", op, rErr)
			}

			cTrail, _ := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{1}, KeepDims: false}, []*tensor.Tensor{i64Mat}, limits)
			if _, rErr := cTrail.run(context.Background(), nil); rErr != nil {
				t.Fatalf("int64 trailing %s = %v", op, rErr)
			}

			cNT, _ := newNumericalCall(operators.Step{Operator: op, SchemaVersion: 11, Axes: []int64{0}, KeepDims: false}, []*tensor.Tensor{i64Mat}, limits)
			if _, rErr := cNT.run(context.Background(), nil); rErr != nil {
				t.Fatalf("int64 non-trailing %s = %v", op, rErr)
			}
		})
	}

	// Int32/Int64/Float32 zero-byte unary, minmax, binary, range.
	i32ZeroUnary, _ := newNumericalCallWithExt(operators.Step{Operator: "Neg"}, []*tensor.Tensor{nil}, []extValue{i32Zero}, limits)
	if _, _, err = i32ZeroUnary.runValue(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	i64ZeroUnary, _ := newNumericalCall(operators.Step{Operator: "Neg"}, []*tensor.Tensor{i64Zero}, limits)
	if _, err = i64ZeroUnary.run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	i32ZeroMM, _ := newNumericalCallWithExt(operators.Step{Operator: "Max"}, []*tensor.Tensor{nil, nil}, []extValue{i32Zero, i32Zero}, limits)
	if _, _, err = i32ZeroMM.runValue(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	f32ZeroMM, _ := newNumericalCall(operators.Step{Operator: "Min"}, []*tensor.Tensor{f32Zero, f32Zero}, limits)
	if _, err = f32ZeroMM.run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	// Int64 variadic Min/Max with general broadcast.
	i64B1 := mustTensorI64(t, []int64{2, 1}, []int64{1, 10})
	i64B2 := mustTensorI64(t, []int64{1, 2}, []int64{5, 2})
	i64MM, _ := newNumericalCall(operators.Step{Operator: "Max"}, []*tensor.Tensor{i64B1, i64B2}, limits)
	if out, rErr := i64MM.run(context.Background(), nil); rErr != nil {
		t.Fatal(rErr)
	} else if vals, _ := out.Int64Values(); !slices.Equal(vals, []int64{5, 2, 10, 10}) {
		t.Fatalf("i64 general broadcast Max = %v", vals)
	}

	// Range zero-count for Float32 and Int64.
	rangeZeroF, _ := newNumericalCall(operators.Step{Operator: "Range"}, []*tensor.Tensor{f32Scalar, f32Scalar, f32Scalar}, limits)
	if out, rErr := rangeZeroF.run(context.Background(), nil); rErr != nil || out.Len() != 0 {
		t.Fatalf("range zero float32 = (%v, %v)", out, rErr)
	}

	rangeZeroI, _ := newNumericalCall(operators.Step{Operator: "Range"}, []*tensor.Tensor{i64Scalar, i64Scalar, i64Scalar}, limits)
	if out, rErr := rangeZeroI.run(context.Background(), nil); rErr != nil || out.Len() != 0 {
		t.Fatalf("range zero int64 = (%v, %v)", out, rErr)
	}

	// Int32/Int64 zero-byte binary & division overflow & broadcast.
	i32ZeroBin, _ := newNumericalCallWithExt(operators.Step{Operator: "Add"}, []*tensor.Tensor{nil, nil}, []extValue{i32Zero, i32Zero}, limits)
	if _, _, err = i32ZeroBin.runValue(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	i64ZeroBin, _ := newNumericalCall(operators.Step{Operator: "Add"}, []*tensor.Tensor{i64Zero, i64Zero}, limits)
	if _, err = i64ZeroBin.run(context.Background(), nil); err != nil {
		t.Fatal(err)
	}

	// Int64 left-len-1 and general broadcast Div, plus MinInt64 / -1 overflow and div by 0.
	i64Neg1 := mustTensorI64(t, nil, []int64{-1})
	i64Min := mustTensorI64(t, []int64{1}, []int64{math.MinInt64})
	i64DivOverflow, _ := newNumericalCall(operators.Step{Operator: "Div"}, []*tensor.Tensor{i64Min, i64Neg1}, limits)
	if _, err = i64DivOverflow.run(context.Background(), nil); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("int64 div overflow = %v, want ErrInvalidModel", err)
	}

	i64DivZero, _ := newNumericalCall(operators.Step{Operator: "Div"}, []*tensor.Tensor{i64Scalar, mustTensorI64(t, []int64{2}, []int64{1, 0})}, limits)
	if _, err = i64DivZero.run(context.Background(), nil); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("int64 div zero = %v, want ErrInvalidModel", err)
	}

	i64GenAdd, _ := newNumericalCall(operators.Step{Operator: "Add"}, []*tensor.Tensor{i64B1, i64B2}, limits)
	if out, rErr := i64GenAdd.run(context.Background(), nil); rErr != nil {
		t.Fatal(rErr)
	} else if vals, _ := out.Int64Values(); !slices.Equal(vals, []int64{6, 3, 15, 12}) {
		t.Fatalf("i64 general broadcast Add = %v", vals)
	}

	// Cancelled broadcastCopy / foldBroadcast / runIntBinarySlice / walkReductionIndices.
	if _, err = broadcastCopy(cancelled, []float32{1}, []int64{1}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = broadcastCopy(cancelled, []float32{1, 2}, []int64{2, 1}, []int64{2, 2}, 4); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if err = foldBroadcast(cancelled, []float32{1, 2}, []float32{1, 2}, []int64{2}, []int64{2}, 2, func(a, b float32) float32 { return a + b }); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if err = foldBroadcast(cancelled, []float32{1, 2}, []float32{1}, []int64{1}, []int64{2}, 2, func(a, b float32) float32 { return a + b }); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if err = foldBroadcast(cancelled, []float32{1, 2, 3, 4}, []float32{1, 2}, []int64{2, 1}, []int64{2, 2}, 4, func(a, b float32) float32 { return a + b }); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = runIntBinarySlice(cancelled, "Add", []int64{1, 2}, []int64{1, 2}, []int64{2}, []int64{2}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = runIntBinarySlice(cancelled, "Add", []int64{1, 2}, []int64{1}, []int64{2}, []int64{1}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = runIntBinarySlice(cancelled, "Add", []int64{1}, []int64{1, 2}, []int64{1}, []int64{2}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = runIntBinarySlice(cancelled, "Add", []int64{1, 2}, []int64{1, 2}, []int64{2, 1}, []int64{1, 2}, []int64{2, 2}, 4); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if err = walkReductionIndices(cancelled, []int64{2, 2}, []bool{true, false}, 4, func(inIdx, outIdx int) {}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestShapeCallValidationZeroAndExtendedEdges(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	f32 := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	f32Scalar := mustTensorF32(t, nil, []float32{5})
	f32Zero := mustTensorF32(t, []int64{0, 2}, nil)
	i64 := mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})
	i64Scalar := mustTensorI64(t, nil, []int64{9})
	i64Vec1 := mustTensorI64(t, []int64{1}, []int64{0})
	i64Vec2 := mustTensorI64(t, []int64{2}, []int64{0, 1})
	i64Vec3 := mustTensorI64(t, []int64{3}, []int64{0, 1, 2})
	i64Vec4 := mustTensorI64(t, []int64{4}, []int64{0, 0, 1, 1})
	i64Zero := mustTensorI64(t, []int64{0, 2}, nil)
	boolZero := extValue{bools: newOwnedBoolTensor([]int64{0, 2}, []bool{})}
	boolScalar := extValue{bools: newOwnedBoolTensor(nil, []bool{true})}
	i32Zero := extValue{int32s: newOwnedScalarTensor(Int32, []int64{0, 2}, []int32{})}
	i32Scalar := extValue{int32s: newOwnedScalarTensor(Int32, nil, []int32{7})}
	f16Zero := extValue{float16s: newOwnedScalarTensor(Float16, []int64{0, 2}, []uint16{})}
	f16Scalar := extValue{float16s: newOwnedScalarTensor(Float16, nil, []uint16{0x3c00})}

	type testcase struct {
		name      string
		step      operators.Step
		inputs    []*tensor.Tensor
		extInputs []extValue
		limits    Limits
		wantErr   error
	}

	tests := []testcase{
		{name: "cos_non_int64", step: operators.Step{Operator: "ConstantOfShape", FillType: Float32}, inputs: []*tensor.Tensor{f32Vec(t)}, limits: limits, wantErr: ErrInvalidModel},
		{name: "cos_bad_rank", step: operators.Step{Operator: "ConstantOfShape", FillType: Float32}, inputs: []*tensor.Tensor{i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "cos_rank_limit", step: operators.Step{Operator: "ConstantOfShape", FillType: Float32}, inputs: []*tensor.Tensor{i64Vec2}, limits: Limits{MaxRank: 1, MaxDimension: 100, MaxTensorBytes: 1024}, wantErr: ErrLimit},
		{name: "slice_rank0", step: operators.Step{Operator: "Slice"}, inputs: []*tensor.Tensor{f32Scalar, i64Vec1, i64Vec1}, limits: limits, wantErr: ErrInvalidModel},
		{name: "slice_ctrl_non_int64", step: operators.Step{Operator: "Slice"}, inputs: []*tensor.Tensor{f32, f32Vec(t), i64Vec1}, limits: limits, wantErr: ErrInvalidModel},
		{name: "slice_ctrl_bad_rank", step: operators.Step{Operator: "Slice"}, inputs: []*tensor.Tensor{f32, i64, i64Vec1}, limits: limits, wantErr: ErrInvalidModel},
		{name: "slice_ctrl_len_mismatch", step: operators.Step{Operator: "Slice"}, inputs: []*tensor.Tensor{f32, i64Vec1, i64Vec2}, limits: limits, wantErr: ErrInvalidModel},
		{name: "slice_count_gt_rank", step: operators.Step{Operator: "Slice"}, inputs: []*tensor.Tensor{f32, i64Vec3, i64Vec3}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_pads_non_int64", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, f32Vec(t)}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_pads_bad_rank", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_pads_odd_len", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec3}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_const_dtype_mismatch", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec4, i64Scalar}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_const_non_scalar", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec4, f32}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_axes_non_int64", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec2, nil, f32Vec(t)}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_axes_bad_rank", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec2, nil, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_axes_len_mismatch", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec4, nil, i64Vec1}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_axes_gt_rank", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, mustTensorI64(t, []int64{6}, make([]int64, 6)), nil, i64Vec3}, limits: limits, wantErr: ErrInvalidModel},
		{name: "pad_pads_len_mismatch", step: operators.Step{Operator: "Pad"}, inputs: []*tensor.Tensor{f32, i64Vec2}, limits: limits, wantErr: ErrInvalidModel},
		{name: "expand_shape_non_int64", step: operators.Step{Operator: "Expand"}, inputs: []*tensor.Tensor{f32, f32Vec(t)}, limits: limits, wantErr: ErrInvalidModel},
		{name: "expand_shape_bad_rank", step: operators.Step{Operator: "Expand"}, inputs: []*tensor.Tensor{f32, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "expand_rank_limit", step: operators.Step{Operator: "Expand"}, inputs: []*tensor.Tensor{f32, i64Vec3}, limits: Limits{MaxRank: 2, MaxDimension: 100, MaxTensorBytes: 1024}, wantErr: ErrLimit},
		{name: "trilu_rank_lt2", step: operators.Step{Operator: "Trilu"}, inputs: []*tensor.Tensor{i64Vec2}, limits: limits, wantErr: ErrInvalidModel},
		{name: "trilu_k_non_int64", step: operators.Step{Operator: "Trilu"}, inputs: []*tensor.Tensor{f32, f32Scalar}, limits: limits, wantErr: ErrInvalidModel},
		{name: "trilu_k_non_scalar", step: operators.Step{Operator: "Trilu"}, inputs: []*tensor.Tensor{f32, i64Vec1}, limits: limits, wantErr: ErrInvalidModel},
		{name: "squeeze11_rank_limit", step: operators.Step{Operator: "Squeeze", SchemaVersion: 11, Axes: []int64{0, 1, 2}, AxesSet: true}, inputs: []*tensor.Tensor{f32}, limits: limits, wantErr: ErrLimit},
		{name: "reshape_non_int64", step: operators.Step{Operator: "Reshape"}, inputs: []*tensor.Tensor{f32, f32Vec(t)}, limits: limits, wantErr: ErrInvalidModel},
		{name: "reshape_bad_rank", step: operators.Step{Operator: "Reshape"}, inputs: []*tensor.Tensor{f32, i64}, limits: limits, wantErr: ErrInvalidModel},
		{name: "reshape_rank_limit", step: operators.Step{Operator: "Reshape"}, inputs: []*tensor.Tensor{f32, i64Vec3}, limits: Limits{MaxRank: 2, MaxDimension: 100, MaxTensorBytes: 1024}, wantErr: ErrLimit},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err = newShapeCallWithExt(tt.step, tt.inputs, tt.extInputs, tt.limits); !errors.Is(err, tt.wantErr) {
				t.Fatalf("newShapeCallWithExt() = %v, want %v", err, tt.wantErr)
			}
		})
	}

	// newPreparedReshapeCall rejects invalid target constants.
	if got := newPreparedReshapeCall(context.Background(), operators.Step{Operator: "Reshape"}, []int64{2, 2}, Float32, nil, limits); got != nil {
		t.Fatal("expected nil on nil target")
	}

	// run() rejects extended output.
	extCastCall, err := newShapeCallWithExt(operators.Step{Operator: "Cast", CastTo: Bool}, []*tensor.Tensor{f32}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	if err = extCastCall.plan(context.Background()); err != nil {
		t.Fatal(err)
	}

	if _, err = extCastCall.run(context.Background(), nil); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("extCastCall.run() = %v, want ErrInvalidModel", err)
	}

	// ConstantOfShape zero-byte and fill=0 across all 5 dtypes.
	emptyShapeTensor := mustTensorI64(t, []int64{2}, []int64{0, 2})
	nonZeroShapeTensor := mustTensorI64(t, []int64{2}, []int64{2, 2})
	for _, dt := range []DataType{Bool, Int32, Float16, Float32, Int64} {
		for _, shapeT := range []*tensor.Tensor{emptyShapeTensor, nonZeroShapeTensor} {
			step := operators.Step{Operator: "ConstantOfShape", FillType: dt}
			c, cErr := newShapeCall(step, []*tensor.Tensor{shapeT}, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			if pErr := c.plan(context.Background()); pErr != nil {
				t.Fatal(pErr)
			}

			if _, _, rErr := c.runValue(context.Background(), nil); rErr != nil {
				t.Fatalf("ConstantOfShape(%v, %v) = %v", dt, shapeT.Shape(), rErr)
			}
		}
	}

	// Zero-byte Slice, Cast, Pad, Expand, Trilu across all 5 dtypes, plus scalar rank-0 Pad.
	emptyPads := mustTensorI64(t, []int64{0}, nil)
	expandZeroTarget := mustTensorI64(t, []int64{2}, []int64{0, 2})
	sliceStartZero := mustTensorI64(t, []int64{1}, []int64{0})
	sliceEndZero := mustTensorI64(t, []int64{1}, []int64{0})

	for _, tc := range []struct {
		name      string
		dt        DataType
		numZero   *tensor.Tensor
		numScalar *tensor.Tensor
		extZero   extValue
		extScalar extValue
	}{
		{name: "f32", dt: Float32, numZero: f32Zero, numScalar: f32Scalar},
		{name: "i64", dt: Int64, numZero: i64Zero, numScalar: i64Scalar},
		{name: "bool", dt: Bool, extZero: boolZero, extScalar: boolScalar},
		{name: "i32", dt: Int32, extZero: i32Zero, extScalar: i32Scalar},
		{name: "f16", dt: Float16, extZero: f16Zero, extScalar: f16Scalar},
	} {
		t.Run("zero_ops_"+tc.name, func(t *testing.T) {
			// Slice zero
			sc, sErr := newShapeCallWithExt(operators.Step{Operator: "Slice"}, []*tensor.Tensor{tc.numZero, sliceStartZero, sliceEndZero}, []extValue{tc.extZero, {}, {}}, limits)
			if sErr != nil {
				t.Fatal(sErr)
			}

			if err = sc.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, err = sc.runValue(context.Background(), nil); err != nil {
				t.Fatal(err)
			}

			// Cast zero -> Float32
			cc, cErr := newShapeCallWithExt(operators.Step{Operator: "Cast", CastTo: tc.dt}, []*tensor.Tensor{f32Zero}, nil, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			if err = cc.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, err = cc.runValue(context.Background(), nil); err != nil {
				t.Fatal(err)
			}

			// Pad zero
			pc, pErr := newShapeCallWithExt(operators.Step{Operator: "Pad", PadMode: "constant"}, []*tensor.Tensor{tc.numZero, mustTensorI64(t, []int64{4}, []int64{0, 0, 0, 0})}, []extValue{tc.extZero, {}}, limits)
			if pErr != nil {
				t.Fatal(pErr)
			}

			if err = pc.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, err = pc.runValue(context.Background(), nil); err != nil {
				t.Fatal(err)
			}

			// Pad rank-0 scalar
			ps, psErr := newShapeCallWithExt(operators.Step{Operator: "Pad", PadMode: "constant"}, []*tensor.Tensor{tc.numScalar, emptyPads}, []extValue{tc.extScalar, {}}, limits)
			if psErr != nil {
				t.Fatal(psErr)
			}

			if err = ps.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, err = ps.runValue(context.Background(), nil); err != nil {
				t.Fatal(err)
			}

			// Expand zero
			ec, eErr := newShapeCallWithExt(operators.Step{Operator: "Expand"}, []*tensor.Tensor{tc.numZero, expandZeroTarget}, []extValue{tc.extZero, {}}, limits)
			if eErr != nil {
				t.Fatal(eErr)
			}

			if err = ec.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, err = ec.runValue(context.Background(), nil); err != nil {
				t.Fatal(err)
			}

			// Trilu zero
			tcCall, tErr := newShapeCallWithExt(operators.Step{Operator: "Trilu", TriluUpper: true}, []*tensor.Tensor{tc.numZero}, []extValue{tc.extZero}, limits)
			if tErr != nil {
				t.Fatal(tErr)
			}

			if err = tcCall.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, err = tcCall.runValue(context.Background(), nil); err != nil {
				t.Fatal(err)
			}
		})
	}

	// Cancelled ctx checks across shape_call helpers.
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err = fillSlice(cancelled, 2, float32(1)); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = sliceCopy(cancelled, []float32{1, 2}, []int64{2}, []int64{1}, 1, []int64{0}, []int64{1}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = padCopy(cancelled, []float32{1, 2}, []int64{2}, []int64{4}, 4, []int64{1}, "constant", float32(0)); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = expandCopy(cancelled, []float32{1}, []int64{1}, []int64{2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = expandCopy(cancelled, []float32{1, 2}, []int64{2, 1}, []int64{2, 2}, 4); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = triluCopy(cancelled, []float32{1, 2, 3, 4}, []int64{2, 2}, true, 0); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = transposeSlice(cancelled, []int32{1, 2, 3, 4}, []int64{2, 2}, []int64{2, 2}, []int64{1, 0}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = gatherSlice(cancelled, []int32{1, 2}, []int64{2}, i64Vec1, []int64{1}, 0); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	if _, err = concatSlice(cancelled, [][]int32{{1}, {2}}, [][]int64{{1}, {1}}, []int64{2}, 0); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}

	// padSourceIndex edge & reflect coverage.
	if idx, ok := padSourceIndex(-1, 3, 0, "edge"); !ok || idx != 0 {
		t.Fatalf("edge low = (%d, %v)", idx, ok)
	}

	if idx, ok := padSourceIndex(4, 3, 0, "edge"); !ok || idx != 2 {
		t.Fatalf("edge high = (%d, %v)", idx, ok)
	}

	if idx, ok := padSourceIndex(math.MaxInt64-1, 3, -5, "edge"); !ok || idx != 2 {
		t.Fatalf("edge overflow clamp = (%d, %v)", idx, ok)
	}

	if idx, ok := padSourceIndex(3, 3, 0, "reflect"); !ok || idx != 1 {
		t.Fatalf("reflect size 3 = (%d, %v)", idx, ok)
	}
}

func f32Vec(t *testing.T) *tensor.Tensor {
	t.Helper()
	return mustTensorF32(t, []int64{2}, []float32{1, 2})
}

func TestNumericalAndShapeNonZeroFillAndBroadcastEdges(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	// HardSigmoid NaN, <=0, >=1, middle & HardSwish.
	hsCall, err := newNumericalCall(operators.Step{Operator: "HardSigmoid", Alpha: 0.2, Beta: 0.5}, []*tensor.Tensor{mustTensorF32(t, []int64{4}, []float32{float32(math.NaN()), -10, 10, 0})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	hsOut, err := hsCall.run(context.Background(), mustTensorF32(t, []int64{4}, make([]float32, 4)))
	if err != nil {
		t.Fatal(err)
	}

	hsVals, _ := hsOut.Float32Values()
	if !math.IsNaN(float64(hsVals[0])) || hsVals[1] != 0 || hsVals[2] != 1 || hsVals[3] != 0.5 {
		t.Fatalf("HardSigmoid = %v", hsVals)
	}

	// Variadic Min/Max across Float32 & Int32 with scalar and general broadcast.
	f32B1 := mustTensorF32(t, []int64{2, 1}, []float32{1, 10})
	f32B2 := mustTensorF32(t, []int64{1, 2}, []float32{5, 2})
	f32Sc := mustTensorF32(t, nil, []float32{3})
	for _, op := range []string{"Min", "Max"} {
		c, cErr := newNumericalCall(operators.Step{Operator: op}, []*tensor.Tensor{f32B1, f32B2, f32Sc}, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		if _, rErr := c.run(context.Background(), nil); rErr != nil {
			t.Fatal(rErr)
		}

		if _, rErr := c.run(cancelled, nil); !errors.Is(rErr, context.Canceled) {
			t.Fatal(rErr)
		}
	}

	i32B1 := extValue{int32s: newOwnedScalarTensor(Int32, []int64{2, 1}, []int32{1, 10})}
	i32B2 := extValue{int32s: newOwnedScalarTensor(Int32, []int64{1, 2}, []int32{5, 2})}
	i32Sc := extValue{int32s: newOwnedScalarTensor(Int32, nil, []int32{3})}
	for _, op := range []string{"Min", "Max"} {
		c, cErr := newNumericalCallWithExt(operators.Step{Operator: op}, []*tensor.Tensor{nil, nil, nil}, []extValue{i32B1, i32B2, i32Sc}, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		if _, _, rErr := c.runValue(context.Background(), nil); rErr != nil {
			t.Fatal(rErr)
		}

		if _, _, rErr := c.runValue(cancelled, nil); !errors.Is(rErr, context.Canceled) {
			t.Fatal(rErr)
		}
	}

	// Non-zero ConstantOfShape fills for all 5 dtypes.
	shape2x2 := mustTensorI64(t, []int64{2}, []int64{2, 2})
	for _, step := range []operators.Step{
		{Operator: "ConstantOfShape", FillType: Bool, FillBool: true},
		{Operator: "ConstantOfShape", FillType: Int32, FillInt32: 7},
		{Operator: "ConstantOfShape", FillType: Float16, FillFloat16: 0x3c00},
		{Operator: "ConstantOfShape", FillType: Float32, FillFloat32: 2.5},
		{Operator: "ConstantOfShape", FillType: Int64, FillInt64: 9},
	} {
		c, cErr := newShapeCall(step, []*tensor.Tensor{shape2x2}, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		if err = c.plan(context.Background()); err != nil {
			t.Fatal(err)
		}

		if _, _, rErr := c.runValue(context.Background(), nil); rErr != nil {
			t.Fatalf("ConstantOfShape(%v) = %v", step.FillType, rErr)
		}

		if _, _, rErr := c.runValue(cancelled, nil); !errors.Is(rErr, context.Canceled) {
			t.Fatalf("ConstantOfShape(%v, cancelled) = %v", step.FillType, rErr)
		}
	}

	// Trilu upper/lower with k=1 and k=-1.
	f32Mat := mustTensorF32(t, []int64{3, 3}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9})
	for _, tc := range []struct {
		upper bool
		k     int64
	}{
		{upper: true, k: 1},
		{upper: false, k: -1},
	} {
		c, cErr := newShapeCall(operators.Step{Operator: "Trilu", TriluUpper: tc.upper}, []*tensor.Tensor{f32Mat, mustTensorI64(t, nil, []int64{tc.k})}, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		if err = c.plan(context.Background()); err != nil {
			t.Fatal(err)
		}

		if _, _, rErr := c.runValue(context.Background(), nil); rErr != nil {
			t.Fatalf("Trilu(%v, %d) = %v", tc.upper, tc.k, rErr)
		}
	}

	// Range cancelled.
	rngCall, err := newNumericalCall(operators.Step{Operator: "Range"}, []*tensor.Tensor{mustTensorF32(t, nil, []float32{0}), mustTensorF32(t, nil, []float32{5}), mustTensorF32(t, nil, []float32{1})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = rngCall.runRange(cancelled, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("runRange(cancelled) = %v", err)
	}

	rngICall, err := newNumericalCall(operators.Step{Operator: "Range"}, []*tensor.Tensor{mustTensorI64(t, nil, []int64{0}), mustTensorI64(t, nil, []int64{5}), mustTensorI64(t, nil, []int64{1})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = rngICall.runRange(cancelled, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("runRange int64(cancelled) = %v", err)
	}

	// Reduce cancelled.
	redF, err := newNumericalCall(operators.Step{Operator: "ReduceMax", SchemaVersion: 11, Axes: []int64{0}}, []*tensor.Tensor{mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = redF.runReduceFloat32(cancelled, []int64{2, 2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("runReduceFloat32(cancelled) = %v", err)
	}

	redFTrail, err := newNumericalCall(operators.Step{Operator: "ReduceMax", SchemaVersion: 11, Axes: []int64{1}}, []*tensor.Tensor{mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = redFTrail.runReduceFloat32(cancelled, []int64{2, 2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("runReduceFloat32 trailing(cancelled) = %v", err)
	}

	redMeanTrail, err := newNumericalCall(operators.Step{Operator: "ReduceMean", SchemaVersion: 11, Axes: []int64{1}}, []*tensor.Tensor{mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = redMeanTrail.runReduceFloat32(cancelled, []int64{2, 2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("runReduceFloat32 mean trailing(cancelled) = %v", err)
	}

	redI, err := newNumericalCall(operators.Step{Operator: "ReduceSum", SchemaVersion: 11, Axes: []int64{1}}, []*tensor.Tensor{mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = redI.runReduceInt64(cancelled, []int64{2, 2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("runReduceInt64(cancelled) = %v", err)
	}

	redIMax, err := newNumericalCall(operators.Step{Operator: "ReduceMax", SchemaVersion: 11, Axes: []int64{1}}, []*tensor.Tensor{mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})}, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, err = redIMax.runReduceInt64(cancelled, []int64{2, 2}, 2); !errors.Is(err, context.Canceled) {
		t.Fatalf("runReduceInt64 max(cancelled) = %v", err)
	}
}

func TestShapeCallExtendedTriluGatherConcatAndPlanEdges(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()

	boolExt := extValue{bools: newOwnedBoolTensor([]int64{2, 2}, []bool{true, false, true, false})}
	i32Ext := extValue{int32s: newOwnedScalarTensor(Int32, []int64{2, 2}, []int32{1, 2, 3, 4})}
	f16Ext := extValue{float16s: newOwnedScalarTensor(Float16, []int64{2, 2}, []uint16{0x3c00, 0x4000, 0x4200, 0x4400})}
	i64Mat := mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})

	// Non-zero Trilu across Int64, Int32, Float16, Bool + cancelled ctx.
	for _, tc := range []struct {
		name string
		in   *tensor.Tensor
		ext  extValue
	}{
		{name: "i64", in: i64Mat},
		{name: "i32", ext: i32Ext},
		{name: "f16", ext: f16Ext},
		{name: "bool", ext: boolExt},
	} {
		t.Run("trilu_nonzero_"+tc.name, func(t *testing.T) {
			c, cErr := newShapeCallWithExt(operators.Step{Operator: "Trilu", TriluUpper: true}, []*tensor.Tensor{tc.in}, []extValue{tc.ext}, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			if err = c.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, rErr := c.runValue(context.Background(), nil); rErr != nil {
				t.Fatal(rErr)
			}

			if _, _, rErr := c.runTrilu(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}
		})
	}

	// Extended Gather: negative index, zero elements, out-of-bounds, bad axis.
	idxNeg := mustTensorI64(t, []int64{1}, []int64{-1})
	idxZero := mustTensorI64(t, []int64{0}, nil)
	idxOOB := mustTensorI64(t, []int64{1}, []int64{9})
	if out, gErr := gatherSlice(context.Background(), i32Ext.int32s.values, i32Ext.int32s.shape, idxNeg, []int64{1, 2}, 0); gErr != nil || !slices.Equal(out, []int32{3, 4}) {
		t.Fatalf("gatherSlice neg = (%v, %v)", out, gErr)
	}

	if out, gErr := gatherSlice(context.Background(), i32Ext.int32s.values, i32Ext.int32s.shape, idxZero, []int64{0, 2}, 0); gErr != nil || len(out) != 0 {
		t.Fatalf("gatherSlice zero = (%v, %v)", out, gErr)
	}

	if _, gErr := gatherSlice(context.Background(), i32Ext.int32s.values, i32Ext.int32s.shape, idxOOB, []int64{1, 2}, 0); !errors.Is(gErr, ErrInvalidModel) {
		t.Fatalf("gatherSlice OOB = %v", gErr)
	}

	if _, gErr := gatherSlice(context.Background(), i32Ext.int32s.values, i32Ext.int32s.shape, idxNeg, []int64{1, 2}, 5); !errors.Is(gErr, ErrInvalidModel) {
		t.Fatalf("gatherSlice bad axis = %v", gErr)
	}

	// Extended Concat with empty chunk + bad axis + zero output.
	if out, cErr := concatSlice(context.Background(), [][]int32{{}, {1, 2}}, [][]int64{{0, 2}, {1, 2}}, []int64{1, 2}, 0); cErr != nil || !slices.Equal(out, []int32{1, 2}) {
		t.Fatalf("concatSlice with empty chunk = (%v, %v)", out, cErr)
	}

	if out, cErr := concatSlice(context.Background(), [][]int32{{}, {}}, [][]int64{{0, 2}, {0, 2}}, []int64{0, 2}, 0); cErr != nil || len(out) != 0 {
		t.Fatalf("concatSlice zero = (%v, %v)", out, cErr)
	}

	if _, cErr := concatSlice(context.Background(), [][]int32{{1, 2}}, [][]int64{{1, 2}}, []int64{1, 2}, 5); !errors.Is(cErr, ErrInvalidModel) {
		t.Fatalf("concatSlice bad axis = %v", cErr)
	}

	// Extended Transpose zero-length & unsupported runExtShapeSlice op.
	if out, tErr := transposeSlice[int32](context.Background(), nil, []int64{0, 2}, []int64{2, 0}, []int64{1, 0}); tErr != nil || len(out) != 0 {
		t.Fatalf("transposeSlice zero = (%v, %v)", out, tErr)
	}

	if _, rErr := runExtShapeSlice(context.Background(), "BadOp", [][]int32{{1}}, [][]int64{{1}}, nil, []int64{1}, nil, 0); !errors.Is(rErr, ErrUnsupported) {
		t.Fatalf("runExtShapeSlice BadOp = %v", rErr)
	}

	// planShape validation errors: Concat dtype mismatch, ConstantOfShape negative dim, Slice step=0, output limits.
	concatMismatch, _ := newShapeCallWithExt(operators.Step{Operator: "Concat", Axis: 0}, []*tensor.Tensor{i64Mat, mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})}, nil, limits)
	if err = concatMismatch.plan(context.Background()); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("Concat dtype mismatch = %v", err)
	}

	negCOS, _ := newShapeCall(operators.Step{Operator: "ConstantOfShape", FillType: Float32}, []*tensor.Tensor{mustTensorI64(t, []int64{1}, []int64{-1})}, limits)
	if err = negCOS.plan(context.Background()); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("ConstantOfShape negative dim = %v", err)
	}

	step0Slice, _ := newShapeCall(operators.Step{Operator: "Slice"}, []*tensor.Tensor{i64Mat, mustTensorI64(t, []int64{1}, []int64{0}), mustTensorI64(t, []int64{1}, []int64{1}), mustTensorI64(t, []int64{1}, []int64{0}), mustTensorI64(t, []int64{1}, []int64{0})}, limits)
	if err = step0Slice.plan(context.Background()); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("Slice step=0 = %v", err)
	}

	tinyLimits := limits
	tinyLimits.MaxRank = 1
	rankLimitCall, _ := newShapeCall(operators.Step{Operator: "Cast", CastTo: Int64}, []*tensor.Tensor{i64Mat}, tinyLimits)
	if err = rankLimitCall.plan(context.Background()); !errors.Is(err, ErrLimit) {
		t.Fatalf("Cast rank limit = %v", err)
	}

	tinyLimits = limits
	tinyLimits.MaxDimension = 1
	dimLimitCall, _ := newShapeCall(operators.Step{Operator: "Cast", CastTo: Int64}, []*tensor.Tensor{i64Mat}, tinyLimits)
	if err = dimLimitCall.plan(context.Background()); !errors.Is(err, ErrLimit) {
		t.Fatalf("Cast dim limit = %v", err)
	}

	tinyLimits = limits
	tinyLimits.MaxTensorBytes = 4
	bytesLimitCall, _ := newShapeCall(operators.Step{Operator: "Cast", CastTo: Int64}, []*tensor.Tensor{i64Mat}, tinyLimits)
	if err = bytesLimitCall.plan(context.Background()); !errors.Is(err, ErrLimit) {
		t.Fatalf("Cast bytes limit = %v", err)
	}

	// Non-zero Slice on Bool, Int32, Float16 & Cast cancelled.
	for _, tc := range []struct {
		name string
		ext  extValue
	}{
		{name: "bool", ext: boolExt},
		{name: "i32", ext: i32Ext},
		{name: "f16", ext: f16Ext},
	} {
		t.Run("slice_ext_"+tc.name, func(t *testing.T) {
			c, cErr := newShapeCallWithExt(operators.Step{Operator: "Slice"}, []*tensor.Tensor{nil, mustTensorI64(t, []int64{1}, []int64{0}), mustTensorI64(t, []int64{1}, []int64{1})}, []extValue{tc.ext, {}, {}}, limits)
			if cErr != nil {
				t.Fatal(cErr)
			}

			if err = c.plan(context.Background()); err != nil {
				t.Fatal(err)
			}

			if _, _, rErr := c.runValue(context.Background(), nil); rErr != nil {
				t.Fatal(rErr)
			}

			if _, _, rErr := c.runSlice(cancelled); !errors.Is(rErr, context.Canceled) {
				t.Fatal(rErr)
			}
		})
	}
}
