package onnx

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/operators"
)

func TestTopKOperatorAndEdgeCases(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	// Deterministic smaller-original-index-first tie-breaking, largest=1 and largest=0, negative axis.
	x := mustTensorF32(t, []int64{2, 5}, []float32{
		1, 5, 3, 5, 2,
		4, 4, 4, 1, 9,
	})
	k := mustTensorI64(t, []int64{1}, []int64{3})

	t.Run("largest_true_negative_axis_tiebreak", func(t *testing.T) {
		step := operators.Step{Operator: "TopK", Axis: -1, TopKLargest: true, TopKSorted: true}
		call, cErr := newTopKCall(step, []*tensor.Tensor{x, k}, nil, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		vals, _, idxs, rErr := call.run(context.Background())
		if rErr != nil {
			t.Fatal(rErr)
		}

		gotVals, _ := vals.Float32Values()
		gotIdxs, _ := idxs.Int64Values()
		wantVals := []float32{5, 5, 3, 9, 4, 4}
		wantIdxs := []int64{1, 3, 2, 4, 0, 1}
		if !slices.Equal(gotVals, wantVals) || !slices.Equal(gotIdxs, wantIdxs) {
			t.Fatalf("got vals=%v idxs=%v, want vals=%v idxs=%v", gotVals, gotIdxs, wantVals, wantIdxs)
		}
	})

	t.Run("largest_false_scalar_k", func(t *testing.T) {
		kScalar := mustTensorI64(t, nil, []int64{2})
		step := operators.Step{Operator: "TopK", Axis: 1, TopKLargest: false, TopKSorted: true}
		call, cErr := newTopKCall(step, []*tensor.Tensor{x, kScalar}, nil, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		vals, _, idxs, rErr := call.run(context.Background())
		if rErr != nil {
			t.Fatal(rErr)
		}

		gotVals, _ := vals.Float32Values()
		gotIdxs, _ := idxs.Int64Values()
		wantVals := []float32{1, 2, 1, 4}
		wantIdxs := []int64{0, 4, 3, 0}
		if !slices.Equal(gotVals, wantVals) || !slices.Equal(gotIdxs, wantIdxs) {
			t.Fatalf("got vals=%v idxs=%v, want vals=%v idxs=%v", gotVals, gotIdxs, wantVals, wantIdxs)
		}
	})

	t.Run("zero_k_and_ext_dtypes", func(t *testing.T) {
		kZero := mustTensorI64(t, []int64{1}, []int64{0})
		step := operators.Step{Operator: "TopK", Axis: 1, TopKLargest: true}
		call, cErr := newTopKCall(step, []*tensor.Tensor{x, kZero}, nil, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		vals, _, idxs, rErr := call.run(context.Background())
		if rErr != nil || !slices.Equal(vals.Shape(), []int64{2, 0}) || !slices.Equal(idxs.Shape(), []int64{2, 0}) {
			t.Fatalf("zero-k = (%v, %v, %v)", vals, idxs, rErr)
		}

		// Int64
		xi := mustTensorI64(t, []int64{4}, []int64{10, 20, 20, 5})
		k2 := mustTensorI64(t, []int64{1}, []int64{2})
		callI, cErr := newTopKCall(operators.Step{Operator: "TopK", Axis: 0, TopKLargest: true}, []*tensor.Tensor{xi, k2}, nil, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		vI, _, iI, rErr := callI.run(context.Background())
		if rErr != nil {
			t.Fatal(rErr)
		}

		gv, _ := vI.Int64Values()
		gi, _ := iI.Int64Values()
		if !slices.Equal(gv, []int64{20, 20}) || !slices.Equal(gi, []int64{1, 2}) {
			t.Fatalf("int64 TopK = %v, %v", gv, gi)
		}

		// Float16
		ext := []extValue{{float16s: newOwnedScalarTensor(Float16, []int64{3}, []uint16{float32ToFloat16(1), float32ToFloat16(3), float32ToFloat16(3)})}, {}}
		callH, cErr := newTopKCall(operators.Step{Operator: "TopK", Axis: 0, TopKLargest: true}, []*tensor.Tensor{nil, k2}, ext, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		_, vH, iH, rErr := callH.run(context.Background())
		if rErr != nil {
			t.Fatal(rErr)
		}

		gi, _ = iH.Int64Values()
		if len(vH.float16s.values) != 2 || !slices.Equal(gi, []int64{1, 2}) {
			t.Fatalf("fp16 TopK = %v, %v", vH.float16s.values, gi)
		}

		// Int32, Int8, Uint8
		for _, tc := range []extValue{
			{int32s: newOwnedScalarTensor(Int32, []int64{3}, []int32{5, 9, 9})},
			{int8s: newOwnedScalarTensor(Int8, []int64{3}, []int8{-2, 4, 4})},
			{uint8s: newOwnedScalarTensor(Uint8, []int64{3}, []uint8{1, 7, 7})},
		} {
			c, err := newTopKCall(operators.Step{Operator: "TopK", Axis: 0, TopKLargest: true}, []*tensor.Tensor{nil, k2}, []extValue{tc, {}}, limits)
			if err != nil {
				t.Fatal(err)
			}

			_, ev, ei, err := c.run(context.Background())
			if err != nil || ev.isZero() || ei == nil {
				t.Fatalf("ext TopK failed: %v", err)
			}
		}

		// Error: k > dim
		kBig := mustTensorI64(t, []int64{1}, []int64{99})
		if _, err := newTopKCall(step, []*tensor.Tensor{x, kBig}, nil, limits); err == nil {
			t.Fatal("expected error for k > dim")
		}
	})
}

func TestGatherElementsOperatorAndEdgeCases(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	data := mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	// Negative index wrapping: -1 -> 2, -2 -> 1
	indices := mustTensorI64(t, []int64{2, 2}, []int64{2, -3, -1, 0})

	call, err := newGatherElementsCall(operators.Step{Operator: "GatherElements", Axis: -1}, []*tensor.Tensor{data, indices}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	out, _, err := call.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	got, _ := out.Float32Values()
	want := []float32{3, 1, 6, 4}
	if !slices.Equal(got, want) {
		t.Fatalf("GatherElements got %v, want %v", got, want)
	}

	// Out-of-bounds index error.
	badIdx := mustTensorI64(t, []int64{2, 1}, []int64{5, 0})
	callBad, err := newGatherElementsCall(operators.Step{Operator: "GatherElements", Axis: 1}, []*tensor.Tensor{data, badIdx}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	if _, _, err = callBad.run(context.Background()); err == nil {
		t.Fatal("expected out-of-bounds error")
	}

	// Int32 indices + Bool/Int32/Float16/Int8/Uint8 data.
	idx32 := extValue{int32s: newOwnedScalarTensor(Int32, []int64{1, 2}, []int32{-1, 0})}
	for _, dExt := range []extValue{
		{bools: newOwnedBoolTensor([]int64{1, 3}, []bool{false, true, false})},
		{int32s: newOwnedScalarTensor(Int32, []int64{1, 3}, []int32{1, 2, 3})},
		{float16s: newOwnedScalarTensor(Float16, []int64{1, 3}, []uint16{1, 2, 3})},
		{int8s: newOwnedScalarTensor(Int8, []int64{1, 3}, []int8{1, 2, 3})},
		{uint8s: newOwnedScalarTensor(Uint8, []int64{1, 3}, []uint8{1, 2, 3})},
	} {
		c, cErr := newGatherElementsCall(operators.Step{Operator: "GatherElements", Axis: 1}, []*tensor.Tensor{nil, nil}, []extValue{dExt, idx32}, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		_, eOut, rErr := c.run(context.Background())
		if rErr != nil || eOut.isZero() {
			t.Fatalf("GatherElements ext failed: %v", rErr)
		}
	}

	// Zero-extent output.
	emptyIdx := mustTensorI64(t, []int64{2, 0}, nil)
	callEmpty, err := newGatherElementsCall(operators.Step{Operator: "GatherElements", Axis: 1}, []*tensor.Tensor{data, emptyIdx}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	outEmpty, _, err := callEmpty.run(context.Background())
	if err != nil || !slices.Equal(outEmpty.Shape(), []int64{2, 0}) {
		t.Fatalf("empty GatherElements = (%v, %v)", outEmpty, err)
	}
}

func TestGridSampleOperatorAndModes(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	// 1x1x2x2 input: [[1, 2], [3, 4]]
	x := mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})

	// Test align_corners=0 exact formula: ix = ((x+1)*W - 1)*0.5
	// For x=0, y=0 with W=2, H=2: ix=0.5, iy=0.5 -> average = 2.5.
	// For x=-1.0, y=-1.0 with W=2, H=2: ix=-0.5, iy=-0.5 -> partial OOB!
	// Only SE corner (0,0)=1 is in-bounds with weight (0.5)*(0.5)=0.25 -> 0.25!
	grid := mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{
		0.0, 0.0,
		-1.0, -1.0,
	})

	runGS := func(mode, pad string, align bool, g *tensor.Tensor) []float32 {
		t.Helper()
		step := operators.Step{
			Operator:               "GridSample",
			GridSampleMode:         mode,
			GridSamplePaddingMode:  pad,
			GridSampleAlignCorners: align,
		}
		call, cErr := newGridSampleCall(step, []*tensor.Tensor{x, g}, nil, limits)
		if cErr != nil {
			t.Fatal(cErr)
		}

		out, _, rErr := call.run(context.Background())
		if rErr != nil {
			t.Fatal(rErr)
		}

		vals, _ := out.Float32Values()
		return vals
	}

	// Bilinear, zeros, align_corners=0 (including partial OOB!)
	got := runGS("bilinear", "zeros", false, grid)
	if math.Abs(float64(got[0]-2.5)) > 1e-6 || math.Abs(float64(got[1]-0.25)) > 1e-6 {
		t.Fatalf("bilinear zeros align=0 got %v, want [2.5, 0.25]", got)
	}

	// Opset-20 "linear" alias equals "bilinear".
	gotLin := runGS("linear", "zeros", false, grid)
	if !slices.Equal(got, gotLin) {
		t.Fatalf("linear %v != bilinear %v", gotLin, got)
	}

	// Bilinear, border, align_corners=0: (-0.5, -0.5) clamps all 4 corners to (0,0)=1.0.
	gotBorder := runGS("bilinear", "border", false, grid)
	if math.Abs(float64(gotBorder[1]-1.0)) > 1e-6 {
		t.Fatalf("bilinear border align=0 got %v, want second=1.0", gotBorder)
	}

	// Bilinear, reflection, align_corners=1: (-1, -1) -> (0, 0) = 1.0, (1, 1) -> (1, 1) = 4.0.
	gridCorners := mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{
		-1.0, -1.0,
		1.0, 1.0,
	})
	gotRef := runGS("bilinear", "reflection", true, gridCorners)
	if math.Abs(float64(gotRef[0]-1.0)) > 1e-6 || math.Abs(float64(gotRef[1]-4.0)) > 1e-6 {
		t.Fatalf("bilinear reflection align=1 got %v, want [1, 4]", gotRef)
	}

	// Nearest mode.
	gotNear := runGS("nearest", "border", true, gridCorners)
	if gotNear[0] != 1.0 || gotNear[1] != 4.0 {
		t.Fatalf("nearest got %v, want [1, 4]", gotNear)
	}

	// Bicubic mode (zeros and reflection).
	gotBicubicZ := runGS("bicubic", "zeros", false, grid)
	gotBicubicR := runGS("bicubic", "reflection", false, grid)
	if math.IsNaN(float64(gotBicubicZ[0])) || math.IsNaN(float64(gotBicubicR[0])) {
		t.Fatalf("bicubic produced NaN: zeros=%v refl=%v", gotBicubicZ, gotBicubicR)
	}

	// Float16 GridSample.
	xH := extValue{float16s: newOwnedScalarTensor(Float16, []int64{1, 1, 2, 2}, []uint16{float32ToFloat16(1), float32ToFloat16(2), float32ToFloat16(3), float32ToFloat16(4)})}
	gH := extValue{float16s: newOwnedScalarTensor(Float16, []int64{1, 1, 1, 2}, []uint16{float32ToFloat16(0), float32ToFloat16(0)})}
	cH, err := newGridSampleCall(operators.Step{Operator: "GridSample", GridSampleMode: "bilinear", GridSamplePaddingMode: "zeros"}, []*tensor.Tensor{nil, nil}, []extValue{xH, gH}, limits)
	if err != nil {
		t.Fatal(err)
	}

	_, eOut, err := cH.run(context.Background())
	if err != nil || math.Abs(float64(float16ToFloat32(eOut.float16s.values[0])-2.5)) > 1e-2 {
		t.Fatalf("float16 GridSample = (%v, %v)", eOut, err)
	}
}

func TestEinsumOperatorAndEquations(t *testing.T) {
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	// 1. Whitespace-tolerant "bchw, bnc -> bnhw".
	a := mustTensorF32(t, []int64{1, 2, 2, 2}, []float32{
		1, 2, 3, 4, // c=0
		5, 6, 7, 8, // c=1
	})
	b := mustTensorF32(t, []int64{1, 3, 2}, []float32{
		1, 0, // n=0 -> copy c=0
		0, 1, // n=1 -> copy c=1
		1, 1, // n=2 -> c=0 + c=1
	})
	call, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: " bchw , bnc -> bnhw "}, []*tensor.Tensor{a, b}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	out, _, err := call.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	got, _ := out.Float32Values()
	want := []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		6, 8, 10, 12,
	}
	if !slices.Equal(out.Shape(), []int64{1, 3, 2, 2}) || !slices.Equal(got, want) {
		t.Fatalf("Einsum bchw,bnc->bnhw got %v %v, want %v", out.Shape(), got, want)
	}

	// 2. Implicit output (sorted unique labels): "ij,jk" -> "ik".
	m1 := mustTensorF32(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	m2 := mustTensorF32(t, []int64{2, 2}, []float32{5, 6, 7, 8})
	cImp, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij,jk"}, []*tensor.Tensor{m1, m2}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	oImp, _, err := cImp.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	gImp, _ := oImp.Float32Values()
	if !slices.Equal(gImp, []float32{19, 22, 43, 50}) {
		t.Fatalf("implicit Einsum ij,jk got %v", gImp)
	}

	// 3. 1-input trace: "ii->" -> scalar sum of diagonal.
	cTr, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ii->"}, []*tensor.Tensor{m1}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	oTr, _, err := cTr.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	gTr, _ := oTr.Float32Values()
	if !slices.Equal(gTr, []float32{5}) {
		t.Fatalf("trace Einsum ii-> got %v, want [5]", gTr)
	}

	// 4. 1-input transpose: "ij->ji".
	cTrans, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->ji"}, []*tensor.Tensor{m1}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	oTrans, _, err := cTrans.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	gTrans, _ := oTrans.Float32Values()
	if !slices.Equal(gTrans, []float32{1, 3, 2, 4}) {
		t.Fatalf("transpose Einsum got %v", gTrans)
	}

	// 5. Int64 & Int32 & Float16 Einsum.
	mi := mustTensorI64(t, []int64{2, 2}, []int64{1, 2, 3, 4})
	ci, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->"}, []*tensor.Tensor{mi}, nil, limits)
	if err != nil {
		t.Fatal(err)
	}

	oi, _, err := ci.run(context.Background())
	if err != nil {
		t.Fatal(err)
	}

	gi, _ := oi.Int64Values()
	if !slices.Equal(gi, []int64{10}) {
		t.Fatalf("int64 Einsum got %v", gi)
	}
}
