package onnx

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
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

func TestRFDTROpsEndToEndModelsAndErrors(t *testing.T) {
	runModel := func(t *testing.T, model *onnxpb.ModelProto, inputs map[string]*Tensor) map[string]*Tensor {
		t.Helper()
		raw, err := proto.Marshal(model)
		if err != nil {
			t.Fatal(err)
		}

		m, err := LoadBytes(context.Background(), raw, Options{})
		if err != nil {
			t.Fatal(err)
		}

		s, err := m.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = s.Close() }()

		outs, err := s.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		res := make(map[string]*Tensor, len(outs))
		for _, o := range outs {
			res[o.Name] = o.Tensor
		}

		return res
	}

	wrapF32 := func(t *testing.T, shape []int64, vals []float32) *Tensor {
		t.Helper()
		out, err := NewFloat32(shape, vals)
		if err != nil {
			t.Fatal(err)
		}

		return out
	}

	wrapI64 := func(t *testing.T, shape []int64, vals []int64) *Tensor {
		t.Helper()
		out, err := NewInt64(shape, vals)
		if err != nil {
			t.Fatal(err)
		}

		return out
	}

	// End-to-end TopK + GatherElements + GridSample + Einsum (float32).
	f32 := int32(onnxpb.TensorProto_FLOAT)
	i64 := int32(onnxpb.TensorProto_INT64)
	intAttr := onnxpb.AttributeProto_INT
	strAttr := onnxpb.AttributeProto_STRING
	t.Run("end_to_end_topk", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("topk_e2e"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f32, []int64{2, 4})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("vals", f32, []int64{2, 2}), ifValueInfo("idxs", i64, []int64{2, 2})},
				Initializer: []*onnxpb.TensorProto{
					int64Init("k", []int64{1}, []int64{2}),
				},
				Node: []*onnxpb.NodeProto{{
					OpType:    proto.String("TopK"),
					Input:     []string{"x", "k"},
					Output:    []string{"vals", "idxs"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(-1)}},
				}},
			},
		}
		outs := runModel(t, model, map[string]*Tensor{
			"x": wrapF32(t, []int64{2, 4}, []float32{1, 5, 3, 4, 9, 2, 7, 8}),
		})
		gv, _ := outs["vals"].Float32Values()
		gi, _ := outs["idxs"].Int64Values()
		if !slices.Equal(gv, []float32{5, 4, 9, 8}) || !slices.Equal(gi, []int64{1, 3, 0, 3}) {
			t.Fatalf("e2e TopK = (%v, %v)", gv, gi)
		}
	})

	t.Run("end_to_end_gather_elements", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ge_e2e"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f32, []int64{2, 3}), ifValueInfo("idx", i64, []int64{2, 2})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f32, []int64{2, 2})},
				Node: []*onnxpb.NodeProto{{
					OpType:    proto.String("GatherElements"),
					Input:     []string{"x", "idx"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)}},
				}},
			},
		}
		outs := runModel(t, model, map[string]*Tensor{
			"x":   wrapF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			"idx": wrapI64(t, []int64{2, 2}, []int64{2, 0, 1, -1}),
		})
		got, _ := outs["y"].Float32Values()
		if !slices.Equal(got, []float32{3, 1, 5, 6}) {
			t.Fatalf("e2e GatherElements = %v", got)
		}
	})

	t.Run("end_to_end_grid_sample", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("gs_e2e"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f32, []int64{1, 1, 2, 2}), ifValueInfo("grid", f32, []int64{1, 1, 1, 2})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f32, []int64{1, 1, 1, 1})},
				Node: []*onnxpb.NodeProto{{
					OpType: proto.String("GridSample"),
					Input:  []string{"x", "grid"},
					Output: []string{"y"},
				}},
			},
		}
		outs := runModel(t, model, map[string]*Tensor{
			"x":    wrapF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4}),
			"grid": wrapF32(t, []int64{1, 1, 1, 2}, []float32{0, 0}),
		})
		got, _ := outs["y"].Float32Values()
		if math.Abs(float64(got[0]-2.5)) > 1e-6 {
			t.Fatalf("e2e GridSample = %v, want [2.5]", got)
		}
	})

	t.Run("end_to_end_einsum", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("einsum_e2e"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("a", f32, []int64{2, 2}), ifValueInfo("b", f32, []int64{2, 2})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f32, []int64{2, 2})},
				Node: []*onnxpb.NodeProto{{
					OpType:    proto.String("Einsum"),
					Input:     []string{"a", "b"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("equation"), Type: &strAttr, S: []byte("ij,jk->ik")}},
				}},
			},
		}
		outs := runModel(t, model, map[string]*Tensor{
			"a": wrapF32(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
			"b": wrapF32(t, []int64{2, 2}, []float32{5, 6, 7, 8}),
		})
		got, _ := outs["y"].Float32Values()
		if !slices.Equal(got, []float32{19, 22, 43, 50}) {
			t.Fatalf("e2e Einsum = %v", got)
		}
	})

	// Extra error/branch checks for *_call.go constructors.
	limits, err := (Limits{}).normalized()
	if err != nil {
		t.Fatal(err)
	}

	x := mustTensorF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	k := mustTensorI64(t, []int64{1}, []int64{2})
	if _, err := newTopKCall(operators.Step{Operator: "TopK"}, []*tensor.Tensor{x}, nil, limits); err == nil {
		t.Error("expected TopK arity error")
	}
	if _, err := newTopKCall(operators.Step{Operator: "TopK"}, []*tensor.Tensor{nil, k}, nil, limits); err == nil {
		t.Error("expected TopK nil input error")
	}
	if _, err := newTopKCall(operators.Step{Operator: "TopK"}, []*tensor.Tensor{x, nil}, nil, limits); err == nil {
		t.Error("expected TopK nil k error")
	}
	if _, err := newTopKCall(operators.Step{Operator: "TopK"}, []*tensor.Tensor{x, mustTensorF32(t, []int64{1}, []float32{1})}, nil, limits); err == nil {
		t.Error("expected TopK non-int64 k error")
	}
	if _, err := newTopKCall(operators.Step{Operator: "TopK"}, []*tensor.Tensor{x, mustTensorI64(t, []int64{2}, []int64{1, 2})}, nil, limits); err == nil {
		t.Error("expected TopK multi-k error")
	}
	if _, err := newTopKCall(operators.Step{Operator: "TopK", Axis: 9}, []*tensor.Tensor{x, k}, nil, limits); err == nil {
		t.Error("expected TopK axis error")
	}

	if _, err := newGatherElementsCall(operators.Step{Operator: "GatherElements"}, []*tensor.Tensor{x}, nil, limits); err == nil {
		t.Error("expected GatherElements arity error")
	}
	if _, err := newGatherElementsCall(operators.Step{Operator: "GatherElements"}, []*tensor.Tensor{nil, k}, nil, limits); err == nil {
		t.Error("expected GatherElements nil data error")
	}
	if _, err := newGatherElementsCall(operators.Step{Operator: "GatherElements"}, []*tensor.Tensor{x, nil}, nil, limits); err == nil {
		t.Error("expected GatherElements nil indices error")
	}
	if _, err := newGatherElementsCall(operators.Step{Operator: "GatherElements"}, []*tensor.Tensor{x, x}, nil, limits); err == nil {
		t.Error("expected GatherElements bad indices dtype error")
	}
	if _, err := newGatherElementsCall(operators.Step{Operator: "GatherElements"}, []*tensor.Tensor{x, k}, nil, limits); err == nil {
		t.Error("expected GatherElements rank mismatch error")
	}

	g4 := mustTensorF32(t, []int64{1, 1, 1, 2}, []float32{0, 0})
	x4 := mustTensorF32(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})
	if _, err := newGridSampleCall(operators.Step{Operator: "GridSample"}, []*tensor.Tensor{x4}, nil, limits); err == nil {
		t.Error("expected GridSample arity error")
	}
	if _, err := newGridSampleCall(operators.Step{Operator: "GridSample"}, []*tensor.Tensor{nil, g4}, nil, limits); err == nil {
		t.Error("expected GridSample nil X error")
	}
	if _, err := newGridSampleCall(operators.Step{Operator: "GridSample"}, []*tensor.Tensor{x4, nil}, nil, limits); err == nil {
		t.Error("expected GridSample nil grid error")
	}
	if _, err := newGridSampleCall(operators.Step{Operator: "GridSample"}, []*tensor.Tensor{x4, mustTensorI64(t, []int64{1, 1, 1, 2}, []int64{0, 0})}, nil, limits); err == nil {
		t.Error("expected GridSample dtype mismatch error")
	}

	// Int32 Einsum + Float16 Einsum + error paths.
	e32 := []extValue{{int32s: newOwnedScalarTensor(Int32, []int64{2, 2}, []int32{1, 2, 3, 4})}}
	ce32, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->"}, []*tensor.Tensor{nil}, e32, limits)
	if err != nil {
		t.Fatal(err)
	}
	if _, eo, rErr := ce32.run(context.Background()); rErr != nil || eo.int32s.values[0] != 10 {
		t.Fatalf("int32 Einsum = (%v, %v)", eo, rErr)
	}

	e16 := []extValue{{float16s: newOwnedScalarTensor(Float16, []int64{2, 2}, []uint16{float32ToFloat16(1), float32ToFloat16(2), float32ToFloat16(3), float32ToFloat16(4)})}}
	ce16, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->"}, []*tensor.Tensor{nil}, e16, limits)
	if err != nil {
		t.Fatal(err)
	}
	if _, eo, rErr := ce16.run(context.Background()); rErr != nil || math.Abs(float64(float16ToFloat32(eo.float16s.values[0])-10)) > 1e-1 {
		t.Fatalf("float16 Einsum = (%v, %v)", eo, rErr)
	}

	if _, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->"}, nil, nil, limits); err == nil {
		t.Error("expected Einsum arity error")
	}
	if _, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->"}, []*tensor.Tensor{nil}, nil, limits); err == nil {
		t.Error("expected Einsum nil input error")
	}
	if _, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij,jk->ik"}, []*tensor.Tensor{x, mustTensorI64(t, []int64{3, 2}, []int64{1, 2, 3, 4, 5, 6})}, nil, limits); err == nil {
		t.Error("expected Einsum dtype mismatch error")
	}
	if _, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij,jk->ik"}, []*tensor.Tensor{x, x}, nil, limits); err == nil {
		t.Error("expected Einsum resolve mismatch error")
	}

	// Canceled context paths in run().
	ctxCancel, cancel := context.WithCancel(context.Background())
	cancel()
	if c, err := newTopKCall(operators.Step{Operator: "TopK", Axis: 1, TopKLargest: true}, []*tensor.Tensor{x, k}, nil, limits); err == nil {
		if _, _, _, rErr := c.run(ctxCancel); rErr == nil {
			t.Error("expected TopK canceled error")
		}
	}
	if c, err := newGatherElementsCall(operators.Step{Operator: "GatherElements", Axis: 1}, []*tensor.Tensor{x, mustTensorI64(t, []int64{2, 2}, []int64{0, 1, 0, 1})}, nil, limits); err == nil {
		if _, _, rErr := c.run(ctxCancel); rErr == nil {
			t.Error("expected GatherElements canceled error")
		}
	}
	if c, err := newGridSampleCall(operators.Step{Operator: "GridSample", GridSampleMode: "bilinear", GridSamplePaddingMode: "zeros"}, []*tensor.Tensor{x4, g4}, nil, limits); err == nil {
		if _, _, rErr := c.run(ctxCancel); rErr == nil {
			t.Error("expected GridSample canceled error")
		}
	}
	if c, err := newEinsumCall(operators.Step{Operator: "Einsum", EinsumEquation: "ij->ji"}, []*tensor.Tensor{x}, nil, limits); err == nil {
		if _, _, rErr := c.run(ctxCancel); rErr == nil {
			t.Error("expected Einsum canceled error")
		}
	}

	// End-to-end Float16 models (covers evaluation.go extValue branches).
	f16 := int32(onnxpb.TensorProto_FLOAT16)
	wrapF16 := func(t *testing.T, shape []int64, vals []float32) *Tensor {
		t.Helper()
		tOut, err := NewTensor(Float16, shape)
		if err != nil {
			t.Fatal(err)
		}
		bits := make([]uint16, len(vals))
		for i, v := range vals {
			bits[i] = float32ToFloat16(v)
		}
		tOut.float16s.values = bits
		return tOut
	}

	t.Run("end_to_end_fp16_ext_paths", func(t *testing.T) {
		// TopK fp16
		mTopK := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:        proto.String("topk_f16"),
				Input:       []*onnxpb.ValueInfoProto{ifValueInfo("x", f16, []int64{2, 3})},
				Output:      []*onnxpb.ValueInfoProto{ifValueInfo("vals", f16, []int64{2, 2}), ifValueInfo("idxs", i64, []int64{2, 2})},
				Initializer: []*onnxpb.TensorProto{int64Init("k", []int64{1}, []int64{2})},
				Node:        []*onnxpb.NodeProto{{OpType: proto.String("TopK"), Input: []string{"x", "k"}, Output: []string{"vals", "idxs"}}},
			},
		}
		_ = runModel(t, mTopK, map[string]*Tensor{"x": wrapF16(t, []int64{2, 3}, []float32{1, 3, 2, 6, 4, 5})})

		// GatherElements fp16
		mGE := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ge_f16"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f16, []int64{2, 2}), ifValueInfo("idx", i64, []int64{2, 1})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f16, []int64{2, 1})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("GatherElements"), Input: []string{"x", "idx"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)}}}},
			},
		}
		_ = runModel(t, mGE, map[string]*Tensor{
			"x":   wrapF16(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
			"idx": wrapI64(t, []int64{2, 1}, []int64{1, 0}),
		})

		// GridSample fp16
		mGS := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("gs_f16"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f16, []int64{1, 1, 2, 2}), ifValueInfo("g", f16, []int64{1, 1, 1, 2})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f16, []int64{1, 1, 1, 1})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("GridSample"), Input: []string{"x", "g"}, Output: []string{"y"}}},
			},
		}
		_ = runModel(t, mGS, map[string]*Tensor{
			"x": wrapF16(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4}),
			"g": wrapF16(t, []int64{1, 1, 1, 2}, []float32{0, 0}),
		})

		// Einsum fp16
		mEi := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ei_f16"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("a", f16, []int64{2, 2}), ifValueInfo("b", f16, []int64{2, 2})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f16, []int64{2, 2})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("Einsum"), Input: []string{"a", "b"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("equation"), Type: &strAttr, S: []byte("ij,jk->ik")}}}},
			},
		}
		_ = runModel(t, mEi, map[string]*Tensor{
			"a": wrapF16(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
			"b": wrapF16(t, []int64{2, 2}, []float32{5, 6, 7, 8}),
		})
	})

	// Extra evaluation.go error-return coverage (tiny limits + out-of-bounds GatherElements).
	t.Run("eval_error_paths", func(t *testing.T) {
		runErr := func(model *onnxpb.ModelProto, opts Options, inputs map[string]*Tensor) {
			raw, err := proto.Marshal(model)
			if err != nil {
				t.Fatal(err)
			}
			m, err := LoadBytes(context.Background(), raw, opts)
			if err != nil {
				return
			}
			s, err := m.NewSession()
			if err != nil {
				return
			}
			defer func() { _ = s.Close() }()
			if _, err := s.Run(context.Background(), inputs, RunOptions{}); err == nil {
				t.Errorf("expected error for %s", model.GetGraph().GetName())
			}
		}

		// GatherElements OOB index during Run.
		mGEOOB := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ge_oob"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f32, []int64{2, 2}), ifValueInfo("idx", i64, []int64{2, 1})},
				Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", f32, []int64{2, 1})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("GatherElements"), Input: []string{"x", "idx"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: &intAttr, I: proto.Int64(1)}}}},
			},
		}
		runErr(mGEOOB, Options{}, map[string]*Tensor{
			"x":   wrapF32(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
			"idx": wrapI64(t, []int64{2, 1}, []int64{9, 0}),
		})

		// TopK k > dim at runtime (dynamic k input).
		mTopKErr := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("topk_k_err"),
				Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", f32, []int64{2, 2}), ifValueInfo("k", i64, []int64{1})},
				Output: []*onnxpb.ValueInfoProto{ifDynamicValueInfo("vals", f32, []int64{2, -1}), ifDynamicValueInfo("idxs", i64, []int64{2, -1})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("TopK"), Input: []string{"x", "k"}, Output: []string{"vals", "idxs"}}},
			},
		}
		runErr(mTopKErr, Options{}, map[string]*Tensor{
			"x": wrapF32(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
			"k": wrapI64(t, []int64{1}, []int64{99}),
		})

		// GridSample batch mismatch at runtime (dynamic batch).
		mGSErr := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("gs_batch_err"),
				Input:  []*onnxpb.ValueInfoProto{ifDynamicValueInfo("x", f32, []int64{-1, 1, 2, 2}), ifDynamicValueInfo("g", f32, []int64{-1, 1, 1, 2})},
				Output: []*onnxpb.ValueInfoProto{ifDynamicValueInfo("y", f32, []int64{-1, 1, 1, 1})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("GridSample"), Input: []string{"x", "g"}, Output: []string{"y"}}},
			},
		}
		runErr(mGSErr, Options{}, map[string]*Tensor{
			"x": wrapF32(t, []int64{2, 1, 2, 2}, []float32{1, 2, 3, 4, 5, 6, 7, 8}),
			"g": wrapF32(t, []int64{1, 1, 1, 2}, []float32{0, 0}),
		})

		// Einsum shape mismatch at runtime (dynamic shape).
		mEiErr := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(17)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("ei_err"),
				Input:  []*onnxpb.ValueInfoProto{ifDynamicValueInfo("a", f32, []int64{-1, -1}), ifDynamicValueInfo("b", f32, []int64{-1, -1})},
				Output: []*onnxpb.ValueInfoProto{ifDynamicValueInfo("y", f32, []int64{-1, -1})},
				Node:   []*onnxpb.NodeProto{{OpType: proto.String("Einsum"), Input: []string{"a", "b"}, Output: []string{"y"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("equation"), Type: &strAttr, S: []byte("ij,jk->ik")}}}},
			},
		}
		runErr(mEiErr, Options{}, map[string]*Tensor{
			"a": wrapF32(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
			"b": wrapF32(t, []int64{4, 2}, []float32{1, 2, 3, 4, 5, 6, 7, 8}),
		})
	})
}
