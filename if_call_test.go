package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestIfBasicAndOpsets(t *testing.T) {
	for _, opset := range []int64{11, 13, 16, 19, 21} {
		t.Run("opset_"+opsetLabel(opset), func(t *testing.T) {
			thenGraph := &onnxpb.GraphProto{
				Name: proto.String("then_branch"),
				Node: []*onnxpb.NodeProto{
					{
						OpType: proto.String("Constant"),
						Output: []string{"t_out"},
						Attribute: []*onnxpb.AttributeProto{
							{
								Name: proto.String("value"),
								Type: onnxpb.AttributeProto_TENSOR.Enum(),
								T: &onnxpb.TensorProto{
									DataType:  proto.Int32(1),
									Dims:      []int64{2},
									FloatData: []float32{10, 20},
								},
							},
						},
					},
				},
				Output: []*onnxpb.ValueInfoProto{
					ifValueInfo("t_out", 1, []int64{2}),
				},
			}

			elseGraph := &onnxpb.GraphProto{
				Name: proto.String("else_branch"),
				Node: []*onnxpb.NodeProto{
					{
						OpType: proto.String("Constant"),
						Output: []string{"e_out"},
						Attribute: []*onnxpb.AttributeProto{
							{
								Name: proto.String("value"),
								Type: onnxpb.AttributeProto_TENSOR.Enum(),
								T: &onnxpb.TensorProto{
									DataType:  proto.Int32(1),
									Dims:      []int64{2},
									FloatData: []float32{-1, -2},
								},
							},
						},
					},
				},
				Output: []*onnxpb.ValueInfoProto{
					ifValueInfo("e_out", 1, []int64{2}),
				},
			}

			modelProto := &onnxpb.ModelProto{
				IrVersion: proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{
					{Domain: proto.String(""), Version: proto.Int64(opset)},
				},
				Graph: &onnxpb.GraphProto{
					Name: proto.String("if_basic"),
					Input: []*onnxpb.ValueInfoProto{
						ifValueInfo("cond", 9, []int64{1}),
					},
					Output: []*onnxpb.ValueInfoProto{
						ifValueInfo("y", 1, []int64{2}),
					},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("If"),
							Input:  []string{"cond"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenGraph},
								{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseGraph},
							},
						},
					},
				},
			}

			data := marshalIfModel(t, modelProto)
			model, err := LoadBytes(context.Background(), data, Options{})
			if err != nil {
				t.Fatalf("LoadBytes() error = %v", err)
			}
			defer func() { _ = model.Close() }()

			session, err := model.NewSession()
			if err != nil {
				t.Fatalf("NewSession() error = %v", err)
			}
			defer func() { _ = session.Close() }()

			for _, tc := range []struct {
				name string
				cond *Tensor
				want []float32
			}{
				{"true_1d", boolTensorFixture(t, []int64{1}, []bool{true}), []float32{10, 20}},
				{"false_1d", boolTensorFixture(t, []int64{1}, []bool{false}), []float32{-1, -2}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					outs, runErr := session.Run(context.Background(), map[string]*Tensor{"cond": tc.cond}, RunOptions{})
					if runErr != nil {
						t.Fatalf("Run() error = %v", runErr)
					}

					got, readErr := outs[0].Tensor.Float32Values()
					if readErr != nil {
						t.Fatalf("Float32Data() error = %v", readErr)
					}

					if !slices.Equal(got, tc.want) {
						t.Fatalf("got %v, want %v", got, tc.want)
					}
				})
			}
		})
	}
}

func TestIfOuterScopeCaptureAndDynamicShapes(t *testing.T) {
	// Outer graph:
	//   h = Add(x, bias_init)  (intermediate activation + constant initializer)
	//   y = If(cond):
	//         then_branch: Add(h, scale_init) -> shape [2, 3]
	//         else_branch: Concat([x, h], axis=0) -> shape [4, 3] (dynamic output shape differs!)
	thenGraph := &onnxpb.GraphProto{
		Name: proto.String("then_branch"),
		Node: []*onnxpb.NodeProto{
			{
				OpType: proto.String("Mul"),
				Input:  []string{"h", "scale_init"},
				Output: []string{"t_y"},
			},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifDynamicValueInfo("t_y", 1, []int64{-1, 3}),
		},
	}

	elseGraph := &onnxpb.GraphProto{
		Name: proto.String("else_branch"),
		Node: []*onnxpb.NodeProto{
			{
				OpType: proto.String("Concat"),
				Input:  []string{"x", "h"},
				Output: []string{"e_y"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
				},
			},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifDynamicValueInfo("e_y", 1, []int64{-1, 3}),
		},
	}

	modelProto := &onnxpb.ModelProto{
		IrVersion: proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(14)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("if_outer_capture"),
			Input: []*onnxpb.ValueInfoProto{
				ifValueInfo("cond", 9, nil), // rank-0 scalar bool
				ifValueInfo("x", 1, []int64{2, 3}),
			},
			Initializer: []*onnxpb.TensorProto{
				{
					Name:      proto.String("bias_init"),
					DataType:  proto.Int32(1),
					Dims:      []int64{3},
					FloatData: []float32{1, 2, 3},
				},
				{
					Name:      proto.String("scale_init"),
					DataType:  proto.Int32(1),
					Dims:      []int64{3},
					FloatData: []float32{2, 2, 2},
				},
			},
			Output: []*onnxpb.ValueInfoProto{
				ifDynamicValueInfo("y", 1, []int64{-1, 3}),
			},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("Add"),
					Input:  []string{"x", "bias_init"},
					Output: []string{"h"},
				},
				{
					OpType: proto.String("If"),
					Input:  []string{"cond"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenGraph},
						{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseGraph},
					},
				},
			},
		},
	}

	data := marshalIfModel(t, modelProto)
	model, err := LoadBytes(context.Background(), data, Options{})
	if err != nil {
		t.Fatalf("LoadBytes() error = %v", err)
	}
	defer func() { _ = model.Close() }()

	session, err := model.NewSession()
	if err != nil {
		t.Fatalf("NewSession() error = %v", err)
	}
	defer func() { _ = session.Close() }()

	x := floatTensor(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})

	// True branch: (x + [1,2,3]) * 2 = [4, 8, 12, 10, 14, 18], shape [2, 3]
	outsTrue, err := session.Run(context.Background(), map[string]*Tensor{
		"cond": boolTensorFixture(t, nil, []bool{true}),
		"x":    x,
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run(true) error = %v", err)
	}

	if !slices.Equal(outsTrue[0].Tensor.Shape(), []int64{2, 3}) {
		t.Fatalf("true shape = %v, want [2 3]", outsTrue[0].Tensor.Shape())
	}

	gotTrue, err := outsTrue[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	wantTrue := []float32{4, 8, 12, 10, 14, 18}
	if !slices.Equal(gotTrue, wantTrue) {
		t.Fatalf("true values = %v, want %v", gotTrue, wantTrue)
	}

	// False branch: concat(x, x + [1,2,3], axis=0), shape [4, 3]
	outsFalse, err := session.Run(context.Background(), map[string]*Tensor{
		"cond": boolTensorFixture(t, nil, []bool{false}),
		"x":    x,
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run(false) error = %v", err)
	}

	if !slices.Equal(outsFalse[0].Tensor.Shape(), []int64{4, 3}) {
		t.Fatalf("false shape = %v, want [4 3]", outsFalse[0].Tensor.Shape())
	}

	gotFalse, err := outsFalse[0].Tensor.Float32Values()
	if err != nil {
		t.Fatal(err)
	}

	wantFalse := []float32{1, 2, 3, 4, 5, 6, 2, 4, 6, 5, 7, 9}
	if !slices.Equal(gotFalse, wantFalse) {
		t.Fatalf("false values = %v, want %v", gotFalse, wantFalse)
	}
}

func TestIfNestedAndZeroExtent(t *testing.T) {
	// Nested If capturing root inputs transitively + 0-extent KV tensor passthrough/concat.
	innerThen := &onnxpb.GraphProto{
		Name: proto.String("inner_then"),
		Node: []*onnxpb.NodeProto{
			{
				OpType: proto.String("Concat"),
				Input:  []string{"past_kv", "new_kv"},
				Output: []string{"inner_t_out"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
				},
			},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifDynamicValueInfo("inner_t_out", 1, []int64{1, 2, -1, 4}),
		},
	}

	innerElse := &onnxpb.GraphProto{
		Name: proto.String("inner_else"),
		Output: []*onnxpb.ValueInfoProto{
			// Direct outer-scope passthrough of past_kv (can be 0-extent!)
			ifDynamicValueInfo("past_kv", 1, []int64{1, 2, -1, 4}),
		},
	}

	outerThen := &onnxpb.GraphProto{
		Name: proto.String("outer_then"),
		Node: []*onnxpb.NodeProto{
			{
				OpType: proto.String("If"),
				Input:  []string{"c2"},
				Output: []string{"outer_t_out"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: innerThen},
					{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: innerElse},
				},
			},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifDynamicValueInfo("outer_t_out", 1, []int64{1, 2, -1, 4}),
		},
	}

	outerElse := &onnxpb.GraphProto{
		Name: proto.String("outer_else"),
		Node: []*onnxpb.NodeProto{
			{
				OpType: proto.String("Identity"),
				Input:  []string{"new_kv"},
				Output: []string{"outer_e_out"},
			},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifDynamicValueInfo("outer_e_out", 1, []int64{1, 2, -1, 4}),
		},
	}

	modelProto := &onnxpb.ModelProto{
		IrVersion: proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(14)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("nested_if_zero_extent"),
			Input: []*onnxpb.ValueInfoProto{
				ifValueInfo("c1", 9, []int64{1}),
				ifValueInfo("c2", 9, []int64{1}),
				ifDynamicValueInfo("past_kv", 1, []int64{1, 2, -1, 4}),
				ifValueInfo("new_kv", 1, []int64{1, 2, 1, 4}),
			},
			Output: []*onnxpb.ValueInfoProto{
				ifDynamicValueInfo("present_kv", 1, []int64{1, 2, -1, 4}),
			},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("If"),
					Input:  []string{"c1"},
					Output: []string{"present_kv"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: outerThen},
						{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: outerElse},
					},
				},
			},
		},
	}

	data := marshalIfModel(t, modelProto)
	model, err := LoadBytes(context.Background(), data, Options{})
	if err != nil {
		t.Fatalf("LoadBytes() error = %v", err)
	}
	defer func() { _ = model.Close() }()

	session, err := model.NewSession()
	if err != nil {
		t.Fatalf("NewSession() error = %v", err)
	}
	defer func() { _ = session.Close() }()

	zeroPast := floatTensor(t, []int64{1, 2, 0, 4}, nil)
	nonZeroPast := floatTensor(t, []int64{1, 2, 1, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	newKV := floatTensor(t, []int64{1, 2, 1, 4}, []float32{10, 20, 30, 40, 50, 60, 70, 80})

	// c1=true, c2=true, past_kv=[1,2,0,4] -> Concat([1,2,0,4], [1,2,1,4]) = [1,2,1,4]
	outs, err := session.Run(context.Background(), map[string]*Tensor{
		"c1":      boolTensorFixture(t, []int64{1}, []bool{true}),
		"c2":      boolTensorFixture(t, []int64{1}, []bool{true}),
		"past_kv": zeroPast,
		"new_kv":  newKV,
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run(true,true,zero) error = %v", err)
	}

	if !slices.Equal(outs[0].Tensor.Shape(), []int64{1, 2, 1, 4}) {
		t.Fatalf("shape = %v, want [1 2 1 4]", outs[0].Tensor.Shape())
	}

	// c1=true, c2=false, past_kv=[1,2,0,4] -> direct outer-scope passthrough of 0-extent tensor!
	outs, err = session.Run(context.Background(), map[string]*Tensor{
		"c1":      boolTensorFixture(t, []int64{1}, []bool{true}),
		"c2":      boolTensorFixture(t, []int64{1}, []bool{false}),
		"past_kv": zeroPast,
		"new_kv":  newKV,
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run(true,false,zero) error = %v", err)
	}

	if !slices.Equal(outs[0].Tensor.Shape(), []int64{1, 2, 0, 4}) {
		t.Fatalf("shape = %v, want [1 2 0 4]", outs[0].Tensor.Shape())
	}

	// c1=true, c2=true, past_kv=[1,2,1,4] -> Concat = [1,2,2,4]
	outs, err = session.Run(context.Background(), map[string]*Tensor{
		"c1":      boolTensorFixture(t, []int64{1}, []bool{true}),
		"c2":      boolTensorFixture(t, []int64{1}, []bool{true}),
		"past_kv": nonZeroPast,
		"new_kv":  newKV,
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run(true,true,nonzero) error = %v", err)
	}

	if !slices.Equal(outs[0].Tensor.Shape(), []int64{1, 2, 2, 4}) {
		t.Fatalf("shape = %v, want [1 2 2 4]", outs[0].Tensor.Shape())
	}

	// c1=false -> outer_else Identity(new_kv) = [1,2,1,4]
	outs, err = session.Run(context.Background(), map[string]*Tensor{
		"c1":      boolTensorFixture(t, []int64{1}, []bool{false}),
		"c2":      boolTensorFixture(t, []int64{1}, []bool{true}),
		"past_kv": zeroPast,
		"new_kv":  newKV,
	}, RunOptions{})
	if err != nil {
		t.Fatalf("Run(false) error = %v", err)
	}

	if !slices.Equal(outs[0].Tensor.Shape(), []int64{1, 2, 1, 4}) {
		t.Fatalf("shape = %v, want [1 2 1 4]", outs[0].Tensor.Shape())
	}
}

func TestIfMetalExecutionAndParity(t *testing.T) {
	// Outer graph computes h = Relu(x), then If selects:
	//   then_branch: Add(MatMul(h, w_shared), bias)
	//   else_branch: Mul(MatMul(h, w_shared), scale)
	// Verifies GPU execution inside selected branch, shared parent weight pre-upload,
	// single-scope residency, and CPU vs Metal parity.
	thenGraph := &onnxpb.GraphProto{
		Name: proto.String("then_branch"),
		Node: []*onnxpb.NodeProto{
			{OpType: proto.String("MatMul"), Input: []string{"h", "w_shared"}, Output: []string{"t_mm"}},
			{OpType: proto.String("Add"), Input: []string{"t_mm", "bias"}, Output: []string{"t_out"}},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifValueInfo("t_out", 1, []int64{2, 4}),
		},
	}

	elseGraph := &onnxpb.GraphProto{
		Name: proto.String("else_branch"),
		Node: []*onnxpb.NodeProto{
			{OpType: proto.String("MatMul"), Input: []string{"h", "w_shared"}, Output: []string{"e_mm"}},
			{OpType: proto.String("Mul"), Input: []string{"e_mm", "scale"}, Output: []string{"e_out"}},
		},
		Output: []*onnxpb.ValueInfoProto{
			ifValueInfo("e_out", 1, []int64{2, 4}),
		},
	}

	modelProto := &onnxpb.ModelProto{
		IrVersion: proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(14)},
		},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("if_metal"),
			Input: []*onnxpb.ValueInfoProto{
				ifValueInfo("cond", 9, []int64{1}),
				ifValueInfo("x", 1, []int64{2, 3}),
			},
			Initializer: []*onnxpb.TensorProto{
				{
					Name:      proto.String("w_shared"),
					DataType:  proto.Int32(1),
					Dims:      []int64{3, 4},
					FloatData: []float32{0.5, -0.25, 1.0, 0.75, -0.5, 0.5, 0.25, -1.0, 1.0, 0.25, -0.5, 0.5},
				},
				{
					Name:      proto.String("bias"),
					DataType:  proto.Int32(1),
					Dims:      []int64{4},
					FloatData: []float32{0.1, 0.2, 0.3, 0.4},
				},
				{
					Name:      proto.String("scale"),
					DataType:  proto.Int32(1),
					Dims:      []int64{4},
					FloatData: []float32{2.0, -1.0, 0.5, 3.0},
				},
			},
			Output: []*onnxpb.ValueInfoProto{
				ifValueInfo("y", 1, []int64{2, 4}),
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"h"}},
				{
					OpType: proto.String("If"),
					Input:  []string{"cond"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenGraph},
						{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseGraph},
					},
				},
			},
		},
	}

	data := marshalIfModel(t, modelProto)
	cpuModel, err := LoadBytes(context.Background(), data, Options{})
	if err != nil {
		t.Fatalf("LoadBytes(cpu) error = %v", err)
	}
	defer func() { _ = cpuModel.Close() }()

	requireMetal(t)
	metalModel, err := LoadBytes(context.Background(), data, Options{
		Execution: ExecutionOptions{Device: DeviceMetal},
	})
	if errors.Is(err, ErrUnavailable) {
		t.Skipf("Metal unavailable: %v", err)
	}

	if err != nil {
		t.Fatalf("LoadBytesWithOptions(metal) error = %v", err)
	}
	defer func() { _ = metalModel.Close() }()

	cpuSession, err := cpuModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cpuSession.Close() }()

	metalSession, err := metalModel.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = metalSession.Close() }()

	x := floatTensor(t, []int64{2, 3}, []float32{-1.0, 2.0, 3.0, 4.0, -2.0, 1.0})

	for _, condVal := range []bool{true, false} {
		feed := map[string]*Tensor{
			"cond": boolTensorFixture(t, []int64{1}, []bool{condVal}),
			"x":    x,
		}

		cpuOuts, cpuErr := cpuSession.Run(context.Background(), feed, RunOptions{})
		if cpuErr != nil {
			t.Fatalf("cpu Run(%v) error = %v", condVal, cpuErr)
		}

		metalOuts, metalErr := metalSession.Run(context.Background(), feed, RunOptions{})
		if metalErr != nil {
			t.Fatalf("metal Run(%v) error = %v", condVal, metalErr)
		}

		cpuData, _ := cpuOuts[0].Tensor.Float32Values()
		metalData, _ := metalOuts[0].Tensor.Float32Values()
		if len(cpuData) != len(metalData) {
			t.Fatalf("len mismatch: cpu=%d metal=%d", len(cpuData), len(metalData))
		}

		for i := range cpuData {
			if diff := math.Abs(float64(cpuData[i] - metalData[i])); diff > 1e-5 {
				t.Fatalf("cond=%v idx=%d cpu=%v metal=%v diff=%v", condVal, i, cpuData[i], metalData[i], diff)
			}
		}

		stats, statsErr := metalSession.GPUStats()
		if statsErr != nil {
			t.Fatalf("GPUStats() error = %v", statsErr)
		}

		if stats.DeviceOps == 0 {
			t.Fatalf("cond=%v expected DeviceOps > 0, got %+v", condVal, stats)
		}

		if stats.HostFallbackOps != 0 {
			t.Fatalf("cond=%v expected HostFallbackOps == 0, got %+v", condVal, stats)
		}

		if stats.ScopeSubmits != 1 {
			t.Fatalf("cond=%v expected single ScopeSubmit == 1, got %+v", condVal, stats)
		}
	}
}

func TestIfValidationErrors(t *testing.T) {
	emptySubgraph := &onnxpb.GraphProto{
		Name:   proto.String("sub"),
		Output: []*onnxpb.ValueInfoProto{ifValueInfo("x", 1, []int64{1})},
	}

	tests := []struct {
		name    string
		model   *onnxpb.ModelProto
		limits  Limits
		wantErr error
	}{
		{
			name: "unsupported_subgraph_on_loop",
			model: &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("loop_unsupported"),
					Input:  []*onnxpb.ValueInfoProto{ifValueInfo("x", 1, []int64{1})},
					Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", 1, []int64{1})},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("Loop"),
							Input:  []string{"x"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("body"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: emptySubgraph},
							},
						},
					},
				},
			},
			wantErr: ErrUnsupported,
		},
		{
			name: "mismatched_branch_output_dtypes",
			model: &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("if_dtype_mismatch"),
					Input:  []*onnxpb.ValueInfoProto{ifValueInfo("cond", 9, []int64{1}), ifValueInfo("xf", 1, []int64{1}), ifValueInfo("xi", 7, []int64{1})},
					Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", 1, []int64{1})},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("If"),
							Input:  []string{"cond"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: &onnxpb.GraphProto{
									Name:   proto.String("t"),
									Output: []*onnxpb.ValueInfoProto{ifValueInfo("xf", 1, []int64{1})},
								}},
								{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: &onnxpb.GraphProto{
									Name:   proto.String("e"),
									Output: []*onnxpb.ValueInfoProto{ifValueInfo("xi", 7, []int64{1})},
								}},
							},
						},
					},
				},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name: "missing_outer_reference_in_subgraph",
			model: &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("if_missing_outer"),
					Input:  []*onnxpb.ValueInfoProto{ifValueInfo("cond", 9, []int64{1})},
					Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", 1, []int64{1})},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("If"),
							Input:  []string{"cond"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: &onnxpb.GraphProto{
									Name:   proto.String("t"),
									Node:   []*onnxpb.NodeProto{{OpType: proto.String("Identity"), Input: []string{"nonexistent"}, Output: []string{"t_out"}}},
									Output: []*onnxpb.ValueInfoProto{ifValueInfo("t_out", 1, []int64{1})},
								}},
								{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: &onnxpb.GraphProto{
									Name:   proto.String("e"),
									Output: []*onnxpb.ValueInfoProto{ifValueInfo("nonexistent", 1, []int64{1})},
								}},
							},
						},
					},
				},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name: "subgraph_exceeds_max_nodes",
			model: &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("if_limit"),
					Input:  []*onnxpb.ValueInfoProto{ifValueInfo("cond", 9, []int64{1}), ifValueInfo("x", 1, []int64{1})},
					Output: []*onnxpb.ValueInfoProto{ifValueInfo("y", 1, []int64{1})},
					Node: []*onnxpb.NodeProto{
						{
							OpType: proto.String("If"),
							Input:  []string{"cond"},
							Output: []string{"y"},
							Attribute: []*onnxpb.AttributeProto{
								{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: &onnxpb.GraphProto{
									Name: proto.String("t"),
									Node: []*onnxpb.NodeProto{
										{OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"t1"}},
										{OpType: proto.String("Identity"), Input: []string{"t1"}, Output: []string{"t2"}},
									},
									Output: []*onnxpb.ValueInfoProto{ifValueInfo("t2", 1, []int64{1})},
								}},
								{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: &onnxpb.GraphProto{
									Name:   proto.String("e"),
									Node:   []*onnxpb.NodeProto{{OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"e1"}}},
									Output: []*onnxpb.ValueInfoProto{ifValueInfo("e1", 1, []int64{1})},
								}},
							},
						},
					},
				},
			},
			limits:  Limits{MaxNodes: 3},
			wantErr: ErrLimit,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			data := marshalIfModel(t, tc.model)
			_, err := LoadBytes(context.Background(), data, Options{Limits: tc.limits})
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("LoadBytesWithOptions() error = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func opsetLabel(opset int64) (label string) {
	return string([]byte{byte('0' + opset/10), byte('0' + opset%10)})
}

func ifValueInfo(name string, elemType int32, dims []int64) (out *onnxpb.ValueInfoProto) {
	var shapeDims []*onnxpb.TensorShapeProto_Dimension
	for _, d := range dims {
		shapeDims = append(shapeDims, &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
		})
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(elemType),
					Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

func ifDynamicValueInfo(name string, elemType int32, dims []int64) (out *onnxpb.ValueInfoProto) {
	var shapeDims []*onnxpb.TensorShapeProto_Dimension
	for _, d := range dims {
		if d < 0 {
			shapeDims = append(shapeDims, &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "dyn"},
			})
		} else {
			shapeDims = append(shapeDims, &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
			})
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(elemType),
					Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

func marshalIfModel(t *testing.T, model *onnxpb.ModelProto) (data []byte) {
	t.Helper()
	var err error
	if data, err = proto.Marshal(model); err != nil {
		t.Fatalf("proto.Marshal() error = %v", err)
	}

	return data
}

func TestExpandInt64SameShapeStandaloneAndIf(t *testing.T) {
	int64Tensor := func(shape, data []int64) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{
			DataType:  proto.Int32(int32(onnxpb.TensorProto_INT64)),
			Dims:      shape,
			Int64Data: data,
		}
	}

	makeInit := func(name string, shape, data []int64) *onnxpb.TensorProto {
		tp := int64Tensor(shape, data)
		tp.Name = proto.String(name)
		return tp
	}

	t.Run("standalone", func(t *testing.T) {
		modelProto := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("expand_int64_same_shape"),
				Input: []*onnxpb.ValueInfoProto{
					ifValueInfo("x", int32(onnxpb.TensorProto_INT64), []int64{2, 3}),
				},
				Output: []*onnxpb.ValueInfoProto{
					ifValueInfo("y", int32(onnxpb.TensorProto_FLOAT), []int64{2, 3}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeInit("shape", []int64{2}, []int64{2, 3}),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Expand"), Input: []string{"x", "shape"}, Output: []string{"e"}},
					{
						OpType: proto.String("Cast"),
						Input:  []string{"e"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))},
						},
					},
				},
			},
		}

		data := marshalIfModel(t, modelProto)
		cpuModel, err := LoadBytes(context.Background(), data, Options{})
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = cpuModel.Close() }()

		metalModel, err := LoadBytes(context.Background(), data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if errors.Is(err, ErrUnavailable) {
			t.Skipf("Metal unavailable: %v", err)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = metalModel.Close() }()

		cpuSess, err := cpuModel.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = cpuSess.Close() }()

		metalSess, err := metalModel.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = metalSess.Close() }()

		x, err := NewInt64([]int64{2, 3}, []int64{1, -2, 3, 4, 5, -6})
		if err != nil {
			t.Fatal(err)
		}
		feed := map[string]*Tensor{"x": x}
		cpuOuts, err := cpuSess.Run(context.Background(), feed, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		metalOuts, err := metalSess.Run(context.Background(), feed, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}
		want, _ := cpuOuts[0].Tensor.Float32Values()
		got, _ := metalOuts[0].Tensor.Float32Values()
		for i := range want {
			if want[i] != got[i] {
				t.Fatalf("idx=%d want=%v got=%v", i, want[i], got[i])
			}
		}
		stats, err := metalSess.GPUStats()
		if err != nil {
			t.Fatal(err)
		}
		if stats.HostFallbackOps != 0 || stats.ScopeSubmits != 1 {
			t.Fatalf("unexpected GPUStats: %+v", stats)
		}
	})

	dynFirstDimInfo := func(name string, elemType int32, cols int64) *onnxpb.ValueInfoProto {
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elemType),
						Shape: &onnxpb.TensorShapeProto{Dim: []*onnxpb.TensorShapeProto_Dimension{
							{Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "rows"}},
							{Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: cols}},
						}},
					},
				},
			},
		}
	}

	t.Run("inside_if_with_shape_memo", func(t *testing.T) {
		thenBranch := &onnxpb.GraphProto{
			Name: proto.String("then_expand_i64"),
			Initializer: []*onnxpb.TensorProto{
				makeInit("zero_idx", nil, []int64{0}),
			},
			Output: []*onnxpb.ValueInfoProto{
				dynFirstDimInfo("out_f", int32(onnxpb.TensorProto_FLOAT), 3),
				ifValueInfo("out_d0", int32(onnxpb.TensorProto_INT64), nil),
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"x_shape"}},
				{OpType: proto.String("Gather"), Input: []string{"x_shape", "zero_idx"}, Output: []string{"out_d0"}},
				{OpType: proto.String("Expand"), Input: []string{"x", "x_shape"}, Output: []string{"e"}},
				{
					OpType: proto.String("Cast"),
					Input:  []string{"e"},
					Output: []string{"out_f"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))},
					},
				},
			},
		}
		elseBranch := &onnxpb.GraphProto{
			Name: proto.String("else_expand_i64"),
			Initializer: []*onnxpb.TensorProto{
				makeInit("zero_idx_e", nil, []int64{0}),
			},
			Output: []*onnxpb.ValueInfoProto{
				dynFirstDimInfo("out_f_e", int32(onnxpb.TensorProto_FLOAT), 3),
				ifValueInfo("out_d0_e", int32(onnxpb.TensorProto_INT64), nil),
			},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("Shape"), Input: []string{"x"}, Output: []string{"x_shape_e"}},
				{OpType: proto.String("Gather"), Input: []string{"x_shape_e", "zero_idx_e"}, Output: []string{"out_d0_e"}},
				{
					OpType: proto.String("Cast"),
					Input:  []string{"x"},
					Output: []string{"out_f_e"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxpb.TensorProto_FLOAT))},
					},
				},
			},
		}

		modelProto := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("if_expand_int64_memo"),
				Input: []*onnxpb.ValueInfoProto{
					ifValueInfo("cond", int32(onnxpb.TensorProto_BOOL), []int64{1}),
					dynFirstDimInfo("x", int32(onnxpb.TensorProto_INT64), 3),
				},
				Output: []*onnxpb.ValueInfoProto{
					dynFirstDimInfo("y", int32(onnxpb.TensorProto_FLOAT), 3),
					ifValueInfo("d0", int32(onnxpb.TensorProto_INT64), nil),
				},
				Node: []*onnxpb.NodeProto{
					{
						OpType: proto.String("If"),
						Input:  []string{"cond"},
						Output: []string{"y", "d0"},
						Attribute: []*onnxpb.AttributeProto{
							{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenBranch},
							{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseBranch},
						},
					},
				},
			},
		}

		data := marshalIfModel(t, modelProto)
		metalModel, err := LoadBytes(context.Background(), data, Options{Execution: ExecutionOptions{Device: DeviceMetal}})
		if errors.Is(err, ErrUnavailable) {
			t.Skipf("Metal unavailable: %v", err)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = metalModel.Close() }()

		sess, err := metalModel.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = sess.Close() }()

		for _, tc := range []struct {
			cond bool
			rows int64
			vals []int64
		}{
			{true, 2, []int64{1, 2, 3, 4, 5, 6}},
			{true, 2, []int64{10, 20, 30, 40, 50, 60}},    // memo hit same shape
			{true, 3, []int64{1, 2, 3, 4, 5, 6, 7, 8, 9}}, // memo miss new shape (must return d0=3!)
			{false, 2, []int64{7, 8, 9, 10, 11, 12}},
		} {
			x, err := NewInt64([]int64{tc.rows, 3}, tc.vals)
			if err != nil {
				t.Fatal(err)
			}
			outs, err := sess.Run(context.Background(), map[string]*Tensor{
				"cond": boolTensorFixture(t, []int64{1}, []bool{tc.cond}),
				"x":    x,
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}
			gotF, _ := outs[0].Tensor.Float32Values()
			for i, v := range tc.vals {
				if gotF[i] != float32(v) {
					t.Fatalf("cond=%v rows=%d idx=%d got=%v want=%v", tc.cond, tc.rows, i, gotF[i], float32(v))
				}
			}
			gotD0, _ := outs[1].Tensor.Int64Values()
			if len(gotD0) != 1 || gotD0[0] != tc.rows {
				t.Fatalf("cond=%v rows=%d got d0=%v, want [%d]", tc.cond, tc.rows, gotD0, tc.rows)
			}
			stats, err := sess.GPUStats()
			if err != nil {
				t.Fatal(err)
			}
			if tc.cond && stats.ScopeSubmits != 1 {
				t.Fatalf("cond=%v rows=%d expected ScopeSubmits=1, got %+v", tc.cond, tc.rows, stats)
			}
			if !tc.cond && stats.ScopeSubmits > 1 {
				t.Fatalf("cond=%v rows=%d expected ScopeSubmits<=1, got %+v", tc.cond, tc.rows, stats)
			}
		}
	})
}
