package graph

import (
	"context"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestConstantConstructorsAndAccessors(t *testing.T) {
	// Float32 numeric constant
	f32T, err := tensor.FromFloat32([]int64{2, 2}, []float32{2.5, 0, 0, 0})
	if err != nil {
		t.Fatal(err)
	}

	cf := NewConstant("f32", f32T)
	if cf.Name() != "f32" || cf.DocString() != "" || len(cf.Metadata()) != 0 {
		t.Fatalf("unexpected meta: name=%q doc=%q", cf.Name(), cf.DocString())
	}
	if cf.DataType() != tensor.Float32 || cf.Rank() != 2 || cf.Len() != 4 || cf.ByteSize() != 16 {
		t.Fatalf("unexpected f32 stats: dt=%v rank=%d len=%d bytes=%d", cf.DataType(), cf.Rank(), cf.Len(), cf.ByteSize())
	}
	if !slices.Equal(cf.Shape(), []int64{2, 2}) || cf.Borrow() != f32T {
		t.Fatal("unexpected shape or Borrow")
	}
	vals, err := cf.Float32Values()
	if err != nil || !slices.Equal(vals, []float32{2.5, 0, 0, 0}) {
		t.Fatalf("Float32Values = %v, %v", vals, err)
	}
	if cloned, err := cf.Clone(); err != nil || cloned == f32T {
		t.Fatalf("Clone = (%v, %v)", cloned, err)
	}
	// Type mismatch errors on numeric constant
	if _, err := cf.BoolValues(); err == nil {
		t.Fatal("expected BoolValues error on f32")
	}
	if _, err := cf.Int32Values(); err == nil {
		t.Fatal("expected Int32Values error on f32")
	}
	if _, err := cf.Float16Values(); err == nil {
		t.Fatal("expected Float16Values error on f32")
	}
	if _, err := cf.Int8Values(); err == nil {
		t.Fatal("expected Int8Values error on f32")
	}
	if _, err := cf.Uint8Values(); err == nil {
		t.Fatal("expected Uint8Values error on f32")
	}

	// Extended constants: Bool, Int32, Float16, Int8, Uint8
	cb := NewBoolConstant("b", []int64{2}, []bool{true, false})
	if cb.DataType() != Bool || cb.Rank() != 1 || cb.Len() != 2 || cb.ByteSize() != 2 || !slices.Equal(cb.Shape(), []int64{2}) || cb.Borrow() != nil {
		t.Fatal("unexpected Bool constant stats")
	}
	if bvals, err := cb.BoolValues(); err != nil || !slices.Equal(bvals, []bool{true, false}) {
		t.Fatalf("BoolValues = %v, %v", bvals, err)
	}
	if _, err := cb.Float32Values(); err == nil {
		t.Fatal("expected Float32Values error on bool")
	}
	if _, err := cb.Int64Values(); err == nil {
		t.Fatal("expected Int64Values error on bool")
	}
	if _, err := cb.Clone(); err == nil {
		t.Fatal("expected Clone error on bool")
	}

	ci32 := NewInt32Constant("i32", []int64{2}, []int32{-1, 7})
	if ci32.DataType() != Int32 || ci32.Len() != 2 || ci32.ByteSize() != 8 {
		t.Fatal("unexpected Int32 constant stats")
	}
	if ivals, err := ci32.Int32Values(); err != nil || !slices.Equal(ivals, []int32{-1, 7}) {
		t.Fatalf("Int32Values = %v, %v", ivals, err)
	}

	cf16 := NewFloat16Constant("f16", []int64{2}, []uint16{0x3c00, 0x4000})
	if cf16.DataType() != Float16 || cf16.Len() != 2 || cf16.ByteSize() != 4 {
		t.Fatal("unexpected Float16 constant stats")
	}
	if hvals, err := cf16.Float16Values(); err != nil || !slices.Equal(hvals, []uint16{0x3c00, 0x4000}) {
		t.Fatalf("Float16Values = %v, %v", hvals, err)
	}

	ci8 := NewInt8Constant("i8", []int64{3}, []int8{-2, 0, 5})
	if ci8.DataType() != Int8 || ci8.Len() != 3 || ci8.ByteSize() != 3 {
		t.Fatal("unexpected Int8 constant stats")
	}
	if svals, err := ci8.Int8Values(); err != nil || !slices.Equal(svals, []int8{-2, 0, 5}) {
		t.Fatalf("Int8Values = %v, %v", svals, err)
	}

	cu8 := NewUint8Constant("u8", []int64{3}, []uint8{1, 128, 255})
	if cu8.DataType() != Uint8 || cu8.Len() != 3 || cu8.ByteSize() != 3 {
		t.Fatal("unexpected Uint8 constant stats")
	}
	if uvals, err := cu8.Uint8Values(); err != nil || !slices.Equal(uvals, []uint8{1, 128, 255}) {
		t.Fatalf("Uint8Values = %v, %v", uvals, err)
	}

	// Zero-value constant defaults
	var zeroC Constant
	if zeroC.Len() != 0 || zeroC.ByteSize() != 0 {
		t.Fatalf("unexpected zero Constant len=%d bytes=%d", zeroC.Len(), zeroC.ByteSize())
	}
}

func TestBuildWithResolverAttributeConstantsAndSubgraphs(t *testing.T) {
	model := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("attr_const_and_if"),
			Input: []*onnxpb.ValueInfoProto{
				tensorInfo("cond", int32(onnxpb.TensorProto_BOOL)),
				tensorInfo("x", int32(onnxpb.TensorProto_FLOAT), fixedDimension(2)),
			},
			Output: []*onnxpb.ValueInfoProto{
				tensorInfo("y", int32(onnxpb.TensorProto_FLOAT), fixedDimension(2)),
			},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("Constant"),
					Output: []string{"cf"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value_float"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(1.5)},
					},
				},
				{
					OpType: proto.String("Constant"),
					Output: []string{"cfs"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value_floats"), Type: onnxpb.AttributeProto_FLOATS.Enum(), Floats: []float32{1, 2}},
					},
				},
				{
					OpType: proto.String("Constant"),
					Output: []string{"ci"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value_int"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)},
					},
				},
				{
					OpType: proto.String("Constant"),
					Output: []string{"cis"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("value_ints"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{4, 5}},
					},
				},
				{
					OpType: proto.String("If"),
					Input:  []string{"cond"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{
							Name: proto.String("then_branch"),
							Type: onnxpb.AttributeProto_GRAPH.Enum(),
							G: &onnxpb.GraphProto{
								Name:   proto.String("then_g"),
								Output: []*onnxpb.ValueInfoProto{tensorInfo("ty", int32(onnxpb.TensorProto_FLOAT), fixedDimension(2))},
								Node:   []*onnxpb.NodeProto{{OpType: proto.String("Add"), Input: []string{"x", "cfs"}, Output: []string{"ty"}}},
							},
						},
						{
							Name: proto.String("else_branch"),
							Type: onnxpb.AttributeProto_GRAPH.Enum(),
							G: &onnxpb.GraphProto{
								Name:   proto.String("else_g"),
								Output: []*onnxpb.ValueInfoProto{tensorInfo("ey", int32(onnxpb.TensorProto_FLOAT), fixedDimension(2))},
								Node:   []*onnxpb.NodeProto{{OpType: proto.String("Identity"), Input: []string{"x"}, Output: []string{"ey"}}},
							},
						},
					},
				},
			},
		},
	}

	g, err := BuildWithResolver(context.Background(), model, encodedLength(t, model), Limits{}, nil)
	if err != nil {
		t.Fatalf("BuildWithResolver: %v", err)
	}
	nodes := g.Nodes()
	if len(nodes) != 5 {
		t.Fatalf("expected 5 nodes, got %d", len(nodes))
	}
	// Verify attribute constants materialized cleanly
	if nodes[0].Attributes[0].Tensor == nil || nodes[1].Attributes[0].Tensor == nil ||
		nodes[2].Attributes[0].Tensor == nil || nodes[3].Attributes[0].Tensor == nil {
		t.Fatal("expected materialized attribute constants")
	}
	// Verify If subgraphs populated
	ifNode := nodes[4]
	if len(ifNode.Attributes) != 2 || ifNode.Attributes[0].Graph == nil || ifNode.Attributes[1].Graph == nil {
		t.Fatalf("expected 2 subgraphs on If node, got %+v", ifNode.Attributes)
	}
	vals := g.Values()
	if len(vals[0].Declarations) == 0 || vals[0].Declarations[0].DataType != Bool {
		t.Fatalf("expected cond Bool, got %+v", vals[0].Declarations)
	}
	// Also test BuildWithResolver error on canceled context
	cancelCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := BuildWithResolver(cancelCtx, model, encodedLength(t, model), Limits{}, nil); err == nil {
		t.Fatal("expected error on canceled context")
	}
}
