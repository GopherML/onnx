package onnx

import (
	"context"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestPreparedCPUQuantWeights_MatMulInteger_BudgetAndDeduplication(t *testing.T) {
	const (
		mDim = 5
		kDim = 17
		nDim = 13
	)

	bVals := make([]int8, kDim*nDim)
	for i := range bVals {
		bVals[i] = int8((i % 19) - 9)
	}

	bBytes := make([]byte, len(bVals))
	for i, v := range bVals {
		bBytes[i] = byte(v)
	}

	bZP := make([]int8, nDim)
	for i := range bZP {
		bZP[i] = int8((i % 5) - 2)
	}

	bZPBytes := make([]byte, len(bZP))
	for i, v := range bZP {
		bZPBytes[i] = byte(v)
	}

	wire := buildDynamicQuantGraphModel(
		13,
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("a", 2, []int64{mDim, kDim}, true),
			makeONNX12ValueInfo("azp", 2, nil, true),
		},
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("y1", 6, []int64{mDim, nDim}, true),
			makeONNX12ValueInfo("y2", 6, []int64{mDim, nDim}, true),
		},
		[]*onnxpb.TensorProto{
			{Name: proto.String("b"), DataType: proto.Int32(3), Dims: []int64{kDim, nDim}, RawData: bBytes},
			{Name: proto.String("bzp"), DataType: proto.Int32(3), Dims: []int64{nDim}, RawData: bZPBytes},
		},
		[]*onnxpb.NodeProto{
			{Name: proto.String("mm1"), OpType: proto.String("MatMulInteger"), Input: []string{"a", "b", "azp", "bzp"}, Output: []string{"y1"}},
			{Name: proto.String("mm2"), OpType: proto.String("MatMulInteger"), Input: []string{"a", "b", "azp", "bzp"}, Output: []string{"y2"}},
		},
	)

	data := modelBytes(t, wire)
	packedModel := loadedModel(t, data, Options{})
	w0 := packedModel.plan.preparedQuantWeight(0)
	w1 := packedModel.plan.preparedQuantWeight(1)
	if w0 == nil || w1 == nil {
		t.Fatalf("expected prepared quant weights on both steps, got w0=%v w1=%v", w0, w1)
	}

	if w0 != w1 {
		t.Fatalf("expected shared MatMulInteger weight and zero point to be deduplicated")
	}

	tightLimit := packedModel.plan.loadBytes - 1
	unpackedModel := loadedModel(t, data, Options{Limits: Limits{MaxLoadBytes: tightLimit}})
	if unpackedModel.plan.loadBytes > tightLimit {
		t.Fatalf("unpacked loadBytes %d exceeded MaxLoadBytes %d", unpackedModel.plan.loadBytes, tightLimit)
	}

	if unpackedModel.plan.preparedQuantWeight(0) != nil {
		t.Fatalf("expected tight MaxLoadBytes to skip quant weight packing gracefully")
	}

	aVals := make([]uint8, mDim*kDim)
	for i := range aVals {
		aVals[i] = uint8((i * 7) % 251)
	}

	feed := map[string]*Tensor{
		"a":   uint8TensorFixture(t, []int64{mDim, kDim}, aVals),
		"azp": uint8TensorFixture(t, nil, []uint8{113}),
	}

	packedOut, err := modelSession(t, packedModel).Run(context.Background(), feed, RunOptions{})
	if err != nil {
		t.Fatalf("packed Run() err = %v", err)
	}

	unpackedOut, err := modelSession(t, unpackedModel).Run(context.Background(), feed, RunOptions{})
	if err != nil {
		t.Fatalf("unpacked Run() err = %v", err)
	}

	want0, err := unpackedOut[0].Tensor.Int32Values()
	if err != nil {
		t.Fatal(err)
	}

	assertInt32s(t, packedOut[0].Tensor, []int64{mDim, nDim}, want0)
	assertInt32s(t, packedOut[1].Tensor, []int64{mDim, nDim}, want0)
}

func TestPreparedCPUQuantWeights_ConvInteger_BudgetAndDynamicZP(t *testing.T) {
	const (
		inC    = 4
		outC   = 6
		groups = 2
		inH    = 5
		inW    = 6
		kH     = 3
		kW     = 3
	)

	cPerGroup := inC / groups
	wVals := make([]uint8, outC*cPerGroup*kH*kW)
	for i := range wVals {
		wVals[i] = uint8((i*11 + 3) % 255)
	}

	wZP := []uint8{10, 20, 30, 40, 50, 60}
	wire := buildDynamicQuantGraphModel(
		13,
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("x", 2, []int64{1, inC, inH, inW}, true),
			makeONNX12ValueInfo("xzp", 2, nil, true),
		},
		[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, []int64{1, outC, inH, inW}, true)},
		[]*onnxpb.TensorProto{
			{Name: proto.String("w"), DataType: proto.Int32(2), Dims: []int64{outC, int64(cPerGroup), kH, kW}, RawData: wVals},
			{Name: proto.String("wzp"), DataType: proto.Int32(2), Dims: []int64{outC}, RawData: wZP},
		},
		[]*onnxpb.NodeProto{{
			Name:   proto.String("conv"),
			OpType: proto.String("ConvInteger"),
			Input:  []string{"x", "w", "xzp", "wzp"},
			Output: []string{"y"},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(groups)},
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
			},
		}},
	)

	data := modelBytes(t, wire)
	packedModel := loadedModel(t, data, Options{})
	if packedModel.plan.preparedQuantWeight(0) == nil {
		t.Fatal("expected prepared ConvInteger weight under default limits")
	}

	unpackedModel := loadedModel(t, data, Options{Limits: Limits{MaxLoadBytes: packedModel.plan.loadBytes - 1}})
	if unpackedModel.plan.preparedQuantWeight(0) != nil {
		t.Fatal("expected tight MaxLoadBytes to skip ConvInteger weight packing")
	}

	xVals := make([]uint8, inC*inH*inW)
	for i := range xVals {
		xVals[i] = uint8((i*13 + 7) % 253)
	}

	feed := map[string]*Tensor{
		"x":   uint8TensorFixture(t, []int64{1, inC, inH, inW}, xVals),
		"xzp": uint8TensorFixture(t, nil, []uint8{127}),
	}

	packedOut, err := modelSession(t, packedModel).Run(context.Background(), feed, RunOptions{})
	if err != nil {
		t.Fatalf("packed Run() err = %v", err)
	}

	unpackedOut, err := modelSession(t, unpackedModel).Run(context.Background(), feed, RunOptions{})
	if err != nil {
		t.Fatalf("unpacked Run() err = %v", err)
	}

	want, err := unpackedOut[0].Tensor.Int32Values()
	if err != nil {
		t.Fatal(err)
	}

	assertInt32s(t, packedOut[0].Tensor, []int64{1, outC, inH, inW}, want)

	// Dynamic w_zero_point must skip load-time packing and still execute accurately.
	dynWire := buildDynamicQuantGraphModel(
		13,
		[]*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("x", 2, []int64{1, inC, inH, inW}, true),
			makeONNX12ValueInfo("xzp", 2, nil, true),
			makeONNX12ValueInfo("wzp", 2, []int64{outC}, true),
		},
		[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, []int64{1, outC, inH, inW}, true)},
		[]*onnxpb.TensorProto{
			{Name: proto.String("w"), DataType: proto.Int32(2), Dims: []int64{outC, int64(cPerGroup), kH, kW}, RawData: wVals},
		},
		[]*onnxpb.NodeProto{{
			Name:   proto.String("conv"),
			OpType: proto.String("ConvInteger"),
			Input:  []string{"x", "w", "xzp", "wzp"},
			Output: []string{"y"},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(groups)},
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1, 1, 1}},
			},
		}},
	)

	dynModel := loadedModel(t, modelBytes(t, dynWire), Options{})
	if dynModel.plan.preparedQuantWeight(0) != nil {
		t.Fatal("expected dynamic w_zero_point to skip load-time packing")
	}

	dynFeed := map[string]*Tensor{
		"x":   uint8TensorFixture(t, []int64{1, inC, inH, inW}, xVals),
		"xzp": uint8TensorFixture(t, nil, []uint8{127}),
		"wzp": uint8TensorFixture(t, []int64{outC}, slices.Clone(wZP)),
	}

	dynOut, err := modelSession(t, dynModel).Run(context.Background(), dynFeed, RunOptions{})
	if err != nil {
		t.Fatalf("dynamic zp Run() err = %v", err)
	}

	assertInt32s(t, dynOut[0].Tensor, []int64{1, outC, inH, inW}, want)
}
