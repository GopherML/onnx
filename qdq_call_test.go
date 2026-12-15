package onnx

import (
	"context"
	"errors"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func int8TensorFixture(t *testing.T, shape []int64, values []int8) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewInt8(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func uint8TensorFixture(t *testing.T, shape []int64, values []uint8) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewUint8(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func assertInt8s(t *testing.T, tensor *Tensor, wantShape []int64, wantValues []int8) {
	t.Helper()
	if tensor.DataType() != Int8 {
		t.Fatalf("dtype = %v, want Int8", tensor.DataType())
	}

	if !slices.Equal(tensor.Shape(), wantShape) {
		t.Fatalf("shape = %v, want %v", tensor.Shape(), wantShape)
	}

	got, err := tensor.Int8Values()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(got, wantValues) {
		t.Fatalf("int8 values = %v, want %v", got, wantValues)
	}
}

func assertUint8s(t *testing.T, tensor *Tensor, wantShape []int64, wantValues []uint8) {
	t.Helper()
	if tensor.DataType() != Uint8 {
		t.Fatalf("dtype = %v, want Uint8", tensor.DataType())
	}

	if !slices.Equal(tensor.Shape(), wantShape) {
		t.Fatalf("shape = %v, want %v", tensor.Shape(), wantShape)
	}

	got, err := tensor.Uint8Values()
	if err != nil {
		t.Fatal(err)
	}

	if !slices.Equal(got, wantValues) {
		t.Fatalf("uint8 values = %v, want %v", got, wantValues)
	}
}

func TestInt8AndUint8TensorAndShapeOps(t *testing.T) {
	z8, err := NewTensor(Int8, []int64{2, 2})
	if err != nil {
		t.Fatal(err)
	}

	assertInt8s(t, z8, []int64{2, 2}, []int8{0, 0, 0, 0})
	if z8.ByteSize() != 4 {
		t.Fatalf("Int8 ByteSize = %d, want 4", z8.ByteSize())
	}

	zu8, err := NewTensor(Uint8, []int64{2, 3})
	if err != nil {
		t.Fatal(err)
	}

	assertUint8s(t, zu8, []int64{2, 3}, []uint8{0, 0, 0, 0, 0, 0})
	if zu8.ByteSize() != 6 {
		t.Fatalf("Uint8 ByteSize = %d, want 6", zu8.ByteSize())
	}

	if _, err = z8.Uint8Values(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Int8.Uint8Values err = %v, want ErrInvalidArgument", err)
	}

	if _, err = zu8.Int8Values(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Uint8.Int8Values err = %v, want ErrInvalidArgument", err)
	}

	// Test decoding raw_data and int32_data Initializers + Identity, Reshape, Transpose, Slice, Concat, Gather, Unsqueeze, Squeeze, Shape.
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("int8_uint8_shape_ops"),
			Input: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x_i8", int32(onnxpb.TensorProto_INT8), []int64{2, 2}, true),
				makeONNX12ValueInfo("x_u8", int32(onnxpb.TensorProto_UINT8), []int64{2, 2}, true),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("y_i8", int32(onnxpb.TensorProto_INT8), []int64{2, 2}, true),
				makeONNX12ValueInfo("y_u8", int32(onnxpb.TensorProto_UINT8), []int64{2}, true),
				makeONNX12ValueInfo("y_shape", int32(onnxpb.TensorProto_INT64), []int64{2}, true),
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("c_i8"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{1, 2}, RawData: []byte{0x80, 0x7f}},
				{Name: proto.String("c_u8"), DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)), Dims: []int64{2}, Int32Data: []int32{10, 250}},
				{Name: proto.String("perm_shape"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{2}, Int64Data: []int64{1, 2}},
				{Name: proto.String("ax0"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("gidx"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{1}, Int64Data: []int64{1}},
				{Name: proto.String("s0"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{1}, Int64Data: []int64{0}},
				{Name: proto.String("s1"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{1}, Int64Data: []int64{1}},
			},
			Node: []*onnxpb.NodeProto{
				{Name: proto.String("id"), OpType: proto.String("Identity"), Input: []string{"x_i8"}, Output: []string{"x_i8_id"}},
				{Name: proto.String("tr"), OpType: proto.String("Transpose"), Input: []string{"x_i8_id"}, Output: []string{"x_i8_tr"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("perm"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 0}}}},
				{Name: proto.String("sl"), OpType: proto.String("Slice"), Input: []string{"x_i8_tr", "s0", "s1", "ax0"}, Output: []string{"x_i8_sl"}},
				{Name: proto.String("cat"), OpType: proto.String("Concat"), Input: []string{"x_i8_sl", "c_i8"}, Output: []string{"y_i8"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
				{Name: proto.String("unsq"), OpType: proto.String("Unsqueeze"), Input: []string{"c_u8", "ax0"}, Output: []string{"u8_unsq"}},
				{Name: proto.String("ga"), OpType: proto.String("Gather"), Input: []string{"x_u8", "gidx"}, Output: []string{"u8_ga"}, Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}},
				{Name: proto.String("rs"), OpType: proto.String("Reshape"), Input: []string{"u8_unsq", "perm_shape"}, Output: []string{"u8_rs"}},
				{Name: proto.String("sq"), OpType: proto.String("Squeeze"), Input: []string{"u8_ga", "ax0"}, Output: []string{"y_u8"}},
				{Name: proto.String("sh"), OpType: proto.String("Shape"), Input: []string{"u8_rs"}, Output: []string{"y_shape"}},
			},
		},
	}

	sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	out, err := sess.Run(context.Background(), map[string]*Tensor{
		"x_i8": int8TensorFixture(t, []int64{2, 2}, []int8{1, 2, 3, 4}),
		"x_u8": uint8TensorFixture(t, []int64{2, 2}, []uint8{5, 6, 7, 8}),
	}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertInt8s(t, out[0].Tensor, []int64{2, 2}, []int8{1, 3, -128, 127})
	assertUint8s(t, out[1].Tensor, []int64{2}, []uint8{7, 8})
	assertInt64s(t, out[2].Tensor, []int64{2}, []int64{1, 2})

	// Out-of-range int32_data rejected on load.
	badWire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("bad_int8"),
			Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("c", int32(onnxpb.TensorProto_INT8), []int64{1}, true)},
			Initializer: []*onnxpb.TensorProto{{Name: proto.String("c"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{1}, Int32Data: []int32{200}}},
			Node:        []*onnxpb.NodeProto{{OpType: proto.String("Identity"), Input: []string{"c"}, Output: []string{"c_out"}}},
		},
	}
	if _, loadErr := LoadBytes(context.Background(), modelBytes(t, badWire), Options{}); !errors.Is(loadErr, ErrInvalidModel) {
		t.Fatalf("LoadBytes out-of-range int8 = %v, want ErrInvalidModel", loadErr)
	}
}

func TestCastInt8AndUint8RoundTrips(t *testing.T) {
	onnxType := func(dt DataType) int32 {
		switch dt {
		case Float32:
			return 1
		case Uint8:
			return 2
		case Int8:
			return 3
		case Int32:
			return 6
		case Int64:
			return 7
		case Bool:
			return 9
		case Float16:
			return 10
		default:
			t.Fatalf("unexpected dt %v", dt)
			return 0
		}
	}

	runCast := func(src *Tensor, dstType DataType) *Tensor {
		t.Helper()
		wire := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", onnxType(src.DataType()), nil, false)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", onnxType(dstType), nil, false)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:      proto.String("cast"),
				OpType:    proto.String("Cast"),
				Input:     []string{"x"},
				Output:    []string{"y"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxType(dstType)))}},
			}},
		)
		setDynamicRank(wire.Graph.Input[0], src.Rank())
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{"x": src}, RunOptions{})
		if err != nil {
			t.Fatalf("Cast(%v -> %v) err = %v", src.DataType(), dstType, err)
		}

		return out[0].Tensor
	}

	i8In := int8TensorFixture(t, []int64{4}, []int8{-128, -3, 0, 127})
	u8In := uint8TensorFixture(t, []int64{4}, []uint8{0, 1, 127, 255})

	// Cast to Int8 from all supported dtypes.
	assertInt8s(t, runCast(floatTensor(t, []int64{3}, []float32{-12.9, 0, 12.7}), Int8), []int64{3}, []int8{-12, 0, 12})
	assertInt8s(t, runCast(float16TensorFixture(t, []int64{2}, []uint16{0xC000, 0x4200}), Int8), []int64{2}, []int8{-2, 3})
	assertInt8s(t, runCast(intTensor(t, []int64{2}, []int64{-5, 42}), Int8), []int64{2}, []int8{-5, 42})
	assertInt8s(t, runCast(int32TensorFixture(t, []int64{2}, []int32{-100, 100}), Int8), []int64{2}, []int8{-100, 100})
	assertInt8s(t, runCast(boolTensorFixture(t, []int64{2}, []bool{false, true}), Int8), []int64{2}, []int8{0, 1})
	assertInt8s(t, runCast(i8In, Int8), []int64{4}, []int8{-128, -3, 0, 127})
	assertInt8s(t, runCast(uint8TensorFixture(t, []int64{2}, []uint8{5, 255}), Int8), []int64{2}, []int8{5, -1})

	// Cast to Uint8 from all supported dtypes.
	assertUint8s(t, runCast(floatTensor(t, []int64{3}, []float32{0, 1.9, 200.1}), Uint8), []int64{3}, []uint8{0, 1, 200})
	assertUint8s(t, runCast(float16TensorFixture(t, []int64{2}, []uint16{0x0000, 0x4500}), Uint8), []int64{2}, []uint8{0, 5})
	assertUint8s(t, runCast(intTensor(t, []int64{2}, []int64{0, 250}), Uint8), []int64{2}, []uint8{0, 250})
	assertUint8s(t, runCast(int32TensorFixture(t, []int64{2}, []int32{0, 255}), Uint8), []int64{2}, []uint8{0, 255})
	assertUint8s(t, runCast(boolTensorFixture(t, []int64{2}, []bool{false, true}), Uint8), []int64{2}, []uint8{0, 1})
	assertUint8s(t, runCast(u8In, Uint8), []int64{4}, []uint8{0, 1, 127, 255})
	assertUint8s(t, runCast(int8TensorFixture(t, []int64{2}, []int8{-1, 5}), Uint8), []int64{2}, []uint8{255, 5})

	// Cast from Int8/Uint8 to Float32, Float16, Int64, Int32, Bool.
	assertFloats(t, runCast(i8In, Float32), []int64{4}, []float32{-128, -3, 0, 127})
	assertFloat16Bits(t, runCast(i8In, Float16), []int64{4}, []uint16{0xD800, 0xC200, 0x0000, 0x57F0})
	assertInt64s(t, runCast(i8In, Int64), []int64{4}, []int64{-128, -3, 0, 127})
	assertInt32s(t, runCast(i8In, Int32), []int64{4}, []int32{-128, -3, 0, 127})
	assertBools(t, runCast(i8In, Bool), []int64{4}, []bool{true, true, false, true})

	assertFloats(t, runCast(u8In, Float32), []int64{4}, []float32{0, 1, 127, 255})
	assertFloat16Bits(t, runCast(u8In, Float16), []int64{4}, []uint16{0x0000, 0x3C00, 0x57F0, 0x5BF8})
	assertInt64s(t, runCast(u8In, Int64), []int64{4}, []int64{0, 1, 127, 255})
	assertInt32s(t, runCast(u8In, Int32), []int64{4}, []int32{0, 1, 127, 255})
	assertBools(t, runCast(u8In, Bool), []int64{4}, []bool{false, true, true, true})
}

func TestQuantizeAndDequantizeLinear(t *testing.T) {
	runQDQ := func(opset int64, op string, x, scale, zp *Tensor, outType DataType, attrs ...*onnxpb.AttributeProto) *Tensor {
		t.Helper()
		onnxType := func(dt DataType) int32 {
			switch dt {
			case Float32:
				return int32(onnxpb.TensorProto_FLOAT)
			case Float16:
				return int32(onnxpb.TensorProto_FLOAT16)
			case Int32:
				return int32(onnxpb.TensorProto_INT32)
			case Int8:
				return int32(onnxpb.TensorProto_INT8)
			case Uint8:
				return int32(onnxpb.TensorProto_UINT8)
			default:
				t.Fatalf("unexpected dtype %v", dt)
				return 0
			}
		}

		inInfos := []*onnxpb.ValueInfoProto{
			makeONNX12ValueInfo("x", onnxType(x.DataType()), nil, false),
			makeONNX12ValueInfo("s", onnxType(scale.DataType()), nil, false),
		}
		inNames := []string{"x", "s"}
		feed := map[string]*Tensor{"x": x, "s": scale}
		setDynamicRank(inInfos[0], x.Rank())
		setDynamicRank(inInfos[1], scale.Rank())

		if zp != nil {
			inInfos = append(inInfos, makeONNX12ValueInfo("zp", onnxType(zp.DataType()), nil, false))
			setDynamicRank(inInfos[2], zp.Rank())
			inNames = append(inNames, "zp")
			feed["zp"] = zp
		}

		outInfo := makeONNX12ValueInfo("y", onnxType(outType), nil, false)
		setDynamicRank(outInfo, x.Rank())

		wire := makeONNX12Model(
			opset,
			inInfos,
			[]*onnxpb.ValueInfoProto{outInfo},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("qdq"), OpType: proto.String(op), Input: inNames, Output: []string{"y"}, Attribute: attrs}},
		)

		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), feed, RunOptions{})
		if err != nil {
			t.Fatalf("%s err = %v", op, err)
		}

		return out[0].Tensor
	}

	t.Run("per_tensor_uint8_round_half_to_even_and_saturation", func(t *testing.T) {
		x := floatTensor(t, []int64{8}, []float32{-10.0, 0.5, 1.5, 2.5, 3.5, 128.0, 255.4, float32(math.NaN())})
		s := floatTensor(t, nil, []float32{1.0})
		zp := uint8TensorFixture(t, nil, []uint8{0})

		q := runQDQ(13, "QuantizeLinear", x, s, zp, Uint8)
		assertUint8s(t, q, []int64{8}, []uint8{0, 0, 2, 2, 4, 128, 255, 0})

		// Omitted zero_point defaults to 0, Uint8.
		qNoZP := runQDQ(11, "QuantizeLinear", x, floatTensor(t, []int64{1}, []float32{1.0}), nil, Uint8)
		assertUint8s(t, qNoZP, []int64{8}, []uint8{0, 0, 2, 2, 4, 128, 255, 0})
	})

	t.Run("per_tensor_int8_and_output_dtype", func(t *testing.T) {
		x := floatTensor(t, []int64{6}, []float32{-300, -1.5, -0.5, 0.5, 1.5, 300})
		s := floatTensor(t, nil, []float32{1.0})
		zp := int8TensorFixture(t, nil, []int8{0})

		q := runQDQ(21, "QuantizeLinear", x, s, zp, Int8)
		assertInt8s(t, q, []int64{6}, []int8{-128, -2, 0, 0, 2, 127})

		// Omitted zero_point with output_dtype=3 (INT8) in opset 21.
		qOutDType := runQDQ(21, "QuantizeLinear", x, s, nil, Int8,
			&onnxpb.AttributeProto{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxpb.TensorProto_INT8))},
		)
		assertInt8s(t, qOutDType, []int64{6}, []int8{-128, -2, 0, 0, 2, 127})

		// Omitted zero_point with output_dtype=2 (UINT8) in opset 21.
		qOutU8 := runQDQ(21, "QuantizeLinear", floatTensor(t, []int64{3}, []float32{-1, 2, 300}), s, nil, Uint8,
			&onnxpb.AttributeProto{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(int64(onnxpb.TensorProto_UINT8))},
		)
		assertUint8s(t, qOutU8, []int64{3}, []uint8{0, 2, 255})
	})

	t.Run("per_axis_and_negative_axis", func(t *testing.T) {
		x := floatTensor(t, []int64{2, 3}, []float32{0, 1, 2, 3, 4, 5})
		s := floatTensor(t, []int64{3}, []float32{0.5, 1.0, 2.0})
		zp := int8TensorFixture(t, []int64{3}, []int8{10, 0, -5})

		q := runQDQ(13, "QuantizeLinear", x, s, zp, Int8,
			&onnxpb.AttributeProto{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)},
		)
		// col0: x/0.5 + 10 => [10, 16]; col1: x/1 + 0 => [1, 4]; col2: x/2 - 5 => [-4, -2] (2/2-5=-4, 5/2=2.5->2-5=-3)
		assertInt8s(t, q, []int64{2, 3}, []int8{10, 1, -4, 16, 4, -3})

		dq := runQDQ(13, "DequantizeLinear", q, s, zp, Float32,
			&onnxpb.AttributeProto{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
		)
		assertFloats(t, dq, []int64{2, 3}, []float32{0, 1, 2, 3, 4, 4})
	})

	t.Run("int32_and_float16", func(t *testing.T) {
		// QuantizeLinear with Int32 x and Float16 scale.
		xI32 := int32TensorFixture(t, []int64{3}, []int32{-4, 2, 10})
		sF16 := float16TensorFixture(t, nil, []uint16{0x4000}) // 2.0
		zpU8 := uint8TensorFixture(t, nil, []uint8{5})
		q := runQDQ(13, "QuantizeLinear", xI32, sF16, zpU8, Uint8)
		assertUint8s(t, q, []int64{3}, []uint8{3, 6, 10})

		// QuantizeLinear with Float16 x and Float16 scale.
		xF16 := float16TensorFixture(t, []int64{3}, []uint16{0xC000, 0x3C00, 0x4200})                                                          // -2, 1, 3
		qF16 := runQDQ(19, "QuantizeLinear", xF16, float16TensorFixture(t, nil, []uint16{0x3800}), int8TensorFixture(t, nil, []int8{1}), Int8) // scale 0.5
		assertInt8s(t, qF16, []int64{3}, []int8{-3, 3, 7})

		// DequantizeLinear with Float16 scale -> Float16 output.
		dqF16 := runQDQ(19, "DequantizeLinear", qF16, float16TensorFixture(t, nil, []uint16{0x3800}), int8TensorFixture(t, nil, []int8{1}), Float16)
		assertFloat16Bits(t, dqF16, []int64{3}, []uint16{0xC000, 0x3C00, 0x4200})

		// DequantizeLinear with Int32 x and zero_point=0 (omitted and explicit).
		dqI32Omitted := runQDQ(13, "DequantizeLinear", xI32, floatTensor(t, nil, []float32{0.25}), nil, Float32)
		assertFloats(t, dqI32Omitted, []int64{3}, []float32{-1.0, 0.5, 2.5})

		dqI32Zero := runQDQ(13, "DequantizeLinear", xI32, floatTensor(t, nil, []float32{0.25}), int32TensorFixture(t, nil, []int32{0}), Float32)
		assertFloats(t, dqI32Zero, []int64{3}, []float32{-1.0, 0.5, 2.5})
	})

	t.Run("empty_tensor", func(t *testing.T) {
		q := runQDQ(13, "QuantizeLinear", floatTensor(t, []int64{2, 0, 3}, nil), floatTensor(t, nil, []float32{0.5}), nil, Uint8)
		assertUint8s(t, q, []int64{2, 0, 3}, []uint8{})

		dq := runQDQ(13, "DequantizeLinear", q, floatTensor(t, nil, []float32{0.5}), nil, Float32)
		assertFloats(t, dq, []int64{2, 0, 3}, []float32{})
	})

	t.Run("corpus_test_quantizelinear", func(t *testing.T) {
		data, err := os.ReadFile("testdata/corpus/models/test_quantizelinear.onnx")
		if err != nil {
			t.Fatal(err)
		}

		sess := modelSession(t, loadedModel(t, data, Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{
			"x":            floatTensor(t, []int64{6}, []float32{0, 2, 3, 1000, -254, -1000}),
			"y_scale":      floatTensor(t, nil, []float32{2.0}),
			"y_zero_point": uint8TensorFixture(t, nil, []uint8{128}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertUint8s(t, out[0].Tensor, []int64{6}, []uint8{128, 129, 130, 255, 1, 0})
	})

	t.Run("validation_and_unsupported_errors", func(t *testing.T) {
		checkLoadErr := func(name string, opset int64, op string, in []*onnxpb.ValueInfoProto, out []*onnxpb.ValueInfoProto, attrs []*onnxpb.AttributeProto, wantErr error) {
			t.Helper()
			inNames := make([]string, len(in))
			for i, v := range in {
				inNames[i] = v.GetName()
			}

			wire := makeONNX12Model(opset, in, out, nil, []*onnxpb.NodeProto{{Name: proto.String(name), OpType: proto.String(op), Input: inNames, Output: []string{"y"}, Attribute: attrs}})
			if m, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); m != nil || !errors.Is(err, wantErr) {
				t.Fatalf("%s: got (%v, %v), want %v", name, m, err, wantErr)
			}
		}

		checkLoadErr("saturate_0", 19, "QuantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2}, true), makeONNX12ValueInfo("s", 1, nil, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 2, []int64{2}, true)},
			[]*onnxpb.AttributeProto{{Name: proto.String("saturate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
			ErrUnsupported,
		)

		checkLoadErr("block_size_gt0", 21, "QuantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 4}, true), makeONNX12ValueInfo("s", 1, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 2, []int64{2, 4}, true)},
			[]*onnxpb.AttributeProto{{Name: proto.String("block_size"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			ErrUnsupported,
		)

		checkLoadErr("dq_block_size_gt0", 21, "DequantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 3, []int64{2, 4}, true), makeONNX12ValueInfo("s", 1, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 4}, true)},
			[]*onnxpb.AttributeProto{{Name: proto.String("block_size"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			ErrUnsupported,
		)

		checkLoadErr("output_dtype_mismatch_zp", 21, "QuantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2}, true), makeONNX12ValueInfo("s", 1, nil, true), makeONNX12ValueInfo("zp", 2, nil, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 2, []int64{2}, true)},
			[]*onnxpb.AttributeProto{{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(3)}},
			ErrInvalidModel,
		)

		checkLoadErr("output_dtype_unsupported", 21, "QuantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2}, true), makeONNX12ValueInfo("s", 1, nil, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 2, []int64{2}, true)},
			[]*onnxpb.AttributeProto{{Name: proto.String("output_dtype"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(4)}},
			ErrUnsupported,
		)

		checkLoadErr("opset11_per_axis_rejected", 11, "QuantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 3}, true), makeONNX12ValueInfo("s", 1, []int64{3}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 2, []int64{2, 3}, true)},
			nil,
			ErrInvalidModel,
		)

		checkLoadErr("zp_shape_mismatch", 13, "QuantizeLinear",
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 3}, true), makeONNX12ValueInfo("s", 1, []int64{3}, true), makeONNX12ValueInfo("zp", 2, nil, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 2, []int64{2, 3}, true)},
			nil,
			ErrInvalidModel,
		)

		// Non-zero Int32 zero_point rejected at runtime for DequantizeLinear.
		wireBadI32ZP := makeONNX12Model(
			13,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", 6, []int64{2}, true),
				makeONNX12ValueInfo("s", 1, nil, true),
				makeONNX12ValueInfo("zp", 6, nil, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("dq"), OpType: proto.String("DequantizeLinear"), Input: []string{"x", "s", "zp"}, Output: []string{"y"}}},
		)
		sess := modelSession(t, loadedModel(t, modelBytes(t, wireBadI32ZP), Options{}))
		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"x":  int32TensorFixture(t, []int64{2}, []int32{1, 2}),
			"s":  floatTensor(t, nil, []float32{0.5}),
			"zp": int32TensorFixture(t, nil, []int32{1}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("DequantizeLinear nonzero int32 zp = %v, want ErrInvalidModel", err)
		}
	})
}

func TestQDQConstantFolding(t *testing.T) {
	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("qdq_const_fold"),
			Input: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", int32(onnxpb.TensorProto_FLOAT), []int64{1, 2}, true),
			},
			Output: []*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_FLOAT), []int64{1, 2}, true),
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("w_q"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{2, 2}, Int32Data: []int32{2, -4, 6, 8}},
				{Name: proto.String("w_s"), DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)), Dims: []int64{2}, FloatData: []float32{0.5, 0.25}},
				{Name: proto.String("w_zp"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)), Dims: []int64{2}, Int32Data: []int32{0, 2}},
			},
			Node: []*onnxpb.NodeProto{
				{
					Name:   proto.String("dq_w"),
					OpType: proto.String("DequantizeLinear"),
					Input:  []string{"w_q", "w_s", "w_zp"},
					Output: []string{"w_f32"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("axis"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
					},
				},
				{Name: proto.String("mm"), OpType: proto.String("MatMul"), Input: []string{"x", "w_f32"}, Output: []string{"y"}},
			},
		},
	}

	model := loadedModel(t, modelBytes(t, wire), Options{})
	for _, step := range model.plan.steps {
		if step.Operator == "DequantizeLinear" {
			t.Fatalf("expected weight DequantizeLinear to be folded at load time, found step %+v", step)
		}
	}

	out, err := modelSession(t, model).Run(context.Background(), map[string]*Tensor{
		"x": floatTensor(t, []int64{1, 2}, []float32{1, 2}),
	}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	// w_f32 = [[2*0.5, (-4-2)*0.25], [6*0.5, (8-2)*0.25]] = [[1, -1.5], [3, 1.5]]
	// x * w_f32 = [1*1 + 2*3, 1*(-1.5) + 2*1.5] = [7, 1.5]
	assertFloats(t, out[0].Tensor, []int64{1, 2}, []float32{7, 1.5})
}
