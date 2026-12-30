package decode

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/emptypb"
)

func TestTensorDecoderReservePayload(t *testing.T) {
	ctx := context.Background()
	wire := &onnxpb.TensorProto{DataType: proto.Int32(1), FloatData: []float32{1}}
	decoder, err := NewTensorDecoder(ctx, wire, 10, TensorLimits{MaxLoadBytes: 30})
	if err != nil {
		t.Fatal(err)
	}

	before, _ := decoder.Usage()
	if err = decoder.ReservePayload(ctx, 30-before); err != nil {
		t.Fatal(err)
	}

	if load, owned := decoder.Usage(); load != 30 || owned != 0 {
		t.Fatalf("reservation usage: %d, %d", load, owned)
	}

	tests := []struct {
		name    string
		decoder *TensorDecoder
		ctx     context.Context
		bytes   int64
		want    error
	}{
		{"excess", decoder, ctx, 1, ErrLimit},
		{"negative", decoder, ctx, -1, ErrInvalidArgument},
		{"nil decoder", nil, ctx, 0, ErrInvalidArgument},
		{"zero decoder", &TensorDecoder{}, ctx, 0, ErrInvalidArgument},
		{"nil context", decoder, nil, 0, ErrInvalidArgument},
	}

	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			if reserveErr := testcase.decoder.ReservePayload(testcase.ctx, testcase.bytes); !errors.Is(reserveErr, testcase.want) {
				t.Fatalf("reservation: %v", reserveErr)
			}

			if load, owned := decoder.Usage(); load != 30 || owned != 0 {
				t.Fatal("failed reservation changed usage")
			}
		})
	}

	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if err = decoder.ReservePayload(cancelled, 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled reservation: %v", err)
	}
}

func TestTensorDecoderLiteralWire(t *testing.T) {
	tests := []struct {
		name     string
		wire     []byte
		shape    []int64
		bits     []uint32
		integers []int64
	}{
		{
			name: "typed float special bits",
			wire: []byte{0x08, 0x05, 0x10, 0x01, 0x22, 0x14,
				0x01, 0x00, 0xc0, 0x7f, 0x00, 0x00, 0x80, 0x7f,
				0x00, 0x00, 0x80, 0xff, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0xc0, 0x3f},
			shape: []int64{5}, bits: []uint32{0x7fc00001, 0x7f800000, 0xff800000, 0x80000000, 0x3fc00000},
		},
		{
			name: "raw float special bits",
			wire: []byte{0x08, 0x05, 0x10, 0x01, 0x4a, 0x14,
				0x01, 0x00, 0xc0, 0x7f, 0x00, 0x00, 0x80, 0x7f,
				0x00, 0x00, 0x80, 0xff, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0xc0, 0x3f},
			shape: []int64{5}, bits: []uint32{0x7fc00001, 0x7f800000, 0xff800000, 0x80000000, 0x3fc00000},
		},
		{
			name: "packed exact integers",
			wire: []byte{0x08, 0x02, 0x10, 0x07, 0x3a, 0x0e,
				0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x81, 0x80, 0x80, 0x08},
			shape: []int64{2}, integers: []int64{-1, 16777217},
		},
		{
			name: "unpacked exact integers",
			wire: []byte{0x08, 0x02, 0x10, 0x07, 0x38,
				0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x38, 0x81, 0x80, 0x80, 0x08},
			shape: []int64{2}, integers: []int64{-1, 16777217},
		},
		{
			name: "raw exact integers and extrema",
			wire: []byte{0x08, 0x04, 0x10, 0x07, 0x4a, 0x20,
				0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
				0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
				0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
				0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f},
			shape: []int64{4}, integers: []int64{-1, 16777217, math.MinInt64, math.MaxInt64},
		},
		{
			name:  "unpacked float scalar",
			wire:  []byte{0x10, 0x01, 0x25, 0x00, 0x00, 0x80, 0x3f},
			shape: []int64{}, bits: []uint32{0x3f800000},
		},
		{
			name:  "raw int scalar",
			wire:  []byte{0x10, 0x07, 0x4a, 0x08, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00},
			shape: []int64{}, integers: []int64{16777217},
		},
		{
			name:  "empty absent payload",
			wire:  []byte{0x08, 0x02, 0x08, 0x00, 0x08, 0x03, 0x10, 0x01},
			shape: []int64{2, 0, 3}, bits: []uint32{},
		},
		{
			name:  "empty present raw payload",
			wire:  []byte{0x08, 0x00, 0x10, 0x07, 0x4a, 0x00},
			shape: []int64{0}, integers: []int64{},
		},
	}

	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			var (
				wire    *onnxpb.TensorProto
				decoder *TensorDecoder
				value   *tensor.Tensor
				err     error
			)

			if wire, err = ParseTensor(context.Background(), testcase.wire, Limits{}); err != nil {
				t.Fatal(err)
			}

			if decoder, err = NewTensorDecoder(context.Background(), wire, int64(len(testcase.wire)), TensorLimits{}); err != nil {
				t.Fatal(err)
			}

			if value, err = decoder.Decode(context.Background(), wire); err != nil {
				t.Fatal(err)
			}

			// Published storage must survive clearing both serialized and decoded data.
			clear(testcase.wire)
			clear(wire.RawData)
			clear(wire.FloatData)
			clear(wire.Int64Data)
			clear(wire.Dims)
			if !reflect.DeepEqual(value.Shape(), testcase.shape) {
				t.Fatalf("shape %v, want %v", value.Shape(), testcase.shape)
			}

			if testcase.bits != nil {
				var floats []float32
				if floats, err = value.Float32Values(); err != nil {
					t.Fatal(err)
				}

				bits := make([]uint32, len(floats))
				for index, item := range floats {
					bits[index] = math.Float32bits(item)
				}

				if !reflect.DeepEqual(bits, testcase.bits) {
					t.Fatalf("float bits %x, want %x", bits, testcase.bits)
				}
			} else {
				var integers []int64
				if integers, err = value.Int64Values(); err != nil {
					t.Fatal(err)
				}

				if !reflect.DeepEqual(integers, testcase.integers) {
					t.Fatalf("integers %v, want %v", integers, testcase.integers)
				}
			}
		})
	}
}

func TestTensorDecoderInvalidValues(t *testing.T) {
	tests := []struct {
		name   string
		value  *onnxpb.TensorProto
		limits TensorLimits
		want   error
		text   string
	}{
		{"missing type", &onnxpb.TensorProto{}, TensorLimits{}, ErrUnsupported, "type 0"},
		{"double type", &onnxpb.TensorProto{DataType: proto.Int32(11)}, TensorLimits{}, ErrUnsupported, "type 11"},
		{"unknown type", &onnxpb.TensorProto{DataType: proto.Int32(999)}, TensorLimits{}, ErrUnsupported, "type 999"},
		{"segment", &onnxpb.TensorProto{Segment: &onnxpb.TensorProto_Segment{}}, TensorLimits{}, ErrUnsupported, "segments"},
		{"external", &onnxpb.TensorProto{DataLocation: onnxpb.TensorProto_EXTERNAL.Enum()}, TensorLimits{}, ErrUnsupported, "data type"},
		{"unknown location", &onnxpb.TensorProto{DataLocation: onnxpb.TensorProto_DataLocation(9).Enum()}, TensorLimits{}, ErrUnsupported, "location 9"},
		{"external metadata", &onnxpb.TensorProto{ExternalData: []*onnxpb.StringStringEntryProto{{Key: proto.String("location"), Value: proto.String("weights.bin")}}}, TensorLimits{}, ErrUnsupported, "external"},
		{"scalar missing value", &onnxpb.TensorProto{DataType: proto.Int32(1)}, TensorLimits{}, ErrInvalidTensor, "count 0, want 1"},
		{"negative dimension", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{-1}}, TensorLimits{}, ErrInvalidTensor, "axis 0"},
		{"negative after zero", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{0, -1}}, TensorLimits{}, ErrInvalidTensor, "axis 1"},
		{"wrong float count", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{2}, FloatData: []float32{1}}, TensorLimits{}, ErrInvalidTensor, "count 1, want 2"},
		{"wrong int count", &onnxpb.TensorProto{DataType: proto.Int32(7), Int64Data: []int64{1, 2}}, TensorLimits{}, ErrInvalidTensor, "count 2, want 1"},
		{"empty with data", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{0}, FloatData: []float32{1}}, TensorLimits{}, ErrInvalidTensor, "want 0"},
		{"short raw float", &onnxpb.TensorProto{DataType: proto.Int32(1), RawData: []byte{0, 0, 0}}, TensorLimits{}, ErrInvalidTensor, "raw byte count 3, want 4"},
		{"long raw int", &onnxpb.TensorProto{DataType: proto.Int32(7), RawData: make([]byte, 9)}, TensorLimits{}, ErrInvalidTensor, "raw byte count 9, want 8"},
		{"present empty scalar raw", &onnxpb.TensorProto{DataType: proto.Int32(1), RawData: []byte{}}, TensorLimits{}, ErrInvalidTensor, "raw byte count 0, want 4"},
		{"conflicting raw float", &onnxpb.TensorProto{DataType: proto.Int32(1), FloatData: []float32{1}, RawData: make([]byte, 4)}, TensorLimits{}, ErrInvalidTensor, "conflicting"},
		{"conflicting empty raw int", &onnxpb.TensorProto{DataType: proto.Int32(7), Int64Data: []int64{1}, RawData: []byte{}}, TensorLimits{}, ErrInvalidTensor, "conflicting"},
		{"float with int payload", &onnxpb.TensorProto{DataType: proto.Int32(1), Int64Data: []int64{1}}, TensorLimits{}, ErrInvalidTensor, "incompatible"},
		{"int with float payload", &onnxpb.TensorProto{DataType: proto.Int32(7), FloatData: []float32{1}}, TensorLimits{}, ErrInvalidTensor, "incompatible"},
		{"int32 payload", &onnxpb.TensorProto{DataType: proto.Int32(1), Int32Data: []int32{1}}, TensorLimits{}, ErrInvalidTensor, "incompatible"},
		{"empty string element", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{0}, StringData: [][]byte{{}}}, TensorLimits{}, ErrInvalidTensor, "incompatible"},
		{"double payload", &onnxpb.TensorProto{DataType: proto.Int32(1), DoubleData: []float64{1}}, TensorLimits{}, ErrInvalidTensor, "incompatible"},
		{"uint64 payload", &onnxpb.TensorProto{DataType: proto.Int32(7), Uint64Data: []uint64{1}}, TensorLimits{}, ErrInvalidTensor, "incompatible"},
		{"rank limit", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{1, 0}}, TensorLimits{MaxRank: 1}, ErrLimit, "rank 2"},
		{"dimension limit after zero", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{0, 3}}, TensorLimits{MaxDimension: 2}, ErrLimit, "axis 1"},
		{"huge allocation", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{1 << 30}}, TensorLimits{}, ErrLimit, "tensor bytes"},
		{"product overflow", &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{math.MaxInt64, 2}}, TensorLimits{MaxDimension: math.MaxInt64}, ErrInvalidTensor, "shape"},
		{"byte overflow", &onnxpb.TensorProto{DataType: proto.Int32(7), Dims: []int64{math.MaxInt64/8 + 1}}, TensorLimits{MaxDimension: math.MaxInt64}, ErrInvalidTensor, "shape"},
	}

	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			testcase.value.Name = proto.String("weight")
			decoder, err := NewTensorDecoder(context.Background(), testcase.value, 0, testcase.limits)
			if err != nil {
				t.Fatal(err)
			}

			beforeLoad, beforeOwned := decoder.Usage()
			value, err := decoder.Decode(context.Background(), testcase.value)
			if value != nil || !errors.Is(err, testcase.want) || !strings.Contains(err.Error(), testcase.text) || !strings.Contains(err.Error(), `"weight"`) {
				t.Fatalf("got %v, %v; want %v containing %q and tensor name", value, err, testcase.want, testcase.text)
			}

			if load, owned := decoder.Usage(); load != beforeLoad || owned != beforeOwned {
				t.Fatalf("failed conversion changed usage: %d, %d", load, owned)
			}
		})
	}
}

func TestTensorDecoderRegistrationAndOwnership(t *testing.T) {
	initializer := &onnxpb.TensorProto{DataType: proto.Int32(7), Dims: []int64{2, 2}, Int64Data: []int64{math.MinInt64, math.MaxInt64, -1, 16777217}}
	constant := &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{1, 2, 1, 2}, FloatData: []float32{1, 2, 3, 4}}
	model := &onnxpb.ModelProto{Graph: &onnxpb.GraphProto{Initializer: []*onnxpb.TensorProto{initializer}, Node: []*onnxpb.NodeProto{{Attribute: []*onnxpb.AttributeProto{{T: constant}}}}}}
	decoder, err := NewTensorDecoder(context.Background(), model, 17, TensorLimits{})
	if err != nil {
		t.Fatal(err)
	}

	for _, wire := range []*onnxpb.TensorProto{initializer, constant} {
		value, decodeErr := decoder.Decode(context.Background(), wire)
		if decodeErr != nil || !reflect.DeepEqual(value.Shape(), wire.Dims) {
			t.Fatalf("nested value: %v, %v", value, decodeErr)
		}
	}

	// Repeated calls own disjoint destinations even for a shared initializer.
	first, err := decoder.Decode(context.Background(), initializer)
	if err != nil {
		t.Fatal(err)
	}

	second, err := decoder.Decode(context.Background(), initializer)
	if err != nil {
		t.Fatal(err)
	}

	if first == second {
		t.Fatal("decodes shared a backend tensor")
	}

	values, err := second.Int64Values()
	if err != nil || !reflect.DeepEqual(values, []int64{math.MinInt64, math.MaxInt64, -1, 16777217}) {
		t.Fatalf("exact extrema lost: %v, %v", values, err)
	}

	if load, owned := decoder.Usage(); load <= owned || owned != 112 {
		t.Fatalf("aggregate copies not charged: %d, %d", load, owned)
	}
}

func TestTensorDecoderInvalidArguments(t *testing.T) {
	wire := &onnxpb.TensorProto{DataType: proto.Int32(1), FloatData: []float32{1}}
	var nilWire *onnxpb.TensorProto
	tests := []struct {
		name    string
		ctx     context.Context
		wire    proto.Message
		encoded int64
	}{
		{"nil context", nil, wire, 0},
		{"nil message", context.Background(), nil, 0},
		{"typed nil message", context.Background(), nilWire, 0},
		{"negative bytes", context.Background(), wire, -1},
		{"foreign protobuf", context.Background(), &emptypb.Empty{}, 0},
	}

	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			value, err := NewTensorDecoder(testcase.ctx, testcase.wire, testcase.encoded, TensorLimits{})
			if value != nil || !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("got %v, %v", value, err)
			}
		})
	}

	decoder, err := NewTensorDecoder(context.Background(), wire, 0, TensorLimits{})
	if err != nil {
		t.Fatal(err)
	}

	var nilDecoder *TensorDecoder
	for _, invalid := range []*TensorDecoder{nilDecoder, {}} {
		if value, decodeErr := invalid.Decode(context.Background(), wire); value != nil || !errors.Is(decodeErr, ErrInvalidArgument) {
			t.Fatalf("invalid decoder: %v, %v", value, decodeErr)
		}
	}

	for _, invalid := range []*onnxpb.TensorProto{nil, {}} {
		if value, decodeErr := decoder.Decode(context.Background(), invalid); value != nil || !errors.Is(decodeErr, ErrInvalidArgument) {
			t.Fatalf("unregistered tensor: %v, %v", value, decodeErr)
		}
	}

	var nilContext context.Context
	if _, err = decoder.Decode(nilContext, wire); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nil decode context: %v", err)
	}

	if load, owned := nilDecoder.Usage(); load != 0 || owned != 0 {
		t.Fatalf("nil decoder usage: %d, %d", load, owned)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if value, decodeErr := NewTensorDecoder(ctx, wire, 0, TensorLimits{}); value != nil || !errors.Is(decodeErr, context.Canceled) {
		t.Fatalf("cancelled constructor: %v, %v", value, decodeErr)
	}

	if value, decodeErr := decoder.Decode(ctx, wire); value != nil || !errors.Is(decodeErr, context.Canceled) {
		t.Fatalf("cancelled decode: %v, %v", value, decodeErr)
	}
}

func TestTensorDecoderRejectedLiteralWire(t *testing.T) {
	tests := []struct {
		name string
		wire []byte
		want error
	}{
		{"truncated raw field", []byte{0x10, 0x01, 0x4a, 0x04, 0x00}, ErrInvalidWire},
		{"partial packed float", []byte{0x10, 0x01, 0x22, 0x01, 0x00}, ErrInvalidWire},
		{"malformed integer", []byte{0x10, 0x07, 0x38, 0x80}, ErrInvalidWire},
		{"scalar missing payload", []byte{0x10, 0x01}, ErrInvalidTensor},
		{"short raw scalar", []byte{0x10, 0x01, 0x4a, 0x03, 0, 0, 0}, ErrInvalidTensor},
		{"typed and raw scalar", []byte{0x10, 0x01, 0x25, 0, 0, 0x80, 0x3f, 0x4a, 0x04, 0, 0, 0x80, 0x3f}, ErrInvalidTensor},
		{"wrong integer count", []byte{0x08, 0x02, 0x10, 0x07, 0x38, 0x01}, ErrInvalidTensor},
	}
	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			wire, err := ParseTensor(context.Background(), testcase.wire, Limits{})
			if err != nil {
				if !errors.Is(err, testcase.want) {
					t.Fatalf("parse: %v, want %v", err, testcase.want)
				}

				return
			}

			decoder, err := NewTensorDecoder(context.Background(), wire, int64(len(testcase.wire)), TensorLimits{})
			if err != nil {
				t.Fatal(err)
			}

			if value, decodeErr := decoder.Decode(context.Background(), wire); value != nil || !errors.Is(decodeErr, testcase.want) {
				t.Fatalf("decode: %v, %v; want %v", value, decodeErr, testcase.want)
			}
		})
	}
}

func TestTensorDecoderExternalValues(t *testing.T) {
	tests := []struct {
		name     string
		dataType int32
		shape    []int64
		bits     []uint64
	}{
		{"float scalar", 1, nil, []uint64{0x80000000}},
		{"float bits", 1, []int64{3}, []uint64{0x7fc00123, 0x3f800000, 0xff800000}},
		{"int64 scalar", 7, nil, []uint64{1<<60 | 7}},
		{"int64 exact", 7, []int64{3}, []uint64{math.MaxUint64, math.MaxInt64, 1 << 63}},
		{"float empty", 1, []int64{0, 3}, nil},
		{"int64 empty", 7, []int64{2, 0}, nil},
	}
	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			width := 4
			if testcase.dataType == 7 {
				width = 8
			}

			raw := make([]byte, len(testcase.bits)*width)
			for index, bits := range testcase.bits {
				if width == 4 {
					binary.LittleEndian.PutUint32(raw[index*width:], uint32(bits))
				} else {
					binary.LittleEndian.PutUint64(raw[index*width:], bits)
				}
			}
			wire := externalTensor(testcase.dataType, testcase.shape, "offset", "0007", "location", "weights", "length", strconv.Itoa(len(raw)))
			reader := &rangeReader{data: append([]byte{}, raw...), step: 3}
			resolver := &rangeResolver{reader: reader}
			decoder, err := NewTensorDecoderWithResolver(context.Background(), wire, 0, TensorLimits{}, resolver)
			if err != nil {
				t.Fatal(err)
			}

			before, _ := decoder.Usage()
			value, err := decoder.Decode(context.Background(), wire)
			if err != nil || reader.closed != 1 || resolver.offset != 7 || resolver.length != int64(len(raw)) {
				t.Fatalf("decode: %v, %v, %+v", value, err, resolver)
			}

			if load, owned := decoder.Usage(); load != before+3*int64(len(raw)) || owned != int64(len(raw)) {
				t.Fatalf("external accounting: %d, %d", load, owned)
			}

			clear(raw)
			if width == 4 {
				values, valueErr := value.Float32Values()
				if valueErr != nil || len(values) != len(testcase.bits) {
					t.Fatalf("values: %v, %v", values, valueErr)
				}

				for index, bits := range testcase.bits {
					if math.Float32bits(values[index]) != uint32(bits) {
						t.Fatalf("float bits: %x, want %x", math.Float32bits(values[index]), bits)
					}
				}
			} else {
				values, valueErr := value.Int64Values()
				if valueErr != nil || len(values) != len(testcase.bits) {
					t.Fatalf("values: %v, %v", values, valueErr)
				}

				for index, bits := range testcase.bits {
					if uint64(values[index]) != bits {
						t.Fatalf("integer bits: %x, want %x", values[index], bits)
					}
				}
			}
		})
	}
}

func TestTensorDecoderExternalAggregateBudgets(t *testing.T) {
	first := externalTensor(1, nil, "location", "shared")
	second := externalTensor(1, nil, "location", "shared")
	wire := &onnxpb.GraphProto{Initializer: []*onnxpb.TensorProto{first, second}}
	baseline, err := NewTensorDecoder(context.Background(), wire, 5, TensorLimits{})
	if err != nil {
		t.Fatal(err)
	}

	base, _ := baseline.Usage()
	tests := []struct {
		name      string
		limits    TensorLimits
		firstErr  error
		secondErr error
	}{
		{"exact", TensorLimits{MaxLoadBytes: base + 24, MaxInitializerBytes: 8}, nil, nil},
		{"staging over", TensorLimits{MaxLoadBytes: base + 11}, ErrLimit, ErrLimit},
		{"aggregate load over", TensorLimits{MaxLoadBytes: base + 23}, nil, ErrLimit},
		{"aggregate owned over", TensorLimits{MaxInitializerBytes: 7}, nil, ErrLimit},
		{"tensor over", TensorLimits{MaxTensorBytes: 3}, ErrLimit, ErrLimit},
	}
	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			resolver := &rangeResolver{}
			decoder, createErr := NewTensorDecoderWithResolver(context.Background(), wire, 5, testcase.limits, resolver)
			if createErr != nil {
				t.Fatal(createErr)
			}

			for index, value := range []*onnxpb.TensorProto{first, second} {
				beforeLoad, beforeOwned := decoder.Usage()
				beforeCalls := resolver.calls
				reader := &rangeReader{data: []byte{0, 0, 128, 63}}
				resolver.reader = reader
				result, decodeErr := decoder.Decode(context.Background(), value)
				want := []error{testcase.firstErr, testcase.secondErr}[index]
				if !errors.Is(decodeErr, want) || (decodeErr == nil && result == nil) {
					t.Fatalf("decode %d: %v, %v", index, result, decodeErr)
				}

				load, owned := decoder.Usage()
				if want != nil {
					if load != beforeLoad || owned != beforeOwned || resolver.calls != beforeCalls || reader.closed != 0 {
						t.Fatal("budget failure performed I/O or retained reservation")
					}
				} else if load != beforeLoad+12 || owned != beforeOwned+4 || reader.closed != 1 {
					t.Fatalf("successful external usage: %d %d %+v", load, owned, reader)
				}
			}
		})
	}
}

func TestTensorDecoderExternalCancellation(t *testing.T) {
	for _, dataType := range []int32{1, 7} {
		wire := externalTensor(dataType, []int64{2048}, "location", "weights")
		width := 4
		if dataType == 7 {
			width = 8
		}

		for boundary := 1; boundary <= 8; boundary++ {
			reader := &rangeReader{data: make([]byte, 2048*width)}
			resolver := &rangeResolver{reader: reader}
			decoder, err := NewTensorDecoderWithResolver(context.Background(), wire, 0, TensorLimits{}, resolver)
			if err != nil {
				t.Fatal(err)
			}

			before, _ := decoder.Usage()
			ctx := newCancelContext(boundary)
			value, decodeErr := decoder.Decode(ctx, wire)
			ctx.cancel()
			if value != nil || !errors.Is(decodeErr, context.Canceled) || reader.closed != resolver.calls {
				t.Fatalf("type %d boundary %d: result %t, %v; calls %d closes %d", dataType, boundary, value != nil, decodeErr, resolver.calls, reader.closed)
			}

			if load, owned := decoder.Usage(); load != before || owned != 0 {
				t.Fatal("cancelled conversion retained reservation")
			}
		}
	}
}

func TestTensorDecoderBool(t *testing.T) {
	ctx := context.Background()
	tests := []struct {
		name      string
		wire      *onnxpb.TensorProto
		wantShape []int64
		wantBools []bool
		wantErr   error
	}{
		{
			name: "raw_data_bool",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("b_raw"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:     []int64{2, 2},
				RawData:  []byte{0, 1, 2, 255},
			},
			wantShape: []int64{2, 2},
			wantBools: []bool{false, true, true, true},
		},
		{
			name: "int32_data_bool",
			wire: &onnxpb.TensorProto{
				Name:      proto.String("b_i32"),
				DataType:  proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:      []int64{4},
				Int32Data: []int32{0, 1, -1, 42},
			},
			wantShape: []int64{4},
			wantBools: []bool{false, true, true, true},
		},
		{
			name: "scalar_bool",
			wire: &onnxpb.TensorProto{
				Name:      proto.String("b_scalar"),
				DataType:  proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Int32Data: []int32{1},
			},
			wantShape: []int64{},
			wantBools: []bool{true},
		},
		{
			name: "empty_bool",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("b_empty"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:     []int64{0, 3},
			},
			wantShape: []int64{0, 3},
			wantBools: []bool{},
		},
		{
			name: "raw_length_mismatch",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:     []int64{3},
				RawData:  []byte{0, 1},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "int32_length_mismatch",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:      []int64{3},
				Int32Data: []int32{0, 1},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "conflicting_raw_and_int32",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:      []int64{1},
				RawData:   []byte{1},
				Int32Data: []int32{1},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "incompatible_float_data",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:      []int64{1},
				FloatData: []float32{1},
			},
			wantErr: ErrInvalidTensor,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decoder, err := NewTensorDecoder(ctx, tt.wire, 16, TensorLimits{})
			if err != nil {
				t.Fatal(err)
			}

			numeric, shape, bools, err := decoder.DecodeValue(ctx, tt.wire)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("DecodeValue error = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || numeric != nil {
				t.Fatalf("DecodeValue = (%v, %v, %v), err = %v", numeric, shape, bools, err)
			}

			if !reflect.DeepEqual(shape, tt.wantShape) || !reflect.DeepEqual(bools, tt.wantBools) {
				t.Fatalf("DecodeValue got shape=%v bools=%v, want shape=%v bools=%v", shape, bools, tt.wantShape, tt.wantBools)
			}
		})
	}

	wire := &onnxpb.TensorProto{
		DataType:  proto.Int32(int32(onnxpb.TensorProto_BOOL)),
		Dims:      []int64{1},
		Int32Data: []int32{1},
	}
	decoder, err := NewTensorDecoder(ctx, wire, 8, TensorLimits{})
	if err != nil {
		t.Fatal(err)
	}

	if numeric, decodeErr := decoder.Decode(ctx, wire); numeric != nil || !errors.Is(decodeErr, ErrUnsupported) {
		t.Fatalf("Decode(BOOL) = %v, %v; want ErrUnsupported", numeric, decodeErr)
	}
}

func TestDecodeInt32AndFloat16(t *testing.T) {
	ctx := context.Background()

	type testcase struct {
		name        string
		wire        *onnxpb.TensorProto
		resolver    ExternalDataResolver
		wantType    tensor.DataType
		wantShape   []int64
		wantInt32   []int32
		wantFloat16 []uint16
		wantErr     error
	}

	tests := []testcase{
		{
			name: "int32_raw_le",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_INT32)),
				Dims:     []int64{2},
				RawData:  []byte{0xff, 0xff, 0xff, 0xff, 0x2a, 0x00, 0x00, 0x00},
			},
			wantType:  Int32,
			wantShape: []int64{2},
			wantInt32: []int32{-1, 42},
		},
		{
			name: "int32_typed_data",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_INT32)),
				Dims:      []int64{1, 3},
				Int32Data: []int32{-100, 0, 123456},
			},
			wantType:  Int32,
			wantShape: []int64{1, 3},
			wantInt32: []int32{-100, 0, 123456},
		},
		{
			name: "int32_empty",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_INT32)),
				Dims:     []int64{0, 2},
			},
			wantType:  Int32,
			wantShape: []int64{0, 2},
			wantInt32: []int32{},
		},
		{
			name: "float16_raw_le",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:     []int64{3},
				RawData:  []byte{0x00, 0x3c, 0x00, 0x80, 0x00, 0x7e},
			},
			wantType:    Float16,
			wantShape:   []int64{3},
			wantFloat16: []uint16{0x3c00, 0x8000, 0x7e00},
		},
		{
			name: "float16_int32_data_low16",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:      []int64{2},
				Int32Data: []int32{0x3c00, 0x7c00},
			},
			wantType:    Float16,
			wantShape:   []int64{2},
			wantFloat16: []uint16{0x3c00, 0x7c00},
		},
		{
			name: "float16_external",
			wire: &onnxpb.TensorProto{
				DataType:     proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:         []int64{2},
				DataLocation: onnxpb.TensorProto_EXTERNAL.Enum(),
				ExternalData: []*onnxpb.StringStringEntryProto{
					{Key: proto.String("location"), Value: proto.String("w.bin")},
					{Key: proto.String("offset"), Value: proto.String("0")},
					{Key: proto.String("length"), Value: proto.String("4")},
				},
			},
			resolver:    &rangeResolver{reader: &rangeReader{data: []byte{0x00, 0x3c, 0x00, 0xc0}}},
			wantType:    Float16,
			wantShape:   []int64{2},
			wantFloat16: []uint16{0x3c00, 0xc000},
		},
		{
			name: "int32_raw_length_mismatch",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_INT32)),
				Dims:     []int64{2},
				RawData:  []byte{1, 2, 3, 4},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "float16_raw_length_mismatch",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:     []int64{2},
				RawData:  []byte{1, 2},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "float16_incompatible_float_data",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:      []int64{1},
				FloatData: []float32{1.0},
			},
			wantErr: ErrInvalidTensor,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decoder, err := NewTensorDecoderWithResolver(ctx, tt.wire, 16, TensorLimits{}, tt.resolver)
			if err != nil {
				t.Fatal(err)
			}

			decoded, err := decoder.DecodeTensor(ctx, tt.wire)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("DecodeTensor error = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("DecodeTensor error = %v", err)
			}

			if decoded.DataType != tt.wantType || !reflect.DeepEqual(decoded.Shape, tt.wantShape) {
				t.Fatalf("DecodeTensor meta = (%v, %v), want (%v, %v)", decoded.DataType, decoded.Shape, tt.wantType, tt.wantShape)
			}

			if tt.wantInt32 != nil && !reflect.DeepEqual(decoded.Int32s, tt.wantInt32) {
				t.Fatalf("Int32s = %v, want %v", decoded.Int32s, tt.wantInt32)
			}

			if tt.wantFloat16 != nil && !reflect.DeepEqual(decoded.Float16s, tt.wantFloat16) {
				t.Fatalf("Float16s = %v, want %v", decoded.Float16s, tt.wantFloat16)
			}
		})
	}
}

func TestDecodeInt8AndUint8(t *testing.T) {
	ctx := context.Background()

	type testcase struct {
		name      string
		wire      *onnxpb.TensorProto
		resolver  ExternalDataResolver
		wantType  tensor.DataType
		wantShape []int64
		wantInt8  []int8
		wantUint8 []uint8
		wantErr   error
	}

	tests := []testcase{
		{
			name: "int8_raw",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:     []int64{3},
				RawData:  []byte{0x80, 0xff, 0x7f},
			},
			wantType:  Int8,
			wantShape: []int64{3},
			wantInt8:  []int8{-128, -1, 127},
		},
		{
			name: "int8_int32_data",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:      []int64{2, 2},
				Int32Data: []int32{-128, -5, 0, 127},
			},
			wantType:  Int8,
			wantShape: []int64{2, 2},
			wantInt8:  []int8{-128, -5, 0, 127},
		},
		{
			name: "int8_int32_data_out_of_range_high",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:      []int64{1},
				Int32Data: []int32{128},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "int8_int32_data_out_of_range_low",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:      []int64{1},
				Int32Data: []int32{-129},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "uint8_raw",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:     []int64{3},
				RawData:  []byte{0, 128, 255},
			},
			wantType:  Uint8,
			wantShape: []int64{3},
			wantUint8: []uint8{0, 128, 255},
		},
		{
			name: "uint8_int32_data",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:      []int64{2},
				Int32Data: []int32{0, 255},
			},
			wantType:  Uint8,
			wantShape: []int64{2},
			wantUint8: []uint8{0, 255},
		},
		{
			name: "uint8_int32_data_out_of_range_high",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:      []int64{1},
				Int32Data: []int32{256},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "uint8_int32_data_out_of_range_low",
			wire: &onnxpb.TensorProto{
				DataType:  proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:      []int64{1},
				Int32Data: []int32{-1},
			},
			wantErr: ErrInvalidTensor,
		},
		{
			name: "uint8_empty",
			wire: &onnxpb.TensorProto{
				DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:     []int64{0, 3},
			},
			wantType:  Uint8,
			wantShape: []int64{0, 3},
			wantUint8: []uint8{},
		},
		{
			name: "int8_external",
			wire: &onnxpb.TensorProto{
				DataType:     proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:         []int64{2},
				DataLocation: onnxpb.TensorProto_EXTERNAL.Enum(),
				ExternalData: []*onnxpb.StringStringEntryProto{
					{Key: proto.String("location"), Value: proto.String("q.bin")},
					{Key: proto.String("offset"), Value: proto.String("0")},
					{Key: proto.String("length"), Value: proto.String("2")},
				},
			},
			resolver:  &rangeResolver{reader: &rangeReader{data: []byte{0xfe, 0x05}}},
			wantType:  Int8,
			wantShape: []int64{2},
			wantInt8:  []int8{-2, 5},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			decoder, err := NewTensorDecoderWithResolver(ctx, tt.wire, 16, TensorLimits{}, tt.resolver)
			if err != nil {
				t.Fatal(err)
			}

			decoded, err := decoder.DecodeTensor(ctx, tt.wire)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("DecodeTensor error = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("DecodeTensor error = %v", err)
			}

			if decoded.DataType != tt.wantType || !reflect.DeepEqual(decoded.Shape, tt.wantShape) {
				t.Fatalf("DecodeTensor meta = (%v, %v), want (%v, %v)", decoded.DataType, decoded.Shape, tt.wantType, tt.wantShape)
			}

			if tt.wantInt8 != nil && !reflect.DeepEqual(decoded.Int8s, tt.wantInt8) {
				t.Fatalf("Int8s = %v, want %v", decoded.Int8s, tt.wantInt8)
			}

			if tt.wantUint8 != nil && !reflect.DeepEqual(decoded.Uint8s, tt.wantUint8) {
				t.Fatalf("Uint8s = %v, want %v", decoded.Uint8s, tt.wantUint8)
			}
		})
	}
}

func TestTensorDecoderUnsupportedTypePreservesUsage(t *testing.T) {
	ctx := context.Background()

	type testcase struct {
		name     string
		wire     *onnxpb.TensorProto
		useValue bool
		external bool
	}

	tests := []testcase{
		{
			name: "decode_bool",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("b"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_BOOL)),
				Dims:     []int64{2},
				RawData:  []byte{0, 1},
			},
		},
		{
			name: "decode_int32",
			wire: &onnxpb.TensorProto{
				Name:      proto.String("i32"),
				DataType:  proto.Int32(int32(onnxpb.TensorProto_INT32)),
				Dims:      []int64{2},
				Int32Data: []int32{10, 20},
			},
		},
		{
			name: "decode_float16",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("f16"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:     []int64{2},
				RawData:  []byte{0x00, 0x3c, 0x00, 0x40},
			},
		},
		{
			name: "decode_int8",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("i8"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:     []int64{2},
				RawData:  []byte{0x80, 0x7f},
			},
		},
		{
			name: "decode_uint8",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("u8"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:     []int64{2},
				RawData:  []byte{1, 2},
			},
		},
		{
			name: "decode_uint8_external",
			wire: &onnxpb.TensorProto{
				Name:         proto.String("u8_ext"),
				DataType:     proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:         []int64{2},
				DataLocation: onnxpb.TensorProto_EXTERNAL.Enum(),
				ExternalData: []*onnxpb.StringStringEntryProto{
					{Key: proto.String("location"), Value: proto.String("weights.bin")},
					{Key: proto.String("offset"), Value: proto.String("0")},
					{Key: proto.String("length"), Value: proto.String("2")},
				},
			},
			external: true,
		},
		{
			name: "decode_value_int32",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("i32_val"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_INT32)),
				Dims:     []int64{2},
				RawData:  []byte{1, 0, 0, 0, 2, 0, 0, 0},
			},
			useValue: true,
		},
		{
			name: "decode_value_float16",
			wire: &onnxpb.TensorProto{
				Name:      proto.String("f16_val"),
				DataType:  proto.Int32(int32(onnxpb.TensorProto_FLOAT16)),
				Dims:      []int64{2},
				Int32Data: []int32{0x3c00, 0x4000},
			},
			useValue: true,
		},
		{
			name: "decode_value_int8",
			wire: &onnxpb.TensorProto{
				Name:      proto.String("i8_val"),
				DataType:  proto.Int32(int32(onnxpb.TensorProto_INT8)),
				Dims:      []int64{2},
				Int32Data: []int32{-1, 1},
			},
			useValue: true,
		},
		{
			name: "decode_value_uint8",
			wire: &onnxpb.TensorProto{
				Name:     proto.String("u8_val"),
				DataType: proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:     []int64{2},
				RawData:  []byte{3, 4},
			},
			useValue: true,
		},
		{
			name: "decode_value_uint8_external",
			wire: &onnxpb.TensorProto{
				Name:         proto.String("u8_val_ext"),
				DataType:     proto.Int32(int32(onnxpb.TensorProto_UINT8)),
				Dims:         []int64{2},
				DataLocation: onnxpb.TensorProto_EXTERNAL.Enum(),
				ExternalData: []*onnxpb.StringStringEntryProto{
					{Key: proto.String("location"), Value: proto.String("weights.bin")},
					{Key: proto.String("offset"), Value: proto.String("0")},
					{Key: proto.String("length"), Value: proto.String("2")},
				},
			},
			useValue: true,
			external: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				resolver *rangeResolver
				decoder  *TensorDecoder
				err      error
			)

			if tt.external {
				resolver = &rangeResolver{reader: &rangeReader{data: []byte{1, 2}}}
				decoder, err = NewTensorDecoderWithResolver(ctx, tt.wire, 16, TensorLimits{}, resolver)
			} else {
				decoder, err = NewTensorDecoder(ctx, tt.wire, 16, TensorLimits{})
			}

			if err != nil {
				t.Fatal(err)
			}

			beforeLoad, beforeOwned := decoder.Usage()
			if tt.useValue {
				numeric, shape, bools, decodeErr := decoder.DecodeValue(ctx, tt.wire)
				if numeric != nil || shape != nil || bools != nil || !errors.Is(decodeErr, ErrUnsupported) {
					t.Fatalf("DecodeValue = (%v, %v, %v), err = %v; want nil, ErrUnsupported", numeric, shape, bools, decodeErr)
				}
			} else {
				numeric, decodeErr := decoder.Decode(ctx, tt.wire)
				if numeric != nil || !errors.Is(decodeErr, ErrUnsupported) {
					t.Fatalf("Decode = %v, err = %v; want nil, ErrUnsupported", numeric, decodeErr)
				}
			}

			if load, owned := decoder.Usage(); load != beforeLoad || owned != beforeOwned {
				t.Fatalf("Usage changed on ErrUnsupported: got (%d, %d), want (%d, %d)", load, owned, beforeLoad, beforeOwned)
			}

			if resolver != nil && resolver.calls != 0 {
				t.Fatalf("external resolver called %d times on ErrUnsupported, want 0", resolver.calls)
			}
		})
	}
}

func TestTensorDecoderMaterialize(t *testing.T) {
	ctx := context.Background()
	wire := &onnxpb.TensorProto{DataType: proto.Int32(1), FloatData: []float32{1}}

	t.Run("success_float32_and_int64", func(t *testing.T) {
		decoder, err := NewTensorDecoder(ctx, wire, 8, TensorLimits{})
		if err != nil {
			t.Fatal(err)
		}

		beforeLoad, beforeOwned := decoder.Usage()

		fScalar, err := decoder.Materialize(ctx, nil, []float32{2.5}, nil, tensor.Float32)
		if err != nil {
			t.Fatalf("Materialize float32 scalar: %v", err)
		}

		if got, err := fScalar.Float32Values(); err != nil || !reflect.DeepEqual(got, []float32{2.5}) {
			t.Fatalf("float32 scalar values = %v, err = %v", got, err)
		}

		iMat, err := decoder.Materialize(ctx, []int64{2, 2}, nil, []int64{10, -20, 30, -40}, tensor.Int64)
		if err != nil {
			t.Fatalf("Materialize int64 2x2: %v", err)
		}

		if !reflect.DeepEqual(iMat.Shape(), []int64{2, 2}) {
			t.Fatalf("int64 shape = %v, want [2 2]", iMat.Shape())
		}

		if got, err := iMat.Int64Values(); err != nil || !reflect.DeepEqual(got, []int64{10, -20, 30, -40}) {
			t.Fatalf("int64 values = %v, err = %v", got, err)
		}

		load, owned := decoder.Usage()
		if load != beforeLoad+4+32 || owned != beforeOwned+4+32 {
			t.Fatalf("Usage = (%d, %d), want (%d, %d)", load, owned, beforeLoad+36, beforeOwned+36)
		}
	})

	t.Run("errors_and_limits_preserve_usage", func(t *testing.T) {
		var nilDecoder *TensorDecoder
		if out, err := nilDecoder.Materialize(ctx, nil, []float32{1}, nil, tensor.Float32); out != nil || !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("nil decoder = %v, %v", out, err)
		}

		if out, err := (&TensorDecoder{}).Materialize(ctx, nil, []float32{1}, nil, tensor.Float32); out != nil || !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("zero decoder = %v, %v", out, err)
		}

		decoder, err := NewTensorDecoder(ctx, wire, 0, TensorLimits{MaxInitializerBytes: 12, MaxLoadBytes: 24})
		if err != nil {
			t.Fatal(err)
		}

		var nilContext context.Context
		if out, err := decoder.Materialize(nilContext, nil, []float32{1}, nil, tensor.Float32); out != nil || !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("nil ctx = %v, %v", out, err)
		}

		cancelled, cancel := context.WithCancel(ctx)
		cancel()
		if out, err := decoder.Materialize(cancelled, nil, []float32{1}, nil, tensor.Float32); out != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled ctx = %v, %v", out, err)
		}

		beforeLoad, beforeOwned := decoder.Usage()
		tests := []struct {
			name     string
			shape    []int64
			floats   []float32
			integers []int64
			dtype    tensor.DataType
			wantErr  error
		}{
			{"unsupported_bool", []int64{1}, nil, nil, Bool, ErrUnsupported},
			{"negative_dim", []int64{-1}, []float32{1}, nil, tensor.Float32, ErrInvalidTensor},
			{"count_mismatch", []int64{2}, []float32{1}, nil, tensor.Float32, ErrInvalidTensor},
			{"initializer_limit", []int64{4}, []float32{1, 2, 3, 4}, nil, tensor.Float32, ErrLimit},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				out, matErr := decoder.Materialize(ctx, tc.shape, tc.floats, tc.integers, tc.dtype)
				if out != nil || !errors.Is(matErr, tc.wantErr) {
					t.Fatalf("Materialize = %v, %v; want nil, %v", out, matErr, tc.wantErr)
				}

				if load, owned := decoder.Usage(); load != beforeLoad || owned != beforeOwned {
					t.Fatalf("Usage changed on error: (%d, %d) != (%d, %d)", load, owned, beforeLoad, beforeOwned)
				}
			})
		}

		// Also cover MaxLoadBytes limit specifically while MaxInitializerBytes still has room.
		loadLimited, err := NewTensorDecoder(ctx, wire, 8, TensorLimits{MaxLoadBytes: 18, MaxInitializerBytes: 64})
		if err != nil {
			t.Fatal(err)
		}

		bLoad, bOwned := loadLimited.Usage()
		if out, err := loadLimited.Materialize(ctx, []int64{2}, []float32{1, 2}, nil, tensor.Float32); out != nil || !errors.Is(err, ErrLimit) {
			t.Fatalf("load limit = %v, %v; want ErrLimit", out, err)
		}

		if load, owned := loadLimited.Usage(); load != bLoad || owned != bOwned {
			t.Fatalf("load-limited Usage changed: (%d, %d) != (%d, %d)", load, owned, bLoad, bOwned)
		}
	})
}

func TestValidateShapeAndResolverErrors(t *testing.T) {
	maxIdx := int64(int(^uint(0) >> 1))
	tests := []struct {
		name      string
		shape     []int64
		dtype     tensor.DataType
		wantElems int64
		wantBytes int64
		wantErr   bool
	}{
		{"empty_uint8", []int64{2, 0, 3}, Uint8, 0, 0, false},
		{"empty_float16", []int64{0, 4}, Float16, 0, 0, false},
		{"empty_int32", []int64{3, 0}, Int32, 0, 0, false},
		{"negative_dim", []int64{2, -1}, Int8, 0, 0, true},
		{"product_overflow", []int64{maxIdx, 2}, Bool, 0, 0, true},
		{"float16_byte_overflow", []int64{maxIdx/2 + 1}, Float16, 0, 0, true},
		{"int32_byte_overflow", []int64{maxIdx/4 + 1}, Int32, 0, 0, true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			elems, bytes, err := ValidateShape(tc.shape, tc.dtype)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("ValidateShape(%v, %v) succeeded (%d, %d), want error", tc.shape, tc.dtype, elems, bytes)
				}

				return
			}

			if err != nil || elems != tc.wantElems || bytes != tc.wantBytes {
				t.Fatalf("ValidateShape = (%d, %d, %v), want (%d, %d, nil)", elems, bytes, err, tc.wantElems, tc.wantBytes)
			}
		})
	}

	var nilContext context.Context
	if dec, err := NewTensorDecoderWithResolver(nilContext, &onnxpb.TensorProto{}, 0, TensorLimits{}, nil); dec != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewTensorDecoderWithResolver(nil ctx) = %v, %v; want ErrInvalidArgument", dec, err)
	}
}
