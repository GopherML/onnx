package onnx_test

import (
	"errors"
	"math"
	"reflect"
	"sync"
	"testing"

	"github.com/GopherML/onnx"
)

func TestTensorConstruction(t *testing.T) {
	type testcase struct {
		name     string
		dataType onnx.DataType
		shape    []int64
		elements int64
		bytes    int64
	}

	tests := []testcase{
		{name: "float scalar", dataType: onnx.Float32, elements: 1, bytes: 4},
		{name: "int scalar", dataType: onnx.Int64, shape: []int64{}, elements: 1, bytes: 8},
		{name: "float empty", dataType: onnx.Float32, shape: []int64{0, 3}},
		{name: "int empty", dataType: onnx.Int64, shape: []int64{2, 0, 3}},
		{name: "matrix", dataType: onnx.Float32, shape: []int64{2, 3}, elements: 6, bytes: 24},
		{name: "rank four", dataType: onnx.Int64, shape: []int64{1, 2, 2, 3}, elements: 12, bytes: 96},
		{name: "bool scalar", dataType: onnx.Bool, elements: 1, bytes: 1},
		{name: "bool empty", dataType: onnx.Bool, shape: []int64{0, 3}},
		{name: "bool matrix", dataType: onnx.Bool, shape: []int64{2, 3}, elements: 6, bytes: 6},
		{name: "int32 scalar", dataType: onnx.Int32, elements: 1, bytes: 4},
		{name: "int32 empty", dataType: onnx.Int32, shape: []int64{0, 3}},
		{name: "int32 matrix", dataType: onnx.Int32, shape: []int64{2, 3}, elements: 6, bytes: 24},
		{name: "float16 scalar", dataType: onnx.Float16, elements: 1, bytes: 2},
		{name: "float16 empty", dataType: onnx.Float16, shape: []int64{0, 3}},
		{name: "float16 matrix", dataType: onnx.Float16, shape: []int64{2, 3}, elements: 6, bytes: 12},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				value *onnx.Tensor
				err   error
			)

			if value, err = onnx.NewTensor(tt.dataType, tt.shape); err != nil {
				t.Fatal(err)
			}

			if err = value.Validate(); err != nil {
				t.Fatal(err)
			}

			if value.DataType() != tt.dataType || value.Rank() != len(tt.shape) || value.Len() != tt.elements || value.ByteSize() != tt.bytes {
				t.Fatalf("metadata: dtype %v, rank %d, elements %d, bytes %d", value.DataType(), value.Rank(), value.Len(), value.ByteSize())
			}

			if shape := value.Shape(); len(shape) != len(tt.shape) || (len(shape) > 0 && !reflect.DeepEqual(shape, tt.shape)) {
				t.Fatalf("shape: got %v, want %v", shape, tt.shape)
			}

			if tt.dataType == onnx.Float32 {
				var values []float32
				if values, err = value.Float32Values(); err != nil {
					t.Fatal(err)
				}

				if !reflect.DeepEqual(values, make([]float32, tt.elements)) {
					t.Fatalf("nonzero initial float values: %v", values)
				}

				if _, err = value.Int64Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
					t.Fatalf("integer accessor accepted float storage: %v", err)
				}

				return
			}

			if tt.dataType == onnx.Bool {
				var bools []bool
				if bools, err = value.BoolValues(); err != nil {
					t.Fatal(err)
				}

				if !reflect.DeepEqual(bools, make([]bool, tt.elements)) {
					t.Fatalf("nonzero initial bool values: %v", bools)
				}

				if _, err = value.Float32Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
					t.Fatalf("float accessor accepted bool storage: %v", err)
				}

				if _, err = value.Int64Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
					t.Fatalf("integer accessor accepted bool storage: %v", err)
				}

				return
			}

			if tt.dataType == onnx.Int32 {
				var int32s []int32
				if int32s, err = value.Int32Values(); err != nil {
					t.Fatal(err)
				}

				if !reflect.DeepEqual(int32s, make([]int32, tt.elements)) {
					t.Fatalf("nonzero initial int32 values: %v", int32s)
				}

				if _, err = value.Float32Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
					t.Fatalf("float accessor accepted int32 storage: %v", err)
				}

				return
			}

			if tt.dataType == onnx.Float16 {
				var bits []uint16
				if bits, err = value.Float16Values(); err != nil {
					t.Fatal(err)
				}

				if !reflect.DeepEqual(bits, make([]uint16, tt.elements)) {
					t.Fatalf("nonzero initial float16 bits: %v", bits)
				}

				if _, err = value.Int32Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
					t.Fatalf("int32 accessor accepted float16 storage: %v", err)
				}

				return
			}

			var integers []int64
			if integers, err = value.Int64Values(); err != nil {
				t.Fatal(err)
			}

			if !reflect.DeepEqual(integers, make([]int64, tt.elements)) {
				t.Fatalf("nonzero initial integer values: %v", integers)
			}

			if _, err = value.Float32Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
				t.Fatalf("float accessor accepted integer storage: %v", err)
			}
		})
	}
}

func TestTensorTypedScalarAndEmpty(t *testing.T) {
	type testcase struct {
		name     string
		shape    []int64
		floats   []float32
		integers []int64
	}

	tests := []testcase{
		{name: "scalar", floats: []float32{3.5}, integers: []int64{16777217}},
		{name: "empty", shape: []int64{2, 0, 3}, floats: []float32{}, integers: []int64{}},
		{name: "rank four", shape: []int64{1, 1, 1, 2}, floats: []float32{3, 5}, integers: []int64{16777217, -16777217}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				floats   *onnx.Tensor
				integers *onnx.Tensor
				actual   []float32
				exact    []int64
				err      error
			)

			if floats, err = onnx.NewFloat32(tt.shape, tt.floats); err != nil {
				t.Fatal(err)
			}

			if actual, err = floats.Float32Values(); err != nil {
				t.Fatal(err)
			}

			if !reflect.DeepEqual(actual, tt.floats) || floats.Rank() != len(tt.shape) {
				t.Fatalf("float values: %v, shape %v", actual, floats.Shape())
			}

			if integers, err = onnx.NewInt64(tt.shape, tt.integers); err != nil {
				t.Fatal(err)
			}

			if exact, err = integers.Int64Values(); err != nil {
				t.Fatal(err)
			}

			if !reflect.DeepEqual(exact, tt.integers) || integers.Rank() != len(tt.shape) {
				t.Fatalf("integer values: %v, shape %v", exact, integers.Shape())
			}
		})
	}
}

func TestTensorTypedValues(t *testing.T) {
	var (
		floats   *onnx.Tensor
		integers *onnx.Tensor
		values   []float32
		actual   []int64
		err      error
	)

	bits := []uint32{0x80000000, 0x7fc12345, 0x7f800000, 0xff800000, 0x3f800000, 0xbf800000}
	input := make([]float32, len(bits))
	for index, pattern := range bits {
		input[index] = math.Float32frombits(pattern)
	}

	if floats, err = onnx.NewFloat32([]int64{2, 3}, input); err != nil {
		t.Fatal(err)
	}

	if values, err = floats.Float32Values(); err != nil {
		t.Fatal(err)
	}

	for index, pattern := range bits {
		if math.Float32bits(values[index]) != pattern {
			t.Fatalf("float[%d]: got %08x, want %08x", index, math.Float32bits(values[index]), pattern)
		}
	}

	expected := []int64{16777217, -16777217, math.MaxInt64, math.MinInt64}
	if integers, err = onnx.NewInt64([]int64{4}, expected); err != nil {
		t.Fatal(err)
	}

	if actual, err = integers.Int64Values(); err != nil {
		t.Fatal(err)
	}

	if !reflect.DeepEqual(actual, expected) {
		t.Fatalf("integer values: got %v, want %v", actual, expected)
	}

	if _, err = floats.Int64Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
		t.Fatalf("integer access to float tensor: %v", err)
	}

	if _, err = integers.Float32Values(); !errors.Is(err, onnx.ErrInvalidArgument) {
		t.Fatalf("float access to integer tensor: %v", err)
	}

	if _, err = floats.BoolValues(); !errors.Is(err, onnx.ErrInvalidArgument) {
		t.Fatalf("bool access to float tensor: %v", err)
	}

	if _, err = integers.BoolValues(); !errors.Is(err, onnx.ErrInvalidArgument) {
		t.Fatalf("bool access to integer tensor: %v", err)
	}
}

func TestTensorOwnership(t *testing.T) {
	var (
		value   *onnx.Tensor
		cloned  *onnx.Tensor
		values  []float32
		copyOut []float32
		err     error
	)

	shape := []int64{1, 2}
	input := []float32{3, 5}
	if value, err = onnx.NewFloat32(shape, input); err != nil {
		t.Fatal(err)
	}

	shape[0] = 9
	input[0] = 99
	if !reflect.DeepEqual(value.Shape(), []int64{1, 2}) {
		t.Fatalf("constructor borrowed shape: %v", value.Shape())
	}

	if values, err = value.Float32Values(); err != nil {
		t.Fatal(err)
	}

	if !reflect.DeepEqual(values, []float32{3, 5}) {
		t.Fatalf("constructor borrowed values: %v", values)
	}

	values[0] = 42
	shape = value.Shape()
	shape[0] = 8
	if copyOut, err = value.Float32Values(); err != nil {
		t.Fatal(err)
	}

	if copyOut[0] != 3 || value.Shape()[0] != 1 {
		t.Fatalf("accessor borrowed storage: shape %v, values %v", value.Shape(), copyOut)
	}

	if cloned, err = value.Clone(); err != nil {
		t.Fatal(err)
	}

	if copyOut, err = cloned.Float32Values(); err != nil {
		t.Fatal(err)
	}

	if cloned == value || !reflect.DeepEqual(copyOut, []float32{3, 5}) || !reflect.DeepEqual(cloned.Shape(), []int64{1, 2}) {
		t.Fatalf("clone: shape %v, values %v", cloned.Shape(), copyOut)
	}
}

func TestTensorIntegerOwnership(t *testing.T) {
	var (
		value   *onnx.Tensor
		values  []int64
		copyOut []int64
		err     error
	)

	shape := []int64{2}
	input := []int64{16777217, math.MinInt64}
	if value, err = onnx.NewInt64(shape, input); err != nil {
		t.Fatal(err)
	}

	input[0] = 0
	shape[0] = 0
	if values, err = value.Int64Values(); err != nil {
		t.Fatal(err)
	}

	values[0] = 0
	if copyOut, err = value.Int64Values(); err != nil {
		t.Fatal(err)
	}

	if !reflect.DeepEqual(copyOut, []int64{16777217, math.MinInt64}) || !reflect.DeepEqual(value.Shape(), []int64{2}) {
		t.Fatalf("integer storage borrowed: shape %v, values %v", value.Shape(), copyOut)
	}
}

func TestTensorInvalidConstruction(t *testing.T) {
	type testcase struct {
		name  string
		build func() (*onnx.Tensor, error)
	}

	tests := []testcase{
		{name: "invalid dtype", build: func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Invalid, nil) }},
		{name: "unsupported dtype", build: func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.DataType(255), nil) }},
		{name: "negative dimension", build: func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Float32, []int64{-1}) }},
		{name: "empty negative dimension", build: func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Int64, []int64{0, -1}) }},
		{name: "element overflow", build: func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Float32, []int64{math.MaxInt64, 2}) }},
		{name: "byte overflow", build: func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Int64, []int64{math.MaxInt64/8 + 1}) }},
		{name: "missing scalar float", build: func() (*onnx.Tensor, error) { return onnx.NewFloat32(nil, nil) }},
		{name: "extra empty float", build: func() (*onnx.Tensor, error) { return onnx.NewFloat32([]int64{0}, []float32{1}) }},
		{name: "short float payload", build: func() (*onnx.Tensor, error) { return onnx.NewFloat32([]int64{2}, []float32{1}) }},
		{name: "short integer payload", build: func() (*onnx.Tensor, error) { return onnx.NewInt64([]int64{2}, []int64{1}) }},
		{name: "missing scalar integer", build: func() (*onnx.Tensor, error) { return onnx.NewInt64(nil, nil) }},
		{name: "negative typed float", build: func() (*onnx.Tensor, error) { return onnx.NewFloat32([]int64{-1}, nil) }},
		{name: "negative typed integer", build: func() (*onnx.Tensor, error) { return onnx.NewInt64([]int64{-1}, nil) }},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			value, err := tt.build()
			if value != nil || !errors.Is(err, onnx.ErrInvalidArgument) {
				t.Fatalf("got value %v, error %v", value, err)
			}
		})
	}
}

func TestTensorInvalidReceivers(t *testing.T) {
	var zero onnx.Tensor
	tests := []*onnx.Tensor{nil, &zero}
	for index, value := range tests {
		if err := value.Validate(); err != onnx.ErrInvalidArgument {
			t.Fatalf("receiver %d Validate: %v", index, err)
		}

		if value.DataType() != onnx.Invalid || value.Shape() != nil || value.Rank() != 0 || value.Len() != 0 || value.ByteSize() != 0 {
			t.Fatalf("receiver %d returned valid metadata", index)
		}

		if values, err := value.Float32Values(); values != nil || err != onnx.ErrInvalidArgument {
			t.Fatalf("receiver %d float access: %v, %v", index, values, err)
		}

		if values, err := value.Int64Values(); values != nil || err != onnx.ErrInvalidArgument {
			t.Fatalf("receiver %d integer access: %v, %v", index, values, err)
		}

		if values, err := value.BoolValues(); values != nil || err != onnx.ErrInvalidArgument {
			t.Fatalf("receiver %d bool access: %v, %v", index, values, err)
		}

		if cloned, err := value.Clone(); cloned != nil || err != onnx.ErrInvalidArgument {
			t.Fatalf("receiver %d clone: %v, %v", index, cloned, err)
		}
	}
}

func TestTensorConcurrentReaders(t *testing.T) {
	var (
		value *onnx.Tensor
		err   error
		group sync.WaitGroup
	)

	if value, err = onnx.NewInt64([]int64{2}, []int64{16777217, math.MinInt64}); err != nil {
		t.Fatal(err)
	}

	for range 8 {
		group.Go(func() {
			for range 20 {
				values, readErr := value.Int64Values()
				if readErr != nil || !reflect.DeepEqual(values, []int64{16777217, math.MinInt64}) || value.Shape()[0] != 2 {
					t.Errorf("shared reader: values %v, error %v", values, readErr)
					return
				}

				values[0] = 0
				shape := value.Shape()
				shape[0] = 0
			}
		})
	}

	group.Wait()
}

func TestTensorBoolTypedAndOwnership(t *testing.T) {
	shape := []int64{2, 2}
	input := []bool{true, false, false, true}
	value, err := onnx.NewBool(shape, input)
	if err != nil {
		t.Fatal(err)
	}

	input[0] = false
	shape[0] = 99
	if !reflect.DeepEqual(value.Shape(), []int64{2, 2}) || value.ByteSize() != 4 || value.Len() != 4 {
		t.Fatalf("bool tensor metadata changed: shape=%v bytes=%d len=%d", value.Shape(), value.ByteSize(), value.Len())
	}

	got, err := value.BoolValues()
	if err != nil || !reflect.DeepEqual(got, []bool{true, false, false, true}) {
		t.Fatalf("BoolValues = %v, %v", got, err)
	}

	got[0] = false
	retShape := value.Shape()
	retShape[0] = 5
	got2, err := value.BoolValues()
	if err != nil || !reflect.DeepEqual(got2, []bool{true, false, false, true}) || !reflect.DeepEqual(value.Shape(), []int64{2, 2}) {
		t.Fatalf("BoolValues/Shape borrowed storage: %v, %v", got2, value.Shape())
	}

	cloned, err := value.Clone()
	if err != nil {
		t.Fatal(err)
	}

	clonedVals, err := cloned.BoolValues()
	if err != nil || cloned == value || !reflect.DeepEqual(clonedVals, []bool{true, false, false, true}) {
		t.Fatalf("Clone bool = %v, %v", clonedVals, err)
	}

	scalar, err := onnx.NewBool(nil, []bool{true})
	if err != nil || scalar.Rank() != 0 || scalar.Len() != 1 || scalar.ByteSize() != 1 {
		t.Fatalf("bool scalar = %v, %v", scalar, err)
	}

	empty, err := onnx.NewBool([]int64{2, 0}, nil)
	if err != nil || empty.Rank() != 2 || empty.Len() != 0 || empty.ByteSize() != 0 {
		t.Fatalf("bool empty = %v, %v", empty, err)
	}

	for _, bad := range []func() (*onnx.Tensor, error){
		func() (*onnx.Tensor, error) { return onnx.NewBool(nil, nil) },
		func() (*onnx.Tensor, error) { return onnx.NewBool([]int64{2}, []bool{true}) },
		func() (*onnx.Tensor, error) { return onnx.NewBool([]int64{0}, []bool{true}) },
		func() (*onnx.Tensor, error) { return onnx.NewBool([]int64{-1}, nil) },
		func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Bool, []int64{math.MaxInt64, 2}) },
	} {
		if badVal, badErr := bad(); badVal != nil || !errors.Is(badErr, onnx.ErrInvalidArgument) {
			t.Fatalf("invalid bool tensor = %v, %v; want ErrInvalidArgument", badVal, badErr)
		}
	}
}

func TestTensorInt32AndFloat16API(t *testing.T) {
	iShape := []int64{2, 2}
	iInput := []int32{-7, 0, 42, math.MaxInt32}
	iTensor, err := onnx.NewInt32(iShape, iInput)
	if err != nil {
		t.Fatal(err)
	}

	iInput[0] = 99
	iShape[0] = 99
	if !reflect.DeepEqual(iTensor.Shape(), []int64{2, 2}) || iTensor.ByteSize() != 16 || iTensor.Len() != 4 {
		t.Fatalf("int32 tensor metadata mutated: shape=%v bytes=%d len=%d", iTensor.Shape(), iTensor.ByteSize(), iTensor.Len())
	}

	gotI, err := iTensor.Int32Values()
	if err != nil || !reflect.DeepEqual(gotI, []int32{-7, 0, 42, math.MaxInt32}) {
		t.Fatalf("Int32Values = %v, %v", gotI, err)
	}

	gotI[0] = 123
	if gotI2, err2 := iTensor.Int32Values(); err2 != nil || !reflect.DeepEqual(gotI2, []int32{-7, 0, 42, math.MaxInt32}) {
		t.Fatalf("Int32Values borrowed storage: %v, %v", gotI2, err2)
	}

	f16Shape := []int64{2, 2}
	f16Input := []uint16{0x0000, 0x8000, 0x3C00, 0x7E00}
	f16Tensor, err := onnx.NewFloat16(f16Shape, f16Input)
	if err != nil {
		t.Fatal(err)
	}

	f16Input[0] = 0x3C00
	f16Shape[0] = 99
	if !reflect.DeepEqual(f16Tensor.Shape(), []int64{2, 2}) || f16Tensor.ByteSize() != 8 || f16Tensor.Len() != 4 {
		t.Fatalf("float16 tensor metadata mutated: shape=%v bytes=%d len=%d", f16Tensor.Shape(), f16Tensor.ByteSize(), f16Tensor.Len())
	}

	gotF16, err := f16Tensor.Float16Values()
	if err != nil || !reflect.DeepEqual(gotF16, []uint16{0x0000, 0x8000, 0x3C00, 0x7E00}) {
		t.Fatalf("Float16Values = %v, %v", gotF16, err)
	}

	for _, bad := range []func() (*onnx.Tensor, error){
		func() (*onnx.Tensor, error) { return onnx.NewInt32(nil, nil) },
		func() (*onnx.Tensor, error) { return onnx.NewInt32([]int64{2}, []int32{1}) },
		func() (*onnx.Tensor, error) { return onnx.NewInt32([]int64{-1}, nil) },
		func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Int32, []int64{math.MaxInt64 / 2}) },
		func() (*onnx.Tensor, error) { return onnx.NewFloat16(nil, nil) },
		func() (*onnx.Tensor, error) { return onnx.NewFloat16([]int64{2}, []uint16{0x3C00}) },
		func() (*onnx.Tensor, error) { return onnx.NewFloat16([]int64{-1}, nil) },
		func() (*onnx.Tensor, error) { return onnx.NewTensor(onnx.Float16, []int64{math.MaxInt64}) },
	} {
		if badVal, badErr := bad(); badVal != nil || !errors.Is(badErr, onnx.ErrInvalidArgument) {
			t.Fatalf("invalid int32/float16 tensor = %v, %v; want ErrInvalidArgument", badVal, badErr)
		}
	}
}
