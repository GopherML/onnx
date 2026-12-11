package onnx

import (
	"errors"
	"reflect"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
)

func TestTensorInvalidBackend(t *testing.T) {
	var backend tensor.Tensor
	value := Tensor{value: &backend}
	if err := value.Validate(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend validation: %v", err)
	}

	if value.DataType() != Invalid || value.Shape() != nil || value.Rank() != 0 || value.Len() != 0 || value.ByteSize() != 0 {
		t.Fatal("invalid backend returned valid metadata")
	}

	if values, err := value.Float32Values(); values != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend float accessor: %v, %v", values, err)
	}

	if values, err := value.Int64Values(); values != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend integer accessor: %v, %v", values, err)
	}

	if values, err := value.BoolValues(); values != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend bool accessor: %v, %v", values, err)
	}

	var uninitBool boolTensor
	badBool := Tensor{bools: &uninitBool}
	if err := badBool.Validate(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid bool backend validation: %v", err)
	}

	var uninitInt32 scalarTensor[int32]
	badInt32 := Tensor{int32s: &uninitInt32}
	if err := badInt32.Validate(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid int32 backend validation: %v", err)
	}

	var uninitFloat16 scalarTensor[uint16]
	badFloat16 := Tensor{float16s: &uninitFloat16}
	if err := badFloat16.Validate(); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid float16 backend validation: %v", err)
	}

	if values, err := value.Int32Values(); values != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend int32 accessor: %v, %v", values, err)
	}

	if values, err := value.Float16Values(); values != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend float16 accessor: %v, %v", values, err)
	}

	if cloned, err := value.Clone(); cloned != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("invalid backend clone: %v, %v", cloned, err)
	}
}

func TestTensorCloneStorage(t *testing.T) {
	type testcase struct {
		name     string
		dataType DataType
		shape    []int64
	}

	tests := []testcase{
		{name: "float scalar", dataType: Float32},
		{name: "int scalar", dataType: Int64},
		{name: "float empty", dataType: Float32, shape: []int64{0, 3}},
		{name: "int empty", dataType: Int64, shape: []int64{0, 3}},
		{name: "bool scalar", dataType: Bool},
		{name: "bool empty", dataType: Bool, shape: []int64{0, 3}},
		{name: "int32 scalar", dataType: Int32},
		{name: "int32 empty", dataType: Int32, shape: []int64{0, 3}},
		{name: "float16 scalar", dataType: Float16},
		{name: "float16 empty", dataType: Float16, shape: []int64{0, 3}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				value  *Tensor
				cloned *Tensor
				err    error
			)

			if value, err = NewTensor(tt.dataType, tt.shape); err != nil {
				t.Fatal(err)
			}

			if cloned, err = value.Clone(); err != nil {
				t.Fatal(err)
			}

			sameStorage := (tt.dataType == Bool && cloned.bools == value.bools) ||
				(tt.dataType == Int32 && cloned.int32s == value.int32s) ||
				(tt.dataType == Float16 && cloned.float16s == value.float16s) ||
				((tt.dataType == Float32 || tt.dataType == Int64) && cloned.value == value.value)
			if sameStorage || cloned.DataType() != tt.dataType || !reflect.DeepEqual(cloned.Shape(), value.Shape()) {
				t.Fatal("clone does not own a separate backend value")
			}
		})
	}
}

func TestTensorClonePayloadIsolation(t *testing.T) {
	var (
		value  *Tensor
		cloned *Tensor
		addend *tensor.Tensor
		values []float32
		err    error
	)

	if value, err = NewFloat32([]int64{2}, []float32{3, 5}); err != nil {
		t.Fatal(err)
	}

	if cloned, err = value.Clone(); err != nil {
		t.Fatal(err)
	}

	if addend, err = tensor.FromFloat32([]int64{2}, []float32{1, 1}); err != nil {
		t.Fatal(err)
	}

	// Only package-internal code can supply a facade's backend as a destination.
	// A clone must remain disjoint even if later runtime code writes that backend.
	if err = tensor.AddInto(value.value, addend, cloned.value); err != nil {
		t.Fatalf("clone aliases source: %v", err)
	}

	if values, err = value.Float32Values(); err != nil {
		t.Fatal(err)
	}

	if !reflect.DeepEqual(values, []float32{3, 5}) {
		t.Fatalf("writing clone changed source: %v", values)
	}

	if values, err = cloned.Float32Values(); err != nil {
		t.Fatal(err)
	}

	if !reflect.DeepEqual(values, []float32{4, 6}) {
		t.Fatalf("clone destination: %v", values)
	}
}
