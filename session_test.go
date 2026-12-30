package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func modelSession(t *testing.T, model *Model) (out *Session) {
	t.Helper()
	var err error
	if out, err = model.NewSession(); err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		if closeErr := out.Close(); closeErr != nil {
			t.Error(closeErr)
		}
	})
	return out
}

func floatTensor(t *testing.T, shape []int64, values []float32) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewFloat32(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func intTensor(t *testing.T, shape []int64, values []int64) (out *Tensor) {
	t.Helper()
	var err error
	if out, err = NewInt64(shape, values); err != nil {
		t.Fatal(err)
	}

	return out
}

func assertFloats(t *testing.T, value *Tensor, shape []int64, expected []float32) {
	t.Helper()
	values, err := value.Float32Values()
	if err != nil || !slices.Equal(value.Shape(), shape) || len(values) != len(expected) {
		t.Fatalf("float tensor shape/values: %v, %v, %v", value.Shape(), values, err)
	}

	for index, want := range expected {
		if math.Float32bits(values[index]) != math.Float32bits(want) {
			t.Fatalf("element %d bits = %08x, want %08x", index, math.Float32bits(values[index]), math.Float32bits(want))
		}
	}
}

func TestSessionBranchDefaultsAndOutputSelection(t *testing.T) {
	model := loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{})
	session := modelSession(t, model)
	input := floatTensor(t, []int64{1, 2}, []float32{math.Float32frombits(0x7fc12345), math.Float32frombits(0x80000000)})
	weight := floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4})
	tests := []struct {
		name         string
		inputs       map[string]*Tensor
		requested    []string
		names        []string
		weightShape  []int64
		weightValues []float32
	}{
		{"all defaults", map[string]*Tensor{"x": input}, nil, []string{"b", "a", "weight_out", "integer_out", "x"}, []int64{1, 2}, []float32{7, 11}},
		{"empty request", map[string]*Tensor{"x": input}, []string{}, []string{"b", "a", "weight_out", "integer_out", "x"}, []int64{1, 2}, []float32{7, 11}},
		{"override changes leading batch", map[string]*Tensor{"x": input, "weight": weight}, []string{"weight_out", "b", "integer_out"}, []string{"weight_out", "b", "integer_out"}, []int64{2, 2}, []float32{1, 2, 3, 4}},
		{"subset request order", map[string]*Tensor{"x": input}, []string{"x", "a"}, []string{"x", "a"}, nil, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			outputs, err := session.Run(context.Background(), tt.inputs, RunOptions{Outputs: tt.requested})
			if err != nil || len(outputs) != len(tt.names) {
				t.Fatalf("outputs: %v, %v", outputs, err)
			}

			for index, name := range tt.names {
				output := outputs[index]
				if output.Name != name || output.Tensor.value == input.value || output.Tensor.value == weight.value {
					t.Fatalf("output order/ownership: %+v", output)
				}

				switch name {
				case "b", "a", "x":
					assertFloats(t, output.Tensor, []int64{1, 2}, []float32{math.Float32frombits(0x7fc12345), math.Float32frombits(0x80000000)})
				case "weight_out":
					assertFloats(t, output.Tensor, tt.weightShape, tt.weightValues)
				case "integer_out":
					values, valueErr := output.Tensor.Int64Values()
					if valueErr != nil || !slices.Equal(values, []int64{16777217, math.MinInt64}) {
						t.Fatalf("integer precision: %v, %v", values, valueErr)
					}
				}
			}
		})
	}

	// Supplying a weight as an ordinary graph input never requires an initializer.
	wire := modelWire(t, "sessions/branch_defaults")
	wire.Graph.Initializer = nil
	withoutDefault := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	outputs, err := withoutDefault.Run(context.Background(), map[string]*Tensor{"x": input, "weight": weight}, RunOptions{Outputs: []string{"weight_out"}})
	if err != nil || len(outputs) != 1 {
		t.Fatalf("runtime graph weight: %v, %v", outputs, err)
	}

	assertFloats(t, outputs[0].Tensor, []int64{2, 2}, []float32{1, 2, 3, 4})
}

func TestSessionPassthroughScalarEmptyAndNoOutputs(t *testing.T) {
	model := loadedModel(t, modelFixture(t, "sessions/passthrough"), Options{})
	session := modelSession(t, model)
	input := intTensor(t, nil, []int64{math.MaxInt64})
	outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": input}, RunOptions{})
	if err != nil || len(outputs) != 2 || outputs[0].Name != "stored" || outputs[1].Name != "x" {
		t.Fatalf("passthrough: %v, %v", outputs, err)
	}

	assertFloats(t, outputs[0].Tensor, []int64{2}, []float32{3, math.Float32frombits(0x80000000)})
	values, err := outputs[1].Tensor.Int64Values()
	if err != nil || !slices.Equal(values, []int64{math.MaxInt64}) || outputs[1].Tensor.Rank() != 0 || outputs[1].Tensor.value == input.value {
		t.Fatalf("scalar: %v, %v", values, err)
	}

	if outputs, err = session.Run(context.Background(), map[string]*Tensor{"x": input, "stored": outputs[0].Tensor}, RunOptions{}); outputs != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("non-input initializer override: %v, %v", outputs, err)
	}

	identity := modelSession(t, loadedModel(t, modelFixture(t, "profile/identity"), Options{}))
	empty := floatTensor(t, []int64{0, 2}, nil)
	if outputs, err = identity.Run(context.Background(), map[string]*Tensor{"x": empty}, RunOptions{}); err != nil || len(outputs) != 1 {
		t.Fatalf("empty: %v, %v", outputs, err)
	}

	assertFloats(t, outputs[0].Tensor, []int64{0, 2}, nil)
	noOutputs := modelSession(t, loadedModel(t, modelFixture(t, "sessions/empty"), Options{}))
	if outputs, err = noOutputs.Run(context.Background(), nil, RunOptions{}); err != nil || len(outputs) != 0 {
		t.Fatalf("no nodes or IO: %v, %v", outputs, err)
	}
}

func TestSessionInputAndOutputErrorsRecover(t *testing.T) {
	session := modelSession(t, loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{}))
	valid := floatTensor(t, []int64{1, 2}, []float32{2, 3})
	tests := []struct {
		name    string
		inputs  map[string]*Tensor
		outputs []string
		value   string
	}{
		{"missing", nil, nil, "x"},
		{"nil tensor", map[string]*Tensor{"x": nil}, nil, "x"},
		{"zero tensor", map[string]*Tensor{"x": {}}, nil, "x"},
		{"unexpected sorted", map[string]*Tensor{"x": valid, "z": valid, "aaa": valid}, nil, "aaa"},
		{"empty input name", map[string]*Tensor{"x": valid, "": valid}, nil, ""},
		{"dtype", map[string]*Tensor{"x": intTensor(t, []int64{1, 2}, []int64{2, 3})}, nil, "x"},
		{"rank", map[string]*Tensor{"x": floatTensor(t, []int64{2}, []float32{2, 3})}, nil, "x"},
		{"fixed axis", map[string]*Tensor{"x": floatTensor(t, []int64{1, 1}, []float32{2})}, nil, "x"},
		{"duplicate requested output", map[string]*Tensor{"x": valid}, []string{"a", "a"}, "a"},
		{"intermediate request", map[string]*Tensor{"x": valid}, []string{"middle"}, "middle"},
		{"unknown requested output", map[string]*Tensor{"x": valid}, []string{"nope"}, "nope"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			outputs, err := session.Run(context.Background(), tt.inputs, RunOptions{Outputs: tt.outputs})
			var diagnostic *Error
			if outputs != nil || !errors.Is(err, ErrInvalidArgument) || !errors.As(err, &diagnostic) || diagnostic.Stage != "run" || diagnostic.Value != tt.value {
				t.Fatalf("invalid run: %v, %v", outputs, err)
			}

			if outputs, err = session.Run(context.Background(), map[string]*Tensor{"x": valid}, RunOptions{}); err != nil || len(outputs) != 5 {
				t.Fatalf("recovery: %v, %v", outputs, err)
			}
		})
	}
}

func TestSessionSymbolBindingsAndOriginalDeclarations(t *testing.T) {
	wire := modelWire(t, "sessions/branch_defaults")
	wire.Graph.Input[1].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "N"}
	wire.Graph.Output[2].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "N"}
	session := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	tests := []struct {
		name        string
		batch       int64
		weightBatch int64
		override    bool
		want        error
	}{
		{"default binds", 1, 0, false, nil},
		{"default disagrees", 2, 0, false, ErrInvalidArgument},
		{"supplied symbols disagree", 2, 1, true, ErrInvalidArgument},
		{"override agrees", 2, 2, true, nil},
		{"zero binds afresh", 0, 0, true, nil},
		{"later batch binds afresh", 3, 3, true, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inputs := map[string]*Tensor{"x": floatTensor(t, []int64{tt.batch, 2}, make([]float32, tt.batch*2))}
			if tt.override {
				inputs["weight"] = floatTensor(t, []int64{tt.weightBatch, 2}, make([]float32, tt.weightBatch*2))
			}

			outputs, err := session.Run(context.Background(), inputs, RunOptions{})
			if tt.want != nil {
				if outputs != nil || !errors.Is(err, tt.want) || !strings.Contains(err.Error(), `symbol "N"`) {
					t.Fatalf("symbol mismatch: %v, %v", outputs, err)
				}

				return
			}

			if err != nil || len(outputs) != 5 || outputs[0].Tensor.Shape()[0] != tt.batch {
				t.Fatalf("fresh bindings: %v, %v", outputs, err)
			}
		})
	}

	// Output[1] ("a") has DimParam "N" while Input[1] ("weight") binds N to 2
	// and Input[0] ("x") has batch 1. Output dim_param reuse must succeed,
	// whereas a fixed output DimValue mismatch on an unrequested output fails.
	wire = modelWire(t, "sessions/branch_defaults")
	wire.Graph.Input[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}
	wire.Graph.Output[4].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}
	wire.Graph.Input[1].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "N"}
	wire.Graph.Output[2].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "N"}
	reusedSym := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	inputs := map[string]*Tensor{
		"x":      floatTensor(t, []int64{1, 2}, []float32{2, 3}),
		"weight": floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
	}
	if outputs, runErr := reusedSym.Run(context.Background(), inputs, RunOptions{Outputs: []string{"weight_out"}}); runErr != nil || len(outputs) != 1 {
		t.Fatalf("output dim_param reuse failed: %v, %v", outputs, runErr)
	}

	// When Input[0] ("x") is symbolic and Output[1] ("a") has a fixed DimValue 2,
	// Identity preserves the original fixed declaration and rejects batch=1 even
	// when "a" is unrequested.
	wire.Graph.Input[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
	wire.Graph.Output[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
	wire.Graph.Output[4].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
	wire.Graph.Output[1].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}
	refined := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	outputs, err := refined.Run(context.Background(), inputs, RunOptions{Outputs: []string{"weight_out"}})
	var diagnostic *Error
	if outputs != nil || !errors.Is(err, ErrInvalidModel) || !errors.As(err, &diagnostic) || diagnostic.NodeIndex != 1 || diagnostic.Value != "a" || !strings.Contains(err.Error(), "declared 2") {
		t.Fatalf("lost original output declaration on unused path: %v, %v", outputs, err)
	}

	inputs["x"] = floatTensor(t, []int64{2, 2}, []float32{2, 3, 4, 5})
	inputs["weight"] = floatTensor(t, []int64{2, 2}, []float32{4, 5, 6, 7})
	if outputs, err = refined.Run(context.Background(), inputs, RunOptions{}); err != nil || len(outputs) != 5 {
		t.Fatalf("declaration failure poisoned session: %v, %v", outputs, err)
	}
}

func TestSessionUnknownMetadataAndRuntimeRank(t *testing.T) {
	wire := modelWire(t, "profile/identity")
	wire.Graph.Input[0].Type.GetTensorType().Shape.Dim[0].Value = nil
	wire.Graph.Output[0].Type.GetTensorType().Shape = nil
	model := loadedModel(t, modelBytes(t, wire), Options{Limits: Limits{MaxRank: 2}})
	metadata := model.Metadata()
	if metadata.Inputs[0].Dimensions[0].Kind != UnknownDimension || metadata.Outputs[0].ShapeKnown {
		t.Fatalf("unknown metadata changed: %+v", metadata)
	}

	session := modelSession(t, model)
	for _, batch := range []int64{0, 2, 1} {
		input := floatTensor(t, []int64{batch, 2}, make([]float32, batch*2))
		outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": input}, RunOptions{})
		if err != nil || len(outputs) != 1 || !slices.Equal(outputs[0].Tensor.Shape(), []int64{batch, 2}) {
			t.Fatalf("unknown shape resolution: %v, %v", outputs, err)
		}
	}

	tooManyAxes := floatTensor(t, []int64{0, 2, 2}, nil)
	if outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": tooManyAxes}, RunOptions{}); outputs != nil || !errors.Is(err, ErrLimit) {
		t.Fatalf("runtime rank limit: %v, %v", outputs, err)
	}
}

func TestSessionOriginalIntermediateConstraint(t *testing.T) {
	wire := modelWire(t, "sessions/branch_defaults")
	// With symbolic Input[0] ("x"), middle's original fixed declaration must
	// survive Identity inference and be checked even when unrequested.
	wire.Graph.Output = wire.Graph.Output[:4]
	wire.Graph.Input[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
	wire.Graph.Input[1].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "N"}
	declaration := wire.Graph.Output[0]
	declaration.Name = proto.String("middle")
	declaration.Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 2}
	wire.Graph.Output = wire.Graph.Output[1:]
	wire.Graph.Output[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
	wire.Graph.Output[2].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
	wire.Graph.Output = wire.Graph.Output[1:]
	wire.Graph.ValueInfo = []*onnxpb.ValueInfoProto{declaration}
	session := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	inputs := map[string]*Tensor{
		"x":      floatTensor(t, []int64{1, 2}, []float32{1, 2}),
		"weight": floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
	}
	outputs, err := session.Run(context.Background(), inputs, RunOptions{Outputs: []string{"integer_out"}})
	var diagnostic *Error
	if outputs != nil || !errors.Is(err, ErrInvalidModel) || !errors.As(err, &diagnostic) || diagnostic.NodeIndex != 0 || diagnostic.Value != "middle" {
		t.Fatalf("original intermediate constraint lost: %v, %v", outputs, err)
	}
}

func TestSessionOutputsSurviveAndConstantsStayPrivate(t *testing.T) {
	data := modelFixture(t, "sessions/branch_defaults")
	model := loadedModel(t, data, Options{})
	session := modelSession(t, model)
	firstInput := floatTensor(t, []int64{1, 2}, []float32{1, 2})
	first, err := session.Run(context.Background(), map[string]*Tensor{"x": firstInput}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	if first[0].Tensor.value == first[1].Tensor.value || first[0].Tensor.value == first[4].Tensor.value {
		t.Fatal("requested aliases share an output allocation")
	}

	clear(data)
	secondInput := floatTensor(t, []int64{1, 2}, []float32{8, 9})
	second, err := session.Run(context.Background(), map[string]*Tensor{"x": secondInput}, RunOptions{})
	if err != nil || second[0].Tensor.value == first[0].Tensor.value {
		t.Fatalf("later output allocation: %v", err)
	}

	assertFloats(t, first[0].Tensor, []int64{1, 2}, []float32{1, 2})
	// Internal destination access proves that neither the constant nor a later
	// output aliases an earlier output. Public callers cannot perform this write.
	if err = tensor.AddInto(secondInput.value, secondInput.value, first[2].Tensor.value); err != nil {
		t.Fatal(err)
	}

	third, err := session.Run(context.Background(), map[string]*Tensor{"x": secondInput}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertFloats(t, second[2].Tensor, []int64{1, 2}, []float32{7, 11})
	assertFloats(t, third[2].Tensor, []int64{1, 2}, []float32{7, 11})
	if err = model.Close(); err != nil {
		t.Fatal(err)
	}

	if err = session.Close(); err != nil {
		t.Fatal(err)
	}

	assertFloats(t, first[0].Tensor, []int64{1, 2}, []float32{1, 2})
	assertFloats(t, third[0].Tensor, []int64{1, 2}, []float32{8, 9})
}

func TestSessionBusyAndSeparateSessions(t *testing.T) {
	model := loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{Limits: Limits{MaxSessions: 2}})
	first, second := modelSession(t, model), modelSession(t, model)
	input := floatTensor(t, []int64{1, 2}, []float32{1, 2})
	ctx := newBlockingContext()
	defer ctx.releaseRun()
	finished := make(chan error, 1)
	go func() {
		_, err := first.Run(ctx, map[string]*Tensor{"x": input}, RunOptions{})
		finished <- err
	}()
	select {
	case <-ctx.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("run did not enter context check")
	}
	if outputs, err := first.Run(context.Background(), nil, RunOptions{}); outputs != nil || err != ErrBusy {
		t.Fatalf("overlapping run: %v, %v", outputs, err)
	}

	if err := first.Close(); err != ErrBusy {
		t.Fatalf("close while active: %v", err)
	}

	if outputs, err := second.Run(context.Background(), map[string]*Tensor{"x": input}, RunOptions{}); err != nil || len(outputs) != 5 {
		t.Fatalf("second session blocked by first: %v, %v", outputs, err)
	}

	if err := model.Close(); err != nil {
		t.Fatal(err)
	}

	ctx.releaseRun()
	select {
	case err := <-finished:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("run did not finish")
	}
}

func TestSessionStateAndOperatorFailureRecovery(t *testing.T) {
	var zero Session
	for _, invalid := range []*Session{nil, &zero} {
		if outputs, err := invalid.Run(context.Background(), nil, RunOptions{}); outputs != nil || err != ErrInvalidArgument || invalid.Close() != ErrInvalidArgument {
			t.Fatalf("invalid session: %v, %v", outputs, err)
		}
	}

	model := loadedModel(t, modelFixture(t, "profile/identity"), Options{})
	session := modelSession(t, model)
	var nilContext context.Context
	if outputs, err := session.Run(nilContext, nil, RunOptions{}); outputs != nil || err != ErrInvalidArgument {
		t.Fatalf("nil run context: %v, %v", outputs, err)
	}

	input := floatTensor(t, []int64{1, 2}, []float32{1, 2})
	// A compiled public model cannot contain this handler. Exercise the
	// dispatch failure path without adding an unsupported public capability.
	session.plan.steps[0].Operator = "missing"
	outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": input}, RunOptions{})
	var diagnostic *Error
	if outputs != nil || !errors.Is(err, ErrUnsupported) || !errors.As(err, &diagnostic) || diagnostic.NodeIndex != 0 || diagnostic.NodeName != "copy" || diagnostic.Operator != "missing" || diagnostic.Opset != 13 || !reflect.DeepEqual(diagnostic.Shapes, [][]int64{{1, 2}}) {
		t.Fatalf("operator failure: %v, %v", outputs, err)
	}

	session.plan.steps[0].Operator = "Identity"
	if outputs, err = session.Run(context.Background(), map[string]*Tensor{"x": input}, RunOptions{}); err != nil || len(outputs) != 1 {
		t.Fatalf("operator failure recovery: %v, %v", outputs, err)
	}

	if err = session.Close(); err != nil {
		t.Fatal(err)
	}

	if err = session.Close(); err != nil {
		t.Fatal(err)
	}

	if outputs, err = session.Run(context.Background(), nil, RunOptions{}); outputs != nil || err != ErrClosed {
		t.Fatalf("run after close: %v, %v", outputs, err)
	}
}

func TestSessionLiveAndTensorBudgetsRecover(t *testing.T) {
	tests := []struct {
		name       string
		fixture    string
		limits     Limits
		largeBatch int64
		validBatch int64
	}{
		// x and its Identity alias share one 8-byte reservation, followed by
		// an owned 8-byte output. Earlier outputs are outside the next run.
		{"live output copy", "profile/identity", Limits{MaxLiveBytes: 16}, 2, 1},
		{"runtime tensor", "profile/identity", Limits{MaxTensorBytes: 8}, 2, 1},
		// Empty tensors still validate every dimension against its limit.
		{"runtime dimension", "profile/identity", Limits{MaxDimension: 2}, 3, 0},
		// Resident weights/Constant=24, bound x/default=16, private Constant
		// clone=16, requested b=8: 64. Identity slots add no payload.
		{"resident constants and aliases", "sessions/branch_defaults", Limits{MaxLiveBytes: 64}, 2, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			session := modelSession(t, loadedModel(t, modelFixture(t, tt.fixture), Options{Limits: tt.limits}))
			large := floatTensor(t, []int64{tt.largeBatch, 2}, make([]float32, tt.largeBatch*2))
			options := RunOptions{Outputs: []string{"y"}}
			if tt.fixture != "profile/identity" {
				options.Outputs = []string{"b"}
			}

			if outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": large}, options); outputs != nil || !errors.Is(err, ErrLimit) {
				t.Fatalf("run ignored budget: %v, %v", outputs, err)
			}

			valid := floatTensor(t, []int64{tt.validBatch, 2}, make([]float32, tt.validBatch*2))
			for repeat := 0; repeat < 3; repeat++ {
				if outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": valid}, options); err != nil || len(outputs) != 1 {
					t.Fatalf("budget failure recovery %d: %v, %v", repeat, outputs, err)
				}
			}
		})
	}

	// All declared outputs remain pinned, even for a subset. A one-byte lower
	// reservation than the shared-storage bound must still fail.
	session := modelSession(t, loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{Limits: Limits{MaxLiveBytes: 63}}))
	input := floatTensor(t, []int64{1, 2}, []float32{1, 2})
	if outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": input}, RunOptions{Outputs: []string{"b"}}); outputs != nil || !errors.Is(err, ErrLimit) {
		t.Fatalf("resident/intermediate/output budget one below: %v, %v", outputs, err)
	}
}

func TestSessionConcurrentIndependentRuns(t *testing.T) {
	model := loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{Limits: Limits{MaxSessions: 2, MaxWorkspaceBytes: 1}})
	first, second := modelSession(t, model), modelSession(t, model)
	inputs := []*Tensor{
		floatTensor(t, []int64{1, 2}, []float32{1, 2}),
		floatTensor(t, []int64{2, 2}, []float32{3, 4, 5, 6}),
	}
	start := make(chan struct{})
	results := make(chan error, 2)
	for index, session := range []*Session{first, second} {
		go func() {
			<-start
			for repeat := 0; repeat < 30; repeat++ {
				outputs, err := session.Run(context.Background(), map[string]*Tensor{"x": inputs[index]}, RunOptions{})
				if err != nil {
					results <- err
					return
				}

				values, valueErr := outputs[0].Tensor.Float32Values()
				if valueErr != nil || len(values) != (index+1)*2 || values[0] != float32(index*2+1) {
					results <- fmt.Errorf("session %d shared data: %v, %v", index, values, valueErr)
					return
				}
			}
			results <- nil
		}()
	}
	close(start)
	for complete := 0; complete < 2; complete++ {
		if err := <-results; err != nil {
			t.Fatal(err)
		}
	}
}

func TestSessionCancellationAtEveryBoundaryAndRecovery(t *testing.T) {
	session := modelSession(t, loadedModel(t, modelFixture(t, "sessions/branch_defaults"), Options{}))
	input := floatTensor(t, []int64{1, 2}, []float32{1, 2})
	inputs := map[string]*Tensor{"x": input}
	baseline := newCancelContext(0)
	defer baseline.cancel()
	if _, err := session.Run(baseline, inputs, RunOptions{}); err != nil {
		t.Fatal(err)
	}

	// Includes checks around all six nodes, binding defaults, every requested
	// output copy and the final publication boundary. No partial results escape.
	for boundary := 1; boundary <= baseline.checks; boundary++ {
		ctx := newCancelContext(boundary)
		outputs, err := session.Run(ctx, inputs, RunOptions{})
		ctx.cancel()
		if outputs != nil || !errors.Is(err, context.Canceled) {
			t.Fatalf("run boundary %d: %v, %v", boundary, outputs, err)
		}

		if outputs, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil || len(outputs) != 5 {
			t.Fatalf("recovery after boundary %d: %v, %v", boundary, outputs, err)
		}
	}

	deadline, cancel := context.WithDeadline(context.Background(), time.Unix(0, 0))
	defer cancel()
	if outputs, err := session.Run(deadline, inputs, RunOptions{}); outputs != nil || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("deadline cause: %v, %v", outputs, err)
	}
}

func TestSessionBudgetRejectionBeforeNumericAllocation(t *testing.T) {
	const payloadBytes int64 = 1 << 20
	tests := []struct {
		name     string
		operator string
		limits   Limits
		node     int
	}{
		{"scratch", "Relu", Limits{MaxWorkspaceBytes: 1024}, 0},
		{"intermediate", "Relu", Limits{MaxLiveBytes: payloadBytes + 1024}, 0},
		{"output clone", "Identity", Limits{MaxLiveBytes: payloadBytes + 1024}, -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := modelWire(t, "profile/identity")
			wire.Graph.Node[0].OpType = proto.String(tt.operator)
			session := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{Limits: tt.limits}))
			small := map[string]*Tensor{"x": floatTensor(t, []int64{1, 2}, []float32{3, 4})}
			retained, err := session.Run(context.Background(), small, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			large := map[string]*Tensor{"x": floatTensor(t, []int64{payloadBytes / 8, 2}, make([]float32, payloadBytes/4))}
			var failed []NamedTensor
			result := testing.Benchmark(func(b *testing.B) {
				for b.Loop() {
					failed, err = session.Run(context.Background(), large, RunOptions{})
				}
			})
			var diagnostic *Error
			if failed != nil || !errors.Is(err, ErrLimit) || !errors.As(err, &diagnostic) || diagnostic.NodeIndex != tt.node {
				t.Fatalf("budget rejection: %v, %v", failed, err)
			}

			// Any destination, scratch bridge or requested clone would allocate at
			// least a MiB. Only the small table, metadata and errors may allocate.
			if result.AllocedBytesPerOp() > 32<<10 {
				t.Fatalf("rejected run allocated numerical payload: %d bytes", result.AllocedBytesPerOp())
			}

			if _, err = session.Run(context.Background(), small, RunOptions{}); err != nil {
				t.Fatalf("budget failure left session state: %v", err)
			}

			assertFloats(t, retained[0].Tensor, []int64{1, 2}, []float32{3, 4})
		})
	}
}

func TestSessionReuseAliasesDefaultsOverridesAndRetainedOutputs(t *testing.T) {
	wire := reuseWire(t)
	defaults := modelWire(t, "sessions/branch_defaults")
	wire.Graph.Input = append(wire.Graph.Input, defaults.Graph.Input[1])
	wire.Graph.Initializer = defaults.Graph.Initializer
	wire.Graph.Node[0].Input[1] = "weight"
	for _, name := range []string{"alias", "a"} {
		info := proto.Clone(wire.Graph.Output[0]).(*onnxpb.ValueInfoProto)
		info.Name = proto.String(name)
		wire.Graph.Output = append(wire.Graph.Output, info)
	}
	session := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
	tests := []struct {
		name     string
		batch    int64
		weight   []float32
		outputs  []string
		expected [][]float32
	}{
		{"default aliases", 1, nil, []string{"alias", "a", "y"}, [][]float32{{8, 13}, {8, 13}, {12, 21}}},
		{"override larger batch", 3, []float32{10, 11, 12, 13, 14, 15}, []string{"y", "alias"}, [][]float32{{15, 21, 27, 33, 39, 45}, {11, 13, 15, 17, 19, 21}}},
		{"empty batch", 0, nil, []string{"y"}, [][]float32{{}}},
		{"default larger batch", 3, nil, []string{"y"}, [][]float32{{12, 21, 22, 31, 32, 41}}},
	}
	retained := make([][]NamedTensor, len(tests))
	for index, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			values := make([]float32, tt.batch*2)
			for element := range values {
				values[element] = float32(element + 1)
			}
			input := floatTensor(t, []int64{tt.batch, 2}, values)
			inputs := map[string]*Tensor{"x": input}
			if tt.weight != nil {
				inputs["weight"] = floatTensor(t, []int64{tt.batch, 2}, tt.weight)
			}

			outputs, err := session.Run(context.Background(), inputs, RunOptions{Outputs: tt.outputs})
			if err != nil || len(outputs) != len(tt.outputs) {
				t.Fatalf("run: %v, %v", outputs, err)
			}

			for slot, output := range outputs {
				if output.Name != tt.outputs[slot] {
					t.Fatal("requested output order changed")
				}

				assertFloats(t, output.Tensor, []int64{tt.batch, 2}, tt.expected[slot])
				for previous := 0; previous < slot; previous++ {
					if output.Tensor.value == outputs[previous].Tensor.value {
						t.Fatal("published aliases share writable backing identity")
					}
				}
			}
			assertFloats(t, input, []int64{tt.batch, 2}, values)
			if tt.weight != nil {
				assertFloats(t, inputs["weight"], []int64{tt.batch, 2}, tt.weight)
			}

			retained[index] = outputs
		})
	}
	stored, err := session.plan.values[session.plan.indices["weight"]].Default.Clone()
	if err != nil {
		t.Fatal(err)
	}

	assertFloats(t, &Tensor{value: stored}, []int64{1, 2}, []float32{7, 11})
	if err = session.Close(); err != nil {
		t.Fatal(err)
	}

	for index, tt := range tests {
		for slot, output := range retained[index] {
			assertFloats(t, output.Tensor, []int64{tt.batch, 2}, tt.expected[slot])
		}
	}
}

func TestSessionReuseCancellationAndLateFailureRecover(t *testing.T) {
	session := modelSession(t, loadedModel(t, modelBytes(t, reuseWire(t)), Options{}))
	inputs := map[string]*Tensor{"x": floatTensor(t, []int64{1, 2}, []float32{1, 2})}
	baseline := newCancelContext(0)
	retained, err := session.Run(baseline, inputs, RunOptions{})
	baseline.cancel()
	if err != nil {
		t.Fatal(err)
	}

	for boundary := 1; boundary <= baseline.checks; boundary++ {
		ctx := newCancelContext(boundary)
		outputs, runErr := session.Run(ctx, inputs, RunOptions{})
		ctx.cancel()
		if outputs != nil || !errors.Is(runErr, context.Canceled) {
			t.Fatalf("cancel boundary %d: %v, %v", boundary, outputs, runErr)
		}

		if _, runErr = session.Run(context.Background(), inputs, RunOptions{}); runErr != nil {
			t.Fatalf("recovery at boundary %d: %v", boundary, runErr)
		}
	}
	// Inject a missing final handler after earlier nodes have reused storage.
	// The immutable public plan cannot be modified this way by callers.
	last := len(session.plan.steps) - 1
	session.plan.steps[last].Operator = "missing"
	if outputs, runErr := session.Run(context.Background(), inputs, RunOptions{}); outputs != nil || !errors.Is(runErr, ErrUnsupported) {
		t.Fatalf("late failure: %v, %v", outputs, runErr)
	}

	session.plan.steps[last].Operator = "Add"
	if _, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
		t.Fatal(err)
	}

	assertFloats(t, retained[0].Tensor, []int64{1, 2}, []float32{6, 12})
}

func TestSessionReuseIndependentConcurrentRuns(t *testing.T) {
	model := loadedModel(t, modelBytes(t, reuseWire(t)), Options{})
	finished := make(chan error, 2)
	for _, batch := range []int64{1, 3} {
		session := modelSession(t, model)
		values := make([]float32, batch*2)
		for index := range values {
			values[index] = float32(index + 1)
		}
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{batch, 2}, values)}
		go func() {
			for repeat := 0; repeat < 20; repeat++ {
				outputs, err := session.Run(context.Background(), inputs, RunOptions{})
				if err != nil {
					finished <- err
					return
				}

				actual, valueErr := outputs[0].Tensor.Float32Values()
				if valueErr != nil {
					finished <- valueErr
					return
				}

				for index, value := range actual {
					if value != 6*values[index] {
						finished <- fmt.Errorf("concurrent batch %d output %d: %g", batch, index, value)
						return
					}
				}
			}
			finished <- nil
		}()
	}
	for repeat := 0; repeat < 2; repeat++ {
		if err := <-finished; err != nil {
			t.Fatal(err)
		}
	}
}

func TestSessionRetainedDefaultsAcrossConcurrentOverridesAndClose(t *testing.T) {
	wire := modelWire(t, "sessions/branch_defaults")
	bits := []float32{math.Float32frombits(0x7fc12345), math.Float32frombits(0x80000000)}
	wire.Graph.Initializer[0].RawData = nil
	wire.Graph.Initializer[0].FloatData = bits
	model := loadedModel(t, modelBytes(t, wire), Options{Limits: Limits{MaxSessions: 2}})
	first, second := modelSession(t, model), modelSession(t, model)
	source := model.plan.values[model.plan.indices["weight"]].Default.Borrow()
	input := floatTensor(t, []int64{1, 2}, []float32{1, 2})
	if err := model.Close(); err != nil {
		t.Fatal(err)
	}

	finished := make(chan error, 2)
	for index, session := range []*Session{first, second} {
		go func() {
			var (
				err      error
				override *Tensor
				outputs  []NamedTensor
			)

			values := []float32{float32(index + 3), float32(index + 5)}
			if override, err = NewFloat32([]int64{1, 2}, values); err != nil {
				finished <- err
				return
			}

			for repeat := 0; repeat < 100; repeat++ {
				inputs := map[string]*Tensor{"x": input}
				expected := bits
				if repeat%2 != 0 {
					inputs["weight"], expected = override, values
				}

				if outputs, err = session.Run(context.Background(), inputs, RunOptions{Outputs: []string{"weight_out"}}); err != nil {
					finished <- err
					return
				}

				var actual []float32
				if actual, err = outputs[0].Tensor.Float32Values(); err != nil {
					finished <- err
					return
				}

				for element, want := range expected {
					if math.Float32bits(actual[element]) != math.Float32bits(want) {
						finished <- fmt.Errorf("session %d run %d default/override changed", index, repeat)
						return
					}
				}
				if outputs[0].Tensor.value == source || outputs[0].Tensor.value == override.value {
					finished <- fmt.Errorf("session %d published borrowed storage", index)
					return
				}

				if err = tensor.AddInto(input.value, input.value, outputs[0].Tensor.value); err != nil {
					finished <- err
					return
				}
			}
			finished <- nil
		}()
	}
	for count := 0; count < 2; count++ {
		if err := <-finished; err != nil {
			t.Fatal(err)
		}
	}
	assertFloats(t, &Tensor{value: source}, []int64{1, 2}, bits)
}

func TestSessionMNISTRetainedConstantsStayBitwiseUnchanged(t *testing.T) {
	var (
		ctx   = context.Background()
		model *Model
		err   error
	)

	if model, err = LoadFile(ctx, ".cache/compare-runtime/mnist-ir8-opset13.onnx", Options{}); errors.Is(err, os.ErrNotExist) {
		t.Skip("prepare the MNIST model with tools/compare_runtime.py")
	} else if err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		if closeErr := model.Close(); closeErr != nil {
			t.Error(closeErr)
		}
	})
	session := modelSession(t, model)
	plan := model.plan
	snapshots := make([]*tensor.Tensor, len(plan.values))
	for index, value := range plan.values {
		if value.Default != nil {
			if snapshots[index], err = value.Default.Clone(); err != nil {
				t.Fatal(err)
			}
		}
	}
	for repeat := 0; repeat < 8; repeat++ {
		values := make([]float32, 784)
		for index := range values {
			values[index] = float32(index%256)/255 - float32(repeat%3)
		}
		if repeat%2 != 0 {
			values[repeat] = math.Float32frombits(0x7fc12345)
		}

		input := floatTensor(t, []int64{1, 1, 28, 28}, values)
		if _, err = session.Run(ctx, map[string]*Tensor{"Input3": input}, RunOptions{}); err != nil {
			t.Fatal(err)
		}

		for index, snapshot := range snapshots {
			if snapshot == nil {
				continue
			}

			source := plan.values[index].Default.Borrow()
			if !slices.Equal(source.Shape(), snapshot.Shape()) {
				t.Fatalf("initializer %q shape changed", plan.values[index].Name)
			}

			if source.DataType() == Float32 {
				var expected []float32
				if expected, err = snapshot.Float32Values(); err != nil {
					t.Fatal(err)
				}

				assertFloats(t, &Tensor{value: source}, snapshot.Shape(), expected)
				continue
			}

			var actual, expected []int64
			if actual, err = source.Int64Values(); err != nil {
				t.Fatal(err)
			}

			if expected, err = snapshot.Int64Values(); err != nil {
				t.Fatal(err)
			}

			if !slices.Equal(actual, expected) {
				t.Fatalf("initializer %q integers changed", plan.values[index].Name)
			}
		}
	}
}

func TestSessionDynamicNonLeadingDimensions(t *testing.T) {
	symbolicTensorInfo := func(name string, elemType onnxpb.TensorProto_DataType, dims []string) *onnxpb.ValueInfoProto {
		shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			if d == "" {
				shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{}
			} else {
				shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
					Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: d},
				}
			}
		}

		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(elemType)),
						Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
					},
				},
			},
		}
	}

	t.Run("batch_seq_len_two_shapes_same_session", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(7),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("dynamic_seq"),
				Input: []*onnxpb.ValueInfoProto{
					symbolicTensorInfo("a", onnxpb.TensorProto_FLOAT, []string{"batch", "seq_len"}),
					symbolicTensorInfo("b", onnxpb.TensorProto_FLOAT, []string{"batch", "seq_len"}),
				},
				Output: []*onnxpb.ValueInfoProto{
					symbolicTensorInfo("y", onnxpb.TensorProto_FLOAT, []string{"batch", "seq_len"}),
					symbolicTensorInfo("shape_y", onnxpb.TensorProto_INT64, []string{"rank"}),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Add"), Input: []string{"a", "b"}, Output: []string{"sum"}},
					{OpType: proto.String("Relu"), Input: []string{"sum"}, Output: []string{"y"}},
					{OpType: proto.String("Shape"), Input: []string{"y"}, Output: []string{"shape_y"}},
				},
			},
		}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)

		// Run 1: [1, 8]
		a1 := make([]float32, 8)
		b1 := make([]float32, 8)
		want1 := make([]float32, 8)
		for i := range a1 {
			a1[i] = float32(i) - 3
			b1[i] = 1.5
			if v := a1[i] + b1[i]; v > 0 {
				want1[i] = v
			}
		}

		out1, err := session.Run(context.Background(), map[string]*Tensor{
			"a": floatTensor(t, []int64{1, 8}, a1),
			"b": floatTensor(t, []int64{1, 8}, b1),
		}, RunOptions{})
		if err != nil {
			t.Fatalf("Run 1 [1,8] failed: %v", err)
		}

		assertFloats(t, out1[0].Tensor, []int64{1, 8}, want1)
		s1, err := out1[1].Tensor.Int64Values()
		if err != nil || !slices.Equal(s1, []int64{1, 8}) {
			t.Fatalf("Run 1 shape = %v, %v", s1, err)
		}

		// Run 2: [2, 12] on the same Session
		a2 := make([]float32, 24)
		b2 := make([]float32, 24)
		want2 := make([]float32, 24)
		for i := range a2 {
			a2[i] = float32(i%7) - 2
			b2[i] = 0.5
			if v := a2[i] + b2[i]; v > 0 {
				want2[i] = v
			}
		}

		out2, err := session.Run(context.Background(), map[string]*Tensor{
			"a": floatTensor(t, []int64{2, 12}, a2),
			"b": floatTensor(t, []int64{2, 12}, b2),
		}, RunOptions{})
		if err != nil {
			t.Fatalf("Run 2 [2,12] failed: %v", err)
		}

		assertFloats(t, out2[0].Tensor, []int64{2, 12}, want2)
		s2, err := out2[1].Tensor.Int64Values()
		if err != nil || !slices.Equal(s2, []int64{2, 12}) {
			t.Fatalf("Run 2 shape = %v, %v", s2, err)
		}

		// Run 3: mismatched shared symbolic non-leading dim within same Run must fail.
		badOut, badErr := session.Run(context.Background(), map[string]*Tensor{
			"a": floatTensor(t, []int64{1, 8}, a1),
			"b": floatTensor(t, []int64{1, 4}, a1[:4]),
		}, RunOptions{})
		if badOut != nil || !errors.Is(badErr, ErrInvalidArgument) {
			t.Fatalf("mismatched symbolic seq_len = %v, %v; want ErrInvalidArgument", badOut, badErr)
		}
	})

	t.Run("batch_c_h_w_two_shapes_same_session", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(6),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(11)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("dynamic_nchw"),
				Input: []*onnxpb.ValueInfoProto{
					symbolicTensorInfo("pixel_values", onnxpb.TensorProto_FLOAT, []string{"batch", "C", "", "W"}),
				},
				Output: []*onnxpb.ValueInfoProto{
					symbolicTensorInfo("pooled", onnxpb.TensorProto_FLOAT, []string{"batch", "C", "1", "1"}),
				},
				Node: []*onnxpb.NodeProto{
					{OpType: proto.String("Relu"), Input: []string{"pixel_values"}, Output: []string{"act"}},
					{OpType: proto.String("GlobalAveragePool"), Input: []string{"act"}, Output: []string{"pooled"}},
				},
			},
		}
		// Ensure output dims 2 and 3 are fixed 1.
		wire.Graph.Output[0].Type.GetTensorType().Shape.Dim[2].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}
		wire.Graph.Output[0].Type.GetTensorType().Shape.Dim[3].Value = &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: 1}

		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)

		// Run 1: [1, 2, 4, 4]
		in1 := make([]float32, 1*2*4*4)
		for i := range in1 {
			in1[i] = float32(i)
		}

		out1, err := session.Run(context.Background(), map[string]*Tensor{
			"pixel_values": floatTensor(t, []int64{1, 2, 4, 4}, in1),
		}, RunOptions{})
		if err != nil {
			t.Fatalf("Run 1 [1,2,4,4] failed: %v", err)
		}

		assertFloats(t, out1[0].Tensor, []int64{1, 2, 1, 1}, []float32{7.5, 23.5})

		// Run 2: [2, 3, 2, 2] on the same Session
		in2 := make([]float32, 2*3*2*2)
		for i := range in2 {
			in2[i] = float32(i + 1)
		}

		out2, err := session.Run(context.Background(), map[string]*Tensor{
			"pixel_values": floatTensor(t, []int64{2, 3, 2, 2}, in2),
		}, RunOptions{})
		if err != nil {
			t.Fatalf("Run 2 [2,3,2,2] failed: %v", err)
		}

		assertFloats(t, out2[0].Tensor, []int64{2, 3, 1, 1}, []float32{2.5, 6.5, 10.5, 14.5, 18.5, 22.5})
	})
}

func TestSessionOutputDimParamDownsampling(t *testing.T) {
	symInfo := func(name string, dims []string) *onnxpb.ValueInfoProto {
		shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
		for i, d := range dims {
			shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: d},
			}
		}

		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
						Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
					},
				},
			},
		}
	}

	wire := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(7),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(12)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("segformer_downsampled_output_dim_param"),
			Input: []*onnxpb.ValueInfoProto{
				symInfo("pixel_values", []string{"batch_size", "num_channels", "height", "width"}),
			},
			Output: []*onnxpb.ValueInfoProto{
				symInfo("logits", []string{"batch_size", "num_labels", "height", "width"}),
			},
			Initializer: []*onnxpb.TensorProto{
				{Name: proto.String("w"), DataType: proto.Int32(1), Dims: []int64{2, 3, 4, 4}, FloatData: make([]float32, 2*3*4*4)},
			},
			Node: []*onnxpb.NodeProto{{
				Name:   proto.String("downsample"),
				OpType: proto.String("Conv"),
				Input:  []string{"pixel_values", "w"},
				Output: []string{"logits"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{4, 4}},
				},
			}},
		},
	}

	session := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))

	for _, hw := range []int64{16, 8} {
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"pixel_values": floatTensor(t, []int64{1, 3, hw, hw}, make([]float32, 3*hw*hw)),
		}, RunOptions{})
		if err != nil {
			t.Fatalf("Run(hw=%d) error = %v", hw, err)
		}

		wantOut := []int64{1, 2, hw / 4, hw / 4}
		if !slices.Equal(outputs[0].Tensor.Shape(), wantOut) {
			t.Fatalf("hw=%d output shape = %v, want %v", hw, outputs[0].Tensor.Shape(), wantOut)
		}
	}
}
