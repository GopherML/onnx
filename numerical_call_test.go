package onnx

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"github.com/GopherML/onnx/internal/operators"
	"google.golang.org/protobuf/proto"
)

func numericalInputs(t *testing.T, wire *onnxpb.ModelProto) (inputs map[string]*Tensor) {
	t.Helper()
	inputs = make(map[string]*Tensor)
	for _, input := range wire.Graph.Input {
		shape := make([]int64, len(input.Type.GetTensorType().Shape.Dim))
		for axis, dimension := range input.Type.GetTensorType().Shape.Dim {
			shape[axis] = dimension.GetDimValue()
		}
		count, _, err := tensor.ValidateShape(shape, Float32)
		if err != nil {
			t.Fatal(err)
		}

		values := make([]float32, int(count))
		for index := range values {
			values[index] = 1
		}
		inputs[input.GetName()] = floatTensor(t, shape, values)
	}
	return inputs
}

func TestNumericalCallExactWorkspaceAndLiveBounds(t *testing.T) {
	tests := []struct {
		fixture   string
		workspace int64
	}{
		{"add_matching", 48}, {"sub_matching", 48}, {"mul_matching", 48}, {"div_matching", 0},
		{"add_broadcast", 0}, {"matmul_batch", 64}, {"matmul_dot", 4},
		{"matmul_empty_contraction", 0}, {"matmul_empty_output", 0},
		{"gemm_00_vector", 24}, {"gemm_11_full", 24}, {"gemm_empty_contraction", 24},
		{"relu_finite", 120}, {"relu_empty", 0}, {"sigmoid_finite", 60}, {"tanh_finite", 60},
		{"softmax_axis_1", 0}, {"softmax_empty_axis", 0},
	}
	for _, tt := range tests {
		t.Run(tt.fixture, func(t *testing.T) {
			wire := modelWire(t, "m1/"+tt.fixture)
			inputs := numericalInputs(t, wire)
			model := loadedModel(t, modelBytes(t, wire), Options{})
			session := modelSession(t, model)
			step := session.plan.steps[0]
			arguments := make([]*tensor.Tensor, len(step.Inputs))
			var inputBytes int64
			for slot, index := range step.Inputs {
				if index >= 0 {
					arguments[slot] = inputs[session.plan.values[index].Name].value
				}
			}
			for _, input := range inputs {
				inputBytes += input.ByteSize()
			}
			workspace := tt.workspace
			call, err := newNumericalCall(step, arguments, session.plan.limits)
			if err != nil || call.workspace != workspace {
				t.Fatalf("workspace = %v, want %d: %v", call, workspace, err)
			}

			original := session.plan.limits
			session.plan.limits.MaxWorkspaceBytes = workspace
			peak := max(inputBytes+call.bytes+workspace, inputBytes+2*call.bytes)
			session.plan.limits.MaxLiveBytes = peak
			if _, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
				t.Fatalf("exact budget: %v", err)
			}

			if workspace > 0 {
				session.plan.limits.MaxWorkspaceBytes--
				outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
				var diagnostic *Error
				if outputs != nil || !errors.Is(runErr, ErrLimit) || !errors.As(runErr, &diagnostic) || diagnostic.NodeIndex != 0 {
					t.Fatalf("workspace bound: %v, %v", outputs, runErr)
				}
			}

			session.plan.limits.MaxWorkspaceBytes = workspace
			if peak > 0 {
				session.plan.limits.MaxLiveBytes = peak - 1
				if outputs, runErr := session.Run(context.Background(), inputs, RunOptions{}); outputs != nil || !errors.Is(runErr, ErrLimit) {
					t.Fatalf("live bound: %v, %v", outputs, runErr)
				}
			}

			session.plan.limits = original
			if _, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
				t.Fatalf("recovery: %v", err)
			}
		})
	}
}

func TestNumericalScratchOverflow(t *testing.T) {
	if _, err := checkedScratch(math.MaxInt64, 2); !errors.Is(err, ErrLimit) {
		t.Fatal(err)
	}

	if _, err := sumScratch(math.MaxInt64, 1); !errors.Is(err, ErrLimit) {
		t.Fatal(err)
	}
}

func TestNumericalCallReluDestination(t *testing.T) {
	tests := []struct {
		name        string
		values      []float32
		want        []float32
		destination bool
	}{
		{
			name:        "finite",
			values:      []float32{-2, 0, 3},
			want:        []float32{0, 0, 3},
			destination: true,
		},
		{
			name:        "infinities and negative zero",
			values:      []float32{float32(math.Inf(-1)), float32(math.Inf(1)), math.Float32frombits(0x80000000)},
			want:        []float32{0, float32(math.Inf(1)), 0},
			destination: true,
		},
		{
			name:   "multiple NaNs",
			values: []float32{math.Float32frombits(0x7fc00001), -2, math.Float32frombits(0xffc00002), 3},
			want:   []float32{math.Float32frombits(0x7fc00001), 0, math.Float32frombits(0xffc00002), 3},
		},
		{
			name:   "signaling NaNs and payloads",
			values: []float32{math.Float32frombits(0x7f801234), math.Float32frombits(0xff805678), math.Float32frombits(0x7fffffff)},
			want:   []float32{math.Float32frombits(0x7f801234), math.Float32frombits(0xff805678), math.Float32frombits(0x7fffffff)},
		},
		{
			name:        "empty",
			destination: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				limits              Limits
				call                *numericalCall
				destination, output *tensor.Tensor
				err                 error
			)

			input := floatTensor(t, []int64{int64(len(tt.values))}, tt.values)
			if limits, err = (Limits{}).normalized(); err != nil {
				t.Fatal(err)
			}

			if call, err = newNumericalCall(operators.Step{Operator: "Relu"}, []*tensor.Tensor{input.value}, limits); err != nil {
				t.Fatal(err)
			}

			if destination, err = tensor.New(Float32, call.shape); err != nil {
				t.Fatal(err)
			}

			if output, err = call.run(context.Background(), destination); err != nil {
				t.Fatal(err)
			}

			if (output == destination) != tt.destination {
				t.Fatalf("returned destination = %t, want %t", output == destination, tt.destination)
			}

			var actual, unchanged, supplied []float32
			if actual, err = output.Float32Values(); err != nil {
				t.Fatal(err)
			}

			if unchanged, err = input.Float32Values(); err != nil {
				t.Fatal(err)
			}

			if supplied, err = destination.Float32Values(); err != nil {
				t.Fatal(err)
			}

			for index, want := range tt.want {
				if math.Float32bits(actual[index]) != math.Float32bits(want) {
					t.Fatalf("output[%d] = %08x, want %08x", index, math.Float32bits(actual[index]), math.Float32bits(want))
				}

				if math.Float32bits(unchanged[index]) != math.Float32bits(tt.values[index]) {
					t.Fatalf("input[%d] changed", index)
				}

				wantDestination := math.Float32bits(want)
				if math.IsNaN(float64(want)) {
					wantDestination = 0
				}

				if math.Float32bits(supplied[index]) != wantDestination {
					t.Fatalf("destination[%d] = %08x, want %08x", index, math.Float32bits(supplied[index]), wantDestination)
				}
			}
			if !tt.destination {
				var replacement *tensor.Tensor
				values := make([]float32, len(tt.values))
				for index := range values {
					values[index] = 91
				}
				if replacement, err = tensor.FromFloat32(call.shape, values); err != nil {
					t.Fatal(err)
				}

				if err = tensor.ReLUInto(replacement, destination); err != nil {
					t.Fatal(err)
				}

				if actual, err = output.Float32Values(); err != nil {
					t.Fatal(err)
				}

				for index, want := range tt.want {
					if math.Float32bits(actual[index]) != math.Float32bits(want) {
						t.Fatalf("output[%d] changed after destination reuse", index)
					}
				}
			}
		})
	}
}

// TestNumericalCallReluBits checks the adapter against the original float-value
// rule, independently of the new backend's integer-bit classification.
func TestNumericalCallReluBits(t *testing.T) {
	var (
		bits   = []uint32{0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc01234, 0xffc05678, 0x7f801234, 0xff805678, 0x7fffffff, 0xffffffff, 0x3f800000, 0xbf800000, 1, 0x80000001}
		limits Limits
		err    error
	)

	if limits, err = (Limits{}).normalized(); err != nil {
		t.Fatal(err)
	}

	for _, count := range []int{0, 1, 2, 3, 7, 14, 31, 32, 33, 42, 1023, 1024, 1025, 3136, 6272, 8193} {
		for _, pattern := range []string{"Finite", "Mixed", "RandomBits", "AllNaN", "FirstNaN", "MiddleNaN", "LastNaN"} {
			t.Run(fmt.Sprintf("%d_%s", count, pattern), func(t *testing.T) {
				var (
					values                     = make([]float32, count)
					random                     = rand.New(rand.NewSource(int64(count)))
					input, destination, output *tensor.Tensor
					call                       *numericalCall
					actual, unchanged          []float32
					probeErr                   error
				)

				for index := range values {
					valueBits := math.Float32bits(float32(index%17) - 8)
					switch pattern {
					case "Mixed":
						valueBits = bits[index%len(bits)]
					case "RandomBits":
						valueBits = random.Uint32()
					case "AllNaN":
						valueBits = bits[4+index%6]
					}
					if pattern == "FirstNaN" && index == 0 || pattern == "MiddleNaN" && index == count/2 || pattern == "LastNaN" && index == count-1 {
						valueBits = 0xff801234
					}

					values[index] = math.Float32frombits(valueBits)
				}
				shape := []int64{int64(count)}
				if count == 1 {
					shape = nil
				} else if count == 0 && pattern == "Mixed" {
					shape = []int64{2, 0, 3}
				} else if count == 42 {
					shape = []int64{2, 3, 7}
				}

				if input, probeErr = tensor.FromFloat32(shape, values); probeErr != nil {
					t.Fatal(probeErr)
				}

				if destination, probeErr = tensor.New(Float32, input.Shape()); probeErr != nil {
					t.Fatal(probeErr)
				}

				if call, probeErr = newNumericalCall(operators.Step{Operator: "Relu"}, []*tensor.Tensor{input}, limits); probeErr != nil {
					t.Fatal(probeErr)
				}

				if output, probeErr = call.run(context.Background(), destination); probeErr != nil {
					t.Fatal(probeErr)
				}

				if actual, probeErr = output.Float32Values(); probeErr != nil {
					t.Fatal(probeErr)
				}

				if unchanged, probeErr = input.Float32Values(); probeErr != nil {
					t.Fatal(probeErr)
				}

				for index, value := range values {
					inputBits := math.Float32bits(value)
					var want uint32
					if value > 0 || math.IsNaN(float64(value)) {
						want = inputBits
					}

					if math.Float32bits(actual[index]) != want || math.Float32bits(unchanged[index]) != inputBits {
						t.Fatalf("index=%d input=%08x actual=%08x want=%08x unchanged=%08x", index, inputBits, math.Float32bits(actual[index]), want, math.Float32bits(unchanged[index]))
					}
				}
			})
		}
	}
}

// legacyReluCorrection retains the old copying repair as a test/benchmark oracle.
func legacyReluCorrection(ctx context.Context, source, output *tensor.Tensor, shape []int64) (out *tensor.Tensor, err error) {
	var input, values []float32
	if input, err = source.Float32Values(); err != nil {
		return nil, err
	}

	for index, value := range input {
		if index%1024 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}

		if math.IsNaN(float64(value)) {
			// Inputs without NaNs already have the correct destination result.
			// Only materialize a corrected copy when NaN propagation needs it.
			if values == nil {
				if values, err = output.Float32Values(); err != nil {
					return nil, err
				}
			}

			values[index] = value
		}
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	if values == nil {
		return output, nil
	}

	return tensor.FromFloat32(shape, values)
}

func TestNumericalCallReluCancellationDestination(t *testing.T) {
	for _, cause := range []error{context.Canceled, context.DeadlineExceeded} {
		for _, size := range []int{0, 1, 1023, 1024, 1025, 2049, 6272, 8193} {
			for _, nan := range []bool{false, true} {
				checks := 2
				if size > 0 {
					checks = 3 + (size+1023)/1024
				}

				for boundary := 1; boundary <= checks+1; boundary++ {
					t.Run(fmt.Sprintf("%v/%d/nan%t/check%d", cause, size, nan, boundary), func(t *testing.T) {
						var (
							values                = make([]float32, size)
							before                = make([]float32, size)
							input, output, legacy *tensor.Tensor
							actual, original      []float32
							want                  []float32
							call                  *numericalCall
							limits                Limits
							err                   error
						)

						for index := range values {
							values[index] = float32(index%17) - 8
							before[index] = 91
							if nan && index%7 == 0 {
								values[index] = math.Float32frombits(0xff801234)
							}
						}

						if input, err = tensor.FromFloat32([]int64{int64(size)}, values); err != nil {
							t.Fatal(err)
						}

						if output, err = tensor.FromFloat32(input.Shape(), before); err != nil {
							t.Fatal(err)
						}

						if legacy, err = tensor.New(Float32, input.Shape()); err != nil {
							t.Fatal(err)
						}

						if err = tensor.ReLUInto(input, legacy); err != nil {
							t.Fatal(err)
						}

						if want, err = legacy.Float32Values(); err != nil {
							t.Fatal(err)
						}

						if limits, err = (Limits{}).normalized(); err != nil {
							t.Fatal(err)
						}

						if call, err = newNumericalCall(operators.Step{Operator: "Relu"}, []*tensor.Tensor{input}, limits); err != nil {
							t.Fatal(err)
						}

						ctx := newCancelContext(boundary)
						defer ctx.cancel()
						var runContext context.Context = ctx
						if cause == context.DeadlineExceeded {
							runContext = newDeadlineContext(ctx)
						}

						result, runErr := call.run(runContext, output)
						if boundary <= checks {
							if result != nil || runErr != cause || errors.Is(runErr, ErrInvalidModel) || ctx.checks != boundary {
								t.Fatalf("checks=%d result=%v err=%v", ctx.checks, result, runErr)
							}
						} else {
							if runErr != nil || ctx.checks != checks || (result == output) != (!nan || size == 0) {
								t.Fatalf("checks=%d same=%t err=%v", ctx.checks, result == output, runErr)
							}

							var reference *tensor.Tensor
							if reference, err = legacyReluCorrection(context.Background(), input, legacy, call.shape); err != nil {
								t.Fatal(err)
							}

							checkNumericalReluBits(t, result, reference)
							// Reuse the supplied destination after success. Any NaN result
							// must own its storage independently of that destination.
							if result != output {
								if err = tensor.ReLUInto(legacy, output); err != nil {
									t.Fatal(err)
								}

								checkNumericalReluBits(t, result, reference)
							}
						}

						if boundary == 1 {
							want = before
						}

						if actual, err = output.Float32Values(); err != nil {
							t.Fatal(err)
						}

						if original, err = input.Float32Values(); err != nil {
							t.Fatal(err)
						}

						for index := range values {
							if math.Float32bits(actual[index]) != math.Float32bits(want[index]) || math.Float32bits(original[index]) != math.Float32bits(values[index]) {
								t.Fatalf("index=%d destination=%08x want=%08x input=%08x original=%08x", index, math.Float32bits(actual[index]), math.Float32bits(want[index]), math.Float32bits(original[index]), math.Float32bits(values[index]))
							}
						}
					})
				}
			}
		}
	}
}

func checkNumericalReluBits(t *testing.T, actual, expected *tensor.Tensor) {
	t.Helper()
	var (
		got, want []float32
		err       error
	)

	if got, err = actual.Float32Values(); err != nil {
		t.Fatal(err)
	}

	if want, err = expected.Float32Values(); err != nil {
		t.Fatal(err)
	}

	for index, value := range want {
		if math.Float32bits(got[index]) != math.Float32bits(value) {
			t.Fatalf("index=%d got=%08x want=%08x", index, math.Float32bits(got[index]), math.Float32bits(value))
		}
	}
}

func TestNumericalCallReluValidationPrecedence(t *testing.T) {
	var (
		input, wrongShape *tensor.Tensor
		limits            Limits
		call              *numericalCall
		err               error
	)

	if input, err = tensor.FromFloat32(nil, []float32{2}); err != nil {
		t.Fatal(err)
	}

	if wrongShape, err = tensor.FromFloat32([]int64{1}, []float32{91}); err != nil {
		t.Fatal(err)
	}

	if limits, err = (Limits{}).normalized(); err != nil {
		t.Fatal(err)
	}

	if call, err = newNumericalCall(operators.Step{Operator: "Relu"}, []*tensor.Tensor{input}, limits); err != nil {
		t.Fatal(err)
	}

	for _, boundary := range []int{1, 2} {
		ctx := newCancelContext(boundary)
		defer ctx.cancel()
		out, runErr := call.run(ctx, wrongShape)
		if out != nil || ctx.checks != 1 || boundary == 1 && runErr != context.Canceled || boundary == 2 && !errors.Is(runErr, ErrInvalidModel) {
			t.Fatalf("boundary=%d checks=%d out=%v err=%v", boundary, ctx.checks, out, runErr)
		}

		var values []float32
		if values, err = wrongShape.Float32Values(); err != nil {
			t.Fatal(err)
		}

		if values[0] != 91 {
			t.Fatal("validation changed destination")
		}
	}
}

func TestNumericalCallReluValidation(t *testing.T) {
	var (
		limits                              Limits
		input, wrongShape, wrongType, empty *tensor.Tensor
		call, emptyCall                     *numericalCall
		invalid                             tensor.Tensor
		err                                 error
	)

	if limits, err = (Limits{}).normalized(); err != nil {
		t.Fatal(err)
	}

	if input, err = tensor.FromFloat32([]int64{3}, []float32{-1, 2, math.Float32frombits(0xff801234)}); err != nil {
		t.Fatal(err)
	}

	if wrongShape, err = tensor.FromFloat32([]int64{1, 3}, []float32{91, 92, 93}); err != nil {
		t.Fatal(err)
	}

	if wrongType, err = tensor.FromInt64([]int64{3}, []int64{91, 92, 93}); err != nil {
		t.Fatal(err)
	}

	if empty, err = tensor.FromFloat32([]int64{2, 0, 3}, nil); err != nil {
		t.Fatal(err)
	}

	if call, err = newNumericalCall(operators.Step{Operator: "Relu"}, []*tensor.Tensor{input}, limits); err != nil {
		t.Fatal(err)
	}

	if emptyCall, err = newNumericalCall(operators.Step{Operator: "Relu"}, []*tensor.Tensor{empty}, limits); err != nil {
		t.Fatal(err)
	}

	shallow := *input
	emptyShallow := *empty
	tests := []struct {
		name        string
		call        *numericalCall
		destination *tensor.Tensor
	}{
		{"shape", call, wrongShape},
		{"dtype", call, wrongType},
		{"invalid", call, &invalid},
		{"alias", call, input},
		{"shallow alias", call, &shallow},
		{"empty alias", emptyCall, empty},
		{"empty shallow alias", emptyCall, &emptyShallow},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				before   []float32
				integers []int64
			)

			if tt.destination.DataType() == Float32 {
				if before, err = tt.destination.Float32Values(); err != nil {
					t.Fatal(err)
				}
			} else if tt.destination.DataType() == Int64 {
				if integers, err = tt.destination.Int64Values(); err != nil {
					t.Fatal(err)
				}
			}

			output, runErr := tt.call.run(context.Background(), tt.destination)
			if output != nil || !errors.Is(runErr, ErrInvalidModel) {
				t.Fatalf("output=%v error=%v", output, runErr)
			}

			if before != nil {
				var actual []float32
				if actual, err = tt.destination.Float32Values(); err != nil {
					t.Fatal(err)
				}

				for index, value := range before {
					if math.Float32bits(actual[index]) != math.Float32bits(value) {
						t.Fatal("destination changed on validation error")
					}
				}
			} else if integers != nil {
				var actual []int64
				if actual, err = tt.destination.Int64Values(); err != nil {
					t.Fatal(err)
				}

				for index, value := range integers {
					if actual[index] != value {
						t.Fatal("destination changed on validation error")
					}
				}
			}
		})
	}
}

func buildGeluModelProto(opset int64, shape []int64, elemType int32, attrs []*onnxpb.AttributeProto) (model *onnxpb.ModelProto) {
	dims := make([]*onnxpb.TensorShapeProto_Dimension, len(shape))
	for i, size := range shape {
		dims[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: size},
		}
	}

	makeValueInfo := func(name string) *onnxpb.ValueInfoProto {
		return &onnxpb.ValueInfoProto{
			Name: proto.String(name),
			Type: &onnxpb.TypeProto{
				Value: &onnxpb.TypeProto_TensorType{
					TensorType: &onnxpb.TypeProto_Tensor{
						ElemType: proto.Int32(elemType),
						Shape:    &onnxpb.TensorShapeProto{Dim: dims},
					},
				},
			},
		}
	}

	return &onnxpb.ModelProto{
		IrVersion:    proto.Int64(8),
		ProducerName: proto.String("onnx-gelu-test"),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String(""), Version: proto.Int64(opset)},
		},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("gelu_graph"),
			Input:  []*onnxpb.ValueInfoProto{makeValueInfo("x")},
			Output: []*onnxpb.ValueInfoProto{makeValueInfo("y")},
			Node: []*onnxpb.NodeProto{
				{
					Name:      proto.String("gelu"),
					OpType:    proto.String("Gelu"),
					Input:     []string{"x"},
					Output:    []string{"y"},
					Attribute: attrs,
				},
			},
		},
	}
}

func TestGeluAttributeValidation(t *testing.T) {
	type testcase struct {
		name     string
		opset    int64
		elemType int32
		attrs    []*onnxpb.AttributeProto
		wantErr  error
	}

	tests := []testcase{
		{
			name:     "default omitted approximate",
			opset:    20,
			elemType: 1,
		},
		{
			name:     "explicit none",
			opset:    20,
			elemType: 1,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("none")},
			},
		},
		{
			name:     "explicit tanh",
			opset:    20,
			elemType: 1,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("tanh")},
			},
		},
		{
			name:     "unknown approximate value",
			opset:    20,
			elemType: 1,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("fast")},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "empty approximate string",
			opset:    20,
			elemType: 1,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("")},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "wrong approximate type",
			opset:    20,
			elemType: 1,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "unknown attribute",
			opset:    20,
			elemType: 1,
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("extra"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
			},
			wantErr: ErrUnsupported,
		},
		{
			name:     "unsupported in opset 17",
			opset:    17,
			elemType: 1,
			wantErr:  ErrUnsupported,
		},
		{
			name:     "unsupported int64 dtype",
			opset:    20,
			elemType: 7,
			wantErr:  ErrUnsupported,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data := modelBytes(t, buildGeluModelProto(tt.opset, []int64{4}, tt.elemType, tt.attrs))
			model, err := LoadBytes(context.Background(), data, Options{})
			if tt.wantErr != nil {
				if model != nil || !errors.Is(err, tt.wantErr) {
					t.Fatalf("LoadBytes = %v, %v; want error %v", model, err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("LoadBytes unexpected error: %v", err)
			}

			if closeErr := model.Close(); closeErr != nil {
				t.Fatal(closeErr)
			}
		})
	}
}

func TestGeluCPUReference(t *testing.T) {
	refGelu := func(v float32, tanhMode bool) float32 {
		x := float64(v)
		if math.IsNaN(x) {
			return v
		}

		if math.IsInf(x, -1) {
			return 0
		}

		if math.IsInf(x, 1) {
			return float32(math.Inf(1))
		}

		if tanhMode {
			inner := math.Sqrt(2.0/math.Pi) * (x + 0.044715*x*x*x)
			return float32(0.5 * x * (1.0 + math.Tanh(inner)))
		}

		return float32(0.5 * x * (1.0 + math.Erf(x/math.Sqrt2)))
	}

	modes := []struct {
		name     string
		attrs    []*onnxpb.AttributeProto
		tanhMode bool
	}{
		{"default", nil, false},
		{"none", []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("none")}}, false},
		{"tanh", []*onnxpb.AttributeProto{{Name: proto.String("approximate"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("tanh")}}, true},
	}

	samples := []float32{
		-100, -10, -5, -2, -1, -0.5, -0.1, 0, 0.1, 0.5, 1, 2, 5, 10, 100,
		float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)),
	}

	for _, mode := range modes {
		t.Run(mode.name, func(t *testing.T) {
			t.Run("values_and_specials", func(t *testing.T) {
				data := modelBytes(t, buildGeluModelProto(20, []int64{int64(len(samples))}, 1, mode.attrs))
				model := loadedModel(t, data, Options{})
				session := modelSession(t, model)
				outputs, err := session.Run(context.Background(), map[string]*Tensor{
					"x": floatTensor(t, []int64{int64(len(samples))}, samples),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				got, err := outputs[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				for i, x := range samples {
					want := refGelu(x, mode.tanhMode)
					if math.IsNaN(float64(want)) {
						if !math.IsNaN(float64(got[i])) {
							t.Fatalf("idx %d (x=%v): got %v, want NaN", i, x, got[i])
						}

						continue
					}

					if math.IsInf(float64(want), 0) {
						if got[i] != want {
							t.Fatalf("idx %d (x=%v): got %v, want %v", i, x, got[i], want)
						}

						continue
					}

					if diff := math.Abs(float64(got[i] - want)); diff > 1e-6 {
						t.Fatalf("idx %d (x=%v): got %.8g, want %.8g (diff=%.3e)", i, x, got[i], want, diff)
					}
				}
			})

			t.Run("scalar", func(t *testing.T) {
				data := modelBytes(t, buildGeluModelProto(20, nil, 1, mode.attrs))
				model := loadedModel(t, data, Options{})
				session := modelSession(t, model)
				outputs, err := session.Run(context.Background(), map[string]*Tensor{
					"x": floatTensor(t, nil, []float32{1.25}),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				if len(outputs[0].Tensor.Shape()) != 0 {
					t.Fatalf("scalar shape = %v, want []", outputs[0].Tensor.Shape())
				}

				got, err := outputs[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				want := refGelu(1.25, mode.tanhMode)
				if diff := math.Abs(float64(got[0] - want)); diff > 1e-6 {
					t.Fatalf("scalar got %.8g, want %.8g", got[0], want)
				}
			})

			t.Run("empty", func(t *testing.T) {
				data := modelBytes(t, buildGeluModelProto(20, []int64{2, 0, 3}, 1, mode.attrs))
				model := loadedModel(t, data, Options{})
				session := modelSession(t, model)
				outputs, err := session.Run(context.Background(), map[string]*Tensor{
					"x": floatTensor(t, []int64{2, 0, 3}, nil),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				if outputs[0].Tensor.Len() != 0 {
					t.Fatalf("empty len = %d, want 0", outputs[0].Tensor.Len())
				}
			})
		})
	}
}

func makeONNX12ValueInfo(name string, elemType int32, shape []int64, shapeKnown bool) (info *onnxpb.ValueInfoProto) {
	tensorType := &onnxpb.TypeProto_Tensor{
		ElemType: proto.Int32(elemType),
	}
	if shapeKnown {
		dims := make([]*onnxpb.TensorShapeProto_Dimension, len(shape))
		for axis, size := range shape {
			dims[axis] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: size},
			}
		}

		tensorType.Shape = &onnxpb.TensorShapeProto{Dim: dims}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{TensorType: tensorType},
		},
	}
}

func makeONNX12Model(opset int64, inputs, outputs []*onnxpb.ValueInfoProto, inits []*onnxpb.TensorProto, nodes []*onnxpb.NodeProto) (model *onnxpb.ModelProto) {
	return &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(opset)}},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("onnx12_test"),
			Input:       inputs,
			Output:      outputs,
			Initializer: inits,
			Node:        nodes,
		},
	}
}

func assertFloatSliceExact(t *testing.T, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len = %d, want %d", len(got), len(want))
	}

	for index := range got {
		g, w := float64(got[index]), float64(want[index])
		if math.IsNaN(w) {
			if !math.IsNaN(g) {
				t.Fatalf("index %d: got %v, want NaN", index, got[index])
			}

			continue
		}

		if math.IsInf(w, 1) {
			if !math.IsInf(g, 1) {
				t.Fatalf("index %d: got %v, want +Inf", index, got[index])
			}

			continue
		}

		if math.IsInf(w, -1) {
			if !math.IsInf(g, -1) {
				t.Fatalf("index %d: got %v, want -Inf", index, got[index])
			}

			continue
		}

		if diff := math.Abs(g - w); diff > tol {
			t.Fatalf("index %d: got %.8g, want %.8g (diff %.3e)", index, got[index], want[index], diff)
		}
	}
}

func TestClipCPUAndValidation(t *testing.T) {
	nanVal := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	negZero := float32(math.Copysign(0, -1))
	samples := []float32{negInf, -10, -1.5, negZero, 0, 0.5, 2.5, 10, posInf, nanVal}

	for _, opset := range []int64{13, 17, 20} {
		t.Run(fmt.Sprintf("opset%d", opset), func(t *testing.T) {
			cases := []struct {
				name       string
				nodeInputs []string
				hasMin     bool
				hasMax     bool
				minVal     float32
				maxVal     float32
				want       []float32
			}{
				{
					name:       "unbounded_1_input",
					nodeInputs: []string{"x"},
					want:       []float32{negInf, -10, -1.5, negZero, 0, 0.5, 2.5, 10, posInf, nanVal},
				},
				{
					name:       "min_only_2_inputs",
					nodeInputs: []string{"x", "min"},
					hasMin:     true,
					minVal:     -1,
					want:       []float32{-1, -1, -1, 0, 0, 0.5, 2.5, 10, posInf, nanVal},
				},
				{
					name:       "max_only_empty_slot1",
					nodeInputs: []string{"x", "", "max"},
					hasMax:     true,
					maxVal:     2,
					want:       []float32{negInf, -10, -1.5, 0, 0, 0.5, 2, 2, 2, nanVal},
				},
				{
					name:       "both_min_and_max",
					nodeInputs: []string{"x", "min", "max"},
					hasMin:     true,
					hasMax:     true,
					minVal:     -1,
					maxVal:     2,
					want:       []float32{-1, -1, -1, 0, 0, 0.5, 2, 2, 2, nanVal},
				},
				{
					name:       "min_gt_max",
					nodeInputs: []string{"x", "min", "max"},
					hasMin:     true,
					hasMax:     true,
					minVal:     5,
					maxVal:     1,
					want:       []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, nanVal},
				},
				{
					name:       "nan_min_propagates",
					nodeInputs: []string{"x", "min", "max"},
					hasMin:     true,
					hasMax:     true,
					minVal:     nanVal,
					maxVal:     2,
					want:       []float32{nanVal, nanVal, nanVal, nanVal, nanVal, nanVal, nanVal, nanVal, nanVal, nanVal},
				},
			}

			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					var (
						graphInputs = []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{int64(len(samples))}, true)}
						runInputs   = map[string]*Tensor{"x": floatTensor(t, []int64{int64(len(samples))}, samples)}
					)

					if tc.hasMin {
						graphInputs = append(graphInputs, makeONNX12ValueInfo("min", 1, nil, true))
						runInputs["min"] = floatTensor(t, nil, []float32{tc.minVal})
					}

					if tc.hasMax {
						graphInputs = append(graphInputs, makeONNX12ValueInfo("max", 1, nil, true))
						runInputs["max"] = floatTensor(t, nil, []float32{tc.maxVal})
					}

					wire := makeONNX12Model(
						opset,
						graphInputs,
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{int64(len(samples))}, true)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: tc.nodeInputs, Output: []string{"y"}}},
					)
					model := loadedModel(t, modelBytes(t, wire), Options{})
					session := modelSession(t, model)
					outputs, err := session.Run(context.Background(), runInputs, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					got, err := outputs[0].Tensor.Float32Values()
					if err != nil {
						t.Fatal(err)
					}

					assertFloatSliceExact(t, got, tc.want, 0)
				})
			}
		})
	}

	t.Run("scalar_and_empty", func(t *testing.T) {
		wire := makeONNX12Model(
			17,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", 1, nil, true),
				makeONNX12ValueInfo("min", 1, nil, true),
				makeONNX12ValueInfo("max", 1, nil, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"x", "min", "max"}, Output: []string{"y"}}},
		)
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"x":   floatTensor(t, nil, []float32{5}),
			"min": floatTensor(t, nil, []float32{0}),
			"max": floatTensor(t, nil, []float32{3}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, outputs[0].Tensor, []int64{}, []float32{3})

		emptyWire := makeONNX12Model(
			17,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("x", 1, []int64{2, 0, 3}, true),
				makeONNX12ValueInfo("min", 1, nil, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 0, 3}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: []string{"x", "min"}, Output: []string{"y"}}},
		)
		emptyModel := loadedModel(t, modelBytes(t, emptyWire), Options{})
		emptySession := modelSession(t, emptyModel)
		emptyOut, err := emptySession.Run(context.Background(), map[string]*Tensor{
			"x":   floatTensor(t, []int64{2, 0, 3}, nil),
			"min": floatTensor(t, nil, []float32{0}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		if emptyOut[0].Tensor.Len() != 0 {
			t.Fatalf("empty len = %d, want 0", emptyOut[0].Tensor.Len())
		}
	})

	t.Run("reject_non_scalar_bounds", func(t *testing.T) {
		for _, slot := range []int{1, 2} {
			inputs := []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{4}, true)}
			nodeInputs := []string{"x"}
			if slot == 1 {
				inputs = append(inputs, makeONNX12ValueInfo("min", 1, []int64{1}, true))
				nodeInputs = append(nodeInputs, "min")
			} else {
				inputs = append(inputs, makeONNX12ValueInfo("max", 1, []int64{1}, true))
				nodeInputs = append(nodeInputs, "", "max")
			}

			wire := makeONNX12Model(
				17,
				inputs,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{4}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("clip"), OpType: proto.String("Clip"), Input: nodeInputs, Output: []string{"y"}}},
			)
			if _, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); !errors.Is(err, ErrInvalidModel) {
				t.Fatalf("slot %d non-scalar bound = %v, want ErrInvalidModel", slot, err)
			}
		}
	})
}

func TestLeakyReluCPUAndValidation(t *testing.T) {
	nanVal := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	negZero := float32(math.Copysign(0, -1))
	samples := []float32{negInf, -4, -1, negZero, 0, 1, 4, posInf, nanVal}

	for _, opset := range []int64{13, 17, 20} {
		t.Run(fmt.Sprintf("opset%d", opset), func(t *testing.T) {
			cases := []struct {
				name  string
				alpha float32
				attrs []*onnxpb.AttributeProto
			}{
				{"default_alpha", 0.01, nil},
				{"custom_alpha_0.2", 0.2, []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.2)}}},
				{"alpha_zero", 0, []*onnxpb.AttributeProto{{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0)}}},
			}

			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					wire := makeONNX12Model(
						opset,
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{int64(len(samples))}, true)},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{int64(len(samples))}, true)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("lrelu"), OpType: proto.String("LeakyRelu"), Input: []string{"x"}, Output: []string{"y"}, Attribute: tc.attrs}},
					)
					model := loadedModel(t, modelBytes(t, wire), Options{})
					session := modelSession(t, model)
					outputs, err := session.Run(context.Background(), map[string]*Tensor{
						"x": floatTensor(t, []int64{int64(len(samples))}, samples),
					}, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					got, err := outputs[0].Tensor.Float32Values()
					if err != nil {
						t.Fatal(err)
					}

					want := make([]float32, len(samples))
					for i, v := range samples {
						if math.IsNaN(float64(v)) || v >= 0 {
							want[i] = v
						} else {
							want[i] = tc.alpha * v
						}
					}

					assertFloatSliceExact(t, got, want, 1e-6)
				})
			}
		})
	}
}

func TestErfAndSqrtCPUAndValidation(t *testing.T) {
	nanVal := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	negZero := float32(math.Copysign(0, -1))

	for _, opset := range []int64{13, 17, 20} {
		t.Run(fmt.Sprintf("Erf_opset%d", opset), func(t *testing.T) {
			samples := []float32{negInf, -3, -1, -0.5, negZero, 0, 0.5, 1, 3, posInf, nanVal}
			wire := makeONNX12Model(
				opset,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{int64(len(samples))}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{int64(len(samples))}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("erf"), OpType: proto.String("Erf"), Input: []string{"x"}, Output: []string{"y"}}},
			)
			model := loadedModel(t, modelBytes(t, wire), Options{})
			session := modelSession(t, model)
			outputs, err := session.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, []int64{int64(len(samples))}, samples),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			got, err := outputs[0].Tensor.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			want := make([]float32, len(samples))
			for i, v := range samples {
				want[i] = float32(math.Erf(float64(v)))
			}

			assertFloatSliceExact(t, got, want, 0)
		})

		t.Run(fmt.Sprintf("Sqrt_opset%d", opset), func(t *testing.T) {
			samples := []float32{negInf, -4, -0.01, negZero, 0, 0.25, 1, 2, 9, posInf, nanVal}
			wire := makeONNX12Model(
				opset,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{int64(len(samples))}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{int64(len(samples))}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("sqrt"), OpType: proto.String("Sqrt"), Input: []string{"x"}, Output: []string{"y"}}},
			)
			model := loadedModel(t, modelBytes(t, wire), Options{})
			session := modelSession(t, model)
			outputs, err := session.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, []int64{int64(len(samples))}, samples),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			got, err := outputs[0].Tensor.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			want := make([]float32, len(samples))
			for i, v := range samples {
				want[i] = float32(math.Sqrt(float64(v)))
			}

			assertFloatSliceExact(t, got, want, 0)
			if !math.Signbit(float64(got[3])) {
				t.Fatalf("Sqrt(-0) lost negative zero signbit: %v", got[3])
			}
		})
	}
}

func TestPowCPUAndValidation(t *testing.T) {
	nanVal := float32(math.NaN())
	for _, opset := range []int64{13, 17, 20} {
		t.Run(fmt.Sprintf("opset%d_same_and_scalar", opset), func(t *testing.T) {
			a := []float32{-2, -2, 0, nanVal, 1, 3}
			b := []float32{2, 0.5, 0, 0, nanVal, 2}
			want := make([]float32, len(a))
			for i := range a {
				want[i] = float32(math.Pow(float64(a[i]), float64(b[i])))
			}

			wire := makeONNX12Model(
				opset,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("a", 1, []int64{int64(len(a))}, true),
					makeONNX12ValueInfo("b", 1, []int64{int64(len(b))}, true),
				},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{int64(len(a))}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"a", "b"}, Output: []string{"y"}}},
			)
			model := loadedModel(t, modelBytes(t, wire), Options{})
			session := modelSession(t, model)
			outputs, err := session.Run(context.Background(), map[string]*Tensor{
				"a": floatTensor(t, []int64{int64(len(a))}, a),
				"b": floatTensor(t, []int64{int64(len(b))}, b),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			got, err := outputs[0].Tensor.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			assertFloatSliceExact(t, got, want, 0)
		})
	}

	t.Run("multidirectional_broadcast_and_empty", func(t *testing.T) {
		wire := makeONNX12Model(
			17,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 1, []int64{2, 1, 3}, true),
				makeONNX12ValueInfo("b", 1, []int64{1, 2, 1}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 2, 3}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"a", "b"}, Output: []string{"y"}}},
		)
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		aVals := []float32{2, 3, 4, 5, 6, 7}
		bVals := []float32{2, 3}
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"a": floatTensor(t, []int64{2, 1, 3}, aVals),
			"b": floatTensor(t, []int64{1, 2, 1}, bVals),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		want := []float32{
			4, 9, 16,
			8, 27, 64,
			25, 36, 49,
			125, 216, 343,
		}
		assertFloats(t, outputs[0].Tensor, []int64{2, 2, 3}, want)

		// Incompatible broadcast rejected.
		badWire := makeONNX12Model(
			17,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 1, []int64{2, 3}, true),
				makeONNX12ValueInfo("b", 1, []int64{2, 4}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("pow"), OpType: proto.String("Pow"), Input: []string{"a", "b"}, Output: []string{"y"}}},
		)
		if _, err = LoadBytes(context.Background(), modelBytes(t, badWire), Options{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("incompatible Pow broadcast = %v, want ErrInvalidModel", err)
		}
	})
}

func TestReduceMeanCPUAndValidation(t *testing.T) {
	// [2, 2, 3] tensor: 1..12
	dataVals := []float32{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
		10, 11, 12,
	}

	// Schema 13 (opsets 13 and 17): axes attribute + keepdims.
	for _, opset := range []int64{13, 17} {
		t.Run(fmt.Sprintf("opset%d", opset), func(t *testing.T) {
			cases := []struct {
				name      string
				attrs     []*onnxpb.AttributeProto
				wantShape []int64
				wantVals  []float32
			}{
				{
					name:      "default_all_keepdims1",
					wantShape: []int64{1, 1, 1},
					wantVals:  []float32{6.5},
				},
				{
					name: "all_keepdims0_scalar",
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
					wantShape: []int64{},
					wantVals:  []float32{6.5},
				},
				{
					name: "trailing_neg1_keepdims1",
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-1}},
					},
					wantShape: []int64{2, 2, 1},
					wantVals:  []float32{2, 5, 8, 11},
				},
				{
					name: "non_contiguous_0_2_keepdims0",
					attrs: []*onnxpb.AttributeProto{
						{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, -1}},
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
					wantShape: []int64{2},
					wantVals:  []float32{5, 8},
				},
			}

			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					wire := makeONNX12Model(
						opset,
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2, 3}, true)},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, tc.wantShape, true)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"y"}, Attribute: tc.attrs}},
					)
					model := loadedModel(t, modelBytes(t, wire), Options{})
					session := modelSession(t, model)
					outputs, err := session.Run(context.Background(), map[string]*Tensor{
						"x": floatTensor(t, []int64{2, 2, 3}, dataVals),
					}, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					assertFloats(t, outputs[0].Tensor, tc.wantShape, tc.wantVals)
				})
			}
		})
	}

	// Schema 18 (opset 20): optional int64 1D axes input + keepdims + noop_with_empty_axes.
	t.Run("opset20_schema18", func(t *testing.T) {
		cases := []struct {
			name        string
			axes        []int64
			hasAxes     bool
			dynamicAxes bool
			keepdims    int64
			noopEmpty   int64
			wantShape   []int64
			wantVals    []float32
		}{
			{
				name:      "omitted_axes_reduce_all",
				hasAxes:   false,
				keepdims:  1,
				noopEmpty: 0,
				wantShape: []int64{1, 1, 1},
				wantVals:  []float32{6.5},
			},
			{
				name:      "omitted_axes_noop_identity",
				hasAxes:   false,
				keepdims:  0,
				noopEmpty: 1,
				wantShape: []int64{2, 2, 3},
				wantVals:  dataVals,
			},
			{
				name:      "empty_axes_noop_identity",
				axes:      []int64{},
				hasAxes:   true,
				keepdims:  0,
				noopEmpty: 1,
				wantShape: []int64{2, 2, 3},
				wantVals:  dataVals,
			},
			{
				name:      "const_axes_neg1_keepdims1",
				axes:      []int64{-1},
				hasAxes:   true,
				keepdims:  1,
				noopEmpty: 0,
				wantShape: []int64{2, 2, 1},
				wantVals:  []float32{2, 5, 8, 11},
			},
			{
				name:        "dynamic_axes_middle_keepdims0",
				axes:        []int64{1},
				hasAxes:     true,
				dynamicAxes: true,
				keepdims:    0,
				noopEmpty:   0,
				wantShape:   []int64{2, 3},
				wantVals:    []float32{2.5, 3.5, 4.5, 8.5, 9.5, 10.5},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				graphInputs := []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2, 3}, true)}
				var inits []*onnxpb.TensorProto
				nodeInputs := []string{"x"}
				runInputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 2, 3}, dataVals)}

				if tc.hasAxes {
					nodeInputs = append(nodeInputs, "axes")
					if tc.dynamicAxes {
						graphInputs = append(graphInputs, makeONNX12ValueInfo("axes", 7, []int64{int64(len(tc.axes))}, true))
						runInputs["axes"] = intTensor(t, []int64{int64(len(tc.axes))}, tc.axes)
					} else {
						inits = append(inits, &onnxpb.TensorProto{
							Name:      proto.String("axes"),
							DataType:  proto.Int32(7),
							Dims:      []int64{int64(len(tc.axes))},
							Int64Data: tc.axes,
						})
					}
				}

				attrs := []*onnxpb.AttributeProto{
					{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.keepdims)},
					{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tc.noopEmpty)},
				}
				wire := makeONNX12Model(
					20,
					graphInputs,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
					inits,
					[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: nodeInputs, Output: []string{"y"}, Attribute: attrs}},
				)
				model := loadedModel(t, modelBytes(t, wire), Options{})
				session := modelSession(t, model)
				outputs, err := session.Run(context.Background(), runInputs, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				assertFloats(t, outputs[0].Tensor, tc.wantShape, tc.wantVals)
			})
		}
	})

	t.Run("empty_dims_and_fp64_stability", func(t *testing.T) {
		// Empty reduced dim -> NaN.
		wire := makeONNX12Model(
			13,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 0}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 1}, true)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:   proto.String("rm"),
				OpType: proto.String("ReduceMean"),
				Input:  []string{"x"},
				Output: []string{"y"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}},
				},
			}},
		)
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 0}, nil),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		got, err := outputs[0].Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}

		assertFloatSliceExact(t, got, []float32{float32(math.NaN()), float32(math.NaN())}, 0)

		// Empty non-reduced dim -> empty output.
		emptyWire := makeONNX12Model(
			13,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{0, 3}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{0, 1}, true)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:   proto.String("rm"),
				OpType: proto.String("ReduceMean"),
				Input:  []string{"x"},
				Output: []string{"y"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}},
				},
			}},
		)
		emptyModel := loadedModel(t, modelBytes(t, emptyWire), Options{})
		emptySession := modelSession(t, emptyModel)
		emptyOut, err := emptySession.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{0, 3}, nil),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		if emptyOut[0].Tensor.Len() != 0 || !slices.Equal(emptyOut[0].Tensor.Shape(), []int64{0, 1}) {
			t.Fatalf("empty output shape = %v, want [0 1]", emptyOut[0].Tensor.Shape())
		}

		// FP64 accumulation stability: 1e7 + 1.0 repeated 1000 times would lose the 1.0 in FP32.
		n := 1000
		stableInput := make([]float32, n)
		stableInput[0] = 1e7
		for i := 1; i < n; i++ {
			stableInput[i] = 1
		}

		stableWire := makeONNX12Model(
			17,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{int64(n)}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{1}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"y"}}},
		)
		stableModel := loadedModel(t, modelBytes(t, stableWire), Options{})
		stableSession := modelSession(t, stableModel)
		stableOut, err := stableSession.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{int64(n)}, stableInput),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		gotStable, err := stableOut[0].Tensor.Float32Values()
		if err != nil {
			t.Fatal(err)
		}

		wantStable := float32((1e7 + 999.0) / 1000.0)
		assertFloatSliceExact(t, gotStable, []float32{wantStable}, 0)
	})

	t.Run("validation_errors", func(t *testing.T) {
		badCases := []struct {
			name  string
			opset int64
			attrs []*onnxpb.AttributeProto
			want  error
		}{
			{
				name:  "duplicate_axes_opset13",
				opset: 13,
				attrs: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, -1}}},
				want:  ErrInvalidModel,
			},
			{
				name:  "out_of_range_axis_opset13",
				opset: 13,
				attrs: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2}}},
				want:  ErrInvalidModel,
			},
			{
				name:  "invalid_keepdims_opset17",
				opset: 17,
				attrs: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
				want:  ErrInvalidModel,
			},
			{
				name:  "axes_attr_rejected_opset20",
				opset: 20,
				attrs: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}}},
				want:  ErrUnsupported,
			},
			{
				name:  "noop_attr_rejected_opset17",
				opset: 17,
				attrs: []*onnxpb.AttributeProto{{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}},
				want:  ErrUnsupported,
			},
			{
				name:  "invalid_noop_opset20",
				opset: 20,
				attrs: []*onnxpb.AttributeProto{{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(-1)}},
				want:  ErrInvalidModel,
			},
		}

		for _, tc := range badCases {
			t.Run(tc.name, func(t *testing.T) {
				wire := makeONNX12Model(
					tc.opset,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 3}, true)},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String("ReduceMean"), Input: []string{"x"}, Output: []string{"y"}, Attribute: tc.attrs}},
				)
				if _, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); !errors.Is(err, tc.want) {
					t.Fatalf("%s: got %v, want %v", tc.name, err, tc.want)
				}
			})
		}
	})
}

func TestInt64ElementwiseArithmetic(t *testing.T) {
	for _, op := range []string{"Add", "Sub", "Mul", "Div"} {
		t.Run(op+"_broadcast_and_scalar", func(t *testing.T) {
			tests := []struct {
				name      string
				a         *Tensor
				b         *Tensor
				wantShape []int64
				wantVals  []int64
			}{
				{
					name:      "same_shape",
					a:         intTensor(t, []int64{4}, []int64{-7, 7, -7, 16777217}),
					b:         intTensor(t, []int64{4}, []int64{2, -2, -2, 3}),
					wantShape: []int64{4},
					wantVals: map[string][]int64{
						"Add": {-5, 5, -9, 16777220},
						"Sub": {-9, 9, -5, 16777214},
						"Mul": {-14, -14, 14, 50331651},
						"Div": {-3, -3, 3, 5592405},
					}[op],
				},
				{
					name:      "broadcast_2d_and_scalar",
					a:         intTensor(t, []int64{2, 2}, []int64{10, -20, 30, -40}),
					b:         intTensor(t, nil, []int64{3}),
					wantShape: []int64{2, 2},
					wantVals: map[string][]int64{
						"Add": {13, -17, 33, -37},
						"Sub": {7, -23, 27, -43},
						"Mul": {30, -60, 90, -120},
						"Div": {3, -6, 10, -13},
					}[op],
				},
				{
					name:      "multidirectional_broadcast",
					a:         intTensor(t, []int64{2, 1}, []int64{8, -9}),
					b:         intTensor(t, []int64{1, 2}, []int64{2, -3}),
					wantShape: []int64{2, 2},
					wantVals: map[string][]int64{
						"Add": {10, 5, -7, -12},
						"Sub": {6, 11, -11, -6},
						"Mul": {16, -24, -18, 27},
						"Div": {4, -2, -4, 3},
					}[op],
				},
				{
					name:      "empty_tensor",
					a:         intTensor(t, []int64{0, 2}, nil),
					b:         intTensor(t, []int64{1, 2}, []int64{1, 2}),
					wantShape: []int64{0, 2},
					wantVals:  []int64{},
				},
			}

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					wire := makeONNX12Model(
						14,
						[]*onnxpb.ValueInfoProto{
							makeONNX12ValueInfo("a", 7, nil, false),
							makeONNX12ValueInfo("b", 7, nil, false),
						},
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, nil, false)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("op"), OpType: proto.String(op), Input: []string{"a", "b"}, Output: []string{"y"}}},
					)
					setDynamicRank(wire.Graph.Input[0], len(tt.a.Shape()))
					setDynamicRank(wire.Graph.Input[1], len(tt.b.Shape()))

					sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
					out, err := sess.Run(context.Background(), map[string]*Tensor{"a": tt.a, "b": tt.b}, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					assertInt64s(t, out[0].Tensor, tt.wantShape, tt.wantVals)
				})
			}
		})
	}

	t.Run("div_runtime_errors", func(t *testing.T) {
		wire := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 7, []int64{2}, true),
				makeONNX12ValueInfo("b", 7, []int64{2}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"a", "b"}, Output: []string{"y"}}},
		)
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))

		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"a": intTensor(t, []int64{2}, []int64{5, 6}),
			"b": intTensor(t, []int64{2}, []int64{1, 0}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("int64 div by zero = %v, want ErrInvalidModel", err)
		}

		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"a": intTensor(t, []int64{2}, []int64{math.MinInt64, 1}),
			"b": intTensor(t, []int64{2}, []int64{-1, 1}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("int64 div MinInt64/-1 overflow = %v, want ErrInvalidModel", err)
		}
	})
}

func TestUnaryMathOps(t *testing.T) {
	nan32 := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	negZero := float32(math.Copysign(0, -1))

	t.Run("float32_unary", func(t *testing.T) {
		type testcase struct {
			name  string
			op    string
			opset int64
			attrs []*onnxpb.AttributeProto
			input []float32
			shape []int64
			want  []float32
			tol   float64
		}

		tests := []testcase{
			{
				name:  "neg_opset11",
				op:    "Neg",
				opset: 11,
				input: []float32{2.5, -3.0, 0, negZero, posInf, negInf, nan32},
				shape: []int64{7},
				want:  []float32{-2.5, 3.0, negZero, 0, negInf, posInf, nan32},
				tol:   0,
			},
			{
				name:  "reciprocal_opset21",
				op:    "Reciprocal",
				opset: 21,
				input: []float32{2.0, -4.0, 0, negZero, posInf, negInf, nan32},
				shape: []int64{7},
				want:  []float32{0.5, -0.25, posInf, negInf, 0, negZero, nan32},
				tol:   0,
			},
			{
				name:  "abs_opset13",
				op:    "Abs",
				opset: 13,
				input: []float32{-2.5, 3.5, negZero, negInf, nan32},
				shape: []int64{5},
				want:  []float32{2.5, 3.5, 0, posInf, nan32},
				tol:   0,
			},
			{
				name:  "exp_opset11",
				op:    "Exp",
				opset: 11,
				input: []float32{0, 1, -1, negInf, posInf, nan32},
				shape: []int64{6},
				want:  []float32{1, float32(math.E), float32(math.Exp(-1)), 0, posInf, nan32},
				tol:   1e-6,
			},
			{
				name:  "log_opset21",
				op:    "Log",
				opset: 21,
				input: []float32{1, float32(math.E), 0, -1, posInf, nan32},
				shape: []int64{6},
				want:  []float32{0, 1, negInf, nan32, posInf, nan32},
				tol:   1e-6,
			},
			{
				name:  "floor_opset13",
				op:    "Floor",
				opset: 13,
				input: []float32{1.9, -1.1, 2.0, negZero, posInf, negInf, nan32},
				shape: []int64{7},
				want:  []float32{1, -2, 2, negZero, posInf, negInf, nan32},
				tol:   0,
			},
			{
				name:  "sin_opset11",
				op:    "Sin",
				opset: 11,
				input: []float32{0, float32(math.Pi / 2), negInf, posInf, nan32},
				shape: []int64{5},
				want:  []float32{0, 1, nan32, nan32, nan32},
				tol:   1e-6,
			},
			{
				name:  "cos_opset21",
				op:    "Cos",
				opset: 21,
				input: []float32{0, float32(math.Pi), negInf, posInf, nan32},
				shape: []int64{5},
				want:  []float32{1, -1, nan32, nan32, nan32},
				tol:   1e-6,
			},
			{
				name:  "hardsigmoid_defaults",
				op:    "HardSigmoid",
				opset: 11,
				input: []float32{-3.0, -2.5, 0, 2.5, 3.0, negInf, posInf, nan32},
				shape: []int64{8},
				want:  []float32{0, 0, 0.5, 1, 1, 0, 1, nan32},
				tol:   1e-6,
			},
			{
				name:  "hardsigmoid_custom_alpha_beta",
				op:    "HardSigmoid",
				opset: 21,
				attrs: []*onnxpb.AttributeProto{
					{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.5)},
					{Name: proto.String("beta"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.25)},
				},
				input: []float32{-1.0, 0.0, 1.0, 2.0},
				shape: []int64{2, 2},
				want:  []float32{0, 0.25, 0.75, 1},
				tol:   1e-6,
			},
			{
				name:  "hardswish_opset14",
				op:    "HardSwish",
				opset: 14,
				input: []float32{-4.0, -3.0, 0.0, 3.0, 4.0, posInf, negInf, nan32},
				shape: []int64{8},
				want:  []float32{0, 0, 0, 3.0, 4.0, posInf, nan32, nan32},
				tol:   1e-6,
			},
			{
				name:  "hardswish_scalar_opset21",
				op:    "HardSwish",
				opset: 21,
				input: []float32{1.5},
				shape: []int64{},
				want:  []float32{1.5 * (1.5/6.0 + 0.5)},
				tol:   1e-6,
			},
			{
				name:  "empty_exp",
				op:    "Exp",
				opset: 21,
				input: nil,
				shape: []int64{2, 0, 3},
				want:  []float32{},
				tol:   0,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := makeONNX12Model(
					tt.opset,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, tt.shape, true)},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, tt.shape, true)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("u"), OpType: proto.String(tt.op), Input: []string{"x"}, Output: []string{"y"}, Attribute: tt.attrs}},
				)
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{"x": floatTensor(t, tt.shape, tt.input)}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				if !slices.Equal(out[0].Tensor.Shape(), tt.shape) {
					t.Fatalf("shape = %v, want %v", out[0].Tensor.Shape(), tt.shape)
				}

				vals, err := out[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				assertFloatSliceExact(t, vals, tt.want, tt.tol)
			})
		}
	})

	t.Run("int64_neg_abs", func(t *testing.T) {
		for _, tc := range []struct {
			op    string
			opset int64
			in    []int64
			shape []int64
			want  []int64
		}{
			{"Neg", 11, []int64{-5, 0, 7, math.MaxInt64}, []int64{2, 2}, []int64{5, 0, -7, -math.MaxInt64}},
			{"Neg", 21, []int64{}, []int64{0, 3}, []int64{}},
			{"Abs", 13, []int64{-5, 0, 7, -math.MaxInt64}, []int64{4}, []int64{5, 0, 7, math.MaxInt64}},
			{"Abs", 21, []int64{-9}, []int64{}, []int64{9}},
		} {
			t.Run(fmt.Sprintf("%s_%d", tc.op, tc.opset), func(t *testing.T) {
				wire := makeONNX12Model(
					tc.opset,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 7, tc.shape, true)},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, tc.shape, true)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("u"), OpType: proto.String(tc.op), Input: []string{"x"}, Output: []string{"y"}}},
				)
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{"x": intTensor(t, tc.shape, tc.in)}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				assertInt64s(t, out[0].Tensor, tc.shape, tc.want)
			})
		}
	})

	t.Run("hardswish_opset13_rejected", func(t *testing.T) {
		wire := makeONNX12Model(
			13,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("hs"), OpType: proto.String("HardSwish"), Input: []string{"x"}, Output: []string{"y"}}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
			t.Fatalf("HardSwish opset 13 = %v, %v; want ErrUnsupported", model, err)
		}
	})
}

func TestVariadicMinMaxOps(t *testing.T) {
	nan32 := float32(math.NaN())
	for _, op := range []string{"Min", "Max"} {
		t.Run(op+"_float32", func(t *testing.T) {
			tests := []struct {
				name      string
				opset     int64
				inputs    []*Tensor
				wantShape []int64
				wantVals  []float32
			}{
				{
					name:      "single_input",
					opset:     11,
					inputs:    []*Tensor{floatTensor(t, []int64{3}, []float32{3, -1, 2})},
					wantShape: []int64{3},
					wantVals:  []float32{3, -1, 2},
				},
				{
					name:  "three_inputs_broadcast_nan",
					opset: 21,
					inputs: []*Tensor{
						floatTensor(t, []int64{2, 1}, []float32{1, 10}),
						floatTensor(t, []int64{1, 3}, []float32{5, 0, nan32}),
						floatTensor(t, nil, []float32{3}),
					},
					wantShape: []int64{2, 3},
					wantVals: func() []float32 {
						if op == "Min" {
							return []float32{1, 0, nan32, 3, 0, nan32}
						}
						return []float32{5, 3, nan32, 10, 10, nan32}
					}(),
				},
				{
					name:  "empty_broadcast",
					opset: 12,
					inputs: []*Tensor{
						floatTensor(t, []int64{2, 0}, nil),
						floatTensor(t, []int64{1, 1}, []float32{1}),
					},
					wantShape: []int64{2, 0},
					wantVals:  []float32{},
				},
			}

			for _, tt := range tests {
				t.Run(tt.name, func(t *testing.T) {
					inInfos := make([]*onnxpb.ValueInfoProto, len(tt.inputs))
					inNames := make([]string, len(tt.inputs))
					feed := make(map[string]*Tensor, len(tt.inputs))
					for i, tens := range tt.inputs {
						name := fmt.Sprintf("x%d", i)
						inNames[i] = name
						inInfos[i] = makeONNX12ValueInfo(name, 1, nil, false)
						setDynamicRank(inInfos[i], tens.Rank())
						feed[name] = tens
					}

					wire := makeONNX12Model(
						tt.opset,
						inInfos,
						[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
						nil,
						[]*onnxpb.NodeProto{{Name: proto.String("mm"), OpType: proto.String(op), Input: inNames, Output: []string{"y"}}},
					)
					setDynamicRank(wire.Graph.Output[0], len(tt.wantShape))
					sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
					out, err := sess.Run(context.Background(), feed, RunOptions{})
					if err != nil {
						t.Fatal(err)
					}

					if !slices.Equal(out[0].Tensor.Shape(), tt.wantShape) {
						t.Fatalf("shape = %v, want %v", out[0].Tensor.Shape(), tt.wantShape)
					}

					got, err := out[0].Tensor.Float32Values()
					if err != nil {
						t.Fatal(err)
					}

					assertFloatSliceExact(t, got, tt.wantVals, 0)
				})
			}
		})

		t.Run(op+"_int64", func(t *testing.T) {
			wire := makeONNX12Model(
				21,
				[]*onnxpb.ValueInfoProto{
					makeONNX12ValueInfo("a", 7, []int64{2, 1}, true),
					makeONNX12ValueInfo("b", 7, []int64{1, 2}, true),
					makeONNX12ValueInfo("c", 7, []int64{}, true),
				},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{2, 2}, true)},
				nil,
				[]*onnxpb.NodeProto{{Name: proto.String("mm"), OpType: proto.String(op), Input: []string{"a", "b", "c"}, Output: []string{"y"}}},
			)
			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			out, err := sess.Run(context.Background(), map[string]*Tensor{
				"a": intTensor(t, []int64{2, 1}, []int64{-5, 10}),
				"b": intTensor(t, []int64{1, 2}, []int64{0, 3}),
				"c": intTensor(t, nil, []int64{2}),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			want := []int64{-5, -5, 0, 2}
			if op == "Max" {
				want = []int64{2, 3, 10, 10}
			}

			assertInt64s(t, out[0].Tensor, []int64{2, 2}, want)
		})
	}
}

func TestRangeOp(t *testing.T) {
	t.Run("int64", func(t *testing.T) {
		tests := []struct {
			name               string
			opset              int64
			start, limit, step int64
			want               []int64
		}{
			{"positive_step1", 11, 0, 5, 1, []int64{0, 1, 2, 3, 4}},
			{"positive_step2", 21, 1, 6, 2, []int64{1, 3, 5}},
			{"negative_step", 17, 5, 0, -2, []int64{5, 3, 1}},
			{"empty_equal", 13, 3, 3, 1, []int64{}},
			{"empty_wrong_dir", 21, 0, 5, -1, []int64{}},
			{"large_int64_precision", 21, 1 << 60, (1 << 60) + 3, 1, []int64{1 << 60, (1 << 60) + 1, (1 << 60) + 2}},
			{"extreme_min_max_int64", 21, math.MinInt64, math.MaxInt64, math.MaxInt64, []int64{math.MinInt64, -1, math.MaxInt64 - 1}},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := makeONNX12Model(
					tt.opset,
					[]*onnxpb.ValueInfoProto{
						makeONNX12ValueInfo("s", 7, []int64{}, true),
						makeONNX12ValueInfo("l", 7, []int64{}, true),
						makeONNX12ValueInfo("d", 7, []int64{}, true),
					},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, nil, false)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("rng"), OpType: proto.String("Range"), Input: []string{"s", "l", "d"}, Output: []string{"y"}}},
				)
				setDynamicRank(wire.Graph.Output[0], 1)
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{
					"s": intTensor(t, nil, []int64{tt.start}),
					"l": intTensor(t, nil, []int64{tt.limit}),
					"d": intTensor(t, nil, []int64{tt.step}),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				assertInt64s(t, out[0].Tensor, []int64{int64(len(tt.want))}, tt.want)
			})
		}
	})

	t.Run("float32", func(t *testing.T) {
		tests := []struct {
			name               string
			start, limit, step float32
			want               []float32
		}{
			{"quarter_steps", 0, 1, 0.25, []float32{0, 0.25, 0.5, 0.75}},
			{"ceil_fraction", 1, 2, 0.3, []float32{1.0, 1.3, 1.6, 1.9}},
			{"negative_step", 2, -1, -1.5, []float32{2.0, 0.5}},
			{"empty", 5, 1, 1, []float32{}},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wire := makeONNX12Model(
					21,
					[]*onnxpb.ValueInfoProto{
						makeONNX12ValueInfo("s", 1, []int64{}, true),
						makeONNX12ValueInfo("l", 1, []int64{}, true),
						makeONNX12ValueInfo("d", 1, []int64{}, true),
					},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
					nil,
					[]*onnxpb.NodeProto{{Name: proto.String("rng"), OpType: proto.String("Range"), Input: []string{"s", "l", "d"}, Output: []string{"y"}}},
				)
				setDynamicRank(wire.Graph.Output[0], 1)
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{
					"s": floatTensor(t, nil, []float32{tt.start}),
					"l": floatTensor(t, nil, []float32{tt.limit}),
					"d": floatTensor(t, nil, []float32{tt.step}),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				if !slices.Equal(out[0].Tensor.Shape(), []int64{int64(len(tt.want))}) {
					t.Fatalf("shape = %v, want [%d]", out[0].Tensor.Shape(), len(tt.want))
				}

				vals, err := out[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				assertFloatSliceExact(t, vals, tt.want, 1e-6)
			})
		}
	})

	t.Run("errors", func(t *testing.T) {
		wireInt := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("s", 7, []int64{}, true),
				makeONNX12ValueInfo("l", 7, []int64{}, true),
				makeONNX12ValueInfo("d", 7, []int64{}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("rng"), OpType: proto.String("Range"), Input: []string{"s", "l", "d"}, Output: []string{"y"}}},
		)
		setDynamicRank(wireInt.Graph.Output[0], 1)
		sess := modelSession(t, loadedModel(t, modelBytes(t, wireInt), Options{}))
		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"s": intTensor(t, nil, []int64{0}),
			"l": intTensor(t, nil, []int64{5}),
			"d": intTensor(t, nil, []int64{0}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Range zero delta = %v, want ErrInvalidModel", err)
		}

		wireNonScalar := makeONNX12Model(
			14,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("s", 7, []int64{1}, true),
				makeONNX12ValueInfo("l", 7, []int64{}, true),
				makeONNX12ValueInfo("d", 7, []int64{}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, nil, false)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("rng"), OpType: proto.String("Range"), Input: []string{"s", "l", "d"}, Output: []string{"y"}}},
		)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wireNonScalar), Options{}); model != nil || !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("Range non-scalar = %v, %v; want ErrInvalidModel", model, err)
		}
	})
}

func TestReduceSumMaxMinOps(t *testing.T) {
	nan32 := float32(math.NaN())
	int64Init := func(name string, shape, values []int64) *onnxpb.TensorProto {
		return &onnxpb.TensorProto{
			Name:      proto.String(name),
			DataType:  proto.Int32(7),
			Dims:      shape,
			Int64Data: values,
		}
	}

	t.Run("reduce_sum_opset11_vs_13_21", func(t *testing.T) {
		// Opset 11 (axes attr)
		wire11 := makeONNX12Model(
			11,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 3}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{1, 3}, true)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:   proto.String("rs"),
				OpType: proto.String("ReduceSum"),
				Input:  []string{"x"},
				Output: []string{"y"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-2}},
					{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
				},
			}},
		)
		sess11 := modelSession(t, loadedModel(t, modelBytes(t, wire11), Options{}))
		out11, err := sess11.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, out11[0].Tensor, []int64{1, 3}, []float32{5, 7, 9})

		// Opset 13 & 21 (axes input, int64, noop_with_empty_axes=1, empty reduction=0)
		for _, opset := range []int64{13, 21} {
			// axes input with keepdims=0
			wire := makeONNX12Model(
				opset,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 7, []int64{2, 3}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{2}, true)},
				[]*onnxpb.TensorProto{int64Init("axes", []int64{1}, []int64{1})},
				[]*onnxpb.NodeProto{{
					Name:   proto.String("rs"),
					OpType: proto.String("ReduceSum"),
					Input:  []string{"x", "axes"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)},
					},
				}},
			)
			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			out, runErr := sess.Run(context.Background(), map[string]*Tensor{
				"x": intTensor(t, []int64{2, 3}, []int64{10, 20, 30, -5, 5, 100}),
			}, RunOptions{})
			if runErr != nil {
				t.Fatal(runErr)
			}

			assertInt64s(t, out[0].Tensor, []int64{2}, []int64{60, 100})
		}

		// noop_with_empty_axes=1 with empty omitted axes
		wireNoop := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 2}, true)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:   proto.String("rs"),
				OpType: proto.String("ReduceSum"),
				Input:  []string{"x"},
				Output: []string{"y"},
				Attribute: []*onnxpb.AttributeProto{
					{Name: proto.String("noop_with_empty_axes"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)},
				},
			}},
		)
		sessNoop := modelSession(t, loadedModel(t, modelBytes(t, wireNoop), Options{}))
		outNoop, err := sessNoop.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, outNoop[0].Tensor, []int64{2, 2}, []float32{1, 2, 3, 4})

		// Empty reduction yields 0
		wireEmpty := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 0}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 1}, true)},
			[]*onnxpb.TensorProto{int64Init("axes", []int64{1}, []int64{1})},
			[]*onnxpb.NodeProto{{
				Name:   proto.String("rs"),
				OpType: proto.String("ReduceSum"),
				Input:  []string{"x", "axes"},
				Output: []string{"y"},
			}},
		)
		sessEmpty := modelSession(t, loadedModel(t, modelBytes(t, wireEmpty), Options{}))
		outEmpty, err := sessEmpty.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 0}, nil),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, outEmpty[0].Tensor, []int64{2, 1}, []float32{0, 0})

		// Opset 13 rejects axes attribute
		wireRejectAttr := makeONNX12Model(
			13,
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2}, true)},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 1}, true)},
			nil,
			[]*onnxpb.NodeProto{{
				Name:      proto.String("rs"),
				OpType:    proto.String("ReduceSum"),
				Input:     []string{"x"},
				Output:    []string{"y"},
				Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}}},
			}},
		)
		if model, loadErr := LoadBytes(context.Background(), modelBytes(t, wireRejectAttr), Options{}); model != nil || !errors.Is(loadErr, ErrUnsupported) {
			t.Fatalf("ReduceSum opset 13 axes attr = %v, %v; want ErrUnsupported", model, loadErr)
		}
	})

	t.Run("reduce_max_min_opsets_11_17_18_21", func(t *testing.T) {
		for _, op := range []string{"ReduceMax", "ReduceMin"} {
			// Opset 17 (attr form) vs 18 & 21 (input form), float32 & int64, NaN, empty reduction
			for _, opset := range []int64{11, 17, 18, 21} {
				var inits []*onnxpb.TensorProto
				attrs := []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}}
				inNames := []string{"x"}
				if opset >= 18 {
					inNames = append(inNames, "axes")
					inits = append(inits, int64Init("axes", []int64{1}, []int64{-2}))
				} else {
					attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{-2}})
				}

				wire := makeONNX12Model(
					opset,
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 3}, true)},
					[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{3}, true)},
					inits,
					[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String(op), Input: inNames, Output: []string{"y"}, Attribute: attrs}},
				)
				sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
				out, err := sess.Run(context.Background(), map[string]*Tensor{
					"x": floatTensor(t, []int64{2, 3}, []float32{1, nan32, 5, -2, 3, 4}),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				vals, err := out[0].Tensor.Float32Values()
				if err != nil {
					t.Fatal(err)
				}

				want := []float32{1, nan32, 5}
				if op == "ReduceMin" {
					want = []float32{-2, nan32, 4}
				}

				assertFloatSliceExact(t, vals, want, 0)
			}

			// Int64 all-axes + empty reduction
			wireInt := makeONNX12Model(
				21,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 7, []int64{2, 2}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 7, []int64{}, true)},
				nil,
				[]*onnxpb.NodeProto{{
					Name:      proto.String("rm"),
					OpType:    proto.String(op),
					Input:     []string{"x"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("keepdims"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(0)}},
				}},
			)
			sessInt := modelSession(t, loadedModel(t, modelBytes(t, wireInt), Options{}))
			outInt, err := sessInt.Run(context.Background(), map[string]*Tensor{
				"x": intTensor(t, []int64{2, 2}, []int64{10, -50, 30, 5}),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			wantInt := int64(30)
			if op == "ReduceMin" {
				wantInt = -50
			}

			assertInt64s(t, outInt[0].Tensor, []int64{}, []int64{wantInt})

			// Empty float32 reduction -> -Inf (ReduceMax) or +Inf (ReduceMin)
			wireEmpty := makeONNX12Model(
				21,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 0}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 1}, true)},
				[]*onnxpb.TensorProto{int64Init("axes", []int64{1}, []int64{1})},
				[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String(op), Input: []string{"x", "axes"}, Output: []string{"y"}}},
			)
			sessEmpty := modelSession(t, loadedModel(t, modelBytes(t, wireEmpty), Options{}))
			outEmpty, err := sessEmpty.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, []int64{2, 0}, nil),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			gotEmpty, err := outEmpty[0].Tensor.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			wantInf := float32(math.Inf(-1))
			if op == "ReduceMin" {
				wantInf = float32(math.Inf(1))
			}

			assertFloatSliceExact(t, gotEmpty, []float32{wantInf, wantInf}, 0)

			// Opset 17 rejects axes input; opset 18 rejects axes attribute
			wire17In := makeONNX12Model(
				17,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 1}, true)},
				[]*onnxpb.TensorProto{int64Init("axes", []int64{1}, []int64{1})},
				[]*onnxpb.NodeProto{{Name: proto.String("rm"), OpType: proto.String(op), Input: []string{"x", "axes"}, Output: []string{"y"}}},
			)
			if model, loadErr := LoadBytes(context.Background(), modelBytes(t, wire17In), Options{}); model != nil || !errors.Is(loadErr, ErrUnsupported) {
				t.Fatalf("%s opset 17 axes input = %v, %v; want ErrUnsupported", op, model, loadErr)
			}

			wire18Attr := makeONNX12Model(
				18,
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("x", 1, []int64{2, 2}, true)},
				[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, []int64{2, 1}, true)},
				nil,
				[]*onnxpb.NodeProto{{
					Name:      proto.String("rm"),
					OpType:    proto.String(op),
					Input:     []string{"x"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1}}},
				}},
			)
			if model, loadErr := LoadBytes(context.Background(), modelBytes(t, wire18Attr), Options{}); model != nil || !errors.Is(loadErr, ErrUnsupported) {
				t.Fatalf("%s opset 18 axes attr = %v, %v; want ErrUnsupported", op, model, loadErr)
			}
		}
	})
}

func TestInt32ArithmeticAndMinMax(t *testing.T) {
	t.Run("binary_unary_minmax", func(t *testing.T) {
		wire := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("b", 6, []int64{1, 2}, true),
			},
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("add_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("sub_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("mul_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("div_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("neg_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("abs_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("min_y", 6, []int64{2, 2}, true),
				makeONNX12ValueInfo("max_y", 6, []int64{2, 2}, true),
			},
			nil,
			[]*onnxpb.NodeProto{
				{Name: proto.String("add"), OpType: proto.String("Add"), Input: []string{"a", "b"}, Output: []string{"add_y"}},
				{Name: proto.String("sub"), OpType: proto.String("Sub"), Input: []string{"a", "b"}, Output: []string{"sub_y"}},
				{Name: proto.String("mul"), OpType: proto.String("Mul"), Input: []string{"a", "b"}, Output: []string{"mul_y"}},
				{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"a", "b"}, Output: []string{"div_y"}},
				{Name: proto.String("neg"), OpType: proto.String("Neg"), Input: []string{"a"}, Output: []string{"neg_y"}},
				{Name: proto.String("abs"), OpType: proto.String("Abs"), Input: []string{"a"}, Output: []string{"abs_y"}},
				{Name: proto.String("mn"), OpType: proto.String("Min"), Input: []string{"a", "b"}, Output: []string{"min_y"}},
				{Name: proto.String("mx"), OpType: proto.String("Max"), Input: []string{"a", "b"}, Output: []string{"max_y"}},
			},
		)
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		out, err := sess.Run(context.Background(), map[string]*Tensor{
			"a": int32TensorFixture(t, []int64{2, 2}, []int32{-7, 8, -3, 12}),
			"b": int32TensorFixture(t, []int64{1, 2}, []int32{2, -3}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertInt32s(t, out[0].Tensor, []int64{2, 2}, []int32{-5, 5, -1, 9})
		assertInt32s(t, out[1].Tensor, []int64{2, 2}, []int32{-9, 11, -5, 15})
		assertInt32s(t, out[2].Tensor, []int64{2, 2}, []int32{-14, -24, -6, -36})
		assertInt32s(t, out[3].Tensor, []int64{2, 2}, []int32{-3, -2, -1, -4})
		assertInt32s(t, out[4].Tensor, []int64{2, 2}, []int32{7, -8, 3, -12})
		assertInt32s(t, out[5].Tensor, []int64{2, 2}, []int32{7, 8, 3, 12})
		assertInt32s(t, out[6].Tensor, []int64{2, 2}, []int32{-7, -3, -3, -3})
		assertInt32s(t, out[7].Tensor, []int64{2, 2}, []int32{2, 8, 2, 12})
	})

	t.Run("div_by_zero_and_minint32_overflow", func(t *testing.T) {
		wire := makeONNX12Model(
			21,
			[]*onnxpb.ValueInfoProto{
				makeONNX12ValueInfo("a", 6, []int64{1}, true),
				makeONNX12ValueInfo("b", 6, []int64{1}, true),
			},
			[]*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 6, []int64{1}, true)},
			nil,
			[]*onnxpb.NodeProto{{Name: proto.String("div"), OpType: proto.String("Div"), Input: []string{"a", "b"}, Output: []string{"y"}}},
		)
		sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"a": int32TensorFixture(t, []int64{1}, []int32{5}),
			"b": int32TensorFixture(t, []int64{1}, []int32{0}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("int32 div by zero = %v, want ErrInvalidModel", err)
		}

		if _, err := sess.Run(context.Background(), map[string]*Tensor{
			"a": int32TensorFixture(t, []int64{1}, []int32{math.MinInt32}),
			"b": int32TensorFixture(t, []int64{1}, []int32{-1}),
		}, RunOptions{}); !errors.Is(err, ErrInvalidModel) {
			t.Fatalf("int32 MinInt32 / -1 = %v, want ErrInvalidModel", err)
		}
	})
}
