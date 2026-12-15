package onnx

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestCNNCallExactLiveBounds(t *testing.T) {
	for _, fixture := range readM3Cases(t) {
		if strings.HasPrefix(fixture.Name, "cnn_") {
			continue
		}

		t.Run(fixture.Name, func(t *testing.T) {
			data, err := fixture.Model.read()
			if err != nil {
				t.Fatal(err)
			}

			inputs, inputErr := fixture.readInputs()
			if inputErr != nil {
				t.Fatal(inputErr)
			}

			session := modelSession(t, loadedModel(t, data, Options{}))
			step := session.plan.steps[0]
			arguments := make([]*tensor.Tensor, len(step.Inputs))
			var inputBytes int64
			for slot, index := range step.Inputs {
				arguments[slot] = inputs[session.plan.values[index].Name].value
				inputBytes += arguments[slot].ByteSize()
			}
			call, callErr := newCNNCall(step, arguments, session.plan.limits)
			if callErr != nil {
				t.Fatal(callErr)
			}

			original := session.plan.limits
			session.plan.limits.MaxWorkspaceBytes = 0
			session.plan.limits.MaxLiveBytes = inputBytes + 2*call.bytes
			outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
			if runErr != nil {
				t.Fatalf("exact destination/output bounds with zero scratch: %v", runErr)
			}

			if err = fixture.compareOutputs(outputs); err != nil {
				t.Fatal(err)
			}

			if call.bytes > 0 {
				session.plan.limits.MaxLiveBytes = inputBytes + call.bytes - 1
				failed, limitErr := session.Run(context.Background(), inputs, RunOptions{})
				var diagnostic *Error
				if failed != nil || !errors.Is(limitErr, ErrLimit) || !errors.As(limitErr, &diagnostic) || diagnostic.NodeIndex != 0 {
					t.Fatalf("destination rejected before allocation: %v, %v", failed, limitErr)
				}

				session.plan.limits.MaxLiveBytes = inputBytes + 2*call.bytes - 1
				if failed, limitErr = session.Run(context.Background(), inputs, RunOptions{}); failed != nil || !errors.Is(limitErr, ErrLimit) {
					t.Fatalf("publication copy rejected: %v, %v", failed, limitErr)
				}
			}

			session.plan.limits = original
			if _, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
				t.Fatalf("budget failure recovery: %v", err)
			}

			if err = fixture.compareOutputs(outputs); err != nil {
				t.Fatalf("later failures changed retained output: %v", err)
			}
		})
	}
}

func TestConv1DCPUAndReference(t *testing.T) {
	conv1DRef := func(x, w, b []float32, n, cIn, lIn, cOut, k, stride, padLeft, padRight, dil, group int64) ([]float32, []int64) {
		effK := (k-1)*dil + 1
		lOut := (lIn+padLeft+padRight-effK)/stride + 1
		out := make([]float32, int(n*cOut*lOut))
		inPerGroup := cIn / group
		outPerGroup := cOut / group

		for batch := int64(0); batch < n; batch++ {
			for g := int64(0); g < group; g++ {
				for oc := int64(0); oc < outPerGroup; oc++ {
					outC := g*outPerGroup + oc
					for ol := int64(0); ol < lOut; ol++ {
						var acc float32
						if len(b) > 0 {
							acc = b[outC]
						}

						for ic := int64(0); ic < inPerGroup; ic++ {
							inC := g*inPerGroup + ic
							for kl := int64(0); kl < k; kl++ {
								il := ol*stride + kl*dil - padLeft
								if il < 0 || il >= lIn {
									continue
								}

								xVal := x[(batch*cIn+inC)*lIn+il]
								wVal := w[(outC*inPerGroup+ic)*k+kl]
								acc += xVal * wVal
							}
						}

						out[(batch*cOut+outC)*lOut+ol] = acc
					}
				}
			}
		}

		return out, []int64{n, cOut, lOut}
	}

	type testcase struct {
		name     string
		xShape   []int64
		wShape   []int64
		withBias bool
		stride   int64
		padL     int64
		padR     int64
		autoPad  string
		dilation int64
		group    int64
	}

	tests := []testcase{
		{name: "stride1_pad1", xShape: []int64{1, 4, 8}, wShape: []int64{6, 4, 3}, withBias: true, stride: 1, padL: 1, padR: 1, dilation: 1, group: 1},
		{name: "stride2_pad1_group2", xShape: []int64{2, 4, 9}, wShape: []int64{6, 2, 3}, withBias: true, stride: 2, padL: 1, padR: 1, dilation: 1, group: 2},
		{name: "dilation2_nobias", xShape: []int64{1, 2, 10}, wShape: []int64{3, 2, 3}, withBias: false, stride: 1, padL: 2, padR: 2, dilation: 2, group: 1},
		{name: "same_upper_stride2", xShape: []int64{1, 2, 7}, wShape: []int64{4, 2, 3}, withBias: true, stride: 2, autoPad: "SAME_UPPER", dilation: 1, group: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			xVals := deterministicFloats(int(tt.xShape[0]*tt.xShape[1]*tt.xShape[2]), 11)
			wVals := deterministicFloats(int(tt.wShape[0]*tt.wShape[1]*tt.wShape[2]), 29)
			var bVals []float32
			inNames := []string{"x", "w"}
			inits := []*onnxpb.TensorProto{
				makeFloatInitializer("w", tt.wShape, wVals),
			}
			if tt.withBias {
				bVals = deterministicFloats(int(tt.wShape[0]), 47)
				inNames = append(inNames, "b")
				inits = append(inits, makeFloatInitializer("b", []int64{tt.wShape[0]}, bVals))
			}

			attrs := []*onnxpb.AttributeProto{
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{tt.stride}},
				{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{tt.dilation}},
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(tt.group)},
			}
			if tt.autoPad != "" {
				attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("auto_pad"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte(tt.autoPad)})
			} else {
				attrs = append(attrs, &onnxpb.AttributeProto{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{tt.padL, tt.padR}})
			}

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(7),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("conv1d_" + tt.name),
					Input:       []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, tt.xShape)},
					Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_FLOAT), nil, false)},
					Initializer: inits,
					Node: []*onnxpb.NodeProto{{
						Name:      proto.String("conv1d"),
						OpType:    proto.String("Conv"),
						Input:     inNames,
						Output:    []string{"y"},
						Attribute: attrs,
					}},
				},
			}

			session := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outputs, err := session.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, tt.xShape, xVals),
			}, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			padL, padR := tt.padL, tt.padR
			if tt.autoPad == "SAME_UPPER" {
				effK := (tt.wShape[2]-1)*tt.dilation + 1
				last := (tt.xShape[2] - 1) / tt.stride
				total := max(int64(0), last*tt.stride+effK-tt.xShape[2])
				padL = total / 2
				padR = total - padL
			}

			wantVals, wantShape := conv1DRef(xVals, wVals, bVals, tt.xShape[0], tt.xShape[1], tt.xShape[2], tt.wShape[0], tt.wShape[2], tt.stride, padL, padR, tt.dilation, tt.group)
			got := outputs[0].Tensor
			if !slices.Equal(got.Shape(), wantShape) {
				t.Fatalf("shape = %v, want %v", got.Shape(), wantShape)
			}

			gotVals, err := got.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			for i := range wantVals {
				if diff := math.Abs(float64(gotVals[i] - wantVals[i])); diff > 1e-5 {
					t.Fatalf("index %d: got %g, want %g (diff=%g)", i, gotVals[i], wantVals[i], diff)
				}
			}
		})
	}
}
