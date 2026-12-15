package onnx

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func readProfileCases(t *testing.T) (cases []conformanceCase) {
	t.Helper()
	data, err := os.ReadFile("testdata/profiles/provenance.json")
	if err != nil {
		t.Fatal(err)
	}

	var suite struct {
		FormatVersion      int                 `json:"format_version"`
		ONNXSourceRevision string              `json:"onnx_source_revision"`
		ReferenceVersions  map[string]string   `json:"reference_versions"`
		OriginalLicense    string              `json:"original_license"`
		SchemaAudit        conformanceArtifact `json:"schema_audit"`
		Cases              []conformanceCase   `json:"cases"`
	}
	if err = json.Unmarshal(data, &suite); err != nil {
		t.Fatal(err)
	}

	versions := map[string]string{"python": "3.9.6", "onnx": "1.16.2", "numpy": "1.26.4", "protobuf": "4.25.3", "onnxruntime": "1.19.2", "torch": "2.2.2"}
	if suite.FormatVersion != 1 || suite.ONNXSourceRevision != "3bf92c03a9f27eba3bda1e5b9e63ea20ec213557" || !maps.Equal(suite.ReferenceVersions, versions) || suite.OriginalLicense == "" || len(suite.Cases) != 67 {
		t.Fatal("profile provenance differs")
	}

	if _, err = suite.SchemaAudit.read(); err != nil {
		t.Fatal(err)
	}

	counts := make(map[int64]map[string]bool)
	names := make(map[string]bool)
	agreements, differences := 0, 0
	for _, fixture := range suite.Cases {
		if fixture.Name == "" || names[fixture.Name] {
			t.Fatal("empty or duplicate profile case name")
		}

		names[fixture.Name] = true
		var observation struct {
			Status string `json:"status"`
		}
		if err = json.Unmarshal(fixture.Observations["reference"], &observation); err != nil || observation.Status != "returned" {
			t.Fatal("profile must retain the executed evaluator output")
		}

		if fixture.Status == "agreement" && fixture.Reason == "" {
			agreements++
		} else if fixture.Status == "difference" && fixture.Name == "bn_stored_statistics_13" && fixture.Reason != "" {
			differences++
		} else {
			t.Fatal("profile reference classification differs")
		}

		if err = json.Unmarshal(fixture.Observations["onnxruntime"], &observation); err != nil || observation.Status != "returned" {
			t.Fatal("profile must retain the executed ORT output")
		}

		if fixture.IRVersion != 8 || len(fixture.Opsets) != 1 || fixture.Opsets[""] != 13 && fixture.Opsets[""] != 17 || fixture.Origin == "" || fixture.License == "" {
			t.Fatalf("profile fixture provenance differs: %+v", fixture)
		}

		if strings.HasPrefix(fixture.Name, "opset") {
			if counts[fixture.Opsets[""]] == nil {
				counts[fixture.Opsets[""]] = make(map[string]bool)
			}

			counts[fixture.Opsets[""]][fixture.Schemas[0].Operator] = true
		}
	}
	if len(counts[13]) != 25 || len(counts[17]) != 25 || agreements != 66 || differences != 1 {
		t.Fatal("each profile must exercise all 25 operators")
	}

	return suite.Cases
}

func TestVersionProfileFixtures(t *testing.T) {
	for _, fixture := range readProfileCases(t) {
		t.Run(fixture.Name, func(t *testing.T) {
			outputs, err := fixture.run()
			if err != nil {
				t.Fatal(err)
			}

			// run closes both owners; returned tensors remain caller-owned.
			if err = fixture.compareOutputs(outputs); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestVersionProfileExporterSessions(t *testing.T) {
	var fixtures []conformanceCase
	for _, fixture := range readProfileCases(t) {
		if strings.HasPrefix(fixture.Name, "pytorch_mlp_batch_") {
			fixtures = append(fixtures, fixture)
		}
	}
	if len(fixtures) != 2 || fixtures[0].Model != fixtures[1].Model {
		t.Fatal("expected two batches from the same unmodified export")
	}

	runConcurrentInference(t, fixtures)
	data, err := fixtures[0].Model.read()
	if err != nil {
		t.Fatal(err)
	}

	model := loadedModel(t, data, Options{})
	if model.Metadata().IRVersion != 8 || model.Metadata().Opset != 17 {
		t.Fatalf("actual imported version lost: %+v", model.Metadata())
	}

	session := modelSession(t, model)
	var retained []NamedTensor
	for index, fixture := range fixtures {
		inputs, inputErr := fixture.readInputs()
		if inputErr != nil {
			t.Fatal(inputErr)
		}

		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if outputs, runErr := session.Run(ctx, inputs, RunOptions{}); outputs != nil || !errors.Is(runErr, context.Canceled) {
			t.Fatalf("cancelled profile Run = %v, %v", outputs, runErr)
		}

		original := session.plan.limits
		session.plan.limits.MaxLiveBytes = 1
		if outputs, runErr := session.Run(context.Background(), inputs, RunOptions{}); outputs != nil || !errors.Is(runErr, ErrLimit) {
			t.Fatalf("profile live budget = %v, %v", outputs, runErr)
		}

		session.plan.limits = original
		outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
		if runErr != nil {
			t.Fatal(runErr)
		}

		if err = fixture.compareOutputs(outputs); err != nil {
			t.Fatal(err)
		}

		if index == 0 {
			retained = outputs
		}
	}
	if err = model.Close(); err != nil {
		t.Fatal(err)
	}

	if err = session.Close(); err != nil {
		t.Fatal(err)
	}

	if err = fixtures[0].compareOutputs(retained); err != nil {
		t.Fatal(err)
	}
}

func TestVersionProfileRejections(t *testing.T) {
	tests := []struct {
		name    string
		fixture string
		mutate  func(*onnxpb.ModelProto)
		want    error
	}{
		{"reshape old allowzero zero", "opset13_reshape", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("allowzero", 0)}
		}, ErrUnsupported},
		{"shape old start zero", "opset13_shape", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("start", 0)}
		}, ErrUnsupported},
		{"shape old end", "opset13_shape", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("end", 1)}
		}, ErrUnsupported},
		{"bn old training zero", "opset13_batchnormalization", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = append(wire.Graph.Node[0].Attribute, m3Attribute("training_mode", 0))
		}, ErrUnsupported},
		{"reshape mode invalid", "opset17_reshape", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("allowzero", 2)}
		}, ErrInvalidModel},
		{"reshape literal zero infer", "opset17_reshape", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("allowzero", 1)}
		}, ErrInvalidModel},
		{"bn training", "opset17_batchnormalization", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = append(wire.Graph.Node[0].Attribute, m3Attribute("training_mode", 1))
		}, ErrUnsupported},
		{"bn invalid training", "opset17_batchnormalization", func(wire *onnxpb.ModelProto) {
			wire.Graph.Node[0].Attribute = append(wire.Graph.Node[0].Attribute, m3Attribute("training_mode", -1))
		}, ErrUnsupported},
		{"bn extra empty output", "opset17_batchnormalization", func(wire *onnxpb.ModelProto) { wire.Graph.Node[0].Output = append(wire.Graph.Node[0].Output, "") }, ErrUnsupported},
		{"identity extended bfloat16", "opset17_identity", func(wire *onnxpb.ModelProto) { wire.Graph.Input[0].Type.GetTensorType().ElemType = proto.Int32(16) }, ErrUnsupported},
		{"relu extended int64", "opset17_relu", func(wire *onnxpb.ModelProto) { wire.Graph.Input[0].Type.GetTensorType().ElemType = proto.Int32(7) }, ErrUnsupported},
		{"arithmetic extended uint8", "opset17_add", func(wire *onnxpb.ModelProto) { wire.Graph.Input[0].Type.GetTensorType().ElemType = proto.Int32(2) }, ErrUnsupported},
		{"sequence identity", "opset17_identity", func(wire *onnxpb.ModelProto) {
			wire.Graph.Input[0].Type.Value = &onnxpb.TypeProto_SequenceType{SequenceType: &onnxpb.TypeProto_Sequence{}}
		}, ErrUnsupported},
		{"local function", "opset17_identity", func(wire *onnxpb.ModelProto) { wire.Functions = []*onnxpb.FunctionProto{{}} }, ErrUnsupported},
		{"training information", "opset17_identity", func(wire *onnxpb.ModelProto) { wire.TrainingInfo = []*onnxpb.TrainingInfoProto{{}} }, ErrUnsupported},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := modelWire(t, "profiles/models/"+tt.fixture)
			tt.mutate(wire)
			data := modelBytes(t, wire)
			model, err := LoadBytes(context.Background(), data, Options{})
			if model != nil || !errors.Is(err, tt.want) {
				t.Fatalf("profile rejection = %v, %v", model, err)
			}

			_, repeated := LoadBytes(context.Background(), data, Options{})
			if repeated == nil || err.Error() != repeated.Error() {
				t.Fatalf("nondeterministic rejection: %v / %v", err, repeated)
			}
		})
	}
	for _, imported := range []int64{1, 10, 22, 99} {
		wire := modelWire(t, "profiles/models/opset17_identity")
		wire.OpsetImport[0].Version = proto.Int64(imported)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
			t.Fatalf("untested import %d = %v, %v", imported, model, err)
		}
	}
	for _, ir := range []int64{1, 3, 11, 12} {
		wire := modelWire(t, "profiles/models/opset17_identity")
		wire.IrVersion = proto.Int64(ir)
		if model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); model != nil || !errors.Is(err, ErrUnsupported) {
			t.Fatalf("untested IR %d = %v, %v", ir, model, err)
		}
	}
}

func TestVersionProfileDynamicReshape(t *testing.T) {
	for _, mode := range []int64{0, 1} {
		wire := modelWire(t, "profiles/models/opset17_reshape")
		wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("allowzero", mode)}
		wire.Graph.Initializer = nil
		wire.Graph.Input = append(wire.Graph.Input, proto.Clone(wire.Graph.Input[0]).(*onnxpb.ValueInfoProto))
		target := wire.Graph.Input[1]
		target.Name = proto.String("target")
		target.Type.GetTensorType().ElemType = proto.Int32(7)
		target.Type.GetTensorType().Shape.Dim = target.Type.GetTensorType().Shape.Dim[:1]
		wire.Graph.Input[0].Type.GetTensorType().Shape.Dim[0].Value = &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: "batch"}
		wire.Graph.Output[0].Type.GetTensorType().Shape = nil
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}), "target": intTensor(t, []int64{2}, []int64{2, 2})}
		retained, err := session.Run(context.Background(), inputs, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		for _, invalid := range [][]int64{{0, -1}, {-1, -1}, {3, 2}} {
			if mode == 0 && slices.Equal(invalid, []int64{0, -1}) {
				continue
			}

			inputs["target"] = intTensor(t, []int64{2}, invalid)
			outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
			var diagnostic *Error
			if outputs != nil || !errors.Is(runErr, ErrInvalidModel) || !errors.As(runErr, &diagnostic) || diagnostic.Opset != 17 || diagnostic.NodeIndex != 0 {
				t.Fatalf("dynamic mode %d rejection = %v, %v", mode, outputs, runErr)
			}
		}
		inputs["x"] = floatTensor(t, []int64{0, 2}, nil)
		inputs["target"] = intTensor(t, []int64{2}, []int64{2, 0})
		outputs, runErr := session.Run(context.Background(), inputs, RunOptions{})
		if mode == 0 {
			if outputs != nil || !errors.Is(runErr, ErrInvalidModel) {
				t.Fatalf("copy-zero mode should reject changed element count: %v, %v", outputs, runErr)
			}

			inputs["target"] = intTensor(t, []int64{2}, []int64{0, 2})
			outputs, runErr = session.Run(context.Background(), inputs, RunOptions{})
		}

		if runErr != nil || len(outputs) != 1 || outputs[0].Tensor.Len() != 0 {
			t.Fatalf("dynamic zero mode %d recovery = %v, %v", mode, outputs, runErr)
		}

		assertFloats(t, retained[0].Tensor, []int64{2, 2}, []float32{1, 2, 3, 4})
	}
}

func TestVersionProfileOptionalOutputSlots(t *testing.T) {
	wire := modelWire(t, "profiles/models/opset17_maxpool")
	wire.Graph.Node[0].Output = append(wire.Graph.Node[0].Output, "")
	model := loadedModel(t, modelBytes(t, wire), Options{})
	session := modelSession(t, model)
	if !slices.Equal(session.plan.steps[0].Outputs, []int{1, -1}) {
		t.Fatalf("optional output positions lost: %v", session.plan.steps[0].Outputs)
	}

	inputs := map[string]*Tensor{"x": floatTensor(t, []int64{1, 1, 2, 2}, []float32{1, 2, 3, 4})}
	outputs, err := session.Run(context.Background(), inputs, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertFloats(t, outputs[0].Tensor, []int64{1, 1, 1, 1}, []float32{4})
	wire.Graph.Node[0].Output[1] = "indices"
	if rejected, loadErr := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); rejected != nil || !errors.Is(loadErr, ErrUnsupported) {
		t.Fatalf("named indices output = %v, %v", rejected, loadErr)
	}
}

func TestVersionProfileShapeWorkspaceAndDiagnostics(t *testing.T) {
	wire := modelWire(t, "profiles/models/opset17_shape")
	wire.Graph.Node[0].Attribute = []*onnxpb.AttributeProto{m3Attribute("start", 1), m3Attribute("end", 2)}
	wire.Graph.Output[0].Type.GetTensorType().Shape = nil
	model := loadUnoptimizedModel(t, modelBytes(t, wire), Options{})
	session := modelSession(t, model)
	inputs := map[string]*Tensor{"x": floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4})}
	original := session.plan.limits
	// The sliced destination has one int64, but the full rank snapshot is live.
	session.plan.limits.MaxWorkspaceBytes = 15
	outputs, err := session.Run(context.Background(), inputs, RunOptions{})
	var diagnostic *Error
	if outputs != nil || !errors.Is(err, ErrLimit) || !errors.As(err, &diagnostic) || diagnostic.Opset != 17 || diagnostic.NodeIndex != 0 {
		t.Fatalf("sliced Shape workspace = %v, %v", outputs, err)
	}

	session.plan.limits.MaxWorkspaceBytes = 16
	session.plan.limits.MaxLiveBytes = 16 + 16 + 8
	if outputs, err = session.Run(context.Background(), inputs, RunOptions{}); err != nil {
		t.Fatal(err)
	}

	values, valueErr := outputs[0].Tensor.Int64Values()
	if valueErr != nil || !slices.Equal(values, []int64{2}) {
		t.Fatalf("sliced shape = %v, %v", values, valueErr)
	}

	session.plan.limits = original
	wire.Graph.Node[0].Attribute = append(wire.Graph.Node[0].Attribute, m3Attribute("start", 1))
	if rejected, loadErr := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); rejected != nil || !errors.Is(loadErr, ErrInvalidModel) || !strings.Contains(loadErr.Error(), "opset 17") {
		t.Fatalf("graph-level actual import diagnostic = %v, %v", rejected, loadErr)
	}
}

func TestVersionProfileProvenanceRejectsWrongSchema(t *testing.T) {
	fixture := readProfileCases(t)[0]
	data, err := fixture.Model.read()
	if err != nil {
		t.Fatal(err)
	}

	fixture.Schemas[0].Version = 12
	if err = fixture.validateEnvelope(data); err == nil {
		t.Fatal("plausible older schema incorrectly accepted as the applicable schema")
	}
}

func TestExpandedEnvelopeIR4To10AndOpsets11To21(t *testing.T) {
	for _, ir := range []int64{4, 5, 6, 7, 8, 9, 10} {
		for _, opset := range []int64{11, 12, 14, 15, 16, 18, 19, 20, 21} {
			t.Run(fmt.Sprintf("ir%d_opset%d", ir, opset), func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion: proto.Int64(ir),
					OpsetImport: []*onnxpb.OperatorSetIdProto{
						{Domain: proto.String(""), Version: proto.Int64(opset)},
					},
					Graph: &onnxpb.GraphProto{
						Name: proto.String("envelope_test"),
						Input: []*onnxpb.ValueInfoProto{
							tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 3}),
						},
						Output: []*onnxpb.ValueInfoProto{
							tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{2, 3}),
						},
						Node: []*onnxpb.NodeProto{
							{OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"r"}},
							{OpType: proto.String("Add"), Input: []string{"r", "bias"}, Output: []string{"y"}},
						},
						Initializer: []*onnxpb.TensorProto{
							{Name: proto.String("bias"), DataType: proto.Int32(1), Dims: []int64{3}, FloatData: []float32{1, 2, 3}},
						},
					},
				}
				model := loadedModel(t, modelBytes(t, wire), Options{})
				session := modelSession(t, model)
				outputs, err := session.Run(context.Background(), map[string]*Tensor{
					"x": floatTensor(t, []int64{2, 3}, []float32{-1, 2, 0, 3, -4, 5}),
				}, RunOptions{})
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}

				assertFloats(t, outputs[0].Tensor, []int64{2, 3}, []float32{1, 4, 3, 4, 2, 8})
			})
		}
	}

	// Reshape-14 allowzero=1 must work at opset 14..16 and fail at opset 11..13.
	for _, opset := range []int64{11, 13, 14, 15, 16} {
		wire := &onnxpb.ModelProto{
			IrVersion: proto.Int64(7),
			OpsetImport: []*onnxpb.OperatorSetIdProto{
				{Domain: proto.String(""), Version: proto.Int64(opset)},
			},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("reshape_allowzero"),
				Input: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{0, 2}),
				},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{0, 4}),
				},
				Node: []*onnxpb.NodeProto{
					{
						OpType:    proto.String("Reshape"),
						Input:     []string{"x", "target"},
						Output:    []string{"y"},
						Attribute: []*onnxpb.AttributeProto{m3Attribute("allowzero", 1)},
					},
				},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("target"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{0, 4}},
				},
			},
		}
		model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{})
		if opset < 14 {
			if model != nil || !errors.Is(err, ErrUnsupported) {
				t.Fatalf("opset %d allowzero = %v, %v; want ErrUnsupported", opset, model, err)
			}

			continue
		}

		if err != nil {
			t.Fatalf("opset %d allowzero load error = %v", opset, err)
		}

		session := modelSession(t, model)
		outputs, runErr := session.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{0, 2}, nil),
		}, RunOptions{})
		if runErr != nil || !slices.Equal(outputs[0].Tensor.Shape(), []int64{0, 4}) {
			t.Fatalf("opset %d allowzero run = %v, %v", opset, outputs, runErr)
		}

		_ = model.Close()
	}

	// ReduceMean axes attribute works at opsets 11..17 and axes input works at 18..21.
	for _, opset := range []int64{11, 14, 17, 18, 20, 21} {
		node := &onnxpb.NodeProto{
			OpType: proto.String("ReduceMean"),
			Input:  []string{"x"},
			Output: []string{"y"},
			Attribute: []*onnxpb.AttributeProto{
				m3Attribute("keepdims", 1),
			},
		}
		var initializers []*onnxpb.TensorProto
		if opset >= 18 {
			node.Input = append(node.Input, "axes")
			initializers = append(initializers, &onnxpb.TensorProto{
				Name: proto.String("axes"), DataType: proto.Int32(7), Dims: []int64{1}, Int64Data: []int64{1},
			})
		} else {
			node.Attribute = append(node.Attribute, &onnxpb.AttributeProto{
				Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1},
			})
		}

		wire := &onnxpb.ModelProto{
			IrVersion: proto.Int64(7),
			OpsetImport: []*onnxpb.OperatorSetIdProto{
				{Domain: proto.String(""), Version: proto.Int64(opset)},
			},
			Graph: &onnxpb.GraphProto{
				Name:        proto.String("reducemean_versions"),
				Input:       []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
				Output:      []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{2, 1})},
				Node:        []*onnxpb.NodeProto{node},
				Initializer: initializers,
			},
		}
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 2}, []float32{1, 3, 2, 6}),
		}, RunOptions{})
		if err != nil {
			t.Fatalf("ReduceMean opset %d run error = %v", opset, err)
		}

		assertFloats(t, outputs[0].Tensor, []int64{2, 1}, []float32{2, 4})
	}
}

func TestOpset11UnsqueezeSqueezeSplit(t *testing.T) {
	t.Run("unsqueeze_axes_attr", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(6),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(11)}},
			Graph: &onnxpb.GraphProto{
				Name:   proto.String("unsqueeze11"),
				Input:  []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 3})},
				Output: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{1, 2, 1, 3})},
				Node: []*onnxpb.NodeProto{{
					OpType:    proto.String("Unsqueeze"),
					Input:     []string{"x"},
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 2}}},
				}},
			},
		}
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 3}, []float32{1, 2, 3, 4, 5, 6}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, outputs[0].Tensor, []int64{1, 2, 1, 3}, []float32{1, 2, 3, 4, 5, 6})

		// Missing required axes attribute in opset 11 must fail.
		wire.Graph.Node[0].Attribute = nil
		if bad, loadErr := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); bad != nil || !errors.Is(loadErr, ErrInvalidModel) {
			t.Fatalf("missing axes attr = %v, %v; want ErrInvalidModel", bad, loadErr)
		}
	})

	t.Run("squeeze_axes_attr_and_omitted", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			attrs     []*onnxpb.AttributeProto
			wantShape []int64
		}{
			{
				name:      "explicit_axes",
				attrs:     []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, -1}}},
				wantShape: []int64{2, 1, 3},
			},
			{
				name:      "omitted_axes",
				attrs:     nil,
				wantShape: []int64{2, 3},
			},
			{
				name:      "empty_axes",
				attrs:     []*onnxpb.AttributeProto{{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: nil}},
				wantShape: []int64{1, 2, 1, 3, 1},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				wire := &onnxpb.ModelProto{
					IrVersion:   proto.Int64(6),
					OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(12)}},
					Graph: &onnxpb.GraphProto{
						Name:   proto.String("squeeze11"),
						Input:  []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_INT64, []int64{1, 2, 1, 3, 1})},
						Output: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("y", onnxpb.TensorProto_INT64, tc.wantShape)},
						Node: []*onnxpb.NodeProto{{
							OpType:    proto.String("Squeeze"),
							Input:     []string{"x"},
							Output:    []string{"y"},
							Attribute: tc.attrs,
						}},
					},
				}
				model := loadedModel(t, modelBytes(t, wire), Options{})
				session := modelSession(t, model)
				outputs, err := session.Run(context.Background(), map[string]*Tensor{
					"x": intTensor(t, []int64{1, 2, 1, 3, 1}, []int64{10, 20, 30, 40, 50, 60}),
				}, RunOptions{})
				if err != nil {
					t.Fatal(err)
				}

				got, err := outputs[0].Tensor.Int64Values()
				if err != nil || !slices.Equal(outputs[0].Tensor.Shape(), tc.wantShape) || !slices.Equal(got, []int64{10, 20, 30, 40, 50, 60}) {
					t.Fatalf("got shape=%v vals=%v err=%v", outputs[0].Tensor.Shape(), got, err)
				}
			})
		}
	})

	t.Run("split11_attr_and_omitted", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(6),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(11)}},
			Graph: &onnxpb.GraphProto{
				Name:  proto.String("split11"),
				Input: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 5})},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("a", onnxpb.TensorProto_FLOAT, []int64{2, 2}),
					tensorValueInfoFixedProto("b", onnxpb.TensorProto_FLOAT, []int64{2, 3}),
				},
				Node: []*onnxpb.NodeProto{{
					OpType: proto.String("Split"),
					Input:  []string{"x"},
					Output: []string{"a", "b"},
					Attribute: []*onnxpb.AttributeProto{
						m3Attribute("axis", 1),
						{Name: proto.String("split"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 3}},
					},
				}},
			},
		}
		model := loadedModel(t, modelBytes(t, wire), Options{})
		session := modelSession(t, model)
		outputs, err := session.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{2, 5}, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, outputs[0].Tensor, []int64{2, 2}, []float32{1, 2, 6, 7})
		assertFloats(t, outputs[1].Tensor, []int64{2, 3}, []float32{3, 4, 5, 8, 9, 10})
	})
}

func TestOpset11SoftmaxSemantics(t *testing.T) {
	softmax2DReference := func(input []float32, shape []int64, axis int) []float32 {
		outer := 1
		for _, dim := range shape[:axis] {
			outer *= int(dim)
		}

		inner := 1
		for _, dim := range shape[axis:] {
			inner *= int(dim)
		}

		out := make([]float32, len(input))
		for row := 0; row < outer; row++ {
			base := row * inner
			maxVal := float64(input[base])
			for col := 1; col < inner; col++ {
				if v := float64(input[base+col]); v > maxVal {
					maxVal = v
				}
			}

			var sum float64
			for col := 0; col < inner; col++ {
				e := math.Exp(float64(input[base+col]) - maxVal)
				out[base+col] = float32(e)
				sum += e
			}

			for col := 0; col < inner; col++ {
				out[base+col] = float32(float64(out[base+col]) / sum)
			}
		}

		return out
	}

	inputVals := []float32{1, 2, 3, 4, 5, 6, -1, 0, 1, 2, 3, 4}
	shape := []int64{2, 2, 3}

	for _, tc := range []struct {
		name     string
		attrs    []*onnxpb.AttributeProto
		normAxis int
	}{
		{"default_axis_1", nil, 1},
		{"explicit_axis_0", []*onnxpb.AttributeProto{m3Attribute("axis", 0)}, 0},
		{"explicit_axis_2", []*onnxpb.AttributeProto{m3Attribute("axis", 2)}, 2},
		{"explicit_axis_neg1", []*onnxpb.AttributeProto{m3Attribute("axis", -1)}, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(6),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(11)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("softmax11"),
					Input:  []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, shape)},
					Output: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, shape)},
					Node: []*onnxpb.NodeProto{{
						OpType:    proto.String("Softmax"),
						Input:     []string{"x"},
						Output:    []string{"y"},
						Attribute: tc.attrs,
					}},
				},
			}
			model := loadedModel(t, modelBytes(t, wire), Options{})
			session := modelSession(t, model)
			outputs, err := session.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, shape, inputVals),
			}, RunOptions{})
			if err != nil {
				t.Fatal(err)
			}

			want := softmax2DReference(inputVals, shape, tc.normAxis)
			got, err := outputs[0].Tensor.Float32Values()
			if err != nil || !slices.Equal(outputs[0].Tensor.Shape(), shape) || len(got) != len(want) {
				t.Fatalf("got shape=%v err=%v", outputs[0].Tensor.Shape(), err)
			}

			for i := range want {
				if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-6 {
					t.Fatalf("index %d got %g, want %g (diff=%g)", i, got[i], want[i], diff)
				}
			}
		})
	}
}

func tensorValueInfoFixedProto(name string, elemType onnxpb.TensorProto_DataType, dims []int64) (out *onnxpb.ValueInfoProto) {
	shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
			Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: d},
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

func TestUnusedOpsetImportDomains(t *testing.T) {
	wire := &onnxpb.ModelProto{
		IrVersion: proto.Int64(4),
		OpsetImport: []*onnxpb.OperatorSetIdProto{
			{Domain: proto.String("ai.onnx.preview.training"), Version: proto.Int64(1)},
			{Domain: proto.String("ai.onnx.ml"), Version: proto.Int64(3)},
			{Domain: proto.String(""), Version: proto.Int64(12)},
		},
		Graph: &onnxpb.GraphProto{
			Name:   proto.String("unused_domains_ir4"),
			Input:  []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			Output: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			Node: []*onnxpb.NodeProto{
				{OpType: proto.String("Relu"), Input: []string{"x"}, Output: []string{"y"}},
			},
		},
	}

	model := loadedModel(t, modelBytes(t, wire), Options{})
	if model.Metadata().IRVersion != 4 || model.Metadata().Opset != 12 {
		t.Fatalf("metadata = %+v, want IR 4 opset 12", model.Metadata())
	}

	session := modelSession(t, model)
	outputs, err := session.Run(context.Background(), map[string]*Tensor{
		"x": floatTensor(t, []int64{2, 2}, []float32{-1, 2, -3, 4}),
	}, RunOptions{})
	if err != nil {
		t.Fatal(err)
	}

	assertFloats(t, outputs[0].Tensor, []int64{2, 2}, []float32{0, 2, 0, 4})

	// A node referencing a non-empty domain must still be rejected.
	wire.Graph.Node[0].Domain = proto.String("ai.onnx.ml")
	if rejected, loadErr := LoadBytes(context.Background(), modelBytes(t, wire), Options{}); rejected != nil || !errors.Is(loadErr, ErrUnsupported) {
		t.Fatalf("used unknown domain = %v, %v; want ErrUnsupported", rejected, loadErr)
	}
}
