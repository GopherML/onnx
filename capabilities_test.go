package onnx

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"sync"
	"testing"

	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/operators"
	"github.com/GopherML/onnx/internal/profile"
)

func TestCapabilitiesCanonicalManifest(t *testing.T) {
	records := Capabilities()
	if len(records) != 174 {
		t.Fatalf("capability count = %d", len(records))
	}

	registry, err := operators.NewRegistry(records)
	if err != nil {
		t.Fatalf("NewRegistry() error = %v", err)
	}

	implemented := 0
	seenOps := make(map[string]int64)
	for _, record := range records {
		if record.MinOpset > record.MaxOpset {
			t.Fatalf("invalid interval: %+v", record)
		}

		for opset := record.MinOpset; opset <= record.MaxOpset; opset++ {
			if !profile.Accepts(8, record.Domain, opset) {
				t.Fatalf("untested opset %d in record: %+v", opset, record)
			}
		}

		if prev, exists := seenOps[record.Operator]; !exists || record.MinOpset < prev {
			seenOps[record.Operator] = record.MinOpset
		}

		if record.Status == "implemented" {
			implemented++
		}

		if record.Operator == "Constant" && record.SchemaVersion >= 12 && (len(record.Attributes) != 5 || record.Attributes["value"].Required) {
			t.Fatalf("Constant forms differ: %+v", record)
		}
	}

	if implemented != 174 {
		t.Fatalf("implemented count = %d", implemented)
	}

	for op, minOpset := range seenOps {
		wantMin := int64(11)
		switch op {
		case "LessOrEqual", "GreaterOrEqual", "Einsum":
			wantMin = 12
		case "HardSwish", "Trilu":
			wantMin = 14
		case "GridSample":
			wantMin = 16
		case "LayerNormalization":
			wantMin = 17
		case "Gelu":
			wantMin = 20
		}

		if minOpset != wantMin {
			t.Fatalf("operator %s minOpset = %d, want %d", op, minOpset, wantMin)
		}

		for opset := wantMin; opset <= 21; opset++ {
			if _, resolveErr := registry.Resolve("", op, opset); resolveErr != nil {
				t.Fatalf("Resolve(%q, %d) error = %v", op, opset, resolveErr)
			}
		}
	}

	data, err := os.ReadFile("capabilities.json")
	if err != nil {
		t.Fatal(err)
	}

	if string(data) != string(capabilityJSON) || !json.Valid(data) {
		t.Fatal("embedded capabilities differ from canonical file")
	}

	var manifest struct {
		Profiles []struct {
			IRVersion int64  `json:"ir_version"`
			Domain    string `json:"domain"`
			MinOpset  int64  `json:"min_opset"`
			MaxOpset  int64  `json:"max_opset"`
			Status    string `json:"status"`
		} `json:"profiles"`
		Weights struct {
			Status       string   `json:"status"`
			Task         string   `json:"task"`
			Storage      []string `json:"storage"`
			DataTypes    []string `json:"data_types"`
			Restrictions []string `json:"restrictions"`
		} `json:"weights"`
		Unsupported []string `json:"unsupported_features"`
	}
	if err = json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}

	if len(manifest.Profiles) != 7 {
		t.Fatal("manifest must list exactly seven IR profiles (IR 4..10)")
	}

	for ir := int64(1); ir <= 12; ir++ {
		for opset := int64(1); opset <= 25; opset++ {
			listed := false
			for _, entry := range manifest.Profiles {
				if entry.MinOpset > entry.MaxOpset || entry.Domain != "" || entry.Status != "partial_runtime" {
					t.Fatalf("invalid tested profile: %+v", entry)
				}

				listed = listed || entry.IRVersion == ir && entry.MinOpset <= opset && opset <= entry.MaxOpset
			}
			if listed != profile.Accepts(ir, "", opset) || profile.Accepts(ir, "ai.onnx", opset) {
				t.Fatalf("manifest/version policy differs at IR %d import %d", ir, opset)
			}
		}
	}

	if manifest.Weights.Status != "implemented" || manifest.Weights.Task != "RT-14" || !slices.Equal(manifest.Weights.Storage, []string{"inline", "external"}) || !slices.Equal(manifest.Weights.DataTypes, []string{"float32", "int64", "bool", "int32", "float16", "int8", "uint8"}) || len(manifest.Weights.Restrictions) == 0 || !slices.Contains(manifest.Unsupported, "external_checksum_metadata") || slices.Contains(manifest.Unsupported, "external_data_until_RT-14") || slices.Contains(manifest.Unsupported, "dynamic_nonleading_input_dimensions") {
		t.Fatal("external weight or dynamic-dim manifest status differs")
	}
}

func TestCapabilitiesDeepCopies(t *testing.T) {
	first := Capabilities()
	for index := range first {
		first[index].Operator = "mutated"
		first[index].DataTypes[0] = "mutated"
		first[index].Restrictions[0] = "mutated"
		if len(first[index].Inputs.OptionalSlots) > 0 {
			first[index].Inputs.OptionalSlots[0] = 99
		}

		if len(first[index].Outputs.OptionalSlots) > 0 {
			first[index].Outputs.OptionalSlots[0] = 99
		}

		for name, attribute := range first[index].Attributes {
			if len(attribute.Default) > 0 {
				attribute.Default[0] = '9'
			}

			delete(first[index].Attributes, name)
		}
	}

	second := Capabilities()
	var constantRecord *Capability
	for index := range second {
		if second[index].Operator == "Constant" && second[index].SchemaVersion >= 12 {
			constantRecord = &second[index]
			break
		}
	}

	if second[0].Operator != "Identity" || second[0].DataTypes[0] != "float32" || constantRecord == nil || constantRecord.Attributes["value"].Type != "TENSOR" {
		t.Fatal("returned records mutated canonical manifest")
	}

	for _, record := range second {
		if record.Operator == "Softmax" {
			want := "-1"
			if record.SchemaVersion < 13 {
				want = "1"
			}

			if string(record.Attributes["axis"].Default) != want {
				t.Fatal("returned default shared storage")
			}
		}
	}

	var wait sync.WaitGroup
	for worker := 0; worker < 8; worker++ {
		wait.Add(1)
		go func() {
			defer wait.Done()
			for repeat := 0; repeat < 5; repeat++ {
				Capabilities()[0].DataTypes[0] = "local"
			}
		}()
	}
	wait.Wait()
}

func TestCompileEmbeddedProfile(t *testing.T) {
	data, err := os.ReadFile("testdata/profile/identity.onnx")
	if err != nil {
		t.Fatal(err)
	}

	wire, err := decode.ParseModel(context.Background(), data, decode.Limits{})
	if err != nil {
		t.Fatal(err)
	}

	source, err := graph.Build(context.Background(), wire, int64(len(data)), graph.Limits{})
	if err != nil {
		t.Fatal(err)
	}

	plan, err := compileGraph(context.Background(), source, operators.Limits{})
	if err != nil || len(plan.Steps()) != 1 || plan.Steps()[0].Operator != "Identity" {
		t.Fatalf("profile compilation = %v, %v", plan, err)
	}

	_, err = compileGraph(context.Background(), source, operators.Limits{MaxLoadBytes: 1})
	var diagnostic *Error
	if !errors.Is(err, ErrLimit) || !errors.As(err, &diagnostic) {
		t.Fatalf("public compilation errors = %v", err)
	}

	var nilContext context.Context
	if _, err = compileGraph(nilContext, source, operators.Limits{}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("public argument sentinel = %v", err)
	}
}
