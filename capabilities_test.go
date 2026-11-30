package onnx

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"sync"
	"testing"

	"github.com/itsmontoya/onnx/internal/decode"
	"github.com/itsmontoya/onnx/internal/graph"
	"github.com/itsmontoya/onnx/internal/operators"
	"github.com/itsmontoya/onnx/internal/profile"
)

func TestCapabilitiesCanonicalManifest(t *testing.T) {
	records := Capabilities()
	if len(records) != 114 {
		t.Fatalf("capability count = %d", len(records))
	}

	implemented := 0
	for _, record := range records {
		if record.MinOpset != record.MaxOpset || !profile.Accepts(8, record.Domain, record.MinOpset) {
			t.Fatalf("untested interval: %+v", record)
		}

		if record.Status == "implemented" {
			implemented++
			if record.MinOpset == 20 && record.Task != "ONNX-07" && record.Task != "ONNX-12" && record.Task != "ONNX-15" && record.Task != "ONNX-16" {
				t.Fatalf("unexpected opset-20 profile task: %+v", record)
			}

			if record.MinOpset == 17 && record.Task != "RT-17" && record.Task != "ONNX-12" && record.Task != "ONNX-15" && record.Task != "ONNX-16" && !(record.Operator == "LayerNormalization" && record.Task == "RT-19") {
				t.Fatalf("unexpected profile task: %+v", record)
			}

			if record.MinOpset == 13 && (record.Operator == "Identity" && record.Task != "RT-07" || record.Operator != "Identity" && record.Task != "RT-09" && record.Task != "RT-12" && record.Task != "RT-13" && record.Task != "ONNX-12" && record.Task != "ONNX-15" && record.Task != "ONNX-16") {
				t.Fatalf("unexpected implemented operator: %+v", record)
			}
		}

		if record.Operator == "Constant" && (len(record.Attributes) != 5 || record.Attributes["value"].Required) {
			t.Fatalf("Constant forms differ: %+v", record)
		}
	}

	if implemented != 114 {
		t.Fatalf("implemented count = %d", implemented)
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

	if len(manifest.Profiles) != 3 {
		t.Fatal("manifest must list exactly three tested profiles")
	}

	for ir := int64(1); ir <= 12; ir++ {
		for opset := int64(1); opset <= 25; opset++ {
			listed := false
			for _, entry := range manifest.Profiles {
				if entry.MinOpset != entry.MaxOpset || entry.Domain != "" || entry.Status != "partial_runtime" {
					t.Fatalf("invalid tested profile: %+v", entry)
				}

				listed = listed || entry.IRVersion == ir && entry.MinOpset == opset
			}
			if listed != profile.Accepts(ir, "", opset) || profile.Accepts(ir, "ai.onnx", opset) {
				t.Fatalf("manifest/version policy differs at IR %d import %d", ir, opset)
			}
		}
	}

	if manifest.Weights.Status != "implemented" || manifest.Weights.Task != "RT-14" || !slices.Equal(manifest.Weights.Storage, []string{"inline", "external"}) || !slices.Equal(manifest.Weights.DataTypes, []string{"float32", "int64"}) || len(manifest.Weights.Restrictions) == 0 || !slices.Contains(manifest.Unsupported, "external_checksum_metadata") || slices.Contains(manifest.Unsupported, "external_data_until_RT-14") {
		t.Fatal("external weight manifest status or restrictions differ")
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
	if second[0].Operator != "Identity" || second[0].DataTypes[0] != "float32" || second[1].Attributes["value"].Type != "TENSOR" {
		t.Fatal("returned records mutated canonical manifest")
	}

	for _, record := range second {
		if record.Operator == "Softmax" && string(record.Attributes["axis"].Default) != "-1" {
			t.Fatal("returned default shared storage")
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

	if _, err = compileGraph(nil, source, operators.Limits{}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("public argument sentinel = %v", err)
	}
}
