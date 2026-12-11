package operators

import (
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/GopherML/onnx/internal/capability"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/runtimeerror"
)

func TestRegistryVersionSelection(t *testing.T) {
	// Actual ONNX 1.16.2 schema differences. These synthetic planning profiles
	// exercise resolution only; graph.Build accepts only the two audited production profiles.
	// Softmax-11 coerces to 2D with axis=1; Softmax-13 uses axis=-1.
	// Squeeze-11 uses an axes attribute; Squeeze-13 uses an optional input.
	records := []capability.Record{
		{Operator: "Softmax", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "planned", Attributes: map[string]capability.Attribute{"axis": {Type: "INT", Default: json.RawMessage("1")}}},
		{Operator: "Softmax", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "planned", Attributes: map[string]capability.Attribute{"axis": {Type: "INT", Default: json.RawMessage("-1")}}},
		{Operator: "Squeeze", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "planned", Inputs: capability.Arity{Min: 1, Max: 1}, Outputs: capability.Arity{Min: 1, Max: 1}, Attributes: map[string]capability.Attribute{"axes": {Type: "INTS"}}},
		{Operator: "Squeeze", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "planned", Inputs: capability.Arity{Min: 1, Max: 2, OptionalSlots: []int{1}}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Conv", SchemaVersion: 11, MinOpset: 13, MaxOpset: 13, Status: "planned"},
	}
	registry, err := NewRegistry(records)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		operator string
		imported int64
		version  int64
		axis     string
	}{
		{"Softmax", 11, 11, "1"},
		{"Softmax", 12, 11, "1"},
		{"Softmax", 13, 13, "-1"},
		{"Squeeze", 12, 11, ""},
		{"Squeeze", 13, 13, ""},
		{"Conv", 13, 11, ""},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/import%d", tt.operator, tt.imported), func(t *testing.T) {
			selected, resolveErr := registry.Resolve("", tt.operator, tt.imported)
			if resolveErr != nil || selected.SchemaVersion != tt.version || string(selected.Attributes["axis"].Default) != tt.axis {
				t.Fatalf("Resolve = %+v, %v", selected, resolveErr)
			}
		})
	}

	oldSqueeze, err := registry.Resolve("", "Squeeze", 12)
	if err != nil {
		t.Fatal(err)
	}

	newSqueeze, err := registry.Resolve("", "Squeeze", 13)
	if err != nil {
		t.Fatal(err)
	}

	attributeForm := graph.Node{Operator: "Squeeze", Inputs: []string{"x"}, Outputs: []string{"y"}, Attributes: []graph.Attribute{{Name: "axes", Kind: graph.IntsAttribute, Ints: []int64{0}}}}
	inputForm := graph.Node{Operator: "Squeeze", Inputs: []string{"x", "axes"}, Outputs: []string{"y"}}
	if err = validateNode(attributeForm, oldSqueeze); err != nil {
		t.Fatal(err)
	}

	if err = validateNode(attributeForm, newSqueeze); !errors.Is(err, graph.ErrUnsupported) {
		t.Fatalf("new schema accepted old attribute: %v", err)
	}

	if err = validateNode(inputForm, newSqueeze); err != nil {
		t.Fatal(err)
	}

	if err = validateNode(inputForm, oldSqueeze); !errors.Is(err, graph.ErrUnsupported) {
		t.Fatalf("old schema accepted axes input: %v", err)
	}

	inputForm.Inputs[1] = ""
	if err = validateNode(inputForm, newSqueeze); err != nil {
		t.Fatalf("optional input slot: %v", err)
	}
}

func TestRegistryRejectsUntestedImports(t *testing.T) {
	registry, err := NewRegistry([]capability.Record{
		{Operator: "Identity", SchemaVersion: 1, MinOpset: 1, MaxOpset: 99, Status: "planned"},
		{Operator: "Identity", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "implemented"},
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		domain   string
		operator string
		imported int64
	}{{"", "Identity", 14}, {"", "Identity", 99}, {"ai.onnx", "Identity", 13}, {"", "Unknown", 13}} {
		if _, err = registry.Resolve(tt.domain, tt.operator, tt.imported); !errors.Is(err, graph.ErrUnsupported) {
			t.Fatalf("Resolve(%q,%q,%d) = %v", tt.domain, tt.operator, tt.imported, err)
		}
	}
}

func TestRegistryOwnershipAndInvalidArguments(t *testing.T) {
	records := []capability.Record{{Operator: "Softmax", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "planned", Attributes: map[string]capability.Attribute{"axis": {Default: json.RawMessage("-1")}}}}
	registry, err := NewRegistry(records)
	if err != nil {
		t.Fatal(err)
	}

	records[0].Attributes["axis"].Default[0] = '9'
	first, err := registry.Resolve("", "Softmax", 13)
	if err != nil {
		t.Fatal(err)
	}

	first.Attributes["axis"].Default[0] = '8'
	second, err := registry.Resolve("", "Softmax", 13)
	if err != nil || string(second.Attributes["axis"].Default) != "-1" {
		t.Fatalf("registry was mutated: %+v, %v", second, err)
	}

	for _, record := range []capability.Record{
		{},
		{Operator: "Identity", SchemaVersion: 14, MinOpset: 13, MaxOpset: 13, Status: "planned"},
		{Operator: "Identity", SchemaVersion: 13, MinOpset: 14, MaxOpset: 13, Status: "planned"},
		{Operator: "Identity", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "unknown"},
		{Operator: "Unknown", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "implemented"},
	} {
		if _, err = NewRegistry([]capability.Record{record}); !errors.Is(err, runtimeerror.ErrInvalidArgument) {
			t.Fatalf("NewRegistry(%+v) = %v", record, err)
		}
	}

	if _, err = NewRegistry(append(records, records[0])); !errors.Is(err, runtimeerror.ErrInvalidArgument) {
		t.Fatalf("duplicate record = %v", err)
	}

	if _, err = (*Registry)(nil).Resolve("", "Identity", 13); !errors.Is(err, runtimeerror.ErrInvalidArgument) {
		t.Fatalf("nil registry = %v", err)
	}

	if _, err = registry.Resolve("", "Softmax", 0); !errors.Is(err, runtimeerror.ErrInvalidArgument) {
		t.Fatalf("invalid import = %v", err)
	}
}

func TestRegistryDisjointProfiles(t *testing.T) {
	records := []capability.Record{
		{Operator: "Softmax", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "implemented"},
		{Operator: "Softmax", SchemaVersion: 13, MinOpset: 17, MaxOpset: 17, Status: "implemented"},
		{Operator: "Identity", SchemaVersion: 13, MinOpset: 13, MaxOpset: 99, Status: "implemented"},
		{Operator: "Identity", SchemaVersion: 16, MinOpset: 17, MaxOpset: 17, Status: "implemented"},
	}
	registry, err := NewRegistry(records)
	if err != nil {
		t.Fatal(err)
	}

	for _, operator := range []string{"Softmax", "Identity"} {
		for _, imported := range []int64{13, 17} {
			selected, resolveErr := registry.Resolve("", operator, imported)
			if resolveErr != nil || selected.MinOpset > imported || selected.MaxOpset < imported {
				t.Fatalf("%s import %d = %+v, %v", operator, imported, selected, resolveErr)
			}
		}
	}
	for _, imported := range []int64{14, 15, 16, 18, 99} {
		if _, err = registry.Resolve("", "Softmax", imported); !errors.Is(err, graph.ErrUnsupported) {
			t.Fatalf("disjoint interval gap %d = %v", imported, err)
		}
	}
	for _, imported := range []int64{16, 18, 99} {
		if _, err = registry.Resolve("", "Identity", imported); !errors.Is(err, graph.ErrUnsupported) {
			t.Fatalf("new schema fell back at %d = %v", imported, err)
		}
	}
	overlap := records[0]
	overlap.MaxOpset = 17
	if _, err = NewRegistry([]capability.Record{overlap, records[1]}); !errors.Is(err, runtimeerror.ErrInvalidArgument) {
		t.Fatalf("overlapping same-schema intervals = %v", err)
	}
}

func TestRegistryOpset11To20Schemas(t *testing.T) {
	records := []capability.Record{
		{Operator: "Unsqueeze", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "implemented", Inputs: capability.Arity{Min: 1, Max: 1}, Outputs: capability.Arity{Min: 1, Max: 1}, Attributes: map[string]capability.Attribute{"axes": {Type: "INTS", Required: true}}},
		{Operator: "Unsqueeze", SchemaVersion: 13, MinOpset: 13, MaxOpset: 20, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Reshape", SchemaVersion: 5, MinOpset: 11, MaxOpset: 12, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Reshape", SchemaVersion: 13, MinOpset: 13, MaxOpset: 13, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Reshape", SchemaVersion: 14, MinOpset: 14, MaxOpset: 20, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}, Attributes: map[string]capability.Attribute{"allowzero": {Type: "INT", Default: json.RawMessage("0")}}},
		{Operator: "ReduceMean", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "implemented", Inputs: capability.Arity{Min: 1, Max: 1}, Outputs: capability.Arity{Min: 1, Max: 1}, Attributes: map[string]capability.Attribute{"axes": {Type: "INTS"}, "keepdims": {Type: "INT", Default: json.RawMessage("1")}}},
		{Operator: "ReduceMean", SchemaVersion: 13, MinOpset: 13, MaxOpset: 17, Status: "implemented", Inputs: capability.Arity{Min: 1, Max: 1}, Outputs: capability.Arity{Min: 1, Max: 1}, Attributes: map[string]capability.Attribute{"axes": {Type: "INTS"}, "keepdims": {Type: "INT", Default: json.RawMessage("1")}}},
		{Operator: "ReduceMean", SchemaVersion: 18, MinOpset: 18, MaxOpset: 20, Status: "implemented", Inputs: capability.Arity{Min: 1, Max: 2, OptionalSlots: []int{1}}, Outputs: capability.Arity{Min: 1, Max: 1}, Attributes: map[string]capability.Attribute{"keepdims": {Type: "INT", Default: json.RawMessage("1")}, "noop_with_empty_axes": {Type: "INT", Default: json.RawMessage("0")}}},
		{Operator: "LayerNormalization", SchemaVersion: 17, MinOpset: 17, MaxOpset: 20, Status: "implemented"},
		{Operator: "Gelu", SchemaVersion: 20, MinOpset: 20, MaxOpset: 20, Status: "implemented"},
		{Operator: "Equal", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Equal", SchemaVersion: 13, MinOpset: 13, MaxOpset: 18, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Equal", SchemaVersion: 19, MinOpset: 19, MaxOpset: 20, Status: "implemented", Inputs: capability.Arity{Min: 2, Max: 2}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Where", SchemaVersion: 9, MinOpset: 11, MaxOpset: 15, Status: "implemented", Inputs: capability.Arity{Min: 3, Max: 3}, Outputs: capability.Arity{Min: 1, Max: 1}},
		{Operator: "Where", SchemaVersion: 16, MinOpset: 16, MaxOpset: 20, Status: "implemented", Inputs: capability.Arity{Min: 3, Max: 3}, Outputs: capability.Arity{Min: 1, Max: 1}},
	}
	registry, err := NewRegistry(records)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		operator string
		opset    int64
		want     int64
	}{
		{"Unsqueeze", 11, 11},
		{"Unsqueeze", 12, 11},
		{"Unsqueeze", 13, 13},
		{"Unsqueeze", 20, 13},
		{"Reshape", 11, 5},
		{"Reshape", 13, 13},
		{"Reshape", 14, 14},
		{"Reshape", 16, 14},
		{"Reshape", 20, 14},
		{"ReduceMean", 11, 11},
		{"ReduceMean", 13, 13},
		{"ReduceMean", 17, 13},
		{"ReduceMean", 18, 18},
		{"ReduceMean", 20, 18},
		{"LayerNormalization", 17, 17},
		{"LayerNormalization", 20, 17},
		{"Gelu", 20, 20},
		{"Equal", 11, 11},
		{"Equal", 12, 11},
		{"Equal", 13, 13},
		{"Equal", 18, 13},
		{"Equal", 19, 19},
		{"Equal", 20, 19},
		{"Where", 11, 9},
		{"Where", 15, 9},
		{"Where", 16, 16},
		{"Where", 20, 16},
	}

	for _, tt := range tests {
		rec, resolveErr := registry.Resolve("", tt.operator, tt.opset)
		if resolveErr != nil || rec.SchemaVersion != tt.want {
			t.Fatalf("Resolve(%s, %d) = schema %d, %v; want %d", tt.operator, tt.opset, rec.SchemaVersion, resolveErr, tt.want)
		}
	}

	for _, tt := range []struct {
		operator string
		opset    int64
	}{
		{"LayerNormalization", 16},
		{"Gelu", 19},
		{"Equal", 10},
		{"Equal", 21},
		{"Where", 10},
		{"Where", 21},
		{"Unsqueeze", 10},
		{"Unsqueeze", 21},
	} {
		if _, resolveErr := registry.Resolve("", tt.operator, tt.opset); !errors.Is(resolveErr, graph.ErrUnsupported) {
			t.Fatalf("Resolve(%s, %d) = %v; want ErrUnsupported", tt.operator, tt.opset, resolveErr)
		}
	}
}

func TestRegistryOpset21NewOperatorSchemas(t *testing.T) {
	records := []capability.Record{
		{Operator: "Neg", SchemaVersion: 6, MinOpset: 11, MaxOpset: 12, Status: "implemented"},
		{Operator: "Neg", SchemaVersion: 13, MinOpset: 13, MaxOpset: 21, Status: "implemented"},
		{Operator: "HardSwish", SchemaVersion: 14, MinOpset: 14, MaxOpset: 21, Status: "implemented"},
		{Operator: "Min", SchemaVersion: 8, MinOpset: 11, MaxOpset: 11, Status: "implemented"},
		{Operator: "Min", SchemaVersion: 12, MinOpset: 12, MaxOpset: 12, Status: "implemented"},
		{Operator: "Min", SchemaVersion: 13, MinOpset: 13, MaxOpset: 21, Status: "implemented"},
		{Operator: "LessOrEqual", SchemaVersion: 12, MinOpset: 12, MaxOpset: 15, Status: "implemented"},
		{Operator: "LessOrEqual", SchemaVersion: 16, MinOpset: 16, MaxOpset: 21, Status: "implemented"},
		{Operator: "ReduceSum", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "implemented"},
		{Operator: "ReduceSum", SchemaVersion: 13, MinOpset: 13, MaxOpset: 21, Status: "implemented"},
		{Operator: "ReduceMax", SchemaVersion: 11, MinOpset: 11, MaxOpset: 11, Status: "implemented"},
		{Operator: "ReduceMax", SchemaVersion: 12, MinOpset: 12, MaxOpset: 12, Status: "implemented"},
		{Operator: "ReduceMax", SchemaVersion: 13, MinOpset: 13, MaxOpset: 17, Status: "implemented"},
		{Operator: "ReduceMax", SchemaVersion: 18, MinOpset: 18, MaxOpset: 19, Status: "implemented"},
		{Operator: "ReduceMax", SchemaVersion: 20, MinOpset: 20, MaxOpset: 21, Status: "implemented"},
		{Operator: "Trilu", SchemaVersion: 14, MinOpset: 14, MaxOpset: 21, Status: "implemented"},
		{Operator: "Resize", SchemaVersion: 11, MinOpset: 11, MaxOpset: 12, Status: "implemented"},
		{Operator: "Resize", SchemaVersion: 13, MinOpset: 13, MaxOpset: 17, Status: "implemented"},
		{Operator: "Resize", SchemaVersion: 18, MinOpset: 18, MaxOpset: 18, Status: "implemented"},
		{Operator: "Resize", SchemaVersion: 19, MinOpset: 19, MaxOpset: 21, Status: "implemented"},
	}

	registry, err := NewRegistry(records)
	if err != nil {
		t.Fatal(err)
	}

	for _, tt := range []struct {
		op    string
		opset int64
		want  int64
	}{
		{"Neg", 11, 6},
		{"Neg", 13, 13},
		{"Neg", 21, 13},
		{"HardSwish", 14, 14},
		{"HardSwish", 21, 14},
		{"Min", 11, 8},
		{"Min", 12, 12},
		{"Min", 13, 13},
		{"Min", 21, 13},
		{"LessOrEqual", 12, 12},
		{"LessOrEqual", 16, 16},
		{"LessOrEqual", 21, 16},
		{"ReduceSum", 12, 11},
		{"ReduceSum", 13, 13},
		{"ReduceSum", 21, 13},
		{"ReduceMax", 11, 11},
		{"ReduceMax", 12, 12},
		{"ReduceMax", 17, 13},
		{"ReduceMax", 18, 18},
		{"ReduceMax", 20, 20},
		{"ReduceMax", 21, 20},
		{"Trilu", 14, 14},
		{"Trilu", 21, 14},
		{"Resize", 11, 11},
		{"Resize", 12, 11},
		{"Resize", 13, 13},
		{"Resize", 17, 13},
		{"Resize", 18, 18},
		{"Resize", 19, 19},
		{"Resize", 21, 19},
	} {
		rec, resolveErr := registry.Resolve("", tt.op, tt.opset)
		if resolveErr != nil || rec.SchemaVersion != tt.want {
			t.Fatalf("Resolve(%s, %d) = %d, %v; want %d", tt.op, tt.opset, rec.SchemaVersion, resolveErr, tt.want)
		}
	}

	for _, tt := range []struct {
		op    string
		opset int64
	}{
		{"HardSwish", 13},
		{"LessOrEqual", 11},
		{"Trilu", 13},
		{"Neg", 22},
		{"Resize", 10},
		{"Resize", 22},
	} {
		if _, resolveErr := registry.Resolve("", tt.op, tt.opset); !errors.Is(resolveErr, graph.ErrUnsupported) {
			t.Fatalf("Resolve(%s, %d) = %v; want ErrUnsupported", tt.op, tt.opset, resolveErr)
		}
	}
}
