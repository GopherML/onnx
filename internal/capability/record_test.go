package capability

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"
)

func Test_Record_Clone(t *testing.T) {
	type testcase struct {
		name  string
		input Record
	}

	tests := []testcase{
		{
			name:  "zero_value",
			input: Record{},
		},
		{
			name: "populated_with_nested_fields",
			input: Record{
				Domain:        "",
				Operator:      "Conv",
				SchemaVersion: 11,
				MinOpset:      11,
				MaxOpset:      21,
				Status:        "supported",
				Task:          "cnn",
				DataTypes:     []string{"float32", "float16"},
				Inputs: Arity{
					Min:           2,
					Max:           3,
					OptionalSlots: []int{2},
				},
				Outputs: Arity{
					Min:           1,
					Max:           1,
					OptionalSlots: []int{},
				},
				Attributes: map[string]Attribute{
					"strides": {
						Type:     "INTS",
						Required: false,
						Default:  json.RawMessage("[1,1]"),
					},
					"group": {
						Type:     "INT",
						Required: false,
						Default:  json.RawMessage("1"),
					},
				},
				Restrictions: []string{"channels_first"},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cloned := tt.input.Clone()
			if !reflect.DeepEqual(cloned, tt.input) {
				t.Fatalf("Clone() mismatch: got %#v, want %#v", cloned, tt.input)
			}

			if len(cloned.DataTypes) > 0 {
				orig := tt.input.DataTypes[0]
				cloned.DataTypes[0] = "mutated"
				if tt.input.DataTypes[0] != orig {
					t.Fatalf("mutating cloned DataTypes mutated original")
				}
			}

			if len(cloned.Inputs.OptionalSlots) > 0 {
				orig := tt.input.Inputs.OptionalSlots[0]
				cloned.Inputs.OptionalSlots[0] = 99
				if tt.input.Inputs.OptionalSlots[0] != orig {
					t.Fatalf("mutating cloned Inputs.OptionalSlots mutated original")
				}
			}

			if len(cloned.Restrictions) > 0 {
				orig := tt.input.Restrictions[0]
				cloned.Restrictions[0] = "mutated"
				if tt.input.Restrictions[0] != orig {
					t.Fatalf("mutating cloned Restrictions mutated original")
				}
			}

			if cloned.Attributes != nil {
				for k, attr := range cloned.Attributes {
					if len(attr.Default) > 0 {
						orig := append([]byte(nil), tt.input.Attributes[k].Default...)
						attr.Default[0] = 'X'
						cloned.Attributes[k] = attr
						if !bytes.Equal(tt.input.Attributes[k].Default, orig) {
							t.Fatalf("mutating cloned Attribute.Default for %q mutated original", k)
						}
					}
				}

				cloned.Attributes["extra"] = Attribute{Type: "STRING", Required: true}
				if _, exists := tt.input.Attributes["extra"]; exists {
					t.Fatalf("mutating cloned Attributes map mutated original")
				}
			}
		})
	}
}

func Test_Record_JSONRoundTrip(t *testing.T) {
	type testcase struct {
		name   string
		record Record
	}

	tests := []testcase{
		{
			name: "arity_and_attribute_defaults",
			record: Record{
				Domain:        "",
				Operator:      "Pad",
				SchemaVersion: 11,
				MinOpset:      11,
				MaxOpset:      21,
				Status:        "supported",
				Task:          "shape",
				DataTypes:     []string{"float32", "int64"},
				Inputs: Arity{
					Min:           2,
					Max:           4,
					OptionalSlots: []int{2, 3},
				},
				Outputs: Arity{
					Min: 1,
					Max: 1,
				},
				Attributes: map[string]Attribute{
					"mode": {
						Type:     "STRING",
						Required: false,
						Default:  json.RawMessage(`"constant"`),
					},
					"pads": {
						Type:     "INTS",
						Required: true,
					},
				},
				Restrictions: []string{"constant_pads_only"},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var (
				raw     []byte
				decoded Record
				err     error
			)

			if raw, err = json.Marshal(tt.record); err != nil {
				t.Fatalf("json.Marshal() error: %v", err)
			}

			if err = json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("json.Unmarshal() error: %v", err)
			}

			if !reflect.DeepEqual(decoded, tt.record) {
				t.Fatalf("round-trip mismatch: got %#v, want %#v", decoded, tt.record)
			}
		})
	}
}
