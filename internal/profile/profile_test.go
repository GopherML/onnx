package profile

import "testing"

func Test_Accepts(t *testing.T) {
	type testcase struct {
		name     string
		ir       int64
		domain   string
		opset    int64
		expected bool
	}

	tests := []testcase{
		{name: "min_supported", ir: 4, domain: "", opset: 11, expected: true},
		{name: "ir5_supported", ir: 5, domain: "", opset: 13, expected: true},
		{name: "mid_supported", ir: 8, domain: "", opset: 15, expected: true},
		{name: "max_supported", ir: 10, domain: "", opset: 21, expected: true},
		{name: "ir_below_min", ir: 3, domain: "", opset: 11, expected: false},
		{name: "ir_zero", ir: 0, domain: "", opset: 15, expected: false},
		{name: "ir_negative", ir: -1, domain: "", opset: 15, expected: false},
		{name: "ir_above_max", ir: 11, domain: "", opset: 21, expected: false},
		{name: "non_empty_domain_ai_onnx", ir: 8, domain: "ai.onnx", opset: 15, expected: false},
		{name: "non_empty_domain_ml", ir: 8, domain: "ai.onnx.ml", opset: 15, expected: false},
		{name: "non_empty_domain_custom", ir: 8, domain: "custom", opset: 15, expected: false},
		{name: "opset_below_min", ir: 6, domain: "", opset: 10, expected: false},
		{name: "opset_zero", ir: 8, domain: "", opset: 0, expected: false},
		{name: "opset_negative", ir: 8, domain: "", opset: -5, expected: false},
		{name: "opset_above_max", ir: 10, domain: "", opset: 22, expected: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := Accepts(tt.ir, tt.domain, tt.opset)
			if got != tt.expected {
				t.Fatalf("Accepts(%d, %q, %d) = %t, want %t", tt.ir, tt.domain, tt.opset, got, tt.expected)
			}
		})
	}
}
