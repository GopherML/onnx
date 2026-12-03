package onnx

import (
	"testing"

	"github.com/itsmontoya/neuralnetwork/gpu"
)

func Test_ActivationPrecision_Methods(t *testing.T) {
	type testcase struct {
		name      string
		precision ActivationPrecision
		wantValid bool
		wantStr   string
		wantDType gpu.DType
	}

	tests := []testcase{
		{
			name:      "float32",
			precision: ActivationFloat32,
			wantValid: true,
			wantStr:   "float32",
			wantDType: gpu.Float32,
		},
		{
			name:      "float16",
			precision: ActivationFloat16,
			wantValid: true,
			wantStr:   "float16",
			wantDType: gpu.Float16,
		},
		{
			name:      "invalid",
			precision: ActivationPrecision(99),
			wantValid: false,
			wantStr:   "invalid",
			wantDType: gpu.Float32,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.precision.Valid(); got != tt.wantValid {
				t.Fatalf("Valid() = %t, want %t", got, tt.wantValid)
			}

			if got := tt.precision.String(); got != tt.wantStr {
				t.Fatalf("String() = %q, want %q", got, tt.wantStr)
			}

			if got := tt.precision.gpuDType(); got != tt.wantDType {
				t.Fatalf("gpuDType() = %v, want %v", got, tt.wantDType)
			}
		})
	}
}
