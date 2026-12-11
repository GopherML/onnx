package onnx

import (
	"math"
	"testing"
)

func TestFloat32ToFloat16EdgeCases(t *testing.T) {
	type testcase struct {
		name string
		in   uint32
		want uint16
	}

	tests := []testcase{
		{name: "pos_zero", in: 0x00000000, want: 0x0000},
		{name: "neg_zero", in: 0x80000000, want: 0x8000},
		{name: "float32_subnormal_underflows_pos", in: 0x00000001, want: 0x0000},
		{name: "float32_subnormal_underflows_neg", in: 0x80000001, want: 0x8000},
		{name: "underflow_half_tie_to_even_zero", in: 0x33000000, want: 0x0000},      // 2^-25 -> even 0
		{name: "underflow_just_above_half_to_min_sub", in: 0x33000001, want: 0x0001}, // > 2^-25 -> 2^-24
		{name: "min_pos_subnormal", in: math.Float32bits(float32(math.Exp2(-24))), want: 0x0001},
		{name: "min_neg_subnormal", in: math.Float32bits(float32(-math.Exp2(-24))), want: 0x8001},
		{name: "max_subnormal", in: math.Float32bits(float32(1023.0 * math.Exp2(-24))), want: 0x03FF},
		{name: "subnormal_carry_to_min_normal", in: math.Float32bits(float32(1023.75 * math.Exp2(-24))), want: 0x0400},
		{name: "min_normal", in: math.Float32bits(float32(math.Exp2(-14))), want: 0x0400},
		{name: "one", in: math.Float32bits(1.0), want: 0x3C00},
		{name: "neg_two", in: math.Float32bits(-2.0), want: 0xC000},
		{name: "rne_tie_to_even_down", in: 0x3F801000, want: 0x3C00}, // 1.0 + 0.5*2^-10 (even mantissa 0)
		{name: "rne_tie_to_even_up", in: 0x3F803000, want: 0x3C02},   // 1.0 + 1.5*2^-10 (odd mantissa 1 -> 2)
		{name: "max_finite", in: math.Float32bits(65504.0), want: 0x7BFF},
		{name: "neg_max_finite", in: math.Float32bits(-65504.0), want: 0xFBFF},
		{name: "just_below_overflow_threshold", in: math.Float32bits(65519.0), want: 0x7BFF},
		{name: "overflow_tie_to_inf", in: math.Float32bits(65520.0), want: 0x7C00},
		{name: "neg_overflow_tie_to_inf", in: math.Float32bits(-65520.0), want: 0xFC00},
		{name: "large_overflow_pos", in: math.Float32bits(1e9), want: 0x7C00},
		{name: "large_overflow_neg", in: math.Float32bits(-1e9), want: 0xFC00},
		{name: "pos_inf", in: 0x7F800000, want: 0x7C00},
		{name: "neg_inf", in: 0xFF800000, want: 0xFC00},
		{name: "quiet_nan", in: 0x7FC00000, want: 0x7E00},
		{name: "neg_quiet_nan", in: 0xFFC00000, want: 0xFE00},
		{name: "signaling_nan_becomes_quiet_nan", in: 0x7F800001, want: 0x7E00},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := float32ToFloat16(math.Float32frombits(tt.in))
			if got != tt.want {
				t.Fatalf("float32ToFloat16(0x%08x) = 0x%04x, want 0x%04x", tt.in, got, tt.want)
			}
		})
	}
}

func TestFloat16ExhaustiveRoundTrip(t *testing.T) {
	for raw := 0; raw <= 0xFFFF; raw++ {
		bits := uint16(raw)
		f32 := float16ToFloat32(bits)
		isNaN := (bits & 0x7FFF) > 0x7C00
		if isNaN {
			if !math.IsNaN(float64(f32)) {
				t.Fatalf("float16ToFloat32(0x%04x) = %v, want NaN", bits, f32)
			}

			round := float32ToFloat16(f32)
			if (round & 0x7FFF) <= 0x7C00 {
				t.Fatalf("NaN roundtrip 0x%04x -> 0x%04x is not NaN", bits, round)
			}

			continue
		}

		round := float32ToFloat16(f32)
		if round != bits {
			t.Fatalf("roundtrip mismatch for 0x%04x: f32=%v (0x%08x) -> 0x%04x", bits, f32, math.Float32bits(f32), round)
		}
	}
}
