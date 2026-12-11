package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"
	"time"
)

type errWriter struct{}

func (errWriter) Write([]byte) (int, error) {
	return 0, errors.New("write failed")
}

func Test_Report_Render(t *testing.T) {
	t.Run("nil_report", func(t *testing.T) {
		var rep *Report
		if err := rep.Render(&bytes.Buffer{}); err == nil {
			t.Fatalf("expected error for nil report")
		}
	})

	t.Run("writer_error", func(t *testing.T) {
		rep := &Report{ModelPath: "m.onnx"}
		if err := rep.Render(errWriter{}); err == nil || !strings.Contains(err.Error(), "write report") {
			t.Fatalf("expected write report error, got %v", err)
		}
	})

	t.Run("full_sections_and_formatting", func(t *testing.T) {
		rep := &Report{
			ModelPath:                "model.onnx",
			Device:                   "cpu",
			FileBytes:                2048,
			IRVersion:                8,
			PrimaryOpset:             15,
			ProfileAccepted:          false,
			UnsupportedModelFeatures: []string{"local_functions: 1 function(s)"},
			OpsetImports:             []OpsetImportSummary{{Domain: "", Version: 15, ProfileAccepted: true}},
			Inputs: []ValueContract{
				{
					Name:           "x_unk",
					DataType:       "float64",
					SupportedDType: false,
					ShapeKnown:     false,
					Defaulted:      true,
				},
				{
					Name:                  "x_dyn",
					DataType:              "float32",
					SupportedDType:        true,
					ShapeKnown:            true,
					NonLeadingDynamicAxes: []int{1, 2},
					Dimensions: []DimensionSummary{
						{Kind: "fixed", Value: 2},
						{Kind: "symbolic", Symbol: "H"},
						{Kind: "unknown"},
					},
				},
			},
			Outputs: []ValueContract{
				{Name: "y", DataType: "float32", SupportedDType: true, ShapeKnown: true, Dimensions: []DimensionSummary{{Kind: "fixed", Value: 2}}},
			},
			InitializerCount: 1,
			InitializerBytes: 16,
			InitializerByDType: []InitializerSummary{
				{DataType: "float64", Count: 1, Bytes: 16, Supported: false},
			},
			NodeCount: 1,
			Operators: []OperatorSummary{
				{
					Domain:         "",
					OpType:         "Cast",
					NodeCount:      1,
					InputDTypes:    []string{"in0:float64"},
					OutputDTypes:   []string{"out0:float32"},
					Attributes:     []string{"to:INT=1(float32)"},
					Classification: ClassUnsupportedDType,
					NearestSchemas: []string{"s13@opset13"},
					Reasons:        []string{"input[0] dtype float64 unsupported"},
				},
			},
			BlockingGaps: []BlockingGap{
				{Category: "INITIALIZER_DTYPE", Detail: "float64 unsupported"},
			},
			DefaultLoadError:  "too large",
			ExpandedLoadError: "still unsupported",
			Parity: &ParityReport{
				CasePath: "g.json",
				CaseName: "err_case",
				LoadMode: "default",
				Device:   "cpu",
				Error:    "boom",
			},
		}

		var buf bytes.Buffer
		if err := rep.Render(&buf); err != nil {
			t.Fatalf("Render() err = %v", err)
		}

		out := buf.String()
		for _, sub := range []string{
			"Unsupported Model Features:",
			"local_functions: 1 function(s)",
			"[defaulted, UNSUPPORTED_DTYPE, UNKNOWN_RANK]",
			"[NON_LEADING_DYNAMIC_AXES=[1 2]]",
			"<unknown-rank>",
			"[2, H(sym), ?(unk)]",
			"[UNSUPPORTED_DTYPE]",
			"expanded_limits: ERROR: still unsupported",
			"status: ERROR: boom",
		} {
			if !strings.Contains(out, sub) {
				t.Fatalf("rendered output missing %q:\n%s", sub, out)
			}
		}

		// Expanded load success branch
		rep.ExpandedLoadError = ""
		rep.ExpandedLoadSucceeded = true
		rep.Parity = &ParityReport{
			CasePath:    "g.json",
			CaseName:    "ok_case",
			LoadMode:    "expanded",
			Device:      "cpu",
			RunDuration: 5 * time.Millisecond,
			Matched:     true,
		}
		buf.Reset()
		if err := rep.Render(&buf); err != nil {
			t.Fatalf("Render() err = %v", err)
		}

		if !strings.Contains(buf.String(), "expanded_limits: SUCCESS") {
			t.Fatalf("missing expanded_limits: SUCCESS")
		}
	})
}
