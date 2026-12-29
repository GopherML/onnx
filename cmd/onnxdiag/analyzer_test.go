package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/GopherML/onnx"
	"github.com/GopherML/onnx/internal/capability"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func Test_Analyzer_EnvelopeAndFileErrors(t *testing.T) {
	analyzer, err := NewAnalyzer()
	if err != nil {
		t.Fatal(err)
	}

	t.Run("invalid_device", func(t *testing.T) {
		_, err = analyzer.AnalyzeFileWithDevice(context.Background(), "unused.onnx", "", onnx.Device(99))
		if err == nil || !strings.Contains(err.Error(), "invalid execution device") {
			t.Fatalf("err = %v, want invalid execution device", err)
		}
	})

	t.Run("missing_file", func(t *testing.T) {
		_, err = analyzer.AnalyzeFile(context.Background(), filepath.Join(t.TempDir(), "missing.onnx"), "")
		if err == nil || !strings.Contains(err.Error(), "stat model") {
			t.Fatalf("err = %v, want stat model", err)
		}
	})

	t.Run("corrupt_protobuf", func(t *testing.T) {
		badPath := filepath.Join(t.TempDir(), "bad.onnx")
		if err = os.WriteFile(badPath, []byte{0xff, 0xff, 0xff}, 0o600); err != nil {
			t.Fatal(err)
		}

		_, err = analyzer.AnalyzeFile(context.Background(), badPath, "")
		if err == nil || !strings.Contains(err.Error(), "decode model") {
			t.Fatalf("err = %v, want decode model", err)
		}
	})

	t.Run("missing_graph_proto_and_unsupported_model_features", func(t *testing.T) {
		model := &onnxpb.ModelProto{
			IrVersion:    proto.Int64(8),
			OpsetImport:  []*onnxpb.OperatorSetIdProto{{Domain: proto.String("ai.onnx.ml"), Version: proto.Int64(3)}},
			Functions:    []*onnxpb.FunctionProto{{Name: proto.String("fn")}},
			TrainingInfo: []*onnxpb.TrainingInfoProto{{}},
		}
		raw, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		p := filepath.Join(t.TempDir(), "no_graph.onnx")
		if err = os.WriteFile(p, raw, 0o600); err != nil {
			t.Fatal(err)
		}

		var rep *Report
		if rep, err = analyzer.AnalyzeFile(context.Background(), p, ""); err != nil {
			t.Fatalf("AnalyzeFile() err = %v", err)
		}

		if rep.PrimaryOpset != 3 || len(rep.UnsupportedModelFeatures) != 2 || len(rep.BlockingGaps) == 0 {
			t.Fatalf("unexpected report: %+v", rep)
		}
	})

	t.Run("sparse_quantization_nontensor_and_external_initializers", func(t *testing.T) {
		extLoc := onnxpb.TensorProto_EXTERNAL
		model := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("features"),
				Input: []*onnxpb.ValueInfoProto{
					{Name: proto.String("x"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_SequenceType{SequenceType: &onnxpb.TypeProto_Sequence{}}}},
					{Name: proto.String("x_unk"), Type: &onnxpb.TypeProto{Value: &onnxpb.TypeProto_TensorType{TensorType: &onnxpb.TypeProto_Tensor{ElemType: proto.Int32(int32(onnxpb.TensorProto_FLOAT))}}}},
				},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixed("y", onnxpb.TensorProto_FLOAT16, []int64{2}),
				},
				ValueInfo: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixed("mid", onnxpb.TensorProto_DOUBLE, []int64{2}),
				},
				SparseInitializer:      []*onnxpb.SparseTensorProto{{}},
				QuantizationAnnotation: []*onnxpb.TensorAnnotation{{}},
				Initializer: []*onnxpb.TensorProto{
					{
						Name:         proto.String("ext"),
						DataType:     proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
						Dims:         []int64{4},
						DataLocation: &extLoc,
					},
					{
						Name:     proto.String("f64"),
						DataType: proto.Int32(int32(onnxpb.TensorProto_DOUBLE)),
						Dims:     []int64{2},
						RawData:  make([]byte, 16),
					},
				},
				Node: []*onnxpb.NodeProto{
					{
						Domain:   proto.String("custom"),
						Overload: proto.String("ov"),
						OpType:   proto.String("CustomOp"),
						Input:    []string{"x_unk"},
						Output:   []string{"y"},
					},
				},
			},
		}
		raw, marshalErr := proto.Marshal(model)
		if marshalErr != nil {
			t.Fatal(marshalErr)
		}

		p := filepath.Join(t.TempDir(), "features.onnx")
		if err = os.WriteFile(p, raw, 0o600); err != nil {
			t.Fatal(err)
		}

		var rep *Report
		if rep, err = analyzer.AnalyzeFile(context.Background(), p, ""); err != nil {
			t.Fatalf("AnalyzeFile() err = %v", err)
		}

		if rep.ExternalInitializerCount != 1 || len(rep.UnsupportedModelFeatures) < 3 {
			t.Fatalf("unexpected report features/external: %+v", rep)
		}

		var hasExt, hasUnkInput, hasInitDType bool
		for _, g := range rep.BlockingGaps {
			switch g.Category {
			case "EXTERNAL_DATA":
				hasExt = true
			case "INPUT_CONTRACT":
				hasUnkInput = true
			case "INITIALIZER_DTYPE":
				hasInitDType = true
			}
		}

		if !hasExt || !hasUnkInput || !hasInitDType {
			t.Fatalf("missing expected blocking gaps: %+v", rep.BlockingGaps)
		}
	})

	t.Run("bad_golden_path_records_parity_error", func(t *testing.T) {
		modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")
		rep, analyzeErr := analyzer.AnalyzeFile(context.Background(), modelPath, filepath.Join(t.TempDir(), "missing.json"))
		if analyzeErr != nil {
			t.Fatalf("AnalyzeFile() err = %v", analyzeErr)
		}

		if rep.Parity == nil || rep.Parity.Error == "" {
			t.Fatalf("expected Parity error, got %+v", rep.Parity)
		}
	})
}

func Test_Analyzer_Helpers(t *testing.T) {
	t.Run("dtypeName_and_estimateTensorBytes", func(t *testing.T) {
		dtypes := []onnxpb.TensorProto_DataType{
			onnxpb.TensorProto_UNDEFINED,
			onnxpb.TensorProto_FLOAT,
			onnxpb.TensorProto_INT64,
			onnxpb.TensorProto_INT32,
			onnxpb.TensorProto_UINT8,
			onnxpb.TensorProto_INT8,
			onnxpb.TensorProto_UINT16,
			onnxpb.TensorProto_INT16,
			onnxpb.TensorProto_BOOL,
			onnxpb.TensorProto_FLOAT16,
			onnxpb.TensorProto_DOUBLE,
			onnxpb.TensorProto_BFLOAT16,
			onnxpb.TensorProto_STRING,
			onnxpb.TensorProto_COMPLEX64,
			onnxpb.TensorProto_DataType(999),
		}

		for _, dt := range dtypes {
			if got := dtypeName(int32(dt)); got == "" {
				t.Fatalf("empty dtypeName for %v", dt)
			}
		}

		if got := estimateTensorBytes(nil); got != 0 {
			t.Fatalf("nil tensor bytes = %d, want 0", got)
		}

		if got := estimateTensorBytes(&onnxpb.TensorProto{
			DataType:   proto.Int32(int32(onnxpb.TensorProto_STRING)),
			StringData: [][]byte{[]byte("ab"), []byte("cde")},
		}); got != 5 {
			t.Fatalf("string tensor bytes = %d, want 5", got)
		}

		if got := estimateTensorBytes(&onnxpb.TensorProto{
			DataType: proto.Int32(int32(onnxpb.TensorProto_FLOAT)),
			Dims:     []int64{-1},
		}); got != 0 {
			t.Fatalf("negative dim bytes = %d, want 0", got)
		}

		byteTests := []struct {
			dt   onnxpb.TensorProto_DataType
			dims []int64
			want int64
		}{
			{onnxpb.TensorProto_FLOAT, []int64{2, 3}, 24},
			{onnxpb.TensorProto_DOUBLE, []int64{2}, 16},
			{onnxpb.TensorProto_BFLOAT16, []int64{3}, 6},
			{onnxpb.TensorProto_UINT8, []int64{5}, 5},
			{onnxpb.TensorProto_COMPLEX128, []int64{2}, 32},
			{onnxpb.TensorProto_INT4, []int64{3}, 2},
			{onnxpb.TensorProto_UNDEFINED, []int64{3}, 0},
		}

		for _, tt := range byteTests {
			got := estimateTensorBytes(&onnxpb.TensorProto{DataType: proto.Int32(int32(tt.dt)), Dims: tt.dims})
			if got != tt.want {
				t.Fatalf("estimateTensorBytes(%v, %v) = %d, want %d", tt.dt, tt.dims, got, tt.want)
			}
		}
	})

	t.Run("inferNodeOutputDTypes", func(t *testing.T) {
		tests := []struct {
			name    string
			node    *onnxpb.NodeProto
			inTypes []int32
			want    []int32
		}{
			{
				name: "constant_value_tensor",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("Constant"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value"), T: &onnxpb.TensorProto{DataType: proto.Int32(int32(onnxpb.TensorProto_INT32))}}},
				},
				want: []int32{int32(onnxpb.TensorProto_INT32)},
			},
			{
				name: "constant_value_float",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("Constant"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value_float")}},
				},
				want: []int32{int32(onnxpb.TensorProto_FLOAT)},
			},
			{
				name: "constant_value_int",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("Constant"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value_int")}},
				},
				want: []int32{int32(onnxpb.TensorProto_INT64)},
			},
			{
				name: "constant_value_string",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("Constant"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value_string")}},
				},
				want: []int32{int32(onnxpb.TensorProto_STRING)},
			},
			{
				name: "cast",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("Cast"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), I: proto.Int64(int64(onnxpb.TensorProto_BOOL))}},
				},
				want: []int32{int32(onnxpb.TensorProto_BOOL)},
			},
			{
				name: "constant_of_shape",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("ConstantOfShape"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value"), T: &onnxpb.TensorProto{DataType: proto.Int32(int32(onnxpb.TensorProto_INT64))}}},
				},
				want: []int32{int32(onnxpb.TensorProto_INT64)},
			},
			{
				name: "shape",
				node: &onnxpb.NodeProto{OpType: proto.String("Shape"), Output: []string{"y"}},
				want: []int32{int32(onnxpb.TensorProto_INT64)},
			},
			{
				name: "equal",
				node: &onnxpb.NodeProto{OpType: proto.String("Equal"), Output: []string{"y"}},
				want: []int32{int32(onnxpb.TensorProto_BOOL)},
			},
			{
				name:    "where_fallback",
				node:    &onnxpb.NodeProto{OpType: proto.String("Where"), Output: []string{"y"}},
				inTypes: []int32{int32(onnxpb.TensorProto_BOOL), 0, int32(onnxpb.TensorProto_FLOAT)},
				want:    []int32{int32(onnxpb.TensorProto_FLOAT)},
			},
			{
				name:    "onehot",
				node:    &onnxpb.NodeProto{OpType: proto.String("OneHot"), Output: []string{"y"}},
				inTypes: []int32{int32(onnxpb.TensorProto_INT64), int32(onnxpb.TensorProto_INT64), int32(onnxpb.TensorProto_FLOAT16)},
				want:    []int32{int32(onnxpb.TensorProto_FLOAT16)},
			},
			{
				name:    "topk",
				node:    &onnxpb.NodeProto{OpType: proto.String("TopK"), Output: []string{"vals", "idx"}},
				inTypes: []int32{int32(onnxpb.TensorProto_FLOAT)},
				want:    []int32{int32(onnxpb.TensorProto_FLOAT), int32(onnxpb.TensorProto_INT64)},
			},
			{
				name: "random_uniform_default_and_attr",
				node: &onnxpb.NodeProto{
					OpType:    proto.String("RandomUniform"),
					Output:    []string{"y"},
					Attribute: []*onnxpb.AttributeProto{{Name: proto.String("dtype"), I: proto.Int64(int64(onnxpb.TensorProto_FLOAT16))}},
				},
				want: []int32{int32(onnxpb.TensorProto_FLOAT16)},
			},
			{
				name:    "random_uniform_like_input",
				node:    &onnxpb.NodeProto{OpType: proto.String("RandomUniformLike"), Output: []string{"y"}},
				inTypes: []int32{int32(onnxpb.TensorProto_FLOAT)},
				want:    []int32{int32(onnxpb.TensorProto_FLOAT)},
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				got := inferNodeOutputDTypes(tt.node, tt.inTypes)
				if !slices.Equal(got, tt.want) {
					t.Fatalf("inferNodeOutputDTypes() = %v, want %v", got, tt.want)
				}
			})
		}
	})

	t.Run("formatAttrSummary_and_special_attrs", func(t *testing.T) {
		if s := formatAttrSummary("Cast", &onnxpb.AttributeProto{Name: proto.String("to"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(1)}); !strings.Contains(s, "float32") {
			t.Fatalf("unexpected Cast to summary: %q", s)
		}

		if s := formatAttrSummary("Relu", &onnxpb.AttributeProto{Name: proto.String("alpha"), Type: onnxpb.AttributeProto_FLOAT.Enum(), F: proto.Float32(0.1)}); !strings.Contains(s, "FLOAT=0.1") {
			t.Fatalf("unexpected FLOAT summary: %q", s)
		}

		if s := formatAttrSummary("Pad", &onnxpb.AttributeProto{Name: proto.String("mode"), Type: onnxpb.AttributeProto_STRING.Enum(), S: []byte("edge")}); !strings.Contains(s, `"edge"`) {
			t.Fatalf("unexpected STRING summary: %q", s)
		}

		if s := formatAttrSummary("Slice", &onnxpb.AttributeProto{Name: proto.String("axes"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{0, 1, 2, 3, 4, 5, 6}}); !strings.Contains(s, "len=7") {
			t.Fatalf("unexpected long INTS summary: %q", s)
		}

		if s := formatAttrSummary("Constant", &onnxpb.AttributeProto{Name: proto.String("value"), Type: onnxpb.AttributeProto_TENSOR.Enum(), T: &onnxpb.TensorProto{DataType: proto.Int32(1), Dims: []int64{2}}}); !strings.Contains(s, "float32") {
			t.Fatalf("unexpected TENSOR summary: %q", s)
		}

		specials := []struct {
			op   string
			attr *onnxpb.AttributeProto
			sub  string
		}{
			{"LayerNormalization", &onnxpb.AttributeProto{Name: proto.String("stash_type"), I: proto.Int64(2)}, "stash_type=2"},
			{"MaxPool", &onnxpb.AttributeProto{Name: proto.String("storage_order"), I: proto.Int64(1)}, "storage_order=1"},
			{"BatchNormalization", &onnxpb.AttributeProto{Name: proto.String("training_mode"), I: proto.Int64(1)}, "training_mode=1"},
			{"Pad", &onnxpb.AttributeProto{Name: proto.String("mode"), S: []byte("wrap")}, "wrap"},
			{"Gelu", &onnxpb.AttributeProto{Name: proto.String("approximate"), S: []byte("bad")}, "approximate"},
			{"Resize", &onnxpb.AttributeProto{Name: proto.String("mode"), S: []byte("bogus")}, "invalid"},
			{"Resize", &onnxpb.AttributeProto{Name: proto.String("coordinate_transformation_mode"), S: []byte("tf_crop_and_resize")}, "tf_crop_and_resize"},
			{"Resize", &onnxpb.AttributeProto{Name: proto.String("exclude_outside"), I: proto.Int64(1)}, "exclude_outside=1"},
		}

		for _, sp := range specials {
			if r := checkSpecialAttrValue(sp.op, sp.attr); !strings.Contains(r, sp.sub) {
				t.Fatalf("checkSpecialAttrValue(%q) = %q, want %q", sp.op, r, sp.sub)
			}
		}
	})

	t.Run("arity_dtype_selection_and_blocking_gaps", func(t *testing.T) {
		rec := capability.Record{
			Operator:      "Cast",
			SchemaVersion: 13,
			DataTypes:     []string{"float32", "int64"},
			Inputs:        capability.Arity{Min: 1, Max: 1},
			Outputs:       capability.Arity{Min: 1, Max: 1},
			Attributes: map[string]capability.Attribute{
				"to": {Type: "INT", Required: true},
			},
		}

		node := &onnxpb.NodeProto{
			OpType: proto.String("Cast"),
			Input:  []string{"x", "extra"},
			Output: []string{},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("bogus"), Type: onnxpb.AttributeProto_INT.Enum()},
			},
		}
		reasons := checkNodeAttrsAndArity(node, rec)
		if len(reasons) < 4 {
			t.Fatalf("expected >=4 attr/arity reasons, got %v", reasons)
		}

		nodeWrongType := &onnxpb.NodeProto{
			OpType: proto.String("Cast"),
			Input:  []string{"x"},
			Output: []string{"y"},
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("to"), Type: onnxpb.AttributeProto_FLOAT.Enum()},
			},
		}
		reasons = checkNodeAttrsAndArity(nodeWrongType, rec)
		if len(reasons) == 0 || !strings.Contains(reasons[0], "type FLOAT != INT") {
			t.Fatalf("expected type mismatch reason, got %v", reasons)
		}

		// Constant / ConstantOfShape / Cast dtype checks
		constReasons := checkNodeDTypes(&onnxpb.NodeProto{
			OpType: proto.String("Constant"),
			Attribute: []*onnxpb.AttributeProto{
				{Name: proto.String("value"), T: &onnxpb.TensorProto{DataType: proto.Int32(int32(onnxpb.TensorProto_DOUBLE))}},
				{Name: proto.String("value_string")},
			},
		}, capability.Record{Operator: "Constant"}, nil, nil)
		if len(constReasons) != 2 {
			t.Fatalf("expected 2 Constant reasons, got %v", constReasons)
		}

		castReasons := checkNodeDTypes(&onnxpb.NodeProto{
			OpType:    proto.String("Cast"),
			Attribute: []*onnxpb.AttributeProto{{Name: proto.String("to"), I: proto.Int64(int64(onnxpb.TensorProto_DOUBLE))}},
		}, rec, []int32{int32(onnxpb.TensorProto_FLOAT)}, []int32{int32(onnxpb.TensorProto_DOUBLE)})
		if len(castReasons) < 2 {
			t.Fatalf("expected >=2 Cast dtype reasons, got %v", castReasons)
		}

		cosReasons := checkNodeDTypes(&onnxpb.NodeProto{
			OpType:    proto.String("ConstantOfShape"),
			Attribute: []*onnxpb.AttributeProto{{Name: proto.String("value"), T: &onnxpb.TensorProto{DataType: proto.Int32(int32(onnxpb.TensorProto_DOUBLE))}}},
		}, capability.Record{Operator: "ConstantOfShape", DataTypes: []string{"float32"}}, []int32{int32(onnxpb.TensorProto_INT64)}, nil)
		if len(cosReasons) == 0 {
			t.Fatalf("expected ConstantOfShape value dtype reason")
		}

		// Input/output dtype acceptance helpers
		if !acceptsOperatorOutputDType("Less", []string{"float32"}, int32(onnxpb.TensorProto_BOOL)) {
			t.Fatalf("expected Less bool output accepted")
		}

		if !acceptsOperatorOutputDType("Shape", []string{"float32"}, int32(onnxpb.TensorProto_INT64)) {
			t.Fatalf("expected Shape int64 output accepted")
		}

		for _, tc := range []struct {
			op     string
			schema int64
			slot   int
			dt     int32
			want   bool
		}{
			{"ReduceMean", 18, 1, int32(onnxpb.TensorProto_INT64), true},
			{"ReduceSum", 13, 1, int32(onnxpb.TensorProto_INT64), true},
			{"Slice", 13, 1, int32(onnxpb.TensorProto_INT64), true},
			{"Split", 13, 1, int32(onnxpb.TensorProto_INT64), true},
			{"ConstantOfShape", 9, 0, int32(onnxpb.TensorProto_INT64), true},
			{"Pad", 13, 1, int32(onnxpb.TensorProto_INT64), true},
			{"Expand", 13, 1, int32(onnxpb.TensorProto_INT64), true},
			{"Reshape", 14, 1, int32(onnxpb.TensorProto_INT64), true},
			{"Resize", 18, 3, int32(onnxpb.TensorProto_INT64), true},
			{"Resize", 18, 3, int32(onnxpb.TensorProto_FLOAT), false},
			{"Reshape", 14, 1, int32(onnxpb.TensorProto_FLOAT), false},
			{"ReduceMean", 18, 1, int32(onnxpb.TensorProto_FLOAT), false},
			{"ReduceSum", 13, 1, int32(onnxpb.TensorProto_FLOAT), false},
			{"Where", 16, 0, int32(onnxpb.TensorProto_BOOL), true},
		} {
			if got := acceptsOperatorInputDType(tc.op, tc.schema, tc.slot, []string{"float32"}, tc.dt); got != tc.want {
				t.Fatalf("acceptsOperatorInputDType(%q, %d, %d, %d) = %t, want %t", tc.op, tc.schema, tc.slot, tc.dt, got, tc.want)
			}
		}

		// selectNearestRecord & mergeClassification
		nearest := selectNearestRecord([]capability.Record{{SchemaVersion: 11}, {SchemaVersion: 18}}, 9)
		if nearest.SchemaVersion != 11 {
			t.Fatalf("selectNearestRecord(9) = %d, want 11", nearest.SchemaVersion)
		}

		if got := mergeClassification(ClassUnsupportedOp, ClassSupported); got != ClassUnsupportedOp {
			t.Fatalf("mergeClassification() = %q, want %q", got, ClassUnsupportedOp)
		}

		// collectBlockingGaps limit & output checks
		analyzer, err := NewAnalyzer()
		if err != nil {
			t.Fatal(err)
		}

		rep := Report{
			IRVersion:                 8,
			OpsetImports:              []OpsetImportSummary{{Domain: "", Version: 13, ProfileAccepted: true}},
			FileBytes:                 65 << 20,
			InitializerBytes:          257 << 20,
			MaxInitializerTensorBytes: 65 << 20,
			Outputs:                   []ValueContract{{Name: "y", DataType: "float64", SupportedDType: false}},
		}
		analyzer.collectBlockingGaps(&rep)
		if len(rep.BlockingGaps) != 4 {
			t.Fatalf("expected 4 blocking gaps, got %+v", rep.BlockingGaps)
		}
	})

	t.Run("main_parseDevice_and_run_errors", func(t *testing.T) {
		if d, err := parseDevice(""); err != nil || d != onnx.DeviceCPU {
			t.Fatalf("parseDevice(\"\") = (%v, %v)", d, err)
		}

		if d, err := parseDevice("metal"); err != nil || d != onnx.DeviceMetal {
			t.Fatalf("parseDevice(\"metal\") = (%v, %v)", d, err)
		}

		var out, errBuf bytes.Buffer
		if err := run([]string{"-unknown-flag"}, &out, &errBuf); err == nil {
			t.Fatalf("expected flag parse error")
		}

		if err := run([]string{"-model", filepath.Join(t.TempDir(), "missing.onnx")}, &out, &errBuf); err == nil {
			t.Fatalf("expected missing model error")
		}
	})
}

func Test_Analyzer_RecursiveSubgraphInspection(t *testing.T) {
	analyzer, err := NewAnalyzer()
	if err != nil {
		t.Fatal(err)
	}

	thenSubgraph := &onnxpb.GraphProto{
		Name: proto.String("then_branch"),
		Initializer: []*onnxpb.TensorProto{
			{Name: proto.String("k_init"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{1}, Int64Data: []int64{2}},
		},
		Node: []*onnxpb.NodeProto{
			{OpType: proto.String("Tile"), Input: []string{"x", "k_init"}, Output: []string{"t_out"}},
		},
	}

	nestedLoopBody := &onnxpb.GraphProto{
		Name: proto.String("nested_loop_body"),
		Node: []*onnxpb.NodeProto{
			{OpType: proto.String("NonZero"), Input: []string{"x"}, Output: []string{"nz_out"}},
		},
	}

	elseSubgraph := &onnxpb.GraphProto{
		Name: proto.String("else_branch"),
		Node: []*onnxpb.NodeProto{
			{
				OpType: proto.String("Loop"),
				Input:  []string{"trip", "cond_in", "x"},
				Output: []string{"l_out"},
				Attribute: []*onnxpb.AttributeProto{
					{
						Name:   proto.String("bodies"),
						Type:   onnxpb.AttributeProto_GRAPHS.Enum(),
						Graphs: []*onnxpb.GraphProto{nestedLoopBody},
					},
				},
			},
		},
	}

	model := &onnxpb.ModelProto{
		IrVersion:   proto.Int64(8),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
		Graph: &onnxpb.GraphProto{
			Name: proto.String("subgraph_probe"),
			Input: []*onnxpb.ValueInfoProto{
				tensorValueInfoFixed("cond", onnxpb.TensorProto_BOOL, []int64{1}),
				tensorValueInfoFixed("x", onnxpb.TensorProto_FLOAT, []int64{2}),
			},
			Output: []*onnxpb.ValueInfoProto{
				tensorValueInfoFixed("y", onnxpb.TensorProto_FLOAT, []int64{4}),
			},
			Node: []*onnxpb.NodeProto{
				{
					OpType: proto.String("If"),
					Input:  []string{"cond"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						{Name: proto.String("then_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: thenSubgraph},
						{Name: proto.String("else_branch"), Type: onnxpb.AttributeProto_GRAPH.Enum(), G: elseSubgraph},
					},
				},
			},
		},
	}

	raw, err := proto.Marshal(model)
	if err != nil {
		t.Fatal(err)
	}

	modelPath := filepath.Join(t.TempDir(), "subgraph.onnx")
	if err = os.WriteFile(modelPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	rep, err := analyzer.AnalyzeFile(context.Background(), modelPath, "")
	if err != nil {
		t.Fatalf("AnalyzeFile() err = %v", err)
	}

	if rep.NodeCount != 4 {
		t.Fatalf("NodeCount = %d, want 4 (If + Tile + Loop + NonZero)", rep.NodeCount)
	}

	classByOp := make(map[string]string, len(rep.Operators))
	for _, op := range rep.Operators {
		classByOp[op.OpType] = op.Classification
	}

	wantOps := map[string]string{
		"If":      ClassSupported,
		"Tile":    ClassSupported,
		"Loop":    ClassUnsupportedOp,
		"NonZero": ClassUnsupportedOp,
	}

	for op, wantClass := range wantOps {
		if gotClass, ok := classByOp[op]; !ok || gotClass != wantClass {
			t.Fatalf("op %q classification = (%v, %t), want %q (all: %+v)", op, gotClass, ok, wantClass, classByOp)
		}
	}
}

func Test_ReloadWithExpandedLimits(t *testing.T) {
	if !isResourceLimitError("session.Run: onnx decode: resource limit exceeded: live tensor") {
		t.Fatalf("expected resource limit error to be detected")
	}
	if isResourceLimitError("session.Run: shape mismatch") {
		t.Fatalf("unexpected resource limit match")
	}

	rep := &Report{FileBytes: 1024, InitializerBytes: 512, MaxInitializerTensorBytes: 256}
	lim := expandedLimitsForReport(rep)
	if lim.MaxLiveBytes < 4<<30 || lim.MaxWorkspaceBytes < 4<<30 {
		t.Fatalf("unexpected expanded limits: %+v", lim)
	}

	modelPath := filepath.Join("..", "..", "testdata", "profile", "identity.onnx")
	m, ok := reloadWithExpandedLimits(context.Background(), modelPath, rep, onnx.ExecutionOptions{Device: onnx.DeviceCPU}, nil)
	if !ok || m == nil || !rep.ExpandedLoadSucceeded {
		t.Fatalf("reloadWithExpandedLimits(valid) = (%v, %t, succeeded=%t), want success", m, ok, rep.ExpandedLoadSucceeded)
	}
	_ = m.Close()

	badRep := &Report{}
	if m, ok := reloadWithExpandedLimits(context.Background(), filepath.Join(t.TempDir(), "missing.onnx"), badRep, onnx.ExecutionOptions{Device: onnx.DeviceCPU}, nil); ok || m != nil || badRep.ExpandedLoadError == "" {
		t.Fatalf("reloadWithExpandedLimits(missing) = (%v, %t, err=%q), want error", m, ok, badRep.ExpandedLoadError)
	}
}
