package operators

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestCNNConfigAutomaticPadding(t *testing.T) {
	tests := []struct {
		name      string
		input     [2]int64
		kernel    [2]int64
		strides   [2]int64
		dilations [2]int64
		want      [4]int64
		invalid   bool
	}{
		{"SAME_UPPER", [2]int64{4, 5}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{1, 1}, [4]int64{0, 0, 1, 1}, false},
		{"SAME_LOWER", [2]int64{4, 5}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{1, 1}, [4]int64{1, 1, 0, 0}, false},
		{"SAME_UPPER", [2]int64{0, 0}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{1, 1}, [4]int64{}, false},
		{"SAME_UPPER", [2]int64{math.MaxInt64, 1}, [2]int64{1, 1}, [2]int64{math.MaxInt64, 1}, [2]int64{1, 1}, [4]int64{}, false},
		{"SAME_UPPER", [2]int64{4, 5}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{math.MaxInt64, 1}, [4]int64{}, true},
		{"SAME_UPPER", [2]int64{math.MaxInt64, 5}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{1, 1}, [4]int64{}, true},
		{"SAME_UPPER", [2]int64{-1, 5}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{1, 1}, [4]int64{}, true},
		{"VALID", [2]int64{4, 5}, [2]int64{3, 2}, [2]int64{2, 2}, [2]int64{1, 1}, [4]int64{}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CNNConfig{AutoPad: tt.name}
			pads, err := config.Pads(tt.input, tt.kernel, tt.strides, tt.dilations)
			if tt.invalid {
				if !errors.Is(err, graph.ErrInvalidModel) {
					t.Fatal(err)
				}

				return
			}

			if err != nil || pads != tt.want {
				t.Fatalf("Pads = %v, %v; want %v", pads, err, tt.want)
			}
		})
	}
}

func TestCNNConfigAverageKernelAreaBeforeAllocation(t *testing.T) {
	config := CNNConfig{
		AutoPad: "NOTSET",
		Conv:    tensor.Conv2DConfig{Strides: [2]int64{math.MaxInt64, math.MaxInt64}, Dilations: [2]int64{1, 1}, Pads: [4]int64{1 << 32, 1 << 32, 0, 0}, Groups: 1},
		Pool:    tensor.Pool2DConfig{Kernel: [2]int64{1 << 32, 1 << 32}, Strides: [2]int64{math.MaxInt64, math.MaxInt64}, Dilations: [2]int64{1, 1}, Pads: [4]int64{1 << 32, 1 << 32, 0, 0}},
	}
	if _, _, _, err := config.Shape("AveragePool", [][]int64{{1, 1, 1, 1}}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("kernel area overflow: %v", err)
	}

	if _, _, _, err := config.Shape("AveragePool", [][]int64{{0, 1, 1, 1}}); err != nil {
		t.Fatalf("unused empty kernel area: %v", err)
	}
}

func Test_CNNConfig_ParseAndShape(t *testing.T) {
	t.Run("parse_errors", func(t *testing.T) {
		tests := []struct {
			name    string
			attrs   []graph.Attribute
			wantErr error
		}{
			{
				name:    "invalid_auto_pad",
				attrs:   []graph.Attribute{{Name: "auto_pad", Kind: graph.StringAttribute, String: []byte("BAD")}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "pads_extent_overflow",
				attrs:   []graph.Attribute{{Name: "pads", Kind: graph.IntsAttribute, Ints: []int64{math.MaxInt64, 0, 1, 0}}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name: "pads_conflicts_with_auto_pad",
				attrs: []graph.Attribute{
					{Name: "pads", Kind: graph.IntsAttribute, Ints: []int64{1, 1, 1, 1}},
					{Name: "auto_pad", Kind: graph.StringAttribute, String: []byte("VALID")},
				},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "nonpositive_group",
				attrs:   []graph.Attribute{{Name: "group", Kind: graph.IntAttribute, Int: 0}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "negative_epsilon",
				attrs:   []graph.Attribute{{Name: "epsilon", Kind: graph.FloatAttribute, Float: -1}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "nan_momentum",
				attrs:   []graph.Attribute{{Name: "momentum", Kind: graph.FloatAttribute, Float: float32(math.NaN())}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "invalid_kernel_shape",
				attrs:   []graph.Attribute{{Name: "kernel_shape", Kind: graph.IntsAttribute, Ints: []int64{3, 0}}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "invalid_pads_length",
				attrs:   []graph.Attribute{{Name: "pads", Kind: graph.IntsAttribute, Ints: []int64{1, 1}}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "negative_pads",
				attrs:   []graph.Attribute{{Name: "pads", Kind: graph.IntsAttribute, Ints: []int64{1, -1, 1, 1}}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "invalid_ceil_mode",
				attrs:   []graph.Attribute{{Name: "ceil_mode", Kind: graph.IntAttribute, Int: 2}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "invalid_count_include_pad",
				attrs:   []graph.Attribute{{Name: "count_include_pad", Kind: graph.IntAttribute, Int: -1}},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:    "unsupported_storage_order",
				attrs:   []graph.Attribute{{Name: "storage_order", Kind: graph.IntAttribute, Int: 1}},
				wantErr: graph.ErrUnsupported,
			},
			{
				name:    "unsupported_training_mode",
				attrs:   []graph.Attribute{{Name: "training_mode", Kind: graph.IntAttribute, Int: 1}},
				wantErr: graph.ErrUnsupported,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				var cfg CNNConfig
				err := cfg.parse(graph.Node{Attributes: tt.attrs})
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("parse() err = %v, want %v", err, tt.wantErr)
				}
			})
		}
	})

	t.Run("shape_branches", func(t *testing.T) {
		cfg := CNNConfig{
			AutoPad: "NOTSET",
			Conv:    tensor.Conv2DConfig{Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}, Groups: 1},
			Pool:    tensor.Pool2DConfig{Kernel: [2]int64{3, 3}, Strides: [2]int64{1, 1}, Dilations: [2]int64{1, 1}},
		}

		if _, _, _, err := cfg.Shape("BatchNormalization", [][]int64{{2, 3, 4}}); !errors.Is(err, graph.ErrUnsupported) {
			t.Fatalf("expected BN rank error, got %v", err)
		}

		if _, _, _, err := cfg.Shape("BatchNormalization", [][]int64{{2, 3}, {4}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected BN param error, got %v", err)
		}

		if shape, _, _, err := cfg.Shape("BatchNormalization", [][]int64{{2, 3}, {3}, {3}, {3}, {3}}); err != nil || !slices.Equal(shape, []int64{2, 3}) {
			t.Fatalf("BN valid = (%v, %v), want ([2 3], nil)", shape, err)
		}

		if _, _, _, err := cfg.Shape("Conv", [][]int64{{1, 3}}); !errors.Is(err, graph.ErrUnsupported) {
			t.Fatalf("expected Conv rank error, got %v", err)
		}

		if _, _, _, err := cfg.Shape("MaxPool", [][]int64{{1, 3, 4}}); !errors.Is(err, graph.ErrUnsupported) {
			t.Fatalf("expected MaxPool rank error, got %v", err)
		}

		if shape, _, _, err := cfg.Shape("GlobalAveragePool", [][]int64{{1, 3, 4, 4}}); err != nil || !slices.Equal(shape, []int64{1, 3, 1, 1}) {
			t.Fatalf("GAP = (%v, %v), want ([1 3 1 1], nil)", shape, err)
		}

		if _, _, _, err := cfg.Shape("Conv", [][]int64{{1, 3, 4, 4}, {2, 3, 3}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected Conv weights rank error, got %v", err)
		}

		cfgMismatch := cfg
		cfgMismatch.KernelSet = true
		if _, _, _, err := cfgMismatch.Shape("Conv", [][]int64{{1, 3, 4, 4}, {2, 3, 2, 2}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected kernel_shape mismatch error, got %v", err)
		}

		if _, _, _, err := cfg.Shape("Conv", [][]int64{{1, 3, 4, 4}, {2, 3, 3, 3}, {5}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected Conv bias error, got %v", err)
		}

		cfgBadPad := cfg
		cfgBadPad.AutoPad = "SAME_UPPER"
		cfgBadPad.Conv.Dilations = [2]int64{math.MaxInt64, 1}
		if _, _, _, err := cfgBadPad.Shape("MaxPool", [][]int64{{1, 3, 4, 4}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected Pads error, got %v", err)
		}

		shape, _, _, err := cfg.Shape("Conv", [][]int64{{1, 3, 5, 5}, {2, 3, 3, 3}, {2}})
		if err != nil || !slices.Equal(shape, []int64{1, 2, 3, 3}) {
			t.Fatalf("Conv valid = (%v, %v), want ([1 2 3 3], nil)", shape, err)
		}

		var cfg1D CNNConfig
		err = cfg1D.parse(graph.Node{
			Operator: "Conv",
			Attributes: []graph.Attribute{
				{Name: "kernel_shape", Kind: graph.IntsAttribute, Ints: []int64{3}},
				{Name: "strides", Kind: graph.IntsAttribute, Ints: []int64{2}},
				{Name: "pads", Kind: graph.IntsAttribute, Ints: []int64{1, 1}},
				{Name: "dilations", Kind: graph.IntsAttribute, Ints: []int64{1}},
			},
		})
		if err != nil {
			t.Fatalf("Conv 1D parse() err = %v", err)
		}

		shape1D, _, _, err := cfg1D.Shape("Conv", [][]int64{{1, 3, 10}, {4, 3, 3}, {4}})
		if err != nil || !slices.Equal(shape1D, []int64{1, 4, 5}) {
			t.Fatalf("Conv 1D valid = (%v, %v), want ([1 4 5], nil)", shape1D, err)
		}

		if _, _, _, err = cfg1D.Shape("Conv", [][]int64{{1, 3, 10, 10}, {4, 3, 3, 3}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected 1D/2D conflict error, got %v", err)
		}

		var mixedCfg CNNConfig
		err = mixedCfg.parse(graph.Node{
			Operator: "Conv",
			Attributes: []graph.Attribute{
				{Name: "strides", Kind: graph.IntsAttribute, Ints: []int64{1}},
				{Name: "pads", Kind: graph.IntsAttribute, Ints: []int64{1, 1, 1, 1}},
			},
		})
		if !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected mixed 1D/2D attribute error, got %v", err)
		}
	})
}

func Test_CNNPlanner_CompilePaths(t *testing.T) {
	registry := planRegistry(t)

	type testcase struct {
		name     string
		opset    int64
		op       string
		inputs   []*onnxpb.ValueInfoProto
		outputs  []*onnxpb.ValueInfoProto
		nodeIn   []string
		nodeOut  []string
		attrs    []*onnxpb.AttributeProto
		wantDims []graph.Dimension
		wantErr  error
	}

	tests := []testcase{
		{
			name:    "maxpool_two_outputs_unsupported",
			opset:   12,
			op:      "MaxPool",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 1, 4, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1), untypedOutputInfo("idx", 7)},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y", "idx"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "maxpool_non4d_unsupported",
			opset:   12,
			op:      "MaxPool",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4, 4)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}}},
			wantErr: graph.ErrUnsupported,
		},
		{
			name:    "conv_invalid_weight_rank",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w", 1, 2, 3, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "conv_effective_kernel_overflow",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w", 1, 2, 3, 3, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("dilations"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{math.MaxInt64, 1}}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "conv_group_channel_mismatch",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w", 1, 2, 3, 1, 1)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "conv_weight_group_mismatch",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4, 4, 4), planInfo("w", 1, 3, 2, 1, 1)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "conv_kernel_shape_mismatch",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w", 1, 2, 3, 3, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2, 2}}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "conv_input_weight_channels_mismatch",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 4, 4, 4), planInfo("w", 1, 2, 3, 1, 1)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "conv_bias_mismatch",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w", 1, 2, 3, 1, 1), planInfo("b", 1, 5)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w", "b"},
			nodeOut: []string{"y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "conv_unknown_weights_with_kernel_shape",
			opset:    13,
			op:       "Conv",
			inputs:   []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 3, 4, 4), planInfo("w_raw", 1, 2, 3, 3, 3), dynamicPlanInfo("dyn", 7, unknownDim())},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x", "w"},
			nodeOut:  []string{"y"},
			attrs:    []*onnxpb.AttributeProto{{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{3, 3}}},
			wantDims: []graph.Dimension{fixed(1), {}, fixed(2), fixed(2)},
		},
		{
			name:    "conv_spatial_geometry_error",
			opset:   13,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 0, 3, 1<<30, 4), planInfo("w", 1, 2, 3, 3, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w"},
			nodeOut: []string{"y"},
			attrs:   []*onnxpb.AttributeProto{{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1 << 62, 0, (1 << 62) - 1, 0}}},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:    "average_pool_kernel_area_overflow",
			opset:   13,
			op:      "AveragePool",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x", 1, 1, 1, 1, 1)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x"},
			nodeOut: []string{"y"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("kernel_shape"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1 << 32, 1 << 32}},
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1 << 32, 1 << 32, 0, 0}},
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{math.MaxInt64, math.MaxInt64}},
			},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "global_average_pool_symbolic",
			opset:    13,
			op:       "GlobalAveragePool",
			inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("N"), fixedDim(3), symDim("H"), symDim("W"))},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x"},
			nodeOut:  []string{"y"},
			wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "N"}, fixed(3), fixed(1), fixed(1)},
		},
		{
			name:    "batchnorm_unknown_input_mismatch_params",
			opset:   15,
			op:      "BatchNormalization",
			inputs:  []*onnxpb.ValueInfoProto{planInfo("x_raw", 1, 2, 3), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("s", 1, 3), planInfo("b", 1, 4), planInfo("m", 1, 3), planInfo("v", 1, 3)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "s", "b", "m", "v"},
			nodeOut: []string{"y"},
			wantErr: graph.ErrInvalidModel,
		},
		{
			name:     "batchnorm_symbolic_channels_with_valid_params",
			opset:    15,
			op:       "BatchNormalization",
			inputs:   []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, fixedDim(2), symDim("C")), planInfo("s", 1, 3), planInfo("b_raw", 1, 3), dynamicPlanInfo("dyn", 7, unknownDim()), planInfo("m", 1, 3), planInfo("v", 1, 3)},
			outputs:  []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:   []string{"x", "s", "b", "m", "v"},
			nodeOut:  []string{"y"},
			wantDims: []graph.Dimension{fixed(2), {Kind: graph.SymbolicDimension, Symbol: "C"}},
		},
		{
			name:    "conv1d_stride2_pad1_symbolic_batch",
			opset:   14,
			op:      "Conv",
			inputs:  []*onnxpb.ValueInfoProto{dynamicPlanInfo("x", 1, symDim("B"), fixedDim(4), fixedDim(10)), planInfo("w", 1, 6, 2, 3), planInfo("b", 1, 6)},
			outputs: []*onnxpb.ValueInfoProto{untypedOutputInfo("y", 1)},
			nodeIn:  []string{"x", "w", "b"},
			nodeOut: []string{"y"},
			attrs: []*onnxpb.AttributeProto{
				{Name: proto.String("strides"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{2}},
				{Name: proto.String("pads"), Type: onnxpb.AttributeProto_INTS.Enum(), Ints: []int64{1, 1}},
				{Name: proto.String("group"), Type: onnxpb.AttributeProto_INT.Enum(), I: proto.Int64(2)},
			},
			wantDims: []graph.Dimension{{Kind: graph.SymbolicDimension, Symbol: "B"}, fixed(6), fixed(5)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var nodes []*onnxpb.NodeProto
			for _, in := range tt.inputs {
				name := in.GetName()
				if len(name) > 4 && name[len(name)-4:] == "_raw" {
					outName := name[:len(name)-4]
					nodes = append(nodes, &onnxpb.NodeProto{
						Name:   proto.String("mk_" + outName),
						OpType: proto.String("Reshape"),
						Input:  []string{name, "dyn"},
						Output: []string{outName},
					})
				}
			}

			nodes = append(nodes, &onnxpb.NodeProto{
				Name:      proto.String("cnn"),
				OpType:    proto.String(tt.op),
				Input:     tt.nodeIn,
				Output:    tt.nodeOut,
				Attribute: tt.attrs,
			})

			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(8),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("cnn_" + tt.name),
					Input:  tt.inputs,
					Output: tt.outputs,
					Node:   nodes,
				},
			}

			plan, err := Compile(context.Background(), builtGraph(t, wire), registry, Limits{})
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("Compile() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil {
				t.Fatalf("Compile() err = %v", err)
			}

			out := plan.Values()[plan.Steps()[len(plan.Steps())-1].Outputs[0]].Info
			if tt.wantDims != nil && (!out.ShapeKnown || !slices.Equal(out.Dimensions, tt.wantDims)) {
				t.Fatalf("out = (%v, %+v), want (true, %+v)", out.ShapeKnown, out.Dimensions, tt.wantDims)
			}
		})
	}
}
