package onnx

import (
	"context"
	"errors"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/onnxpb"
	"google.golang.org/protobuf/proto"
)

func TestResizeOperatorModesAndTransforms(t *testing.T) {
	type testcase struct {
		name         string
		opset        int64
		xShape       []int64
		xVals        []float32
		roi          *Tensor
		scales       *Tensor
		sizes        *Tensor
		constScales  []float32
		constSizes   []int64
		attrs        []*onnxpb.AttributeProto
		wantShape    []int64
		wantVals     []float32
		tol          float64
		dynamicInput bool
	}

	tests := []testcase{
		{
			name:        "1d_nearest_half_pixel_round_prefer_floor",
			opset:       13,
			xShape:      []int64{4},
			xVals:       []float32{10, 20, 30, 40},
			constScales: []float32{0.5},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				strAttr("coordinate_transformation_mode", "half_pixel"),
				strAttr("nearest_mode", "round_prefer_floor"),
			},
			wantShape: []int64{2},
			wantVals:  []float32{10, 30},
		},
		{
			name:        "1d_nearest_half_pixel_round_prefer_ceil",
			opset:       13,
			xShape:      []int64{4},
			xVals:       []float32{10, 20, 30, 40},
			constScales: []float32{0.5},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				strAttr("coordinate_transformation_mode", "half_pixel"),
				strAttr("nearest_mode", "round_prefer_ceil"),
			},
			wantShape: []int64{2},
			wantVals:  []float32{20, 40},
		},
		{
			name:       "1d_nearest_align_corners_floor",
			opset:      11,
			xShape:     []int64{3},
			xVals:      []float32{10, 20, 30},
			roi:        floatTensor(t, []int64{0}, nil),
			constSizes: []int64{4},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				strAttr("coordinate_transformation_mode", "align_corners"),
				strAttr("nearest_mode", "floor"),
			},
			wantShape: []int64{4},
			wantVals:  []float32{10, 10, 20, 30},
		},
		{
			name:       "1d_nearest_align_corners_ceil",
			opset:      11,
			xShape:     []int64{3},
			xVals:      []float32{10, 20, 30},
			roi:        floatTensor(t, []int64{0}, nil),
			constSizes: []int64{4},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				strAttr("coordinate_transformation_mode", "align_corners"),
				strAttr("nearest_mode", "ceil"),
			},
			wantShape: []int64{4},
			wantVals:  []float32{10, 20, 30, 30},
		},
		{
			name:        "1d_nearest_tf_half_pixel_for_nn_floor",
			opset:       11,
			xShape:      []int64{4},
			xVals:       []float32{10, 20, 30, 40},
			constScales: []float32{0.5},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				strAttr("coordinate_transformation_mode", "tf_half_pixel_for_nn"),
				strAttr("nearest_mode", "floor"),
			},
			wantShape: []int64{2},
			wantVals:  []float32{20, 40},
		},
		{
			name:        "1d_linear_half_pixel_upsample",
			opset:       13,
			xShape:      []int64{4},
			xVals:       []float32{1, 2, 3, 4},
			constScales: []float32{2.0},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "half_pixel"),
			},
			wantShape: []int64{8},
			wantVals:  []float32{1, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4},
			tol:       1e-6,
		},
		{
			name:        "1d_linear_asymmetric_upsample",
			opset:       13,
			xShape:      []int64{4},
			xVals:       []float32{1, 2, 3, 4},
			constScales: []float32{2.0},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "asymmetric"),
			},
			wantShape: []int64{8},
			wantVals:  []float32{1, 1.5, 2, 2.5, 3, 3.5, 4, 4},
			tol:       1e-6,
		},
		{
			name:       "1d_linear_align_corners_sizes",
			opset:      17,
			xShape:     []int64{2},
			xVals:      []float32{1, 3},
			scales:     floatTensor(t, []int64{0}, nil),
			constSizes: []int64{3},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "align_corners"),
			},
			wantShape: []int64{3},
			wantVals:  []float32{1, 2, 3},
			tol:       1e-6,
		},
		{
			name:       "1d_linear_pytorch_half_pixel_len1",
			opset:      13,
			xShape:     []int64{3},
			xVals:      []float32{10, 20, 30},
			constSizes: []int64{1},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "pytorch_half_pixel"),
			},
			wantShape: []int64{1},
			wantVals:  []float32{10},
			tol:       1e-6,
		},
		{
			name:        "1d_linear_half_pixel_symmetric_downsample",
			opset:       19,
			xShape:      []int64{4},
			xVals:       []float32{1, 2, 3, 4},
			constScales: []float32{0.6},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "half_pixel_symmetric"),
			},
			wantShape: []int64{2},
			wantVals:  []float32{5.0 / 3.0, 10.0 / 3.0},
			tol:       1e-5,
		},
		{
			name:        "4d_nchw_bilinear_align_corners_scales",
			opset:       13,
			xShape:      []int64{1, 1, 2, 2},
			xVals:       []float32{1, 2, 3, 4},
			constScales: []float32{1, 1, 2, 2},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "align_corners"),
			},
			wantShape: []int64{1, 1, 4, 4},
			wantVals: []float32{
				1, 4.0 / 3.0, 5.0 / 3.0, 2,
				5.0 / 3.0, 2, 7.0 / 3.0, 8.0 / 3.0,
				7.0 / 3.0, 8.0 / 3.0, 3, 10.0 / 3.0,
				3, 10.0 / 3.0, 11.0 / 3.0, 4,
			},
			tol: 1e-5,
		},
		{
			name:       "3d_trilinear_align_corners_sizes",
			opset:      13,
			xShape:     []int64{2, 2, 2},
			xVals:      []float32{0, 1, 2, 3, 4, 5, 6, 7},
			constSizes: []int64{3, 3, 3},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "align_corners"),
			},
			wantShape: []int64{3, 3, 3},
			wantVals: []float32{
				0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3,
				2, 2.5, 3, 3, 3.5, 4, 4, 4.5, 5,
				4, 4.5, 5, 5, 5.5, 6, 6, 6.5, 7,
			},
			tol: 1e-5,
		},
		{
			name:       "opset18_axes_reversed_spatial_sizes",
			opset:      18,
			xShape:     []int64{1, 2, 2, 4},
			xVals:      []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			constSizes: []int64{2, 1},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				intsAttr("axes", []int64{3, 2}),
			},
			wantShape: []int64{1, 2, 1, 2},
			wantVals:  []float32{1, 3, 9, 11},
		},
		{
			name:        "opset21_negative_axis_scales",
			opset:       21,
			xShape:      []int64{2, 4},
			xVals:       []float32{1, 2, 3, 4, 5, 6, 7, 8},
			constScales: []float32{0.5},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				intsAttr("axes", []int64{-1}),
			},
			wantShape: []int64{2, 2},
			wantVals:  []float32{1, 3, 5, 7},
		},
		{
			name:       "opset18_keep_aspect_ratio_not_larger",
			opset:      18,
			xShape:     []int64{1, 1, 2, 4},
			xVals:      []float32{1, 2, 3, 4, 5, 6, 7, 8},
			constSizes: []int64{4, 4},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				intsAttr("axes", []int64{2, 3}),
				strAttr("keep_aspect_ratio_policy", "not_larger"),
			},
			wantShape: []int64{1, 1, 2, 4},
			wantVals:  []float32{1, 2, 3, 4, 5, 6, 7, 8},
		},
		{
			name:       "opset19_keep_aspect_ratio_not_smaller",
			opset:      19,
			xShape:     []int64{1, 1, 2, 4},
			xVals:      []float32{1, 2, 3, 4, 5, 6, 7, 8},
			constSizes: []int64{4, 4},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				intsAttr("axes", []int64{2, 3}),
				strAttr("keep_aspect_ratio_policy", "not_smaller"),
			},
			wantShape: []int64{1, 1, 4, 8},
			wantVals: []float32{
				1, 1, 2, 2, 3, 3, 4, 4,
				1, 1, 2, 2, 3, 3, 4, 4,
				5, 5, 6, 6, 7, 7, 8, 8,
				5, 5, 6, 6, 7, 7, 8, 8,
			},
		},
		{
			name:       "opset21_keep_aspect_ratio_stretch_explicit",
			opset:      21,
			xShape:     []int64{1, 1, 2, 4},
			xVals:      []float32{1, 2, 3, 4, 5, 6, 7, 8},
			constSizes: []int64{1, 2},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				intsAttr("axes", []int64{2, 3}),
				strAttr("keep_aspect_ratio_policy", "stretch"),
			},
			wantShape: []int64{1, 1, 1, 2},
			wantVals:  []float32{1, 3},
		},
		{
			name:         "dynamic_runtime_scales_2d",
			opset:        19,
			xShape:       []int64{2, 2},
			xVals:        []float32{1, 2, 3, 4},
			scales:       floatTensor(t, []int64{2}, []float32{2, 2}),
			dynamicInput: true,
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "align_corners"),
			},
			wantShape: []int64{4, 4},
			wantVals: []float32{
				1, 4.0 / 3.0, 5.0 / 3.0, 2,
				5.0 / 3.0, 2, 7.0 / 3.0, 8.0 / 3.0,
				7.0 / 3.0, 8.0 / 3.0, 3, 10.0 / 3.0,
				3, 10.0 / 3.0, 11.0 / 3.0, 4,
			},
			tol: 1e-5,
		},
		{
			name:         "dynamic_runtime_sizes_with_empty_scales_tensor",
			opset:        19,
			xShape:       []int64{1, 1, 2, 4},
			xVals:        []float32{1, 2, 3, 4, 5, 6, 7, 8},
			scales:       floatTensor(t, []int64{0}, nil),
			sizes:        intTensor(t, []int64{4}, []int64{1, 1, 1, 2}),
			dynamicInput: true,
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
			},
			wantShape: []int64{1, 1, 1, 2},
			wantVals:  []float32{1, 3},
		},
		{
			name:        "empty_tensor_dimension_preserved",
			opset:       13,
			xShape:      []int64{0, 2},
			xVals:       nil,
			constScales: []float32{1, 2},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
			},
			wantShape: []int64{0, 4},
			wantVals:  []float32{},
		},
		{
			name:        "cubic_coeff_and_extrapolation_ignored_when_non_cubic",
			opset:       13,
			xShape:      []int64{2},
			xVals:       []float32{10, 20},
			constScales: []float32{2},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "nearest"),
				floatAttr("cubic_coeff_a", -0.5),
				floatAttr("extrapolation_value", 99.0),
			},
			wantShape: []int64{4},
			wantVals:  []float32{10, 10, 20, 20},
		},
		{
			name:       "linear_exact_grid_ignores_nan_neighbor",
			opset:      13,
			xShape:     []int64{3},
			xVals:      []float32{10, float32(math.NaN()), 30},
			constSizes: []int64{3},
			attrs: []*onnxpb.AttributeProto{
				strAttr("mode", "linear"),
				strAttr("coordinate_transformation_mode", "align_corners"),
			},
			wantShape: []int64{3},
			wantVals:  []float32{10, float32(math.NaN()), 30},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := buildResizeTestModel(tt.opset, tt.xShape, tt.roi != nil, tt.scales != nil || tt.constScales != nil, tt.sizes != nil || tt.constSizes != nil, tt.constScales, tt.constSizes, tt.attrs, tt.dynamicInput)
			model := loadedModel(t, modelBytes(t, wire), Options{})
			sess := modelSession(t, model)

			feed := map[string]*Tensor{
				"x": floatTensor(t, tt.xShape, tt.xVals),
			}
			if tt.roi != nil {
				feed["roi"] = tt.roi
			}

			if tt.scales != nil {
				feed["scales"] = tt.scales
			}

			if tt.sizes != nil {
				feed["sizes"] = tt.sizes
			}

			out, err := sess.Run(context.Background(), feed, RunOptions{})
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			if tt.tol > 0 {
				if !slices.Equal(out[0].Tensor.Shape(), tt.wantShape) {
					t.Fatalf("shape = %v, want %v", out[0].Tensor.Shape(), tt.wantShape)
				}

				assertFloat32Close(t, tt.name, out[0].Tensor, tt.wantVals, tt.tol)
			} else {
				assertFloats(t, out[0].Tensor, tt.wantShape, tt.wantVals)
			}
		})
	}
}

func TestResizeShapeInferenceAndConstantFolding(t *testing.T) {
	t.Run("dynamic_batch_preserved_with_axes_2_3", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(9),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(19)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("resize_dynamic_batch"),
				Input: []*onnxpb.ValueInfoProto{
					tensorValueInfoDynamicProto("x", onnxpb.TensorProto_FLOAT, []string{"batch", "2", "2", "4"}),
				},
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoDynamicProto("y", onnxpb.TensorProto_FLOAT, []string{"batch", "2", "4", "8"}),
				},
				Initializer: []*onnxpb.TensorProto{
					{Name: proto.String("scales"), DataType: proto.Int32(1), Dims: []int64{2}, FloatData: []float32{2, 2}},
				},
				Node: []*onnxpb.NodeProto{{
					OpType: proto.String("Resize"),
					Input:  []string{"x", "", "scales"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						strAttr("mode", "nearest"),
						intsAttr("axes", []int64{2, 3}),
					},
				}},
			},
		}
		model := loadedModel(t, modelBytes(t, wire), Options{})
		sess := modelSession(t, model)
		out, err := sess.Run(context.Background(), map[string]*Tensor{
			"x": floatTensor(t, []int64{3, 2, 2, 4}, deterministicFloats(3*2*2*4, 71)),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		if !slices.Equal(out[0].Tensor.Shape(), []int64{3, 2, 4, 8}) {
			t.Fatalf("shape = %v, want [3 2 4 8]", out[0].Tensor.Shape())
		}
	})

	t.Run("constant_folding", func(t *testing.T) {
		wire := &onnxpb.ModelProto{
			IrVersion:   proto.Int64(8),
			OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(13)}},
			Graph: &onnxpb.GraphProto{
				Name: proto.String("resize_const_fold"),
				Output: []*onnxpb.ValueInfoProto{
					tensorValueInfoFixedProto("y", onnxpb.TensorProto_FLOAT, []int64{1, 1, 1, 2}),
				},
				Initializer: []*onnxpb.TensorProto{
					makeFloatInitializer("x", []int64{1, 1, 2, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8}),
					makeFloatInitializer("scales", []int64{4}, []float32{1, 1, 0.5, 0.5}),
				},
				Node: []*onnxpb.NodeProto{{
					OpType: proto.String("Resize"),
					Input:  []string{"x", "", "scales"},
					Output: []string{"y"},
					Attribute: []*onnxpb.AttributeProto{
						strAttr("mode", "nearest"),
					},
				}},
			},
		}
		model := loadedModel(t, modelBytes(t, wire), Options{})
		if len(model.plan.steps) != 1 || model.plan.steps[0].Operator != "Constant" {
			t.Fatalf("Resize not constant-folded: %+v", model.plan.steps)
		}

		sess := modelSession(t, model)
		out, err := sess.Run(context.Background(), nil, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, out[0].Tensor, []int64{1, 1, 1, 2}, []float32{1, 3})
	})

	t.Run("corpus_test_resize_downsample_scales_nearest", func(t *testing.T) {
		data, err := os.ReadFile("testdata/corpus/models/test_resize_downsample_scales_nearest.onnx")
		if err != nil {
			t.Fatal(err)
		}

		model := loadedModel(t, data, Options{})
		sess := modelSession(t, model)
		out, err := sess.Run(context.Background(), map[string]*Tensor{
			"X":      floatTensor(t, []int64{1, 1, 2, 4}, []float32{1, 2, 3, 4, 5, 6, 7, 8}),
			"scales": floatTensor(t, []int64{4}, []float32{1, 1, 0.6, 0.6}),
		}, RunOptions{})
		if err != nil {
			t.Fatal(err)
		}

		assertFloats(t, out[0].Tensor, []int64{1, 1, 1, 2}, []float32{1, 3})
	})
}

func TestResizeInvalidInputsAndAttributes(t *testing.T) {
	type errCase struct {
		name      string
		opset     int64
		inputs    []string
		inProtos  []*onnxpb.ValueInfoProto
		inits     []*onnxpb.TensorProto
		attrs     []*onnxpb.AttributeProto
		wantErr   error
		runtimeIn map[string]*Tensor
	}

	tests := []errCase{
		{
			name:     "both_scales_and_sizes_nonempty",
			opset:    13,
			inputs:   []string{"x", "", "scales", "sizes"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{2}, []float32{1, 1}),
				{Name: proto.String("sizes"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, 2}},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "neither_scales_nor_sizes",
			opset:    13,
			inputs:   []string{"x", ""},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			wantErr:  ErrInvalidModel,
		},
		{
			name:     "negative_sizes_static",
			opset:    13,
			inputs:   []string{"x", "", "", "sizes"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				{Name: proto.String("sizes"), DataType: proto.Int32(7), Dims: []int64{2}, Int64Data: []int64{2, -1}},
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "zero_or_negative_scale_static",
			opset:    13,
			inputs:   []string{"x", "", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{2}, []float32{1, 0}),
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "unsupported_antialias_1",
			opset:    18,
			inputs:   []string{"x", "", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{2}, []float32{1, 1}),
			},
			attrs:   []*onnxpb.AttributeProto{m3Attribute("antialias", 1)},
			wantErr: ErrUnsupported,
		},
		{
			name:     "unsupported_exclude_outside_1",
			opset:    13,
			inputs:   []string{"x", "", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{2}, []float32{1, 1}),
			},
			attrs:   []*onnxpb.AttributeProto{m3Attribute("exclude_outside", 1)},
			wantErr: ErrUnsupported,
		},
		{
			name:     "unsupported_tf_crop_and_resize",
			opset:    13,
			inputs:   []string{"x", "roi", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("roi", []int64{4}, []float32{0, 0, 1, 1}),
				makeFloatInitializer("scales", []int64{2}, []float32{1, 1}),
			},
			attrs:   []*onnxpb.AttributeProto{strAttr("coordinate_transformation_mode", "tf_crop_and_resize")},
			wantErr: ErrUnsupported,
		},
		{
			name:     "nonempty_roi_without_tf_crop_and_resize",
			opset:    13,
			inputs:   []string{"x", "roi", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("roi", []int64{4}, []float32{0, 0, 1, 1}),
				makeFloatInitializer("scales", []int64{2}, []float32{1, 1}),
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "axes_attr_unsupported_before_opset18",
			opset:    17,
			inputs:   []string{"x", "", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{1}, []float32{2}),
			},
			attrs:   []*onnxpb.AttributeProto{intsAttr("axes", []int64{1})},
			wantErr: ErrUnsupported,
		},
		{
			name:     "duplicate_axes",
			opset:    19,
			inputs:   []string{"x", "", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{2}, []float32{1, 1}),
			},
			attrs:   []*onnxpb.AttributeProto{intsAttr("axes", []int64{1, -1})},
			wantErr: ErrInvalidModel,
		},
		{
			name:     "rank0_input_rejected",
			opset:    13,
			inputs:   []string{"x", "", "scales"},
			inProtos: []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{})},
			inits: []*onnxpb.TensorProto{
				makeFloatInitializer("scales", []int64{1}, []float32{1}),
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:   "runtime_negative_sizes",
			opset:  19,
			inputs: []string{"x", "", "", "sizes"},
			inProtos: []*onnxpb.ValueInfoProto{
				tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2}),
				tensorValueInfoDynamicProto("sizes", onnxpb.TensorProto_INT64, []string{"k"}),
			},
			runtimeIn: map[string]*Tensor{
				"x":     floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
				"sizes": intTensor(t, []int64{2}, []int64{2, -3}),
			},
			wantErr: ErrInvalidModel,
		},
		{
			name:   "runtime_both_scales_and_sizes_nonempty",
			opset:  19,
			inputs: []string{"x", "", "scales", "sizes"},
			inProtos: []*onnxpb.ValueInfoProto{
				tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{2, 2}),
				tensorValueInfoDynamicProto("scales", onnxpb.TensorProto_FLOAT, []string{"k1"}),
				tensorValueInfoDynamicProto("sizes", onnxpb.TensorProto_INT64, []string{"k2"}),
			},
			runtimeIn: map[string]*Tensor{
				"x":      floatTensor(t, []int64{2, 2}, []float32{1, 2, 3, 4}),
				"scales": floatTensor(t, []int64{2}, []float32{1, 1}),
				"sizes":  intTensor(t, []int64{2}, []int64{2, 2}),
			},
			wantErr: ErrInvalidModel,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(tt.opset)}},
				Graph: &onnxpb.GraphProto{
					Name:        proto.String("resize_err"),
					Input:       tt.inProtos,
					Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
					Initializer: tt.inits,
					Node: []*onnxpb.NodeProto{{
						OpType:    proto.String("Resize"),
						Input:     tt.inputs,
						Output:    []string{"y"},
						Attribute: tt.attrs,
					}},
				},
			}

			if tt.runtimeIn == nil {
				model, err := LoadBytes(context.Background(), modelBytes(t, wire), Options{})
				if model != nil || !errors.Is(err, tt.wantErr) {
					t.Fatalf("LoadBytes() = %v, %v; want %v", model, err, tt.wantErr)
				}

				return
			}

			model := loadedModel(t, modelBytes(t, wire), Options{})
			sess := modelSession(t, model)
			out, err := sess.Run(context.Background(), tt.runtimeIn, RunOptions{})
			if out != nil || !errors.Is(err, tt.wantErr) {
				t.Fatalf("Run() = %v, %v; want %v", out, err, tt.wantErr)
			}
		})
	}
}

func buildResizeTestModel(
	opset int64,
	xShape []int64,
	hasROIInput bool,
	hasScalesInput bool,
	hasSizesInput bool,
	constScales []float32,
	constSizes []int64,
	attrs []*onnxpb.AttributeProto,
	dynamicInput bool,
) (wire *onnxpb.ModelProto) {
	inputs := []*onnxpb.ValueInfoProto{
		tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, xShape),
	}

	var (
		inits     []*onnxpb.TensorProto
		nodeIns   []string
		scalesStr string
		sizesStr  string
		roiStr    string
	)

	nodeIns = append(nodeIns, "x")
	if hasROIInput {
		roiStr = "roi"
		inputs = append(inputs, makeONNX12ValueInfo("roi", 1, []int64{0}, false))
		setDynamicRank(inputs[len(inputs)-1], 1)
	}

	if hasScalesInput {
		scalesStr = "scales"
		if constScales != nil {
			inits = append(inits, makeFloatInitializer("scales", []int64{int64(len(constScales))}, constScales))
		} else {
			vi := makeONNX12ValueInfo("scales", 1, nil, false)
			setDynamicRank(vi, 1)
			inputs = append(inputs, vi)
		}
	}

	if hasSizesInput {
		sizesStr = "sizes"
		if constSizes != nil {
			inits = append(inits, &onnxpb.TensorProto{
				Name:      proto.String("sizes"),
				DataType:  proto.Int32(7),
				Dims:      []int64{int64(len(constSizes))},
				Int64Data: constSizes,
			})
		} else {
			vi := makeONNX12ValueInfo("sizes", 7, nil, false)
			setDynamicRank(vi, 1)
			inputs = append(inputs, vi)
		}
	}

	if hasSizesInput {
		nodeIns = append(nodeIns, roiStr, scalesStr, sizesStr)
	} else {
		nodeIns = append(nodeIns, roiStr, scalesStr)
	}

	if dynamicInput {
		inputs[0] = makeONNX12ValueInfo("x", 1, nil, false)
		setDynamicRank(inputs[0], len(xShape))
	}

	return &onnxpb.ModelProto{
		IrVersion:   proto.Int64(9),
		OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(opset)}},
		Graph: &onnxpb.GraphProto{
			Name:        proto.String("resize_test"),
			Input:       inputs,
			Output:      []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", 1, nil, false)},
			Initializer: inits,
			Node: []*onnxpb.NodeProto{{
				OpType:    proto.String("Resize"),
				Input:     nodeIns,
				Output:    []string{"y"},
				Attribute: attrs,
			}},
		},
	}
}

func strAttr(name, value string) (out *onnxpb.AttributeProto) {
	return &onnxpb.AttributeProto{
		Name: proto.String(name),
		Type: onnxpb.AttributeProto_STRING.Enum(),
		S:    []byte(value),
	}
}

func floatAttr(name string, value float32) (out *onnxpb.AttributeProto) {
	return &onnxpb.AttributeProto{
		Name: proto.String(name),
		Type: onnxpb.AttributeProto_FLOAT.Enum(),
		F:    proto.Float32(value),
	}
}

func intsAttr(name string, values []int64) (out *onnxpb.AttributeProto) {
	return &onnxpb.AttributeProto{
		Name: proto.String(name),
		Type: onnxpb.AttributeProto_INTS.Enum(),
		Ints: values,
	}
}

func tensorValueInfoDynamicProto(name string, elemType onnxpb.TensorProto_DataType, dims []string) (out *onnxpb.ValueInfoProto) {
	shapeDims := make([]*onnxpb.TensorShapeProto_Dimension, len(dims))
	for i, d := range dims {
		var val int64
		if _, err := parsePositiveInt64(d, &val); err == nil {
			shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimValue{DimValue: val},
			}
		} else {
			shapeDims[i] = &onnxpb.TensorShapeProto_Dimension{
				Value: &onnxpb.TensorShapeProto_Dimension_DimParam{DimParam: d},
			}
		}
	}

	return &onnxpb.ValueInfoProto{
		Name: proto.String(name),
		Type: &onnxpb.TypeProto{
			Value: &onnxpb.TypeProto_TensorType{
				TensorType: &onnxpb.TypeProto_Tensor{
					ElemType: proto.Int32(int32(elemType)),
					Shape:    &onnxpb.TensorShapeProto{Dim: shapeDims},
				},
			},
		},
	}
}

func parsePositiveInt64(s string, dst *int64) (ok bool, err error) {
	if s == "" {
		return false, graph.ErrInvalidModel
	}

	var val int64
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false, graph.ErrInvalidModel
		}

		val = val*10 + int64(s[i]-'0')
	}

	*dst = val
	return true, nil
}

func TestResizeCubicModes(t *testing.T) {
	cubic1DRef := func(in []float32, inLen, outLen int64, coordMode string, a float64, excludeOutside bool) []float32 {
		scale := float64(outLen) / float64(inLen)
		out := make([]float32, outLen)
		for y := int64(0); y < outLen; y++ {
			coord := transformResizeCoord(y, scale, inLen, outLen, coordMode)
			xInt := int64(math.Floor(coord))
			s := coord - float64(xInt)
			w := cubicKeysWeights(s, a)
			var (
				sum  float64
				wSum float64
			)

			for j := int64(0); j < 4; j++ {
				k := xInt - 1 + j
				if excludeOutside {
					if k < 0 || k >= inLen {
						continue
					}

					wSum += w[j]
					sum += w[j] * float64(in[k])
					continue
				}

				if k < 0 {
					k = 0
				} else if k >= inLen {
					k = inLen - 1
				}

				sum += w[j] * float64(in[k])
			}

			if excludeOutside && wSum != 0 {
				sum /= wSum
			}

			out[y] = float32(sum)
		}

		return out
	}

	in1D := []float32{1, 4, 2, 7}
	in2D := []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
		13, 14, 15, 16,
	}

	for _, tc := range []struct {
		name      string
		coordMode string
		coeffA    float32
	}{
		{"half_pixel_default_a", "half_pixel", -0.75},
		{"align_corners_default_a", "align_corners", -0.75},
		{"asymmetric_a_neg05", "asymmetric", -0.5},
		{"pytorch_half_pixel", "pytorch_half_pixel", -0.75},
		{"half_pixel_symmetric", "half_pixel_symmetric", -0.75},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wire := &onnxpb.ModelProto{
				IrVersion:   proto.Int64(9),
				OpsetImport: []*onnxpb.OperatorSetIdProto{{Domain: proto.String(""), Version: proto.Int64(14)}},
				Graph: &onnxpb.GraphProto{
					Name:   proto.String("resize_cubic_" + tc.name),
					Input:  []*onnxpb.ValueInfoProto{tensorValueInfoFixedProto("x", onnxpb.TensorProto_FLOAT, []int64{1, 1, 4, 4})},
					Output: []*onnxpb.ValueInfoProto{makeONNX12ValueInfo("y", int32(onnxpb.TensorProto_FLOAT), nil, false)},
					Initializer: []*onnxpb.TensorProto{
						{Name: proto.String("sizes"), DataType: proto.Int32(int32(onnxpb.TensorProto_INT64)), Dims: []int64{4}, Int64Data: []int64{1, 1, 6, 8}},
					},
					Node: []*onnxpb.NodeProto{{
						Name:   proto.String("resize"),
						OpType: proto.String("Resize"),
						Input:  []string{"x", "", "", "sizes"},
						Output: []string{"y"},
						Attribute: []*onnxpb.AttributeProto{
							strAttr("mode", "cubic"),
							strAttr("coordinate_transformation_mode", tc.coordMode),
							floatAttr("cubic_coeff_a", tc.coeffA),
						},
					}},
				},
			}

			sess := modelSession(t, loadedModel(t, modelBytes(t, wire), Options{}))
			outputs, err := sess.Run(context.Background(), map[string]*Tensor{
				"x": floatTensor(t, []int64{1, 1, 4, 4}, in2D),
			}, RunOptions{})
			if err != nil {
				t.Fatalf("Run() err = %v", err)
			}

			// Compute separable 1D-by-1D reference: W (4->8) then H (4->6).
			tmp := make([]float32, 4*8)
			for r := 0; r < 4; r++ {
				row := cubic1DRef(in2D[r*4:(r+1)*4], 4, 8, tc.coordMode, float64(tc.coeffA), false)
				copy(tmp[r*8:(r+1)*8], row)
			}

			want := make([]float32, 6*8)
			for c := 0; c < 8; c++ {
				colIn := []float32{tmp[0*8+c], tmp[1*8+c], tmp[2*8+c], tmp[3*8+c]}
				colOut := cubic1DRef(colIn, 4, 6, tc.coordMode, float64(tc.coeffA), false)
				for r := 0; r < 6; r++ {
					want[r*8+c] = colOut[r]
				}
			}

			got := outputs[0].Tensor
			if !slices.Equal(got.Shape(), []int64{1, 1, 6, 8}) {
				t.Fatalf("shape = %v, want [1 1 6 8]", got.Shape())
			}

			gotVals, err := got.Float32Values()
			if err != nil {
				t.Fatal(err)
			}

			for i := range want {
				if diff := math.Abs(float64(gotVals[i] - want[i])); diff > 1e-5 {
					t.Fatalf("index %d: got %g, want %g (diff=%g)", i, gotVals[i], want[i], diff)
				}
			}
		})
	}

	t.Run("exclude_outside_direct", func(t *testing.T) {
		got, err := resizeCubic(context.Background(), in1D, []int64{4}, []int64{8}, []float64{2.0}, []bool{true}, "half_pixel", -0.75, true, 8)
		if err != nil {
			t.Fatal(err)
		}

		want := cubic1DRef(in1D, 4, 8, "half_pixel", -0.75, true)
		for i := range want {
			if diff := math.Abs(float64(got[i] - want[i])); diff > 1e-6 {
				t.Fatalf("index %d: got %g, want %g", i, got[i], want[i])
			}
		}
	})
}
