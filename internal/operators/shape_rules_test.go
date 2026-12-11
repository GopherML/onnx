package operators

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/GopherML/onnx/internal/graph"
)

func TestResolveReshape(t *testing.T) {
	tests := []struct {
		name    string
		input   []int64
		target  []int64
		want    []int64
		invalid bool
	}{
		{"copy and infer", []int64{2, 3, 4}, []int64{0, -1}, []int64{2, 12}, false},
		{"scalar", []int64{1}, nil, nil, false},
		{"from scalar", nil, []int64{1, -1}, []int64{1, 1}, false},
		{"inferred zero", []int64{0, 3}, []int64{-1, 3}, []int64{0, 3}, false},
		{"copied zero", []int64{0, 3}, []int64{0, 3}, []int64{0, 3}, false},
		{"ambiguous zero", []int64{0, 3}, []int64{0, -1}, nil, true},
		{"multiple inference", []int64{2, 3}, []int64{-1, -1}, nil, true},
		{"negative", []int64{2, 3}, []int64{-2, 3}, nil, true},
		{"zero outside rank", []int64{2, 3}, []int64{1, 1, 0}, nil, true},
		{"fractional", []int64{2, 3}, []int64{-1, 4}, nil, true},
		{"wrong count", []int64{2, 3}, []int64{3, 3}, nil, true},
		{"overflow", []int64{2, 3}, []int64{1 << 62, 4}, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			shape, err := ResolveReshape(tt.input, tt.target)
			if tt.invalid {
				if !errors.Is(err, graph.ErrInvalidModel) {
					t.Fatalf("expected invalid shape: %v, %v", shape, err)
				}

				return
			}

			if err != nil || !slices.Equal(shape, tt.want) {
				t.Fatalf("shape: %v, %v; want %v", shape, err, tt.want)
			}
		})
	}
}

func Test_IsAxesInputReduce(t *testing.T) {
	tests := []struct {
		name      string
		operator  string
		schemaVer int64
		want      bool
	}{
		{name: "reducesum_11", operator: "ReduceSum", schemaVer: 11, want: false},
		{name: "reducesum_13", operator: "ReduceSum", schemaVer: 13, want: true},
		{name: "reducemean_13", operator: "ReduceMean", schemaVer: 13, want: false},
		{name: "reducemean_18", operator: "ReduceMean", schemaVer: 18, want: true},
		{name: "reducemax_13", operator: "ReduceMax", schemaVer: 13, want: false},
		{name: "reducemax_18", operator: "ReduceMax", schemaVer: 18, want: true},
		{name: "reducemin_18", operator: "ReduceMin", schemaVer: 18, want: true},
		{name: "other", operator: "Add", schemaVer: 18, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := IsAxesInputReduce(tt.operator, tt.schemaVer); got != tt.want {
				t.Fatalf("IsAxesInputReduce(%q, %d) = %t, want %t", tt.operator, tt.schemaVer, got, tt.want)
			}
		})
	}
}

func Test_ValidatePermutation(t *testing.T) {
	tests := []struct {
		name    string
		perm    []int64
		rank    int
		wantErr bool
	}{
		{name: "valid", perm: []int64{2, 0, 1}, rank: 3},
		{name: "length_mismatch", perm: []int64{0, 1}, rank: 3, wantErr: true},
		{name: "negative_axis", perm: []int64{-1, 1}, rank: 2, wantErr: true},
		{name: "out_of_range", perm: []int64{0, 2}, rank: 2, wantErr: true},
		{name: "duplicate", perm: []int64{1, 1}, rank: 2, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidatePermutation(tt.perm, tt.rank)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ValidatePermutation(%v, %d) err = %v, wantErr=%t", tt.perm, tt.rank, err, tt.wantErr)
			}
		})
	}
}

func Test_ValidateRawAxes(t *testing.T) {
	if err := validateRawAxes([]int64{0, -1, 2}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if err := validateRawAxes([]int64{1, 1}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected duplicate axis error, got %v", err)
	}
}

func Test_DimensionProduct(t *testing.T) {
	prod, err := dimensionProduct([]graph.Dimension{fixed(0), {Kind: graph.UnknownDimension}})
	if err != nil || prod != fixed(0) {
		t.Fatalf("zero product = (%v, %v), want (0, nil)", prod, err)
	}

	prod, err = dimensionProduct([]graph.Dimension{fixed(2), {Kind: graph.SymbolicDimension, Symbol: "N"}})
	if err != nil || prod != (graph.Dimension{}) {
		t.Fatalf("unknown product = (%v, %v), want (unknown, nil)", prod, err)
	}

	if _, err = dimensionProduct([]graph.Dimension{fixed(1 << 62), fixed(4)}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected overflow error, got %v", err)
	}
}

func Test_ShapeRange(t *testing.T) {
	tests := []struct {
		name  string
		step  Step
		rank  int
		start int
		end   int
	}{
		{name: "default_full", step: Step{}, rank: 4, start: 0, end: 4},
		{name: "negative_bounds", step: Step{ShapeStart: -3, ShapeEnd: -1, ShapeEndSet: true}, rank: 4, start: 1, end: 3},
		{name: "clamped_and_inverted", step: Step{ShapeStart: 3, ShapeEnd: 1, ShapeEndSet: true}, rank: 4, start: 3, end: 3},
		{name: "out_of_bounds_clamped", step: Step{ShapeStart: -10, ShapeEnd: 99, ShapeEndSet: true}, rank: 4, start: 0, end: 4},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, e := ShapeRange(tt.step, tt.rank)
			if s != tt.start || e != tt.end {
				t.Fatalf("ShapeRange() = (%d, %d), want (%d, %d)", s, e, tt.start, tt.end)
			}
		})
	}
}

func Test_ResolveSliceAxis(t *testing.T) {
	tests := []struct {
		name      string
		dim       int64
		start     int64
		end       int64
		step      int64
		wantOut   int64
		wantStart int64
	}{
		{name: "forward_empty_range", dim: 5, start: 3, end: 2, step: 1, wantOut: 0, wantStart: 3},
		{name: "forward_negative_indices", dim: 5, start: -4, end: -1, step: 2, wantOut: 2, wantStart: 1},
		{name: "reverse_zero_dim", dim: 0, start: 0, end: 0, step: -1, wantOut: 0, wantStart: 0},
		{name: "reverse_empty_range", dim: 5, start: 1, end: 3, step: -1, wantOut: 0, wantStart: 1},
		{name: "reverse_min_int64_step", dim: 5, start: 4, end: 0, step: math.MinInt64, wantOut: 1, wantStart: 4},
		{name: "reverse_step_2", dim: 6, start: -1, end: math.MinInt64, step: -2, wantOut: 3, wantStart: 5},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, clamped := ResolveSliceAxis(tt.dim, tt.start, tt.end, tt.step)
			if out != tt.wantOut || clamped != tt.wantStart {
				t.Fatalf("ResolveSliceAxis(%d, %d, %d, %d) = (%d, %d), want (%d, %d)", tt.dim, tt.start, tt.end, tt.step, out, clamped, tt.wantOut, tt.wantStart)
			}
		})
	}
}

func Test_ResolveSplitSizes(t *testing.T) {
	tests := []struct {
		name     string
		dim      int64
		outputs  int
		schema   int64
		explicit []int64
		hasSplit bool
		want     []int64
		wantErr  error
	}{
		{name: "zero_outputs", dim: 4, outputs: 0, schema: 13, wantErr: graph.ErrInvalidModel},
		{name: "explicit_length_mismatch", dim: 4, outputs: 2, schema: 13, explicit: []int64{4}, hasSplit: true, wantErr: graph.ErrInvalidModel},
		{name: "explicit_negative", dim: 4, outputs: 2, schema: 13, explicit: []int64{-1, 5}, hasSplit: true, wantErr: graph.ErrInvalidModel},
		{name: "explicit_overflow", dim: 4, outputs: 2, schema: 13, explicit: []int64{math.MaxInt64, 1}, hasSplit: true, wantErr: graph.ErrInvalidModel},
		{name: "explicit_sum_mismatch", dim: 4, outputs: 2, schema: 13, explicit: []int64{1, 2}, hasSplit: true, wantErr: graph.ErrInvalidModel},
		{name: "explicit_valid", dim: 5, outputs: 2, schema: 13, explicit: []int64{2, 3}, hasSplit: true, want: []int64{2, 3}},
		{name: "opset13_even", dim: 6, outputs: 3, schema: 13, want: []int64{2, 2, 2}},
		{name: "opset13_not_divisible", dim: 5, outputs: 2, schema: 13, wantErr: graph.ErrInvalidModel},
		{name: "opset18_zero_dim", dim: 0, outputs: 2, schema: 18, want: []int64{0, 0}},
		{name: "opset18_uneven", dim: 5, outputs: 2, schema: 18, want: []int64{3, 2}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ResolveSplitSizes(tt.dim, tt.outputs, tt.schema, tt.explicit, tt.hasSplit)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ResolveSplitSizes() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || !slices.Equal(got, tt.want) {
				t.Fatalf("ResolveSplitSizes() = (%v, %v), want (%v, nil)", got, err, tt.want)
			}
		})
	}
}

func Test_ResolvePadAxesAndAmounts(t *testing.T) {
	tests := []struct {
		name       string
		rank       int
		pads       []int64
		axes       []int64
		hasAxes    bool
		wantBegins []int64
		wantEnds   []int64
		wantErr    error
	}{
		{name: "odd_pads", rank: 2, pads: []int64{1, 2, 3}, wantErr: graph.ErrInvalidModel},
		{name: "no_axes_length_mismatch", rank: 2, pads: []int64{1, 2}, wantErr: graph.ErrInvalidModel},
		{name: "no_axes_valid", rank: 2, pads: []int64{1, 2, 3, 4}, wantBegins: []int64{1, 2}, wantEnds: []int64{3, 4}},
		{name: "axes_length_mismatch", rank: 3, pads: []int64{1, 2}, axes: []int64{0, 1}, hasAxes: true, wantErr: graph.ErrInvalidModel},
		{name: "axes_invalid_axis", rank: 2, pads: []int64{1, 2}, axes: []int64{5}, hasAxes: true, wantErr: graph.ErrInvalidModel},
		{name: "axes_valid_negative", rank: 3, pads: []int64{1, 2}, axes: []int64{-1}, hasAxes: true, wantBegins: []int64{0, 0, 1}, wantEnds: []int64{0, 0, 2}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			begins, ends, err := ResolvePadAxesAndAmounts(tt.rank, tt.pads, tt.axes, tt.hasAxes)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ResolvePadAxesAndAmounts() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || !slices.Equal(begins, tt.wantBegins) || !slices.Equal(ends, tt.wantEnds) {
				t.Fatalf("got (%v, %v, %v), want (%v, %v, nil)", begins, ends, err, tt.wantBegins, tt.wantEnds)
			}
		})
	}
}

func Test_ResolvePadAxis_EdgeCases(t *testing.T) {
	tests := []struct {
		name    string
		dim     int64
		begin   int64
		end     int64
		mode    string
		want    int64
		wantErr error
	}{
		{name: "edge_zero_dim", dim: 0, begin: 1, end: 0, mode: "edge", wantErr: graph.ErrInvalidModel},
		{name: "reflect_dim_1", dim: 1, begin: 0, end: 1, mode: "reflect", wantErr: graph.ErrInvalidModel},
		{name: "dim_plus_netpad_overflow", dim: 5, begin: math.MaxInt64 - 2, end: 0, mode: "constant", wantErr: graph.ErrInvalidModel},
		{name: "negative_netpad_underflow", dim: -10, begin: math.MinInt64, end: 0, mode: "constant", wantErr: graph.ErrInvalidModel},
		{name: "negative_output_dim", dim: 2, begin: -2, end: -1, mode: "constant", wantErr: graph.ErrInvalidModel},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ResolvePadAxis(tt.dim, tt.begin, tt.end, tt.mode)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ResolvePadAxis() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || got != tt.want {
				t.Fatalf("ResolvePadAxis() = (%d, %v), want (%d, nil)", got, err, tt.want)
			}
		})
	}
}

func Test_ResolveExpandShape_Errors(t *testing.T) {
	if _, err := ResolveExpandShape([]int64{1, 2}, []int64{-1, 2}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected negative target error, got %v", err)
	}

	if _, err := ResolveExpandShape([]int64{2, 3}, []int64{2, 4}); !errors.Is(err, graph.ErrInvalidModel) {
		t.Fatalf("expected incompatible broadcast error, got %v", err)
	}
}

func Test_ResolveBroadcastShape(t *testing.T) {
	tests := []struct {
		name    string
		shapes  [][]int64
		want    []int64
		wantErr error
	}{
		{name: "empty", shapes: nil, want: []int64{}},
		{name: "multi_input", shapes: [][]int64{{1, 3, 1}, {2, 1, 4}, {4}}, want: []int64{2, 3, 4}},
		{name: "negative_dim", shapes: [][]int64{{2, -1}}, wantErr: graph.ErrInvalidModel},
		{name: "incompatible", shapes: [][]int64{{2, 3}, {2, 4}}, wantErr: graph.ErrInvalidModel},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ResolveBroadcastShape(tt.shapes...)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ResolveBroadcastShape() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || !slices.Equal(got, tt.want) {
				t.Fatalf("ResolveBroadcastShape() = (%v, %v), want (%v, nil)", got, err, tt.want)
			}
		})
	}
}

func Test_ResolveRangeFloat32(t *testing.T) {
	tests := []struct {
		name    string
		start   float32
		limit   float32
		delta   float32
		maxDim  int64
		want    int64
		wantErr error
	}{
		{name: "positive", start: 0, limit: 5, delta: 2, maxDim: 100, want: 3},
		{name: "negative_delta", start: 5, limit: 0, delta: -2, maxDim: 100, want: 3},
		{name: "empty_range", start: 5, limit: 5, delta: 1, maxDim: 100, want: 0},
		{name: "nan_arg", start: float32(math.NaN()), limit: 5, delta: 1, maxDim: 100, wantErr: graph.ErrInvalidModel},
		{name: "zero_delta", start: 0, limit: 5, delta: 0, maxDim: 100, wantErr: graph.ErrInvalidModel},
		{name: "inf_start", start: float32(math.Inf(1)), limit: 5, delta: 1, maxDim: 100, wantErr: graph.ErrInvalidModel},
		{name: "inf_delta_zero_quotient", start: 0, limit: 5, delta: float32(math.Inf(1)), maxDim: 100, want: 0},
		{name: "exceeds_limit", start: 0, limit: 100, delta: 1, maxDim: 10, wantErr: graph.ErrLimit},
		{name: "overflow_inf_quotient", start: -3e38, limit: 3e38, delta: 1e-38, maxDim: 100, wantErr: graph.ErrLimit},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ResolveRangeFloat32(tt.start, tt.limit, tt.delta, tt.maxDim)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ResolveRangeFloat32() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || got != tt.want {
				t.Fatalf("ResolveRangeFloat32() = (%d, %v), want (%d, nil)", got, err, tt.want)
			}
		})
	}
}

func Test_ResolveRangeInt64(t *testing.T) {
	tests := []struct {
		name    string
		start   int64
		limit   int64
		delta   int64
		maxDim  int64
		want    int64
		wantErr error
	}{
		{name: "positive", start: 1, limit: 10, delta: 3, maxDim: 100, want: 3},
		{name: "positive_empty", start: 10, limit: 1, delta: 3, maxDim: 100, want: 0},
		{name: "negative_delta", start: 10, limit: 1, delta: -3, maxDim: 100, want: 3},
		{name: "negative_empty", start: 1, limit: 10, delta: -3, maxDim: 100, want: 0},
		{name: "zero_delta", start: 0, limit: 5, delta: 0, maxDim: 100, wantErr: graph.ErrInvalidModel},
		{name: "exceeds_limit", start: 0, limit: 100, delta: 1, maxDim: 10, wantErr: graph.ErrLimit},
		{name: "negative_maxdim", start: 0, limit: 2, delta: 1, maxDim: -1, wantErr: graph.ErrLimit},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ResolveRangeInt64(tt.start, tt.limit, tt.delta, tt.maxDim)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) {
					t.Fatalf("ResolveRangeInt64() err = %v, want %v", err, tt.wantErr)
				}

				return
			}

			if err != nil || got != tt.want {
				t.Fatalf("ResolveRangeInt64() = (%d, %v), want (%d, nil)", got, err, tt.want)
			}
		})
	}
}

func Test_ResolveResizeAxesAndGeometry(t *testing.T) {
	t.Run("resolve_axes", func(t *testing.T) {
		if _, err := ResolveResizeAxes(0, Step{}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected rank error, got %v", err)
		}

		axes, err := ResolveResizeAxes(3, Step{})
		if err != nil || !slices.Equal(axes, []int{0, 1, 2}) {
			t.Fatalf("default axes = (%v, %v), want ([0 1 2], nil)", axes, err)
		}

		if _, err = ResolveResizeAxes(3, Step{AxesSet: true, Axes: []int64{}}); !errors.Is(err, graph.ErrInvalidModel) {
			t.Fatalf("expected empty axes error, got %v", err)
		}

		axes, err = ResolveResizeAxes(4, Step{AxesSet: true, Axes: []int64{-2, -1}})
		if err != nil || !slices.Equal(axes, []int{2, 3}) {
			t.Fatalf("normalized axes = (%v, %v), want ([2 3], nil)", axes, err)
		}
	})

	t.Run("resolve_geometry", func(t *testing.T) {
		tests := []struct {
			name      string
			input     []int64
			step      Step
			scales    []float32
			hasScales bool
			sizes     []int64
			hasSizes  bool
			maxDim    int64
			wantShape []int64
			wantErr   error
		}{
			{
				name:    "zero_rank",
				input:   []int64{},
				wantErr: graph.ErrInvalidModel,
			},
			{
				name:      "both_scales_and_sizes",
				input:     []int64{1, 2},
				scales:    []float32{1, 1},
				hasScales: true,
				sizes:     []int64{1, 2},
				hasSizes:  true,
				maxDim:    100,
				wantErr:   graph.ErrInvalidModel,
			},
			{
				name:      "invalid_axes",
				input:     []int64{1, 2},
				step:      Step{AxesSet: true, Axes: []int64{5}},
				scales:    []float32{1},
				hasScales: true,
				maxDim:    100,
				wantErr:   graph.ErrInvalidModel,
			},
			{
				name:      "scales_len_mismatch",
				input:     []int64{1, 2, 4, 4},
				scales:    []float32{2, 2},
				hasScales: true,
				maxDim:    100,
				wantErr:   graph.ErrInvalidModel,
			},
			{
				name:      "scales_nonpositive",
				input:     []int64{2, 2},
				scales:    []float32{1, 0},
				hasScales: true,
				maxDim:    100,
				wantErr:   graph.ErrInvalidModel,
			},
			{
				name:      "scales_exceed_max_dim",
				input:     []int64{10, 10},
				scales:    []float32{2, 1},
				hasScales: true,
				maxDim:    15,
				wantErr:   graph.ErrLimit,
			},
			{
				name:      "scales_valid_subset_axes",
				input:     []int64{1, 3, 4, 5},
				step:      Step{AxesSet: true, Axes: []int64{2, 3}},
				scales:    []float32{2, 3},
				hasScales: true,
				maxDim:    100,
				wantShape: []int64{1, 3, 8, 15},
			},
			{
				name:     "sizes_len_mismatch",
				input:    []int64{1, 2},
				sizes:    []int64{1},
				hasSizes: true,
				maxDim:   100,
				wantErr:  graph.ErrInvalidModel,
			},
			{
				name:     "sizes_negative",
				input:    []int64{1, 2},
				sizes:    []int64{1, -1},
				hasSizes: true,
				maxDim:   100,
				wantErr:  graph.ErrInvalidModel,
			},
			{
				name:     "sizes_exceed_max_dim",
				input:    []int64{1, 2},
				sizes:    []int64{1, 20},
				hasSizes: true,
				maxDim:   10,
				wantErr:  graph.ErrLimit,
			},
			{
				name:     "sizes_zero_to_nonzero",
				input:    []int64{1, 0},
				sizes:    []int64{1, 2},
				hasSizes: true,
				maxDim:   100,
				wantErr:  graph.ErrInvalidModel,
			},
			{
				name:      "sizes_stretch",
				input:     []int64{1, 4, 6},
				step:      Step{AxesSet: true, Axes: []int64{1, 2}, ResizeKeepAspectRatio: "stretch"},
				sizes:     []int64{8, 9},
				hasSizes:  true,
				maxDim:    100,
				wantShape: []int64{1, 8, 9},
			},
			{
				name:     "sizes_invalid_policy",
				input:    []int64{4, 6},
				step:     Step{ResizeKeepAspectRatio: "bogus"},
				sizes:    []int64{8, 9},
				hasSizes: true,
				maxDim:   100,
				wantErr:  graph.ErrInvalidModel,
			},
			{
				name:      "sizes_not_larger",
				input:     []int64{4, 6},
				step:      Step{ResizeKeepAspectRatio: "not_larger"},
				sizes:     []int64{8, 9},
				hasSizes:  true,
				maxDim:    100,
				wantShape: []int64{6, 9},
			},
			{
				name:      "sizes_not_smaller",
				input:     []int64{4, 6},
				step:      Step{ResizeKeepAspectRatio: "not_smaller"},
				sizes:     []int64{8, 9},
				hasSizes:  true,
				maxDim:    100,
				wantShape: []int64{8, 12},
			},
			{
				name:      "sizes_not_larger_all_zero",
				input:     []int64{0, 0},
				step:      Step{ResizeKeepAspectRatio: "not_larger"},
				sizes:     []int64{0, 0},
				hasSizes:  true,
				maxDim:    100,
				wantShape: []int64{0, 0},
			},
			{
				name:      "sizes_not_larger_partial_zero",
				input:     []int64{0, 4},
				step:      Step{ResizeKeepAspectRatio: "not_larger"},
				sizes:     []int64{0, 8},
				hasSizes:  true,
				maxDim:    100,
				wantShape: []int64{0, 8},
			},
			{
				name:     "sizes_not_smaller_exceeds_max_dim",
				input:    []int64{2, 10},
				step:     Step{ResizeKeepAspectRatio: "not_smaller"},
				sizes:    []int64{20, 10},
				hasSizes: true,
				maxDim:   20,
				wantErr:  graph.ErrLimit,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				geo, err := ResolveResizeGeometry(tt.input, tt.step, tt.scales, tt.hasScales, tt.sizes, tt.hasSizes, tt.maxDim)
				if tt.wantErr != nil {
					if !errors.Is(err, tt.wantErr) {
						t.Fatalf("ResolveResizeGeometry() err = %v, want %v", err, tt.wantErr)
					}

					return
				}

				if err != nil || !slices.Equal(geo.OutputShape, tt.wantShape) {
					t.Fatalf("ResolveResizeGeometry() = (%v, %v), want (%v, nil)", geo.OutputShape, err, tt.wantShape)
				}
			})
		}
	})
}
