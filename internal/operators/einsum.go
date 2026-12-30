package operators

import (
	"fmt"
	"slices"
	"strings"

	"github.com/GopherML/onnx/internal/graph"
)

// EinsumSubscript is a parsed einsum operand or output subscript with optional ellipsis.
type EinsumSubscript struct {
	Prefix   []byte
	Ellipsis bool
	Suffix   []byte
}

// EinsumSpec holds the parsed einsum equation with whitespace removed.
type EinsumSpec struct {
	Inputs   []EinsumSubscript
	Output   EinsumSubscript
	Explicit bool
}

// ResolvedEinsum holds concrete per-axis integer label IDs for every input and the output.
// Label IDs >= 0 are named/ellipsis dimension indices with corresponding sizes in Sizes.
type ResolvedEinsum struct {
	Inputs   [][]int
	Output   []int
	Sizes    []int64
	OutShape []int64
}

// ParseEinsumEquation strips all whitespace and parses an ONNX Einsum equation string.
func ParseEinsumEquation(raw string) (spec EinsumSpec, err error) {
	var b strings.Builder
	b.Grow(len(raw))
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' {
			continue
		}

		b.WriteByte(c)
	}

	cleaned := b.String()
	if cleaned == "" {
		return spec, fmt.Errorf("%w: Einsum equation must not be empty", graph.ErrInvalidModel)
	}

	var lhs, rhs string
	if idx := strings.Index(cleaned, "->"); idx >= 0 {
		lhs = cleaned[:idx]
		rhs = cleaned[idx+2:]
		if strings.Contains(rhs, "->") {
			return spec, fmt.Errorf("%w: Einsum equation contains multiple '->'", graph.ErrInvalidModel)
		}

		spec.Explicit = true
	} else {
		lhs = cleaned
	}

	parts := strings.Split(lhs, ",")
	if len(parts) == 0 {
		return spec, fmt.Errorf("%w: Einsum equation has no inputs", graph.ErrInvalidModel)
	}

	spec.Inputs = make([]EinsumSubscript, len(parts))
	for i, part := range parts {
		if spec.Inputs[i], err = parseEinsumSubscript(part, false); err != nil {
			return spec, fmt.Errorf("%w: Einsum input[%d]: %w", graph.ErrInvalidModel, i, err)
		}
	}

	if spec.Explicit {
		if spec.Output, err = parseEinsumSubscript(rhs, true); err != nil {
			return spec, fmt.Errorf("%w: Einsum output: %w", graph.ErrInvalidModel, err)
		}
	} else {
		counts := make(map[byte]int)
		hasEllipsis := false
		for _, in := range spec.Inputs {
			if in.Ellipsis {
				hasEllipsis = true
			}

			for _, ch := range in.Prefix {
				counts[ch]++
			}

			for _, ch := range in.Suffix {
				counts[ch]++
			}
		}

		var outLetters []byte
		for ch, cnt := range counts {
			if cnt == 1 {
				outLetters = append(outLetters, ch)
			}
		}

		slices.Sort(outLetters)
		spec.Output = EinsumSubscript{
			Ellipsis: hasEllipsis,
			Suffix:   outLetters,
		}
	}

	return spec, nil
}

func parseEinsumSubscript(s string, isOutput bool) (sub EinsumSubscript, err error) {
	seen := make(map[byte]bool)
	for i := 0; i < len(s); {
		if s[i] == '.' {
			if i+2 >= len(s) || s[i+1] != '.' || s[i+2] != '.' {
				return sub, fmt.Errorf("invalid ellipsis syntax in %q", s)
			}

			if sub.Ellipsis {
				return sub, fmt.Errorf("multiple ellipses in %q", s)
			}

			sub.Ellipsis = true
			i += 3
			continue
		}

		ch := s[i]
		isLetter := ('a' <= ch && ch <= 'z') || ('A' <= ch && ch <= 'Z')
		if !isLetter {
			return sub, fmt.Errorf("invalid label character %q in %q", ch, s)
		}

		if isOutput {
			if seen[ch] {
				return sub, fmt.Errorf("duplicate output label %q in %q", ch, s)
			}

			seen[ch] = true
		}

		if sub.Ellipsis {
			sub.Suffix = append(sub.Suffix, ch)
		} else {
			sub.Prefix = append(sub.Prefix, ch)
		}

		i++
	}

	return sub, nil
}

// ResolveEinsum validates input shapes against equation and assigns integer label IDs.
func ResolveEinsum(rawEquation string, shapes [][]int64) (res ResolvedEinsum, err error) {
	var spec EinsumSpec
	if spec, err = ParseEinsumEquation(rawEquation); err != nil {
		return res, err
	}

	if len(spec.Inputs) != len(shapes) {
		return res, fmt.Errorf("%w: Einsum equation expects %d inputs, got %d", graph.ErrInvalidModel, len(spec.Inputs), len(shapes))
	}

	labelID := make(map[byte]int)
	var sizes []int64
	getOrAddLabel := func(ch byte, size int64) (int, error) {
		if id, ok := labelID[ch]; ok {
			if sizes[id] != size {
				return 0, fmt.Errorf("%w: Einsum label %q size mismatch (%d vs %d)", graph.ErrInvalidModel, ch, sizes[id], size)
			}

			return id, nil
		}

		id := len(sizes)
		labelID[ch] = id
		sizes = append(sizes, size)
		return id, nil
	}

	// Determine ellipsis rank and broadcast sizes across all inputs.
	ellipsisRank := 0
	for i, sub := range spec.Inputs {
		rank := len(shapes[i])
		explicit := len(sub.Prefix) + len(sub.Suffix)
		if sub.Ellipsis {
			if rank < explicit {
				return res, fmt.Errorf("%w: Einsum input[%d] rank %d smaller than subscript length %d", graph.ErrInvalidModel, i, rank, explicit)
			}

			if eRank := rank - explicit; eRank > ellipsisRank {
				ellipsisRank = eRank
			}
		} else if rank != explicit {
			return res, fmt.Errorf("%w: Einsum input[%d] rank %d does not match subscript length %d", graph.ErrInvalidModel, i, rank, explicit)
		}
	}

	ellipsisLabels := make([]int, ellipsisRank)
	ellipsisSizes := make([]int64, ellipsisRank)
	for i := range ellipsisSizes {
		ellipsisSizes[i] = 1
	}

	for i, sub := range spec.Inputs {
		if !sub.Ellipsis {
			continue
		}

		eRank := len(shapes[i]) - len(sub.Prefix) - len(sub.Suffix)
		offset := ellipsisRank - eRank
		for j := 0; j < eRank; j++ {
			dim := shapes[i][len(sub.Prefix)+j]
			cur := ellipsisSizes[offset+j]
			if cur == 1 {
				ellipsisSizes[offset+j] = dim
			} else if dim != 1 && dim != cur {
				return res, fmt.Errorf("%w: Einsum ellipsis broadcast mismatch (%d vs %d)", graph.ErrInvalidModel, cur, dim)
			}
		}
	}

	for j := 0; j < ellipsisRank; j++ {
		ellipsisLabels[j] = len(sizes)
		sizes = append(sizes, ellipsisSizes[j])
	}

	res.Inputs = make([][]int, len(spec.Inputs))
	for i, sub := range spec.Inputs {
		rank := len(shapes[i])
		inLabels := make([]int, 0, rank)
		for p, ch := range sub.Prefix {
			id, lErr := getOrAddLabel(ch, shapes[i][p])
			if lErr != nil {
				return res, lErr
			}

			inLabels = append(inLabels, id)
		}

		if sub.Ellipsis {
			eRank := rank - len(sub.Prefix) - len(sub.Suffix)
			offset := ellipsisRank - eRank
			for j := 0; j < eRank; j++ {
				dim := shapes[i][len(sub.Prefix)+j]
				if dim == 1 && ellipsisSizes[offset+j] != 1 {
					// Mark broadcast axis with negative encoded label or handle via stride 0.
					inLabels = append(inLabels, ellipsisLabels[offset+j])
				} else {
					inLabels = append(inLabels, ellipsisLabels[offset+j])
				}
			}
		}

		sufStart := rank - len(sub.Suffix)
		for s, ch := range sub.Suffix {
			id, lErr := getOrAddLabel(ch, shapes[i][sufStart+s])
			if lErr != nil {
				return res, lErr
			}

			inLabels = append(inLabels, id)
		}

		res.Inputs[i] = inLabels
	}

	// Build output labels.
	for _, ch := range spec.Output.Prefix {
		id, ok := labelID[ch]
		if !ok {
			return res, fmt.Errorf("%w: Einsum output label %q not present in inputs", graph.ErrInvalidModel, ch)
		}

		res.Output = append(res.Output, id)
	}

	if spec.Output.Ellipsis {
		res.Output = append(res.Output, ellipsisLabels...)
	}

	for _, ch := range spec.Output.Suffix {
		id, ok := labelID[ch]
		if !ok {
			return res, fmt.Errorf("%w: Einsum output label %q not present in inputs", graph.ErrInvalidModel, ch)
		}

		res.Output = append(res.Output, id)
	}

	res.Sizes = sizes
	res.OutShape = make([]int64, len(res.Output))
	for i, id := range res.Output {
		res.OutShape[i] = sizes[id]
	}

	return res, nil
}
