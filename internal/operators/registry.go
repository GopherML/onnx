// Package operators resolves explicit tested schemas and compiles static plans.
package operators

import (
	"fmt"

	"github.com/GopherML/onnx/internal/capability"
	"github.com/GopherML/onnx/internal/graph"
	"github.com/GopherML/onnx/internal/runtimeerror"
)

// NewRegistry snapshots manifest records. An implemented entry must have a real
// planner; planned records remain visible to resolution but cannot compile.
func NewRegistry(records []capability.Record) (out *Registry, err error) {
	var r Registry
	for _, record := range records {
		if record.Operator == "" || record.SchemaVersion <= 0 || record.SchemaVersion > record.MinOpset || record.MinOpset > record.MaxOpset {
			return nil, fmt.Errorf("%w: invalid capability version/operator", runtimeerror.ErrInvalidArgument)
		}

		if record.Status != "implemented" && record.Status != "planned" {
			return nil, fmt.Errorf("%w: capability status %q", runtimeerror.ErrInvalidArgument, record.Status)
		}

		if record.Status == "implemented" && !hasPlanner(record) {
			return nil, fmt.Errorf("%w: implemented %s-%d has no planner", runtimeerror.ErrInvalidArgument, record.Operator, record.SchemaVersion)
		}

		for _, previous := range r.records {
			if previous.Domain == record.Domain && previous.Operator == record.Operator && previous.SchemaVersion == record.SchemaVersion && previous.MinOpset <= record.MaxOpset && record.MinOpset <= previous.MaxOpset {
				return nil, fmt.Errorf("%w: overlapping capability %s-%d", runtimeerror.ErrInvalidArgument, record.Operator, record.SchemaVersion)
			}
		}
		r.records = append(r.records, record.Clone())
	}
	return &r, nil
}

// Registry is immutable after construction and safe for concurrent resolution.
type Registry struct {
	records []capability.Record
}

// Resolve selects the newest schema at or before the imported version, then
// requires that schema's tested interval. It never falls back to older semantics
// when a newer schema exists but lacks coverage for the requested import.
func (r *Registry) Resolve(domain, operator string, imported int64) (record capability.Record, err error) {
	if r == nil || imported <= 0 {
		return record, fmt.Errorf("%w: registry or imported opset", runtimeerror.ErrInvalidArgument)
	}

	var selected *capability.Record
	for index := range r.records {
		candidate := &r.records[index]
		if candidate.Domain != domain || candidate.Operator != operator || candidate.SchemaVersion > imported {
			continue
		}

		if selected == nil || selected.SchemaVersion < candidate.SchemaVersion {
			selected = candidate
		}
	}

	if selected == nil {
		return record, fmt.Errorf("%w: no schema for domain %q operator %q imported opset %d", graph.ErrUnsupported, domain, operator, imported)
	}

	for _, candidate := range r.records {
		if candidate.Domain == domain && candidate.Operator == operator && candidate.SchemaVersion == selected.SchemaVersion && imported >= candidate.MinOpset && imported <= candidate.MaxOpset {
			return candidate.Clone(), nil
		}
	}
	return record, fmt.Errorf("%w: %s-%d has no tested interval for requested import %d", graph.ErrUnsupported, operator, selected.SchemaVersion, imported)
}

func hasPlanner(record capability.Record) (supported bool) {
	if record.Domain != "" {
		return false
	}

	switch record.Operator {
	case "Identity":
		return record.SchemaVersion == 1 || record.SchemaVersion == 13 || record.SchemaVersion == 16
	case "Constant":
		return record.SchemaVersion == 11 || record.SchemaVersion == 12 || record.SchemaVersion == 13
	case "Add", "Sub", "Mul", "Div":
		return record.SchemaVersion == 7 || record.SchemaVersion == 13 || record.SchemaVersion == 14
	case "MatMul":
		return record.SchemaVersion == 9 || record.SchemaVersion == 13
	case "Gemm":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13
	case "Relu":
		return record.SchemaVersion == 6 || record.SchemaVersion == 13 || record.SchemaVersion == 14
	case "Sigmoid", "Tanh", "Sqrt":
		return record.SchemaVersion == 6 || record.SchemaVersion == 13
	case "Softmax", "Flatten", "Squeeze", "Unsqueeze", "Gather", "Concat", "Slice":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13
	case "Reshape":
		return record.SchemaVersion == 5 || record.SchemaVersion == 13 || record.SchemaVersion == 14
	case "Transpose":
		return record.SchemaVersion == 1 || record.SchemaVersion == 13
	case "Shape":
		return record.SchemaVersion == 1 || record.SchemaVersion == 13 || record.SchemaVersion == 15
	case "Conv", "AveragePool", "ConvTranspose":
		return record.SchemaVersion == 11
	case "MaxPool":
		return record.SchemaVersion == 11 || record.SchemaVersion == 12
	case "GlobalAveragePool":
		return record.SchemaVersion == 1
	case "BatchNormalization":
		return record.SchemaVersion == 9 || record.SchemaVersion == 14 || record.SchemaVersion == 15
	case "LayerNormalization":
		return record.SchemaVersion == 17
	case "Gelu":
		return record.SchemaVersion == 20
	case "Clip":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13
	case "LeakyRelu":
		return record.SchemaVersion == 6 || record.SchemaVersion == 16
	case "Erf":
		return record.SchemaVersion == 9 || record.SchemaVersion == 13
	case "Pow":
		return record.SchemaVersion == 7 || record.SchemaVersion == 12 || record.SchemaVersion == 13 || record.SchemaVersion == 15
	case "ReduceMean", "Split", "Pad":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13 || record.SchemaVersion == 18
	case "ConstantOfShape":
		return record.SchemaVersion == 9
	case "Cast":
		return record.SchemaVersion == 9 || record.SchemaVersion == 13 || record.SchemaVersion == 19
	case "Expand":
		return record.SchemaVersion == 8 || record.SchemaVersion == 13
	case "Equal":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13 || record.SchemaVersion == 19
	case "Where":
		return record.SchemaVersion == 9 || record.SchemaVersion == 16
	case "Neg", "Reciprocal", "Abs", "Exp", "Log", "Floor":
		return record.SchemaVersion == 6 || record.SchemaVersion == 13
	case "Sin", "Cos":
		return record.SchemaVersion == 7
	case "HardSigmoid":
		return record.SchemaVersion == 6
	case "HardSwish":
		return record.SchemaVersion == 14
	case "Min", "Max":
		return record.SchemaVersion == 8 || record.SchemaVersion == 12 || record.SchemaVersion == 13
	case "Less", "Greater":
		return record.SchemaVersion == 9 || record.SchemaVersion == 13
	case "LessOrEqual", "GreaterOrEqual":
		return record.SchemaVersion == 12 || record.SchemaVersion == 16
	case "Not":
		return record.SchemaVersion == 1
	case "And", "Or":
		return record.SchemaVersion == 7
	case "Size":
		return record.SchemaVersion == 1 || record.SchemaVersion == 13
	case "Range":
		return record.SchemaVersion == 11
	case "ReduceSum":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13
	case "ReduceMax", "ReduceMin":
		return record.SchemaVersion == 11 || record.SchemaVersion == 12 || record.SchemaVersion == 13 || record.SchemaVersion == 18 || record.SchemaVersion == 20
	case "Trilu":
		return record.SchemaVersion == 14
	case "Resize":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13 || record.SchemaVersion == 18 || record.SchemaVersion == 19
	case "QuantizeLinear", "DequantizeLinear":
		return record.SchemaVersion == 10 || record.SchemaVersion == 13 || record.SchemaVersion == 19 || record.SchemaVersion == 21
	case "DynamicQuantizeLinear":
		return record.SchemaVersion == 11
	case "MatMulInteger", "ConvInteger":
		return record.SchemaVersion == 10
	case "Tile":
		return record.SchemaVersion == 6 || record.SchemaVersion == 13
	case "ArgMax":
		return record.SchemaVersion == 11 || record.SchemaVersion == 12 || record.SchemaVersion == 13
	case "TopK":
		return record.SchemaVersion == 11
	case "GatherElements":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13
	case "GridSample":
		return record.SchemaVersion == 16 || record.SchemaVersion == 20
	case "Einsum":
		return record.SchemaVersion == 12
	case "If":
		return record.SchemaVersion == 11 || record.SchemaVersion == 13 || record.SchemaVersion == 16 || record.SchemaVersion == 19 || record.SchemaVersion == 21
	}

	return false
}
