package operators

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
)

// Bool identifies boolean tensor storage alongside float32 and int64 types.
const Bool = graph.Bool

// ValidateShape checks concrete dimensions and returns element and byte counts
// for float32, int64, and bool tensors.
func ValidateShape(shape []int64, dataType tensor.DataType) (elements, bytes int64, err error) {
	if dataType != Bool {
		return tensor.ValidateShape(shape, dataType)
	}

	maxHostIndex := int64(int(^uint(0) >> 1))
	empty := false
	for axis, dimension := range shape {
		if dimension < 0 || dimension > maxHostIndex {
			return 0, 0, fmt.Errorf("tensor: dimension cannot be a host index: axis=%d dimension=%d", axis, dimension)
		}

		if dimension == 0 {
			empty = true
		}
	}

	if empty {
		return 0, 0, nil
	}

	elements = 1
	for axis, dimension := range shape {
		if dimension != 0 && elements > maxHostIndex/dimension {
			return 0, 0, fmt.Errorf("tensor: dimension product is invalid at axis %d", axis)
		}

		elements *= dimension
	}

	return elements, elements, nil
}
