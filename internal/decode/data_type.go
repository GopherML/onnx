package decode

import (
	"fmt"

	"github.com/GopherML/neuralnetwork/tensor"
)

const (
	// Bool identifies boolean tensor storage alongside neuralnetwork's float32 and int64 types.
	Bool tensor.DataType = 3
	// Int32 identifies signed 32-bit integer tensor storage.
	Int32 tensor.DataType = 4
	// Float16 identifies IEEE 754 binary16 floating-point tensor storage.
	Float16 tensor.DataType = 5
	// Int8 identifies signed 8-bit integer tensor storage.
	Int8 tensor.DataType = 6
	// Uint8 identifies unsigned 8-bit integer tensor storage.
	Uint8 tensor.DataType = 7
)

// ValidateShape checks concrete dimensions and returns element and byte counts
// for float32, int64, bool, int32, float16, int8, and uint8 tensors.
func ValidateShape(shape []int64, dataType tensor.DataType) (elements, bytes int64, err error) {
	var elemBytes int64
	switch dataType {
	case Bool, Int8, Uint8:
		elemBytes = 1
	case Float16:
		elemBytes = 2
	case Int32:
		elemBytes = 4
	default:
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

	if elemBytes > 1 && elements > maxHostIndex/elemBytes {
		return 0, 0, fmt.Errorf("tensor: byte size overflows host index")
	}

	return elements, elements * elemBytes, nil
}
