package operators

import (
	"fmt"
	"math"

	"github.com/GopherML/onnx/internal/graph"
)

// ConvTransposeConfig retains 2D transposed convolution attributes and
// resolves output dimensions and effective padding per invocation.
type ConvTransposeConfig struct {
	Strides        [2]int64
	Dilations      [2]int64
	Pads           [4]int64
	OutputPadding  [2]int64
	OutputShape    [2]int64
	Kernel         [2]int64
	Groups         int64
	AutoPad        string
	KernelSet      bool
	OutputShapeSet bool
	PadsSet        bool
}

func (c *ConvTransposeConfig) parse(node graph.Node) (err error) {
	c.Strides = [2]int64{1, 1}
	c.Dilations = [2]int64{1, 1}
	c.Pads = [4]int64{}
	c.OutputPadding = [2]int64{}
	c.OutputShape = [2]int64{}
	c.Kernel = [2]int64{}
	c.Groups = 1
	c.AutoPad = "NOTSET"
	c.KernelSet = false
	c.OutputShapeSet = false
	c.PadsSet = false

	for _, attribute := range node.Attributes {
		if err = c.attribute(attribute); err != nil {
			return err
		}
	}

	if c.AutoPad != "NOTSET" && c.AutoPad != "VALID" && c.AutoPad != "SAME_UPPER" && c.AutoPad != "SAME_LOWER" {
		return fmt.Errorf("%w: auto_pad %q", graph.ErrInvalidModel, c.AutoPad)
	}

	for axis := 0; axis < 2; axis++ {
		if c.Pads[axis] > math.MaxInt64-c.Pads[axis+2] {
			return fmt.Errorf("%w: padding extent overflow", graph.ErrInvalidModel)
		}
	}

	if c.PadsSet && c.AutoPad != "NOTSET" {
		return fmt.Errorf("%w: pads conflicts with auto_pad", graph.ErrInvalidModel)
	}

	if c.Groups <= 0 {
		return fmt.Errorf("%w: group must be positive", graph.ErrInvalidModel)
	}

	return nil
}

func (c *ConvTransposeConfig) attribute(attribute graph.Attribute) (err error) {
	switch attribute.Name {
	case "auto_pad":
		c.AutoPad = string(attribute.String)
	case "group":
		c.Groups = attribute.Int
	case "kernel_shape", "strides", "dilations":
		if len(attribute.Ints) != 2 || attribute.Ints[0] <= 0 || attribute.Ints[1] <= 0 {
			return fmt.Errorf("%w: %s requires two positive values", graph.ErrInvalidModel, attribute.Name)
		}

		pair := [2]int64{attribute.Ints[0], attribute.Ints[1]}
		switch attribute.Name {
		case "kernel_shape":
			c.Kernel, c.KernelSet = pair, true
		case "strides":
			c.Strides = pair
		case "dilations":
			c.Dilations = pair
		}
	case "pads":
		if len(attribute.Ints) != 4 {
			return fmt.Errorf("%w: pads requires four values", graph.ErrInvalidModel)
		}

		for axis, value := range attribute.Ints {
			if value < 0 {
				return fmt.Errorf("%w: pads must be nonnegative", graph.ErrInvalidModel)
			}

			c.Pads[axis] = value
		}

		c.PadsSet = true
	case "output_padding":
		if len(attribute.Ints) != 2 || attribute.Ints[0] < 0 || attribute.Ints[1] < 0 {
			return fmt.Errorf("%w: output_padding requires two nonnegative values", graph.ErrInvalidModel)
		}

		c.OutputPadding = [2]int64{attribute.Ints[0], attribute.Ints[1]}
	case "output_shape":
		if len(attribute.Ints) != 2 || attribute.Ints[0] < 0 || attribute.Ints[1] < 0 {
			return fmt.Errorf("%w: output_shape requires two nonnegative values", graph.ErrInvalidModel)
		}

		c.OutputShape, c.OutputShapeSet = [2]int64{attribute.Ints[0], attribute.Ints[1]}, true
	}

	return nil
}

// Shape validates concrete 2D ConvTranspose shapes and returns the output shape
// and effective padding [padTop, padLeft, padBottom, padRight].
func (c ConvTransposeConfig) Shape(shapes [][]int64, maxDim int64) (outShape []int64, pads [4]int64, err error) {
	if len(shapes) < 2 {
		return nil, pads, fmt.Errorf("%w: ConvTranspose requires input and weight shapes", graph.ErrInvalidModel)
	}

	xShape := shapes[0]
	wShape := shapes[1]
	if len(xShape) != 4 {
		return nil, pads, fmt.Errorf("%w: ConvTranspose input must be NCHW rank four", graph.ErrUnsupported)
	}

	if len(wShape) != 4 {
		return nil, pads, fmt.Errorf("%w: ConvTranspose weights must be rank four", graph.ErrInvalidModel)
	}

	if xShape[0] < 0 || xShape[1] <= 0 || xShape[2] < 0 || xShape[3] < 0 {
		return nil, pads, fmt.Errorf("%w: ConvTranspose invalid input shape", graph.ErrInvalidModel)
	}

	if wShape[0] <= 0 || wShape[1] <= 0 || wShape[2] <= 0 || wShape[3] <= 0 {
		return nil, pads, fmt.Errorf("%w: ConvTranspose weights must be positive", graph.ErrInvalidModel)
	}

	if xShape[1] != wShape[0] {
		return nil, pads, fmt.Errorf("%w: ConvTranspose input channels %d != weight channels %d", graph.ErrInvalidModel, xShape[1], wShape[0])
	}

	if xShape[1]%c.Groups != 0 {
		return nil, pads, fmt.Errorf("%w: ConvTranspose input channels %d not divisible by group %d", graph.ErrInvalidModel, xShape[1], c.Groups)
	}

	if wShape[1] > math.MaxInt64/c.Groups {
		return nil, pads, fmt.Errorf("%w: ConvTranspose output channels overflow", graph.ErrInvalidModel)
	}

	outChannels := wShape[1] * c.Groups
	if outChannels > maxDim {
		return nil, pads, fmt.Errorf("%w: ConvTranspose output channels %d exceeds limit %d", graph.ErrLimit, outChannels, maxDim)
	}

	kernel := [2]int64{wShape[2], wShape[3]}
	if c.KernelSet && kernel != c.Kernel {
		return nil, pads, fmt.Errorf("%w: kernel_shape differs from weights", graph.ErrInvalidModel)
	}

	if len(shapes) > 2 && shapes[2] != nil && (len(shapes[2]) != 1 || shapes[2][0] != outChannels) {
		return nil, pads, fmt.Errorf("%w: ConvTranspose bias must be [C_out]", graph.ErrInvalidModel)
	}

	var spatial [2]int64
	for axis := 0; axis < 2; axis++ {
		var (
			dim   int64
			begin int64
			end   int64
		)

		if dim, begin, end, err = c.axisGeometry(axis, xShape[axis+2], kernel[axis], maxDim); err != nil {
			return nil, pads, err
		}

		spatial[axis] = dim
		pads[axis], pads[axis+2] = begin, end
	}

	return []int64{xShape[0], outChannels, spatial[0], spatial[1]}, pads, nil
}

func (c ConvTransposeConfig) axisGeometry(axis int, inDim, kernel, maxDim int64) (outDim, padBegin, padEnd int64, err error) {
	stride := c.Strides[axis]
	dilation := c.Dilations[axis]
	outPad := c.OutputPadding[axis]

	if kernel-1 > (math.MaxInt64-1)/dilation {
		return 0, 0, 0, fmt.Errorf("%w: effective kernel overflow", graph.ErrInvalidModel)
	}

	effectiveKernel := (kernel-1)*dilation + 1
	if inDim == 0 {
		if c.OutputShapeSet && c.OutputShape[axis] != 0 {
			return 0, 0, 0, fmt.Errorf("%w: ConvTranspose non-zero output_shape for empty input", graph.ErrInvalidModel)
		}

		return 0, 0, 0, nil
	}

	if inDim-1 > (math.MaxInt64-effectiveKernel-outPad)/stride {
		return 0, 0, 0, fmt.Errorf("%w: ConvTranspose spatial extent overflow", graph.ErrInvalidModel)
	}

	totalBase := stride*(inDim-1) + outPad + effectiveKernel

	switch {
	case c.OutputShapeSet:
		outDim = c.OutputShape[axis]
		totalPad := totalBase - outDim
		if totalPad < 0 {
			return 0, 0, 0, fmt.Errorf("%w: ConvTranspose output_shape %d exceeds maximum %d", graph.ErrInvalidModel, outDim, totalBase)
		}

		padBegin, padEnd = splitAutoPad(c.AutoPad, totalPad)
	case c.AutoPad == "SAME_UPPER" || c.AutoPad == "SAME_LOWER":
		if inDim > math.MaxInt64/stride {
			return 0, 0, 0, fmt.Errorf("%w: ConvTranspose SAME output overflow", graph.ErrInvalidModel)
		}

		outDim = inDim * stride
		totalPad := totalBase - outDim
		if totalPad < 0 {
			return 0, 0, 0, fmt.Errorf("%w: ConvTranspose SAME total padding negative", graph.ErrInvalidModel)
		}

		padBegin, padEnd = splitAutoPad(c.AutoPad, totalPad)
	default:
		if c.AutoPad == "NOTSET" {
			padBegin, padEnd = c.Pads[axis], c.Pads[axis+2]
		}

		outDim = totalBase - padBegin - padEnd
		if outDim < 0 {
			return 0, 0, 0, fmt.Errorf("%w: ConvTranspose output spatial extent negative", graph.ErrInvalidModel)
		}
	}

	if outDim > maxDim {
		return 0, 0, 0, fmt.Errorf("%w: ConvTranspose output dimension %d exceeds limit %d", graph.ErrLimit, outDim, maxDim)
	}

	return outDim, padBegin, padEnd, nil
}

func splitAutoPad(autoPad string, totalPad int64) (begin, end int64) {
	half := totalPad / 2
	if autoPad == "SAME_LOWER" {
		return totalPad - half, half
	}

	return half, totalPad - half
}
