package operators

import (
	"slices"

	"github.com/GopherML/neuralnetwork/tensor"
	"github.com/GopherML/onnx/internal/graph"
)

// fixedStepBytes bounds scalar payload, including both CNN configs and version flags.
const fixedStepBytes int64 = 424

// CaptureBinding maps a parent-plan value index to a subgraph value index.
type CaptureBinding struct {
	ParentIndex   int
	SubgraphIndex int
}

// Step identifies a resolved node and value-table slots. Empty optional slots
// use -1. Gemm coefficients and Softmax axis contain resolved ONNX defaults.
// Constant shares an immutable tensor attribute without allocating numeric data.
type Step struct {
	Index                    int
	Name                     string
	Domain                   string
	Operator                 string
	Opset                    int64
	SchemaVersion            int64
	DocString                string
	Metadata                 []graph.Property
	Inputs                   []int
	Outputs                  []int
	Constant                 *graph.Constant
	CNN                      CNNConfig
	ConvTranspose            ConvTransposeConfig
	Gemm                     tensor.GemmConfig
	AllowZero                bool
	ShapeStart               int64
	ShapeEnd                 int64
	ShapeEndSet              bool
	Axis                     int64
	Axes                     []int64
	AxesSet                  bool
	KeepDims                 bool
	NoopWithEmptyAxes        bool
	SelectLastIndex          bool
	Alpha                    float32
	Beta                     float32
	Epsilon                  float32
	Approximate              string
	Permutation              []int64
	PermutationSet           bool
	Split                    []int64
	SplitSet                 bool
	NumOutputs               int64
	NumOutputsSet            bool
	FillType                 tensor.DataType
	FillFloat32              float32
	FillInt64                int64
	FillBool                 bool
	FillInt32                int32
	FillFloat16              uint16
	CastTo                   tensor.DataType
	CastSaturate             bool
	PadMode                  string
	TriluUpper               bool
	ResizeMode               string
	ResizeCoordMode          string
	ResizeNearestMode        string
	ResizeKeepAspectRatio    string
	ResizeCubicCoeffA        float32
	ResizeExtrapolationValue float32
	QDQOutputDType           int64
	TopKLargest              bool
	TopKSorted               bool
	GridSampleMode           string
	GridSamplePaddingMode    string
	GridSampleAlignCorners   bool
	EinsumEquation           string
	ThenBranch               *Plan
	ElseBranch               *Plan
	ThenCaptures             []CaptureBinding
	ElseCaptures             []CaptureBinding
}

func (s Step) clone() (out Step) {
	out = s
	out.Metadata = slices.Clone(s.Metadata)
	out.Inputs = slices.Clone(s.Inputs)
	out.Outputs = slices.Clone(s.Outputs)
	out.Axes = slices.Clone(s.Axes)
	out.Permutation = slices.Clone(s.Permutation)
	out.Split = slices.Clone(s.Split)
	out.ThenCaptures = slices.Clone(s.ThenCaptures)
	out.ElseCaptures = slices.Clone(s.ElseCaptures)
	return out
}
