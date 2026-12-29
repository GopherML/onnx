package graph

import (
	"context"

	"github.com/GopherML/onnx/internal/decode"
	"github.com/GopherML/onnx/internal/onnxpb"
)

// Build validates a complete decoded model and snapshots the whole named graph.
// encodedBytes must be the actual original encoded length, never proto.Size.
// Apply bounded wire parsing first; do not mutate model during this call. No wire
// message or decoder is retained. Operator/schema validation belongs to RT-07.
func Build(ctx context.Context, model *onnxpb.ModelProto, encodedBytes int64, limits Limits) (out *Graph, err error) {
	var g Graph
	if err = g.build(ctx, model, encodedBytes, limits, nil); err != nil {
		return nil, err
	}

	return &g, nil
}

// BuildWithResolver also resolves external tensors through an explicit resolver.
// It retains neither the resolver nor its readers after this synchronous call.
func BuildWithResolver(ctx context.Context, model *onnxpb.ModelProto, encodedBytes int64, limits Limits, resolver decode.ExternalDataResolver) (out *Graph, err error) {
	var g Graph
	if err = g.build(ctx, model, encodedBytes, limits, resolver); err != nil {
		return nil, err
	}

	return &g, nil
}

// Graph owns an immutable structural snapshot. All record accessors copy slices;
// shared Constants expose no writable backend storage. Accessors may be called
// concurrently after a successful Build.
type Graph struct {
	metadata         Metadata
	inputs           []ValueInfo
	outputs          []ValueInfo
	nodes            []Node
	values           []Value
	indices          map[string]int
	loadBytes        int64
	initializerBytes int64
}

func (g *Graph) build(ctx context.Context, model *onnxpb.ModelProto, encodedBytes int64, limits Limits, resolver decode.ExternalDataResolver) (err error) {
	var b *builder

	if b, err = newBuilder(ctx, model, encodedBytes, limits, g, resolver); err != nil {
		return err
	}

	if err = b.build(model); err != nil {
		return err
	}

	g.loadBytes, g.initializerBytes = b.decoder.Usage()
	return nil
}

// Metadata returns an independent descriptive snapshot.
func (g *Graph) Metadata() (metadata Metadata) { return g.metadata.clone() }

// Inputs returns input contracts in declaration order, including default flags.
func (g *Graph) Inputs() (inputs []ValueInfo) {
	inputs = make([]ValueInfo, len(g.inputs))
	for index, input := range g.inputs {
		inputs[index] = input.clone()
	}
	return inputs
}

// Outputs returns output contracts in declaration order.
func (g *Graph) Outputs() (outputs []ValueInfo) {
	outputs = make([]ValueInfo, len(g.outputs))
	for index, output := range g.outputs {
		outputs[index] = output.clone()
	}
	return outputs
}

// Nodes returns every node in validated order, including unused output paths.
func (g *Graph) Nodes() (nodes []Node) {
	nodes = make([]Node, len(g.nodes))
	for index, node := range g.nodes {
		nodes[index] = node.clone()
	}
	return nodes
}

// Values returns distinct producers in source/declared node order.
func (g *Graph) Values() (values []Value) {
	values = make([]Value, len(g.values))
	for index, value := range g.values {
		values[index] = value.clone()
	}
	return values
}

// Value returns an independent named record when a producer exists.
func (g *Graph) Value(name string) (value Value, found bool) {
	var index int
	if index, found = g.indices[name]; !found {
		return value, false
	}

	return g.values[index].clone(), true
}

// Usage returns conservative load payload and owned constant numerical bytes.
// Snapshot slice payloads are included; Go object/header overhead is excluded.
func (g *Graph) Usage() (loadBytes, initializerBytes int64) {
	return g.loadBytes, g.initializerBytes
}

// SnapshotBytes returns a conservative logical byte bound for the structural
// slices copied by Metadata, Inputs, Outputs, Values, and Nodes. Immutable
// shared Constant numerical storage is excluded because those accessors share
// *Constant pointers without copying tensor payloads.
func (g *Graph) SnapshotBytes() (bytes int64) {
	if g == nil {
		return 0
	}

	bytes += metadataSnapshotBytes(g.metadata)
	for _, input := range g.inputs {
		bytes += valueInfoSnapshotBytes(input)
	}
	for _, output := range g.outputs {
		bytes += valueInfoSnapshotBytes(output)
	}
	for _, value := range g.values {
		bytes += 64 + int64(len(value.Name))
		for _, decl := range value.Declarations {
			bytes += valueInfoSnapshotBytes(decl)
		}
	}
	for _, node := range g.nodes {
		bytes += nodeSnapshotBytes(node)
	}
	return bytes
}

func metadataSnapshotBytes(m Metadata) (bytes int64) {
	bytes = 64 + int64(len(m.Name)+len(m.Producer)+len(m.ProducerVersion)+len(m.ModelDomain)+len(m.DocString)+len(m.GraphDocString))
	bytes += propertiesSnapshotBytes(m.Properties)
	bytes += propertiesSnapshotBytes(m.GraphProperties)
	for _, ann := range m.Annotations {
		bytes += 64 + int64(len(ann.Tensor)) + propertiesSnapshotBytes(ann.Parameters)
	}
	return bytes
}

func propertiesSnapshotBytes(props []Property) (bytes int64) {
	for _, prop := range props {
		bytes += 32 + int64(len(prop.Key)+len(prop.Value))
	}
	return bytes
}

func valueInfoSnapshotBytes(v ValueInfo) (bytes int64) {
	bytes = 64 + int64(len(v.Name)+len(v.DocString)+len(v.Denotation))
	for _, dim := range v.Dimensions {
		bytes += 32 + int64(len(dim.Symbol)+len(dim.Denotation))
	}
	bytes += propertiesSnapshotBytes(v.Metadata)
	return bytes
}

func nodeSnapshotBytes(n Node) (bytes int64) {
	bytes = 64 + int64(len(n.Name)+len(n.Domain)+len(n.Operator)+len(n.DocString))
	for _, input := range n.Inputs {
		bytes += 16 + int64(len(input))
	}
	for _, output := range n.Outputs {
		bytes += 16 + int64(len(output))
	}
	bytes += propertiesSnapshotBytes(n.Metadata)
	for _, attr := range n.Attributes {
		bytes += attributeSnapshotBytes(attr)
	}
	return bytes
}

func attributeSnapshotBytes(a Attribute) (bytes int64) {
	bytes = 64 + int64(len(a.Name)+len(a.DocString)+len(a.String))
	bytes += int64(len(a.Floats)) * 4
	bytes += int64(len(a.Ints)) * 8
	bytes += int64(len(a.Tensors)) * 8
	for _, s := range a.Strings {
		bytes += 24 + int64(len(s))
	}
	return bytes
}
