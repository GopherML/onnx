package onnx

// SessionGPUStats reports Metal execution counters from the most recent
// completed or attempted Run on a Session, along with cached activation storage.
//
// DeviceOps counts GPU-executed operators. Operators folded into a preceding
// operator at load time (such as BatchNormalization folded into Conv) execute
// as part of the fused GPU dispatch and increment neither DeviceOps nor
// HostFallbackOps.
type SessionGPUStats struct {
	Active            bool
	DeviceOps         int
	HostFallbackOps   int
	ScopeSubmits      int
	HostUploads       int
	HostDownloads     int
	ActivationBuffers int
	ActivationBytes   uint64
}
