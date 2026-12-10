// Package profile defines the exact model envelopes audited by the runtime.
package profile

// Accepts reports the tested standard-domain profiles. Gaps are unsupported.
func Accepts(ir int64, domain string, opset int64) (accepted bool) {
	return ir >= 6 && ir <= 10 && domain == "" && opset >= 11 && opset <= 21
}
