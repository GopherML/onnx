package onnx

import "math"

// float32ToFloat16 converts IEEE 754 binary32 to binary16 bits using
// round-to-nearest-even, handling signed zero, subnormals, overflow to +-Inf,
// and NaN preservation.
func float32ToFloat16(value float32) (bits uint16) {
	f32Bits := math.Float32bits(value)
	sign := uint16((f32Bits >> 16) & 0x8000)
	exp := int((f32Bits >> 23) & 0xFF)
	mant := f32Bits & 0x007FFFFF

	if exp == 0xFF {
		if mant == 0 {
			return sign | 0x7C00
		}

		return sign | 0x7E00 | uint16(mant>>13)
	}

	if exp == 0 {
		return sign
	}

	newExp := exp - 127 + 15
	if newExp >= 31 {
		return sign | 0x7C00
	}

	if newExp <= 0 {
		if newExp < -10 {
			return sign
		}

		sig := mant | 0x00800000
		shift := uint32(14 - newExp)
		sub := sig >> shift
		half := uint32(1) << (shift - 1)
		rem := sig & ((uint32(1) << shift) - 1)
		if rem > half || (rem == half && (sub&1) != 0) {
			sub++
		}

		return sign | uint16(sub)
	}

	mant16 := mant >> 13
	rem := mant & 0x1FFF
	const half = 0x1000
	if rem > half || (rem == half && (mant16&1) != 0) {
		mant16++
		if mant16 == 0x0400 {
			mant16 = 0
			newExp++
			if newExp >= 31 {
				return sign | 0x7C00
			}
		}
	}

	return sign | uint16(newExp<<10) | uint16(mant16)
}

// float16ToFloat32 converts IEEE 754 binary16 bits to binary32 exactly,
// preserving signed zero, subnormals, +-Inf, and NaN.
func float16ToFloat32(bits uint16) (value float32) {
	sign := uint32(bits&0x8000) << 16
	exp := uint32((bits >> 10) & 0x1F)
	mant := uint32(bits & 0x03FF)

	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}

		e := uint32(127 - 14)
		for (mant & 0x0400) == 0 {
			mant <<= 1
			e--
		}

		mant &= 0x03FF
		return math.Float32frombits(sign | (e << 23) | (mant << 13))
	case 0x1F:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}

		return math.Float32frombits(sign | 0x7FC00000 | (mant << 13))
	default:
		exp32 := exp - 15 + 127
		return math.Float32frombits(sign | (exp32 << 23) | (mant << 13))
	}
}
