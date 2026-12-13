// Package dsp provides zero-dependency digital signal processing math:
// Radix-2 FFT, window functions (Hann, Kaiser), normalized sinc and Bessel I0,
// and Direct Form II Transposed biquad IIR filters.
package dsp

import "math"

// FFT computes an in-place Radix-2 Cooley-Tukey discrete Fourier transform on
// slices re and im whose length must be a power of two.
func FFT(re, im []float64) {
	n := len(re)
	if n <= 1 {
		return
	}
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	for size := 2; size <= n; size <<= 1 {
		half := size >> 1
		ang := -2.0 * math.Pi / float64(size)
		wStepRe, wStepIm := math.Cos(ang), math.Sin(ang)
		for start := 0; start < n; start += size {
			wRe, wIm := 1.0, 0.0
			for k := range half {
				i0, i1 := start+k, start+k+half
				uRe, uIm := re[i0], im[i0]
				vRe, vIm := re[i1]*wRe-im[i1]*wIm, re[i1]*wIm+im[i1]*wRe
				re[i0], im[i0] = uRe+vRe, uIm+vIm
				re[i1], im[i1] = uRe-vRe, uIm-vIm
				wRe, wIm = wRe*wStepRe-wIm*wStepIm, wRe*wStepIm+wIm*wStepRe
			}
		}
	}
}

// NextPow2Clamped returns the smallest power of two >= n (starting from lo),
// clamped to [lo, hi].
func NextPow2Clamped(n, lo, hi int) int {
	if n <= lo {
		return lo
	}
	if n >= hi {
		return hi
	}
	p := lo
	for p < n && p < hi {
		p <<= 1
	}
	return p
}

// Hann returns sample i of a symmetric n-point Hann window.
func Hann(i, n int) float64 {
	if n <= 1 {
		return 1
	}
	return 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(n-1)))
}

// HalfHannWindow32 returns a rising n-point half-Hann fade curve
// sin²(π/2 · (j+0.5)/n) whose complementary pairs sum to 1 (WSOLA overlap-add).
func HalfHannWindow32(n int) []float32 {
	win := make([]float32, n)
	for j := range win {
		s := math.Sin(math.Pi / 2 * (float64(j) + 0.5) / float64(n))
		win[j] = float32(s * s)
	}
	return win
}

// Sinc returns the normalized sinc function sin(πx)/(πx) (1 at x = 0).
func Sinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	return math.Sin(math.Pi*x) / (math.Pi * x)
}

// BesselI0 returns the modified Bessel function of the first kind, order zero.
func BesselI0(x float64) float64 {
	sum, term := 1.0, 1.0
	for k := 1; term > 1e-12*sum; k++ {
		h := x / 2 / float64(k)
		term *= h * h
		sum += term
	}
	return sum
}

// Kaiser returns the Kaiser window evaluated at u ∈ [-1, 1] with shape beta.
func Kaiser(u, beta float64) float64 {
	return BesselI0(beta*math.Sqrt(max(1-u*u, 0))) / BesselI0(beta)
}

// Biquad is a second-order IIR filter implemented in Direct Form II Transposed.
type Biquad struct {
	B0, B1, B2 float64
	A1, A2     float64
	Z1, Z2     float64
}

// PeakingEQ constructs a peaking EQ biquad (Audio EQ Cookbook).
func PeakingEQ(sampleRate, freqHz, q, gainDb float64) Biquad {
	a := math.Pow(10.0, gainDb/40.0)
	w0 := 2.0 * math.Pi * freqHz / sampleRate
	cosW := math.Cos(w0)
	alpha := math.Sin(w0) / (2.0 * q)

	nb0 := 1.0 + alpha*a
	nb1 := -2.0 * cosW
	nb2 := 1.0 - alpha*a
	na0 := 1.0 + alpha/a
	na1 := -2.0 * cosW
	na2 := 1.0 - alpha/a

	invA0 := 1.0 / na0
	return Biquad{
		B0: nb0 * invA0,
		B1: nb1 * invA0,
		B2: nb2 * invA0,
		A1: na1 * invA0,
		A2: na2 * invA0,
	}
}

// LowPass constructs a 2nd-order low-pass biquad (Audio EQ Cookbook).
func LowPass(sampleRate, freqHz, q float64) Biquad {
	w0 := 2.0 * math.Pi * freqHz / sampleRate
	cosW := math.Cos(w0)
	alpha := math.Sin(w0) / (2.0 * q)
	invA0 := 1.0 / (1.0 + alpha)
	return Biquad{
		B0: ((1.0 - cosW) * 0.5) * invA0,
		B1: (1.0 - cosW) * invA0,
		B2: ((1.0 - cosW) * 0.5) * invA0,
		A1: (-2.0 * cosW) * invA0,
		A2: (1.0 - alpha) * invA0,
	}
}

// HighPass constructs a 2nd-order high-pass biquad (Audio EQ Cookbook).
func HighPass(sampleRate, freqHz, q float64) Biquad {
	w0 := 2.0 * math.Pi * freqHz / sampleRate
	cosW := math.Cos(w0)
	alpha := math.Sin(w0) / (2.0 * q)
	invA0 := 1.0 / (1.0 + alpha)
	return Biquad{
		B0: ((1.0 + cosW) * 0.5) * invA0,
		B1: -(1.0 + cosW) * invA0,
		B2: ((1.0 + cosW) * 0.5) * invA0,
		A1: (-2.0 * cosW) * invA0,
		A2: (1.0 - alpha) * invA0,
	}
}

// Process filters one sample using Direct Form II Transposed.
func (b *Biquad) Process(x float64) float64 {
	y := b.B0*x + b.Z1
	b.Z1 = b.B1*x - b.A1*y + b.Z2
	b.Z2 = b.B2*x - b.A2*y
	return y
}

// Reset clears the filter delay state.
func (b *Biquad) Reset() { b.Z1, b.Z2 = 0, 0 }
