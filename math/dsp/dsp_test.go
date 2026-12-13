package dsp

import (
	"math"
	"testing"
)

func TestFFTSinePeak(t *testing.T) {
	const n = 64
	const bin = 7
	re, im := make([]float64, n), make([]float64, n)
	for i := range n {
		re[i] = math.Cos(2 * math.Pi * float64(bin*i) / float64(n))
	}
	FFT(re, im)
	peak := math.Hypot(re[bin], im[bin])
	if math.Abs(peak-n/2.0) > 1e-9 {
		t.Fatalf("FFT bin %d mag = %v, want %v", bin, peak, n/2.0)
	}
	if mag0 := math.Hypot(re[0], im[0]); mag0 > 1e-9 {
		t.Fatalf("DC bin = %v, want 0", mag0)
	}
}

func TestWindowsAndBessel(t *testing.T) {
	if Sinc(0) != 1 || math.Abs(Sinc(1)) > 1e-12 {
		t.Fatal("Sinc mismatch")
	}
	if math.Abs(BesselI0(0)-1) > 1e-12 || math.Abs(Kaiser(0, 7.857)-1) > 1e-12 {
		t.Fatal("BesselI0/Kaiser mismatch")
	}
	if Hann(0, 16) != 0 || math.Abs(Hann(8, 17)-1) > 1e-12 {
		t.Fatal("Hann mismatch")
	}
	w := HalfHannWindow32(32)
	for i := range 32 {
		if sum := w[i] + w[31-i]; math.Abs(float64(sum-1)) > 1e-5 {
			t.Fatalf("HalfHann complementarity[%d] = %v", i, sum)
		}
	}
}

func TestBiquadPeakingEQ(t *testing.T) {
	// 0 dB peaking EQ must act as unity pass-through.
	eq := PeakingEQ(48000, 2200, 0.85, 0)
	for i := range 64 {
		x := math.Sin(float64(i) * 0.3)
		if y := eq.Process(x); math.Abs(y-x) > 1e-9 {
			t.Fatalf("0 dB EQ[%d] = %v, want %v", i, y, x)
		}
	}
	// -6 dB cut at center frequency should attenuate a 2200 Hz sine by ~0.5x.
	cut := PeakingEQ(48000, 2200, 0.85, -6.0206)
	var peakOut float64
	for i := range 2048 {
		x := math.Sin(2 * math.Pi * 2200 * float64(i) / 48000)
		y := cut.Process(x)
		if i > 1024 && math.Abs(y) > peakOut {
			peakOut = math.Abs(y)
		}
	}
	if math.Abs(peakOut-0.5) > 0.02 {
		t.Fatalf("-6 dB peaking EQ steady-state gain = %v, want ~0.5", peakOut)
	}
}
