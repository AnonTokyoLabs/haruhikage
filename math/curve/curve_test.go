package curve

import (
	"math"
	"testing"
	"time"
)

func TestEasingAndBezier(t *testing.T) {
	if EaseIn(0.5) != 0.125 || math.Abs(float64(EaseOut(0.5)-0.875)) > 1e-6 {
		t.Fatal("cubic easings mismatch")
	}
	if Smoothstep(0.5) != 0.5 || Smoothstep(-1) != 0 || Smoothstep(2) != 1 {
		t.Fatal("Smoothstep mismatch")
	}
	cb := CubicBezier(0.25, 0.1, 0.25, 1.0)
	v1 := float64(cb(0.5))
	v2 := EvalCubicBezier(0.25, 0.1, 0.25, 1.0, 0.5)
	if math.Abs(v1-v2) > 1e-5 {
		t.Fatalf("CubicBezier vs EvalCubicBezier: %v vs %v", v1, v2)
	}
}

func TestSpringAndInterpolate(t *testing.T) {
	if p := Snappy.Progress(Snappy.SettleTime()); math.Abs(p-1) > 0.01 {
		t.Fatalf("Snappy at SettleTime = %v", p)
	}
	if v := Interpolate(15, []float64{10, 20}, []float64{100, 200}); v != 150 {
		t.Fatalf("Interpolate = %v", v)
	}
	if v := Interpolate(5, []float64{10, 20}, []float64{100, 200}, Interpolation{Left: Extend}); v != 50 {
		t.Fatalf("Interpolate Extend = %v", v)
	}
	pos, done := RepeatClock(1500*time.Millisecond, time.Second, 2, true, 0, 0)
	if done || pos != 500*time.Millisecond {
		t.Fatalf("RepeatClock = (%v, %v)", pos, done)
	}
}

func TestCatmullRomAndPRNG(t *testing.T) {
	pts := []float32{0, 0, 0, 10, 0, 0, 20, 0, 0}
	pos, tan, length := EvalCatmullRom3D(pts, false, 0.5, 0.5)
	if math.Abs(float64(pos[0]-10)) > 0.1 || math.Abs(float64(tan[0]-1)) > 1e-3 || math.Abs(float64(length-20)) > 0.2 {
		t.Fatalf("EvalCatmullRom3D = pos:%v tan:%v len:%v", pos, tan, length)
	}
	r1, r2 := HashFloat64("anon-seed"), HashFloat64("anon-seed")
	if r1 != r2 || r1 < 0 || r1 >= 1 {
		t.Fatalf("HashFloat64 = %v, %v", r1, r2)
	}
	if HashFloat64("a") == HashFloat64("b") {
		t.Fatal("HashFloat64 collision")
	}
}
