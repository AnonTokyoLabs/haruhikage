// Package curve provides zero-dependency motion and animation curves: easing
// functions, CSS & VMD cubic Bézier solvers, analytical damped harmonic
// springs, piecewise interpolation, repeat clocks, arc-length parameterized 3D
// Catmull-Rom splines, and deterministic SplitMix64 PRNG.
package curve

import "math"

// Easing maps normalized progress t in [0, 1] to eased progress.
type Easing func(t float32) float32

// Linear moves at constant speed.
func Linear(t float32) float32 { return t }

// EaseIn starts slowly (cubic).
func EaseIn(t float32) float32 { return t * t * t }

// EaseOut ends slowly (cubic).
func EaseOut(t float32) float32 {
	u := 1 - t
	return 1 - u*u*u
}

// EaseInOut starts and ends slowly (cubic).
func EaseInOut(t float32) float32 {
	if t < 0.5 {
		return 4 * t * t * t
	}
	u := 2 - 2*t
	return 1 - u*u*u/2
}

// Bounce applies ease forward on [0, 0.5] and backward on [0.5, 1].
func Bounce(ease Easing) Easing {
	return func(t float32) float32 {
		if t < 0.5 {
			return ease(2 * t)
		}
		return ease(2 - 2*t)
	}
}

func Clamp64(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func Clamp32(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// Smoothstep evaluates Hermite smoothstep 3t^2 - 2t^3 clamped to [0, 1].
func Smoothstep(t float64) float64 {
	t = Clamp64(t, 0, 1)
	return t * t * (3 - 2*t)
}

// Smoothstep32 evaluates float32 Hermite smoothstep 3t^2 - 2t^3 clamped to [0, 1].
func Smoothstep32(t float32) float32 {
	t = Clamp32(t, 0, 1)
	return t * t * (3 - 2*t)
}

func finiteCheck(what string, v ...float64) {
	for _, n := range v {
		if math.IsNaN(n) || math.IsInf(n, 0) {
			panic("haruhikage: " + what + " values must be finite")
		}
	}
}

// EvalCubicBezier solves B_x(t) = u on the unit cubic Bézier with control
// points (0,0), (x1,y1), (x2,y2), (1,1) via guarded Newton-Raphson with
// bisection fallback and returns B_y(t).
func EvalCubicBezier(x1, y1, x2, y2, u float64) float64 {
	if u <= 0 {
		return 0
	}
	if u >= 1 {
		return 1
	}
	if math.Abs(x1-y1) < 1e-4 && math.Abs(x2-y2) < 1e-4 {
		return u
	}
	ax := 1.0 + 3.0*(x1-x2)
	bx := 3.0 * (x2 - 2.0*x1)
	cx := 3.0 * x1

	t := u
	lo, hi := 0.0, 1.0
	for range 8 {
		x := ((ax*t+bx)*t+cx)*t - u
		if math.Abs(x) < 1e-7 {
			break
		}
		if x < 0 {
			lo = t
		} else {
			hi = t
		}
		dx := (3.0*ax*t+2.0*bx)*t + cx
		if math.Abs(dx) > 1e-6 {
			nt := t - x/dx
			if nt > lo && nt < hi {
				t = nt
				continue
			}
		}
		t = 0.5 * (lo + hi)
	}
	ay := 1.0 + 3.0*(y1-y2)
	by := 3.0 * (y2 - 2.0*y1)
	cy := 3.0 * y1
	return ((ay*t+by)*t + cy) * t
}

// CubicBezier returns the CSS cubic-bezier(x1, y1, x2, y2) easing function.
func CubicBezier(x1, y1, x2, y2 float32) Easing {
	finiteCheck("easing", float64(x1), float64(y1), float64(x2), float64(y2))
	if x1 < 0 || x1 > 1 || x2 < 0 || x2 > 1 {
		panic("haruhikage: CubicBezier's x1 and x2 must be within 0 and 1")
	}
	cx := 3 * float64(x1)
	bx := 3*float64(x2-x1) - cx
	ax := 1 - cx - bx
	cy := 3 * float64(y1)
	by := 3*float64(y2-y1) - cy
	ay := 1 - cy - by
	curveX := func(t float64) float64 { return ((ax*t+bx)*t + cx) * t }
	return func(x float32) float32 {
		if x <= 0 || x >= 1 {
			return x
		}
		X := float64(x)
		t := X
		for range 8 {
			dx := (3*ax*t+2*bx)*t + cx
			if math.Abs(dx) < 1e-6 {
				break
			}
			e := curveX(t) - X
			if math.Abs(e) < 1e-7 {
				return float32(((ay*t+by)*t + cy) * t)
			}
			t -= e / dx
		}
		lo, hi := 0.0, 1.0
		t = X
		for range 40 {
			v := curveX(t)
			if math.Abs(v-X) < 1e-7 {
				break
			}
			if v < X {
				lo = t
			} else {
				hi = t
			}
			t = (lo + hi) / 2
		}
		return float32(((ay*t+by)*t + cy) * t)
	}
}
