package curve

import (
	"math"
	"time"
)

const defaultSpringDuration = 500 * time.Millisecond

// Predefined spring presets matching SwiftUI/Motion feel.
var (
	Smooth = SpringOptions{Duration: defaultSpringDuration}
	Snappy = SpringOptions{Duration: defaultSpringDuration, Bounce: 0.15}
	Bouncy = SpringOptions{Duration: defaultSpringDuration, Bounce: 0.3}
)

// SpringOptions describes a damped harmonic spring either perceptually
// (Duration and Bounce) or physically (Mass, Stiffness, and Damping).
type SpringOptions struct {
	// Duration is the undamped spring period (500 ms when zero).
	Duration                 time.Duration
	Bounce                   float64
	Mass, Stiffness, Damping float64
	Precision                float64
	Velocity                 float32
}

func (o SpringOptions) physics() (m, k, c, eps float64) {
	finiteCheck("spring", o.Bounce, o.Mass, o.Stiffness, o.Damping, o.Precision, float64(o.Velocity))
	if o.Mass < 0 || o.Stiffness < 0 || o.Damping < 0 || o.Precision < 0 || o.Duration < 0 {
		panic("haruhikage: spring options must not be negative")
	}
	m, eps = o.Mass, o.Precision
	if m == 0 {
		m = 1
	}
	if eps == 0 {
		eps = 0.001
	}
	if o.Stiffness != 0 || o.Damping != 0 {
		if o.Duration != 0 || o.Bounce != 0 {
			panic("haruhikage: a spring takes Duration and Bounce or Stiffness and Damping, not both")
		}
		k, c = o.Stiffness, o.Damping
		if k == 0 {
			k = 170
		}
		if c == 0 {
			c = 26
		}
	} else {
		if o.Bounce <= -1 || o.Bounce >= 1 {
			panic("haruhikage: spring Bounce must be between -1 and 1")
		}
		d := o.Duration
		if d == 0 {
			d = defaultSpringDuration
		}
		w := 2 * math.Pi / d.Seconds()
		ratio := 1 - o.Bounce
		if o.Bounce < 0 {
			ratio = 1 / (1 + o.Bounce)
		}
		k, c = w*w*m, 2*ratio*w*m
	}
	if w, a := k/m, c/m; math.IsInf(w, 0) || math.IsInf(a, 0) || w == 0 || a == 0 || math.IsNaN(w) || math.IsNaN(a) {
		panic("haruhikage: spring options exceed numerical range")
	}
	return m, k, c, eps
}

// Progress returns the spring position going from 0 to 1 at elapsed time t.
func (o SpringOptions) Progress(t time.Duration) float64 {
	m, k, c, _ := o.physics()
	if t <= 0 {
		return 0
	}
	x, _ := SolveSpring(-1, 0, m, k, c, t.Seconds())
	return 1 + x
}

// SettleTime returns how long the spring takes to settle within Precision of 1.
func (o SpringOptions) SettleTime() time.Duration {
	m, k, c, eps := o.physics()
	x, v := -1.0, 0.0
	const step = time.Millisecond
	for t := step; t <= time.Minute; t += step {
		x, v = SolveSpring(x, v, m, k, c, step.Seconds())
		if math.Abs(x) <= eps && math.Abs(v) <= eps*math.Sqrt(k/m) {
			return t
		}
	}
	return time.Minute
}

// SolveSpring analytically integrates a 1D damped harmonic oscillator
// m*x'' + c*x' + k*x = 0 over step dt seconds from (x, v).
func SolveSpring(x, v, m, k, c, dt float64) (float64, float64) {
	if x == 0 && v == 0 {
		return 0, 0
	}
	w := math.Sqrt(k / m)
	a := (c / m) / 2
	switch d := a*a - w*w; {
	case math.Abs(d) < 1e-8*w*w:
		b := v + a*x
		decay := math.Exp(-a * dt)
		return (x + b*dt) * decay, (v - a*b*dt) * decay
	case d < 0:
		f := math.Sqrt(-d)
		sn, cs := math.Sincos(f * dt)
		b := (v + a*x) / f
		decay := math.Exp(-a * dt)
		y := x*cs + b*sn
		return y * decay, (f*(-x*sn+b*cs) - a*y) * decay
	default:
		f := math.Sqrt(d)
		r1 := -w * w / (a + f)
		r2 := -a - f
		c1 := (v - r2*x) / (r1 - r2)
		c2 := x - c1
		u, z := c1*math.Exp(r1*dt), c2*math.Exp(r2*dt)
		return u + z, r1*u + r2*z
	}
}
