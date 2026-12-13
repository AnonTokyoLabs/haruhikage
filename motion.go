package haruhikage

import "github.com/AnonTokyoLabs/haruhikage/math/curve"

// Predefined spring presets matching SwiftUI/Motion feel.
var (
	Smooth = curve.Smooth
	Snappy = curve.Snappy
	Bouncy = curve.Bouncy
)

// SpringOptions describes a damped harmonic spring either perceptually
// (Duration and Bounce) or physically (Mass, Stiffness, and Damping).
type SpringOptions = curve.SpringOptions

// Easing maps normalized progress t in [0,1] to eased progress.
type Easing = curve.Easing

// Linear moves at constant speed.
func Linear(t float32) float32 { return curve.Linear(t) }

// EaseIn starts slowly (cubic).
func EaseIn(t float32) float32 { return curve.EaseIn(t) }

// EaseOut ends slowly (cubic).
func EaseOut(t float32) float32 { return curve.EaseOut(t) }

// EaseInOut starts and ends slowly (cubic).
func EaseInOut(t float32) float32 { return curve.EaseInOut(t) }

// Bounce applies ease forward on [0, 0.5] and backward on [0.5, 1].
func Bounce(ease Easing) Easing { return curve.Bounce(ease) }

// CubicBezier returns the CSS cubic-bezier(x1, y1, x2, y2) easing function.
func CubicBezier(x1, y1, x2, y2 float32) Easing { return curve.CubicBezier(x1, y1, x2, y2) }
