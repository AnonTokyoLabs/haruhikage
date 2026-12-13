package haruhikage

import (
	"math"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/math/curve"
)

// Frame describes the current frame (or motion-blur sub-frame sample) of a
// composition or sub-sequence.
type Frame struct {
	// Count is the total number of frames in the composition or sequence.
	Count int
	// FPS is the composition's frame rate.
	FPS float64

	index int
	sub   float64
	up    *Frame
	from  int
	loop  int
	// audioSink receives per-frame Audio calls when collecting a soundtrack.
	audioSink *audioCollector
}

// FrameAt creates a standalone Frame at integer frame index of count at fps.
func FrameAt(index, count int, fps float64) Frame {
	return Frame{index: index, Count: count, FPS: fps}
}

// FrameAtExact creates a standalone Frame at index + sub (typically sub <= 0
// for motion-blur shutter samples) of count at fps.
func FrameAtExact(index int, sub float64, count int, fps float64) Frame {
	return Frame{index: index, sub: sub, Count: count, FPS: fps}
}

func (f Frame) at() (int, float64) {
	if f.up == nil {
		return f.index, f.sub
	}
	i, sub := f.up.at()
	g := i - f.from
	if f.loop > 0 {
		g = ((g % f.loop) + f.loop) % f.loop
		if g == 0 && sub < 0 && i-f.from != 0 {
			g = f.loop
		}
	}
	return g, sub
}

// Index returns the integer frame index (from 0).
func (f Frame) Index() int {
	i, _ := f.at()
	return i
}

// Exact returns the fractional frame index (Index + sub-frame motion-blur offset).
func (f Frame) Exact() float64 {
	i, sub := f.at()
	return float64(i) + sub
}

// Time returns the timestamp of this frame from the start of the composition/sequence.
func (f Frame) Time() time.Duration {
	return time.Duration(math.Round(f.Exact() * float64(time.Second) / f.fps()))
}

// Seconds returns Time in seconds.
func (f Frame) Seconds() float64 { return f.Exact() / f.fps() }

// Progress returns normalized progress in [0, 1] across Count frames.
func (f Frame) Progress() float64 {
	if f.Count <= 1 {
		return 1
	}
	return min(max(f.Exact()/float64(f.Count-1), 0), 1)
}

func (f Frame) fps() float64 {
	if f.FPS > 0 {
		return f.FPS
	}
	return defaultFPS
}

// Frames converts duration d to rounded frame count at f's FPS.
func (f Frame) Frames(d time.Duration) int {
	return int(math.Round(d.Seconds() * f.fps()))
}

// Shift returns a sub-frame view of count frames starting at from.
// If count <= 0, it runs to the end of f.
func (f Frame) Shift(from, count int) Frame {
	if count <= 0 {
		count = f.Count - from
	}
	up := f
	return Frame{Count: count, FPS: f.FPS, up: &up, from: from, audioSink: f.audioSink}
}

// Shows reports whether f's index falls within [0, Count).
func (f Frame) Shows() bool {
	i := f.Index()
	return i >= 0 && i < f.Count
}

// Loop returns a repeating view of count frames (Index modulo count).
func (f Frame) Loop(count int) Frame {
	if count <= 0 {
		panic("haruhikage: Loop takes a positive count")
	}
	up := f
	return Frame{Count: count, FPS: f.FPS, up: &up, loop: count, audioSink: f.audioSink}
}

// Sequence runs fn with f.Shift(from, count) only while that sequence is active
// (g.Shows() is true).
func (f Frame) Sequence(from, count int, fn func(f Frame)) {
	g := f.Shift(from, count)
	if g.Shows() && fn != nil {
		fn(g)
	}
}

// Interpolate maps f.Exact() from keyframe times in to values out.
func (f Frame) Interpolate(in, out []float64, o ...Interpolation) float64 {
	return Interpolate(f.Exact(), in, out, o...)
}

// InterpolateColor maps f.Exact() from keyframe times in to colors out.
func (f Frame) InterpolateColor(in []float64, out []Color, o ...Interpolation) Color {
	return InterpolateColor(f.Exact(), in, out, o...)
}

// Spring evaluates a damped spring starting at frame 0 of f.
func (f Frame) Spring(o SpringOptions) float64 {
	return o.Progress(f.Time())
}

// SpringIn evaluates a damped spring scaled to settle in exactly frames frames.
func (f Frame) SpringIn(o SpringOptions, frames int) float64 {
	if frames <= 0 {
		return 1
	}
	settle := o.SettleTime()
	t := time.Duration(float64(settle) * f.Exact() / float64(frames))
	return o.Progress(t)
}

// Extrapolate controls Interpolate behavior outside [in[0], in[last]].
type Extrapolate = curve.Extrapolate

const (
	Clamp               = curve.Clamp
	Extend              = curve.Extend
	IdentityExtrapolate = curve.IdentityExtrapolate
)

// Interpolation configures easing and boundary extrapolation for Interpolate.
type Interpolation = curve.Interpolation

// Interpolate maps x from strictly increasing inputs in to matching outputs out.
func Interpolate(x float64, in, out []float64, o ...Interpolation) float64 {
	return curve.Interpolate(x, in, out, o...)
}

// InterpolateColor maps x from in to colors out, mixing in sRGB and clamping outside in.
func InterpolateColor(x float64, in []float64, out []Color, o ...Interpolation) Color {
	if len(in) < 2 || len(in) != len(out) {
		panic("haruhikage: InterpolateColor takes as many inputs as outputs, two at least")
	}
	idx := make([]float64, len(in))
	for i := range idx {
		idx[i] = float64(i)
	}
	var opt Interpolation
	if len(o) > 0 {
		opt = o[0]
	}
	p := Interpolate(x, in, idx, Interpolation{Easing: opt.Easing})
	i := min(int(p), len(out)-2)
	return out[i].Mix(out[i+1], float32(p-float64(i)))
}
