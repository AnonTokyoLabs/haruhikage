package curve

import "time"

// Extrapolate controls Interpolate behavior outside [in[0], in[last]].
type Extrapolate uint8

const (
	Clamp Extrapolate = iota
	Extend
	IdentityExtrapolate
)

// Interpolation configures easing and boundary extrapolation for Interpolate.
type Interpolation struct {
	Easing      Easing
	Left, Right Extrapolate
}

// Interpolate maps x from strictly increasing inputs in to matching outputs out.
func Interpolate(x float64, in, out []float64, o ...Interpolation) float64 {
	if len(in) < 2 || len(in) != len(out) {
		panic("haruhikage: Interpolate takes as many inputs as outputs, two at least")
	}
	for i := 1; i < len(in); i++ {
		if !(in[i] > in[i-1]) {
			panic("haruhikage: Interpolate's inputs must increase")
		}
	}
	var opt Interpolation
	if len(o) > 0 {
		opt = o[0]
	}
	if x < in[0] {
		switch opt.Left {
		case Clamp:
			return out[0]
		case IdentityExtrapolate:
			return x
		}
	}
	last := len(in) - 1
	if x > in[last] {
		switch opt.Right {
		case Clamp:
			return out[last]
		case IdentityExtrapolate:
			return x
		}
	}
	i := 0
	for i < last-1 && x > in[i+1] {
		i++
	}
	t := (x - in[i]) / (in[i+1] - in[i])
	if opt.Easing != nil && t >= 0 && t <= 1 {
		t = float64(opt.Easing(float32(t)))
	}
	return out[i] + t*(out[i+1]-out[i])
}

// AnimProgress evaluates normalized animation progress (and completion) for a
// timed eased transition or, when duration <= 0, an analytical spring.
func AnimProgress(elapsed, delay, duration time.Duration, ease Easing, sp SpringOptions) (float32, bool) {
	if delay > 0 {
		elapsed -= delay
		if elapsed <= 0 {
			return 0, false
		}
	}
	if duration > 0 {
		if elapsed >= duration {
			return 1, true
		}
		u := float32(elapsed) / float32(duration)
		if ease != nil {
			u = ease(u)
		}
		return u, false
	}
	if sp == (SpringOptions{}) {
		sp = Snappy
	}
	settle := sp.SettleTime()
	if settle > 0 && elapsed >= settle {
		return 1, true
	}
	return float32(sp.Progress(elapsed)), false
}

// RepeatClock folds elapsed time into a repeating/alternating cycle of length
// total with optional initial delay and per-repeat gap repDelay. repeat < 0
// repeats forever; repeat == 0 plays once.
func RepeatClock(elapsed, total time.Duration, repeat int, alternate bool, delay, repDelay time.Duration) (time.Duration, bool) {
	if total <= 0 {
		return 0, true
	}
	if delay > 0 {
		if elapsed < delay {
			return 0, false
		}
		elapsed -= delay
	}
	cycle := total + repDelay
	if cycle <= 0 {
		return total, true
	}
	if repeat == 0 {
		if elapsed >= total {
			return total, true
		}
		return elapsed, false
	}
	idx := int(elapsed / cycle)
	if repeat > 0 && idx > repeat {
		if alternate && repeat%2 == 1 {
			return 0, true
		}
		return total, true
	}
	rem := elapsed - time.Duration(idx)*cycle
	if rem > total {
		rem = total
	}
	if alternate && idx%2 == 1 {
		rem = total - rem
	}
	return rem, false
}
