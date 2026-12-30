package geom

import "math"

// NormalizeDash returns an even-length non-negative dash pattern and its total
// cycle length. Returns (nil, 0) if the pattern is empty, contains a negative
// length, or has zero total period.
func NormalizeDash[F ~float32 | ~float64](pattern []F) ([]F, F) {
	if len(pattern) == 0 {
		return nil, 0
	}
	var total F
	for _, d := range pattern {
		if d < 0 {
			return nil, 0
		}
		total += d
	}
	if total <= 0 {
		return nil, 0
	}
	if len(pattern)%2 == 1 {
		dup := make([]F, 0, len(pattern)*2)
		dup = append(dup, pattern...)
		dup = append(dup, pattern...)
		return dup, total * 2
	}
	return pattern, total
}

// StartDash locates the initial dash/gap index and remaining length for offset
// within an even-length dash pattern of positive total period.
func StartDash[F ~float32 | ~float64](pattern []F, period, offset F) (idx int, left F) {
	o := F(math.Mod(float64(offset), float64(period)))
	if o < 0 {
		o += period
	}
	for range pattern {
		if o < pattern[idx] || (o == 0 && pattern[idx] == 0) {
			break
		}
		o -= pattern[idx]
		idx = (idx + 1) % len(pattern)
	}
	rem := pattern[idx] - o
	if rem < 0 {
		rem = 0
	}
	return idx, rem
}

// Dasher cuts polylines into dashed sub-polylines while reusing internal
// scratch buffers across subpaths.
type Dasher[F ~float32 | ~float64] struct {
	// JoinClosed merges a dash that wraps across the start/end seam of a closed
	// polyline and passes fullClosed=true when the entire loop is one unbroken dash.
	JoinClosed bool
	// MaxCuts bounds total emitted dash cuts across calls (0 = unlimited).
	MaxCuts int
	// AppendRemainderOnLimit emits the remaining uncut polyline when MaxCuts is
	// reached instead of dropping it.
	AppendRemainderOnLimit bool
	// MinDist skips consecutive dash points closer than MinDist (0 = keep all).
	MinDist F
	// Cuts tracks cumulative dash cuts across Dash calls; callers reset it per path.
	Cuts int

	buf  [][2]F
	head [][2]F
}

func (d *Dasher[F]) appendPt(dst [][2]F, pt [2]F) [][2]F {
	if n := len(dst); n > 0 && d.MinDist > 0 {
		dx := float64(pt[0] - dst[n-1][0])
		dy := float64(pt[1] - dst[n-1][1])
		if math.Hypot(dx, dy) < float64(d.MinDist) {
			return dst
		}
	}
	return append(dst, pt)
}

// Dash cuts pts into dashes using an even-length pattern of positive period,
// starting at offset, invoking emit for each emitted dash segment.
// The seg slice passed to emit is backed by internal scratch storage; callers
// that retain it beyond emit must clone it.
func (d *Dasher[F]) Dash(
	pts [][2]F, closed bool, pattern []F, period, offset F,
	emit func(seg [][2]F, dir [2]F, fullClosed bool),
) {
	n := len(pts)
	if n == 0 || len(pattern) == 0 || period <= 0 {
		return
	}
	if d.MaxCuts > 0 && d.Cuts >= d.MaxCuts {
		return
	}
	k, left := StartDash(pattern, period, offset)
	on := k%2 == 0
	segs := n - 1
	if closed && n > 1 {
		segs = n
	}
	first, waiting := true, false
	dash := d.buf[:0]
	if on {
		dash = append(dash, pts[0])
	}
	dir := [2]F{1, 0}

	for s := range segs {
		a, c := pts[s], pts[(s+1)%n]
		l := F(math.Hypot(float64(c[0]-a[0]), float64(c[1]-a[1])))
		if l <= 0 {
			continue
		}
		dir = [2]F{(c[0] - a[0]) / l, (c[1] - a[1]) / l}
		pos := F(0)
		for l-pos > left {
			pos += left
			t := pos / l
			pt := [2]F{a[0] + (c[0]-a[0])*t, a[1] + (c[1]-a[1])*t}
			if on {
				dash = d.appendPt(dash, pt)
				if d.JoinClosed && first && closed && len(dash) > 0 && dash[0] == pts[0] {
					d.head, dash = dash, d.head[:0]
					waiting = true
				} else {
					emit(dash, dir, false)
					dash = dash[:0]
				}
			} else {
				dash = append(dash, pt)
			}
			first = false
			if d.MaxCuts > 0 {
				d.Cuts++
				if d.Cuts >= d.MaxCuts {
					if d.AppendRemainderOnLimit {
						dash = append(dash[:0], pt)
						for j := s + 1; j <= segs; j++ {
							dash = d.appendPt(dash, pts[j%n])
						}
						emit(dash, dir, false)
						if waiting {
							emit(d.head, dir, false)
						}
					}
					d.buf = dash[:0]
					return
				}
			}
			on, k = !on, (k+1)%len(pattern)
			left = pattern[k]
		}
		left -= l - pos
		if on {
			dash = d.appendPt(dash, c)
		}
	}

	switch {
	case d.JoinClosed && on && first && closed:
		emit(pts, dir, true)
	case d.JoinClosed && on && waiting:
		dash = append(dash, d.head[1:]...)
		emit(dash, dir, false)
	default:
		if on && len(dash) > 0 {
			emit(dash, dir, false)
		}
		if waiting && len(d.head) > 0 {
			emit(d.head, dir, false)
		}
	}
	d.buf = dash[:0]
}
