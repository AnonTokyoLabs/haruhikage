package geom

import "math"

// EvalCubic64 evaluates the 2D cubic Bézier curve (a, b, c, d) at parameter t.
func EvalCubic64(a, b, c, d [2]float64, t float64) [2]float64 {
	u := 1 - t
	k0, k1, k2, k3 := u*u*u, 3*u*u*t, 3*u*t*t, t*t*t
	return [2]float64{
		k0*a[0] + k1*b[0] + k2*c[0] + k3*d[0],
		k0*a[1] + k1*b[1] + k2*c[1] + k3*d[1],
	}
}

// CubicExtrema64 returns parameters t in (0, 1) where the 1D cubic Bézier
// coordinate (a, b, c, d) has zero derivative.
func CubicExtrema64(a, b, c, d float64) []float64 {
	qa := -a + 3*b - 3*c + d
	qb := 2 * (a - 2*b + c)
	qc := b - a
	var roots [2]float64
	n := 0
	if math.Abs(qa) < 1e-12 {
		if qb != 0 {
			roots[0] = -qc / qb
			n = 1
		}
	} else if disc := qb*qb - 4*qa*qc; disc >= 0 {
		s := math.Sqrt(disc)
		roots[0], roots[1] = (-qb+s)/(2*qa), (-qb-s)/(2*qa)
		n = 2
	}
	out := roots[:0]
	for _, t := range roots[:n] {
		if t > 0 && t < 1 {
			out = append(out, t)
		}
	}
	return out
}

// CubicFlatSteps64 estimates the number of equal-t line segments needed to
// approximate cubic Bézier (a, b, c, d) within 0.1 pixels (clamped to [1, 1000]).
func CubicFlatSteps64(a, b, c, d [2]float64) int {
	ddx := math.Max(math.Abs(a[0]-2*b[0]+c[0]), math.Abs(b[0]-2*c[0]+d[0]))
	ddy := math.Max(math.Abs(a[1]-2*b[1]+c[1]), math.Abs(b[1]-2*c[1]+d[1]))
	dd := math.Hypot(ddx, ddy)
	if !(dd >= 0) {
		return 1
	}
	return max(1, min(int(math.Ceil(math.Sqrt(7.5*dd))), 1000))
}

// FlattenQuad adaptively subdivides quadratic Bézier (x0,y0)-(x1,y1)-(x2,y2),
// calling emit for each endpoint beyond the start point.
func FlattenQuad(x0, y0, x1, y1, x2, y2, tolSq float32, maxDepth int, emit func(x, y float32)) {
	var rec func(x0, y0, x1, y1, x2, y2 float32, depth int)
	rec = func(x0, y0, x1, y1, x2, y2 float32, depth int) {
		mx, my := 0.5*(x0+x2)-x1, 0.5*(y0+y2)-y1
		if depth >= maxDepth || mx*mx+my*my <= tolSq {
			emit(x2, y2)
			return
		}
		x01, y01 := 0.5*(x0+x1), 0.5*(y0+y1)
		x12, y12 := 0.5*(x1+x2), 0.5*(y1+y2)
		x012, y012 := 0.5*(x01+x12), 0.5*(y01+y12)
		rec(x0, y0, x01, y01, x012, y012, depth+1)
		rec(x012, y012, x12, y12, x2, y2, depth+1)
	}
	rec(x0, y0, x1, y1, x2, y2, 0)
}

// FlattenCubic adaptively subdivides cubic Bézier (x0,y0)-(x1,y1)-(x2,y2)-(x3,y3),
// calling emit for each endpoint beyond the start point.
func FlattenCubic(x0, y0, x1, y1, x2, y2, x3, y3, tolSq float32, maxDepth int, emit func(x, y float32)) {
	var rec func(x0, y0, x1, y1, x2, y2, x3, y3 float32, depth int)
	rec = func(x0, y0, x1, y1, x2, y2, x3, y3 float32, depth int) {
		dx, dy := x3-x0, y3-y0
		d2 := float32(math.Abs(float64((x1-x3)*dy - (y1-y3)*dx)))
		d3 := float32(math.Abs(float64((x2-x3)*dy - (y2-y3)*dx)))
		if dSum := d2 + d3; depth >= maxDepth || dSum*dSum <= tolSq*(dx*dx+dy*dy)*4 {
			emit(x3, y3)
			return
		}
		x01, y01 := 0.5*(x0+x1), 0.5*(y0+y1)
		x12, y12 := 0.5*(x1+x2), 0.5*(y1+y2)
		x23, y23 := 0.5*(x2+x3), 0.5*(y2+y3)
		x012, y012 := 0.5*(x01+x12), 0.5*(y01+y12)
		x123, y123 := 0.5*(x12+x23), 0.5*(y12+y23)
		x0123, y0123 := 0.5*(x012+x123), 0.5*(y012+y123)
		rec(x0, y0, x01, y01, x012, y012, x0123, y0123, depth+1)
		rec(x0123, y0123, x123, y123, x23, y23, x3, y3, depth+1)
	}
	rec(x0, y0, x1, y1, x2, y2, x3, y3, 0)
}

// SimplifyCollinearInPlace removes nearly-collinear interior vertices from pts
// in place using perpendicular distance squared threshold tolSq.
func SimplifyCollinearInPlace(pts [][2]float32, tolSq float32) [][2]float32 {
	if len(pts) <= 2 {
		return pts
	}
	w := 1
	anchor := pts[0]
	for i := 1; i < len(pts)-1; i++ {
		next := pts[i+1]
		dx, dy := next[0]-anchor[0], next[1]-anchor[1]
		lenSq := dx*dx + dy*dy
		if lenSq < 1e-6 {
			continue
		}
		if cross := (pts[i][0]-anchor[0])*dy - (pts[i][1]-anchor[1])*dx; cross*cross > tolSq*lenSq {
			pts[w] = pts[i]
			w++
			anchor = pts[i]
		}
	}
	pts[w] = pts[len(pts)-1]
	return pts[:w+1]
}

// SimplifyCollinear returns a simplified copy of pts with nearly-collinear
// interior vertices removed.
func SimplifyCollinear(pts [][2]float32, tolSq float32) [][2]float32 {
	if len(pts) <= 2 {
		return pts
	}
	out := append(make([][2]float32, 0, len(pts)), pts[0])
	anchor := pts[0]
	for i := 1; i < len(pts)-1; i++ {
		next := pts[i+1]
		dx, dy := next[0]-anchor[0], next[1]-anchor[1]
		lenSq := dx*dx + dy*dy
		if lenSq < 1e-6 {
			continue
		}
		if cross := (pts[i][0]-anchor[0])*dy - (pts[i][1]-anchor[1])*dx; cross*cross > tolSq*lenSq {
			out = append(out, pts[i])
			anchor = pts[i]
		}
	}
	return append(out, pts[len(pts)-1])
}
