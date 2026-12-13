// Package geom provides zero-dependency 2D geometry primitives, projective and
// affine 2D matrices, adaptive Bézier curve flattening, and 2D polygon
// ear-clipping triangulation with hole bridging.
package geom

import "math"

// Point is a 2D position.
type Point struct{ X, Y float32 }

// Rect is an axis-aligned rectangle defined by its top-left corner and size.
type Rect struct{ X, Y, W, H float32 }

// Size is a 2D width and height.
type Size struct{ Width, Height float32 }

// Contains reports whether p lies inside r.
func (r Rect) Contains(p Point) bool {
	return p.X >= r.X && p.Y >= r.Y && p.X < r.X+r.W && p.Y < r.Y+r.H
}

// Center returns the midpoint of r.
func (r Rect) Center() Point { return Point{r.X + r.W/2, r.Y + r.H/2} }

// Intersect returns the intersection of r and o, or an empty Rect if disjoint.
func (r Rect) Intersect(o Rect) Rect {
	x0, y0 := max(r.X, o.X), max(r.Y, o.Y)
	x1, y1 := min(r.X+r.W, o.X+o.W), min(r.Y+r.H, o.Y+o.H)
	if x1 <= x0 || y1 <= y0 {
		return Rect{}
	}
	return Rect{x0, y0, x1 - x0, y1 - y0}
}

// Empty reports whether r has zero or negative area.
func (r Rect) Empty() bool { return r.W <= 0 || r.H <= 0 }

// Matrix is a 2D projective transform: (x, y) maps to
// ((A*x + C*y + X)/w, (B*x + D*y + Y)/w) where w = G*x + H*y + 1 (or -1 when Behind).
type Matrix struct {
	A, B, C, D, X, Y, G, H float32
	Behind                 bool
}

// Identity is the Matrix that leaves coordinates unchanged.
var Identity = Matrix{A: 1, D: 1}

// Translation returns a Matrix translating by (x, y).
func Translation(x, y float32) Matrix { return Matrix{A: 1, D: 1, X: x, Y: y} }

// Scaling returns a Matrix scaling by (x, y) around the origin.
func Scaling(x, y float32) Matrix { return Matrix{A: x, D: y} }

// Rotation returns a Matrix rotating clockwise by degrees around the origin (y-down).
func Rotation(degrees float32) Matrix {
	s, c := math.Sincos(float64(degrees) * math.Pi / 180)
	return Matrix{A: float32(c), B: float32(s), C: -float32(s), D: float32(c)}
}

// Skewing returns a Matrix skewing by x and y degrees along the axes.
func Skewing(x, y float32) Matrix {
	tx, ty := math.Tan(float64(x)*math.Pi/180), math.Tan(float64(y)*math.Pi/180)
	return Matrix{A: 1, B: float32(ty), C: float32(tx), D: 1}
}

// Then returns the composition applying m first, then n.
func (m Matrix) Then(n Matrix) Matrix {
	a := [9]float32{m.A, m.C, m.X, m.B, m.D, m.Y, m.G, m.H, 1}
	b := [9]float32{n.A, n.C, n.X, n.B, n.D, n.Y, n.G, n.H, 1}
	var r [9]float32
	for i := range 3 {
		for j := range 3 {
			r[3*i+j] = b[3*i]*a[j] + b[3*i+1]*a[3+j] + b[3*i+2]*a[6+j]
		}
	}
	k := r[8]
	if k == 0 {
		return Matrix{}
	}
	return Matrix{
		A: r[0] / k, C: r[1] / k, X: r[2] / k,
		B: r[3] / k, D: r[4] / k, Y: r[5] / k,
		G: r[6] / k, H: r[7] / k,
	}
}

// Around returns m applied around the pivot (x, y).
func (m Matrix) Around(x, y float32) Matrix {
	return Translation(-x, -y).Then(m).Then(Translation(x, y))
}

// FromAffine6 decomposes a Canvas 2D affine matrix (a, b, c, d, e, f) into
// scale, shear, rotation, and translation and composes the equivalent Matrix.
func FromAffine6(a, b, c, d, e, f float64) Matrix {
	sx := math.Hypot(a, b)
	if sx < 1e-7 {
		return Translation(float32(e), float32(f))
	}
	theta := math.Atan2(b, a)
	cosT, sinT := math.Cos(theta), math.Sin(theta)
	u, sy := c*cosT+d*sinT, -c*sinT+d*cosT
	t := Scaling(float32(sx), float32(sy))
	if math.Abs(sy) > 1e-7 {
		if phiDeg := math.Atan2(u, sy) * 180.0 / math.Pi; math.Abs(phiDeg) > 1e-4 {
			t = t.Then(Skewing(float32(phiDeg), 0))
		}
	}
	if thetaDeg := theta * 180.0 / math.Pi; math.Abs(thetaDeg) > 1e-4 {
		t = t.Then(Rotation(float32(thetaDeg)))
	}
	if math.Abs(e) > 1e-4 || math.Abs(f) > 1e-4 {
		t = t.Then(Translation(float32(e), float32(f)))
	}
	return t
}

// --- High-precision float64 2D affine matrix (SVG / Canvas) ---

// Affine64 is a 2D float64 affine transform mapping (x, y) to
// (m[0]*x + m[2]*y + m[4], m[1]*x + m[3]*y + m[5]), matching SVG matrix(a,b,c,d,e,f).
type Affine64 [6]float64

// Identity64 is the float64 identity affine transform.
var Identity64 = Affine64{1, 0, 0, 1, 0, 0}

func Translate64(x, y float64) Affine64 { return Affine64{1, 0, 0, 1, x, y} }
func Scale64(x, y float64) Affine64     { return Affine64{x, 0, 0, y, 0, 0} }

func Rotate64(deg float64) Affine64 {
	s, c := math.Sincos(deg * math.Pi / 180)
	return Affine64{c, s, -s, c, 0, 0}
}

func SkewX64(deg float64) Affine64 {
	return Affine64{1, 0, math.Tan(deg * math.Pi / 180), 1, 0, 0}
}

func SkewY64(deg float64) Affine64 {
	return Affine64{1, math.Tan(deg * math.Pi / 180), 0, 1, 0, 0}
}

// Mul returns the transform that applies n first, then m.
func (m Affine64) Mul(n Affine64) Affine64 {
	return Affine64{
		m[0]*n[0] + m[2]*n[1],
		m[1]*n[0] + m[3]*n[1],
		m[0]*n[2] + m[2]*n[3],
		m[1]*n[2] + m[3]*n[3],
		m[0]*n[4] + m[2]*n[5] + m[4],
		m[1]*n[4] + m[3]*n[5] + m[5],
	}
}

// Apply transforms (x, y) by m.
func (m Affine64) Apply(x, y float64) (float64, float64) {
	return m[0]*x + m[2]*y + m[4], m[1]*x + m[3]*y + m[5]
}

// Invert returns the inverse of m, or (Identity64, false) if singular.
func (m Affine64) Invert() (Affine64, bool) {
	d := m[0]*m[3] - m[1]*m[2]
	if d == 0 || math.IsNaN(d) || math.IsInf(d, 0) {
		return Identity64, false
	}
	return Affine64{
		m[3] / d, -m[1] / d, -m[2] / d, m[0] / d,
		(m[2]*m[5] - m[3]*m[4]) / d,
		(m[1]*m[4] - m[0]*m[5]) / d,
	}, true
}

// Stretch returns the largest singular value of m's linear part.
func (m Affine64) Stretch() float64 {
	a, b, c, d := m[0], m[1], m[2], m[3]
	e := a*a + b*b - c*c - d*d
	f := a*c + b*d
	return math.Sqrt((a*a + b*b + c*c + d*d + math.Sqrt(e*e+4*f*f)) / 2)
}
