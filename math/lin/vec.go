// Package lin provides zero-dependency 3D linear algebra primitives: float32
// and float64 vectors, unit quaternions, rigid transforms, column-major float32
// 4×4 matrices for 3D graphics, and row-major float64 4×4 matrices for CSS 3D projection.
package lin

import "math"

// Vec3 is a 3-component float32 vector.
type Vec3 [3]float32

// Vec4 is a 4-component float32 vector.
type Vec4 [4]float32

// Vec3f64 is a 3-component float64 vector.
type Vec3f64 [3]float64

func (a Vec3) Add(b Vec3) Vec3      { return Vec3{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func (a Vec3) Sub(b Vec3) Vec3      { return Vec3{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func (a Vec3) Scale(s float32) Vec3 { return Vec3{a[0] * s, a[1] * s, a[2] * s} }
func (a Vec3) Neg() Vec3            { return Vec3{-a[0], -a[1], -a[2]} }
func (a Vec3) Dot(b Vec3) float32   { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func (a Vec3) LenSq() float32       { return a[0]*a[0] + a[1]*a[1] + a[2]*a[2] }

func (a Vec3) Cross(b Vec3) Vec3 {
	return Vec3{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func (a Vec3) Len() float32 {
	return float32(math.Sqrt(float64(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])))
}

// Norm normalizes a, returning (0, 1, 0) if its length is below 1e-7.
func (a Vec3) Norm() Vec3 {
	l := a.Len()
	if l < 1e-7 {
		return Vec3{0, 1, 0}
	}
	inv := 1.0 / l
	return Vec3{a[0] * inv, a[1] * inv, a[2] * inv}
}

// NormZero normalizes a, returning (0, 0, 0) if its length is below 1e-7.
func (a Vec3) NormZero() Vec3 {
	l := a.Len()
	if l < 1e-7 {
		return Vec3{}
	}
	inv := 1.0 / l
	return Vec3{a[0] * inv, a[1] * inv, a[2] * inv}
}

func (a Vec3) Lerp(b Vec3, t float32) Vec3 {
	return a.Add(b.Sub(a).Scale(t))
}

func (v Vec3) ClampLen(maxLen float32) Vec3 {
	if maxLen <= 0 {
		return Vec3{}
	}
	if d := v.LenSq(); d > maxLen*maxLen {
		return v.Scale(maxLen / float32(math.Sqrt(float64(d))))
	}
	return v
}

func (a Vec3f64) Add(b Vec3f64) Vec3f64      { return Vec3f64{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func (a Vec3f64) Sub(b Vec3f64) Vec3f64      { return Vec3f64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func (a Vec3f64) Scale(s float64) Vec3f64    { return Vec3f64{a[0] * s, a[1] * s, a[2] * s} }
func (a Vec3f64) Dot(b Vec3f64) float64      { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

func (a Vec3f64) Cross(b Vec3f64) Vec3f64 {
	return Vec3f64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func (v Vec3f64) Len() float64 {
	return math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
}

// Norm normalizes v, returning (0, 1, 0) if its length is below 1e-9.
func (v Vec3f64) Norm() Vec3f64 {
	l := v.Len()
	if l < 1e-9 {
		return Vec3f64{0, 1, 0}
	}
	return Vec3f64{v[0] / l, v[1] / l, v[2] / l}
}

// RotAxis rotates v around unit axis by angle radians (Rodrigues' formula).
func (v Vec3f64) RotAxis(axis Vec3f64, angle float64) Vec3f64 {
	c, s := math.Cos(angle), math.Sin(angle)
	cr := axis.Cross(v)
	d := axis.Dot(v) * (1 - c)
	return Vec3f64{
		v[0]*c + cr[0]*s + axis[0]*d,
		v[1]*c + cr[1]*s + axis[1]*d,
		v[2]*c + cr[2]*s + axis[2]*d,
	}
}

func clampf(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
