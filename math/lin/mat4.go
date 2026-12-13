package lin

import "math"

// Mat4 is a column-major 4×4 float32 matrix.
type Mat4 [16]float32

func Mat4Identity() Mat4 {
	return Mat4{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}
}

func (m Mat4) IsIdentity() bool {
	return m[0] == 1 && m[5] == 1 && m[10] == 1 && m[15] == 1 &&
		m[1] == 0 && m[2] == 0 && m[3] == 0 &&
		m[4] == 0 && m[6] == 0 && m[7] == 0 &&
		m[8] == 0 && m[9] == 0 && m[11] == 0 &&
		m[12] == 0 && m[13] == 0 && m[14] == 0
}

// IsIdentityMat4Slice checks whether the first 16 elements of m are the identity matrix.
func IsIdentityMat4Slice(m []float32) bool {
	if len(m) < 16 {
		return false
	}
	return m[0] == 1 && m[5] == 1 && m[10] == 1 && m[15] == 1 &&
		m[1] == 0 && m[2] == 0 && m[3] == 0 &&
		m[4] == 0 && m[6] == 0 && m[7] == 0 &&
		m[8] == 0 && m[9] == 0 && m[11] == 0 &&
		m[12] == 0 && m[13] == 0 && m[14] == 0
}

// Mul multiplies two column-major 4×4 matrices (a * b).
func (a Mat4) Mul(b Mat4) Mat4 {
	var out Mat4
	a0, a1, a2, a3 := a[0], a[1], a[2], a[3]
	a4, a5, a6, a7 := a[4], a[5], a[6], a[7]
	a8, a9, a10, a11 := a[8], a[9], a[10], a[11]
	a12, a13, a14, a15 := a[12], a[13], a[14], a[15]
	for col := 0; col < 16; col += 4 {
		b0, b1, b2, b3 := b[col], b[col+1], b[col+2], b[col+3]
		out[col] = a0*b0 + a4*b1 + a8*b2 + a12*b3
		out[col+1] = a1*b0 + a5*b1 + a9*b2 + a13*b3
		out[col+2] = a2*b0 + a6*b1 + a10*b2 + a14*b3
		out[col+3] = a3*b0 + a7*b1 + a11*b2 + a15*b3
	}
	return out
}

// MulVec4 multiplies column-major 4×4 matrix m by column vector v.
func (m Mat4) MulVec4(v Vec4) Vec4 {
	return Vec4{
		m[0]*v[0] + m[4]*v[1] + m[8]*v[2] + m[12]*v[3],
		m[1]*v[0] + m[5]*v[1] + m[9]*v[2] + m[13]*v[3],
		m[2]*v[0] + m[6]*v[1] + m[10]*v[2] + m[14]*v[3],
		m[3]*v[0] + m[7]*v[1] + m[11]*v[2] + m[15]*v[3],
	}
}

// TransformPoint applies affine column-major 4×4 matrix m to 3D point p (w = 1).
func (m Mat4) TransformPoint(p Vec3) Vec3 {
	return Vec3{
		m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12],
		m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13],
		m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14],
	}
}

// TransformDir applies the upper-left 3×3 linear part of m to direction v (w = 0).
func (m Mat4) TransformDir(v Vec3) Vec3 {
	return Vec3{
		m[0]*v[0] + m[4]*v[1] + m[8]*v[2],
		m[1]*v[0] + m[5]*v[1] + m[9]*v[2],
		m[2]*v[0] + m[6]*v[1] + m[10]*v[2],
	}
}

// Invert computes the inverse of a column-major 4×4 matrix via float64 cofactors.
// Returns Mat4Identity() if m is singular (|det| < 1e-12).
func (m Mat4) Invert() Mat4 {
	var f [16]float64
	for i, v := range m {
		f[i] = float64(v)
	}
	s0 := f[0]*f[5] - f[4]*f[1]
	s1 := f[0]*f[9] - f[8]*f[1]
	s2 := f[0]*f[13] - f[12]*f[1]
	s3 := f[4]*f[9] - f[8]*f[5]
	s4 := f[4]*f[13] - f[12]*f[5]
	s5 := f[8]*f[13] - f[12]*f[9]
	c5 := f[10]*f[15] - f[14]*f[11]
	c4 := f[6]*f[15] - f[14]*f[7]
	c3 := f[6]*f[11] - f[10]*f[7]
	c2 := f[2]*f[15] - f[14]*f[3]
	c1 := f[2]*f[11] - f[10]*f[3]
	c0 := f[2]*f[7] - f[6]*f[3]

	det := s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0
	if math.Abs(det) < 1e-12 {
		return Mat4Identity()
	}
	inv := 1.0 / det
	return Mat4{
		float32((f[5]*c5 - f[9]*c4 + f[13]*c3) * inv),
		float32((-f[1]*c5 + f[9]*c2 - f[13]*c1) * inv),
		float32((f[1]*c4 - f[5]*c2 + f[13]*c0) * inv),
		float32((-f[1]*c3 + f[5]*c1 - f[9]*c0) * inv),
		float32((-f[4]*c5 + f[8]*c4 - f[12]*c3) * inv),
		float32((f[0]*c5 - f[8]*c2 + f[12]*c1) * inv),
		float32((-f[0]*c4 + f[4]*c2 - f[12]*c0) * inv),
		float32((f[0]*c3 - f[4]*c1 + f[8]*c0) * inv),
		float32((f[7]*s5 - f[11]*s4 + f[15]*s3) * inv),
		float32((-f[3]*s5 + f[11]*s2 - f[15]*s1) * inv),
		float32((f[3]*s4 - f[7]*s2 + f[15]*s0) * inv),
		float32((-f[3]*s3 + f[7]*s1 - f[11]*s0) * inv),
		float32((-f[6]*s5 + f[10]*s4 - f[14]*s3) * inv),
		float32((f[2]*s5 - f[10]*s2 + f[14]*s1) * inv),
		float32((-f[2]*s4 + f[6]*s2 - f[14]*s0) * inv),
		float32((f[2]*s3 - f[6]*s1 + f[10]*s0) * inv),
	}
}

// Mat4FromQuatPos builds a column-major rigid transform matrix from unit quaternion q and translation p.
func Mat4FromQuatPos(q Quat, p Vec3) Mat4 {
	x, y, z, w := q[0], q[1], q[2], q[3]
	x2, y2, z2 := x+x, y+y, z+z
	xx, xy, xz := x*x2, x*y2, x*z2
	yy, yz, zz := y*y2, y*z2, z*z2
	wx, wy, wz := w*x2, w*y2, w*z2
	return Mat4{
		1 - (yy + zz), xy + wz, xz - wy, 0,
		xy - wz, 1 - (xx + zz), yz + wx, 0,
		xz + wy, yz - wx, 1 - (xx + yy), 0,
		p[0], p[1], p[2], 1,
	}
}

// ComposeTRS builds a column-major 4×4 TRS matrix from translation t, unit quaternion q, and scale s.
func ComposeTRS(t Vec3, q Quat, s Vec3) Mat4 {
	qx, qy, qz, qw := q[0], q[1], q[2], q[3]
	x2, y2, z2 := qx+qx, qy+qy, qz+qz
	xx, xy, xz := qx*x2, qx*y2, qx*z2
	yy, yz, zz := qy*y2, qy*z2, qz*z2
	wx, wy, wz := qw*x2, qw*y2, qw*z2
	return Mat4{
		(1 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0,
		(xy - wz) * s[1], (1 - (xx + zz)) * s[1], (yz + wx) * s[1], 0,
		(xz + wy) * s[2], (yz - wx) * s[2], (1 - (xx + yy)) * s[2], 0,
		t[0], t[1], t[2], 1,
	}
}

// ComposeEulerXYZ builds a column-major 4×4 TRS matrix from position, XYZ Euler radians, and scale
// (matching Three.js Euler("XYZ") -> Quaternion -> Matrix4.compose in float64 precision).
func ComposeEulerXYZ(pos, eulerRad, scale Vec3) Mat4 {
	rx, ry, rz := float64(eulerRad[0]), float64(eulerRad[1]), float64(eulerRad[2])
	c1, s1 := math.Cos(rx*0.5), math.Sin(rx*0.5)
	c2, s2 := math.Cos(ry*0.5), math.Sin(ry*0.5)
	c3, s3 := math.Cos(rz*0.5), math.Sin(rz*0.5)
	qx := s1*c2*c3 + c1*s2*s3
	qy := c1*s2*c3 - s1*c2*s3
	qz := c1*c2*s3 + s1*s2*c3
	qw := c1*c2*c3 - s1*s2*s3

	x2, y2, z2 := qx+qx, qy+qy, qz+qz
	xx, xy, xz := qx*x2, qx*y2, qx*z2
	yy, yz, zz := qy*y2, qy*z2, qz*z2
	wx, wy, wz := qw*x2, qw*y2, qw*z2

	sx, sy, sz := scale[0], scale[1], scale[2]
	return Mat4{
		float32(1-(yy+zz)) * sx, float32(xy+wz) * sx, float32(xz-wy) * sx, 0,
		float32(xy-wz) * sy, float32(1-(xx+zz)) * sy, float32(yz+wx) * sy, 0,
		float32(xz+wy) * sz, float32(yz-wx) * sz, float32(1-(xx+yy)) * sz, 0,
		pos[0], pos[1], pos[2], 1,
	}
}

// LookAtRH builds a column-major right-handed view matrix.
func LookAtRH(eye, target, up Vec3) Mat4 {
	z := eye.Sub(target).Norm()
	x := up.Cross(z)
	if x.Len() < 1e-6 {
		x = (Vec3{0, 0, 1}).Cross(z)
	}
	x = x.Norm()
	y := z.Cross(x)
	return Mat4{
		x[0], y[0], z[0], 0,
		x[1], y[1], z[1], 0,
		x[2], y[2], z[2], 0,
		-x.Dot(eye), -y.Dot(eye), -z.Dot(eye), 1,
	}
}

// PerspectiveRHGL builds a column-major OpenGL [-1, 1] Z right-handed perspective matrix.
func PerspectiveRHGL(fovDeg, aspect, near, far float32) Mat4 {
	f := float32(1.0 / math.Tan(float64(fovDeg)*0.5*math.Pi/180.0))
	nf := 1.0 / (near - far)
	return Mat4{
		f / aspect, 0, 0, 0,
		0, f, 0, 0,
		0, 0, (far + near) * nf, -1,
		0, 0, 2 * far * near * nf, 0,
	}
}

// OrthoRHGL builds a column-major OpenGL [-1, 1] Z right-handed orthographic matrix.
func OrthoRHGL(left, right, bottom, top, near, far float32) Mat4 {
	lr := 1.0 / (left - right)
	bt := 1.0 / (bottom - top)
	nf := 1.0 / (near - far)
	return Mat4{
		-2 * lr, 0, 0, 0,
		0, -2 * bt, 0, 0,
		0, 0, 2 * nf, 0,
		(left + right) * lr, (top + bottom) * bt, (far + near) * nf, 1,
	}
}

// RemapGLToZO converts a column-major OpenGL [-1, 1] clip-Z projection matrix
// into a [0, 1] clip-Z projection matrix for D3D11, Metal, Vulkan, and CPU.
func (m Mat4) RemapGLToZO() Mat4 {
	for _, c := range [4]int{0, 4, 8, 12} {
		m[c+2] = 0.5 * (m[c+2] + m[c+3])
	}
	return m
}

// --- Row-major float64 4×4 matrix for CSS 3D transforms & perspective projection ---

// Mat4f64 is a row-major 4×4 float64 matrix used for CSS 3D transforms and
// perspective projection onto the 2D plane.
type Mat4f64 [16]float64

func Identity4f64() Mat4f64 { return Mat4f64{0: 1, 5: 1, 10: 1, 15: 1} }

func (a Mat4f64) Mul(b Mat4f64) Mat4f64 {
	var p Mat4f64
	for i := range 4 {
		for j := range 4 {
			p[4*i+j] = a[4*i]*b[j] + a[4*i+1]*b[4+j] + a[4*i+2]*b[8+j] + a[4*i+3]*b[12+j]
		}
	}
	return p
}

func Translate4f64(x, y, z float64) Mat4f64 {
	m := Identity4f64()
	m[3], m[7], m[11] = x, y, z
	return m
}

func Scale4f64(sx, sy, sz float64) Mat4f64 {
	m := Identity4f64()
	m[0], m[5], m[10] = sx, sy, sz
	return m
}

func Perspective4f64(d float64) Mat4f64 {
	m := Identity4f64()
	m[14] = -1 / d
	return m
}

func RotateX4f64(deg float64) Mat4f64 {
	s, c := math.Sincos(deg * math.Pi / 180)
	m := Identity4f64()
	m[5], m[6], m[9], m[10] = c, -s, s, c
	return m
}

func RotateY4f64(deg float64) Mat4f64 {
	s, c := math.Sincos(deg * math.Pi / 180)
	m := Identity4f64()
	m[0], m[2], m[8], m[10] = c, s, -s, c
	return m
}

func RotateZ4f64(deg float64) Mat4f64 {
	s, c := math.Sincos(deg * math.Pi / 180)
	m := Identity4f64()
	m[0], m[1], m[4], m[5] = c, -s, s, c
	return m
}

func Skew4f64(degX, degY float64) Mat4f64 {
	m := Identity4f64()
	m[1], m[4] = math.Tan(degX*math.Pi/180), math.Tan(degY*math.Pi/180)
	return m
}

// Flatten2D projects the z=0 plane of m into 2D homogeneous projective
// coefficients (a, b, c, d, x, y, g, h, behind, ok).
func (m Mat4f64) Flatten2D() (a, b, c, d, x, y, g, h float32, behind, ok bool) {
	k := m[15]
	if k == 0 || math.IsNaN(k) || k < 0 && m[12] == 0 && m[13] == 0 {
		return 0, 0, 0, 0, 0, 0, 0, 0, false, false
	}
	behind = k < 0
	k = math.Abs(k)
	v := [8]float64{m[0] / k, m[4] / k, m[1] / k, m[5] / k, m[3] / k, m[7] / k, m[12] / k, m[13] / k}
	for _, n := range v {
		if math.IsInf(n, 0) || math.IsNaN(n) {
			return 0, 0, 0, 0, 0, 0, 0, 0, false, false
		}
	}
	if det := v[0]*(v[3]-v[5]*v[7]) - v[2]*(v[1]-v[5]*v[6]) + v[4]*(v[1]*v[7]-v[3]*v[6]); det == 0 {
		return 0, 0, 0, 0, 0, 0, 0, 0, false, false
	}
	a, b, c, d = float32(v[0]), float32(v[1]), float32(v[2]), float32(v[3])
	x, y, g, h = float32(v[4]), float32(v[5]), float32(v[6]), float32(v[7])
	if behind && g == 0 && h == 0 {
		return 0, 0, 0, 0, 0, 0, 0, 0, false, false
	}
	return a, b, c, d, x, y, g, h, behind, true
}

// FacesAway reports whether m turns the z=0 plane's front face away from the viewer.
func (m Mat4f64) FacesAway() bool {
	det3 := func(r0, r1, r2, c0, c1, c2 int) float64 {
		a := func(r, c int) float64 { return m[4*r+c] }
		return a(r0, c0)*(a(r1, c1)*a(r2, c2)-a(r1, c2)*a(r2, c1)) -
			a(r0, c1)*(a(r1, c0)*a(r2, c2)-a(r1, c2)*a(r2, c0)) +
			a(r0, c2)*(a(r1, c0)*a(r2, c1)-a(r1, c1)*a(r2, c0))
	}
	det := -m[3]*det3(1, 2, 3, 0, 1, 2) + m[7]*det3(0, 2, 3, 0, 1, 2) - m[11]*det3(0, 1, 3, 0, 1, 2) + m[15]*det3(0, 1, 2, 0, 1, 2)
	if det == 0 {
		return false
	}
	return det3(0, 1, 3, 0, 1, 3)*det < 0
}
