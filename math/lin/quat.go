package lin

import "math"

// Quat is a quaternion stored as (x, y, z, w).
type Quat [4]float32

func QuatIdentity() Quat { return Quat{0, 0, 0, 1} }

func (q Quat) Norm() Quat {
	l := math.Sqrt(float64(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]))
	if l < 1e-7 {
		return Quat{0, 0, 0, 1}
	}
	inv := float32(1.0 / l)
	return Quat{q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv}
}

func (q Quat) Conj() Quat {
	return Quat{-q[0], -q[1], -q[2], q[3]}
}

func (a Quat) Mul(b Quat) Quat {
	return Quat{
		a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
		a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
		a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
		a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
	}
}

func (q Quat) Rotate(v Vec3) Vec3 {
	qx, qy, qz, qw := q[0], q[1], q[2], q[3]
	tx := 2 * (qy*v[2] - qz*v[1])
	ty := 2 * (qz*v[0] - qx*v[2])
	tz := 2 * (qx*v[1] - qy*v[0])
	return Vec3{
		v[0] + qw*tx + (qy*tz - qz*ty),
		v[1] + qw*ty + (qz*tx - qx*tz),
		v[2] + qw*tz + (qx*ty - qy*tx),
	}
}

// Axis returns the rotated local X (0), Y (1), or Z (2) unit basis vector of q.
func (q Quat) Axis(index int) Vec3 {
	switch index {
	case 1:
		return q.Rotate(Vec3{0, 1, 0})
	case 2:
		return q.Rotate(Vec3{0, 0, 1})
	default:
		return q.Rotate(Vec3{1, 0, 0})
	}
}

func (a Quat) Slerp(b Quat, t float32) Quat {
	if t <= 0 {
		return a
	}
	if t >= 1 {
		return b
	}
	dot := a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
	if dot < 0 {
		b = Quat{-b[0], -b[1], -b[2], -b[3]}
		dot = -dot
	}
	if dot > 0.9995 {
		return (Quat{
			a[0] + (b[0]-a[0])*t,
			a[1] + (b[1]-a[1])*t,
			a[2] + (b[2]-a[2])*t,
			a[3] + (b[3]-a[3])*t,
		}).Norm()
	}
	theta0 := math.Acos(float64(clampf(dot, -1, 1)))
	sin0 := math.Sin(theta0)
	theta := theta0 * float64(t)
	s0 := float32(math.Sin(theta0-theta) / sin0)
	s1 := float32(math.Sin(theta) / sin0)
	return Quat{
		a[0]*s0 + b[0]*s1,
		a[1]*s0 + b[1]*s1,
		a[2]*s0 + b[2]*s1,
		a[3]*s0 + b[3]*s1,
	}
}

// Scale scales a unit quaternion's rotation angle by factor (supports negative factor).
func (q Quat) Scale(factor float32) Quat {
	if math.Abs(float64(factor)) < 1e-6 {
		return QuatIdentity()
	}
	if math.Abs(float64(factor-1)) < 1e-6 {
		return q
	}
	if q[3] < 0 {
		q = Quat{-q[0], -q[1], -q[2], -q[3]}
	}
	s := math.Sqrt(float64(q[0]*q[0] + q[1]*q[1] + q[2]*q[2]))
	if s < 1e-6 {
		return QuatIdentity()
	}
	half := math.Atan2(s, float64(q[3])) * float64(factor)
	k := float32(math.Sin(half) / s)
	return (Quat{q[0] * k, q[1] * k, q[2] * k, float32(math.Cos(half))}).Norm()
}

// QuatShortestArc returns the shortest unit quaternion rotating direction a to b.
func QuatShortestArc(a, b Vec3) Quat {
	na := a.NormZero()
	nb := b.NormZero()
	if na.LenSq() < 1e-6 || nb.LenSq() < 1e-6 {
		return QuatIdentity()
	}
	x := na.Cross(nb)
	d := 1 + na.Dot(nb)
	if d < 1e-5 {
		axis := na.Cross(Vec3{1, 0, 0})
		if axis.LenSq() < 1e-5 {
			axis = na.Cross(Vec3{0, 1, 0})
		}
		x = axis.Norm()
		d = 0
	}
	return (Quat{x[0], x[1], x[2], d}).Norm()
}

func QuatFromAxisAngle(axis Vec3, rad float32) Quat {
	a := axis.NormZero()
	if a.LenSq() < 1e-6 {
		return QuatIdentity()
	}
	half := float64(rad) * 0.5
	s := float32(math.Sin(half))
	c := float32(math.Cos(half))
	return Quat{a[0] * s, a[1] * s, a[2] * s, c}
}

// QuatFromEulerYXZ builds R_y(ry) * R_x(rx) * R_z(rz) (MMD standard Euler order).
func QuatFromEulerYXZ(rx, ry, rz float32) Quat {
	cx, sx := float32(math.Cos(float64(rx)*0.5)), float32(math.Sin(float64(rx)*0.5))
	cy, sy := float32(math.Cos(float64(ry)*0.5)), float32(math.Sin(float64(ry)*0.5))
	cz, sz := float32(math.Cos(float64(rz)*0.5)), float32(math.Sin(float64(rz)*0.5))
	return Quat{
		sx*cy*cz + cx*sy*sz,
		cx*sy*cz - sx*cy*sz,
		cx*cy*sz - sx*sy*cz,
		cx*cy*cz + sx*sy*sz,
	}
}

// QuatFromEulerXYZ builds R_x(rx) * R_y(ry) * R_z(rz).
func QuatFromEulerXYZ(rx, ry, rz float32) Quat {
	cx, sx := float32(math.Cos(float64(rx)*0.5)), float32(math.Sin(float64(rx)*0.5))
	cy, sy := float32(math.Cos(float64(ry)*0.5)), float32(math.Sin(float64(ry)*0.5))
	cz, sz := float32(math.Cos(float64(rz)*0.5)), float32(math.Sin(float64(rz)*0.5))
	return Quat{
		sx*cy*cz + cx*sy*sz,
		cx*sy*cz - sx*cy*sz,
		cx*cy*sz + sx*sy*cz,
		cx*cy*cz - sx*sy*sz,
	}
}

// ToEulerXYZ extracts intrinsic XYZ angles from unit quaternion q.
func (q Quat) ToEulerXYZ() Vec3 {
	m := Mat4FromQuatPos(q, Vec3{})
	m13 := clampf(m[8], -1, 1)
	ry := float32(math.Asin(float64(m13)))
	var rx, rz float32
	if math.Abs(float64(m13)) < 0.99999 {
		rx = float32(math.Atan2(float64(-m[9]), float64(m[10])))
		rz = float32(math.Atan2(float64(-m[4]), float64(m[0])))
	} else {
		rx = float32(math.Atan2(float64(m[6]), float64(m[5])))
		rz = 0
	}
	return Vec3{rx, ry, rz}
}

// ToEulerYXZ extracts intrinsic YXZ angles (R_y * R_x * R_z) from unit quaternion q.
func (q Quat) ToEulerYXZ() Vec3 {
	m := Mat4FromQuatPos(q, Vec3{})
	s := clampf(-m[9], -1, 1)
	rx := float32(math.Asin(float64(s)))
	var ry, rz float32
	if math.Abs(float64(s)) < 0.99999 {
		ry = float32(math.Atan2(float64(m[8]), float64(m[10])))
		rz = float32(math.Atan2(float64(m[1]), float64(m[5])))
	} else {
		ry = float32(math.Atan2(float64(-m[2]), float64(m[0])))
		rz = 0
	}
	return Vec3{rx, ry, rz}
}

// Transform represents a rigid 3D position and unit-quaternion orientation.
type Transform struct {
	Pos Vec3
	Rot Quat
}

// IdentityTransform returns the identity rigid transform at the origin.
func IdentityTransform() Transform {
	return Transform{Rot: QuatIdentity()}
}

func (t Transform) ToWorld(local Vec3) Vec3 {
	return t.Pos.Add(t.Rot.Rotate(local))
}

func (t Transform) ToLocal(world Vec3) Vec3 {
	return t.Rot.Conj().Rotate(world.Sub(t.Pos))
}

func (t Transform) Compose(child Transform) Transform {
	return Transform{
		Pos: t.ToWorld(child.Pos),
		Rot: t.Rot.Mul(child.Rot).Norm(),
	}
}

func (t Transform) RelPose(world Transform) Transform {
	invQ := t.Rot.Conj()
	return Transform{
		Pos: invQ.Rotate(world.Pos.Sub(t.Pos)),
		Rot: invQ.Mul(world.Rot).Norm(),
	}
}

func (t Transform) Inverse() Transform {
	invQ := t.Rot.Conj()
	return Transform{
		Pos: invQ.Rotate(t.Pos.Neg()),
		Rot: invQ,
	}
}

func (t Transform) Lerp(o Transform, alpha float32) Transform {
	return Transform{
		Pos: t.Pos.Lerp(o.Pos, alpha),
		Rot: t.Rot.Slerp(o.Rot, alpha),
	}
}

func (t Transform) Mat4() Mat4 {
	return Mat4FromQuatPos(t.Rot, t.Pos)
}
