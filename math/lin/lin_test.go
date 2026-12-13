package lin

import (
	"math"
	"testing"
)

func near32(a, b, tol float32) bool { return float32(math.Abs(float64(a-b))) <= tol }

func TestVec3Methods(t *testing.T) {
	a := Vec3{1, 2, 3}
	b := Vec3{4, -5, 6}
	if got := a.Add(b); got != (Vec3{5, -3, 9}) {
		t.Fatalf("Add = %v", got)
	}
	if got := a.Sub(b); got != (Vec3{-3, 7, -3}) {
		t.Fatalf("Sub = %v", got)
	}
	if got := a.Neg(); got != (Vec3{-1, -2, -3}) {
		t.Fatalf("Neg = %v", got)
	}
	if got := a.Dot(b); got != 12 {
		t.Fatalf("Dot = %v", got)
	}
	if got := (Vec3{1, 0, 0}).Cross(Vec3{0, 1, 0}); got != (Vec3{0, 0, 1}) {
		t.Fatalf("Cross = %v", got)
	}
	if got := (Vec3{}).Norm(); got != (Vec3{0, 1, 0}) {
		t.Fatalf("zero Norm = %v", got)
	}
	if got := (Vec3{}).NormZero(); got != (Vec3{}) {
		t.Fatalf("zero NormZero = %v", got)
	}
	if got := (Vec3{3, 4, 0}).ClampLen(2.5); !near32(got.Len(), 2.5, 1e-5) {
		t.Fatalf("ClampLen = %v", got)
	}
}

func TestMat4MulAndInvert(t *testing.T) {
	q := QuatFromEulerXYZ(0.3, -0.7, 0.5)
	m := ComposeTRS(Vec3{3, -4, 5}, q, Vec3{2, 0.5, 1.5})
	inv := m.Invert()
	prod := m.Mul(inv)
	id := Mat4Identity()
	for i := range 16 {
		if !near32(prod[i], id[i], 1e-5) {
			t.Fatalf("m * inv[%d] = %v, want %v", i, prod[i], id[i])
		}
	}
	p := Vec3{1.5, -2.5, 3.25}
	tp := m.TransformPoint(p)
	back := inv.TransformPoint(tp)
	for i := range 3 {
		if !near32(back[i], p[i], 1e-4) {
			t.Fatalf("point roundtrip[%d] = %v, want %v", i, back[i], p[i])
		}
	}
}

func TestQuatAndTransformOps(t *testing.T) {
	q := QuatFromAxisAngle(Vec3{0, 1, 0}, math.Pi/2)
	v := q.Rotate(Vec3{1, 0, 0})
	if !near32(v[0], 0, 1e-5) || !near32(v[1], 0, 1e-5) || !near32(v[2], -1, 1e-5) {
		t.Fatalf("rotY(90)*(1,0,0) = %v", v)
	}
	if ax := q.Axis(0); !near32(ax[0], 0, 1e-5) || !near32(ax[2], -1, 1e-5) {
		t.Fatalf("Axis(0) = %v", ax)
	}
	half := QuatIdentity().Slerp(q, 0.5)
	vh := half.Rotate(Vec3{1, 0, 0})
	s := float32(math.Sqrt2 / 2)
	if !near32(vh[0], s, 1e-4) || !near32(vh[2], -s, 1e-4) {
		t.Fatalf("slerp 0.5 = %v", vh)
	}
	arc := QuatShortestArc(Vec3{1, 0, 0}, Vec3{0, 0, -1})
	va := arc.Rotate(Vec3{1, 0, 0})
	if !near32(va[0], 0, 1e-5) || !near32(va[2], -1, 1e-5) {
		t.Fatalf("shortestArc = %v", va)
	}
	// Transform roundtrip
	tr := Transform{Pos: Vec3{2, -3, 4}, Rot: q}
	pt := Vec3{1, 2, 3}
	back := tr.ToLocal(tr.ToWorld(pt))
	if back.Sub(pt).Len() > 1e-4 {
		t.Fatalf("Transform roundtrip = %v, want %v", back, pt)
	}
	rel := tr.Compose(tr.Inverse())
	if rel.Pos.Len() > 1e-4 || !near32(float32(math.Abs(float64(rel.Rot[3]))), 1, 1e-4) {
		t.Fatalf("Compose(Inverse) = %+v", rel)
	}
	// Euler roundtrip XYZ & YXZ
	for _, e := range []Vec3{{0.2, -0.4, 0.6}, {-0.5, 0.3, -0.1}} {
		q1 := QuatFromEulerXYZ(e[0], e[1], e[2])
		e1 := q1.ToEulerXYZ()
		for i := range 3 {
			if !near32(e1[i], e[i], 1e-4) {
				t.Fatalf("XYZ roundtrip %v -> %v", e, e1)
			}
		}
		q2 := QuatFromEulerYXZ(e[0], e[1], e[2])
		e2 := q2.ToEulerYXZ()
		for i := range 3 {
			if !near32(e2[i], e[i], 1e-4) {
				t.Fatalf("YXZ roundtrip %v -> %v", e, e2)
			}
		}
	}
}

func TestCameraAndProjection(t *testing.T) {
	v := LookAtRH(Vec3{0, 0, 5}, Vec3{0, 0, 0}, Vec3{0, 1, 0})
	originInView := v.TransformPoint(Vec3{0, 0, 0})
	if !near32(originInView[2], -5, 1e-5) {
		t.Fatalf("origin in view = %v", originInView)
	}
	pGL := PerspectiveRHGL(60, 16.0/9.0, 1, 100)
	pZO := pGL.RemapGLToZO()
	nearPt := pZO.MulVec4(Vec4{0, 0, -1, 1})
	farPt := pZO.MulVec4(Vec4{0, 0, -100, 1})
	if !near32(nearPt[2]/nearPt[3], 0, 1e-5) || !near32(farPt[2]/farPt[3], 1, 1e-5) {
		t.Fatalf("ZO depth: near=%v far=%v", nearPt[2]/nearPt[3], farPt[2]/farPt[3])
	}
}

func TestMat4f64CSS3D(t *testing.T) {
	m := Perspective4f64(800).Mul(RotateY4f64(180))
	if !m.FacesAway() {
		t.Fatal("RotateY(180) should face away")
	}
	m2 := Translate4f64(10, 20, 0).Mul(Scale4f64(2, 3, 1))
	a, _, _, d, x, y, _, _, behind, ok := m2.Flatten2D()
	if !ok || behind || a != 2 || d != 3 || x != 10 || y != 20 {
		t.Fatalf("Flatten2D = (%v,%v,%v,%v) behind=%v ok=%v", a, d, x, y, behind, ok)
	}
}
