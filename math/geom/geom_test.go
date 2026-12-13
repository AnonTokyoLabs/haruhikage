package geom

import (
	"math"
	"testing"
)

func TestRectAndMatrix(t *testing.T) {
	r := Rect{X: 10, Y: 20, W: 30, H: 40}
	if !r.Contains(Point{15, 25}) || r.Contains(Point{5, 25}) {
		t.Fatal("Rect.Contains failed")
	}
	if c := r.Center(); c != (Point{25, 40}) {
		t.Fatalf("Center = %v", c)
	}
	if inter := r.Intersect(Rect{25, 30, 50, 50}); inter != (Rect{25, 30, 15, 30}) {
		t.Fatalf("Intersect = %v", inter)
	}
	m := Translation(5, 7).Then(Scaling(2, 3))
	if m.A != 2 || m.D != 3 || m.X != 10 || m.Y != 21 {
		t.Fatalf("Then = %+v", m)
	}
	af := FromAffine6(2, 0, 0, 3, 10, 20)
	if math.Abs(float64(af.A-2)) > 1e-4 || math.Abs(float64(af.D-3)) > 1e-4 || af.X != 10 || af.Y != 20 {
		t.Fatalf("FromAffine6 = %+v", af)
	}
}

func TestAffine64(t *testing.T) {
	m := Translate64(10, 20).Mul(Rotate64(90)).Mul(Scale64(2, 3))
	inv, ok := m.Invert()
	if !ok {
		t.Fatal("Invert failed")
	}
	px, py := m.Apply(4, 5)
	bx, by := inv.Apply(px, py)
	if math.Abs(bx-4) > 1e-9 || math.Abs(by-5) > 1e-9 {
		t.Fatalf("Apply/Invert roundtrip = (%v, %v)", bx, by)
	}
	if s := Scale64(2, 5).Stretch(); math.Abs(s-5) > 1e-9 {
		t.Fatalf("Stretch = %v", s)
	}
}

func TestBezierAndPolygon(t *testing.T) {
	var pts [][2]float32
	FlattenCubic(0, 0, 0, 100, 100, 100, 100, 0, 0.25, 6, func(x, y float32) {
		pts = append(pts, [2]float32{x, y})
	})
	if len(pts) < 4 || pts[len(pts)-1] != ([2]float32{100, 0}) {
		t.Fatalf("FlattenCubic got %d pts, last=%v", len(pts), pts)
	}
	ex := CubicExtrema64(0, 100, 100, 0)
	if len(ex) != 1 || math.Abs(ex[0]-0.5) > 1e-9 {
		t.Fatalf("CubicExtrema64 = %v", ex)
	}

	outer := [][2]float32{{0, 0}, {100, 0}, {100, 100}, {0, 100}}
	hole := [][2]float32{{30, 30}, {30, 70}, {70, 70}, {70, 30}}
	if !PointInRing([2]float32{50, 50}, outer) || PointInRing([2]float32{150, 50}, outer) {
		t.Fatal("PointInRing failed")
	}
	merged, ext, ok := BridgeHole(outer, nil, hole)
	if !ok {
		t.Fatal("BridgeHole failed")
	}
	var totalArea float64
	triCount := 0
	if !EarClip(merged, ext, func(a, b, c [2]float32, _, _, _ bool) {
		triCount++
		totalArea += math.Abs(float64(Cross2D(a, b, c))) * 0.5
	}) {
		t.Fatal("EarClip failed")
	}
	wantArea := 100.0*100.0 - 40.0*40.0
	if triCount == 0 || math.Abs(totalArea-wantArea) > 1e-1 {
		t.Fatalf("EarClip tris=%d area=%v want=%v", triCount, totalArea, wantArea)
	}
}
