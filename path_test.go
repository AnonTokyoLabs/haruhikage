package haruhikage

import (
	"math"
	"slices"
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

func TestFinite32(t *testing.T) {
	vals := []float32{
		0, float32(math.Copysign(0, -1)), 1, -1,
		math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
		math.MaxFloat32, -math.MaxFloat32,
		float32(math.Inf(1)), float32(math.Inf(-1)),
		float32(math.NaN()),
	}
	for _, v := range vals {
		want := !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0)
		if got := finite32(v); got != want {
			t.Errorf("finite32(%v) = %v, want %v", v, got, want)
		}
	}
}

func TestStrokePolylineFastPathMatchesStrokePath(t *testing.T) {
	rt := newPaintRuntime("", false, true)
	defer rt.close()

	build := func(fn func(p *Painter)) []scene.Op {
		var sc scene.Scene
		rt.buildScene(&sc, 400, 300, 2, Black, false, fn)
		return slices.Clone(sc.Ops)
	}

	pts := [][2]float32{{10, 20}, {50, 20}, {50, 20}, {90, 80}, {130, 40}}
	col := RGB(220, 60, 40)

	xf := scene.Matrix(0.8, 0.6, -0.6, 0.8, 30, 50)
	got := build(func(p *Painter) {
		p.xf = xf
		p.StrokePolyline(pts, 4, col)
	})
	want := build(func(p *Painter) {
		p.xf = xf
		var path Path
		path.cap, path.join = RoundCap, RoundJoin
		path.MoveTo(pts[0][0], pts[0][1])
		for _, pt := range pts[1:] {
			path.LineTo(pt[0], pt[1])
		}
		p.StrokePath(&path, 4, col)
	})
	if !slices.Equal(got, want) {
		t.Fatalf("StrokePolyline ops differ from StrokePath: got %d ops, want %d ops", len(got), len(want))
	}

	// NaN/Inf points split the polyline and drop isolated single points.
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	splitPts := [][2]float32{
		{nan, 0}, {5, 5}, {inf, 10}, // isolated point {5,5} must emit nothing
		{10, 10}, {30, 10}, {30, 40}, // 2 segments
		{0, nan}, {100, 100}, // trailing isolated point must emit nothing
	}
	splitOps := build(func(p *Painter) {
		p.StrokePolyline(splitPts, 3, col)
	})
	if len(splitOps) != 2 {
		t.Fatalf("NaN/Inf split polyline emitted %d ops, want 2", len(splitOps))
	}
}
