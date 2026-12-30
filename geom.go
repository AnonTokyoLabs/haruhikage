package haruhikage

import (
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

func matrixScene(m geom.Matrix, scale float32) scene.Affine {
	a := scene.Projective(m.A, m.B, m.C, m.D, m.X*scale, m.Y*scale, m.G/scale, m.H/scale)
	a.Behind = m.Behind
	return a
}

const inf = float32(1e15)

var unbounded = geom.Rect{X: -inf, Y: -inf, W: 2 * inf, H: 2 * inf}

func posedClip(clip geom.Rect, m scene.Affine) geom.Rect {
	if clip == unbounded || m.Perspective() || !finiteRect(clip) {
		return unbounded
	}
	inv, ok := m.Inverse()
	if !ok {
		return unbounded
	}
	if r := inv.Bounds(clip); finiteRect(r) {
		return r
	}
	return unbounded
}

func finiteRect(r geom.Rect) bool {
	for _, v := range [4]float32{r.X, r.Y, r.W, r.H} {
		if math.IsNaN(float64(v)) || math.Abs(float64(v)) >= float64(inf) {
			return false
		}
	}
	return true
}

func round(v float32) float32 { return float32(math.Floor(float64(v) + 0.5)) }

func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}
