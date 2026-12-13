package haruhikage

import (
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// Point is a 2D position in DIPs.
type Point = geom.Point

// Rect is a rectangle in DIPs: its top-left corner, width, and height.
type Rect = geom.Rect

// Size is a width and height in DIPs.
type Size = geom.Size

// Matrix is a 2D projective transform in DIPs: (x, y) maps to
// ((A*x + C*y + X)/w, (B*x + D*y + Y)/w) where w = G*x + H*y + 1.
type Matrix = geom.Matrix

// Identity is the Matrix that leaves coordinates unchanged.
var Identity = geom.Identity

// Translation returns a Matrix translating by (x, y) DIPs.
func Translation(x, y float32) Matrix { return geom.Translation(x, y) }

// Scaling returns a Matrix scaling by (x, y) around the origin.
func Scaling(x, y float32) Matrix { return geom.Scaling(x, y) }

// Rotation returns a Matrix rotating clockwise by degrees around the origin (y-down).
func Rotation(degrees float32) Matrix { return geom.Rotation(degrees) }

// Skewing returns a Matrix skewing by x and y degrees along the axes.
func Skewing(x, y float32) Matrix { return geom.Skewing(x, y) }

func matrixScene(m Matrix, scale float32) scene.Affine {
	a := scene.Projective(m.A, m.B, m.C, m.D, m.X*scale, m.Y*scale, m.G/scale, m.H/scale)
	a.Behind = m.Behind
	return a
}

const inf = float32(1e15)

var unbounded = Rect{X: -inf, Y: -inf, W: 2 * inf, H: 2 * inf}

func posedClip(clip Rect, m scene.Affine) Rect {
	if clip == unbounded || m.Perspective() || !finiteRect(clip) {
		return unbounded
	}
	inv, ok := m.Inverse()
	if !ok {
		return unbounded
	}
	b := inv.Bounds(scene.Rect{X: clip.X, Y: clip.Y, W: clip.W, H: clip.H})
	if r := (Rect{b.X, b.Y, b.W, b.H}); finiteRect(r) {
		return r
	}
	return unbounded
}

func finiteRect(r Rect) bool {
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
