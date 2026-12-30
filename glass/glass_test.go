package glass_test

import (
	"image"
	"testing"

	hk "github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/glass"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

func renderGlass(t *testing.T, dark bool, g glass.Glass) *image.RGBA {
	t.Helper()
	comp := hk.Composition{
		Width: 160, Height: 100, FPS: 30, Frames: 1,
		Dark:       dark,
		Background: hk.RGB(24, 30, 46),
		Draw: func(p *hk.Painter, _ hk.Frame) {
			p.Fill(geom.Rect{X: 0, Y: 0, W: 160, H: 100}, hk.RGB(28, 36, 56), 0)
			glass.Paint(p, geom.Rect{X: 20, Y: 20, W: 120, H: 60}, 16, g)
		},
	}
	img, err := hk.Still(comp, 0, hk.Options{Renderer: hk.CPU})
	if err != nil {
		t.Fatalf("Still: %v", err)
	}
	return img
}

func TestGlassTouchGlowLightsPressPoint(t *testing.T) {
	base := renderGlass(t, true, glass.Glass{})
	lit := renderGlass(t, true, glass.Glass{
		Hover:       0.5,
		Press:       1,
		TouchGlow:   1,
		TouchSpread: 0,
		PressAt:     geom.Point{X: 30, Y: 30},
	})
	// Near PressAt (box.X+30, box.Y+30) = (50, 50) should be noticeably brighter than base.
	bPx := base.RGBAAt(50, 50)
	lPx := lit.RGBAAt(50, 50)
	if int(lPx.R)+int(lPx.G)+int(lPx.B) <= int(bPx.R)+int(bPx.G)+int(bPx.B)+30 {
		t.Fatalf("touch glow did not brighten press point: base=%v lit=%v", bPx, lPx)
	}
	// Outside the rounded corner (21, 21) should remain unlit background (clipped to radii).
	outBase := base.RGBAAt(21, 21)
	outLit := lit.RGBAAt(21, 21)
	if outLit.R > outBase.R+5 || outLit.G > outBase.G+5 || outLit.B > outBase.B+5 {
		t.Fatalf("touch glow bled outside rounded corner: base=%v lit=%v", outBase, outLit)
	}
}
