// Package glass renders Apple-style Liquid Glass and progressive backdrop blur
// effects onto a haruhikage.Painter on GPU (D3D11/Metal/Vulkan) and CPU.
package glass

import (
	"math"

	hk "github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// Style selects the Liquid Glass material mode.
type Style uint8

const (
	Regular Style = iota
	Clear
)

// Glass configures a Liquid Glass surface.
type Glass struct {
	Style   Style
	Tint    hk.Color
	Clarity float32
	// Hover (0..1) lights the glass rim and subtly lifts its surface, as AppKit's
	// interactive glass does while hovered.
	Hover float32
	// Press (0..1) grows the glass outward by up to 1.1 DIPs horizontally and
	// 0.45 DIPs vertically (and enlarges rounded corners by dy), as AppKit's
	// interactive glass does while pressed.
	Press float32
	// TouchGlow (0..1) adds UIKit's touch/pen press light at PressAt (and a
	// subtle full-pane lift on small panes), clipped to the glass corners.
	TouchGlow float32
	// TouchSpread (0..1) expands the touch press light from 1x to 4x its initial
	// radius as it fades after release.
	TouchSpread float32
	// PressAt is the press point in the pane's local layout box (in DIPs) when
	// TouchGlow > 0.
	PressAt geom.Point
}

// Paint paints a Liquid Glass pane over r with uniform corner radius.
func Paint(p *hk.Painter, r geom.Rect, radius float32, g Glass) {
	PaintRadii(p, r, [4]float32{radius, radius, radius, radius}, g)
}

// PaintRadii paints a Liquid Glass pane over box with individual corner radii (TL, TR, BR, BL).
func PaintRadii(p *hk.Painter, box geom.Rect, radii [4]float32, g Glass) {
	if box.W <= 0 || box.H <= 0 {
		return
	}
	short := min(box.W, box.H)
	press := min(max(g.Press, 0), 1)
	dx, dy := 1.1*press, 0.45*press
	if press > 0 {
		box = geom.Rect{X: box.X - dx, Y: box.Y - dy, W: box.W + 2*dx, H: box.H + 2*dy}
		for i := range radii {
			if radii[i] > 0 {
				radii[i] += dy
			}
		}
	}
	hover := min(max(g.Hover, 0), 1)
	mat := paneMaterial(min(box.W, box.H), p.Scale(), g.Clarity, g.Style == Clear, p.Dark())
	if hover > 0 {
		mat.rim = min(mat.rim+0.18*hover, 1)
		mat.low = min(mat.low+0.02*hover, 1)
		mat.high = min(mat.high+0.02*hover, 1)
	}
	if g.Tint.A > 0 {
		mat.tint, mat.wideTint = p.EffectColor(g.Tint)
		a := 0.88 * (1 + 0.1*hover)
		mat.tint[3] = min(mat.tint[3]*a, 1)
		mat.wideTint[3] = min(mat.wideTint[3]*a, 1)
	}
	p.Effect(effect, box, radii, mat.blur, mat.params())
	glow := min(max(g.TouchGlow, 0), 1)
	if glow > .002 {
		if big := bigGlowOpacity(short); big > 0 {
			p.FillRadii(box, hk.RGBA(255, 255, 255, 0.05*big*glow), radii)
		}
		alpha := pressLightAlpha(short, p.Dark()) * glow
		cx := min(max((g.PressAt.X+dx)/max(box.W, 1), .0001), .9999)
		cy := min(max((g.PressAt.Y+dy)/max(box.H, 1), .0001), .9999)
		spread := min(max(g.TouchSpread, 0), 1)
		r := pressLightRadius(short, spread)
		p.FillRadialGradientRadii(box, hk.RadialGradient{
			Center: geom.Point{X: cx, Y: cy},
			Radius: r,
			Stops: []hk.GradientStop{
				{Color: hk.RGBA(255, 255, 255, alpha), At: 0},
				{Color: hk.RGBA(255, 255, 255, alpha*.80), At: .25},
				{Color: hk.RGBA(255, 255, 255, alpha*.50), At: .5},
				{Color: hk.RGBA(255, 255, 255, alpha*.20), At: .75},
				{Color: hk.Transparent, At: 1},
			},
		}, radii)
	}
}

// pressLightAlpha is the peak opacity of UIKit's touch press light: its white
// dodge is 0.75 in dark mode and 0.40 in light, scaled from 0.3 at a 44-point
// short side down to 0.2 at 160 points.
func pressLightAlpha(short float32, dark bool) float32 {
	if short <= 0 {
		return 0
	}
	t := min(max((short-44)/116, 0), 1)
	opacity := 0.3 - 0.1*t
	if dark {
		return 0.75 * opacity
	}
	return 0.40 * opacity
}

// bigGlowOpacity is the opacity of UIKit's big glow, which lifts the whole
// glass by 0.05 while pressed: 1 at a 44-point short side down to 0 at 160.
func bigGlowOpacity(short float32) float32 {
	if short <= 0 {
		return 0
	}
	return 1 - min(max((short-44)/116, 0), 1)
}

// pressLightRadius is the reach of UIKit's touch press light in DIPs:
// min(1.5 * short, 160), expanding to 4x as spread goes from 0 to 1.
func pressLightRadius(short, spread float32) float32 {
	if short <= 0 {
		return 0
	}
	r := min(1.5*short, 160)
	return r * (1 + 3*spread)
}

func paneMaterial(m, s, k float32, clear, dark bool) material {
	f := min(max((m-100)/100, 0), 1)
	f = f * f * (3 - 2*f)
	k = min(max(k, 0), 1)
	if k != k {
		k = 0
	}
	at := func(v paneTone) float32 { return v.frost + (v.at(k)-v.frost)*f }
	bezel := min(at(paneBezel), m/2)
	mat := material{
		bezel:      bezel * s,
		refraction: 1.6 * bezel * s,
		rim:        at(paneRim),
		rimWidth:   1,
		light:      math.Pi / 2,
	}
	switch {
	case clear:
		mat.blur = s
		mat.low, mat.high, mat.curve, mat.saturation = 0.125, 1.082, 1, 1
	case dark:
		mat.blur = min(max(m*0.035, 1), at(paneBlur)) * s
		mat.low, mat.high, mat.curve, mat.saturation = at(paneDarkLow), at(paneDarkHigh), 2, 2.2
	default:
		mat.blur = min(max(m*0.035, 1), at(paneBlur)) * s
		mat.low, mat.high, mat.curve, mat.saturation = at(paneLightLow), 1, 1.2, 1
	}
	return mat
}

type paneTone struct{ frost, mid, clear float32 }

func (v paneTone) at(k float32) float32 {
	if k <= 0.5 {
		return v.frost + (v.mid-v.frost)*k*2
	}
	return v.mid + (v.clear-v.mid)*(k-0.5)*2
}

var (
	paneBlur     = paneTone{10, 5, 2}
	paneLightLow = paneTone{0.541, 0.35, 0.2}
	paneDarkLow  = paneTone{0.15, 0.15, 0.1}
	paneDarkHigh = paneTone{0.51, 0.6, 0.85}
	paneRim      = paneTone{0.35, 0.5, 0.5}
	paneBezel    = paneTone{36, 48, 48}
)
