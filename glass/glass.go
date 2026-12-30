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
	mat := paneMaterial(min(box.W, box.H), p.Scale(), g.Clarity, g.Style == Clear, p.Dark())
	if g.Tint.A > 0 {
		mat.tint, mat.wideTint = p.EffectColor(g.Tint)
		mat.tint[3] = min(mat.tint[3]*0.88, 1)
		mat.wideTint[3] = min(mat.wideTint[3]*0.88, 1)
	}
	p.Effect(effect, box, radii, mat.blur, mat.params())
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
