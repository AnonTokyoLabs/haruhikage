package haruhikage

import (
	"fmt"
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	mcolor "github.com/AnonTokyoLabs/haruhikage/math/color"
)

// Color is a color with straight (not premultiplied) alpha. The zero Color is
// "not set"; Transparent is explicitly set with zero alpha.
type Color struct {
	R, G, B, A uint8
	set        bool
	// wide holds extended-sRGB components for colors outside the sRGB gamut
	// (Oklch, P3). Zero means inside sRGB.
	wide wideRGB
}

var (
	// Transparent is the color of nothing.
	Transparent = Color{set: true}
	// Black is opaque black (#000000).
	Black = Color{A: 255, set: true}
	// White is opaque white (#ffffff).
	White = Color{R: 255, G: 255, B: 255, A: 255, set: true}
)

// RGB returns an opaque sRGB color.
func RGB(r, g, b uint8) Color { return Color{R: r, G: g, B: b, A: 255, set: true} }

// RGBA returns an sRGB color with alpha between 0 and 1.
func RGBA(r, g, b uint8, alpha float32) Color {
	return Color{R: r, G: g, B: b, A: alphaByte(alpha), set: true}
}

// Hex parses "#rgb", "#rgba", "#rrggbb" or "#rrggbbaa". It panics on invalid
// input; use ParseHex to handle errors.
func Hex(s string) Color {
	c, err := ParseHex(s)
	if err != nil {
		panic(err)
	}
	return c
}

// ParseHex parses "#rgb", "#rgba", "#rrggbb" or "#rrggbbaa" (leading # optional).
func ParseHex(s string) (Color, error) {
	r, g, b, a, ok := mcolor.ParseHex(s)
	if !ok {
		return Color{}, fmt.Errorf("haruhikage: invalid color %q", s)
	}
	return Color{R: r, G: g, B: b, A: a, set: true}, nil
}

func parseHexByte(hi, lo byte) (byte, bool) {
	h, ok1 := parseHexNibble(hi)
	l, ok2 := parseHexNibble(lo)
	return h<<4 | l, ok1 && ok2
}

func parseHexNibble(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	default:
		return 0, false
	}
}

// ParseColor parses any CSS color string: #rgb/#rgba/#rrggbb/#rrggbbaa,
// transparent, CSS named colors, rgb()/rgba(), hsl()/hsla(), or oklch().
func ParseColor(s string) (Color, error) {
	if len(s) == 7 && s[0] == '#' {
		r, ok1 := parseHexByte(s[1], s[2])
		g, ok2 := parseHexByte(s[3], s[4])
		b, ok3 := parseHexByte(s[5], s[6])
		if ok1 && ok2 && ok3 {
			return Color{R: r, G: g, B: b, A: 255, set: true}, nil
		}
	} else if len(s) == 9 && s[0] == '#' {
		r, ok1 := parseHexByte(s[1], s[2])
		g, ok2 := parseHexByte(s[3], s[4])
		b, ok3 := parseHexByte(s[5], s[6])
		a, ok4 := parseHexByte(s[7], s[8])
		if ok1 && ok2 && ok3 && ok4 {
			return Color{R: r, G: g, B: b, A: a, set: true}, nil
		}
	}
	r, g, b, a, wide, ok := mcolor.ParseCSS(s)
	if !ok {
		return Color{}, fmt.Errorf("haruhikage: invalid color %q", s)
	}
	if wide {
		c := fromWide(float32(r), float32(g), float32(b))
		c.A = alphaByte(float32(a))
		return c, nil
	}
	return Color{
		R:   alphaByte(float32(r)),
		G:   alphaByte(float32(g)),
		B:   alphaByte(float32(b)),
		A:   alphaByte(float32(a)),
		set: true,
	}, nil
}

func alphaByte(a float32) uint8 {
	if a <= 0 {
		return 0
	}
	if a >= 1 {
		return 255
	}
	return uint8(a*255 + 0.5)
}

// IsSet reports whether the color was explicitly set, including Transparent.
func (c Color) IsSet() bool { return c.set }

// Alpha returns the color with its alpha multiplied by a.
func (c Color) Alpha(a float32) Color {
	c.A = alphaByte(float32(c.A) / 255 * a)
	return c
}

// Mix returns the color t of the way from c to o in sRGB.
func (c Color) Mix(o Color, t float32) Color {
	t = max(0, min(t, 1))
	m := func(a, b uint8) uint8 { return uint8(float32(a)*(1-t) + float32(b)*t + 0.5) }
	if c.wide.ok() || o.wide.ok() {
		r := mixWide(c, o, t)
		r.A = m(c.A, o.A)
		return r
	}
	return Color{R: m(c.R, o.R), G: m(c.G, o.G), B: m(c.B, o.B), A: m(c.A, o.A), set: true}
}

// MixOklab returns the color t of the way from c to o in Oklab with
// premultiplied alpha.
func (c Color) MixOklab(o Color, t float32) Color {
	t = max(0, min(t, 1))
	return mixPremultiplied(c, o, t, true)
}

// Over returns c composited over base using Porter-Duff source-over.
func (c Color) Over(base Color) Color {
	ca, ba := float32(c.A)/255, float32(base.A)/255
	a := ca + ba*(1-ca)
	if a <= 0 {
		return Transparent
	}
	o := c.Mix(base, ba*(1-ca)/a)
	o.A = alphaByte(a)
	return o
}

// Oklch returns the color of CSS oklch(l c h): lightness l in [0,1], chroma c,
// and hue h in degrees.
func Oklch(l, c, h float32) Color {
	r, g, b := mcolor.MapGamut(mcolor.DisplayP3, float64(l), float64(c), float64(h))
	r, g, b = mcolor.LinearP3ToSRGB(r, g, b)
	return fromWide(float32(mcolor.LinearToSRGB(r)), float32(mcolor.LinearToSRGB(g)), float32(mcolor.LinearToSRGB(b)))
}

// P3 returns an opaque Display P3 color with components in [0,1].
func P3(r, g, b float32) Color {
	dec := func(v float32) float64 { return mcolor.SRGBToLinear(float64(max(0, min(v, 1)))) }
	lr, lg, lb := mcolor.LinearP3ToSRGB(dec(r), dec(g), dec(b))
	return fromWide(float32(mcolor.LinearToSRGB(lr)), float32(mcolor.LinearToSRGB(lg)), float32(mcolor.LinearToSRGB(lb)))
}

// SRGB returns c clamped to sRGB (dropping extended-sRGB components).
func (c Color) SRGB() Color {
	c.wide = wideRGB{}
	return c
}

// IsWide reports whether c lies outside the sRGB gamut.
func (c Color) IsWide() bool { return c.wide.ok() }

// Wide returns the extended-sRGB components of a wide-gamut color.
func (c Color) Wide() (r, g, b float32, ok bool) {
	if !c.wide.ok() {
		return 0, 0, 0, false
	}
	r, g, b = c.wide.rgb()
	return r, g, b, true
}

func (c Color) extended() (r, g, b float32) {
	if c.wide.ok() {
		return c.wide.rgb()
	}
	return float32(c.R) / 255, float32(c.G) / 255, float32(c.B) / 255
}

type wideRGB [3]int16

const wideOne = 1 << 13

func (w wideRGB) ok() bool { return w != wideRGB{} }

func (w wideRGB) rgb() (r, g, b float32) {
	return float32(w[0]) / wideOne, float32(w[1]) / wideOne, float32(w[2]) / wideOne
}

func toWide(v float32) int16 {
	return int16(max(-math.MaxInt16, min(math.Round(float64(v)*wideOne), math.MaxInt16)))
}

func fromWide(r, g, b float32) Color {
	const eps = 1.0 / 512
	num := func(v float32) bool { return !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) }
	if !num(r) || !num(g) || !num(b) {
		return Color{A: 255, set: true}
	}
	w := wideRGB{toWide(r), toWide(g), toWide(b)}
	r, g, b = w.rgb()
	in := func(v float32) bool { return v >= -eps && v <= 1+eps }
	if in(r) && in(g) && in(b) {
		byteOf := func(v float32) uint8 { return uint8(max(0, min(v, 1))*255 + 0.5) }
		return Color{R: byteOf(r), G: byteOf(g), B: byteOf(b), A: 255, set: true}
	}
	l, c, h := mcolor.Oklch(mcolor.Oklab(mcolor.SRGBToLinear(float64(r)), mcolor.SRGBToLinear(float64(g)), mcolor.SRGBToLinear(float64(b))))
	lr, lg, lb := mcolor.MapGamut(mcolor.SRGB, l, c, h)
	byteOf := func(v float64) uint8 { return uint8(mcolor.LinearToSRGB(v)*255 + 0.5) }
	return Color{R: byteOf(lr), G: byteOf(lg), B: byteOf(lb), A: 255, set: true, wide: w}
}

func mixPremultiplied(a, b Color, k float32, lab bool) Color {
	aa, ba := float32(a.A)/255, float32(b.A)/255
	alpha := aa + (ba-aa)*k
	if alpha <= 0 {
		return Transparent
	}
	w := k * ba / alpha
	var c Color
	if lab {
		c = mixLab(a, b, w)
	} else {
		c = mixWide(a, b, w)
	}
	c.A = alphaByte(alpha)
	return c
}

func mixWide(c, o Color, t float32) Color {
	cr, cg, cb := c.extended()
	or, og, ob := o.extended()
	m := func(a, b float32) float32 { return a*(1-t) + b*t }
	return fromWide(m(cr, or), m(cg, og), m(cb, ob))
}

func mixLab(c, o Color, t float32) Color {
	lab := func(c Color) (float64, float64, float64) {
		r, g, b := c.extended()
		return mcolor.Oklab(mcolor.SRGBToLinear(float64(r)), mcolor.SRGBToLinear(float64(g)), mcolor.SRGBToLinear(float64(b)))
	}
	l1, a1, b1 := lab(c)
	l2, a2, b2 := lab(o)
	k := float64(t)
	r, g, b := mcolor.LinearSRGB(l1+(l2-l1)*k, a1+(a2-a1)*k, b1+(b2-b1)*k)
	return fromWide(float32(mcolor.LinearToSRGB(r)), float32(mcolor.LinearToSRGB(g)), float32(mcolor.LinearToSRGB(b)))
}

func sceneColor(c Color) scene.Color {
	return scene.Color{R: c.R, G: c.G, B: c.B, A: c.A}
}

func wideRGBA(c Color) ([4]float32, bool) {
	r, g, b, ok := c.Wide()
	if !ok || c.A == 0 {
		return [4]float32{}, false
	}
	return [4]float32{r, g, b, float32(c.A) / 255}, true
}
