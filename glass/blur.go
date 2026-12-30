package glass

import (
	"math"

	hk "github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// Blur configures a backdrop blur (optionally varying along a linear gradient mask).
type Blur struct {
	Radius float32
	Mask   *hk.LinearGradient
}

// PaintBlur paints a backdrop blur over r with uniform corner radius.
func PaintBlur(p *hk.Painter, r geom.Rect, radius float32, b Blur) {
	PaintBlurRadii(p, r, [4]float32{radius, radius, radius, radius}, b)
}

// PaintBlurRadii paints a backdrop blur over box with individual corner radii.
func PaintBlurRadii(p *hk.Painter, box geom.Rect, radii [4]float32, b Blur) {
	s := p.Scale()
	if box.W <= 0 || box.H <= 0 || b.Radius <= 0 {
		return
	}
	px := scene.Rect{X: round(box.X * s), Y: round(box.Y * s)}
	px.W, px.H = round((box.X+box.W)*s)-px.X, round((box.Y+box.H)*s)-px.Y
	blurOps(px, radii == [4]float32{}, b.Radius*s, b.Mask, func(r scene.Rect, fx scene.EffectOp) {
		p.Effect(fx.Effect, geom.Rect{X: r.X / s, Y: r.Y / s, W: r.W / s, H: r.H / s}, radii, fx.Blur, fx.Params)
	})
}

type blurLevel struct{ blur, lo, hi float32 }

const finestLevel = 2

func blurLevels(least, most float32) []blurLevel {
	least = max(least, 0)
	if most <= least {
		if least <= 0 {
			return nil
		}
		return []blurLevel{{blur: least, lo: -1, hi: 0}}
	}
	his := []float32{most}
	for h := most; h > finestLevel && h/2 > least; {
		h /= 2
		his = append(his, h)
	}
	var levels []blurLevel
	if least > 0 {
		levels = append(levels, blurLevel{blur: least, lo: -1, hi: 0})
	}
	lo := least
	for i := len(his) - 1; i >= 0; i-- {
		hi := his[i]
		levels = append(levels, blurLevel{blur: sqrt(hi*hi - lo*lo), lo: lo, hi: hi})
		lo = hi
	}
	return levels
}

func blurOps(r scene.Rect, square bool, most float32, mask *hk.LinearGradient, op func(r scene.Rect, fx scene.EffectOp)) {
	if r.W <= 0 || r.H <= 0 || most <= 0 {
		return
	}
	var line [4]float32
	at0, at1 := most, most
	if mask != nil {
		line = maskLine(r, *mask)
		at0, at1 = most*float32(mask.From.A)/255, most*float32(mask.To.A)/255
	}
	for _, l := range blurLevels(min(at0, at1), max(at0, at1)) {
		lr := r
		if square && l.lo >= 0 {
			var ok bool
			if lr, ok = blurWanted(r, line, at0, at1, l.lo); !ok {
				continue
			}
		}
		op(lr, scene.EffectOp{Effect: blurEffect, Blur: l.blur, Params: [5][4]float32{line, {at0, at1, l.lo, l.hi}}})
	}
}

func maskLine(r scene.Rect, g hk.LinearGradient) [4]float32 {
	a := float64(g.Angle) * math.Pi / 180
	dx, dy := float32(math.Sin(a)), float32(-math.Cos(a))
	half := (abs(r.W*dx) + abs(r.H*dy)) / 2
	cx, cy := r.X+r.W/2, r.Y+r.H/2
	x0, y0, x1, y1 := cx-dx*half, cy-dy*half, cx+dx*half, cy+dy*half
	start, end := g.Start, g.End
	if start == 0 && end == 0 {
		end = 1
	}
	sx, sy := x0+(x1-x0)*start, y0+(y1-y0)*start
	ex, ey := x0+(x1-x0)*end, y0+(y1-y0)*end
	if end-start < 0.5/max(2*half, 1) {
		ex, ey = sx+dx*0.5, sy+dy*0.5
	}
	return [4]float32{sx, sy, ex, ey}
}

func blurWanted(r scene.Rect, line [4]float32, at0, at1, lo float32) (scene.Rect, bool) {
	if at0 == at1 {
		return r, at0 > lo
	}
	dx, dy := line[2]-line[0], line[3]-line[1]
	tc := (lo - at0) / (at1 - at0)
	nx, ny := dx, dy
	c := line[0]*dx + line[1]*dy + tc*(dx*dx+dy*dy)
	if at1 < at0 {
		nx, ny, c = -nx, -ny, -c
	}
	corners := [4][2]float32{{r.X, r.Y}, {r.X + r.W, r.Y}, {r.X + r.W, r.Y + r.H}, {r.X, r.Y + r.H}}
	x0, y0 := float32(math.Inf(1)), float32(math.Inf(1))
	x1, y1 := float32(math.Inf(-1)), float32(math.Inf(-1))
	add := func(x, y float32) {
		x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
	}
	for i, a := range corners {
		b := corners[(i+1)%4]
		fa, fb := nx*a[0]+ny*a[1]-c, nx*b[0]+ny*b[1]-c
		if fa > 0 {
			add(a[0], a[1])
		}
		if (fa > 0) != (fb > 0) {
			k := fa / (fa - fb)
			add(a[0]+(b[0]-a[0])*k, a[1]+(b[1]-a[1])*k)
		}
	}
	if x0 > x1 || y0 > y1 {
		return scene.Rect{}, false
	}
	x0, y0 = max(floor(x0), r.X), max(floor(y0), r.Y)
	x1, y1 = min(ceil(x1), r.X+r.W), min(ceil(y1), r.Y+r.H)
	if x1 <= x0 || y1 <= y0 {
		return scene.Rect{}, false
	}
	return scene.Rect{X: x0, Y: y0, W: x1 - x0, H: y1 - y0}, true
}

type blurPixels struct {
	line, band, tone, color [4]float32
}

func (px *blurPixels) Begin(op *scene.EffectOp, _ scene.Rect, _ [4]float32) {
	px.line, px.band, px.tone, px.color = op.Params[0], op.Params[1], op.Params[2], op.Params[3]
}

func (px *blurPixels) Color(x, y float32, b *scene.BackdropImage) [4]float32 {
	w := px.weight(x, y)
	if w <= 0 {
		return [4]float32{}
	}
	c := sampleRGBA(b, x, y)
	t := &px.tone
	l := 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2]
	for i := range 3 {
		c[i] = min(max(l+(c[i]-l)*(1+t[0])+t[1]*c[3], 0), c[3])
	}
	for i := range c {
		c[i] += (px.color[i] - c[i]) * t[2]
	}
	return [4]float32{c[0] * w, c[1] * w, c[2] * w, c[3] * w}
}

func (px *blurPixels) weight(x, y float32) float32 {
	l, band := &px.line, &px.band
	dx, dy := l[2]-l[0], l[3]-l[1]
	t := float32(0)
	if d := dx*dx + dy*dy; d > 0 {
		t = min(max(((x-l[0])*dx+(y-l[1])*dy)/max(d, 0.0001), 0), 1)
	}
	blur := band[0]*(1-t) + band[1]*t
	return min(max((blur-band[2])/(band[3]-band[2]), 0), 1)
}

func sampleRGBA(b *scene.BackdropImage, x, y float32) [4]float32 {
	x, y = b.Transform.Point(x, y)
	k := float32(b.Down)
	u := (x-float32(b.Area.Min.X))/k - 0.5
	v := (y-float32(b.Area.Min.Y))/k - 0.5
	fu, fv := floor(u), floor(v)
	tx, ty := u-fu, v-fv
	x0, y0 := min(max(int(fu), 0), b.W-1), min(max(int(fv), 0), b.H-1)
	x1, y1 := min(max(int(fu)+1, 0), b.W-1), min(max(int(fv)+1, 0), b.H-1)
	p00, p10 := b.Pix[4*(y0*b.W+x0):][:4], b.Pix[4*(y0*b.W+x1):][:4]
	p01, p11 := b.Pix[4*(y1*b.W+x0):][:4], b.Pix[4*(y1*b.W+x1):][:4]
	var c [4]float32
	for i := range c {
		top := p00[i]*(1-tx) + p10[i]*tx
		bot := p01[i]*(1-tx) + p11[i]*tx
		c[i] = top*(1-ty) + bot*ty
	}
	return c
}

func round(v float32) float32 { return float32(math.Round(float64(v))) }
func floor(v float32) float32 { return float32(math.Floor(float64(v))) }
func ceil(v float32) float32  { return float32(math.Ceil(float64(v))) }
