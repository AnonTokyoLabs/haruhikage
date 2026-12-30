package raster

import (
	"image"
	"math"
	"runtime"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// ClipMask updates a retained coverage image for nested clips in area.
// GPU renderers cache this independently of the content within a clip, so
// moving content under a stationary clip costs no CPU pixel work.
//
// A row works out coverage only near the clips' edges: it is 0 outside a
// clip's bounds and 1 within the span every clip without a transform
// covers entirely, filled a run at a time. Large masks take several cores.
func ClipMask(dst *scene.Image, clips []scene.ClipShape, area image.Rectangle) *scene.Image {
	w, h := area.Dx(), area.Dy()
	if dst == nil {
		dst = scene.NewImageRGBA(w, h, make([]byte, 4*w*h))
	} else if dst.W != w || dst.H != h {
		dst.Resize(w, h)
	}
	if !linearClipMask(dst, clips, area) {
		rasterClipMask(dst, clips, area)
	}
	dst.Changed()
	return dst
}

func rasterClipMask(dst *scene.Image, clips []scene.ClipShape, area image.Rectangle) {
	w, h := area.Dx(), area.Dy()
	m := &clipMasker{dst: dst, area: area, clips: make([]maskClip, len(clips))}
	for i := range clips {
		c := &clips[i]
		mc := &m.clips[i]
		mc.shape = newShape(c.Rect, scene.Corners(c.Rect, c.Radii, c.Continuous))
		mc.transform = c.Transform
		mc.inverse, mc.valid = c.Transform.Inverse()
		mc.affine = c.Transform.Set && mc.valid && !c.Transform.Perspective() && !mc.inverse.Perspective()
		if mc.affine {
			mc.cover = newTransformedCover(&mc.shape, mc.transform, mc.inverse)
		}
		mc.mask, mc.masked = newClipMasking(c), c.Masks()
		b := c.Rect
		if c.Transform.Set {
			b = c.Transform.Bounds(c.Rect)
		}
		// Continuous corners antialias up to 2 pixels out.
		const margin = 3
		mc.x0, mc.x1 = int(math.Floor(float64(b.X)))-margin, int(math.Ceil(float64(b.X+b.W)))+margin
		mc.y0, mc.y1 = int(math.Floor(float64(b.Y)))-margin, int(math.Ceil(float64(b.Y+b.H)))+margin
		if c.Transform.Perspective() {
			// What is behind the viewer has no useful bounds.
			mc.x0, mc.x1, mc.y0, mc.y1 = math.MinInt, math.MaxInt, math.MinInt, math.MaxInt
		}
		m.transformed = m.transformed || c.Transform.Set || mc.masked
	}
	workers := max(min(runtime.GOMAXPROCS(0), w*h/workArea, maxWorkers), 1)
	if workers == 1 {
		for y := range h {
			m.row(0, y)
		}
	} else {
		var t team
		t.do = m.row
		t.run(workers, h)
	}
}

type clipMasker struct {
	dst   *scene.Image
	area  image.Rectangle
	clips []maskClip
	// transformed tells that a clip is transformed or masked, so no run
	// is solid.
	transformed bool
}

type maskClip struct {
	shape
	transform, inverse scene.Affine
	valid              bool
	affine             bool
	cover              transformedCover
	mask               clipMasking
	masked             bool
	// x0, x1, y0 and y1 bound the frame pixels the clip covers at all.
	x0, x1, y0, y1 int
}

// affineRowSpan tightens [lo, hi) for row wy against an affine clip's expanded
// local rectangle.
func affineRowSpan(c *maskClip, wy float32, lo, hi int) (int, int) {
	pad := c.cover.reach + 1
	if c.shape.continuous {
		pad += 2
	}
	inv := c.inverse
	bx0, bx1 := c.shape.r.X-pad, c.shape.r.X+c.shape.r.W+pad
	by0, by1 := c.shape.r.Y-pad, c.shape.r.Y+c.shape.r.H+pad
	rowX := inv.C*wy + inv.X
	rowY := inv.D*wy + inv.Y
	narrow := func(coef, base, minV, maxV float32, a, b int) (int, int) {
		if coef == 0 {
			if base < minV || base > maxV {
				return 0, 0
			}
			return a, b
		}
		t0 := (minV - base) / coef
		t1 := (maxV - base) / coef
		if t0 > t1 {
			t0, t1 = t1, t0
		}
		// wx = float32(x) + 0.5 => x = wx - 0.5; add 1px guard each side.
		xMin := int(math.Floor(float64(t0))) - 1
		xMax := int(math.Ceil(float64(t1))) + 1
		return max(a, xMin), min(b, xMax)
	}
	lo, hi = narrow(inv.A, rowX, bx0, bx1, lo, hi)
	if lo >= hi {
		return 0, 0
	}
	return narrow(inv.B, rowY, by0, by1, lo, hi)
}

// row writes row y of the mask, from area.Min.Y.
func (m *clipMasker) row(_, y int) {
	w := m.area.Dx()
	pix := m.dst.Pix[4*y*w:][:4*w]
	fy := y + m.area.Min.Y
	wy := float32(fy) + 0.5
	// [lo, hi) are the frame pixels any clip covers, [slo, shi) those
	// every clip without a transform covers entirely.
	lo, hi := m.area.Min.X, m.area.Max.X
	slo, shi := lo, hi
	for i := range m.clips {
		c := &m.clips[i]
		if !c.valid || fy < c.y0 || fy >= c.y1 {
			lo, hi = 0, 0
			break
		}
		lo, hi = max(lo, c.x0), min(hi, c.x1)
		if c.affine {
			lo, hi = affineRowSpan(c, wy, lo, hi)
			if lo >= hi {
				break
			}
			continue
		}
		if c.transform.Set || c.masked {
			continue
		}
		a, b := solidSpan(&c.shape, float32(fy), float32(fy+1))
		slo, shi = max(slo, a), min(shi, b)
	}
	if lo >= hi {
		clear(pix)
		return
	}
	clear(pix[:4*(lo-m.area.Min.X)])
	clear(pix[4*(hi-m.area.Min.X):])
	// Fast path for a single clip, avoiding the inner clip-slice loop.
	if len(m.clips) == 1 {
		c := &m.clips[0]
		if !c.transform.Set && !c.masked {
			for x := lo; x < hi; x++ {
				at := 4 * (x - m.area.Min.X)
				if x >= slo && x < shi {
					n := 4 * (shi - x)
					fillAlpha(pix[at:at+n], 255)
					x = shi - 1
					continue
				}
				cov := coverage(&c.shape, float32(x)+0.5, wy)
				pix[at], pix[at+1], pix[at+2], pix[at+3] = 0, 0, 0, to8(cov)
			}
			return
		}
		if c.affine {
			inv := c.inverse
			cwy := inv.C * wy
			dwy := inv.D * wy
			for x := lo; x < hi; x++ {
				at := 4 * (x - m.area.Min.X)
				wx := float32(x) + 0.5
				lx := inv.A*wx + cwy + inv.X
				ly := inv.B*wx + dwy + inv.Y
				cov := c.cover.at(wx, wy, lx, ly)
				if c.masked && cov > 0 {
					cov *= c.mask.at(lx, ly)
				}
				pix[at], pix[at+1], pix[at+2], pix[at+3] = 0, 0, 0, to8(cov)
			}
			return
		}
	}
	for x := lo; x < hi; x++ {
		at := 4 * (x - m.area.Min.X)
		if x >= slo && x < shi && !m.transformed {
			// Every clip covers the rest of the run entirely.
			n := 4 * (shi - x)
			fillAlpha(pix[at:at+n], 255)
			x = shi - 1
			continue
		}
		wx := float32(x) + 0.5
		cov := float32(1)
		for i := range m.clips {
			c := &m.clips[i]
			if !c.transform.Set && !c.masked && x >= slo && x < shi {
				continue
			}
			if c.affine {
				lx := c.inverse.A*wx + c.inverse.C*wy + c.inverse.X
				ly := c.inverse.B*wx + c.inverse.D*wy + c.inverse.Y
				cov *= c.cover.at(wx, wy, lx, ly)
				if c.masked && cov > 0 {
					cov *= c.mask.at(lx, ly)
				}
			} else {
				cov *= transformedCoverage(&c.shape, c.transform, c.inverse, wx, wy)
				if c.masked && cov > 0 {
					cov *= c.mask.atFrame(c.transform, c.inverse, wx, wy)
				}
			}
			if cov == 0 {
				break
			}
		}
		pix[at], pix[at+1], pix[at+2], pix[at+3] = 0, 0, 0, to8(cov)
	}
}

// fillAlpha sets RGBA pixels to transparent black with alpha a.
func fillAlpha(pix []byte, a byte) {
	if len(pix) == 0 {
		return
	}
	pix[0], pix[1], pix[2], pix[3] = 0, 0, 0, a
	for n := 4; n < len(pix); n *= 2 {
		copy(pix[n:], pix[:n])
	}
}

// clipMasking is what masks a clip besides its rounded rectangle
// (scene.ClipShape.Masks): the alpha of a gradient, and of an image.
type clipMasking struct {
	paint                  painter
	img                    *scene.Image
	imgPix                 []byte
	imgW                   int
	minX, minY, maxX, maxY int
	src, dst               scene.Rect
	sx, sy                 float32
}

func newClipMasking(c *scene.ClipShape) clipMasking {
	var m clipMasking
	if c.Paint != scene.PaintSolid {
		op := scene.Op{Rect: c.Rect, Paint: c.Paint, Gradient: c.Gradient, Color: c.Color, Color2: c.Color2}
		if c.Paint.HasStops() {
			op.Stops = [2]int32{0, int32(len(c.Stops))}
		}
		m.paint = newPainter(&op, 1, c.Stops)
	}
	if c.Mask != nil && c.Mask.W > 0 && c.Mask.H > 0 {
		m.img, m.src, m.dst = c.Mask, c.MaskSrc, c.Rect
		if len(c.Mask.Pix) >= 4*c.Mask.W*c.Mask.H {
			m.imgPix = c.Mask.Pix
			m.imgW = c.Mask.W
			u := unflipped(c.MaskSrc)
			m.minX, m.minY = int(u.X), int(u.Y)
			m.maxX = min(int(math.Ceil(float64(u.X+u.W)))-1, c.Mask.W-1)
			m.maxY = min(int(math.Ceil(float64(u.Y+u.H)))-1, c.Mask.H-1)
		}
		if c.Rect.W > 0 && c.Rect.H > 0 {
			m.sx = c.MaskSrc.W / c.Rect.W
			m.sy = c.MaskSrc.H / c.Rect.H
		}
	}
	return m
}

// opaqueRow tells whether a vertical gradient lets the whole row
// through. A scroll view faded at its edges usually has hundreds of
// such rows, for which clipSolid can keep the rectangular spans.
func (m *clipMasking) opaqueRow(y int) bool {
	p := &m.paint
	switch p.paint {
	case scene.PaintLinear, scene.PaintOklab, scene.PaintLinearStops, scene.PaintLinearStopsOklab:
		return m.img == nil && p.g[0] == p.g[2] && p.at(0, float32(y)+.5)[3] == 1
	}
	return false
}

// at returns how much the gradient and the image let through at (x, y),
// in the clip's coordinates: the alpha of each, the gradient's at the
// point, the image's sampled there, nothing outside its rectangle.
func (m *clipMasking) at(x, y float32) float32 {
	a := float32(1)
	if !m.paint.solid() {
		a = m.paint.at(x, y)[3]
	}
	if m.img != nil {
		d := m.dst
		if d.W <= 0 || d.H <= 0 || x < d.X || y < d.Y || x >= d.X+d.W || y >= d.Y+d.H {
			return 0
		}
		if m.imgPix == nil {
			return 0
		}
		u := m.src.X + (x-d.X)*m.sx - 0.5
		v := m.src.Y + (y-d.Y)*m.sy - 0.5
		x0 := int(math.Floor(float64(u)))
		y0 := int(math.Floor(float64(v)))
		tx := u - float32(x0)
		ty := v - float32(y0)
		cx0 := max(m.minX, min(x0, m.maxX))
		cx1 := max(m.minX, min(x0+1, m.maxX))
		cy0 := max(m.minY, min(y0, m.maxY))
		cy1 := max(m.minY, min(y0+1, m.maxY))
		row0 := cy0 * m.imgW
		row1 := cy1 * m.imgW
		a00 := float32(m.imgPix[(row0+cx0)*4+3])
		a10 := float32(m.imgPix[(row0+cx1)*4+3])
		a01 := float32(m.imgPix[(row1+cx0)*4+3])
		a11 := float32(m.imgPix[(row1+cx1)*4+3])
		top := a00*(1-tx) + a10*tx
		bot := a01*(1-tx) + a11*tx
		a *= (top*(1-ty) + bot*ty) / 255
	}
	return a
}

// atFrame is at for the frame's pixel centered at (x, y), which m (inv its
// inverse) maps the clip to, when set: what lies behind the viewer lets
// nothing through.
func (m *clipMasking) atFrame(t, inv scene.Affine, x, y float32) float32 {
	if !t.Set {
		return m.at(x, y)
	}
	if !inv.Set {
		return 0
	}
	lx, ly := inv.Point(x, y)
	if t.Perspective() && t.W(lx, ly) <= 0 {
		return 0
	}
	return m.at(lx, ly)
}
