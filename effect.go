package haruhikage

import (
	"image"
	"math"
	"slices"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/raster"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

const (
	maxEffectLayer  = 8192
	effectLayerStep = 64
)

func layerSide(n int) int {
	return min((n+effectLayerStep-1)/effectLayerStep*effectLayerStep, maxEffectLayer)
}

// ShaderInput supplies uniform words, texture bindings, and backdrop blur radius
// for a compiled shader (package shader).
type ShaderInput struct {
	Uniforms, WideUniforms []uint32
	Images                 [4]*Bitmap
	Blur                   float32
}

// EffectBackdrop describes where the captured backdrop for a shader effect lies.
type EffectBackdrop struct {
	ToFrame [2][3]float32
	Origin  [2]float32
	Down    float32
	W, H    int
}

// LayerEffect draws an offscreen layer's content through a custom effect
// (such as shader.Effect) via Painter.Layer.
type LayerEffect interface {
	EffectMargin() Point
	PaintEffect(p *Painter, box Rect, content *Bitmap, inset Point)
}

// ExactLayerSizeEffect is an optional interface a LayerEffect can implement
// to request an offscreen texture matching its exact pixel dimensions without
// rounding up to block multiples (needed for exact UV wrap / sampling).
type ExactLayerSizeEffect interface {
	ExactLayerSize() bool
}

// EffectColor returns c in straight sRGB [0,1] and extended sRGB for wide gamut.
func (p *Painter) EffectColor(c Color) (srgb, wide [4]float32) {
	srgb = [4]float32{float32(c.R) / 255, float32(c.G) / 255, float32(c.B) / 255, float32(c.A) / 255}
	wide = srgb
	if a, ok := wideRGBA(c); ok {
		wide = a
		p.addWide(scene.WideColors{Color: a, Set: scene.WideColor})
	}
	return srgb, wide
}

// EffectBackdrop computes the backdrop sampling transform for an effect over r.
func (p *Painter) EffectBackdrop(r Rect, blur float32, inset Point) EffectBackdrop {
	rect := p.snap(r)
	m := p.xf
	bk := scene.BackdropOf(m.Bounds(rect), blur, p.s.Width, p.s.Height)
	w, h := bk.Size()
	cx, cy := rect.X+inset.X, rect.Y+inset.Y
	a, b, c, d, x, y := float32(1), float32(0), float32(0), float32(1), float32(0), float32(0)
	if m.Set {
		a, b, c, d, x, y = m.A, m.B, m.C, m.D, m.X, m.Y
	}
	s := p.scale
	return EffectBackdrop{
		ToFrame: [2][3]float32{{a * s, c * s, a*cx + c*cy + x}, {b * s, d * s, b*cx + d*cy + y}},
		Origin:  [2]float32{float32(bk.Area.Min.X), float32(bk.Area.Min.Y)},
		Down:    float32(bk.Down),
		W:       w, H: h,
	}
}

func (in *ShaderInput) op(fx *scene.Effect) scene.EffectOp {
	op := scene.EffectOp{Effect: fx, Uniforms: in.Uniforms, WideUniforms: in.WideUniforms, Blur: in.Blur}
	for i, b := range in.Images {
		if b != nil {
			op.Images[i] = b.img
		}
	}
	return op
}

// EffectWords allocates n zeroed uint32 uniform words in the current frame's scene.
func (p *Painter) EffectWords(n int) []uint32 {
	at := len(p.s.Words)
	p.s.Words = slices.Grow(p.s.Words, n)[:at+n]
	w := p.s.Words[at : at+n : at+n]
	clear(w)
	return w
}

// Effect paints a raw backdrop or shader scene.Effect over rounded rectangle r.
// Used by internal packages such as haruhikage/glass.
func (p *Painter) Effect(fx *scene.Effect, r Rect, radii [4]float32, blur float32, params [5][4]float32) {
	if fx == nil || r.W <= 0 || r.H <= 0 {
		return
	}
	p.add(scene.Op{
		Kind:       scene.OpEffect,
		Rect:       p.snap(r),
		Radii:      p.pixelRadii(radii),
		Continuous: continuousCorners,
		Start:      int32(len(p.s.Effects)),
	})
	p.s.Effects = append(p.s.Effects, scene.EffectOp{Effect: fx, Blur: blur, Params: params})
}

// ShaderEffect fills rounded rectangle r with a compiled shader effect.
func (p *Painter) ShaderEffect(fx *scene.Effect, r Rect, radius float32, in ShaderInput) {
	if fx == nil || r.W <= 0 || r.H <= 0 {
		return
	}
	p.add(scene.Op{
		Kind:       scene.OpEffect,
		Rect:       p.snap(r),
		Radii:      p.radii(radius),
		Continuous: continuousCorners,
		Start:      int32(len(p.s.Effects)),
	})
	p.s.Effects = append(p.s.Effects, in.op(fx))
}

// ShaderInstances draws many instanced quads with a single GPU instanced draw call.
func (p *Painter) ShaderInstances(fx *scene.Effect, quads []Rect, data []float32, stride int, radius float32, in ShaderInput) {
	if fx == nil || len(quads) == 0 || stride < 0 || stride > scene.MaxInstanceData || len(data) < len(quads)*stride {
		return
	}
	gpu.EnableInstances()
	raster.EnableInstances()
	at := len(p.s.Words)
	n := scene.InstanceHead + stride
	words := p.EffectWords(len(quads) * n)
	var bounds scene.Rect
	for i, r := range quads {
		w := words[i*n : (i+1)*n]
		var q scene.Rect
		if r.W > 0 && r.H > 0 {
			q = p.snap(r)
		}
		for k, v := range [scene.InstanceHead]float32{q.X, q.Y, q.W, q.H, r.W, r.H} {
			w[k] = math.Float32bits(v)
		}
		for k, v := range data[i*stride : (i+1)*stride] {
			w[scene.InstanceHead+k] = math.Float32bits(v)
		}
		if q.Empty() {
			continue
		}
		if bounds.Empty() {
			bounds = q
		} else {
			x0, y0 := min(bounds.X, q.X), min(bounds.Y, q.Y)
			x1, y1 := max(bounds.X+bounds.W, q.X+q.W), max(bounds.Y+bounds.H, q.Y+q.H)
			bounds = scene.Rect{X: x0, Y: y0, W: x1 - x0, H: y1 - y0}
		}
	}
	if bounds.Empty() {
		p.s.Words = p.s.Words[:at]
		return
	}
	p.add(scene.Op{
		Kind:       scene.OpEffect,
		Rect:       bounds,
		Radii:      p.radii(radius),
		Continuous: continuousCorners,
		Start:      int32(len(p.s.Effects)),
	})
	op := in.op(fx)
	op.Instances, op.InstanceWords = words, int32(n)
	p.s.Effects = append(p.s.Effects, op)
}

// ShaderFill fills the coverage of text, paths, and icons painted by fn with fx.
func (p *Painter) ShaderFill(fx *scene.Effect, box Rect, in ShaderInput, fn func()) {
	if fx == nil || fn == nil {
		return
	}
	start := len(p.s.Ops)
	opaque := p.opaque
	p.opaque = false
	fn()
	p.opaque = opaque
	origin := p.snap(box)
	at := p.xf
	tail := append([]scene.Op(nil), p.s.Ops[start:]...)
	p.s.Ops = p.s.Ops[:start]
	for _, op := range tail {
		if op.Kind != scene.OpGlyphs || op.End <= op.Start {
			p.s.Ops = append(p.s.Ops, op)
			continue
		}
		masks := int32(len(p.s.Glyphs))
		var bounds scene.Rect
		for _, g := range p.s.Glyphs[op.Start:op.End] {
			if g.Colored {
				continue
			}
			g.Subpixel = false
			p.s.Glyphs = append(p.s.Glyphs, g)
			gb := scene.Rect{X: float32(math.Floor(float64(g.X))), Y: float32(math.Floor(float64(g.Y))), W: g.W + 1, H: g.H + 1}
			if masks == int32(len(p.s.Glyphs))-1 {
				bounds = gb
			} else {
				x0, y0 := min(bounds.X, gb.X), min(bounds.Y, gb.Y)
				x1, y1 := max(bounds.X+bounds.W, gb.X+gb.W), max(bounds.Y+bounds.H, gb.Y+gb.H)
				bounds = scene.Rect{X: x0, Y: y0, W: x1 - x0, H: y1 - y0}
			}
		}
		end := int32(len(p.s.Glyphs))
		if end == masks {
			p.s.Ops = append(p.s.Ops, op)
			continue
		}
		ox, oy := origin.X, origin.Y
		if op.Transform != at {
			if inv, ok := op.Transform.Inverse(); ok {
				ox, oy = inv.Point(at.Point(ox, oy))
			}
		}
		p.s.Ops = append(p.s.Ops, scene.Op{
			Kind:      scene.OpEffect,
			Rect:      bounds,
			Transform: op.Transform,
			Start:     int32(len(p.s.Effects)),
			Opacity:   op.Opacity,
		})
		fop := in.op(fx)
		fop.Glyphs, fop.Origin = [2]int32{masks, end}, [2]float32{ox, oy}
		p.s.Effects = append(p.s.Effects, fop)
		if end-masks < op.End-op.Start {
			c := op
			c.Start = int32(len(p.s.Glyphs))
			for _, g := range p.s.Glyphs[op.Start:op.End] {
				if g.Colored {
					p.s.Glyphs = append(p.s.Glyphs, g)
				}
			}
			c.End = int32(len(p.s.Glyphs))
			p.s.Ops = append(p.s.Ops, c)
		}
	}
}

// Layer renders what fn paints inside box into an offscreen transient layer
// and composites it back through fx (or directly if fx is nil).
func (p *Painter) Layer(box Rect, fx LayerEffect, fn func(lp *Painter)) {
	p.paintOffscreenLayerAt(box, fx, 0, 0, func(lp *Painter, ox, oy float32) {
		lp.Transform(Translation(ox-box.X, oy-box.Y), func() {
			fn(lp)
		})
	})
}

// LayerAt renders what fn paints into an offscreen transient layer covering box
// (expanded by fx.EffectMargin()) and composites it back through fx. Unlike Layer,
// fn receives the layer-local top-left (ox, oy) directly with no transform set on lp,
// preserving exact glyph hinting.
func (p *Painter) LayerAt(box Rect, fx LayerEffect, fn func(lp *Painter, ox, oy float32)) {
	p.paintOffscreenLayerAt(box, fx, 0, 0, fn)
}

// Blur renders what fn paints inside box into an offscreen transient layer
// and composites it back with a Gaussian blur of radius DIPs.
func (p *Painter) Blur(box Rect, radius float32, fn func(lp *Painter)) {
	p.paintOffscreenLayerAt(box, nil, max(radius, 0), 0, func(lp *Painter, ox, oy float32) {
		lp.Transform(Translation(ox-box.X, oy-box.Y), func() {
			fn(lp)
		})
	})
}

// BlurAt is like Blur but passes layer-local origin (ox, oy) to fn with no transform
// set on lp, plus optional extra ink margin in DIPs.
func (p *Painter) BlurAt(box Rect, radius, margin float32, fn func(lp *Painter, ox, oy float32)) {
	p.paintOffscreenLayerAt(box, nil, max(radius, 0), max(margin, 0), fn)
}

// OpacityGroup paints fn at the given opacity as a CSS group opacity layer when
// its painted operations overlap (preventing children from showing through each
// other or through their parent background), and falls back to flat per-op opacity
// when operations do not overlap or contain backdrop effects (such as glass).
func (p *Painter) OpacityGroup(box Rect, opacity, margin float32, fn func(lp *Painter, ox, oy float32)) {
	if fn == nil || box.W <= 0 || box.H <= 0 {
		return
	}
	opacity = max(0, min(opacity, 1))
	if opacity <= 0 {
		return
	}
	if opacity >= 1 {
		fn(p, box.X, box.Y)
		return
	}
	ops0, gl0, st0, fx0, w0, wide0 := len(p.s.Ops), len(p.s.Glyphs), len(p.s.Stops), len(p.s.Effects), len(p.s.Words), len(p.s.Wide)
	canv0, lidx0 := len(p.top.Canvases), p.rt.layerIdx
	prevOp := p.opacity
	p.opacity *= opacity
	slot := p.paintOffscreenLayerAt(box, nil, 0, max(margin, 0), fn)
	p.opacity = prevOp
	if slot == nil {
		p.Opacity(opacity, func() { fn(p, box.X, box.Y) })
		return
	}
	ls := slot.img.Scene
	over, flat := sceneOverlapping(ls, ls.Ops, scene.Rect{W: float32(slot.bmp.w), H: float32(slot.bmp.h)})
	if flat || !over {
		clear(p.s.Ops[ops0:])
		clear(p.s.Effects[fx0:])
		p.s.Ops, p.s.Glyphs, p.s.Stops = p.s.Ops[:ops0], p.s.Glyphs[:gl0], p.s.Stops[:st0]
		p.s.Effects, p.s.Words, p.s.Wide = p.s.Effects[:fx0], p.s.Words[:w0], p.s.Wide[:wide0]
		clear(p.top.Canvases[canv0:])
		p.top.Canvases = p.top.Canvases[:canv0]
		p.rt.layerIdx = lidx0
		p.Opacity(opacity, func() { fn(p, box.X, box.Y) })
	}
}

func (p *Painter) paintOffscreenLayerAt(box Rect, fx LayerEffect, blur, extraMargin float32, fn func(lp *Painter, ox, oy float32)) *layerSlot {
	if fn == nil || box.W <= 0 || box.H <= 0 {
		return nil
	}
	var m Point
	if fx != nil {
		m = fx.EffectMargin()
		m.X, m.Y = max(m.X, 0), max(m.Y, 0)
	} else if extraMargin > 0 {
		m = Point{extraMargin, extraMargin}
	}
	if blur > 0 {
		m.X += 3 * blur
		m.Y += 3 * blur
	}
	s := p.scale
	x0 := float32(math.Floor(float64((box.X - m.X) * s)))
	y0 := float32(math.Floor(float64((box.Y - m.Y) * s)))
	x1 := float32(math.Ceil(float64((box.X + box.W + m.X) * s)))
	y1 := float32(math.Ceil(float64((box.Y + box.H + m.Y) * s)))
	w, h := int(x1-x0), int(y1-y0)
	if w <= 0 || h <= 0 || w > maxEffectLayer || h > maxEffectLayer {
		return nil
	}

	exact := false
	if ex, ok := fx.(ExactLayerSizeEffect); ok && ex.ExactLayerSize() {
		exact = true
	}
	tw, th := layerSide(w), layerSide(h)
	if exact {
		tw, th = w, h
	}

	slot := p.allocLayerSlot(tw, th, w, h, exact)
	slot.img.Transient = true
	ls := slot.img.Scene
	ls.Reset(slot.img.W, slot.img.H, scene.Color{})
	part := slot.img.W != w || slot.img.H != h
	if part {
		ls.Drawn = image.Pt(w, h)
	}
	ls.Scale = s
	ls.MaskAtlas, ls.ColorAtlas, ls.Text = p.s.MaskAtlas, p.s.ColorAtlas, p.s.Text

	lp := &Painter{
		rt:      p.rt,
		top:     p.top,
		s:       ls,
		scale:   s,
		opacity: 1,
		clip:    unbounded,
	}
	ox, oy := box.X-x0/s, box.Y-y0/s
	if part {
		lp.clip = Rect{W: float32(w) / s, H: float32(h) / s}
		lp.Clip(lp.clip, 0, func() { fn(lp, ox, oy) })
	} else {
		fn(lp, ox, oy)
	}

	slot.img.Changed()
	p.top.Canvases = append(p.top.Canvases, slot.img)

	if fx != nil {
		fx.PaintEffect(p, box, slot.bmp, Point{box.X*s - x0, box.Y*s - y0})
		return slot
	}
	p.add(scene.Op{
		Kind:  scene.OpImage,
		Rect:  scene.Rect{X: x0, Y: y0, W: float32(w), H: float32(h)},
		Image: slot.img,
		Src:   scene.Rect{W: float32(w), H: float32(h)},
		Blur:  blur * s,
	})
	return slot
}

func sceneOverlapping(s *scene.Scene, ops []scene.Op, clip scene.Rect) (over, flat bool) {
	const groupOps = 32
	var boxes [groupOps]scene.Rect
	n := 0
	var clips [8]scene.Rect
	depth := 0
	for i := range ops {
		op := &ops[i]
		var b scene.Rect
		hole := false
		switch op.Kind {
		case scene.OpPushClip:
			if depth < len(clips) {
				clips[depth] = clip
				clip = clip.Intersect(op.Transform.Bounds(op.Rect))
			}
			depth++
			continue
		case scene.OpPopClip:
			if depth--; depth >= 0 && depth < len(clips) {
				clip = clips[depth]
			}
			depth = max(depth, 0)
			continue
		case scene.OpHole:
			hole = true
			b = op.Transform.Bounds(op.Rect)
		case scene.OpEffect:
			hole = int(op.Start) < len(s.Effects) && s.Effects[op.Start].Effect != nil && s.Effects[op.Start].Effect.Backdrop
			b = op.Transform.Bounds(op.Rect)
		case scene.OpShadow:
			b = op.Cast
			if !op.Inset {
				e := 1.5*op.Blur + 1
				b = scene.Rect{X: op.Rect.X - e, Y: op.Rect.Y - e, W: op.Rect.W + 2*e, H: op.Rect.H + 2*e}
			}
			b = op.Transform.Bounds(b)
		case scene.OpGlyphs:
			if op.Start >= 0 && op.End <= int32(len(s.Glyphs)) {
				for _, g := range s.Glyphs[op.Start:op.End] {
					r := scene.Rect{X: g.X, Y: g.Y, W: max(g.W, float32(g.UW)), H: max(g.H, float32(g.VH))}
					if g.Transform.Set {
						r = g.Transform.Bounds(r)
					}
					r = op.Transform.Bounds(r)
					if b.Empty() {
						b = r
					} else {
						x0, y0 := min(b.X, r.X), min(b.Y, r.Y)
						b = scene.Rect{X: x0, Y: y0, W: max(b.X+b.W, r.X+r.W) - x0, H: max(b.Y+b.H, r.Y+r.H) - y0}
					}
				}
			}
		default:
			b = op.Transform.Bounds(op.Rect)
		}
		if hole {
			return false, true
		}
		b = b.Intersect(clip)
		if over || b.Empty() {
			continue
		}
		if n == len(boxes) {
			over = true
			continue
		}
		for _, o := range boxes[:n] {
			if b.X < o.X+o.W && o.X < b.X+b.W && b.Y < o.Y+o.H && o.Y < b.Y+b.H {
				over = true
				break
			}
		}
		boxes[n] = b
		n++
	}
	return over, flat
}

func (p *Painter) allocLayerSlot(tw, th, w, h int, exact bool) *layerSlot {
	idx := p.rt.layerIdx
	p.rt.layerIdx++
	if idx >= len(p.rt.layers) {
		img := scene.NewCanvas(tw, th)
		slot := &layerSlot{img: img, bmp: &Bitmap{img: img, w: w, h: h}}
		p.rt.layers = append(p.rt.layers, slot)
		return slot
	}
	slot := p.rt.layers[idx]
	switch img := slot.img; {
	case exact && (img.W != tw || img.H != th):
		img.Resize(tw, th)
	case !exact && (img.W < w || img.H < h || img.W-w >= 2*effectLayerStep || img.H-h >= 2*effectLayerStep):
		img.Resize(tw, th)
	}
	if slot.bmp == nil || slot.bmp.w != w || slot.bmp.h != h {
		slot.bmp = &Bitmap{img: slot.img, w: w, h: h}
	}
	return slot
}
