package haruhikage

import (
	"encoding/binary"
	"hash/maphash"
	"image"
	"image/color"
	"math"
	"runtime"
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/svg"
	"github.com/AnonTokyoLabs/haruhikage/internal/text"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// continuousCorners curves rounded corners continuously on macOS.
const continuousCorners = runtime.GOOS == "darwin"

type pictureKey struct {
	doc           *svg.Doc
	w, h          int
	dark, stretch bool
	current       color.NRGBA
}

type picture struct {
	img  *scene.Image
	used uint64
}

type layerSlot struct {
	img *scene.Image
	bmp *Bitmap
}

// paintRuntime owns reusable per-session/per-worker painting resources
// (text system, path rasterizer, SVG cache, clip masks, and transient layers).
type paintRuntime struct {
	text        *text.System
	paths       *pathState
	pictures    map[pictureKey]*picture
	picturesMax int
	layers      []*layerSlot
	layerIdx    int
	paints      uint64
	accelerated bool
	dark        bool
}

func newPaintRuntime(locale string, dark, accelerated bool) *paintRuntime {
	ts := text.New()
	if locale != "" {
		ts.SetLanguage(locale)
	}
	return &paintRuntime{
		text:        ts,
		accelerated: accelerated,
		dark:        dark,
	}
}

func (rt *paintRuntime) close() {
	if rt.text != nil {
		rt.text.CloseEngine()
		rt.text = nil
	}
}

func (rt *paintRuntime) pathState() *pathState {
	if rt.paths == nil {
		rt.paths = &pathState{}
	}
	return rt.paths
}

func (rt *paintRuntime) picture(s *SVG, k pictureKey, current color.NRGBA) *scene.Image {
	if rt.pictures == nil {
		rt.pictures = map[pictureKey]*picture{}
	}
	k.current = current
	if pic, ok := rt.pictures[k]; ok {
		pic.used = rt.paints
		return pic.img
	}
	rt.sweepPictures(rt.paints)
	pic := &picture{img: scene.NewImageRGBA(k.w, k.h, make([]byte, k.w*k.h*4)), used: rt.paints}
	rt.pictures[k] = pic
	o := s.options(current, k.dark, rt.text)
	o.Stretch = k.stretch
	k.doc.Draw(&image.RGBA{Pix: pic.img.Pix, Stride: k.w * 4, Rect: image.Rect(0, 0, k.w, k.h)}, o)
	pic.img.Changed()
	return pic.img
}

func (rt *paintRuntime) sweepPictures(now uint64) {
	if len(rt.pictures) < rt.picturesMax {
		return
	}
	for k, pic := range rt.pictures {
		if pic.used+2 < now {
			delete(rt.pictures, k)
		}
	}
	rt.picturesMax = max(2*len(rt.pictures), 32)
}

// buildScene builds one frame into dst by invoking draw(p) with automatic
// glyph/mask atlas growth retry if the atlas fills mid-frame.
func (rt *paintRuntime) buildScene(dst *scene.Scene, pw, ph int, scale float32, bg Color, transparent bool, draw func(p *Painter)) {
	if scale <= 0 {
		scale = 1
	}
	rt.text.BeginFrame()
	rt.paints++
	clearCol := scene.Color{}
	bgCol := scene.Color{}
	if !transparent {
		if !bg.IsSet() {
			bg = Black
		}
		clearCol = sceneColor(bg)
		if bg.A == 255 {
			bgCol = clearCol
		}
	}
	for try := 0; ; try++ {
		rt.layerIdx = 0
		dst.Reset(pw, ph, clearCol)
		dst.Frame = scene.NewFrame()
		dst.Scale = scale
		dst.Background = bgCol
		dst.MaskAtlas, dst.ColorAtlas = rt.text.MaskAtlas, rt.text.ColorAtlas
		dst.Text = rt.text.TextParams()
		p := &Painter{
			rt:      rt,
			top:     dst,
			s:       dst,
			scale:   scale,
			opacity: 1,
			clip:    geom.Rect{W: float32(pw) / scale, H: float32(ph) / scale},
		}
		if draw != nil {
			draw(p)
		}
		if try == 2 || !rt.text.Full() {
			break
		}
		rt.text.MakeRoom()
	}
	rt.text.EndFrame()
}

// Painter is a stateless immediate-mode 2D and 3D drawing context for a frame
// or offscreen Canvas. Coordinates are in DIPs (device pixels divided by Scale).
type Painter struct {
	rt      *paintRuntime
	top     *scene.Scene
	s       *scene.Scene
	scale   float32
	opacity float32
	opaque  bool
	clip    geom.Rect
	xf      scene.Affine

	pathPaint    Gradient
	imageRadii   [4]float32
	imageGray    bool
	imageCurrent Color
}

// Size returns the dimensions of the current render target in DIPs.
func (p *Painter) Size() (w, h float32) {
	return float32(p.s.Width) / p.scale, float32(p.s.Height) / p.scale
}

// Scale returns how many device pixels correspond to 1 DIP.
func (p *Painter) Scale() float32 { return p.scale }

// Visible returns the current visible clip bounds in local DIPs.
func (p *Painter) Visible() geom.Rect { return p.clip }

// Accelerated reports whether this render session draws on a hardware GPU.
func (p *Painter) Accelerated() bool { return p.rt != nil && p.rt.accelerated }

// Dark reports whether this render session uses the dark color scheme.
func (p *Painter) Dark() bool { return p.rt != nil && p.rt.dark }

// SessionKey returns a stable opaque key identifying the owning render worker
// or session runtime for this Painter.
func (p *Painter) SessionKey() uintptr {
	if p == nil {
		return 0
	}
	return uintptr(unsafe.Pointer(p.rt))
}

// SetSubpixel enables or disables subpixel (LCD/ClearType) glyph rasterization
// for untransformed text painted onto opaque backgrounds, returning the prior setting.
func (p *Painter) SetSubpixel(on bool) bool {
	prev := p.opaque
	p.opaque = on
	return prev
}

func (p *Painter) lcd() bool { return p.opaque && !p.xf.Set }

// WithImageStyle runs fn with grayscale and SVG currentColor image options set.
func (p *Painter) WithImageStyle(grayscale bool, current Color, fn func()) {
	prevGray, prevCur := p.imageGray, p.imageCurrent
	p.imageGray, p.imageCurrent = grayscale, current
	defer func() { p.imageGray, p.imageCurrent = prevGray, prevCur }()
	fn()
}

// GlyphAtlasFull reports whether the current frame's glyph/mask atlas overflowed
// during painting, meaning the engine will call MakeRoom and repaint the frame.
// Callers caching offscreen Canvas results across frames should skip caching
// while this is true so incomplete canvases are redrawn after the atlas grows.
func (p *Painter) GlyphAtlasFull() bool {
	return p != nil && p.rt != nil && p.rt.text != nil && p.rt.text.Full()
}

func (p *Painter) pathState() *pathState { return p.rt.pathState() }

//go:noinline
func (p *Painter) add(op scene.Op) {
	p.s.Ops = append(p.s.Ops, op)
	p.added(&p.s.Ops[len(p.s.Ops)-1])
}

func (p *Painter) newOp() *scene.Op {
	p.s.Ops = append(p.s.Ops, scene.Op{})
	return &p.s.Ops[len(p.s.Ops)-1]
}

func (p *Painter) added(op *scene.Op) {
	if p.xf.Set {
		op.Transform = p.xf.Mul(op.Transform)
	}
	if p.opacity < 1 {
		if op.Opacity == 0 {
			op.Opacity = p.opacity
		} else {
			op.Opacity *= p.opacity
		}
	}
}

func (p *Painter) snap(r geom.Rect) scene.Rect {
	s := p.scale
	x0, y0 := round(r.X*s), round(r.Y*s)
	x1, y1 := round((r.X+r.W)*s), round((r.Y+r.H)*s)
	return scene.Rect{X: x0, Y: y0, W: x1 - x0, H: y1 - y0}
}

func (p *Painter) radii(r float32) [4]float32 {
	r *= p.scale
	return [4]float32{r, r, r, r}
}

func (p *Painter) pixelRadii(r [4]float32) [4]float32 {
	s := p.scale
	return [4]float32{r[0] * s, r[1] * s, r[2] * s, r[3] * s}
}

func (p *Painter) borderWidth(bw float32) float32 { return max(round(bw*p.scale), 1) }

func (p *Painter) wide(c, c2, border Color) uint16 {
	if !c.IsWide() && !c2.IsWide() && !border.IsWide() {
		return 0
	}
	var w scene.WideColors
	if a, ok := wideRGBA(c); ok {
		w.Color, w.Set = a, w.Set|scene.WideColor
	}
	if a, ok := wideRGBA(c2); ok {
		w.Color2, w.Set = a, w.Set|scene.WideColor2
	}
	if a, ok := wideRGBA(border); ok {
		w.Border, w.Set = a, w.Set|scene.WideBorder
	}
	if w.Set == 0 {
		return 0
	}
	return p.addWide(w)
}

func (p *Painter) addWide(w scene.WideColors) uint16 {
	n := len(p.s.Wide)
	if n > 0 && p.s.Wide[n-1] == w {
		return uint16(n)
	}
	if n >= math.MaxUint16 {
		return 0
	}
	p.s.Wide = append(p.s.Wide, w)
	return uint16(n + 1)
}

// Fill paints rectangle r in c with uniform corner radius.
func (p *Painter) Fill(r geom.Rect, c Color, radius float32) {
	p.fillRadii(r, p.radii(radius), c, 0, Color{})
}

// FillRadii paints rectangle r in c with individual corner radii (TL, TR, BR, BL) in DIPs.
func (p *Painter) FillRadii(r geom.Rect, c Color, radii [4]float32) {
	p.fillRadii(r, p.pixelRadii(radii), c, 0, Color{})
}

func (p *Painter) fillRadii(r geom.Rect, radii [4]float32, bg Color, bw float32, bc Color) {
	op := p.newOp()
	op.Kind, op.Rect, op.Radii, op.Continuous, op.Color = scene.OpFill, p.snap(r), radii, continuousCorners, sceneColor(bg)
	if bw > 0 && bc.A > 0 {
		b := p.borderWidth(bw)
		op.Border, op.BorderColor = [4]float32{b, b, b, b}, sceneColor(bc)
	} else {
		bc = Color{}
	}
	op.Wide = p.wide(bg, Color{}, bc)
	p.added(op)
}

// FillStyled paints r with individual corner radii, background bg, per-side
// borders (top, right, bottom, left), border color bc, and optional dashed style
// in a single scene op.
func (p *Painter) FillStyled(r geom.Rect, radii [4]float32, bg Color, borders [4]float32, bc Color, dashed bool) {
	pr := p.pixelRadii(radii)
	var bw [4]float32
	for i, w := range borders {
		if w > 0 {
			bw[i] = p.borderWidth(w)
		}
	}
	hasBorder := scene.HasBorder(bw) && bc.A > 0
	if bg.A == 0 && !hasBorder {
		return
	}
	op := p.newOp()
	op.Kind, op.Rect, op.Radii, op.Continuous, op.Color = scene.OpFill, p.snap(r), pr, continuousCorners, sceneColor(bg)
	if hasBorder {
		op.Border, op.BorderColor, op.Dashed = bw, sceneColor(bc), dashed
	} else {
		bc = Color{}
	}
	op.Wide = p.wide(bg, Color{}, bc)
	p.added(op)
}

// Border paints an inset border around r of width DIPs and corner radius.
func (p *Painter) Border(r geom.Rect, c Color, width, radius float32) {
	p.fillRadii(r, p.radii(radius), Transparent, width, c)
}

// BorderSides paints per-side borders (top, right, bottom, left) with individual corner radii.
func (p *Painter) BorderSides(r geom.Rect, c Color, widths, radii [4]float32, dashed bool) {
	if c.A == 0 {
		return
	}
	var bw [4]float32
	for i, w := range widths {
		if w > 0 {
			bw[i] = p.borderWidth(w)
		}
	}
	if !scene.HasBorder(bw) {
		return
	}
	p.add(scene.Op{
		Kind:        scene.OpFill,
		Rect:        p.snap(r),
		Radii:       p.pixelRadii(radii),
		Continuous:  continuousCorners,
		Border:      bw,
		BorderColor: sceneColor(c),
		Dashed:      dashed,
		Wide:        p.wide(Color{}, Color{}, c),
	})
}

// StrokeDashed paints a dashed rounded-rectangle outline inside r.
func (p *Painter) StrokeDashed(r geom.Rect, c Color, radius, width float32) {
	if width <= 0 || c.A == 0 {
		return
	}
	b := p.borderWidth(width)
	p.add(scene.Op{
		Kind:        scene.OpFill,
		Rect:        p.snap(r),
		Radii:       p.radii(radius),
		Continuous:  continuousCorners,
		Border:      [4]float32{b, b, b, b},
		BorderColor: sceneColor(c),
		Dashed:      true,
		Wide:        p.wide(Color{}, Color{}, c),
	})
}

// Shadow paints a CSS-style drop shadow cast outside r.
func (p *Painter) Shadow(r geom.Rect, radius, x, y, blur, spread float32, c Color) {
	p.ShadowRadii(r, [4]float32{radius, radius, radius, radius}, x, y, blur, spread, c)
}

// ShadowRadii paints a CSS-style drop shadow cast outside r with per-corner radii.
func (p *Painter) ShadowRadii(r geom.Rect, radii [4]float32, x, y, blur, spread float32, c Color) {
	if c.A == 0 || blur <= 0 && spread <= 0 && x == 0 && y == 0 {
		return
	}
	pr := p.pixelRadii(radii)
	sr := geom.Rect{r.X + x - spread, r.Y + y - spread, r.W + 2*spread, r.H + 2*spread}
	grownPR := pr
	if spread != 0 {
		grown := radii
		for i := range grown {
			if grown[i] > 0 {
				grown[i] = max(grown[i]+spread, 0)
			}
		}
		grownPR = p.pixelRadii(grown)
	}
	op := p.newOp()
	op.Kind, op.Rect, op.Radii, op.Continuous = scene.OpShadow, p.snap(sr), grownPR, continuousCorners
	op.Color, op.Wide, op.Blur = sceneColor(c), p.wide(c, Color{}, Color{}), max(blur, 0)*p.scale
	op.Cast, op.CastRadii = p.snap(r), pr
	p.added(op)
}

// InsetShadow paints a CSS-style inner shadow inside r.
func (p *Painter) InsetShadow(r geom.Rect, radius, x, y, blur, spread float32, c Color) {
	p.InsetShadowRadii(r, [4]float32{radius, radius, radius, radius}, [4]float32{}, x, y, blur, spread, c)
}

// InsetShadowRadii paints a CSS-style inner shadow inside r with per-corner radii
// and optional border widths (top, right, bottom, left).
func (p *Painter) InsetShadowRadii(r geom.Rect, radii, borders [4]float32, x, y, blur, spread float32, c Color) {
	if c.A == 0 {
		return
	}
	pad := p.snap(r)
	padRadii := scene.FitRadii(pad, p.pixelRadii(radii))
	var bw [4]float32
	for i, w := range borders {
		if w > 0 {
			bw[i] = p.borderWidth(w)
		}
	}
	if scene.HasBorder(bw) {
		pad, padRadii = scene.InnerRadii(pad, padRadii, bw)
	}
	if pad.Empty() {
		return
	}
	s := p.scale
	sp := spread * s
	hole := scene.Rect{
		X: pad.X + round(x*s) + sp,
		Y: pad.Y + round(y*s) + sp,
		W: max(pad.W-2*sp, 0),
		H: max(pad.H-2*sp, 0),
	}
	holeRadii := padRadii
	for i := range holeRadii {
		if holeRadii[i] > 0 {
			holeRadii[i] = max(holeRadii[i]-sp, 0)
		}
	}
	p.add(scene.Op{
		Kind:       scene.OpShadow,
		Inset:      true,
		Rect:       hole,
		Radii:      holeRadii,
		Continuous: continuousCorners,
		Color:      sceneColor(c),
		Wide:       p.wide(c, Color{}, Color{}),
		Blur:       max(blur, 0) * s,
		Cast:       pad,
		CastRadii:  padRadii,
	})
}

// Line paints an axis-aligned line from (x0, y0) to (x1, y1) of width DIPs.
func (p *Painter) Line(x0, y0, x1, y1, width float32, c Color) {
	r := geom.Rect{min(x0, x1), min(y0, y1), abs32(x1 - x0), abs32(y1 - y0)}
	if r.W < r.H {
		r.X -= width / 2
		r.W = width
	} else {
		r.Y -= width / 2
		r.H = width
	}
	p.Fill(r, c, 0)
}

// Transform paints fn through projective/affine matrix m relative to the current transform.
func (p *Painter) Transform(m geom.Matrix, fn func()) {
	scene.FoldTranslations()
	xf, clip := p.xf, p.clip
	t := matrixScene(m, p.scale)
	if !t.Set {
		if !p.xf.Set {
			fn()
			return
		}
		t = scene.Affine{A: 1, D: 1, Set: true}
	}
	p.xf = p.xf.Mul(t)
	p.clip = posedClip(p.clip, matrixScene(m, 1))
	defer func() { p.xf, p.clip = xf, clip }()
	fn()
}

// Opacity paints fn with opacity multiplied by a (clamped to [0, 1]).
func (p *Painter) Opacity(a float32, fn func()) {
	a = max(0, min(a, 1))
	if a <= 0 {
		return
	}
	prev := p.opacity
	p.opacity *= a
	defer func() { p.opacity = prev }()
	fn()
}

// Clip paints fn clipped to rounded rectangle r.
func (p *Painter) Clip(r geom.Rect, radius float32, fn func()) {
	p.ClipRadii(r, [4]float32{radius, radius, radius, radius}, fn)
}

// ClipRadii paints fn clipped to r with per-corner radii (TL, TR, BR, BL) in DIPs.
func (p *Painter) ClipRadii(r geom.Rect, radii [4]float32, fn func()) {
	prev := p.clip
	p.add(scene.Op{Kind: scene.OpPushClip, Rect: p.snap(r), Radii: p.pixelRadii(radii), Continuous: continuousCorners})
	p.clip = p.clip.Intersect(r)
	defer func() {
		p.popClip()
		p.clip = prev
	}()
	fn()
}

// ClipTransformed paints fn clipped to rounded rectangle r transformed by m
// relative to the painter's current transform, without changing the transform
// seen by fn itself. Coordinates are kept exact (not pixel-snapped).
func (p *Painter) ClipTransformed(m geom.Matrix, r geom.Rect, radius float32, fn func()) {
	xf := p.xf
	t := matrixScene(m, p.scale)
	if t.Set {
		p.xf = p.xf.Mul(t)
	}
	s := p.scale
	sr := scene.Rect{X: r.X * s, Y: r.Y * s, W: r.W * s, H: r.H * s}
	p.add(scene.Op{Kind: scene.OpPushClip, Rect: sr, Radii: p.pixelRadii([4]float32{radius, radius, radius, radius}), Continuous: continuousCorners})
	p.xf = xf
	defer p.popClip()
	fn()
}

// MaskGradient masks what fn paints inside r by the alpha channel of gradient g.
func (p *Painter) MaskGradient(r geom.Rect, g Gradient, fn func()) {
	op := scene.Op{Kind: scene.OpPushClip, Rect: p.snap(r)}
	g.paintOp(p, &op)
	p.add(op)
	defer p.popClip()
	fn()
}

// MaskImage masks what fn paints inside r by the alpha channel of bitmap b.
func (p *Painter) MaskImage(b *Bitmap, r geom.Rect, fn func()) {
	if b == nil || b.w <= 0 || b.h <= 0 {
		return
	}
	p.add(scene.Op{
		Kind:     scene.OpPushClip,
		Rect:     p.snap(r),
		ImageIdx: p.s.AddImage(b.img),
		Src:      scene.Rect{W: float32(b.w), H: float32(b.h)},
	})
	defer p.popClip()
	fn()
}

//go:noinline
func (p *Painter) popClip() { p.s.Ops = append(p.s.Ops, scene.Op{Kind: scene.OpPopClip}) }

// Image paints a *Bitmap or *SVG fitted inside box according to fit.
func (p *Painter) Image(src ImageSource, box geom.Rect, fit Fit) {
	p.ImageRounded(src, box, fit, [4]float32{})
}

// ImageRounded paints a *Bitmap or *SVG fitted inside box with rounded corners.
func (p *Painter) ImageRounded(src ImageSource, box geom.Rect, fit Fit, radii [4]float32) {
	prevRadii := p.imageRadii
	p.imageRadii = radii
	defer func() { p.imageRadii = prevRadii }()
	switch s := src.(type) {
	case nil:
	case *Bitmap:
		if s == nil || s.w == 0 || s.h == 0 {
			return
		}
		iw, ih := float32(s.w), float32(s.h)
		dst := fitIn(box, iw, ih, fit)
		img, pixelated := s.img, s.pixelated
		if d := p.snap(dst); d.W > 0 && d.H > 0 {
			shrink := p.shrink(iw, ih, dst)
			if shrink > 1 {
				pixelated = false
			}
			if shrink >= 2 {
				img = s.smaller(shrink)
				iw *= float32(img.W) / float32(s.img.W)
				ih *= float32(img.H) / float32(s.img.H)
			}
		}
		p.image(img, box, dst, iw, ih, pixelated)
	case *SVG:
		if s == nil || s.w <= 0 || s.h <= 0 {
			return
		}
		dst := fitIn(box, s.w, s.h, fit)
		d := p.snap(dst)
		w, h := int(d.W), int(d.H)
		if w <= 0 || h <= 0 || w > 4096 || h > 4096 {
			return
		}
		current := color.NRGBA{A: 255}
		if s.doc.UsesCurrentColor() && p.imageCurrent.IsSet() {
			c := p.imageCurrent
			current = color.NRGBA{c.R, c.G, c.B, c.A}
		}
		dark := s.dark || (p.rt.dark && s.doc.UsesColorScheme())
		img := p.rt.picture(s, pictureKey{doc: s.doc, w: w, h: h, dark: dark, stretch: fit == FillBox}, current)
		p.image(img, box, dst, float32(w), float32(h), false)
	}
}

// shrink returns how many times smaller than its w×h pixels a picture shows
// at dst: by dst's size alone, whose snapped one is a pixel more or less as
// it moves, without what float32's rounding leaves 4 times short of 4.
func (p *Painter) shrink(w, h float32, dst geom.Rect) float32 {
	return round(min(w/(dst.W*p.scale), h/(dst.H*p.scale))*1024) / 1024
}

func (p *Painter) image(img *scene.Image, box, dst geom.Rect, iw, ih float32, pixelated bool) {
	d := p.snap(dst)
	b := p.snap(box)
	shown := scene.Rect{X: max(d.X, b.X), Y: max(d.Y, b.Y)}
	shown.W = min(d.X+d.W, b.X+b.W) - shown.X
	shown.H = min(d.Y+d.H, b.Y+b.H) - shown.Y
	if shown.W <= 0 || shown.H <= 0 || d.W <= 0 || d.H <= 0 {
		return
	}
	sx, sy := iw/d.W, ih/d.H
	src := scene.Rect{X: (shown.X - d.X) * sx, Y: (shown.Y - d.Y) * sy, W: shown.W * sx, H: shown.H * sy}
	op := scene.Op{Kind: scene.OpImage, Rect: shown, ImageIdx: p.s.AddImage(img), Src: src, Pixelated: pixelated, Grayscale: p.imageGray}
	if p.imageRadii != [4]float32{} {
		op.Radii, op.Continuous = p.pixelRadii(p.imageRadii), continuousCorners
	}
	p.add(op)
}

var svgSeed = maphash.MakeSeed()

// Icon paints an SVG's silhouette tinted with c fitted into r via the mask atlas.
func (p *Painter) Icon(s *SVG, r geom.Rect, c Color) {
	if s == nil || c.A == 0 {
		return
	}
	d := p.snap(fitIn(r, s.w, s.h, Contain))
	w, h := int(d.W), int(d.H)
	if w <= 0 || h <= 0 || w > 4096 || h > 4096 {
		return
	}
	dark := s.dark || (p.rt.dark && s.doc.UsesColorScheme())
	var buf [17]byte
	buf[0] = 's'
	if dark {
		buf[0] = 'S'
	}
	binary.LittleEndian.PutUint64(buf[1:], s.id)
	binary.LittleEndian.PutUint32(buf[9:], uint32(w))
	binary.LittleEndian.PutUint32(buf[13:], uint32(h))
	sys := p.rt.text
	gi := sys.Mask(maphash.Bytes(svgSeed, buf[:]), func() (int, int, []byte) {
		img := image.NewRGBA(image.Rect(0, 0, w, h))
		s.doc.Draw(img, s.options(color.NRGBA{A: 255}, dark, sys))
		mask := make([]byte, w*h)
		for i := range mask {
			mask[i] = img.Pix[i*4+3]
		}
		return w, h, mask
	})
	if !gi.OK {
		return
	}
	start := int32(len(p.s.Glyphs))
	c = c.Alpha(p.opacity)
	p.s.Glyphs = append(p.s.Glyphs, scene.Glyph{
		X: d.X, Y: d.Y, W: float32(gi.W), H: float32(gi.H),
		U: gi.X, V: gi.Y, UW: gi.W, VH: gi.H,
		Color: sceneColor(c),
		Wide:  p.wide(c, Color{}, Color{}),
	})
	p.s.Ops = append(p.s.Ops, scene.Op{Kind: scene.OpGlyphs, Start: start, End: start + 1, Transform: p.xf})
}

// ImageRegion paints source rectangle src (in pixels; empty = full bitmap) of b
// into destination rectangle dst (in DIPs), with optional flip and tint.
func (p *Painter) ImageRegion(b *Bitmap, src, dst geom.Rect, opts ...ImageOptions) {
	if b == nil || b.w == 0 || b.h == 0 {
		return
	}
	if src.W <= 0 || src.H <= 0 {
		src = geom.Rect{W: float32(b.w), H: float32(b.h)}
	}
	d := p.snap(dst)
	if d.W <= 0 || d.H <= 0 || p.outOfView(d) {
		return
	}
	img, pixelated := b.img, b.pixelated
	sr := scene.Rect{X: src.X, Y: src.Y, W: src.W, H: src.H}
	if shrink := p.shrink(src.W, src.H, dst); shrink > 1 {
		pixelated = false
		if shrink >= 2 {
			img = b.smaller(shrink)
			kx, ky := float32(img.W)/float32(b.img.W), float32(img.H)/float32(b.img.H)
			sr = scene.Rect{X: src.X * kx, Y: src.Y * ky, W: src.W * kx, H: src.H * ky}
		}
	}
	var tint scene.Color
	if len(opts) > 0 {
		o := opts[0]
		if o.FlipX {
			sr.X, sr.W = sr.X+sr.W, -sr.W
		}
		if o.FlipY {
			sr.Y, sr.H = sr.Y+sr.H, -sr.H
		}
		if o.Tint.IsSet() {
			tint = sceneColor(o.Tint)
		}
	}
	p.add(scene.Op{Kind: scene.OpImage, Rect: d, ImageIdx: p.s.AddImage(img), Src: sr, Color: tint, Pixelated: pixelated})
}

func (p *Painter) outOfView(d scene.Rect) bool {
	b, view := d, p.clip
	view = geom.Rect{X: view.X * p.scale, Y: view.Y * p.scale, W: view.W * p.scale, H: view.H * p.scale}
	if p.xf.Set {
		if p.xf.Perspective() || p.s.Width <= 0 || p.s.Height <= 0 {
			return false
		}
		b = p.xf.Bounds(d)
		view = geom.Rect{W: float32(p.s.Width), H: float32(p.s.Height)}
	}
	return !(b.X < view.X+view.W && view.X < b.X+b.W && b.Y < view.Y+view.H && view.Y < b.Y+b.H)
}
