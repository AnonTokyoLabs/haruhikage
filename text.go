package haruhikage

import (
	"image"
	"math"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/AnonTokyoLabs/haruhikage/internal/raster"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/text"
)

// Font weight constants (CSS numeric weights 100..900).
const (
	WeightThin       = 100
	WeightExtraLight = 200
	WeightLight      = 300
	WeightNormal     = 400
	WeightMedium     = 500
	WeightSemiBold   = 600
	WeightBold       = 700
	WeightExtraBold  = 800
	WeightBlack      = 900
)

// TextAlign controls horizontal alignment of shaped text lines.
type TextAlign uint8

const (
	AlignStart TextAlign = iota
	AlignCenter
	AlignEnd
)

// TextStyle describes font and typographic attributes for shaping and painting text.
type TextStyle struct {
	// Family is a comma-separated font family list ("" for system UI, "monospace", etc.).
	Family string
	// Size is the font size in DIPs (14 when zero).
	Size float32
	// Weight is 100..900 (400 when zero).
	Weight int
	Italic bool
	// LineHeight is a multiplier of Size (0 uses the font's metrics).
	LineHeight float32
	// FixedLineHeight overrides LineHeight with a fixed height in DIPs.
	FixedLineHeight float32
	// LetterSpacing adds DIPs between characters.
	LetterSpacing float32
	// Features is a comma-separated list of OpenType feature tags (e.g. "tnum, liga=0").
	Features string
	// Color is the text color for Span painting (optional).
	Color Color
	// Underline and Strikethrough enable text decorations in TextSpans.
	Underline     bool
	Strikethrough bool
	// BaselineShift raises (>0) or lowers (<0) glyphs relative to the baseline in DIPs.
	BaselineShift float32
	// Wrapping / truncation options for ShapeText.
	NoWrap     bool
	MaxLines   int
	Ellipsis   string
	SingleLine bool
	Align      TextAlign
}

func (st TextStyle) toText() text.Style {
	size := st.Size
	if size <= 0 {
		size = 14
	}
	lh := st.LineHeight
	if st.FixedLineHeight > 0 {
		lh = st.FixedLineHeight / size
	}
	return text.Style{
		Family:        st.Family,
		Size:          size,
		Weight:        st.Weight,
		Italic:        st.Italic,
		LineHeight:    lh,
		LetterSpacing: st.LetterSpacing,
		Features:      st.Features,
	}
}

// Span is a styled run of text for ShapeRichText, Painter.TextSpans, and RasterizeSpan.
type Span struct {
	Text                                     string
	Style                                    TextStyle
	ObjectWidth, ObjectHeight, ObjectDescent float32
}

// TextShape configures paragraph layout in ShapeRichText.
type TextShape struct {
	Width        float32
	Align        TextAlign
	RTL          bool
	Justify      bool
	Indent       float32
	NoBreakWords bool
	Balance      bool
	Pretty       bool
	BreakAll     bool
}

// TextLayout holds a shaped paragraph ready to be measured or painted with Painter.Text.
type TextLayout struct {
	l *text.Layout
}

// Width returns the width of the widest shaped line in DIPs.
func (l *TextLayout) Width() float32 {
	if l == nil || l.l == nil {
		return 0
	}
	return l.l.Width
}

// Height returns the total height of the shaped text in DIPs.
func (l *TextLayout) Height() float32 {
	if l == nil || l.l == nil {
		return 0
	}
	return l.l.Height
}

// LineCount returns the number of shaped lines.
func (l *TextLayout) LineCount() int {
	if l == nil || l.l == nil {
		return 0
	}
	return len(l.l.Lines)
}

// LineMetrics describes the layout geometry of a single shaped line in DIPs.
type LineMetrics struct {
	X, Y      float32
	Width     float32
	Height    float32
	Baseline  float32
	Ascent    float32
	Descent   float32
}

// LineMetrics returns the metrics of shaped line i.
func (l *TextLayout) LineMetrics(i int) (LineMetrics, bool) {
	if l == nil || l.l == nil || i < 0 || i >= len(l.l.Lines) {
		return LineMetrics{}, false
	}
	ln := &l.l.Lines[i]
	return LineMetrics{
		X: ln.X, Y: ln.Y, Width: ln.Width, Height: ln.Height,
		Baseline: ln.Baseline, Ascent: ln.Ascent, Descent: ln.Descent,
	}, true
}

// RuneCount returns the number of runes in the shaped layout.
func (l *TextLayout) RuneCount() int {
	if l == nil || l.l == nil {
		return 0
	}
	return len(l.l.Runes)
}

// FontMetrics returns vertical font metrics (ascent, descent, lineHeight, baseline)
// for st using the shared text system (safe to call outside a Painter).
func FontMetrics(st TextStyle) (ascent, descent, lineHeight, baseline float32) {
	ts := st.toText()
	l := text.Shared().Layout(text.Params{Text: "Mg", Style: ts, NoWrap: true})
	if len(l.Lines) > 0 {
		ln := l.Lines[0]
		return ln.Ascent, ln.Descent, ln.Height, ln.Baseline
	}
	a, d, h := text.Shared().Metrics(ts)
	return a, d, h, a
}

func shapeText(sys *text.System, s string, st TextStyle, width float32) *TextLayout {
	params := text.Params{
		Text:     s,
		Style:    st.toText(),
		Width:    width,
		NoWrap:   st.NoWrap,
		MaxLines: st.MaxLines,
		Ellipsis: st.Ellipsis,
	}
	if st.SingleLine {
		params.MaxLines = 1
	}
	switch st.Align {
	case AlignCenter:
		params.Align = text.Center
	case AlignEnd:
		params.Align = text.End
	}
	return &TextLayout{l: sys.Layout(params)}
}

// ShapeTextShared lays out s using the shared text system (safe to call outside a Painter).
func ShapeTextShared(s string, st TextStyle, width float32) *TextLayout {
	return shapeText(text.Shared(), s, st, width)
}

// MeasureText lays out s using the shared text system (outside a Painter) and
// returns its width and height in DIPs.
func MeasureText(s string, st TextStyle, width float32) (w, h float32) {
	l := ShapeTextShared(s, st, width)
	return l.Width(), l.Height()
}

// Truncated reports whether MaxLines/SingleLine truncated the text.
func (l *TextLayout) Truncated() bool {
	if l == nil || l.l == nil {
		return false
	}
	return l.l.Truncated
}

// RegisterFont registers an embedded TTF/OTF font globally for all render sessions
// and RasterizeSpan calls under family (or its own name if family is "").
func RegisterFont(data []byte, family string) error {
	return text.RegisterAppFont(data, family)
}

func shapeRich(sys *text.System, spans []Span, base text.Style, shape TextShape) *text.Layout {
	var b strings.Builder
	var runs []text.Span
	end := 0
	for i := range spans {
		sp := &spans[i]
		b.WriteString(sp.Text)
		end += utf8.RuneCountInString(sp.Text)
		run := text.Span{
			End:           end,
			Family:        sp.Style.Family,
			Size:          sp.Style.Size,
			Weight:        sp.Style.Weight,
			Italic:        sp.Style.Italic,
			LetterSpacing: sp.Style.LetterSpacing,
			SpacingSet:    sp.Style.LetterSpacing != 0,
			Features:      sp.Style.Features,
			ObjectWidth:   sp.ObjectWidth,
			ObjectHeight:  sp.ObjectHeight,
			ObjectDescent: sp.ObjectDescent,
			BaselineShift: sp.Style.BaselineShift,
		}
		if k := len(runs) - 1; k >= 0 && sameTextRun(runs[k], run) {
			runs[k].End = end
		} else {
			runs = append(runs, run)
		}
	}
	if shape.Justify {
		sys.UseJustify()
	}
	if shape.Pretty {
		sys.UsePretty()
	}
	if shape.BreakAll {
		sys.UseBreakAll()
	}
	p := text.Params{
		Text:         b.String(),
		Style:        base,
		Width:        shape.Width,
		KeepSpaces:   true,
		RTL:          shape.RTL,
		Justify:      shape.Justify,
		Indent:       shape.Indent,
		NoBreakWords: shape.NoBreakWords,
		Balance:      shape.Balance,
		Pretty:       shape.Pretty,
		BreakAll:     shape.BreakAll,
	}
	if len(runs) > 1 || len(runs) == 1 && !sameTextRun(runs[0], text.Span{End: runs[0].End}) {
		p.Spans = text.EncodeSpans(runs)
	}
	switch {
	case shape.Align == AlignCenter:
		p.Align = text.Center
	case shape.Align == AlignEnd && shape.RTL:
		p.Align = text.Left
	case shape.Align == AlignEnd:
		p.Align = text.End
	case shape.RTL:
		p.Align = text.Right
	}
	return sys.Layout(p)
}

func sameTextRun(a, b text.Span) bool {
	a.End, b.End = 0, 0
	return a == b
}

// ShapeText lays out plain text s using st, wrapping at width DIPs (0 = no wrap).
func (p *Painter) ShapeText(s string, st TextStyle, width float32) *TextLayout {
	return shapeText(p.rt.text, s, st, width)
}

// ShapeRichText lays out rich styled spans using base style and paragraph shape.
func (p *Painter) ShapeRichText(spans []Span, base TextStyle, shape TextShape) *TextLayout {
	return &TextLayout{l: shapeRich(p.rt.text, spans, base.toText(), shape)}
}

// Text paints a shaped layout at (x, y) DIPs in color c.
func (p *Painter) Text(l *TextLayout, x, y float32, c Color) {
	if l == nil || l.l == nil {
		return
	}
	p.paintGlyphs(l.l, x, y, c, nil)
}

// TextColored paints a shaped layout at (x, y) DIPs, letting colorAt override
// individual rune cluster colors.
func (p *Painter) TextColored(l *TextLayout, x, y float32, c Color, colorAt func(cluster int) (Color, bool)) {
	if l == nil || l.l == nil {
		return
	}
	p.paintGlyphs(l.l, x, y, c, colorAt)
}

// TextSpans paints a shaped rich layout using each span's Color, Underline, and Strikethrough.
func (p *Painter) TextSpans(l *TextLayout, spans []Span, x, y float32, fallback Color) {
	if l == nil || l.l == nil {
		return
	}
	type spanRange struct {
		start, end int
		sp         Span
	}
	ranges := make([]spanRange, 0, len(spans))
	at := 0
	for _, sp := range spans {
		n := utf8.RuneCountInString(sp.Text)
		ranges = append(ranges, spanRange{start: at, end: at + n, sp: sp})
		at += n
	}
	p.paintGlyphs(l.l, x, y, fallback, func(cluster int) (Color, bool) {
		for i := range ranges {
			if cluster >= ranges[i].start && cluster < ranges[i].end {
				if ranges[i].sp.Style.Color.IsSet() {
					return ranges[i].sp.Style.Color, true
				}
				return Color{}, false
			}
		}
		return Color{}, false
	})
	for i := range ranges {
		sp := ranges[i].sp
		if !sp.Style.Underline && !sp.Style.Strikethrough {
			continue
		}
		c := fallback
		if sp.Style.Color.IsSet() {
			c = sp.Style.Color
		}
		p.Decorate(l, x, y, ranges[i].start, ranges[i].end, c, sp.Style.Underline, sp.Style.Strikethrough)
	}
}

// Decorate draws underline and/or strikethrough strokes over rune range [from, to).
func (p *Painter) Decorate(l *TextLayout, x, y float32, from, to int, c Color, under, strike bool) {
	if l == nil || l.l == nil || (!under && !strike) || c.A == 0 {
		return
	}
	sys := p.rt.text
	col := sceneColor(c.Alpha(p.opacity))
	wide := p.wide(c.Alpha(p.opacity), Color{}, Color{})
	drawDeco := func(d text.Decoration) {
		for li := range l.l.Lines {
			line := &l.l.Lines[li]
			// Find glyph index range matching rune range [from, to).
			gi0, gi1 := -1, -1
			for gi, g := range line.Glyphs {
				if g.Cluster >= from && g.Cluster < to {
					if gi0 < 0 {
						gi0 = gi
					}
					gi1 = gi + 1
				}
			}
			if gi0 < 0 {
				continue
			}
			for _, st := range sys.Decorate(l.l, li, gi0, gi1, x, y, p.scale, d, text.LineStyle{}) {
				p.add(scene.Op{
					Kind:  scene.OpFill,
					Rect:  scene.Rect{X: st.X0, Y: st.Top, W: st.X1 - st.X0, H: st.Bottom - st.Top},
					Color: col,
					Wide:  wide,
				})
			}
		}
	}
	if under {
		drawDeco(text.Underline)
	}
	if strike {
		drawDeco(text.Strikethrough)
	}
}

// TextShadow paints a blurred drop shadow under the glyphs of l at (x, y).
func (p *Painter) TextShadow(l *TextLayout, x, y, dx, dy, blur float32, textColor, shadowColor Color) {
	if l == nil || l.l == nil || shadowColor.A == 0 {
		return
	}
	sys := p.rt.text
	gs := p.glyphSpace(l.l, x, y)
	s := gs.scale
	start := int32(len(p.s.Glyphs))
	shade := text.ShadeOf(textColor.R, textColor.G, textColor.B)
	lcd := p.lcd()
	sc := sceneColor(shadowColor.Alpha(p.opacity))
	reach := blur * 1.5
	for li := range l.l.Lines {
		line := &l.l.Lines[li]
		for _, g := range line.Glyphs {
			if g.Object {
				continue
			}
			gx, gy := x+g.X+dx, y+line.Y+dy
			if gy-reach > p.clip.Y+p.clip.H || gy+line.Height+reach < p.clip.Y {
				continue
			}
			pen := gx*s + gs.dx
			gi := sys.ShadowGlyph(g.Font, g.ID, s, pen, shade, lcd, gs.hint(), blur/2*s)
			if !gi.OK {
				continue
			}
			p.s.Glyphs = append(p.s.Glyphs, scene.Glyph{
				X: float32(math.Floor(float64(pen))) + gi.Left, Y: sys.Baseline((y+g.Y+dy)*s+gs.dy) + gi.Top,
				W: float32(gi.W), H: float32(gi.H),
				U: gi.X, V: gi.Y, UW: gi.W, VH: gi.H, Color: sc,
			})
		}
	}
	if end := int32(len(p.s.Glyphs)); end > start {
		gs.op(p, start, end)
	}
}

// TextStroke paints an outline of width DIPs around the glyphs of l at (x, y).
func (p *Painter) TextStroke(l *TextLayout, x, y, width float32, textColor, strokeColor Color) {
	if l == nil || l.l == nil || width <= 0 || strokeColor.A == 0 {
		return
	}
	sys := p.rt.text
	gs := p.glyphSpace(l.l, x, y)
	s := gs.scale
	start := int32(len(p.s.Glyphs))
	shade := text.ShadeOf(textColor.R, textColor.G, textColor.B)
	lcd := p.lcd()
	sc := sceneColor(strokeColor.Alpha(p.opacity))
	for li := range l.l.Lines {
		line := &l.l.Lines[li]
		if y+line.Y > p.clip.Y+p.clip.H || y+line.Y+line.Height < p.clip.Y {
			continue
		}
		baseline := sys.Baseline((y+line.Baseline)*s + gs.dy)
		for _, g := range line.Glyphs {
			if g.Object {
				continue
			}
			pen := (x+g.X)*s + gs.dx
			gi := sys.StrokeGlyph(g.Font, g.ID, s, pen, shade, lcd, gs.hint(), width*s)
			if !gi.OK {
				continue
			}
			gb := baseline
			if g.Y != line.Baseline {
				gb = sys.Baseline((y+g.Y)*s + gs.dy)
			}
			p.s.Glyphs = append(p.s.Glyphs, scene.Glyph{
				X: float32(math.Floor(float64(pen))) + gi.Left, Y: gb + gi.Top,
				W: float32(gi.W), H: float32(gi.H),
				U: gi.X, V: gi.Y, UW: gi.W, VH: gi.H, Color: sc,
			})
		}
	}
	if end := int32(len(p.s.Glyphs)); end > start {
		gs.op(p, start, end)
	}
}

type glyphSpace struct {
	scale, q float32
	dx, dy   float32
	screen   bool
	unhinted bool
}

func (p *Painter) glyphSpace(l *text.Layout, x, y float32) glyphSpace {
	gs := glyphSpace{scale: p.scale, q: 1}
	m := p.xf
	if !m.Set || l == nil {
		return gs
	}
	cx, cy := (x+l.Width/2)*p.scale, (y+l.Height/2)*p.scale
	k := transformScale(m, cx, cy)
	if math.Abs(math.Log2(float64(k))) < 0.05/8 {
		return gs
	}
	k = max(k, 1.0/8)
	most := float32(8)
	if px := l.Params.Style.FontSize() * p.scale; px > 0 {
		most = min(most, max(512/px, 1))
	}
	q := min(k, most)
	if math.Abs(math.Log2(float64(q))) < 0.05/8 {
		return gs
	}
	// Quantize scaled rasterization to 1/8-octave ceiling steps (powers of 2^(1/8) ≈ 1.09)
	// so continuously animated text scales reuse cached atlas glyphs instead of
	// re-rasterizing every frame, while never undersampling the glyph bitmap.
	// Keep unhinted=true whenever k was non-unit so snapping q to 1.0 does not
	// switch scaled text from unhinted outlines to pixel-grid hinting.
	gs.unhinted = true
	step := math.Ceil(math.Log2(float64(q))*8) / 8
	q = min(float32(math.Exp2(step)), most)
	gs.scale, gs.q = p.scale*q, q
	if m.A == q && m.D == q && m.B == 0 && m.C == 0 && !m.Perspective() {
		gs.screen = true
		gs.dx, gs.dy = m.X, m.Y
	}
	return gs
}

func (gs glyphSpace) hint() bool { return !gs.unhinted && gs.q == 1 }

func (gs glyphSpace) op(p *Painter, start, end int32) {
	op := scene.Op{Kind: scene.OpGlyphs, Start: start, End: end, Transform: p.xf}
	switch {
	case gs.screen:
		op.Transform = scene.Affine{}
	case gs.q != 1:
		op.Transform = p.xf.Mul(scene.Scaling(1/gs.q, 1/gs.q))
	}
	p.s.Ops = append(p.s.Ops, op)
}

func transformScale(m scene.Affine, x, y float32) float32 {
	if !m.Set {
		return 1
	}
	a, b, c, d := float64(m.A), float64(m.B), float64(m.C), float64(m.D)
	if m.Perspective() {
		w := float64(m.W(x, y))
		if w <= 1e-6 {
			return 1
		}
		px := (a*float64(x) + c*float64(y) + float64(m.X)) / w
		py := (b*float64(x) + d*float64(y) + float64(m.Y)) / w
		g, h := float64(m.G), float64(m.H)
		a, b, c, d = (a-px*g)/w, (b-py*g)/w, (c-px*h)/w, (d-py*h)/w
	}
	sq := a*a + b*b + c*c + d*d
	det := a*d - b*c
	k := math.Sqrt((sq + math.Sqrt(max(sq*sq-4*det*det, 0))) / 2)
	if math.IsNaN(k) || math.IsInf(k, 0) || k <= 0 {
		return 1
	}
	return float32(k)
}

func (p *Painter) paintGlyphs(l *text.Layout, x, y float32, c Color, colorAt func(cluster int) (Color, bool)) {
	if c.A == 0 && colorAt == nil {
		return
	}
	sys := p.rt.text
	gs := p.glyphSpace(l, x, y)
	s := gs.scale
	shade := text.ShadeOf(c.R, c.G, c.B)
	start := int32(len(p.s.Glyphs))
	gc := sceneColor(c.Alpha(p.opacity))
	gw := p.wide(c.Alpha(p.opacity), Color{}, Color{})
	base, baseShade, baseWide := gc, shade, gw
	lcd := p.lcd()
	hint := gs.hint()
	if colorAt == nil {
		p.s.Glyphs, _ = sys.AppendGlyphs(p.s.Glyphs, l, x, y, s, gs.dx, gs.dy, p.clip.Y, p.clip.Y+p.clip.H, shade, lcd, hint, gc, gw)
		if end := int32(len(p.s.Glyphs)); end > start {
			gs.op(p, start, end)
		}
		return
	}
	for li := range l.Lines {
		line := &l.Lines[li]
		if y+line.Y > p.clip.Y+p.clip.H || y+line.Y+line.Height < p.clip.Y {
			continue
		}
		baseline := sys.Baseline((y+line.Baseline)*s + gs.dy)
		for _, g := range line.Glyphs {
			if g.Object {
				continue
			}
			pen := (x+g.X)*s + gs.dx
			gc, shade, gw = base, baseShade, baseWide
			if sc, ok := colorAt(g.Cluster); ok {
				gc = sceneColor(sc.Alpha(p.opacity))
				shade = text.ShadeOf(sc.R, sc.G, sc.B)
				gw = p.wide(sc.Alpha(p.opacity), Color{}, Color{})
			}
			if gc.A == 0 {
				continue
			}
			gi := sys.Glyph(g.Font, g.ID, s, pen, shade, lcd, hint)
			if !gi.OK {
				continue
			}
			gb := baseline
			if g.Y != line.Baseline {
				gb = sys.Baseline((y+g.Y)*s + gs.dy)
			}
			p.s.Glyphs = append(p.s.Glyphs, scene.Glyph{
				X: float32(math.Floor(float64(pen))) + gi.Left, Y: gb + gi.Top,
				W: float32(gi.W), H: float32(gi.H),
				U: gi.X, V: gi.Y, UW: gi.W, VH: gi.H,
				Color: gc, Wide: gw, Colored: gi.Colored, Subpixel: gi.Subpixel, Thin: gi.Thin,
			})
		}
	}
	if end := int32(len(p.s.Glyphs)); end > start {
		gs.op(p, start, end)
	}
}

var (
	rasterSpanMu  sync.Mutex
	rasterSpanSys *text.System
)

// RasterizeSpan renders a single white-on-black text span headlessly on the
// CPU into a cw×ch RGBA image (safe to call from any goroutine concurrently).
// Returns the rasterized image and the shaped text width in DIPs.
func RasterizeSpan(span Span, cw, ch, pad int, maxW float32) (*image.RGBA, float32) {
	if cw <= 0 || ch <= 0 || cw > 2048 || ch > 2048 {
		return nil, 0
	}
	rasterSpanMu.Lock()
	defer rasterSpanMu.Unlock()
	if rasterSpanSys == nil {
		rasterSpanSys = text.New()
	}
	ts := text.Style{Size: 14}
	l := shapeRich(rasterSpanSys, []Span{span}, ts, TextShape{Width: maxW})
	white := scene.Color{R: 255, G: 255, B: 255, A: 255}
	var glyphs []scene.Glyph
	for range 4 {
		glyphs, _ = rasterSpanSys.AppendGlyphs(glyphs[:0], l, float32(pad), float32(pad), 1, 0, 0, 0, float32(ch), text.ShadeOf(255, 255, 255), false, true, white, 0)
		if !rasterSpanSys.Full() {
			break
		}
		rasterSpanSys.MakeRoom()
	}
	sc := scene.Scene{
		Width:      cw,
		Height:     ch,
		Scale:      1,
		Clear:      scene.Color{A: 255},
		Glyphs:     glyphs,
		Text:       rasterSpanSys.TextParams(),
		MaskAtlas:  rasterSpanSys.MaskAtlas,
		ColorAtlas: rasterSpanSys.ColorAtlas,
	}
	if len(glyphs) > 0 {
		sc.Ops = []scene.Op{{Kind: scene.OpGlyphs, Start: 0, End: int32(len(glyphs))}}
	}
	var img raster.Image
	img.Resize(cw, ch)
	raster.Render(&img, &sc)
	rasterSpanSys.EndFrame()
	return &image.RGBA{Pix: img.RGBA(), Stride: 4 * img.W, Rect: image.Rect(0, 0, img.W, img.H)}, l.Width
}
