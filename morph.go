package haruhikage

import (
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/text"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// TextShadowSpec describes a text drop shadow for MorphText.
type TextShadowSpec struct {
	X, Y, Blur float32
	Color      Color
}

// TextStrokeSpec describes a text glyph stroke for MorphText.
type TextStrokeSpec struct {
	Width float32
	Color Color
}

const maxMorphPairs = 1 << 16

type morphGlyph struct {
	runes          []rune
	font           *text.Font
	id             uint32
	fontSize, size float32
	x, y           float32
	color          Color
	alpha          float32
}

type morphCluster struct {
	at, n int
	x, y  float32
	size  float32
}

// TextMorph holds captured glyph positions from a previous text state so
// Painter.MorphText can smoothly animate matching characters from their old
// positions/sizes/colors to their new layout.
type TextMorph struct {
	from  []morphGlyph
	cur   *text.Layout
	curC  []morphCluster
	curAt []int32
	pairs []int32
	taken []bool
	lcs   []int32
	Oklab bool
}

// Capture snapshots the glyphs of l laid out at box-local (ox, oy) in color c.
func (m *TextMorph) Capture(l *TextLayout, ox, oy float32, c Color) {
	m.from = m.from[:0]
	m.cur = nil
	if l == nil || l.l == nil {
		return
	}
	seen := -1
	for li := range l.l.Lines {
		line := &l.l.Lines[li]
		for _, g := range line.Glyphs {
			if g.Object {
				continue
			}
			mg := morphGlyph{
				font: g.Font, id: g.ID, fontSize: g.Size, size: g.Size,
				x: ox + g.X, y: oy + g.Y, color: c, alpha: 1,
			}
			if g.Runes > 0 && g.Cluster != seen && g.Cluster >= 0 && g.Cluster < len(l.l.Runes) {
				mg.runes, seen = l.l.Runes[g.Cluster:min(g.Cluster+g.Runes, len(l.l.Runes))], g.Cluster
			}
			m.from = append(m.from, mg)
		}
	}
}

// CaptureInProgress snapshots the intermediate glyph positions of an ongoing morph
// at progress k in [0, 1] for re-targeting mid-flight.
func (m *TextMorph) CaptureInProgress(ox, oy, k float32, c Color) {
	if m.cur == nil {
		return
	}
	var out []morphGlyph
	m.each(ox, oy, k, c, func(g text.Glyph, runes []rune, _, _, gx, gy, size float32, col Color, _ text.Shade, alpha float32) {
		if alpha > 0.001 {
			out = append(out, morphGlyph{
				runes: runes, font: g.Font, id: g.ID,
				fontSize: g.Size, size: g.Size * size,
				x: gx, y: gy, color: col, alpha: alpha,
			})
		}
	})
	slices.SortStableFunc(out, func(a, b morphGlyph) int {
		if d := a.y - b.y; abs32(d) > min(a.size, b.size)/2 {
			if d < 0 {
				return -1
			}
			return 1
		}
		if a.x < b.x {
			return -1
		}
		if a.x > b.x {
			return 1
		}
		return 0
	})
	m.from = out
	m.cur = nil
}

// Shift offsets all captured starting glyph positions by (dx, dy) DIPs
// (used when the text box moves between old and new layouts).
func (m *TextMorph) Shift(dx, dy float32) {
	if dx == 0 && dy == 0 {
		return
	}
	for i := range m.from {
		m.from[i].x += dx
		m.from[i].y += dy
	}
}

// Pair computes the cluster pairing between the captured glyphs and cur.
// MorphText calls this automatically, and callers advancing morph state
// without painting (e.g. headless preroll) can call it so CaptureInProgress
// has valid mid-flight glyph positions if re-targeted before painting.
func (m *TextMorph) Pair(cur *TextLayout) {
	if cur == nil || cur.l == nil {
		return
	}
	if m.cur != cur.l {
		m.pair(cur.l)
	}
}

// Reset clears captured morph glyphs.
func (m *TextMorph) Reset() {
	clear(m.from)
	m.from = m.from[:0]
	m.cur = nil
}

func (m *TextMorph) pair(cur *text.Layout) {
	m.cur = cur
	m.curAt = slices.Grow(m.curAt[:0], len(cur.Runes))[:len(cur.Runes)]
	for i := range m.curAt {
		m.curAt[i] = -1
	}
	m.curC = m.curC[:0]
	for li := range cur.Lines {
		line := &cur.Lines[li]
		for _, g := range line.Glyphs {
			if g.Object || g.Runes == 0 || g.Cluster < 0 || g.Cluster >= len(m.curAt) || m.curAt[g.Cluster] >= 0 {
				continue
			}
			m.curAt[g.Cluster] = int32(len(m.curC))
			m.curC = append(m.curC, morphCluster{
				at: g.Cluster, n: min(g.Runes, len(cur.Runes)-g.Cluster),
				x: g.X, y: g.Y, size: g.Size,
			})
		}
	}
	n, mc := len(m.from), len(m.curC)
	m.pairs = slices.Grow(m.pairs[:0], mc)[:mc]
	for j := range m.pairs {
		m.pairs[j] = -1
	}
	m.taken = slices.Grow(m.taken[:0], n)[:n]
	clear(m.taken)
	same := func(i, j int) bool {
		a, b := m.from[i].runes, m.curC[j]
		return a != nil && slices.Equal(a, cur.Runes[b.at:b.at+b.n])
	}
	if n*mc > maxMorphPairs*16 {
		return
	}
	if n*mc <= maxMorphPairs {
		w := mc + 1
		m.lcs = slices.Grow(m.lcs[:0], (n+1)*w)[:(n+1)*w]
		clear(m.lcs)
		for i := n - 1; i >= 0; i-- {
			for j := mc - 1; j >= 0; j-- {
				if same(i, j) {
					m.lcs[i*w+j] = m.lcs[(i+1)*w+j+1] + 1
				} else {
					m.lcs[i*w+j] = max(m.lcs[(i+1)*w+j], m.lcs[i*w+j+1])
				}
			}
		}
		for i, j := 0, 0; i < n && j < mc; {
			switch {
			case same(i, j):
				m.pairs[j], m.taken[i] = int32(i), true
				i++
				j++
			case m.lcs[(i+1)*w+j] >= m.lcs[i*w+j+1]:
				i++
			default:
				j++
			}
		}
	}
	for j := range mc {
		if m.pairs[j] >= 0 {
			continue
		}
		best, dist := -1, 0
		for i := range n {
			if m.taken[i] || !same(i, j) {
				continue
			}
			d := i*mc - j*n
			if d < 0 {
				d = -d
			}
			if best < 0 || d < dist {
				best, dist = i, d
			}
		}
		if best >= 0 {
			m.pairs[j], m.taken[best] = int32(best), true
		}
	}
}

type morphShowFn func(g text.Glyph, runes []rune, rx, ry, gx, gy, size float32, c Color, shade text.Shade, alpha float32)

func (m *TextMorph) each(ox, oy, k float32, col Color, show morphShowFn) {
	if fade := 1 - k; fade > 0 {
		for i, a := range m.from {
			if !m.taken[i] {
				g := text.Glyph{Font: a.font, ID: a.id, Size: a.fontSize}
				show(g, a.runes, a.x, a.y, a.x, a.y, a.size/a.fontSize, a.color, text.ShadeOf(a.color.R, a.color.G, a.color.B), a.alpha*fade)
			}
		}
	}
	cur := m.cur
	shade := text.ShadeOf(col.R, col.G, col.B)
	for li := range cur.Lines {
		line := &cur.Lines[li]
		for _, g := range line.Glyphs {
			if g.Object {
				continue
			}
			gx, gy := ox+g.X, oy+g.Y
			ci := int32(-1)
			if g.Runes > 0 && g.Cluster >= 0 && g.Cluster < len(m.curAt) {
				ci = m.curAt[g.Cluster]
			}
			var runes []rune
			if ci >= 0 && g.Cluster == m.curC[ci].at && g.X == m.curC[ci].x {
				b := m.curC[ci]
				runes = cur.Runes[b.at : b.at+b.n]
			}
			if ci < 0 || m.pairs[ci] < 0 {
				show(g, runes, gx, gy, gx, gy, 1, col, shade, k)
				continue
			}
			a, b := m.from[m.pairs[ci]], m.curC[ci]
			dx, dy := a.x-(ox+b.x), a.y-(oy+b.y)
			size := float32(1)
			if b.size > 0 {
				size = a.size/b.size + (1-a.size/b.size)*k
			}
			sh := shade
			if k < 0.5 {
				sh = text.ShadeOf(a.color.R, a.color.G, a.color.B)
			}
			mixed := a.color.Mix(col, k)
			if m.Oklab {
				mixed = a.color.MixOklab(col, k)
			}
			show(g, runes, gx, gy, gx+dx*(1-k), gy+dy*(1-k), size, mixed, sh, a.alpha+(1-a.alpha)*k)
		}
	}
}

// MorphText paints a glyph-morphing transition from m's captured glyphs to l at
// box corner (bx, by) with inner text offset (le, te) and progress k in [0, 1].
func (p *Painter) MorphText(m *TextMorph, l *TextLayout, bx, by, le, te, k float32, c Color, shadow *TextShadowSpec, stroke *TextStrokeSpec) {
	if m == nil || l == nil || l.l == nil {
		return
	}
	if m.cur != l.l {
		m.pair(l.l)
	}
	k = min(max(k, 0), 1)
	sys := p.rt.text
	s := p.scale
	lcd := p.lcd()

	type effectFn func(sys *text.System, f *text.Font, id uint32, scale, pen float32, shade text.Shade, subpixel, hint bool, size float32) text.GlyphImage
	var effect effectFn
	var effectColor Color
	var effectSize, offX, offY float32

	show := func(g text.Glyph, _ []rune, rx, ry, gx, gy, size float32, col Color, shade text.Shade, alpha float32) {
		if alpha <= 0.001 || size <= 0 {
			return
		}
		pen, base := (bx+rx)*s, (by+ry)*s
		origin, baseline := sys.Origin(g.Font, s, pen, lcd), sys.Baseline(base)
		q, at, o := float32(1), pen, origin
		if size != 1 {
			q = float32(math.Exp2(math.Round(4*math.Log2(float64(size))) / 4))
		}
		if q != 1 {
			at = float32(math.Floor(float64(pen)))
			o = at
		}
		var gi text.GlyphImage
		if effect != nil {
			gi, col = effect(sys, g.Font, g.ID, s*q, at, shade, false, q == 1, effectSize*s*q), effectColor
		} else {
			gi = sys.Glyph(g.Font, g.ID, s*q, at, shade, lcd && q == 1, q == 1)
		}
		if !gi.OK {
			return
		}
		col = col.Alpha(p.opacity * alpha)
		sg := scene.Glyph{
			X: float32(math.Floor(float64(at))) + gi.Left, Y: baseline + gi.Top,
			W: float32(gi.W), H: float32(gi.H),
			U: gi.X, V: gi.Y, UW: gi.W, VH: gi.H,
			Color: sceneColor(col), Wide: p.wide(col, Color{}, Color{}),
			Colored: gi.Colored, Subpixel: gi.Subpixel, Thin: gi.Thin,
		}
		ox, oy := (bx+gx+offX)*s+origin-pen, (by+gy+offY)*s+baseline-base
		if q != 1 || size != 1 || abs32(ox-o) > 1e-3 || abs32(oy-baseline) > 1e-3 {
			p.s.SetGlyphTransform(&sg, scene.Translation(ox, oy).Mul(scene.Scaling(size/q, size/q)).Mul(scene.Translation(-o, -baseline)))
		}
		p.s.Glyphs = append(p.s.Glyphs, sg)
	}
	draw := func() {
		start := int32(len(p.s.Glyphs))
		m.each(le, te, k, c, show)
		if end := int32(len(p.s.Glyphs)); end > start {
			p.s.Ops = append(p.s.Ops, scene.Op{Kind: scene.OpGlyphs, Start: start, End: end, Transform: p.xf})
		}
	}
	if shadow != nil && shadow.Color.A > 0 {
		effect, effectColor, effectSize, offX, offY = (*text.System).ShadowGlyph, shadow.Color, shadow.Blur/2, shadow.X, shadow.Y
		draw()
	}
	if stroke != nil && stroke.Width > 0 && stroke.Color.A > 0 {
		effect, effectColor, effectSize, offX, offY = (*text.System).StrokeGlyph, stroke.Color, stroke.Width, 0, 0
		draw()
	}
	effect, offX, offY = nil, 0, 0
	draw()
}

// RollText paints a numeric rolling text transition (SwiftUI numericText style)
// from old to cur at (x, y) clipped to box with progress v in [0, 1].
func (p *Painter) RollText(old, cur *TextLayout, oldText, newText string, x, y, v float32, box geom.Rect, c Color) {
	if old == nil || cur == nil || old.l == nil || cur.l == nil {
		p.Text(cur, x, y, c)
		return
	}
	ra, rb := []rune(oldText), []rune(newText)
	ca, cb := make([]bool, len(ra)), make([]bool, len(rb))
	for k := 0; k < max(len(ra), len(rb)); k++ {
		i, j := len(ra)-1-k, len(rb)-1-k
		same := i >= 0 && j >= 0 && ra[i] == rb[j]
		if i >= 0 {
			ca[i] = !same
		}
		if j >= 0 {
			cb[j] = !same
		}
	}
	numOf := func(s string) string {
		return strings.Map(func(r rune) rune {
			if r >= '0' && r <= '9' || r == '.' || r == '-' {
				return r
			}
			return -1
		}, s)
	}
	a, errA := strconv.ParseFloat(numOf(oldText), 64)
	b, errB := strconv.ParseFloat(numOf(newText), 64)
	dir := float32(-1)
	if errA == nil && errB == nil && b < a {
		dir = 1
	}
	h := box.H
	if len(cur.l.Lines) > 0 {
		h = cur.l.Lines[0].Height
	}
	pick := func(changed []bool, roll bool, alpha float32) func(int) (Color, bool) {
		return func(cluster int) (Color, bool) {
			ch := cluster >= 0 && cluster < len(changed) && changed[cluster]
			if ch != roll {
				return Transparent, true
			}
			return c.Alpha(alpha), true
		}
	}
	p.Clip(box, 0, func() {
		p.paintGlyphs(cur.l, x, y, c, pick(cb, false, 1))
		p.paintGlyphs(old.l, x, y+dir*v*h, c, pick(ca, true, 1-v))
		p.paintGlyphs(cur.l, x, y-dir*(1-v)*h, c, pick(cb, true, v))
	})
}
