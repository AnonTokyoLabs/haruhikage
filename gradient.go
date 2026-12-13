package haruhikage

import (
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// GradientStop is a color along a gradient at position At in [0, 1].
type GradientStop struct {
	Color Color
	At    float32
}

// Gradient is a paint fill: LinearGradient, RadialGradient, ConicGradient, or Stripes.
type Gradient interface {
	paintOp(p *Painter, op *scene.Op) (c, c2 Color)
}

// LinearGradient blends colors along a line at Angle degrees clockwise from upwards.
type LinearGradient struct {
	From, To   Color
	Angle      float32
	Start, End float32
	Oklab      bool
	Stops      []GradientStop
}

// RadialGradient blends colors outward from Center (fractional, default 0.5, 0.5).
type RadialGradient struct {
	Stops  []GradientStop
	Center Point
	Radius float32
	Oklab  bool
}

// ConicGradient blends colors around Center clockwise from Angle degrees.
type ConicGradient struct {
	Stops  []GradientStop
	Center Point
	Angle  float32
	Oklab  bool
}

// Stripes draws repeating stripes over a background color.
type Stripes struct {
	Color             Color
	Background        Color
	Width, Gap, Angle float32
}

func (g LinearGradient) paintOp(p *Painter, op *scene.Op) (Color, Color) {
	p.linear(op, g)
	if len(g.Stops) > 0 {
		return Color{}, Color{}
	}
	return g.From, g.To
}

func (g RadialGradient) paintOp(p *Painter, op *scene.Op) (Color, Color) {
	p.radial(op, g)
	return Color{}, Color{}
}

func (g ConicGradient) paintOp(p *Painter, op *scene.Op) (Color, Color) {
	p.conic(op, g)
	return Color{}, Color{}
}

func (g Stripes) paintOp(p *Painter, op *scene.Op) (Color, Color) {
	a := float64(g.Angle) * math.Pi / 180
	w := max(g.Width*p.scale, 0.5)
	op.Paint = scene.PaintStripes
	op.Color = sceneColor(g.Color)
	op.Color2 = sceneColor(g.Background)
	op.Gradient = [4]float32{float32(math.Cos(a)), float32(math.Sin(a)), w, w + max(g.Gap*p.scale, 0)}
	return g.Color, g.Background
}

// FillGradient paints r with a linear gradient, corners rounded by radius.
func (p *Painter) FillGradient(r Rect, g LinearGradient, radius float32) {
	p.fillGradient(r, g, p.radii(radius))
}

// FillRadialGradient paints r with a radial gradient, corners rounded by radius.
func (p *Painter) FillRadialGradient(r Rect, g RadialGradient, radius float32) {
	p.fillGradient(r, g, p.radii(radius))
}

// FillConicGradient paints r with a conic gradient, corners rounded by radius.
func (p *Painter) FillConicGradient(r Rect, g ConicGradient, radius float32) {
	p.fillGradient(r, g, p.radii(radius))
}

// FillStripes paints r with repeating stripes, corners rounded by radius.
func (p *Painter) FillStripes(r Rect, g Stripes, radius float32) {
	p.fillGradient(r, g, p.radii(radius))
}

// FillGradientRadii paints r with gradient g, individual corner radii, optional
// background (for Stripes), and optional per-side borders in a single op.
func (p *Painter) FillGradientRadii(r Rect, radii [4]float32, bg Color, g Gradient, borders [4]float32, bc Color, dashed bool) {
	op := scene.Op{Kind: scene.OpFill, Rect: p.snap(r), Radii: p.pixelRadii(radii), Continuous: continuousCorners, Color: sceneColor(bg)}
	var wc Color
	var bw [4]float32
	for i, w := range borders {
		if w > 0 {
			bw[i] = p.borderWidth(w)
		}
	}
	if scene.HasBorder(bw) && bc.A > 0 {
		op.Border, op.BorderColor, op.Dashed = bw, sceneColor(bc), dashed
		wc = bc
	}
	c, c2 := g.paintOp(p, &op)
	if _, ok := g.(Stripes); ok {
		c2 = bg
	}
	op.Wide = p.wide(c, c2, wc)
	p.add(op)
}

func (p *Painter) fillGradient(r Rect, g Gradient, radii [4]float32) {
	op := scene.Op{Kind: scene.OpFill, Rect: p.snap(r), Radii: radii, Continuous: continuousCorners}
	c, c2 := g.paintOp(p, &op)
	op.Wide = p.wide(c, c2, Color{})
	p.add(op)
}

// FillPathGradient fills a path with a linear gradient across its bounds.
func (p *Painter) FillPathGradient(path *Path, g LinearGradient) {
	p.fillPathWith(path, 0, g)
}

// StrokePathGradient strokes a path with a linear gradient across its bounds.
func (p *Painter) StrokePathGradient(path *Path, width float32, g LinearGradient) {
	p.fillPathWith(path, width, g)
}

// FillPathConicGradient fills a path with a conic gradient.
func (p *Painter) FillPathConicGradient(path *Path, g ConicGradient) {
	p.fillPathWith(path, 0, g)
}

// StrokePathConicGradient strokes a path with a conic gradient.
func (p *Painter) StrokePathConicGradient(path *Path, width float32, g ConicGradient) {
	p.fillPathWith(path, width, g)
}

// FillPathRadialGradient fills a path with a radial gradient.
func (p *Painter) FillPathRadialGradient(path *Path, g RadialGradient) {
	p.fillPathWith(path, 0, g)
}

// StrokePathRadialGradient strokes a path with a radial gradient.
func (p *Painter) StrokePathRadialGradient(path *Path, width float32, g RadialGradient) {
	p.fillPathWith(path, width, g)
}

func (p *Painter) fillPathWith(path *Path, width float32, g Gradient) {
	f := &p.pathState().flat
	path.flatten(f, p.scale)
	p.pathPaint = g
	c := White
	if width > 0 {
		c = c.Alpha(f.capFade(width * p.scale))
	}
	p.drawPath(f, width*p.scale, c)
	p.pathPaint = nil
}

func (p *Painter) linear(op *scene.Op, g LinearGradient) {
	a := float64(g.Angle) * math.Pi / 180
	dx, dy := float32(math.Sin(a)), float32(-math.Cos(a))
	half := (abs32(op.Rect.W*dx) + abs32(op.Rect.H*dy)) / 2
	cx, cy := op.Rect.X+op.Rect.W/2, op.Rect.Y+op.Rect.H/2
	x0, y0, x1, y1 := cx-dx*half, cy-dy*half, cx+dx*half, cy+dy*half
	if len(g.Stops) > 0 {
		op.Paint = scene.PaintLinearStops
		if g.Oklab {
			op.Paint = scene.PaintLinearStopsOklab
		}
		if half < 0.25 {
			x1, y1 = x0+dx*0.5, y0+dy*0.5
		}
		op.Gradient, op.Stops = [4]float32{x0, y0, x1, y1}, p.stops(g.Stops)
		return
	}
	start, end := g.Start, g.End
	if start == 0 && end == 0 {
		end = 1
	}
	op.Paint = scene.PaintLinear
	if g.Oklab {
		op.Paint = scene.PaintOklab
	}
	op.Color, op.Color2 = sceneColor(g.From), sceneColor(g.To)
	sx, sy := x0+(x1-x0)*start, y0+(y1-y0)*start
	ex, ey := x0+(x1-x0)*end, y0+(y1-y0)*end
	if end-start < 0.5/max(2*half, 1) {
		ex, ey = sx+dx*0.5, sy+dy*0.5
	}
	op.Gradient = [4]float32{sx, sy, ex, ey}
}

func (p *Painter) conic(op *scene.Op, g ConicGradient) {
	c := g.Center
	if c == (Point{}) {
		c = Point{0.5, 0.5}
	}
	op.Paint = scene.PaintConic
	if g.Oklab {
		op.Paint = scene.PaintConicOklab
	}
	op.Gradient = [4]float32{op.Rect.X + op.Rect.W*c.X, op.Rect.Y + op.Rect.H*c.Y, g.Angle * math.Pi / 180, 0}
	op.Stops = p.stops(g.Stops)
}

func (p *Painter) radial(op *scene.Op, g RadialGradient) {
	c := g.Center
	if c == (Point{}) {
		c = Point{0.5, 0.5}
	}
	r := op.Rect
	cx, cy := r.X+r.W*c.X, r.Y+r.H*c.Y
	radius := g.Radius * p.scale
	if radius <= 0 {
		dx, dy := max(abs32(cx-r.X), abs32(r.X+r.W-cx)), max(abs32(cy-r.Y), abs32(r.Y+r.H-cy))
		radius = float32(math.Sqrt(float64(dx*dx + dy*dy)))
	}
	op.Paint = scene.PaintRadial
	if g.Oklab {
		op.Paint = scene.PaintRadialOklab
	}
	op.Gradient = [4]float32{cx, cy, max(radius, 0.5), 0}
	op.Stops = p.stops(g.Stops)
}

func (p *Painter) stops(stops []GradientStop) [2]int32 {
	a := int32(len(p.s.Stops))
	last := float32(math.Inf(-1))
	for i, st := range stops {
		if i == scene.MaxStops {
			break
		}
		at := max(st.At, last)
		last = at
		p.s.Stops = append(p.s.Stops, scene.Stop{Color: sceneColor(st.Color), At: at})
	}
	return [2]int32{a, int32(len(p.s.Stops))}
}
