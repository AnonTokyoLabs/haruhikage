package haruhikage

import (
	"encoding/binary"
	"hash/maphash"
	"log"
	"math"
	"slices"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/svg"
	"github.com/AnonTokyoLabs/haruhikage/internal/vec"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// Path is a 2D vector shape in DIPs for Painter.FillPath, StrokePath, and ClipPath.
type Path struct {
	ops        []uint8 // 0 move, 1 line, 2 quad, 3 cubic, 4 close
	pts        [][2]float32
	trim       [2]float32
	trimmed    bool
	cap        LineCap
	join       LineJoin
	miter      float32
	dash       []float32
	dashOffset float32
	rule       FillRule
}

// PathOp identifies a path segment command emitted by Path.Walk.
type PathOp uint8

const (
	PathMove PathOp = iota
	PathLine
	PathQuad
	PathCubic
	PathClose
)

// Walk invokes fn for each segment recorded in p.
// pts has length 1 for PathMove/PathLine, 2 for PathQuad, 3 for PathCubic, and 0 for PathClose.
func (p *Path) Walk(fn func(op PathOp, pts [][2]float32)) {
	if p == nil || fn == nil {
		return
	}
	k := 0
	for _, raw := range p.ops {
		op := PathOp(raw)
		switch op {
		case PathMove, PathLine:
			fn(op, p.pts[k:k+1])
			k++
		case PathQuad:
			fn(op, p.pts[k:k+2])
			k += 2
		case PathCubic:
			fn(op, p.pts[k:k+3])
			k += 3
		case PathClose:
			fn(op, nil)
		}
	}
}

// FillRule determines how overlapping subpaths are filled or clipped.
type FillRule uint8

const (
	NonZero FillRule = iota
	EvenOdd
)

// LineCap determines how open subpath and dash endpoints are capped.
type LineCap uint8

const (
	RoundCap LineCap = iota
	ButtCap
	SquareCap
)

// LineJoin determines how stroke corners are joined.
type LineJoin uint8

const (
	RoundJoin LineJoin = iota
	MiterJoin
	BevelJoin
)

// Reset clears the path while retaining its backing storage.
func (p *Path) Reset() *Path {
	p.ops = p.ops[:0]
	p.pts = p.pts[:0]
	p.trim, p.trimmed, p.rule = [2]float32{}, false, NonZero
	p.cap, p.join, p.miter, p.dash, p.dashOffset = RoundCap, RoundJoin, 0, p.dash[:0], 0
	return p
}

// MoveTo starts a new subpath at (x, y).
func (p *Path) MoveTo(x, y float32) *Path {
	p.ops = append(p.ops, 0)
	p.pts = append(p.pts, [2]float32{x, y})
	return p
}

// LineTo appends a straight segment to (x, y).
func (p *Path) LineTo(x, y float32) *Path {
	p.ops = append(p.ops, 1)
	p.pts = append(p.pts, [2]float32{x, y})
	return p
}

// QuadTo appends a quadratic Bézier curve to (x, y) via control point (cx, cy).
func (p *Path) QuadTo(cx, cy, x, y float32) *Path {
	p.ops = append(p.ops, 2)
	p.pts = append(p.pts, [2]float32{cx, cy}, [2]float32{x, y})
	return p
}

// CubeTo appends a cubic Bézier curve to (x, y) via (c1x, c1y) and (c2x, c2y).
func (p *Path) CubeTo(c1x, c1y, c2x, c2y, x, y float32) *Path {
	p.ops = append(p.ops, 3)
	p.pts = append(p.pts, [2]float32{c1x, c1y}, [2]float32{c2x, c2y}, [2]float32{x, y})
	return p
}

// Close closes the current subpath.
func (p *Path) Close() *Path {
	p.ops = append(p.ops, 4)
	return p
}

// Circle adds a circle centered at (cx, cy) with radius r.
func (p *Path) Circle(cx, cy, r float32) *Path {
	const k = 0.5522847498
	p.MoveTo(cx+r, cy)
	p.CubeTo(cx+r, cy+r*k, cx+r*k, cy+r, cx, cy+r)
	p.CubeTo(cx-r*k, cy+r, cx-r, cy+r*k, cx-r, cy)
	p.CubeTo(cx-r, cy-r*k, cx-r*k, cy-r, cx, cy-r)
	p.CubeTo(cx+r*k, cy-r, cx+r, cy-r*k, cx+r, cy)
	return p.Close()
}

// Rect adds a closed axis-aligned rectangle subpath.
func (p *Path) Rect(r geom.Rect) *Path {
	return p.MoveTo(r.X, r.Y).LineTo(r.X+r.W, r.Y).LineTo(r.X+r.W, r.Y+r.H).LineTo(r.X, r.Y+r.H).Close()
}

// RoundRect adds a closed rounded rectangle subpath.
func (p *Path) RoundRect(r geom.Rect, radius float32) *Path {
	rad := max(0, min(radius, min(r.W, r.H)/2))
	if rad == 0 {
		return p.Rect(r)
	}
	const k = 0.5522847498
	kr := rad * k
	x0, y0, x1, y1 := r.X, r.Y, r.X+r.W, r.Y+r.H
	p.MoveTo(x0+rad, y0)
	p.LineTo(x1-rad, y0)
	p.CubeTo(x1-rad+kr, y0, x1, y0+rad-kr, x1, y0+rad)
	p.LineTo(x1, y1-rad)
	p.CubeTo(x1, y1-rad+kr, x1-rad+kr, y1, x1-rad, y1)
	p.LineTo(x0+rad, y1)
	p.CubeTo(x0+rad-kr, y1, x0, y1-rad+kr, x0, y1-rad)
	p.LineTo(x0, y0+rad)
	p.CubeTo(x0, y0+rad-kr, x0+rad-kr, y0, x0+rad, y0)
	return p.Close()
}

// Cap sets the stroke line cap style.
func (p *Path) Cap(c LineCap) *Path { p.cap = c; return p }

// Join sets the stroke line join style.
func (p *Path) Join(j LineJoin) *Path { p.join = j; return p }

// MiterLimit sets the miter limit (default 4, minimum 1).
func (p *Path) MiterLimit(limit float32) *Path {
	finitePath("miter limit", float64(limit))
	p.miter = max(limit, 1)
	return p
}

// Dash sets a dash pattern (alternating dash and gap lengths in DIPs) with offset.
func (p *Path) Dash(offset float32, lengths ...float32) *Path {
	finitePath("dash", float64(offset))
	p.dash, p.dashOffset = p.dash[:0], offset
	var total float32
	for _, l := range lengths {
		finitePath("dash", float64(l))
		if l < 0 {
			p.dash = p.dash[:0]
			return p
		}
		total += l
	}
	if total > 0 {
		p.dash = append(p.dash, lengths...)
		if len(lengths)%2 == 1 {
			p.dash = append(p.dash, lengths...)
		}
	}
	return p
}

// FillRule sets the fill/clip winding rule.
func (p *Path) FillRule(r FillRule) *Path { p.rule = r; return p }

// Clone returns an independent copy of p safe to modify (e.g. Trim/Cap/Dash)
// without mutating a shared cached path.
func (p *Path) Clone() *Path {
	if p == nil {
		return nil
	}
	c := *p
	if len(p.ops) > 0 {
		c.ops = slices.Clone(p.ops)
	}
	if len(p.pts) > 0 {
		c.pts = slices.Clone(p.pts)
	}
	if len(p.dash) > 0 {
		c.dash = slices.Clone(p.dash)
	}
	return &c
}

// Trim restricts the path to the fractional length interval [from, to] in [0, 1].
func (p *Path) Trim(from, to float32) *Path {
	finitePath("trim", float64(from), float64(to))
	p.trim, p.trimmed = [2]float32{max(0, min(from, 1)), max(0, min(to, 1))}, true
	return p
}

// Bounds returns the bounding box of the path's vertices and control points.
func (p *Path) Bounds() geom.Rect {
	if len(p.pts) == 0 {
		return geom.Rect{}
	}
	x0, y0 := p.pts[0][0], p.pts[0][1]
	x1, y1 := x0, y0
	for _, pt := range p.pts[1:] {
		x0, y0, x1, y1 = min(x0, pt[0]), min(y0, pt[1]), max(x1, pt[0]), max(y1, pt[1])
	}
	return geom.Rect{x0, y0, x1 - x0, y1 - y0}
}

var containsFlat = sync.Pool{New: func() any { return new(flatPath) }}

// Contains reports whether (x, y) lies inside the filled path under its FillRule.
func (p *Path) Contains(x, y float32) bool {
	if len(p.ops) == 0 {
		return false
	}
	f := containsFlat.Get().(*flatPath)
	defer containsFlat.Put(f)
	const scale = 4
	p.flatten(f, scale)
	return f.contains(x*scale, y*scale)
}

// ParsePath parses SVG path data (the d attribute) into a Path.
func ParsePath(d string) (*Path, error) {
	ops, pts, err := svg.ParsePath(d)
	p := &Path{}
	pt := func(i int) (float32, float32) { return float32(pts[i][0]), float32(pts[i][1]) }
	k := 0
	for _, op := range ops {
		switch op {
		case svg.PathMove:
			p.MoveTo(pt(k))
			k++
		case svg.PathLine:
			p.LineTo(pt(k))
			k++
		case svg.PathCubic:
			c1x, c1y := pt(k)
			c2x, c2y := pt(k + 1)
			x, y := pt(k + 2)
			p.CubeTo(c1x, c1y, c2x, c2y, x, y)
			k += 3
		case svg.PathClose:
			p.Close()
		}
	}
	return p, err
}

// MustParsePath parses SVG path data and panics on error.
func MustParsePath(d string) *Path {
	p, err := ParsePath(d)
	if err != nil {
		panic("haruhikage: " + err.Error())
	}
	return p
}

// FillPath fills path with color c according to its FillRule.
func (p *Painter) FillPath(path *Path, c Color) {
	f := &p.pathState().flat
	path.flatten(f, p.scale)
	p.drawPath(f, 0, c)
}

// StrokePath strokes path with width DIPs and color c using its caps, joins, and dashes.
func (p *Painter) StrokePath(path *Path, width float32, c Color) {
	f := &p.pathState().flat
	path.flatten(f, p.scale)
	w := width * p.scale
	col := c.Alpha(f.capFade(w))
	if p.Accelerated() && p.pathPaint == nil && w > 0 && !math.IsNaN(float64(w)) && !math.IsInf(float64(w), 0) &&
		col.A > 0 && p.opacity > 0 && f.cap == RoundCap && f.join == RoundJoin && len(f.dash) == 0 &&
		((col.A == 255 && p.opacity == 1) || (f.polys() == 1 && len(f.pts) == 2 && !f.closed[0])) {
		p.strokeFlatCapsules(f, w, col)
		return
	}
	p.drawPath(f, w, col)
}

func finite32(v float32) bool {
	return math.Float32bits(v)&0x7f800000 != 0x7f800000
}

func (p *Painter) strokeFlatCapsules(f *flatPath, w float32, c Color) {
	hw := w * 0.5
	op := scene.Op{
		Kind: scene.OpFill, Rect: scene.Rect{X: -hw, Y: -hw, H: w}, Radii: scene.Uniform(hw),
		Color: sceneColor(c), Wide: p.wide(c, Color{}, Color{}), Opacity: p.opacity,
	}
	segs := 0
	for i := range f.polys() {
		pts := f.poly(i)
		if n := len(pts); n > 1 {
			segs += n - 1
			if f.closed[i] && n > 2 && pts[n-1] != pts[0] {
				segs++
			}
		}
	}
	ops := slices.Grow(p.s.Ops, segs)
	xf := p.xf
	xfAffine := xf.Set && xf.G == 0 && xf.H == 0
	xfPersp := xf.Set && !xfAffine
	for i := range f.polys() {
		pts := f.poly(i)
		n := len(pts)
		if n < 2 {
			continue
		}
		a := pts[0]
		for j := 1; j <= n; j++ {
			var b [2]float32
			if j < n {
				b = pts[j]
			} else if f.closed[i] && n > 2 && a != pts[0] {
				b = pts[0]
			} else {
				break
			}
			dx, dy := b[0]-a[0], b[1]-a[1]
			length := float32(math.Sqrt(float64(dx)*float64(dx) + float64(dy)*float64(dy)))
			if finite32(length) {
				ux, uy := float32(1), float32(0)
				if length > 0 {
					inv := 1 / length
					ux, uy = dx*inv, dy*inv
				}
				op.Rect.W = length + w
				switch {
				case xfAffine:
					op.Transform = scene.Matrix(
						xf.A*ux+xf.C*uy, xf.B*ux+xf.D*uy,
						xf.A*(-uy)+xf.C*ux, xf.B*(-uy)+xf.D*ux,
						xf.A*a[0]+xf.C*a[1]+xf.X, xf.B*a[0]+xf.D*a[1]+xf.Y,
					)
				case xfPersp:
					op.Transform = xf.Mul(scene.Matrix(ux, uy, -uy, ux, a[0], a[1]))
				default:
					op.Transform = scene.Matrix(ux, uy, -uy, ux, a[0], a[1])
				}
				ops = append(ops, op)
			}
			a = b
		}
	}
	p.s.Ops = ops
}

// StrokePolyline strokes a polyline of DIP points width DIPs wide with round caps and joins.
func (p *Painter) StrokePolyline(points [][2]float32, width float32, c Color) {
	if width <= 0 || !finite32(width) || c.A == 0 || len(points) < 2 {
		return
	}
	scale := p.scale
	w := width * scale
	if !finite32(w) {
		return
	}
	if p.Accelerated() && ((c.A == 255 && p.opacity == 1) || len(points) == 2) {
		hw := w * 0.5
		op := scene.Op{
			Kind: scene.OpFill, Rect: scene.Rect{X: -hw, Y: -hw, H: w}, Radii: scene.Uniform(hw),
			Color: sceneColor(c), Wide: p.wide(c, Color{}, Color{}), Opacity: p.opacity,
		}
		ops := slices.Grow(p.s.Ops, len(points)-1)
		xf := p.xf
		xfAffine := xf.Set && xf.G == 0 && xf.H == 0
		xfPersp := xf.Set && !xfAffine
		var a [2]float32
		hasPrev := false
		for _, q := range points {
			b := [2]float32{q[0] * scale, q[1] * scale}
			if !finite32(b[0]) || !finite32(b[1]) {
				hasPrev = false
				continue
			}
			if hasPrev {
				dx, dy := b[0]-a[0], b[1]-a[1]
				length := float32(math.Sqrt(float64(dx)*float64(dx) + float64(dy)*float64(dy)))
				if finite32(length) {
					ux, uy := float32(1), float32(0)
					if length > 0 {
						inv := 1 / length
						ux, uy = dx*inv, dy*inv
					}
					op.Rect.W = length + w
					switch {
					case xfAffine:
						op.Transform = scene.Matrix(
							xf.A*ux+xf.C*uy, xf.B*ux+xf.D*uy,
							xf.A*(-uy)+xf.C*ux, xf.B*(-uy)+xf.D*ux,
							xf.A*a[0]+xf.C*a[1]+xf.X, xf.B*a[0]+xf.D*a[1]+xf.Y,
						)
					case xfPersp:
						op.Transform = xf.Mul(scene.Matrix(ux, uy, -uy, ux, a[0], a[1]))
					default:
						op.Transform = scene.Matrix(ux, uy, -uy, ux, a[0], a[1])
					}
					ops = append(ops, op)
				}
			}
			a, hasPrev = b, true
		}
		p.s.Ops = ops
		return
	}
	f := &p.pathState().flat
	f.reset()
	from := 0
	flush := func() {
		if len(f.pts)-from > 1 {
			f.starts = append(f.starts, from)
			f.closed = append(f.closed, false)
		} else {
			f.pts = f.pts[:from]
		}
		from = len(f.pts)
	}
	for _, pt := range points {
		pt = [2]float32{pt[0] * scale, pt[1] * scale}
		if !finite32(pt[0]) || !finite32(pt[1]) {
			flush()
			continue
		}
		f.pts = append(f.pts, pt)
	}
	flush()
	if !p.Accelerated() || (c.A != 255 || p.opacity != 1) && len(f.pts) != 2 {
		p.drawPath(f, w, c)
		return
	}
	p.strokeFlatCapsules(f, w, c)
}

// ClipPath restricts what fn draws to the interior of path (by its FillRule).
func (p *Painter) ClipPath(path *Path, fn func()) {
	saved := p.clip
	f := &p.pathState().flat
	path.flatten(f, p.scale)
	p.pushPathClip(f)
	fn()
	p.popClip()
	p.clip = saved
}

const pathClipMax = 8192

func (p *Painter) pushPathClip(f *flatPath) {
	if f.polys() == 0 {
		p.clip = geom.Rect{}
		p.add(scene.Op{Kind: scene.OpPushClip})
		return
	}
	minX, minY := float32(math.MaxFloat32), float32(math.MaxFloat32)
	maxX, maxY := float32(-math.MaxFloat32), float32(-math.MaxFloat32)
	for _, pt := range f.pts {
		minX, maxX = min(minX, pt[0]), max(maxX, pt[0])
		minY, maxY = min(minY, pt[1]), max(maxY, pt[1])
	}
	gx, gy := float32(math.Floor(float64(minX))), float32(math.Floor(float64(minY)))
	for i, pt := range f.pts {
		f.pts[i] = [2]float32{gx + round((pt[0]-gx)*4)/4, gy + round((pt[1]-gy)*4)/4}
	}
	x0, y0 := float64(gx-1), float64(gy-1)
	x1, y1 := math.Ceil(float64(maxX))+1, math.Ceil(float64(maxY))+1
	s := float64(p.scale)
	if v := p.clip; v != unbounded {
		x0, y0 = max(x0, math.Floor(float64(v.X)*s)-1), max(y0, math.Floor(float64(v.Y)*s)-1)
		x1, y1 = min(x1, math.Ceil(float64(v.X+v.W)*s)+1), min(y1, math.Ceil(float64(v.Y+v.H)*s)+1)
	}
	w, h := int(min(x1-x0, pathClipMax)), int(min(y1-y0, pathClipMax))
	if w <= 0 || h <= 0 {
		p.clip = geom.Rect{}
		p.add(scene.Op{Kind: scene.OpPushClip})
		return
	}
	ox, oy := float32(x0), float32(y0)
	img := p.rt.clipMask(f, ox, oy, w, h)
	r := scene.Rect{X: ox, Y: oy, W: float32(w), H: float32(h)}
	p.clip = p.clip.Intersect(geom.Rect{ox / p.scale, oy / p.scale, float32(w) / p.scale, float32(h) / p.scale})
	p.add(scene.Op{Kind: scene.OpPushClip, Rect: r, ImageIdx: p.s.AddImage(img), Src: scene.Rect{W: float32(w), H: float32(h)}})
}

type pathClip struct {
	img  *scene.Image
	used uint64
}

func (rt *paintRuntime) clipMask(f *flatPath, x0, y0 float32, w, h int) *scene.Image {
	var buf [8]byte
	var hs maphash.Hash
	hs.SetSeed(pathSeed)
	binary.LittleEndian.PutUint32(buf[:4], uint32(w))
	binary.LittleEndian.PutUint32(buf[4:], uint32(h))
	hs.Write(buf[:])
	for i := range f.polys() {
		for _, pt := range f.poly(i) {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(pt[0]-x0))
			binary.LittleEndian.PutUint32(buf[4:], math.Float32bits(pt[1]-y0))
			hs.Write(buf[:])
		}
		hs.WriteByte(0xff)
	}
	if f.evenOdd {
		hs.WriteByte(0xfe)
	}
	key := hs.Sum64()
	ps := rt.pathState()
	if c := ps.clips[key]; c != nil {
		c.used = rt.paints
		return c.img
	}
	if ps.clips == nil {
		ps.clips = map[uint64]*pathClip{}
	} else if len(ps.clips) >= 64 && ps.swept != rt.paints {
		ps.swept = rt.paints
		for k, c := range ps.clips {
			if rt.paints-c.used > 8 {
				delete(ps.clips, k)
			}
		}
	}
	mask := make([]byte, w*h)
	z := &ps.raster
	z.Reset(w, h)
	fillInto(z, f, x0, y0)
	fillMask(z, f, mask, w)
	rgba := make([]byte, 4*w*h)
	for i, a := range mask {
		rgba[4*i+3] = a
	}
	img := scene.NewImageRGBA(w, h, rgba)
	ps.clips[key] = &pathClip{img: img, used: rt.paints}
	return img
}

type flatPath struct {
	pts        [][2]float32
	starts     []int
	closed     []bool
	evenOdd    bool
	trimmed    bool
	kept       float32
	keptPts    [][2]float32
	keptStarts []int
	keptClosed []bool
	cap        LineCap
	join       LineJoin
	miter      float32
	dash       []float32
	period     float32
	phase      []float32
}

func (f *flatPath) polys() int { return len(f.starts) }

func (f *flatPath) poly(i int) [][2]float32 {
	end := len(f.pts)
	if i+1 < len(f.starts) {
		end = f.starts[i+1]
	}
	return f.pts[f.starts[i]:end]
}

func (f *flatPath) reset() {
	f.pts, f.starts, f.closed = f.pts[:0], f.starts[:0], f.closed[:0]
	f.trimmed, f.kept, f.evenOdd = false, 0, false
	f.cap, f.join, f.miter = RoundCap, RoundJoin, 4
	f.dash, f.period, f.phase = f.dash[:0], 0, f.phase[:0]
}

func (f *flatPath) contains(x, y float32) bool {
	winding := 0
	for i := range f.polys() {
		poly := f.poly(i)
		for k := range poly {
			a, b := poly[k], poly[(k+1)%len(poly)]
			if (a[1] <= y) == (b[1] <= y) {
				continue
			}
			if cx := a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1]); cx > x {
				if b[1] > a[1] {
					winding++
				} else {
					winding--
				}
			}
		}
	}
	return f.inside(winding)
}

func (f *flatPath) inside(winding int) bool {
	if f.evenOdd {
		return winding%2 != 0
	}
	return winding != 0
}

func (p *Path) flatten(f *flatPath, scale float32) {
	f.reset()
	f.cap, f.join, f.evenOdd = p.cap, p.join, p.rule == EvenOdd
	if p.miter != 0 {
		f.miter = p.miter
	}
	for _, l := range p.dash {
		f.dash = append(f.dash, l*scale)
		f.period += l * scale
	}
	if !(f.period > 0) {
		f.dash = f.dash[:0]
	}
	begin, isClosed := 0, false
	var origin, pen [2]float32
	flush := func() {
		if len(f.pts)-begin > 1 {
			f.starts = append(f.starts, begin)
			f.closed = append(f.closed, isClosed)
		} else {
			f.pts = f.pts[:begin]
		}
		begin, isClosed = len(f.pts), false
	}
	pi := 0
	for _, op := range p.ops {
		switch op {
		case 0:
			pt := [2]float32{p.pts[pi][0] * scale, p.pts[pi][1] * scale}
			pi++
			flush()
			origin, pen = pt, pt
			f.pts = append(f.pts, pen)
		case 1:
			pen = [2]float32{p.pts[pi][0] * scale, p.pts[pi][1] * scale}
			pi++
			f.pts = append(f.pts, pen)
		case 2:
			c1 := [2]float32{p.pts[pi][0] * scale, p.pts[pi][1] * scale}
			to := [2]float32{p.pts[pi+1][0] * scale, p.pts[pi+1][1] * scale}
			pi += 2
			n := curveSteps(pen, c1, to, to)
			for i := 1; i <= n; i++ {
				t := float32(i) / float32(n)
				u := 1 - t
				f.pts = append(f.pts, [2]float32{
					u*u*pen[0] + 2*u*t*c1[0] + t*t*to[0],
					u*u*pen[1] + 2*u*t*c1[1] + t*t*to[1],
				})
			}
			pen = to
		case 3:
			c1 := [2]float32{p.pts[pi][0] * scale, p.pts[pi][1] * scale}
			c2 := [2]float32{p.pts[pi+1][0] * scale, p.pts[pi+1][1] * scale}
			to := [2]float32{p.pts[pi+2][0] * scale, p.pts[pi+2][1] * scale}
			pi += 3
			n := curveSteps(pen, c1, c2, to)
			for i := 1; i <= n; i++ {
				t := float32(i) / float32(n)
				u := 1 - t
				a, b, cc, d := u*u*u, 3*u*u*t, 3*u*t*t, t*t*t
				f.pts = append(f.pts, [2]float32{
					a*pen[0] + b*c1[0] + cc*c2[0] + d*to[0],
					a*pen[1] + b*c1[1] + cc*c2[1] + d*to[1],
				})
			}
			pen = to
		case 4:
			if len(f.pts) > begin {
				isClosed = true
				flush()
				pen = origin
			}
		}
	}
	flush()
	offset := p.dashOffset * scale
	if len(f.dash) > 0 {
		for range f.polys() {
			f.phase = append(f.phase, offset)
		}
	}
	if p.trimmed {
		f.trim(p.trim[0], p.trim[1], offset)
	}
}

func (f *flatPath) trim(from, to, offset float32) {
	segments := func(i int) int {
		n := len(f.poly(i)) - 1
		if f.closed[i] {
			n++
		}
		return n
	}
	var total float32
	for i := range f.polys() {
		poly := f.poly(i)
		for j := range segments(i) {
			total += dist(poly[j], poly[(j+1)%len(poly)])
		}
	}
	lo, hi := from*total, to*total
	f.trimmed, f.kept = true, max(hi-lo, 0)
	pts, starts, closed := f.keptPts[:0], f.keptStarts[:0], f.keptClosed[:0]
	f.phase = f.phase[:0]
	var at float32
	for i := range f.polys() {
		poly := f.poly(i)
		sub := at
		open := false
		for j := range segments(i) {
			a, b := poly[j], poly[(j+1)%len(poly)]
			l := dist(a, b)
			prev := at
			at += l
			s, e := max(lo, prev), min(hi, at)
			if l == 0 || s >= e {
				open = open && l == 0
				continue
			}
			span := at - prev
			if !open {
				starts, closed = append(starts, len(pts)), append(closed, false)
				p0 := a
				if s > prev {
					k0 := (s - prev) / span
					p0 = [2]float32{a[0] + (b[0]-a[0])*k0, a[1] + (b[1]-a[1])*k0}
				}
				pts = append(pts, p0)
				if len(f.dash) > 0 {
					f.phase = append(f.phase, offset+s-sub)
				}
			}
			p1 := b
			if e < at {
				k1 := (e - prev) / span
				p1 = [2]float32{a[0] + (b[0]-a[0])*k1, a[1] + (b[1]-a[1])*k1}
			}
			pts = append(pts, p1)
			open = e >= at
		}
	}
	f.keptPts, f.pts = f.pts, pts
	f.keptStarts, f.starts = f.starts, starts
	f.keptClosed, f.closed = f.closed, closed
}

func curveSteps(a, b, c, d [2]float32) int {
	l := dist(a, b) + dist(b, c) + dist(c, d)
	return max(2, min(int(math.Sqrt(float64(l))*2), 64))
}

func dist(a, b [2]float32) float32 {
	return float32(math.Hypot(float64(a[0]-b[0]), float64(a[1]-b[1])))
}

var pathSeed = maphash.MakeSeed()

type pathState struct {
	flat      flatPath
	job       pathJob
	raster    vec.Rasterizer
	pix       []byte
	stroke    strokeBufs
	reached   []bool
	tileBoxes []tileBox
	cross     []pathCrossing
	crowded   uint64
	painted   uint64
	large     []uint64
	switching bool
	told      bool
	clips     map[uint64]*pathClip
	swept     uint64
}

type tileBox struct {
	x0, y0, x1, y1 int32
}

func (ps *pathState) lost(why string) {
	if !ps.told {
		ps.told = true
		log.Print("haruhikage: a path was not drawn: " + why)
	}
}

type pathJob struct {
	f      *flatPath
	w, h   int
	hw     float32
	x0, y0 float32
	full   bool
	ps     *pathState
	atlas  *scene.Atlas
}

var (
	pathMaskMax = scene.MaxAtlasSize - 1
	pathTile    = 511
)

const (
	pathCrowdedPaints = 120
	pathSpanMax       = 1 << 22
	pathTilesMax      = 64 * 64
)

type pathCrossing struct {
	x   float32
	dir int
}

func (p *Painter) drawPath(f *flatPath, width float32, c Color) {
	if f.polys() == 0 || c.A == 0 || p.opacity <= 0 {
		return
	}
	hw := max(width, 0) / 2
	ps := p.pathState()
	minX, minY := float32(math.MaxFloat32), float32(math.MaxFloat32)
	maxX, maxY := float32(-math.MaxFloat32), float32(-math.MaxFloat32)
	for _, pt := range f.pts {
		minX, maxX = min(minX, pt[0]), max(maxX, pt[0])
		minY, maxY = min(minY, pt[1]), max(maxY, pt[1])
	}
	bounds := func(reach float32) (x0, y0 float32, w, h int, ok bool) {
		x0, y0 = float32(math.Floor(float64(minX-reach))), float32(math.Floor(float64(minY-reach)))
		wf, hf := math.Ceil(float64(maxX+reach-x0))+1, math.Ceil(float64(maxY+reach-y0))+1
		return x0, y0, int(wf), int(hf), wf > 0 && hf > 0 && wf <= pathSpanMax && hf <= pathSpanMax
	}
	x0, y0, _, _, ok := bounds(hw)
	if !ok {
		ps.lost("exceeds float32 pathSpanMax")
		return
	}
	for i, pt := range f.pts {
		f.pts[i] = [2]float32{x0 + round((pt[0]-x0)*4)/4, y0 + round((pt[1]-y0)*4)/4}
	}
	if hw > 0 && len(f.dash) > 0 {
		snapDashPhases(f)
	}
	x0, y0, w, h, ok := bounds(f.reach(hw))
	if !ok {
		ps.lost("exceeds float32 pathSpanMax")
		return
	}
	key := uint64(1)
	if hw > 0 {
		key = 2 + uint64(math.Float32bits(hw))<<8
	} else if f.evenOdd {
		key = 3
	}
	var buf [8]byte
	var hs maphash.Hash
	hs.SetSeed(pathSeed)
	binary.LittleEndian.PutUint64(buf[:], key)
	hs.Write(buf[:])
	if hw > 0 {
		hs.WriteByte(byte(f.cap))
		hs.WriteByte(byte(f.join))
		miter := float32(0)
		if f.join == MiterJoin {
			miter = f.miter
		}
		binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(miter))
		binary.LittleEndian.PutUint32(buf[4:], uint32(len(f.dash)))
		hs.Write(buf[:])
		for _, l := range f.dash {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(l))
			hs.Write(buf[:4])
		}
	}
	for i := range f.polys() {
		for _, pt := range f.poly(i) {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(round((pt[0]-x0)*4)))
			binary.LittleEndian.PutUint32(buf[4:], math.Float32bits(round((pt[1]-y0)*4)))
			hs.Write(buf[:])
		}
		if hw > 0 && len(f.dash) > 0 {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(f.phase[i]))
			hs.Write(buf[:4])
		}
		end := byte(0xff)
		if f.closed[i] {
			end = 0xfe
		}
		hs.WriteByte(end)
	}
	start := int32(len(p.s.Glyphs))
	tint := scene.Glyph{Color: sceneColor(c.Alpha(p.opacity)), Shape: true}
	op := scene.Op{Kind: scene.OpGlyphs, Transform: p.xf}
	stops := len(p.s.Stops)
	if p.pathPaint != nil {
		op.Rect = scene.Rect{X: minX - hw, Y: minY - hw, W: maxX - minX + 2*hw, H: maxY - minY + 2*hw}
		op.Opacity = p.opacity
		p.pathPaint.paintOp(p, &op)
	}
	sum := hs.Sum64()
	if ps.painted != p.rt.paints {
		ps.painted, ps.large, ps.switching = p.rt.paints, ps.large[:0], false
	}
	large := w > pathTile || h > pathTile
	// Large stroked paths are sparse 1D curves whose full bounding box wastes
	// atlas area and triggers periodic MakeRoom thrashing when crowded expires;
	// tile them into tight per-tile sub-boxes immediately.
	tiled := w > pathMaskMax || h > pathMaskMax || large && (hw > 0 || ps.crowded >= p.rt.paints)
	if !tiled {
		if p.pathMask(sum, f, hw, x0, y0, w, h, false, tint) {
			if large {
				ps.large = append(ps.large, sum)
			}
		} else {
			if a := p.rt.text.MaskAtlas; w < a.W && h < a.H {
				ps.switching = ps.switching || ps.crowded < p.rt.paints
				ps.crowded = p.rt.paints + pathCrowdedPaints
				if ps.switching {
					p.rt.text.Unkeep(ps.large)
				}
			}
			tiled = large
		}
	}
	if tiled {
		ok := false
		if hw > 0 {
			ok = p.pathStrokeTiles(sum, f, hw, x0, y0, w, h, pathTile, tint)
		} else {
			ok = p.pathTiles(sum, f, hw, x0, y0, w, h, tint)
		}
		if !ok {
			if w <= pathMaskMax && h <= pathMaskMax {
				if p.pathMask(sum, f, hw, x0, y0, w, h, false, tint) {
					ps.large = append(ps.large, sum)
				}
			} else {
				ps.lost("exceeds pathTilesMax tiles")
			}
		}
	}
	if end := int32(len(p.s.Glyphs)); end > start {
		op.Start, op.End = start, end
		if p.pathPaint == nil {
			if w := p.wide(c.Alpha(p.opacity), Color{}, Color{}); w != 0 {
				for i := start; i < end; i++ {
					p.s.Glyphs[i].Wide = w
				}
			}
		}
		p.s.Ops = append(p.s.Ops, op)
	} else {
		p.s.Stops = p.s.Stops[:stops]
	}
}

func (p *Painter) pathMask(key uint64, f *flatPath, hw, x0, y0 float32, w, h int, full bool, tint scene.Glyph) bool {
	ps := p.pathState()
	j := &ps.job
	*j = pathJob{f: f, w: w, h: h, hw: hw, x0: x0, y0: y0, full: full, ps: ps, atlas: p.rt.text.MaskAtlas}
	gi := p.rt.text.Mask(key, j.rasterize)
	j.f = nil
	if !gi.OK {
		return false
	}
	g := tint
	g.X, g.Y, g.W, g.H, g.U, g.V, g.UW, g.VH = x0, y0, float32(gi.W), float32(gi.H), gi.X, gi.Y, gi.W, gi.H
	p.s.Glyphs = append(p.s.Glyphs, g)
	return true
}

func floorI32(v float32) int32 {
	i := int32(v)
	if float32(i) > v {
		i--
	}
	return i
}

func ceilI32(v float32) int32 {
	i := int32(v)
	if float32(i) < v {
		i++
	}
	return i
}

// pathStrokeTiles splits a stroked path into t×t grid cells and shrinks each
// touched cell to the tight pixel bounding box of the stroke segments entering it.
func (p *Painter) pathStrokeTiles(key uint64, f *flatPath, hw, x0, y0 float32, w, h, t int, tint scene.Glyph) bool {
	ps := p.pathState()
	v, s := p.clip, float64(p.scale)
	span := func(from, to float32, origin float32, n int) (int, int) {
		a := math.Floor((float64(from)*s - float64(origin) - 1) / float64(t))
		b := math.Ceil((float64(to)*s - float64(origin) + 1) / float64(t))
		return int(max(a, 0)), int(min(b, float64(n)))
	}
	c0, c1 := span(v.X, v.X+v.W, x0, (w+t-1)/t)
	r0, r1 := span(v.Y, v.Y+v.H, y0, (h+t-1)/t)
	cols, rows := c1-c0, r1-r0
	if cols <= 0 || rows <= 0 {
		return true
	}
	if cols*rows > pathTilesMax {
		return false
	}
	boxes := ps.tileBoxes
	if cap(boxes) < cols*rows {
		boxes = make([]tileBox, cols*rows)
	}
	boxes = boxes[:cols*rows]
	for i := range boxes {
		boxes[i] = tileBox{x0: math.MaxInt32, y0: math.MaxInt32}
	}
	ps.tileBoxes = boxes

	m, invSize := f.reach(hw)+2, 1/float32(t)
	w32, h32 := int32(w), int32(h)
	addSeg := func(ax, ay, bx, by float32) {
		minAY, maxAY := min(ay, by), max(ay, by)
		lo := max(int(floorI32((minAY-m)*invSize)), r0)
		hi := min(int(floorI32((maxAY+m)*invSize)), r1-1)
		if lo > hi {
			return
		}
		var invDY, invDX float32
		if ay != by {
			invDY = 1 / (by - ay)
		}
		if ax != bx {
			invDX = 1 / (bx - ax)
		}
		minAX, maxAX := min(ax, bx), max(ax, bx)
		sy0All, sy1All := floorI32(minAY-m), ceilI32(maxAY+m)
		for r := lo; r <= hi; r++ {
			ry0 := int32(r * t)
			ry1 := min(ry0+int32(t), h32)
			xl, xh := minAX, maxAX
			if invDY != 0 {
				k0 := (float32(ry0) - m - ay) * invDY
				k1 := (float32(ry1) + m - ay) * invDY
				if k0 > k1 {
					k0, k1 = k1, k0
				}
				if k0 < 0 {
					k0 = 0
				}
				if k1 > 1 {
					k1 = 1
				}
				xa, xb := ax+(bx-ax)*k0, ax+(bx-ax)*k1
				xl, xh = min(xa, xb), max(xa, xb)
			}
			cl := max(int(floorI32((xl-m)*invSize)), c0)
			ch := min(int(floorI32((xh+m)*invSize)), c1-1)
			if cl > ch {
				continue
			}
			segY0, segY1 := max(sy0All, ry0), min(sy1All, ry1)
			bx0All, bx1All := floorI32(xl-m), ceilI32(xh+m)
			rowBase := (r - r0) * cols
			for c := cl; c <= ch; c++ {
				cx0 := int32(c * t)
				cx1 := min(cx0+int32(t), w32)
				bx0, bx1 := max(bx0All, cx0), min(bx1All, cx1)
				by0, by1 := segY0, segY1
				if invDX != 0 && ch > cl {
					k0 := (float32(cx0) - m - ax) * invDX
					k1 := (float32(cx1) + m - ax) * invDX
					if k0 > k1 {
						k0, k1 = k1, k0
					}
					if k0 < 0 {
						k0 = 0
					}
					if k1 > 1 {
						k1 = 1
					}
					ya, yb := ay+(by-ay)*k0, ay+(by-ay)*k1
					by0 = max(floorI32(min(ya, yb)-m), ry0)
					by1 = min(ceilI32(max(ya, yb)+m), ry1)
				}
				if bx0 < bx1 && by0 < by1 {
					tb := &boxes[rowBase+c-c0]
					if bx0 < tb.x0 {
						tb.x0 = bx0
					}
					if by0 < tb.y0 {
						tb.y0 = by0
					}
					if bx1 > tb.x1 {
						tb.x1 = bx1
					}
					if by1 > tb.y1 {
						tb.y1 = by1
					}
				}
			}
		}
	}
	for i := range f.polys() {
		poly := f.poly(i)
		for k := 1; k < len(poly); k++ {
			addSeg(poly[k-1][0]-x0, poly[k-1][1]-y0, poly[k][0]-x0, poly[k][1]-y0)
		}
		if f.closed[i] {
			last := poly[len(poly)-1]
			addSeg(last[0]-x0, last[1]-y0, poly[0][0]-x0, poly[0][1]-y0)
		}
	}
	for i := range boxes {
		tb := boxes[i]
		if tb.x0 >= tb.x1 || tb.y0 >= tb.y1 {
			continue
		}
		tx, ty, tw, th := int(tb.x0), int(tb.y0), int(tb.x1-tb.x0), int(tb.y1-tb.y0)
		mask := tileKey(key, tx, ty, tw, th)
		if p.pathMask(mask, f, hw, x0+float32(tx), y0+float32(ty), tw, th, false, tint) {
			ps.large = append(ps.large, mask)
		}
	}
	return true
}

func (p *Painter) pathTiles(key uint64, f *flatPath, hw, x0, y0 float32, w, h int, tint scene.Glyph) bool {
	t := pathTile
	ps := p.pathState()
	v, s := p.clip, float64(p.scale)
	span := func(from, to float32, origin float32, n int) (int, int) {
		a := math.Floor((float64(from)*s - float64(origin) - 1) / float64(t))
		b := math.Ceil((float64(to)*s - float64(origin) + 1) / float64(t))
		return int(max(a, 0)), int(min(b, float64(n)))
	}
	c0, c1 := span(v.X, v.X+v.W, x0, (w+t-1)/t)
	r0, r1 := span(v.Y, v.Y+v.H, y0, (h+t-1)/t)
	cols, rows := c1-c0, r1-r0
	if cols <= 0 || rows <= 0 {
		return true
	}
	if cols*rows > pathTilesMax {
		return false
	}
	reached := ps.reached
	if cap(reached) < cols*rows {
		reached = make([]bool, cols*rows)
	}
	reached = reached[:cols*rows]
	clear(reached)
	ps.reached = reached
	segments := func(fn func(ax, ay, bx, by float32)) {
		for i := range f.polys() {
			poly := f.poly(i)
			for k := 1; k < len(poly); k++ {
				fn(poly[k-1][0]-x0, poly[k-1][1]-y0, poly[k][0]-x0, poly[k][1]-y0)
			}
			if hw == 0 || f.closed[i] {
				last := poly[len(poly)-1]
				fn(last[0]-x0, last[1]-y0, poly[0][0]-x0, poly[0][1]-y0)
			}
		}
	}
	m, size := f.reach(hw)+2, float32(t)
	segments(func(ax, ay, bx, by float32) {
		lo := max(int(math.Floor(float64((min(ay, by)-m)/size))), r0)
		hi := min(int(math.Floor(float64((max(ay, by)+m)/size))), r1-1)
		for r := lo; r <= hi; r++ {
			xl, xh := min(ax, bx), max(ax, bx)
			if ay != by {
				k0 := (float32(r*t) - m - ay) / (by - ay)
				k1 := (float32((r+1)*t) + m - ay) / (by - ay)
				k0, k1 = max(min(k0, k1), 0), min(max(k0, k1), 1)
				xa, xb := ax+(bx-ax)*k0, ax+(bx-ax)*k1
				xl, xh = min(xa, xb), max(xa, xb)
			}
			cl := max(int(math.Floor(float64((xl-m)/size))), c0)
			ch := min(int(math.Floor(float64((xh+m)/size))), c1-1)
			for c := cl; c <= ch; c++ {
				reached[(r-r0)*cols+c-c0] = true
			}
		}
	})
	for r := r0; r < r1; r++ {
		ty, th := r*t, min(t, h-r*t)
		cross := ps.cross[:0]
		if hw == 0 && slices.Contains(reached[(r-r0)*cols:(r-r0+1)*cols], false) {
			y := float32(ty) + 0.5
			segments(func(ax, ay, bx, by float32) {
				if (ay <= y) != (by <= y) {
					dir := 1
					if by < ay {
						dir = -1
					}
					cross = append(cross, pathCrossing{ax + (y-ay)*(bx-ax)/(by-ay), dir})
				}
			})
			ps.cross = cross
		}
		for c := c0; c < c1; c++ {
			tx, tw := c*t, min(t, w-c*t)
			if reached[(r-r0)*cols+c-c0] {
				mask := tileKey(key, tx, ty, tw, th)
				if p.pathMask(mask, f, hw, x0+float32(tx), y0+float32(ty), tw, th, false, tint) {
					ps.large = append(ps.large, mask)
				}
				continue
			}
			winding, x := 0, float32(tx)+0.5
			for _, k := range cross {
				if k.x < x {
					winding += k.dir
				}
			}
			if f.inside(winding) {
				mask := tileKey(0, -1, -1, tw, th)
				if p.pathMask(mask, f, 0, x0+float32(tx), y0+float32(ty), tw, th, true, tint) {
					ps.large = append(ps.large, mask)
				}
			}
		}
	}
	return true
}

func tileKey(key uint64, x, y, w, h int) uint64 {
	var buf [24]byte
	binary.LittleEndian.PutUint64(buf[:], key)
	binary.LittleEndian.PutUint32(buf[8:], uint32(x))
	binary.LittleEndian.PutUint32(buf[12:], uint32(y))
	binary.LittleEndian.PutUint32(buf[16:], uint32(w))
	binary.LittleEndian.PutUint32(buf[20:], uint32(h))
	return maphash.Bytes(pathSeed, buf[:])
}

func (j *pathJob) rasterize() (int, int, []byte) {
	if a := j.atlas; a != nil && (j.w >= a.W || j.h >= a.H) {
		return j.w, j.h, nil
	}
	ps := j.ps
	n := j.w * j.h
	if cap(ps.pix) < n {
		ps.pix = make([]byte, n)
	}
	pix := ps.pix[:n]
	if j.full {
		for i := range pix {
			pix[i] = 255
		}
		return j.w, j.h, pix
	}
	z := &ps.raster
	z.Reset(j.w, j.h)
	if j.hw > 0 {
		strokeInto(z, &ps.stroke, j.f, j.hw, j.x0, j.y0)
		z.Mask(pix, j.w)
	} else {
		fillInto(z, j.f, j.x0, j.y0)
		fillMask(z, j.f, pix, j.w)
	}
	return j.w, j.h, pix
}

func fillMask(z *vec.Rasterizer, f *flatPath, dst []byte, stride int) {
	if f.evenOdd {
		z.MaskEvenOdd(dst, stride)
	} else {
		z.Mask(dst, stride)
	}
}

func finitePath(what string, v ...float64) {
	for _, x := range v {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			panic("haruhikage: the " + what + " of a path is not finite")
		}
	}
}

func (f *flatPath) capFade(width float32) float32 {
	if !f.trimmed || f.cap == ButtCap || width <= 0 || f.kept >= width {
		return 1
	}
	return f.kept / width
}

func (f *flatPath) reach(hw float32) float32 {
	k := float32(1)
	if f.cap == SquareCap {
		k = math.Sqrt2
	}
	if f.join != MiterJoin || hw == 0 {
		return hw * k
	}
	return hw * max(k, mitredReach(f))
}

func mitredReach(f *flatPath) float32 {
	limit := 2 / (f.miter * f.miter) * (1 - 1e-3)
	least := float32(2)
	turn := func(d, e [2]float32) {
		if dot := float32(d[0]*e[0]) + float32(d[1]*e[1]); 1+dot >= limit {
			least = min(least, 1+dot)
		}
	}
	for i := range f.polys() {
		poly := f.poly(i)
		a := poly[0]
		var first, last [2]float32
		segs := 0
		to := func(b [2]float32) {
			if b == a {
				return
			}
			l := dist(a, b)
			d := [2]float32{(b[0] - a[0]) / l, (b[1] - a[1]) / l}
			if segs == 0 {
				first = d
			} else {
				turn(last, d)
			}
			a, last = b, d
			segs++
		}
		for _, b := range poly[1:] {
			to(b)
		}
		if f.closed[i] && segs > 1 {
			to(poly[0])
			turn(last, first)
		}
	}
	return float32(math.Sqrt(float64(2/least))) * 1.001
}

func snapDashPhases(f *flatPath) {
	for i, ph := range f.phase {
		ph = round(float32(math.Mod(float64(ph), float64(f.period)))*4) / 4
		if ph < 0 {
			ph += f.period
		}
		if ph == 0 {
			ph = 0
		}
		f.phase[i] = ph
	}
}

func fillInto(z *vec.Rasterizer, f *flatPath, x0, y0 float32) {
	for i := range f.polys() {
		poly := f.poly(i)
		z.MoveTo(poly[0][0]-x0, poly[0][1]-y0)
		for _, pt := range poly[1:] {
			z.LineTo(pt[0]-x0, pt[1]-y0)
		}
		z.ClosePath()
	}
}

type strokeBufs struct {
	line    [][2]float32
	unroll  [][2]float32
	sub     [][2]float32
	dasher  geom.Dasher[float32]
	reach   float32
	stroked int
}

const strokeCutsMax = 1 << 16

func strokeInto(z *vec.Rasterizer, b *strokeBufs, f *flatPath, hw, x0, y0 float32) {
	b.dasher.Cuts = 0
	b.dasher.JoinClosed = true
	b.dasher.MaxCuts = strokeCutsMax
	b.dasher.AppendRemainderOnLimit = true
	b.dasher.MinDist = 1.0 / 64
	reach := f.reach(hw) + 2
	if len(f.dash) > 0 {
		b.reach = f.reach(hw) + 1
	}
	w, h := z.Size()
	vMinX, vMinY, vMaxX, vMaxY := -reach, -reach, float32(w)+reach, float32(h)+reach
	farOut := func(pt [2]float32) bool {
		return pt[0] < vMinX || pt[0] > vMaxX || pt[1] < vMinY || pt[1] > vMaxY
	}
	segNear := func(a, c [2]float32) bool {
		return max(a[0], c[0]) >= vMinX && min(a[0], c[0]) <= vMaxX &&
			max(a[1], c[1]) >= vMinY && min(a[1], c[1]) <= vMaxY
	}
	for i := range f.polys() {
		pts := b.line[:0]
		pMinX, pMinY := float32(math.MaxFloat32), float32(math.MaxFloat32)
		pMaxX, pMaxY := float32(-math.MaxFloat32), float32(-math.MaxFloat32)
		for _, pt := range f.poly(i) {
			q := [2]float32{pt[0] - x0, pt[1] - y0}
			pts = appendPoint(pts, q)
			if q[0] < pMinX {
				pMinX = q[0]
			}
			if q[0] > pMaxX {
				pMaxX = q[0]
			}
			if q[1] < pMinY {
				pMinY = q[1]
			}
			if q[1] > pMaxY {
				pMaxY = q[1]
			}
		}
		closed := f.closed[i]
		if closed && len(pts) > 2 && pts[0] == pts[len(pts)-1] {
			pts = pts[:len(pts)-1]
		}
		if len(pts) == 0 || pMaxX < vMinX || pMinX > vMaxX || pMaxY < vMinY || pMinY > vMaxY {
			b.line = pts
			continue
		}
		if len(f.dash) == 0 || b.dasher.Cuts >= strokeCutsMax {
			if len(pts) <= 2 || (pMinX >= vMinX && pMaxX <= vMaxX && pMinY >= vMinY && pMaxY <= vMaxY) {
				b.line = strokeLine(z, pts, closed, f, hw, [2]float32{1, 0})
				continue
			}
			b.line = pts
			src := pts
			if closed {
				brk := -1
				for k, pt := range pts {
					if farOut(pt) {
						brk = k
						break
					}
				}
				if brk < 0 {
					b.line = strokeLine(z, pts, true, f, hw, [2]float32{1, 0})
					continue
				}
				b.unroll = append(append(b.unroll[:0], pts[brk:]...), pts[:brk+1]...)
				src = b.unroll
			}
			for k := 0; k < len(src)-1; {
				if !segNear(src[k], src[k+1]) {
					k++
					continue
				}
				start := k
				for start > 0 && !farOut(src[start]) {
					start--
				}
				end := k + 1
				for end < len(src)-1 && (!farOut(src[end]) || segNear(src[end], src[end+1])) {
					end++
				}
				sub := append(b.sub[:0], src[start:end+1]...)
				b.sub = strokeLine(z, sub, false, f, hw, [2]float32{1, 0})
				k = end
			}
			continue
		}
		b.line = pts
		b.dasher.Dash(pts, closed, f.dash, f.period, f.phase[i], func(seg [][2]float32, dir [2]float32, fullClosed bool) {
			if fullClosed {
				b.line = strokeLine(z, seg, true, f, hw, dir)
				return
			}
			strokeDash(z, b, seg, f, hw, dir)
		})
	}
}

func strokeDash(z *vec.Rasterizer, b *strokeBufs, dash [][2]float32, f *flatPath, hw float32, dir [2]float32) [][2]float32 {
	if len(dash) == 0 {
		return dash
	}
	minX, minY, maxX, maxY := dash[0][0], dash[0][1], dash[0][0], dash[0][1]
	for _, pt := range dash[1:] {
		minX, maxX = min(minX, pt[0]), max(maxX, pt[0])
		minY, maxY = min(minY, pt[1]), max(maxY, pt[1])
	}
	w, h := z.Size()
	if r := b.reach; maxX+r < 0 || maxY+r < 0 || minX-r > float32(w) || minY-r > float32(h) {
		return dash
	}
	b.stroked++
	return strokeLine(z, dash, false, f, hw, dir)
}

func appendPoint(pts [][2]float32, pt [2]float32) [][2]float32 {
	if n := len(pts); n > 0 && pts[n-1] == pt {
		return pts
	}
	return append(pts, pt)
}

func strokeLine(z *vec.Rasterizer, pts [][2]float32, closed bool, f *flatPath, hw float32, dir [2]float32) [][2]float32 {
	n := len(pts)
	switch {
	case n == 0:
	case n == 1:
		c := pts[0]
		switch f.cap {
		case RoundCap:
			disc(z, c[0], c[1], hw)
		case SquareCap:
			ux, uy, nx, ny := dir[0]*hw, dir[1]*hw, -dir[1]*hw, dir[0]*hw
			z.MoveTo(c[0]-ux+nx, c[1]-uy+ny)
			z.LineTo(c[0]+ux+nx, c[1]+uy+ny)
			z.LineTo(c[0]+ux-nx, c[1]+uy-ny)
			z.LineTo(c[0]-ux-nx, c[1]-uy-ny)
			z.ClosePath()
		}
	case closed && n > 2:
		offsetLoop(z, pts, hw, f, -1)
		for k := range n / 2 {
			pts[k], pts[n-1-k] = pts[n-1-k], pts[k]
		}
		offsetLoop(z, pts, hw, f, -1)
	default:
		end := n - 1
		if closed {
			end = -1
		}
		for k := n - 2; k > 0; k-- {
			pts = append(pts, pts[k])
		}
		offsetLoop(z, pts, hw, f, end)
	}
	return pts
}

func offsetLoop(z *vec.Rasterizer, pts [][2]float32, hw float32, f *flatPath, end int) {
	n := len(pts)
	invArcStep := 0.0
	cosArcStep := float32(2) // > 1 disables fast path when not RoundJoin
	if f.join == RoundJoin || (end >= 0 && f.cap == RoundCap) {
		arcStep := 2 * math.Acos(max(1-0.02/float64(hw), -1))
		invArcStep = 1 / arcStep
		if f.join == RoundJoin && arcStep < math.Pi {
			cosArcStep = float32(math.Cos(arcStep)) + 1e-5
		}
	}
	normal := func(k int) (float32, float32, float32, float32) {
		a, b := pts[k], pts[(k+1)%n]
		dx, dy := b[0]-a[0], b[1]-a[1]
		l := float32(math.Sqrt(float64(dx)*float64(dx) + float64(dy)*float64(dy)))
		dx, dy = dx/l, dy/l
		return dx, dy, -dy * hw, dx * hw
	}
	dx, dy, nx, ny := normal(0)
	z.MoveTo(pts[0][0]+nx, pts[0][1]+ny)
	for k := range n {
		c := (k + 1) % n
		b := pts[c]
		z.LineTo(b[0]+nx, b[1]+ny)
		ex, ey, mx, my := normal(c)
		cross, dot := float32(dx*ey)-float32(dy*ex), float32(dx*ex)+float32(dy*ey)
		switch {
		case end >= 0 && (c == 0 || c == end):
			switch f.cap {
			case RoundCap:
				arc(z, b, nx, ny, mx, my, -math.Pi, invArcStep)
			case SquareCap:
				z.LineTo(b[0]+nx+dx*hw, b[1]+ny+dy*hw)
				z.LineTo(b[0]+mx+dx*hw, b[1]+my+dy*hw)
				z.LineTo(b[0]+mx, b[1]+my)
			default:
				z.LineTo(b[0]+mx, b[1]+my)
			}
		case cross > 0:
			z.LineTo(b[0], b[1])
			z.LineTo(b[0]+mx, b[1]+my)
		case cross < 0 || dot < 0:
			switch {
			case f.join == RoundJoin:
				if cross < 0 && dot >= cosArcStep {
					z.LineTo(b[0]+mx, b[1]+my)
					break
				}
				turn := math.Atan2(float64(cross), float64(dot))
				if cross == 0 {
					turn = -math.Pi
				}
				arc(z, b, nx, ny, mx, my, turn, invArcStep)
			case f.join == MiterJoin && 1+dot >= 2/(f.miter*f.miter):
				q := 1 / (1 + dot)
				z.LineTo(b[0]+(nx+mx)*q, b[1]+(ny+my)*q)
				z.LineTo(b[0]+mx, b[1]+my)
			default:
				z.LineTo(b[0]+mx, b[1]+my)
			}
		}
		dx, dy, nx, ny = ex, ey, mx, my
	}
	z.ClosePath()
}

func arc(z *vec.Rasterizer, c [2]float32, x, y, mx, my float32, turn, invArcStep float64) {
	steps := int(math.Ceil(math.Abs(turn) * invArcStep))
	if steps <= 1 {
		z.LineTo(c[0]+mx, c[1]+my)
		return
	}
	sinD, cosD := math.Sincos(turn / float64(steps))
	px, py := float64(x), float64(y)
	for s := 1; s < steps; s++ {
		px, py = px*cosD-py*sinD, px*sinD+py*cosD
		z.LineTo(c[0]+float32(px), c[1]+float32(py))
	}
	z.LineTo(c[0]+mx, c[1]+my)
}

func disc(z *vec.Rasterizer, cx, cy, r float32) {
	const k = 0.5522847498
	z.MoveTo(cx+r, cy)
	z.CubeTo(cx+r, cy-r*k, cx+r*k, cy-r, cx, cy-r)
	z.CubeTo(cx-r*k, cy-r, cx-r, cy-r*k, cx-r, cy)
	z.CubeTo(cx-r, cy+r*k, cx-r*k, cy+r, cx, cy+r)
	z.CubeTo(cx+r*k, cy+r, cx+r, cy+r*k, cx+r, cy)
	z.ClosePath()
}
