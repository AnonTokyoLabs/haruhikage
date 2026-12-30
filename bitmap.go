package haruhikage

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"  // DecodeBitmap
	_ "image/jpeg" // DecodeBitmap
	"image/png"    // DecodeBitmap
	"math"
	"sync"
	"sync/atomic"
	"weak"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/svg"
	"github.com/AnonTokyoLabs/haruhikage/internal/text"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// ImageSource is a picture Painter.Image can draw: a *Bitmap or an *SVG.
type ImageSource interface {
	imageSource()
}

// Fit controls how Painter.Image fits an image inside its destination box.
type Fit uint8

const (
	Contain Fit = iota
	Cover
	FillBox
	ScaleDown
	NaturalSize
)

// ImageOptions configures how Painter.ImageRegion draws a sub-region of a Bitmap.
type ImageOptions struct {
	FlipX, FlipY bool
	Tint         Color
}

// Bitmap is a raster image (static image, offscreen Canvas, Canvas3D, or YUV video frame).
type Bitmap struct {
	mu        sync.Mutex
	img       *scene.Image
	w, h      int
	pixelated bool
	levels    []*scene.Image
	fresh     int
	released  bool
	videoPix  []byte
	chroma    []byte
	remake    func() (*scene.Image, error)
	kept      bool
	source    func() image.Image
}

func (*Bitmap) imageSource() {}

// NewBitmap converts img into a Bitmap.
func NewBitmap(img image.Image) *Bitmap {
	s := scene.NewImage(img)
	return &Bitmap{img: s, w: s.W, h: s.H, source: weakImage(img)}
}

// NewBitmapRGBA wraps premultiplied RGBA pixels (4*w*h bytes) as a Bitmap without copying.
func NewBitmapRGBA(w, h int, pix []byte) *Bitmap {
	s := scene.NewImageRGBA(w, h, pix)
	return &Bitmap{img: s, w: s.W, h: s.H}
}

// DecodeBitmap decodes a PNG, JPEG (respecting EXIF orientation), or GIF image.
func DecodeBitmap(data []byte) (*Bitmap, error) {
	s, err := decodeImage(data)
	if err != nil {
		return nil, err
	}
	return &Bitmap{
		img: s, w: s.W, h: s.H,
		remake: func() (*scene.Image, error) { return decodeImage(data) },
	}, nil
}

// DecodeBitmapScaled decodes an image and downscales it so neither side exceeds maxSide.
func DecodeBitmapScaled(data []byte, maxSide int) (*Bitmap, error) {
	s, err := decodeImage(data)
	if err != nil {
		return nil, err
	}
	s = shrinkImage(s, maxSide)
	return &Bitmap{img: s, w: s.W, h: s.H}, nil
}

// DecodeImage decodes either a raster image (PNG/JPEG/GIF) or an SVG document.
func DecodeImage(data []byte) (ImageSource, error) {
	b, err := DecodeBitmap(data)
	if err == nil {
		return b, nil
	}
	if s, serr := ParseSVG(data); serr == nil && s.w > 0 && s.h > 0 {
		return s, nil
	}
	return nil, err
}

// ImageSize returns the intrinsic size of src in DIPs (0, 0 for nil).
func ImageSize(src ImageSource) (w, h float32) {
	switch s := src.(type) {
	case *Bitmap:
		if s != nil {
			return float32(s.w), float32(s.h)
		}
	case *SVG:
		if s != nil {
			return s.w, s.h
		}
	}
	return 0, 0
}

// Size returns the bitmap's dimensions in pixels.
func (b *Bitmap) Size() (w, h int) {
	if b == nil {
		return 0, 0
	}
	return b.w, b.h
}

// Pixelated configures nearest-neighbor upscaling for crisp pixel art.
func (b *Bitmap) Pixelated() *Bitmap {
	b.pixelated = true
	return b
}

// Update replaces the bitmap's pixels in-place when dimensions match, reusing
// GPU texture identity across frames.
func (b *Bitmap) Update(img image.Image) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.img.Scene != nil {
		return
	}
	s := scene.NewImage(img)
	b.keepPixels()
	if s.W == b.img.W && s.H == b.img.H && b.img.Surface == nil {
		b.img.Pix = s.Pix
		b.img.Changed()
	} else {
		b.img = s
		b.w, b.h = s.W, s.H
		b.levels = nil
	}
}

// UpdateRGBA replaces the bitmap's pixels with premultiplied RGBA bytes (4*w*h).
func (b *Bitmap) UpdateRGBA(w, h int, pix []byte) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.img.Scene != nil {
		return
	}
	b.keepPixels()
	if w == b.img.W && h == b.img.H && b.img.Surface == nil {
		b.img.Pix = pix
		b.img.Changed()
	} else {
		b.img = scene.NewImageRGBA(w, h, pix)
		b.w, b.h = w, h
		b.levels = nil
	}
}

// ReleasePixels drops CPU pixel memory for bitmaps that can be re-decoded or
// re-converted on demand while keeping GPU textures alive.
func (b *Bitmap) ReleasePixels() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.img.Scene != nil || b.img.Surface != nil {
		return
	}
	if b.remake == nil {
		var img image.Image
		if b.source != nil {
			img = b.source()
		}
		if img == nil {
			return
		}
		b.remake = func() (*scene.Image, error) { return scene.NewImage(img), nil }
		b.source = nil
	}
	b.release()
}

func (b *Bitmap) release() {
	b.released = true
	b.img.Restore = func() []byte {
		s, err := b.remake()
		if err != nil {
			return nil
		}
		return s.Pix
	}
	b.img.Dropped = func() { b.img.Pix = nil }
	b.img.Pix = nil
	for i, lvl := range b.levels {
		lvl.Restore, lvl.Dropped = b.levelPix(i), func() { lvl.Pix = nil }
		lvl.Pix = nil
	}
}

// ReleasePixelsWith drops the CPU pixels of the bitmap as ReleasePixels does,
// and calls restore to reconstruct them on demand when a renderer needs them.
// An image larger than the bitmap is shrunk to its size; errors, nil, smaller
// or mismatched-aspect images yield no pixels for that draw.
func (b *Bitmap) ReleasePixelsWith(restore func() (image.Image, error)) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.img.Scene != nil || b.img.Surface != nil || b.kept || restore == nil {
		return
	}
	w, h := b.w, b.h
	b.remake = func() (*scene.Image, error) {
		img, err := restore()
		if err != nil {
			return nil, err
		}
		if img == nil {
			return nil, errNoRestore
		}
		return fitRestored(scene.NewImage(img), w, h)
	}
	b.source = nil
	b.release()
}

var errNoRestore = errors.New("haruhikage: ReleasePixelsWith's restore returned no image")

func fitRestored(s *scene.Image, w, h int) (*scene.Image, error) {
	if s.W == w && s.H == h {
		return s, nil
	}
	diff := s.W*h - s.H*w
	if diff < 0 {
		diff = -diff
	}
	if s.W < w || s.H < h || diff > max(s.W, s.H) {
		return nil, fmt.Errorf("haruhikage: ReleasePixelsWith's restore made a %d×%d image for a %d×%d bitmap", s.W, s.H, w, h)
	}
	return shrinkTo(s, w, h), nil
}

func (b *Bitmap) levelPix(i int) func() []byte {
	return func() []byte {
		s, err := b.remake()
		if err != nil {
			return nil
		}
		for range i + 1 {
			s = halve(s)
		}
		return s.Pix
	}
}

func (b *Bitmap) keepPixels() {
	b.remake, b.source, b.kept = nil, nil, true
	if b.released {
		b.released = false
		b.img.Restore, b.img.Dropped = nil, nil
		for _, lvl := range b.levels {
			lvl.Restore, lvl.Dropped = nil, nil
		}
	}
	b.fresh = 0
}

// WarmMipmaps precomputes downscaled mipmap levels so parallel workers never
// stall building mipmaps lazily on first draw.
func (b *Bitmap) WarmMipmaps() {
	if b == nil {
		return
	}
	b.smaller(float32(max(b.w, b.h)))
}

func (b *Bitmap) smaller(shrink float32) *scene.Image {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.img.Scene != nil || b.img.Surface != nil || shrink < 2 {
		return b.img
	}
	k := int(math.Log2(float64(shrink)))
	img := b.img
	for i := range k {
		switch {
		case i == len(b.levels):
			if img.W < 2 && img.H < 2 {
				return img
			}
			lvl := halve(img)
			if b.released {
				lvl.Restore, lvl.Dropped = b.levelPix(i), func() { lvl.Pix = nil }
				img.Pix = nil
			}
			b.levels = append(b.levels, lvl)
		case i >= b.fresh:
			if lvl := b.levels[i]; lvl.Pix == nil {
				lvl.Pix = make([]byte, 4*lvl.W*lvl.H)
			}
			halveInto(b.levels[i], img)
			b.levels[i].Changed()
		}
		b.fresh = max(b.fresh, i+1)
		img = b.levels[i]
	}
	return img
}

// YUVImage is a 4:2:0 Y'CbCr video frame for GPU-native upload via Bitmap.UpdateYUV.
type YUVImage struct {
	Format        YUVFormat
	Width, Height int
	Planes        [3][]byte
	Strides       [3]int
	Matrix        YUVMatrix
	FullRange     bool
}

// YUVFormat describes the plane layout of a YUVImage.
type YUVFormat uint8

const (
	NV12 YUVFormat = iota
	I420
)

// YUVMatrix selects the Y'CbCr-to-RGB color matrix.
type YUVMatrix uint8

const (
	BT601 YUVMatrix = iota
	BT709
	BT2020
)

// UpdateYUV updates b with a 4:2:0 YUV frame for direct GPU sampling without CPU conversion.
func (b *Bitmap) UpdateYUV(img *YUVImage) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.img.Scene != nil {
		return
	}
	s := img.surface(&b.chroma)
	w, h := img.Width, img.Height
	b.keepPixels()
	sim := b.img
	if sim.W != w || sim.H != h || sim.Surface == nil {
		sim = scene.NewImageRGBA(w, h, nil)
		b.img, b.w, b.h, b.levels = sim, w, h, nil
	}
	sim.Surface = s
	if sim.Pix != nil {
		b.videoPix = sim.Pix
	}
	sim.Pix, sim.Dropped = nil, nil
	sim.Restore = func() []byte {
		b.videoPix = s.RGBA(b.videoPix, w, h)
		return b.videoPix
	}
	sim.Changed()
}

func (img *YUVImage) surface(chroma *[]byte) *scene.Surface {
	w, h := img.Width, img.Height
	if w <= 0 || h <= 0 {
		panic(fmt.Sprintf("haruhikage: a YUVImage of %d×%d", w, h))
	}
	if img.Matrix > BT2020 {
		panic(fmt.Sprintf("haruhikage: a YUVImage of matrix %d", img.Matrix))
	}
	cw, ch := (w+1)/2, (h+1)/2
	img.plane(0, w, h)
	s := &scene.Surface{Format: scene.SurfaceNV12, Matrix: scene.YUVMatrix(img.Matrix)}
	if img.FullRange {
		s.Matrix += scene.FullRange
	}
	s.Planes[0] = scene.Plane{Pix: img.Planes[0], Stride: img.Strides[0]}
	switch img.Format {
	case NV12:
		img.plane(1, 2*cw, ch)
		if img.Strides[1]%2 != 0 {
			panic(fmt.Sprintf("haruhikage: NV12 chroma stride %d is odd", img.Strides[1]))
		}
		s.Planes[1] = scene.Plane{Pix: img.Planes[1], Stride: img.Strides[1]}
	case I420:
		img.plane(1, cw, ch)
		img.plane(2, cw, ch)
		if n := 2 * cw * ch; cap(*chroma) < n {
			*chroma = make([]byte, n)
		}
		c := (*chroma)[:2*cw*ch]
		for y := range ch {
			interleave(c[2*cw*y:][:2*cw], img.Planes[1][img.Strides[1]*y:][:cw], img.Planes[2][img.Strides[2]*y:][:cw])
		}
		s.Planes[1] = scene.Plane{Pix: c, Stride: 2 * cw}
	default:
		panic(fmt.Sprintf("haruhikage: unknown YUVImage format %d", img.Format))
	}
	return s
}

func (img *YUVImage) plane(i, w, h int) {
	stride := img.Strides[i]
	if stride < w || len(img.Planes[i]) < stride*(h-1)+w {
		panic(fmt.Sprintf("haruhikage: YUV plane %d too small (%d bytes, stride %d, %dx%d)", i, len(img.Planes[i]), stride, w, h))
	}
}

func interleave(dst, u, v []byte) {
	x := 0
	for ; x+4 <= len(u); x += 4 {
		binary.LittleEndian.PutUint64(dst[2*x:], uint64(u[x])|uint64(v[x])<<8|uint64(u[x+1])<<16|uint64(v[x+1])<<24|
			uint64(u[x+2])<<32|uint64(v[x+2])<<40|uint64(u[x+3])<<48|uint64(v[x+3])<<56)
	}
	for ; x < len(u); x++ {
		dst[2*x], dst[2*x+1] = u[x], v[x]
	}
}

// SVG is a parsed vector image that renders sharply at any scale.
type SVG struct {
	doc  *svg.Doc
	id   uint64
	w, h float32
	dark bool
}

func (*SVG) imageSource() {}

var lastSVG atomic.Uint64

// ParseSVG parses an SVG document.
func ParseSVG(data []byte) (*SVG, error) {
	d, err := svg.Parse(data)
	if err != nil {
		return nil, err
	}
	w, h := d.Size()
	return &SVG{doc: d, id: lastSVG.Add(1), w: float32(w), h: float32(h)}, nil
}

// MustParseSVG parses an SVG document and panics on error.
func MustParseSVG(data []byte) *SVG {
	s, err := ParseSVG(data)
	if err != nil {
		panic("haruhikage: " + err.Error())
	}
	return s
}

// WithDark returns a shallow copy of s rendered in the dark or light color scheme.
func (s *SVG) WithDark(dark bool) *SVG {
	if s == nil {
		return nil
	}
	c := *s
	c.dark = dark
	return &c
}

// Size returns the intrinsic size of the SVG in DIPs.
func (s *SVG) Size() (w, h float32) {
	if s == nil {
		return 0, 0
	}
	return s.w, s.h
}

// Unsupported lists SVG features present in s that are ignored during rendering.
func (s *SVG) Unsupported() []string {
	if s == nil {
		return nil
	}
	return s.doc.Unsupported()
}

// Image rasterizes s into a w×h RGBA image.
func (s *SVG) Image(w, h int, current color.Color) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, max(w, 0), max(h, 0)))
	if s == nil || w <= 0 || h <= 0 {
		return img
	}
	cur := color.NRGBA{A: 255}
	if current != nil {
		cur = color.NRGBAModel.Convert(current).(color.NRGBA)
	}
	s.doc.Draw(img, s.options(cur, s.dark && s.doc.UsesColorScheme(), text.Shared()))
	return img
}

func (s *SVG) options(current color.NRGBA, dark bool, sys *text.System) svg.Options {
	return svg.Options{Current: current, Dark: dark && s.doc.UsesColorScheme(), Fonts: svgFonts{sys}}
}

type svgFonts struct{ sys *text.System }

func (f svgFonts) line(s string, font svg.Font) *text.Line {
	l := f.sys.Shape(text.Params{Text: s, NoWrap: true, KeepSpaces: true, Style: text.Style{
		Family: font.Family, Size: float32(font.Size), Weight: font.Weight, Italic: font.Italic, LetterSpacing: float32(font.LetterSpacing),
	}})
	if len(l.Lines) == 0 {
		return nil
	}
	return &l.Lines[0]
}

func (f svgFonts) Measure(s string, font svg.Font) (advance, ascent, descent float64) {
	line := f.line(s, font)
	if line == nil {
		return 0, 0, 0
	}
	for _, g := range line.Glyphs {
		advance += float64(g.Advance)
	}
	return advance, float64(line.Ascent), float64(line.Descent)
}

func (f svgFonts) Rasterize(s string, font svg.Font, x, stroke float64) svg.Bitmap {
	line := f.line(s, font)
	if line == nil {
		return svg.Bitmap{}
	}
	type glyph struct {
		r   image.Rectangle
		pix []byte
	}
	var glyphs []glyph
	var bounds image.Rectangle
	for _, g := range line.Glyphs {
		if g.Object || g.Font == nil {
			continue
		}
		pen := x + float64(line.X+g.X)
		ix := math.Floor(pen)
		left, top, w, h, pix := f.sys.GlyphBitmap(g.Font, g.ID, 1, float32(pen-ix), float32(stroke))
		if w <= 0 || h <= 0 {
			continue
		}
		dy := int(math.Round(float64(g.Y - line.Baseline)))
		r := image.Rect(int(ix)+left, top+dy, int(ix)+left+w, top+dy+h)
		glyphs = append(glyphs, glyph{r, pix})
		bounds = bounds.Union(r)
	}
	if bounds.Empty() {
		return svg.Bitmap{}
	}
	bw, bh := bounds.Dx(), bounds.Dy()
	out := make([]byte, bw*bh)
	for _, g := range glyphs {
		gw := g.r.Dx()
		ox, oy := g.r.Min.X-bounds.Min.X, g.r.Min.Y-bounds.Min.Y
		for row := range g.r.Dy() {
			dst := out[(oy+row)*bw+ox:]
			src := g.pix[row*gw : (row+1)*gw]
			for col, a := range src {
				if a > dst[col] {
					dst[col] = a
				}
			}
		}
	}
	return svg.Bitmap{Left: bounds.Min.X, Top: bounds.Min.Y, W: bw, H: bh, Pix: out}
}

func weakImage(img image.Image) func() image.Image {
	switch m := img.(type) {
	case *image.RGBA:
		return weakOf(m)
	case *image.NRGBA:
		return weakOf(m)
	case *image.RGBA64:
		return weakOf(m)
	case *image.NRGBA64:
		return weakOf(m)
	case *image.Gray:
		return weakOf(m)
	case *image.Gray16:
		return weakOf(m)
	case *image.Alpha:
		return weakOf(m)
	case *image.Alpha16:
		return weakOf(m)
	case *image.CMYK:
		return weakOf(m)
	case *image.Paletted:
		return weakOf(m)
	case *image.YCbCr:
		return weakOf(m)
	case *image.NYCbCrA:
		return weakOf(m)
	}
	return nil
}

func weakOf[T any, P interface {
	*T
	image.Image
}](m P) func() image.Image {
	w := weak.Make((*T)(m))
	return func() image.Image {
		if p := w.Value(); p != nil {
			return P(p)
		}
		return nil
	}
}

func decodeImage(data []byte) (*scene.Image, error) {
	if pngTooShort(data) {
		return nil, png.FormatError("not enough pixel data")
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	s := scene.NewImage(img)
	if o := exifOrientation(data); o > 1 {
		s = orient(s, o)
	}
	return s, nil
}

const maxDeflateRatio = 1032

func pngTooShort(data []byte) bool {
	if len(data) < 29 ||
		string(data[:8]) != "\x89PNG\r\n\x1a\n" ||
		binary.BigEndian.Uint32(data[8:12]) != 13 ||
		string(data[12:16]) != "IHDR" {
		return false
	}
	w := uint64(binary.BigEndian.Uint32(data[16:20]))
	h := uint64(binary.BigEndian.Uint32(data[20:24]))
	depth := uint64(max(data[24], 1))
	channels := uint64(1)
	switch data[25] {
	case 2:
		channels = 3
	case 4:
		channels = 2
	case 6:
		channels = 4
	}
	bits := channels * depth
	most := (uint64(len(data))*maxDeflateRatio + 64) * 8
	return w*h > most/bits
}

func shrinkImage(s *scene.Image, maxSide int) *scene.Image {
	if maxSide <= 0 || (s.W <= maxSide && s.H <= maxSide) {
		return s
	}
	w, h := maxSide, maxSide
	if s.W > s.H {
		h = max(s.H*maxSide/s.W, 1)
	} else {
		w = max(s.W*maxSide/s.H, 1)
	}
	return shrinkTo(s, w, h)
}

func shrinkTo(s *scene.Image, w, h int) *scene.Image {
	out := make([]byte, 4*w*h)
	for y := range h {
		y0, y1 := y*s.H/h, max((y+1)*s.H/h, y*s.H/h+1)
		for x := range w {
			x0, x1 := x*s.W/w, max((x+1)*s.W/w, x*s.W/w+1)
			var sum [4]int
			for sy := y0; sy < y1; sy++ {
				row := s.Pix[sy*s.W*4:]
				for sx := x0; sx < x1; sx++ {
					for k := range 4 {
						sum[k] += int(row[sx*4+k])
					}
				}
			}
			n := (x1 - x0) * (y1 - y0)
			for k := range 4 {
				out[(y*w+x)*4+k] = byte((sum[k] + n/2) / n)
			}
		}
	}
	return scene.NewImageRGBA(w, h, out)
}

func halve(img *scene.Image) *scene.Image {
	w, h := max(1, (img.W+1)/2), max(1, (img.H+1)/2)
	out := scene.NewImageRGBA(w, h, make([]byte, 4*w*h))
	halveInto(out, img)
	return out
}

func halveInto(dst, img *scene.Image) {
	w, h := dst.W, dst.H
	out := dst.Pix
	src, stride := img.Pixels(), 4*img.W
	if len(src) < stride*img.H || len(out) < 4*w*h {
		return
	}
	for y := range h {
		y0, y1 := 2*y, min(2*y+1, img.H-1)
		r0, r1 := src[y0*stride:], src[y1*stride:]
		o := out[4*w*y:]
		for x := range w {
			x0, x1 := 4*2*x, 4*min(2*x+1, img.W-1)
			for c := range 4 {
				o[4*x+c] = uint8((uint32(r0[x0+c]) + uint32(r0[x1+c]) + uint32(r1[x0+c]) + uint32(r1[x1+c]) + 2) / 4)
			}
		}
	}
}

func exifOrientation(jpg []byte) int {
	if len(jpg) < 4 || jpg[0] != 0xff || jpg[1] != 0xd8 {
		return 0
	}
	for i := 2; i+4 <= len(jpg); {
		if jpg[i] != 0xff {
			return 0
		}
		marker, size := jpg[i+1], int(binary.BigEndian.Uint16(jpg[i+2:]))
		if marker == 0xda || size < 2 || i+2+size > len(jpg) {
			return 0
		}
		seg := jpg[i+4 : i+2+size]
		if marker == 0xe1 && len(seg) > 14 && string(seg[:6]) == "Exif\x00\x00" {
			return tiffOrientation(seg[6:])
		}
		i += 2 + size
	}
	return 0
}

func tiffOrientation(t []byte) int {
	var bo binary.ByteOrder
	switch string(t[:2]) {
	case "II":
		bo = binary.LittleEndian
	case "MM":
		bo = binary.BigEndian
	default:
		return 0
	}
	ifd := int(bo.Uint32(t[4:]))
	if ifd < 8 || ifd+2 > len(t) {
		return 0
	}
	n := int(bo.Uint16(t[ifd:]))
	for e := ifd + 2; e+12 <= len(t) && n > 0; e, n = e+12, n-1 {
		if bo.Uint16(t[e:]) == 0x0112 && bo.Uint16(t[e+2:]) == 3 {
			if o := int(bo.Uint16(t[e+8:])); o >= 1 && o <= 8 {
				return o
			}
			return 0
		}
	}
	return 0
}

func orient(img *scene.Image, o int) *scene.Image {
	w, h := img.W, img.H
	dw, dh := w, h
	if o >= 5 {
		dw, dh = h, w
	}
	out := make([]byte, 4*dw*dh)
	for y := range dh {
		for x := range dw {
			var sx, sy int
			switch o {
			case 2:
				sx, sy = w-1-x, y
			case 3:
				sx, sy = w-1-x, h-1-y
			case 4:
				sx, sy = x, h-1-y
			case 5:
				sx, sy = y, x
			case 6:
				sx, sy = y, h-1-x
			case 7:
				sx, sy = w-1-y, h-1-x
			case 8:
				sx, sy = w-1-y, x
			default:
				sx, sy = x, y
			}
			copy(out[4*(y*dw+x):4*(y*dw+x)+4], img.Pix[4*(sy*w+sx):])
		}
	}
	return scene.NewImageRGBA(dw, dh, out)
}

func fitIn(box geom.Rect, w, h float32, fit Fit) geom.Rect {
	if w <= 0 || h <= 0 || fit == FillBox {
		return box
	}
	scale := float32(1)
	switch fit {
	case Contain:
		scale = min(box.W/w, box.H/h)
	case Cover:
		scale = max(box.W/w, box.H/h)
	case ScaleDown:
		scale = min(box.W/w, box.H/h, 1)
	}
	w, h = w*scale, h*scale
	return geom.Rect{box.X + (box.W-w)/2, box.Y + (box.H-h)/2, w, h}
}
