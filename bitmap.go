package haruhikage

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif" // DecodeBitmap
	"image/jpeg"  // DecodeBitmap
	"image/png"   // DecodeBitmap
	"io"
	"math"
	"sync"
	"sync/atomic"
	"weak"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/svg"
	"github.com/AnonTokyoLabs/haruhikage/internal/text"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
	_ "golang.org/x/image/bmp"  // DecodeBitmap
	_ "golang.org/x/image/webp" // DecodeBitmap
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
	if pngTooShort(data) {
		return nil, png.FormatError("not enough pixel data")
	}
	img, err := decodeRegistered(data)
	if err != nil {
		return nil, err
	}
	// Shrunk before it is turned upright, and never whole in RGBA, which for
	// a photo takes several times what its decoder made.
	s := shrinkDecoded(img, maxSide)
	if o := exifOrientation(data); o > 1 {
		s = orient(s, o)
	}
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

// maxBitmapPixels caps the decoded dimensions of DecodeBitmap and
// DecodeBitmapScaled at 64 Mi pixels (256 MiB in RGBA).
const maxBitmapPixels = 64 << 20

// decodeRegistered decodes data in a format registered with package image, in
// the colors it has. golang.org/x/image/webp gives the planes of a WebP with
// losses as it keeps them, from 16 to 235 and 240, in the types of package
// image, whose planes go from 0 to 255: its white would show gray
// (golang/go#40173). Another decoder's RGBA is left as it is.
func decodeRegistered(data []byte) (image.Image, error) {
	if err := checkBitmapConfig(data); err != nil {
		return nil, err
	}
	img, format, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if format == "webp" {
		switch m := img.(type) {
		case *image.YCbCr:
			widenPlanes(m)
		case *image.NYCbCrA:
			widenPlanes(&m.YCbCr)
		}
	}
	return img, nil
}

// widenPlanes stretches m's planes, just decoded and nobody else's, from the
// range of video, 16 to 235 and for the colors 240, to 0 to 255.
func widenPlanes(m *image.YCbCr) {
	var luma, chroma [256]byte
	for i := range 256 {
		luma[i] = byte(max(0, min(math.Round(float64(i-16)*255/219), 255)))
		chroma[i] = byte(max(0, min(math.Round(128+float64(i-128)*255/224), 255)))
	}
	for i, v := range m.Y {
		m.Y[i] = luma[v]
	}
	for i, v := range m.Cb {
		m.Cb[i] = chroma[v]
	}
	for i, v := range m.Cr {
		m.Cr[i] = chroma[v]
	}
}

func decodeImage(data []byte) (*scene.Image, error) {
	if pngTooShort(data) {
		return nil, png.FormatError("not enough pixel data")
	}
	img, err := decodeRegistered(data)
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

// checkBitmapConfig reads the image header without allocating pixel buffers
// and refuses images over maxBitmapPixels or files too short to hold the
// pixel data their header claims.
func checkBitmapConfig(data []byte) error {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil
	}
	if cfg.Width < 0 || cfg.Height < 0 ||
		uint64(cfg.Width) > maxBitmapPixels || uint64(cfg.Height) > maxBitmapPixels ||
		uint64(cfg.Width)*uint64(cfg.Height) > maxBitmapPixels {
		return fmt.Errorf("haruhikage: %d×%d pixels is too many", cfg.Width, cfg.Height)
	}
	switch format {
	case "jpeg":
		if jpegTooShort(data) {
			return jpeg.FormatError("not enough pixel data")
		}
	case "gif":
		if gifTooShort(data) {
			return errors.New("gif: not enough image data")
		}
	case "bmp":
		if bmpTooShort(data) {
			return io.ErrUnexpectedEOF
		}
	case "webp":
		if webpTooShort(data, cfg.Width, cfg.Height) {
			return io.ErrUnexpectedEOF
		}
	}
	return nil
}

// jpegTooShort reports whether a JPEG's first scan (baseline, extended
// sequential, or progressive DC) needs more 8×8 blocks than all the bytes
// after its SOS header could hold at the minimum of 1 bit per block.
func jpegTooShort(data []byte) bool {
	if len(data) < 2 || data[0] != 0xff || data[1] != 0xd8 {
		return false
	}
	type comp struct {
		id   byte
		h, v int
	}
	var (
		comps       [4]comp
		nComp       int
		w, h        int
		maxH, maxV  int
		sawSOF      bool
		progressive bool
	)
	for i := 2; i < len(data); {
		for i < len(data) && data[i] != 0xff {
			i++
		}
		for i < len(data) && data[i] == 0xff {
			i++
		}
		if i >= len(data) {
			return false
		}
		marker := data[i]
		i++
		if marker == 0x00 || (marker >= 0xd0 && marker <= 0xd7) || marker == 0x01 {
			continue
		}
		if marker == 0xd9 {
			return false
		}
		if i+2 > len(data) {
			return false
		}
		segLen := int(binary.BigEndian.Uint16(data[i:]))
		if segLen < 2 || i+segLen > len(data) {
			return false
		}
		seg := data[i+2 : i+segLen]
		i += segLen

		switch marker {
		case 0xc0, 0xc1, 0xc2: // SOF0, SOF1, SOF2
			if sawSOF || len(seg) < 6 {
				return false
			}
			nComp = int(seg[5])
			if (nComp != 1 && nComp != 3 && nComp != 4) || len(seg) != 6+3*nComp {
				return false
			}
			h = int(binary.BigEndian.Uint16(seg[1:3]))
			w = int(binary.BigEndian.Uint16(seg[3:5]))
			if w == 0 || h == 0 {
				return false
			}
			progressive = marker == 0xc2
			maxH, maxV = 0, 0
			for c := range nComp {
				hv := seg[7+3*c]
				ch, cv := int(hv>>4), int(hv&0x0f)
				if ch < 1 || ch > 4 || cv < 1 || cv > 4 {
					return false
				}
				if nComp == 1 {
					ch, cv = 1, 1
				}
				comps[c] = comp{id: seg[6+3*c], h: ch, v: cv}
				maxH, maxV = max(maxH, ch), max(maxV, cv)
			}
			sawSOF = true
		case 0xda: // SOS
			if !sawSOF || len(seg) < 4 {
				return false
			}
			scanComps := int(seg[0])
			if scanComps < 1 || scanComps > nComp || len(seg) != 4+2*scanComps {
				return false
			}
			if progressive && seg[1+2*scanComps] != 0 {
				// Progressive AC scans can skip up to 32767 blocks per EOBRUN.
				return false
			}
			mxx := (w + 8*maxH - 1) / (8 * maxH)
			myy := (h + 8*maxV - 1) / (8 * maxV)
			var blocks uint64
			if scanComps == 1 {
				cs := seg[1]
				found := false
				for c := range nComp {
					if comps[c].id == cs {
						bx := min(mxx*comps[c].h, (w+7)/8)
						by := min(myy*comps[c].v, (h+7)/8)
						blocks = uint64(bx) * uint64(by)
						found = true
						break
					}
				}
				if !found {
					return false
				}
			} else {
				totalHV := 0
				for k := range scanComps {
					cs := seg[1+2*k]
					found := false
					for c := range nComp {
						if comps[c].id == cs {
							totalHV += comps[c].h * comps[c].v
							found = true
							break
						}
					}
					if !found {
						return false
					}
				}
				blocks = uint64(mxx) * uint64(myy) * uint64(totalHV)
			}
			rem := uint64(len(data) - i)
			return blocks > 64 && (blocks-65)/8 >= rem
		}
	}
	return false
}

// maxGIFLZWRatio is the most pixels per byte a 12-bit GIF LZW stream can
// emit: at most 4096 pixels per 12-bit code (341.33 pixels/bit = 2731/byte).
const maxGIFLZWRatio = 2736

// gifTooShort reports whether a GIF's first frame claims more pixels than
// all the bytes after its image descriptor could expand to via LZW.
func gifTooShort(data []byte) bool {
	if len(data) < 13 || (string(data[:6]) != "GIF87a" && string(data[:6]) != "GIF89a") {
		return false
	}
	i := 13
	if data[10]&0x80 != 0 {
		i += 3 << (data[10]&7 + 1)
	}
	for i < len(data) {
		switch data[i] {
		case 0x21: // extension: label, then sub-blocks
			i += 2
			for i < len(data) {
				n := int(data[i])
				i++
				if n == 0 {
					break
				}
				i += n
			}
		case 0x2c: // image descriptor
			if i+10 > len(data) {
				return false
			}
			fw := uint64(binary.LittleEndian.Uint16(data[i+5:]))
			fh := uint64(binary.LittleEndian.Uint16(data[i+7:]))
			flags := data[i+9]
			i += 10
			if flags&0x80 != 0 {
				i += 3 << (flags&7 + 1)
			}
			var rem uint64
			if i+1 < len(data) {
				rem = uint64(len(data) - (i + 1))
			}
			pixels := fw * fh
			return pixels > 4096 && (pixels-4097)/maxGIFLZWRatio >= rem
		default:
			return false
		}
	}
	return false
}

// bmpTooShort reports whether an uncompressed BMP's header claims more
// pixel bytes than the file contains.
func bmpTooShort(data []byte) bool {
	if len(data) < 54 || data[0] != 'B' || data[1] != 'M' {
		return false
	}
	offset := uint64(binary.LittleEndian.Uint32(data[10:14]))
	infoLen := binary.LittleEndian.Uint32(data[14:18])
	if infoLen != 40 && infoLen != 108 && infoLen != 124 {
		return false
	}
	w := int64(int32(binary.LittleEndian.Uint32(data[18:22])))
	h := int64(int32(binary.LittleEndian.Uint32(data[22:26])))
	if h < 0 {
		h = -h
	}
	if w <= 0 || h <= 0 {
		return false
	}
	bpp := uint64(binary.LittleEndian.Uint16(data[28:30]))
	compression := binary.LittleEndian.Uint32(data[30:34])
	if bpp == 0 || (compression != 0 && compression != 3) {
		return false
	}
	rowBytes := ((uint64(w)*bpp + 7) / 8 + 3) &^ 3
	if uint64(len(data)) < offset {
		return true
	}
	avail := uint64(len(data)) - offset
	return avail/rowBytes < uint64(h)
}

// webpTooShort reports whether a WebP has an uncompressed ALPH chunk
// whose canvas needs more alpha bytes than the file contains.
func webpTooShort(data []byte, w, h int) bool {
	if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WEBP" {
		return false
	}
	for i := 12; i+8 <= len(data); {
		id := string(data[i : i+4])
		n := uint64(binary.LittleEndian.Uint32(data[i+4 : i+8]))
		start := i + 8
		if id == "ALPH" {
			if start >= len(data) || data[start]&0x03 != 0 {
				return false
			}
			return uint64(len(data)-(start+1)) < uint64(w)*uint64(h)
		}
		step := n + (n & 1)
		if step > uint64(len(data)-start) {
			return false
		}
		i = start + int(step)
	}
	return false
}

func shrinkImage(s *scene.Image, maxSide int) *scene.Image {
	w, h := shrunkSize(s.W, s.H, maxSide)
	if w == s.W && h == s.H {
		return s
	}
	return shrinkTo(s, w, h)
}

// shrunkSize is w×h shrunk to no more than maxSide on either side.
func shrunkSize(w, h, maxSide int) (int, int) {
	switch {
	case maxSide <= 0 || w <= maxSide && h <= maxSide:
		return w, h
	case w > h:
		return maxSide, max(h*maxSide/w, 1)
	}
	return max(w*maxSide/h, 1), maxSide
}

// shrinkDecoded is shrinkImage(scene.NewImage(img), maxSide), converting only
// the rows of img that one row of the result covers at a time.
func shrinkDecoded(img image.Image, maxSide int) *scene.Image {
	b := img.Bounds()
	w, h := shrunkSize(b.Dx(), b.Dy(), maxSide)
	if w == b.Dx() && h == b.Dy() {
		return scene.NewImage(img)
	}
	if _, ok := img.(*image.RGBA); ok {
		return shrinkTo(scene.NewImage(img), w, h)
	}
	out := make([]byte, 4*w*h)
	rows := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()/h+1))
	for y := range h {
		y0, y1 := shrinkSpan(y, h, b.Dy())
		draw.Draw(rows, image.Rect(0, 0, b.Dx(), y1-y0), img, image.Pt(b.Min.X, b.Min.Y+y0), draw.Src)
		shrinkRow(out[4*w*y:4*w*(y+1)], rows.Pix, b.Dx(), y1-y0)
	}
	return scene.NewImageRGBA(w, h, out)
}

func shrinkTo(s *scene.Image, w, h int) *scene.Image {
	out := make([]byte, 4*w*h)
	for y := range h {
		y0, y1 := shrinkSpan(y, h, s.H)
		shrinkRow(out[4*w*y:4*w*(y+1)], s.Pix[4*s.W*y0:], s.W, y1-y0)
	}
	return scene.NewImageRGBA(w, h, out)
}

func shrinkSpan(i, n, size int) (from, to int) {
	from = i * size / n
	return from, max((i+1)*size/n, from+1)
}

func shrinkRow(out, pix []byte, width, rows int) {
	w := len(out) / 4
	for x := range w {
		x0, x1 := shrinkSpan(x, w, width)
		var sum [4]int
		for sy := range rows {
			row := pix[sy*width*4:]
			for sx := x0; sx < x1; sx++ {
				for k := range 4 {
					sum[k] += int(row[sx*4+k])
				}
			}
		}
		n := (x1 - x0) * rows
		for k := range 4 {
			out[x*4+k] = byte((sum[k] + n/2) / n)
		}
	}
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
		// Load both horizontal neighbors at once. Each 16-bit lane
		// accumulates a single channel without carries into the next.
		for x := range img.W / 2 {
			a := binary.LittleEndian.Uint64(r0[8*x:])
			b := binary.LittleEndian.Uint64(r1[8*x:])
			const mask = 0x00ff00ff00ff00ff
			rb := (a & mask) + (b & mask)
			ga := ((a >> 8) & mask) + ((b >> 8) & mask)
			rb = ((rb + (rb >> 32) + 0x20002) >> 2) & 0xff00ff
			ga = ((ga + (ga >> 32) + 0x20002) >> 2) & 0xff00ff
			binary.LittleEndian.PutUint32(o[4*x:], uint32(rb|ga<<8))
		}
		if img.W%2 != 0 {
			for c := range 4 {
				o[4*(w-1)+c] = byte((uint16(r0[stride-4+c]) + uint16(r1[stride-4+c]) + 1) / 2)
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
