package haruhikage

import (
	"bytes"
	"compress/flate"
	"compress/zlib"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"image"
	"image/jpeg"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage/internal/encode"
	"github.com/AnonTokyoLabs/haruhikage/internal/raster"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// Images renders the composition's frames into image files named by
// pattern, a path with a verb of fmt for the frame's number, as
// "frames/%04d.png": PNGs, with the alpha of a Transparent composition,
// or JPEGs (.jpg, .jpeg) of Options.Quality. The directory is made if
// need be. Files are encoded on as many cores as there are, while the
// next frames draw.
func Images(ctx context.Context, comp Composition, pattern string, o Options) error {
	if err := comp.validate(); err != nil {
		return err
	}
	if n := strings.Count(strings.ReplaceAll(pattern, "%%", ""), "%"); n != 1 {
		return errors.New("haruhikage: name the frames' files with one verb for their number, as frame-%04d.png")
	}
	jpg := false
	switch strings.ToLower(filepath.Ext(pattern)) {
	case ".png":
	case ".jpg", ".jpeg":
		jpg = true
	default:
		return fmt.Errorf("haruhikage: no image format for %q: name .png or .jpg files", filepath.Ext(pattern))
	}
	quality := o.Quality
	if quality == 0 {
		quality = 90
	}
	if quality < 1 || quality > 100 {
		return errors.New("haruhikage: Quality is between 1 and 100")
	}
	if dir := filepath.Dir(fmt.Sprintf(pattern, 0)); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return run(ctx, comp, o, func(*session, drawer) (encode.Sink, error) {
		return newImageSink(pattern, comp.Width, comp.Height, jpg, quality, comp.Transparent && !jpg), nil
	})
}

// imageSink encodes frames into files on workers of its own.
type imageSink struct {
	pattern string
	w, h    int
	jpg     bool
	quality int
	alpha   bool

	jobs chan imageJob
	stop sync.Once
	wg   sync.WaitGroup
	free sync.Pool
	mu   sync.Mutex
	err  error
}

type imageJob struct {
	i   int
	pix *[]byte
}

func newImageSink(pattern string, w, h int, jpg bool, quality int, alpha bool) *imageSink {
	s := &imageSink{pattern: pattern, w: w, h: h, jpg: jpg, quality: quality, alpha: alpha}
	workers := max(runtime.GOMAXPROCS(0), 1)
	s.jobs = make(chan imageJob, workers)
	for range workers {
		s.wg.Add(1)
		go s.work()
	}
	return s
}

func (s *imageSink) Frame(i int, pix []byte) error {
	if err := s.failed(); err != nil {
		return err
	}
	buf, _ := s.free.Get().(*[]byte)
	if buf == nil {
		b := make([]byte, len(pix))
		buf = &b
	}
	copy(*buf, pix)
	s.jobs <- imageJob{i, buf}
	return nil
}

func (s *imageSink) failed() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.err
}

type imageWorkerScratch struct {
	row  []byte
	idat bytes.Buffer
	out  bytes.Buffer
	zw   *zlib.Writer
	rgba *image.RGBA
}

func (s *imageSink) work() {
	defer s.wg.Done()
	var sc imageWorkerScratch
	for j := range s.jobs {
		if s.failed() == nil {
			if err := s.write(j.i, *j.pix, &sc); err != nil {
				s.mu.Lock()
				if s.err == nil {
					s.err = err
				}
				s.mu.Unlock()
			}
		}
		s.free.Put(j.pix)
	}
}

var pngSignature = [8]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}

func writePNGChunk(dst *bytes.Buffer, typ [4]byte, data []byte) {
	var hdr [8]byte
	binary.BigEndian.PutUint32(hdr[0:4], uint32(len(data)))
	copy(hdr[4:8], typ[:])
	dst.Write(hdr[:])
	if len(data) > 0 {
		dst.Write(data)
	}
	crc := crc32.Update(0, crc32.IEEETable, typ[:])
	if len(data) > 0 {
		crc = crc32.Update(crc, crc32.IEEETable, data)
	}
	var tail [4]byte
	binary.BigEndian.PutUint32(tail[:], crc)
	dst.Write(tail[:])
}

// encodeFastPNG encodes BGRA pixels directly into a standard lossless PNG
// using a single-pass Sub row filter and reusable BestSpeed zlib state,
// avoiding stdlib image/png's 5-filter brute-force search and full-frame
// intermediate RGBA allocations.
func encodeFastPNG(sc *imageWorkerScratch, w, h int, alpha bool, pix []byte) error {
	bpp := 3
	colorType := byte(2) // RGB
	if alpha {
		bpp = 4
		colorType = 6 // RGBA
	}
	rowBytes := 1 + w*bpp
	if cap(sc.row) < rowBytes {
		sc.row = make([]byte, rowBytes)
	}
	row := sc.row[:rowBytes]
	row[0] = 1 // PNG FilterSub

	sc.idat.Reset()
	if sc.zw == nil {
		zw, err := zlib.NewWriterLevel(&sc.idat, flate.BestSpeed)
		if err != nil {
			return err
		}
		sc.zw = zw
	} else {
		sc.zw.Reset(&sc.idat)
	}

	stride := w * 4
	out := row[1:]
	if alpha {
		for y := range h {
			src := pix[y*stride : (y+1)*stride]
			_ = src[stride-1]
			_ = out[stride-1]
			var pR, pG, pB, pA byte
			for k := 0; k < stride; k += 4 {
				a := src[k+3]
				var r, g, b byte
				switch a {
				case 0:
				case 255:
					r, g, b = src[k+2], src[k+1], src[k]
				default:
					aa := uint32(a)
					half := aa >> 1
					r = byte(min((uint32(src[k+2])*255+half)/aa, 255))
					g = byte(min((uint32(src[k+1])*255+half)/aa, 255))
					b = byte(min((uint32(src[k])*255+half)/aa, 255))
				}
				out[k] = r - pR
				out[k+1] = g - pG
				out[k+2] = b - pB
				out[k+3] = a - pA
				pR, pG, pB, pA = r, g, b, a
			}
			if _, err := sc.zw.Write(row); err != nil {
				return err
			}
		}
	} else {
		for y := range h {
			src := pix[y*stride : (y+1)*stride]
			_ = src[stride-1]
			_ = out[w*3-1]
			var pR, pG, pB byte
			for sk, dk := 0, 0; sk < stride; sk, dk = sk+4, dk+3 {
				r, g, b := src[sk+2], src[sk+1], src[sk]
				out[dk] = r - pR
				out[dk+1] = g - pG
				out[dk+2] = b - pB
				pR, pG, pB = r, g, b
			}
			if _, err := sc.zw.Write(row); err != nil {
				return err
			}
		}
	}
	if err := sc.zw.Close(); err != nil {
		return err
	}

	sc.out.Reset()
	sc.out.Grow(8 + 25 + 12 + sc.idat.Len() + 12)
	sc.out.Write(pngSignature[:])
	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:4], uint32(w))
	binary.BigEndian.PutUint32(ihdr[4:8], uint32(h))
	ihdr[8] = 8
	ihdr[9] = colorType
	writePNGChunk(&sc.out, [4]byte{'I', 'H', 'D', 'R'}, ihdr[:])
	writePNGChunk(&sc.out, [4]byte{'I', 'D', 'A', 'T'}, sc.idat.Bytes())
	writePNGChunk(&sc.out, [4]byte{'I', 'E', 'N', 'D'}, nil)
	return nil
}

// write encodes frame i's pixels, BGRA, into its file.
func (s *imageSink) write(i int, pix []byte, sc *imageWorkerScratch) error {
	if s.jpg {
		if sc.rgba == nil || sc.rgba.Rect.Dx() != s.w || sc.rgba.Rect.Dy() != s.h {
			sc.rgba = image.NewRGBA(image.Rect(0, 0, s.w, s.h))
		}
		bgraToRGBA(sc.rgba.Pix, pix)
		for k := 3; k < len(sc.rgba.Pix); k += 4 {
			sc.rgba.Pix[k] = 255
		}
		sc.out.Reset()
		if err := jpeg.Encode(&sc.out, sc.rgba, &jpeg.Options{Quality: s.quality}); err != nil {
			return err
		}
	} else {
		if err := encodeFastPNG(sc, s.w, s.h, s.alpha, pix); err != nil {
			return err
		}
	}
	f, err := os.Create(fmt.Sprintf(s.pattern, i))
	if err != nil {
		return err
	}
	_, err = f.Write(sc.out.Bytes())
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

func (s *imageSink) Close() error {
	s.stop.Do(func() { close(s.jobs) })
	s.wg.Wait()
	return s.failed()
}

func (s *imageSink) Abort() {
	s.mu.Lock()
	if s.err == nil {
		s.err = context.Canceled
	}
	s.mu.Unlock()
	s.stop.Do(func() { close(s.jobs) })
	s.wg.Wait()
}

// cpuDrawer draws frames with the CPU renderer, which redraws only what
// changed from frame to frame.
type cpuDrawer struct{ r raster.Renderer }

func (d *cpuDrawer) submit(s *scene.Scene) error { d.r.Render(s); return nil }
func (d *cpuDrawer) pixels() ([]byte, error)     { return d.r.Image.Pix, nil }
func (d *cpuDrawer) name() string                { return "CPU" }
func (d *cpuDrawer) release()                    { d.r.Release() }
