package haruhikage

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"runtime"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage/internal/encode"
)

// RawFormat selects the pixel layout written by Raw.
type RawFormat uint8

const (
	// RawBGRA streams native premultiplied BGRA8 frames (4 bytes/pixel).
	RawBGRA RawFormat = iota
	// RawRGB24 streams opaque straight RGB8 frames (3 bytes/pixel).
	RawRGB24
	// RawRGBA streams straight (unpremultiplied when Transparent) RGBA8 frames (4 bytes/pixel).
	RawRGBA
)

// Raw renders comp's frames in order and writes raw pixel bytes directly to w
// without container muxing or image compression. It reuses the same parallel
// worker pipeline as Images while avoiding per-frame file I/O and encoding.
func Raw(ctx context.Context, comp Composition, w io.Writer, format RawFormat, o Options) error {
	if err := comp.validate(); err != nil {
		return err
	}
	if w == nil {
		return fmt.Errorf("haruhikage: Raw requires a non-nil io.Writer")
	}
	switch format {
	case RawBGRA, RawRGB24, RawRGBA:
	default:
		return fmt.Errorf("haruhikage: unknown RawFormat %d", format)
	}
	return run(ctx, comp, o, func(*session, drawer) (encode.Sink, error) {
		return newRawSink(w, comp.Width, comp.Height, format, comp.Transparent), nil
	})
}

type rawJob struct {
	seq int
	pix *[]byte
}

// rawSink converts frames in parallel across CPU workers and writes them
// strictly in frame order on a dedicated writer goroutine so GPU rendering,
// pixel conversion, and downstream pipe I/O overlap fully.
type rawSink struct {
	w, h     int
	format   RawFormat
	alpha    bool
	outBytes int
	bw       *bufio.Writer

	window  int
	seq     int
	jobs    chan rawJob
	slots   []chan *[]byte
	slotSem chan struct{}
	stop    sync.Once
	convWG  sync.WaitGroup
	writeWG sync.WaitGroup
	srcPool sync.Pool
	dstPool sync.Pool
	mu      sync.Mutex
	err     error
}

func newRawSink(dst io.Writer, w, h int, format RawFormat, alpha bool) *rawSink {
	outBytes := w * h * 4
	if format == RawRGB24 {
		outBytes = w * h * 3
	}
	convWorkers := 1
	if format != RawBGRA {
		convWorkers = max(min(runtime.GOMAXPROCS(0)/2, 6), 1)
	}
	window := max(convWorkers*2, 4)
	s := &rawSink{
		w:        w,
		h:        h,
		format:   format,
		alpha:    alpha,
		outBytes: outBytes,
		bw:       bufio.NewWriterSize(dst, 8<<20),
		window:   window,
		jobs:     make(chan rawJob, window),
		slots:    make([]chan *[]byte, window),
		slotSem:  make(chan struct{}, window),
	}
	for i := range s.slots {
		s.slots[i] = make(chan *[]byte, 1)
	}
	for range convWorkers {
		s.convWG.Add(1)
		go s.convertWork()
	}
	s.writeWG.Add(1)
	go s.writeWork()
	return s
}

func (s *rawSink) failed() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.err
}

func (s *rawSink) setErr(err error) {
	if err == nil {
		return
	}
	s.mu.Lock()
	if s.err == nil {
		s.err = err
	}
	s.mu.Unlock()
}

func (s *rawSink) Frame(_ int, pix []byte) error {
	if err := s.failed(); err != nil {
		return err
	}
	s.slotSem <- struct{}{}
	buf, _ := s.srcPool.Get().(*[]byte)
	if buf == nil || len(*buf) != len(pix) {
		b := make([]byte, len(pix))
		buf = &b
	}
	copy(*buf, pix)
	seq := s.seq
	s.seq++
	s.jobs <- rawJob{seq: seq, pix: buf}
	return nil
}

func (s *rawSink) convertWork() {
	defer s.convWG.Done()
	for j := range s.jobs {
		if s.failed() != nil {
			s.srcPool.Put(j.pix)
			s.slots[j.seq%s.window] <- nil
			continue
		}
		if s.format == RawBGRA {
			s.slots[j.seq%s.window] <- j.pix
			continue
		}
		out, _ := s.dstPool.Get().(*[]byte)
		if out == nil || len(*out) != s.outBytes {
			b := make([]byte, s.outBytes)
			out = &b
		}
		s.convert(*out, *j.pix)
		s.srcPool.Put(j.pix)
		s.slots[j.seq%s.window] <- out
	}
}

func (s *rawSink) writeWork() {
	defer s.writeWG.Done()
	for seq := 0; ; seq++ {
		buf, ok := <-s.slots[seq%s.window]
		if !ok {
			break
		}
		<-s.slotSem
		if buf == nil {
			continue
		}
		if s.failed() == nil {
			_, err := s.bw.Write((*buf)[:s.outBytes])
			s.setErr(err)
		}
		if s.format == RawBGRA {
			s.srcPool.Put(buf)
		} else {
			s.dstPool.Put(buf)
		}
	}
	if s.failed() == nil {
		s.setErr(s.bw.Flush())
	}
}

func (s *rawSink) convert(dst, src []byte) {
	n := s.w * s.h
	if n == 0 {
		return
	}
	_ = src[n*4-1]
	switch s.format {
	case RawRGB24:
		_ = dst[n*3-1]
		for sk, dk := 0, 0; sk < n*4; sk, dk = sk+4, dk+3 {
			dst[dk] = src[sk+2]
			dst[dk+1] = src[sk+1]
			dst[dk+2] = src[sk]
		}
	case RawRGBA:
		_ = dst[n*4-1]
		if s.alpha {
			for k := 0; k < n*4; k += 4 {
				a := src[k+3]
				switch a {
				case 0:
					dst[k], dst[k+1], dst[k+2], dst[k+3] = 0, 0, 0, 0
				case 255:
					dst[k], dst[k+1], dst[k+2], dst[k+3] = src[k+2], src[k+1], src[k], 255
				default:
					aa := uint32(a)
					half := aa >> 1
					dst[k] = byte(min((uint32(src[k+2])*255+half)/aa, 255))
					dst[k+1] = byte(min((uint32(src[k+1])*255+half)/aa, 255))
					dst[k+2] = byte(min((uint32(src[k])*255+half)/aa, 255))
					dst[k+3] = a
				}
			}
		} else {
			for k := 0; k < n*4; k += 4 {
				dst[k] = src[k+2]
				dst[k+1] = src[k+1]
				dst[k+2] = src[k]
				dst[k+3] = 255
			}
		}
	}
}

func (s *rawSink) shutdown() {
	s.stop.Do(func() {
		close(s.jobs)
		s.convWG.Wait()
		for i := range s.slots {
			close(s.slots[i])
		}
	})
	s.writeWG.Wait()
}

func (s *rawSink) Close() error {
	s.shutdown()
	return s.failed()
}

func (s *rawSink) Abort() {
	s.setErr(context.Canceled)
	s.shutdown()
}
