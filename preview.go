package haruhikage

import (
	"errors"
	"image"
	"io"
	"math"
	"runtime"
	"sync"
	"time"
)

// PreviewFrame is a rendered frame produced by Player.Next.
type PreviewFrame struct {
	// Image holds premultiplied RGBA pixels. It is reused across calls to Next;
	// copy its Pix if you need to retain older frames.
	Image    *image.RGBA
	Index    int
	Duration time.Duration
}

// PlayerOptions configures a standalone preview Player.
type PlayerOptions struct {
	// Renderer selects GPU, CPU, or Auto (default Auto).
	Renderer Renderer
}

// Player renders frames of a Composition interactively for real-time preview
// viewports (e.g. embedded in a desktop GUI bitmap or timeline scrubber) with
// zero GUI toolkit coupling.
//
// All GPU/rendering work runs on a dedicated OS-locked thread owned by Player,
// so calling RenderFrame / RenderFrameBGRA / Next / Seek from any goroutine is
// thread-safe and never contends with a host GUI's render loop.
type Player struct {
	comp Composition
	num  int64
	den  int64

	mu     sync.Mutex
	next   int
	closed bool
	name   string
	img    *image.RGBA

	reqCh chan playerReq
	done  chan struct{}
}

type playerReq struct {
	frame int
	bgra  []byte // if non-nil, write premultiplied BGRA directly here
	rgba  []byte // if non-nil, write premultiplied RGBA directly here
	reply chan playerResp
}

type playerResp struct {
	pix []byte
	err error
}

// NewPlayer creates a standalone preview Player for comp.
func NewPlayer(comp Composition, opts ...PlayerOptions) (*Player, error) {
	if err := comp.validate(); err != nil {
		return nil, err
	}
	var opt PlayerOptions
	if len(opts) > 0 {
		opt = opts[0]
	}
	num, den := comp.rate()
	p := &Player{
		comp:  comp,
		num:   num,
		den:   den,
		reqCh: make(chan playerReq),
		done:  make(chan struct{}),
	}
	initCh := make(chan struct {
		name string
		err  error
	}, 1)
	go p.loop(opt.Renderer, initCh)
	res := <-initCh
	if res.err != nil {
		return nil, res.err
	}
	p.name = res.name
	return p, nil
}

func (p *Player) loop(r Renderer, initCh chan<- struct {
	name string
	err  error
}) {
	defer close(p.done)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	raw, err := newDrawer(r, p.comp.Width, p.comp.Height)
	if err != nil {
		initCh <- struct {
			name string
			err  error
		}{err: err}
		return
	}
	defer raw.release()

	s := newSession(p.comp, isAcceleratedDrawer(raw))
	s.track = true
	defer s.close()
	d := &kept{drawer: raw}
	initCh <- struct {
		name string
		err  error
	}{name: d.name()}

	samples, _ := p.comp.MotionBlur.shutter()
	for req := range p.reqCh {
		var pix []byte
		var rerr error
		if samples > 1 {
			pix, rerr = s.blurred(req.frame, d)
		} else {
			sc := s.build(req.frame)
			if rerr = s.drawn(d, sc); rerr == nil {
				pix, rerr = d.pixels()
			}
		}
		if rerr != nil {
			req.reply <- playerResp{err: rerr}
			continue
		}
		switch {
		case req.bgra != nil:
			n := min(len(req.bgra), len(pix))
			copy(req.bgra[:n], pix[:n])
			req.reply <- playerResp{pix: req.bgra[:n]}
		case req.rgba != nil:
			bgraToRGBA(req.rgba, pix)
			req.reply <- playerResp{pix: req.rgba}
		default:
			out := make([]byte, len(pix))
			copy(out, pix)
			req.reply <- playerResp{pix: out}
		}
	}
}

// RendererName returns the active renderer description (e.g. "Direct3D 11 (...)" or "CPU").
func (p *Player) RendererName() string { return p.name }

// Size returns the composition dimensions in pixels.
func (p *Player) Size() (w, h int) { return p.comp.Width, p.comp.Height }

// Duration returns the total playback duration of the composition.
func (p *Player) Duration() time.Duration {
	return time.Duration(math.Round(float64(p.comp.Frames) * float64(p.den) * float64(time.Second) / float64(p.num)))
}

func (p *Player) at(i int) time.Duration {
	return time.Duration(math.Round(float64(i) * float64(p.den) * float64(time.Second) / float64(p.num)))
}

// RenderFrame renders frame index immediately (O(1), no preroll) and returns
// a fresh premultiplied *image.RGBA owned by the caller.
func (p *Player) RenderFrame(frame int) (*image.RGBA, error) {
	return p.RenderFrameRGBA(frame, nil)
}

// RenderFrameRGBA renders frame index immediately into dst (reusing dst when
// its bounds match the composition size, otherwise allocating a new *image.RGBA).
func (p *Player) RenderFrameRGBA(frame int, dst *image.RGBA) (*image.RGBA, error) {
	if frame < 0 || frame >= p.comp.Frames {
		return nil, errors.New("haruhikage: frame index out of range")
	}
	want := image.Rect(0, 0, p.comp.Width, p.comp.Height)
	if dst == nil || dst.Rect != want || len(dst.Pix) < p.comp.Width*p.comp.Height*4 {
		dst = image.NewRGBA(want)
	}
	if err := p.renderInto(frame, nil, dst.Pix); err != nil {
		return nil, err
	}
	return dst, nil
}

// RenderFrameBGRA renders frame index directly as premultiplied BGRA into dst
// (allocated if len(dst) < 4*Width*Height), avoiding RGBA swizzling when the
// host UI accepts BGRA buffers directly.
func (p *Player) RenderFrameBGRA(frame int, dst []byte) ([]byte, error) {
	if frame < 0 || frame >= p.comp.Frames {
		return nil, errors.New("haruhikage: frame index out of range")
	}
	need := p.comp.Width * p.comp.Height * 4
	if len(dst) < need {
		dst = make([]byte, need)
	}
	dst = dst[:need]
	if err := p.renderInto(frame, dst, nil); err != nil {
		return nil, err
	}
	return dst, nil
}

func (p *Player) renderInto(frame int, bgra, rgba []byte) error {
	p.mu.Lock()
	closed := p.closed
	p.mu.Unlock()
	if closed {
		return errors.New("haruhikage: player is closed")
	}
	reply := make(chan playerResp, 1)
	p.reqCh <- playerReq{frame: frame, bgra: bgra, rgba: rgba, reply: reply}
	resp := <-reply
	return resp.err
}

// Next renders and returns the next frame in playback order, or io.EOF at the end.
func (p *Player) Next() (PreviewFrame, error) {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return PreviewFrame{}, errors.New("haruhikage: player is closed")
	}
	if p.next >= p.comp.Frames {
		p.mu.Unlock()
		return PreviewFrame{}, io.EOF
	}
	idx := p.next
	if p.img == nil {
		p.img = image.NewRGBA(image.Rect(0, 0, p.comp.Width, p.comp.Height))
	}
	img := p.img
	p.next++
	p.mu.Unlock()

	if err := p.renderInto(idx, nil, img.Pix); err != nil {
		return PreviewFrame{}, err
	}
	dur := p.at(idx+1) - p.at(idx)
	return PreviewFrame{Image: img, Index: idx, Duration: dur}, nil
}

// Seek moves playback to timestamp t (O(1) instant seek, no preroll) and
// returns the exact timestamp of the chosen frame.
func (p *Player) Seek(t time.Duration) (time.Duration, error) {
	target := min(int(int64(t)*p.num/(p.den*int64(time.Second))), p.comp.Frames-1)
	target = max(target, 0)
	if target+1 < p.comp.Frames && p.at(target+1) <= t {
		target++
	}
	p.mu.Lock()
	p.next = target
	p.mu.Unlock()
	return p.at(target), nil
}

// SeekFrame moves playback to exact frame index.
func (p *Player) SeekFrame(frame int) {
	frame = max(0, min(frame, p.comp.Frames-1))
	p.mu.Lock()
	p.next = frame
	p.mu.Unlock()
}

// Rewind resets playback to frame 0.
func (p *Player) Rewind() error {
	p.mu.Lock()
	p.next = 0
	p.mu.Unlock()
	return nil
}

// Close releases the underlying GPU/CPU renderer and stops the render thread.
func (p *Player) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	close(p.reqCh)
	p.mu.Unlock()
	<-p.done
	return nil
}
