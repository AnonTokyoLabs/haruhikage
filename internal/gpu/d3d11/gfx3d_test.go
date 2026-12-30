//go:build windows

package d3d11

import (
	"errors"
	"runtime"
	"testing"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/d3d11/device"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gputest"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

func newDebugRenderer(hwnd uintptr) (*Renderer, bool, error) {
	if hwnd == 0 {
		return nil, false, errors.New("d3d11: no window")
	}
	dev, ctx, warp, dbg, err := device.NewDebug()
	if err != nil {
		return nil, false, err
	}
	d, err := newSharedDevice(dev, ctx, warp, nil)
	if err != nil {
		return nil, false, err
	}
	d.refs = 1
	r := &Renderer{hwnd: hwnd, images: map[uint64]*texture{}}
	r.useDevice(d)
	if err := r.init(); err != nil {
		r.Release()
		return nil, false, err
	}
	return r, dbg, nil
}

func d3d11Stats3D(r *Renderer) gputest.Stats3D {
	if r.gfx3d == nil {
		return gputest.Stats3D{}
	}
	ob, first := r.gfx3d.eng.BatchStats()
	return gputest.Stats3D{
		CreateBufs:     r.gfx3d.eng.CreateBufCount,
		CreateTexs:     r.gfx3d.eng.CreateTexCount,
		OpaqueBatches:  ob,
		FirstBatchInst: first,
	}
}

type d3d11Session3D struct {
	r   *Renderer
	dbg bool
}

func (s *d3d11Session3D) Draw(sc *scene.Scene) ([]byte, int, error) {
	if err := s.r.draw(sc); err != nil {
		return nil, 0, err
	}
	return s.r.read()
}

func (s *d3d11Session3D) Stats() gputest.Stats3D { return d3d11Stats3D(s.r) }
func (s *d3d11Session3D) Close()                 { s.r.Release() }

func (s *d3d11Session3D) CheckWarnings(t *testing.T) {
	t.Helper()
	if !s.dbg {
		return
	}
	for _, m := range device.DrainDebugMessages(s.r.device) {
		if m.Severity <= 2 {
			t.Errorf("D3D11 Debug Layer [sev=%d id=%d]: %s", m.Severity, m.ID, m.Text)
		}
	}
}

type d3d11TimedSession3D struct{ off *Offscreen }

func (s *d3d11TimedSession3D) RenderTimed(sc *scene.Scene) (time.Duration, error) { return s.off.Render(sc) }
func (s *d3d11TimedSession3D) Read() ([]byte, int, error)                         { return s.off.r.read() }
func (s *d3d11TimedSession3D) Stats() gputest.Stats3D                             { return d3d11Stats3D(s.off.r) }
func (s *d3d11TimedSession3D) Close()                                             { s.off.Release() }

func Test3D(t *testing.T) {
	gputest.Run3DTests(t, gputest.Backend3D{
		Name: "D3D11",
		NewSession: func(t *testing.T, w, h int) gputest.Session3D {
			runtime.LockOSThread()
			t.Cleanup(runtime.UnlockOSThread)
			r, dbg, err := newDebugRenderer(hiddenWindow(t, w, h))
			if err != nil {
				t.Skip("no Direct3D 11:", err)
			}
			return &d3d11Session3D{r: r, dbg: dbg}
		},
		NewTimedSession: func(t *testing.T, w, h int) gputest.TimedSession3D {
			runtime.LockOSThread()
			t.Cleanup(runtime.UnlockOSThread)
			off, err := NewOffscreen(w, h)
			if err != nil {
				t.Skip("no Direct3D 11:", err)
			}
			return &d3d11TimedSession3D{off: off}
		},
		RenderOnce: RenderOffscreen,
		RenderWorker: func(w, h int, sc *scene.Scene) ([]byte, error) {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			fr, err := NewFrames(w, h)
			if err != nil {
				return nil, err
			}
			defer fr.Release()
			if err := fr.Draw(sc); err != nil {
				return nil, err
			}
			out := make([]byte, w*h*4)
			return out, fr.Read(out, w, h)
		},
	})
}

// Test3DAlternatingSupersampleAcrossFrames ensures that resizing the main 3D RT
// (e.g. a non-supersampled pass followed by a supersampled pass) does not drop
// cached post-processing RTs (ssResolve/ssTmp/ssRCAS) on subsequent frames.
func Test3DAlternatingSupersampleAcrossFrames(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	const w, h = 128, 128
	r, dbg, err := newDebugRenderer(hiddenWindow(t, w, h))
	if err != nil {
		t.Skip("no Direct3D 11:", err)
	}
	defer r.Release()

	cPlain := scene.NewCanvas3D(w, h)
	cPlain.Scene3D.MSAA = 1
	cPlain.Scene3D.Supersample = 1
	cPlain.Scene3D.ClearColor = [4]float32{0.1, 0.2, 0.3, 1}

	cSS := scene.NewCanvas3D(w, h)
	cSS.Scene3D.MSAA = 4
	cSS.Scene3D.Supersample = 1.4
	cSS.Scene3D.ClearColor = [4]float32{0.2, 0.8, 0.4, 1}

	var prev []byte
	for frame := range 3 {
		cPlain.Changed()
		cSS.Changed()
		sc := &scene.Scene{
			Width:    w,
			Height:   h,
			Canvases: []*scene.Image{cPlain, cSS},
			Images:   []*scene.Image{cPlain, cSS},
			Ops: []scene.Op{
				{Kind: scene.OpImage, Rect: scene.Rect{W: w, H: h}, Src: scene.Rect{W: w, H: h}, ImageIdx: 1},
				{Kind: scene.OpImage, Rect: scene.Rect{W: w, H: h}, Src: scene.Rect{W: w, H: h}, ImageIdx: 2},
			},
		}
		if err := r.draw(sc); err != nil {
			t.Fatalf("frame %d draw: %v", frame, err)
		}
		pix, _, err := r.read()
		if err != nil {
			t.Fatalf("frame %d read: %v", frame, err)
		}
		// Center pixel should reflect cSS (green-dominant, opaque), not cPlain.
		off := ((h / 2) * w + (w / 2)) * 4
		b, g, red, a := pix[off], pix[off+1], pix[off+2], pix[off+3]
		if a < 250 || g <= red || g <= b {
			t.Fatalf("frame %d center pixel BGRA=(%d,%d,%d,%d), want green-dominant opaque supersampled canvas", frame, b, g, red, a)
		}
		if prev != nil {
			for i := range pix {
				if pix[i] != prev[i] {
					t.Fatalf("frame %d diverged from frame 0 at byte %d: got %d want %d", frame, i, pix[i], prev[i])
				}
			}
		}
		prev = pix
	}
	if dbg {
		for _, m := range device.DrainDebugMessages(r.device) {
			if m.Severity <= 2 {
				t.Errorf("D3D11 Debug Layer [sev=%d id=%d]: %s", m.Severity, m.ID, m.Text)
			}
		}
	}
}
