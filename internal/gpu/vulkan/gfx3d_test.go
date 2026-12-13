//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"testing"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gputest"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

func vulkanStats3D(r *Renderer) gputest.Stats3D {
	if r.g3d == nil {
		return gputest.Stats3D{}
	}
	ob, first := r.g3d.eng.BatchStats()
	return gputest.Stats3D{
		CreateBufs:     r.g3d.eng.CreateBufCount,
		CreateTexs:     r.g3d.eng.CreateTexCount,
		OpaqueBatches:  ob,
		FirstBatchInst: first,
	}
}

type vulkanSession3D struct{ off *Offscreen }

func (s *vulkanSession3D) Draw(sc *scene.Scene) ([]byte, int, error) {
	pix, err := s.off.Render(sc)
	return pix, sc.Width * 4, err
}

func (s *vulkanSession3D) Stats() gputest.Stats3D  { return vulkanStats3D(s.off.r) }
func (s *vulkanSession3D) CheckWarnings(*testing.T) {}
func (s *vulkanSession3D) Close()                   { s.off.Release() }

type vulkanTimedSession3D struct {
	off     *Offscreen
	lastPix []byte
	stride  int
}

func (s *vulkanTimedSession3D) RenderTimed(sc *scene.Scene) (time.Duration, error) {
	t0 := time.Now()
	if err := s.off.Draw(sc); err != nil {
		return 0, err
	}
	pix, err := s.off.Pixels()
	s.lastPix, s.stride = pix, sc.Width*4
	return time.Since(t0), err
}

func (s *vulkanTimedSession3D) Read() ([]byte, int, error) { return s.lastPix, s.stride, nil }
func (s *vulkanTimedSession3D) Stats() gputest.Stats3D     { return vulkanStats3D(s.off.r) }
func (s *vulkanTimedSession3D) Close()                     { s.off.Release() }

func Test3D(t *testing.T) {
	gputest.Run3DTests(t, gputest.Backend3D{
		Name: "Vulkan",
		NewSession: func(t *testing.T, _, _ int) gputest.Session3D {
			off, err := NewOffscreen()
			if err != nil {
				t.Skip("no Vulkan GPU:", err)
			}
			return &vulkanSession3D{off: off}
		},
		NewTimedSession: func(t *testing.T, _, _ int) gputest.TimedSession3D {
			off, err := NewOffscreen()
			if err != nil {
				t.Skip("no Vulkan GPU:", err)
			}
			return &vulkanTimedSession3D{off: off}
		},
		RenderWorker: func(w, h int, sc *scene.Scene) ([]byte, error) {
			fr, err := NewFrames(w, h, false)
			if err != nil {
				return nil, err
			}
			defer fr.Release()
			if err := fr.Draw(sc); err != nil {
				return nil, err
			}
			out := make([]byte, w*h*4)
			return out, fr.Read(out)
		},
	})
}
