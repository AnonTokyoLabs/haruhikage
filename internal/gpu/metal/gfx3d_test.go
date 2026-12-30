//go:build darwin

package metal

import (
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gputest"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

type metalSession3D struct{ r *Renderer }

func (s *metalSession3D) Draw(sc *scene.Scene) ([]byte, int, error) {
	pix, err := s.r.renderOffscreen(sc)
	return pix, sc.Width * 4, err
}

func (s *metalSession3D) Stats() gputest.Stats3D {
	if s.r.g3d == nil {
		return gputest.Stats3D{}
	}
	ob, first := s.r.g3d.eng.BatchStats()
	return gputest.Stats3D{
		CreateBufs:     s.r.g3d.eng.CreateBufCount,
		CreateTexs:     s.r.g3d.eng.CreateTexCount,
		OpaqueBatches:  ob,
		FirstBatchInst: first,
	}
}

func (s *metalSession3D) CheckWarnings(*testing.T) {}
func (s *metalSession3D) Close()                   { s.r.Release() }

func Test3D(t *testing.T) {
	gputest.Run3DTests(t, gputest.Backend3D{
		Name: "Metal",
		NewSession: func(t *testing.T, _, _ int) gputest.Session3D {
			r, err := newRenderer()
			if err != nil {
				t.Skip("no Metal GPU:", err)
			}
			return &metalSession3D{r: r}
		},
		RenderWorker: func(w, h int, sc *scene.Scene) ([]byte, error) {
			fr, err := NewFrames()
			if err != nil {
				return nil, err
			}
			defer fr.Release()
			if err := fr.Draw(sc); err != nil {
				return nil, err
			}
			if err := fr.Wait(); err != nil {
				return nil, err
			}
			out := make([]byte, w*h*4)
			return out, fr.Read(out)
		},
	})
}

// Test3DMultiCanvasSameFrame verifies that multiple Scene3D canvases encoded
// into a single Metal command buffer keep independent instance transforms and
// dynamic mesh vertices without overwriting each other.
func Test3DMultiCanvasSameFrame(t *testing.T) {
	r, err := newRenderer()
	if err != nil {
		t.Skip("no Metal GPU:", err)
	}
	defer r.Release()

	quad := scene3d.NewMesh(
		[]scene3d.Vertex{
			{Pos: [3]float32{-0.3, -0.3, 0}, Normal: [3]float32{0, 0, 1}},
			{Pos: [3]float32{0.3, -0.3, 0}, Normal: [3]float32{0, 0, 1}},
			{Pos: [3]float32{0.3, 0.3, 0}, Normal: [3]float32{0, 0, 1}},
			{Pos: [3]float32{-0.3, 0.3, 0}, Normal: [3]float32{0, 0, 1}},
		},
		nil,
		[]uint32{0, 1, 2, 0, 2, 3},
	)
	ident := [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	makeCanvas := func(tx float32, col [4]float32) *scene.Image {
		w := ident
		w[12] = tx
		img := scene.NewCanvas3D(128, 128)
		img.Scene3D = &scene.Scene3D{
			MSAA:       1,
			ClearColor: [4]float32{0, 0, 0, 0},
			Camera:     scene3d.Camera{View: ident, Proj: ident},
			Draws: []scene.DrawCmd3D{{
				Mesh:       quad,
				IndexCount: 6,
				Material:   scene.Material3D{Kind: scene3d.MaterialBasic, Color: col, Side: scene3d.SideDouble, DepthTest: true, DepthWrite: true},
				Instances:  []scene3d.Instance{{World: w, Color: [4]float32{1, 1, 1, 1}}},
			}},
		}
		img.Changed()
		return img
	}

	cLeft := makeCanvas(-0.5, [4]float32{1, 0, 0, 1})
	cRight := makeCanvas(0.5, [4]float32{0, 1, 0, 1})

	rect := scene.Rect{W: 128, H: 128}
	sc := &scene.Scene{
		Width: 128, Height: 128, Scale: 1,
		Canvases: []*scene.Image{cLeft, cRight},
		Images:   []*scene.Image{cLeft, cRight},
		Ops: []scene.Op{
			{Kind: scene.OpImage, Rect: rect, ImageIdx: 1, Src: rect, Opacity: 1},
			{Kind: scene.OpImage, Rect: rect, ImageIdx: 2, Src: rect, Opacity: 1},
		},
	}

	pix, err := r.renderOffscreen(sc)
	if err != nil {
		t.Fatalf("renderOffscreen: %v", err)
	}
	px := func(x, y int) (r, g, b, a byte) {
		i := (y*128 + x) * 4
		return pix[i+2], pix[i+1], pix[i], pix[i+3] // BGRA -> RGBA
	}
	lr, lg, lb, la := px(32, 64)
	rr, rg, rb, ra := px(96, 64)
	if lr < 200 || lg > 20 || lb > 20 || la < 200 {
		t.Fatalf("left Scene3D canvas corrupted (expected red at (32,64)): rgba=(%d,%d,%d,%d)", lr, lg, lb, la)
	}
	if rg < 200 || rr > 20 || rb > 20 || ra < 200 {
		t.Fatalf("right Scene3D canvas corrupted (expected green at (96,64)): rgba=(%d,%d,%d,%d)", rr, rg, rb, ra)
	}
}
