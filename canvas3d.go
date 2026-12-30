package haruhikage

import (
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

// 3D frame types bound to *Bitmap textures for Canvas3D.Draw3D.
type (
	TextureSlot3D = scene3d.TextureSlot[*Bitmap]
	Material3D    = scene3d.Material[*Bitmap]
	DrawCmd3D     = scene3d.DrawCmd[*Bitmap]
	Frame3D       = scene3d.Frame[*Bitmap]
)

func bitmapSceneImage(b *Bitmap) *scene.Image {
	if b == nil {
		return nil
	}
	return b.img
}

// Canvas3D is an offscreen hardware-accelerated 3D render target exposed as a
// regular Bitmap for zero-copy compositing into 2D scenes and shader effects.
type Canvas3D struct {
	img *scene.Image
	bm  *Bitmap
}

// NewCanvas3D creates a w×h 3D canvas.
func NewCanvas3D(w, h int) *Canvas3D {
	img := scene.NewCanvas3D(max(w, 1), max(h, 1))
	return &Canvas3D{img: img, bm: &Bitmap{img: img, w: img.W, h: img.H}}
}

// Bitmap returns the bitmap displaying the rendered 3D frame.
func (cv *Canvas3D) Bitmap() *Bitmap { return cv.bm }

// Size returns the canvas size in pixels.
func (cv *Canvas3D) Size() (w, h int) { return cv.img.W, cv.img.H }

// Resize updates the canvas size in pixels while keeping texture cache identity.
func (cv *Canvas3D) Resize(w, h int) {
	w, h = max(w, 1), max(h, 1)
	if cv.img.W == w && cv.img.H == h {
		return
	}
	cv.img.Resize(w, h)
	cv.bm.w, cv.bm.h = w, h
}

// Draw3D records a 3D frame into cv and schedules it on the frame's renderer
// before the enclosing 2D scene draws.
func (cv *Canvas3D) Draw3D(p *Painter, f Frame3D) {
	s3 := cv.img.Scene3D
	*s3 = scene3d.MapFrame(f, bitmapSceneImage, s3.Draws[:0])
	if s3.Exposure <= 0 {
		s3.Exposure = 1
	}
	cv.img.Changed()
	p.top.Canvases = append(p.top.Canvases, cv.img)
}
