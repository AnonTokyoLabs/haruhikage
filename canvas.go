package haruhikage

import (
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// Canvas is an offscreen 2D render target exposed as a Bitmap for compositing,
// caching, or feeding into custom shaders and 3D materials.
type Canvas struct {
	img *scene.Image
	bm  *Bitmap
	own *scene.Owned
}

// NewCanvas creates a w×h transparent offscreen 2D canvas.
func NewCanvas(w, h int) *Canvas {
	img := scene.NewCanvas(max(w, 1), max(h, 1))
	return &Canvas{img: img, bm: &Bitmap{img: img, w: img.W, h: img.H}}
}

// Bitmap returns the Bitmap displaying the canvas contents.
func (cv *Canvas) Bitmap() *Bitmap { return cv.bm }

// Size returns the canvas size in pixels.
func (cv *Canvas) Size() (w, h int) { return cv.img.W, cv.img.H }

// Resize updates the canvas size in pixels while preserving texture cache identity.
func (cv *Canvas) Resize(w, h int) {
	w, h = max(w, 1), max(h, 1)
	if cv.img.W == w && cv.img.H == h {
		return
	}
	cv.img.Resize(w, h)
	cv.bm.w, cv.bm.h = w, h
}

// Draw clears cv to transparent and records what fn paints into it, scheduling
// it on the enclosing frame's renderer before the main scene draws.
func (cv *Canvas) Draw(p *Painter, fn func(cp *Painter)) {
	s := cv.img.Scene
	s.Reset(cv.img.W, cv.img.H, scene.Color{})
	s.Scale = 1
	s.MaskAtlas, s.ColorAtlas, s.Text = p.s.MaskAtlas, p.s.ColorAtlas, p.s.Text
	cp := &Painter{
		rt:      p.rt,
		top:     p.top,
		s:       s,
		scale:   1,
		opacity: 1,
		clip:    geom.Rect{W: float32(cv.img.W), H: float32(cv.img.H)},
	}
	fn(cp)
	cv.keep()
	cv.img.Changed()
	p.top.Canvases = append(p.top.Canvases, cv.img)
}

func (cv *Canvas) keep() {
	if cv.own == nil {
		cv.own = &scene.Owned{}
	}
	cv.img.Scene.Own(cv.own)
}
