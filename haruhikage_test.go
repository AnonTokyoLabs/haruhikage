package haruhikage_test

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	h "github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/audio"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
	"github.com/AnonTokyoLabs/haruhikage/shader"
)

func absDiff(a, b uint8) int {
	if a > b {
		return int(a - b)
	}
	return int(b - a)
}

func TestStill2DAndGPUParity(t *testing.T) {
	svgDoc := h.MustParseSVG([]byte(`<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32"><circle cx="16" cy="16" r="12" fill="#00ff88"/></svg>`))
	bmpSrc := image.NewRGBA(image.Rect(0, 0, 16, 16))
	for y := range 16 {
		for x := range 16 {
			bmpSrc.SetRGBA(x, y, color.RGBA{R: 20, G: 180, B: 240, A: 255})
		}
	}
	bmp := h.NewBitmap(bmpSrc)

	comp := h.Composition{
		Width: 160, Height: 120, FPS: 30, Frames: 10,
		Background: h.Hex("#101420"),
		Draw: func(p *h.Painter, f h.Frame) {
			// Solid rounded fill + border
			p.Fill(geom.Rect{X: 10, Y: 10, W: 50, H: 40}, h.Hex("#ff4060"), 6)
			p.Border(geom.Rect{X: 10, Y: 10, W: 50, H: 40}, h.White, 2, 6)

			// Linear gradient
			p.FillGradient(geom.Rect{X: 70, Y: 10, W: 80, H: 40}, h.LinearGradient{
				From: h.Hex("#3b82f6"), To: h.Hex("#ec4899"), Angle: 90, Oklab: true,
			}, 4)

			// Vector path + ClipTransformed
			var star h.Path
			star.Circle(35, 85, 20)
			p.FillPath(&star, h.Hex("#facc15"))

			p.ClipTransformed(geom.Rotation(20).Around(110, 85), geom.Rect{X: 90, Y: 65, W: 40, H: 40}, 4, func() {
				p.Fill(geom.Rect{X: 80, Y: 55, W: 60, H: 60}, h.Hex("#22c55e"), 0)
			})

			// Bitmap + SVG
			p.Image(bmp, geom.Rect{X: 136, Y: 96, W: 16, H: 16}, h.Contain)
			p.Image(svgDoc, geom.Rect{X: 136, Y: 64, W: 20, H: 20}, h.Contain)
		},
	}

	cpuImg, err := h.Still(comp, 0, h.Options{Renderer: h.CPU})
	if err != nil {
		t.Fatalf("CPU Still failed: %v", err)
	}
	// Check key regions on CPU
	bg := cpuImg.RGBAAt(2, 2)
	if bg.R != 0x10 || bg.G != 0x14 || bg.B != 0x20 || bg.A != 255 {
		t.Fatalf("unexpected background pixel %+v", bg)
	}
	red := cpuImg.RGBAAt(35, 30)
	if red.R < 240 || red.G > 80 {
		t.Fatalf("expected red fill at (35,30), got %+v", red)
	}
	yellow := cpuImg.RGBAAt(35, 85)
	if yellow.R < 230 || yellow.G < 180 || yellow.B > 50 {
		t.Fatalf("expected yellow circle at (35,85), got %+v", yellow)
	}

	// Verify GPU parity when hardware GPU is available
	gpuImg, err := h.Still(comp, 0, h.Options{Renderer: h.GPU})
	if err != nil {
		t.Logf("GPU unavailable, skipping GPU parity check: %v", err)
		return
	}
	// Interior pixels of solid fill & circle must match closely between CPU and GPU.
	for _, pt := range [][2]int{{2, 2}, {35, 30}, {35, 85}, {110, 85}, {144, 104}} {
		c := cpuImg.RGBAAt(pt[0], pt[1])
		g := gpuImg.RGBAAt(pt[0], pt[1])
		if absDiff(c.R, g.R) > 3 || absDiff(c.G, g.G) > 3 || absDiff(c.B, g.B) > 3 || absDiff(c.A, g.A) > 3 {
			t.Errorf("CPU vs GPU mismatch at (%d,%d): cpu=%+v gpu=%+v", pt[0], pt[1], c, g)
		}
	}
}

func TestTextAndRasterizeSpan(t *testing.T) {
	img, width := h.RasterizeSpan(h.Span{
		Text:  "Haruhikage",
		Style: h.TextStyle{Size: 28, Weight: h.WeightBold},
	}, 256, 64, 8, 240)
	if img == nil || width <= 0 {
		t.Fatalf("RasterizeSpan returned nil or zero width: width=%v", width)
	}
	lit := 0
	for i := 0; i < len(img.Pix); i += 4 {
		if img.Pix[i] > 64 {
			lit++
		}
	}
	if lit < 50 {
		t.Fatalf("expected lit glyph pixels from RasterizeSpan, got %d", lit)
	}

	comp := h.Composition{
		Width: 240, Height: 80, FPS: 30, Frames: 1,
		Background: h.Black,
		Draw: func(p *h.Painter, f h.Frame) {
			layout := p.ShapeText("春日影 Haruhikage", h.TextStyle{Size: 24, Weight: h.WeightBold}, 220)
			p.Text(layout, 10, 20, h.White)
		},
	}
	out, err := h.Still(comp, 0, h.Options{Renderer: h.Auto})
	if err != nil {
		t.Fatalf("Still text failed: %v", err)
	}
	textLit := 0
	for i := 0; i < len(out.Pix); i += 4 {
		if out.Pix[i] > 80 {
			textLit++
		}
	}
	if textLit < 50 {
		t.Fatalf("expected lit text pixels, got %d", textLit)
	}
}

func TestCanvas2DAndCanvas3D(t *testing.T) {
	// Triangle mesh facing the camera at z = 0
	mesh := scene3d.NewMesh(
		[]scene3d.Vertex{
			{Pos: [3]float32{0, 0.7, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{0.5, 0}},
			{Pos: [3]float32{-0.7, -0.7, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{0, 1}},
			{Pos: [3]float32{0.7, -0.7, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{1, 1}},
		},
		nil,
		[]uint32{0, 1, 2},
	)
	identityMat := [16]float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}
	// Camera at (0, 0, 2.5) looking down -Z (OpenGL right-handed column-major)
	viewMat := [16]float32{
		1, 0, 0, 0,
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, -2.5, 1,
	}
	f := float32(1.0 / math.Tan(45.0*math.Pi/360.0))
	near, far := float32(0.1), float32(50.0)
	projMat := [16]float32{
		f, 0, 0, 0,
		0, f, 0, 0,
		0, 0, (far + near) / (near - far), -1,
		0, 0, (2 * far * near) / (near - far), 0,
	}

	for _, tc := range []struct {
		name string
		r    h.Renderer
	}{
		{"CPU", h.CPU},
		{"Auto", h.Auto},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cv2 := h.NewCanvas(64, 64)
			cv3 := h.NewCanvas3D(128, 128)
			comp := h.Composition{
				Width: 128, Height: 128, FPS: 30, Frames: 1,
				Background: h.Black,
				Draw: func(p *h.Painter, f h.Frame) {
					cv2.Draw(p, func(cp *h.Painter) {
						cp.Fill(geom.Rect{X: 0, Y: 0, W: 64, H: 64}, h.Hex("#0088ff"), 0)
					})
					cv3.Draw3D(p, h.Frame3D{
						ClearColor: [4]float32{0.05, 0.05, 0.1, 1},
						Camera: scene3d.Camera{
							View:     viewMat,
							Proj:     projMat,
							Position: [3]float32{0, 0, 2.5},
							Near:     near,
							Far:      far,
							GLDepth:  true,
						},
						Draws: []h.DrawCmd3D{
							{
								Mesh: mesh,
								Material: h.Material3D{
									Kind:      scene3d.MaterialBasic,
									Color:     [4]float32{1, 0.2, 0.2, 1},
									Side:      scene3d.SideDouble,
									DepthTest: true, DepthWrite: true,
								},
								Instances: []scene3d.Instance{{
									World: identityMat,
									Color: [4]float32{1, 1, 1, 1},
								}},
							},
						},
					})
					p.Image(cv3.Bitmap(), geom.Rect{W: 128, H: 128}, h.FillBox)
					p.Image(cv2.Bitmap(), geom.Rect{X: 0, Y: 0, W: 32, H: 32}, h.FillBox)
				},
			}
			img, err := h.Still(comp, 0, h.Options{Renderer: tc.r})
			if err != nil {
				t.Fatalf("Still(%s) failed: %v", tc.name, err)
			}
			// Top-left corner comes from Canvas 2D (#0088ff)
			c2 := img.RGBAAt(16, 16)
			if c2.B < 230 || c2.R > 20 {
				t.Fatalf("expected blue Canvas2D pixel at (16,16), got %+v", c2)
			}
			// Center comes from 3D linear red triangle: linear (1, 0.2, 0.2) -> sRGB ~(255, 124, 124)
			c3 := img.RGBAAt(64, 64)
			if c3.R < 250 || absDiff(c3.G, 124) > 3 || absDiff(c3.B, 124) > 3 {
				t.Fatalf("expected linear->sRGB red Canvas3D triangle ~(255,124,124) at (64,64), got %+v", c3)
			}
		})
	}
}

func TestCustomShaderAndLayerEffect(t *testing.T) {
	fillShader := shader.MustCompile(`
const Tint = uniform.vec4();

function Fragment(pos, ctx) {
	return Tint;
}
`)
	invertFX := shader.MustCompile(`
function ColorEffect(pos, color) {
	return vec4(color.a - color.r, color.a - color.g, color.a - color.b, color.a);
}
`)
	comp := h.Composition{
		Width: 120, Height: 60, FPS: 30, Frames: 1,
		Background: h.Black,
		Draw: func(p *h.Painter, f h.Frame) {
			fillShader.Draw(p, geom.Rect{X: 0, Y: 0, W: 60, H: 60}, shader.Options{Uniforms: map[string]any{"Tint": h.RGB(40, 200, 100)}})

			p.Layer(geom.Rect{X: 60, Y: 0, W: 60, H: 60}, invertFX.Effect(shader.Options{ExactLayerSize: true}), func(lp *h.Painter) {
				lp.Fill(geom.Rect{X: 60, Y: 0, W: 60, H: 60}, h.RGB(255, 0, 0), 0)
			})
		},
	}

	for _, tc := range []struct {
		name string
		r    h.Renderer
	}{
		{"CPU", h.CPU},
		{"Auto", h.Auto},
	} {
		t.Run(tc.name, func(t *testing.T) {
			img, err := h.Still(comp, 0, h.Options{Renderer: tc.r})
			if err != nil {
				t.Fatalf("Still(%s) failed: %v", tc.name, err)
			}
			left := img.RGBAAt(30, 30)
			if absDiff(left.R, 40) > 2 || absDiff(left.G, 200) > 2 || absDiff(left.B, 100) > 2 {
				t.Fatalf("unexpected shader Draw pixel %+v", left)
			}
			// Red (255,0,0) inverted -> Cyan (0,255,255)
			right := img.RGBAAt(90, 30)
			if right.R > 3 || right.G < 252 || right.B < 252 {
				t.Fatalf("unexpected inverted LayerEffect pixel %+v", right)
			}
		})
	}
}

func TestMotionBlurGPUMatchesCPU(t *testing.T) {
	comp := h.Composition{
		Width: 128, Height: 64, FPS: 30, Frames: 10,
		Background: h.Black,
		MotionBlur: h.MotionBlur{Samples: 8, Shutter: 180},
		Draw: func(p *h.Painter, f h.Frame) {
			x := float32(f.Interpolate([]float64{0, 9}, []float64{8, 100}))
			p.Fill(geom.Rect{X: x, Y: 16, W: 24, H: 32}, h.White, 0)
		},
	}

	var cpuFrames, gpuFrames []*image.RGBA
	if err := h.Frames(context.Background(), comp, h.Options{Renderer: h.CPU, Workers: 1, From: 3, To: 6}, func(_ int, img *image.RGBA) error {
		cpuFrames = append(cpuFrames, img)
		return nil
	}); err != nil {
		t.Fatalf("CPU MotionBlur failed: %v", err)
	}
	if err := h.Frames(context.Background(), comp, h.Options{Renderer: h.GPU, Workers: 1, From: 3, To: 6}, func(_ int, img *image.RGBA) error {
		gpuFrames = append(gpuFrames, img)
		return nil
	}); err != nil {
		t.Logf("GPU unavailable, skipping GPU motion blur parity: %v", err)
		return
	}
	if len(cpuFrames) != len(gpuFrames) {
		t.Fatalf("frame count mismatch: cpu=%d gpu=%d", len(cpuFrames), len(gpuFrames))
	}
	for fi := range cpuFrames {
		cPix, gPix := cpuFrames[fi].Pix, gpuFrames[fi].Pix
		maxErr := 0
		for i := range cPix {
			if d := absDiff(cPix[i], gPix[i]); d > maxErr {
				maxErr = d
			}
		}
		if maxErr > 2 {
			t.Errorf("frame %d CPU vs GPU motion blur max channel error = %d (want <= 2)", fi, maxErr)
		}
	}
}

func TestWorkersAndPlayerAndImages(t *testing.T) {
	comp := h.Composition{
		Width: 64, Height: 48, FPS: 30, Frames: 12,
		Draw: func(p *h.Painter, f h.Frame) {
			r := uint8(f.Index() * 20)
			p.Fill(geom.Rect{W: 64, H: 48}, h.RGB(r, 40, 200), 0)
		},
	}

	// Parallel workers
	seen := make([]uint8, 0, 12)
	err := h.Frames(context.Background(), comp, h.Options{Renderer: h.CPU, Workers: 4}, func(idx int, img *image.RGBA) error {
		if idx != len(seen) {
			t.Errorf("out of order frame: got %d want %d", idx, len(seen))
		}
		seen = append(seen, img.RGBAAt(10, 10).R)
		return nil
	})
	if err != nil {
		t.Fatalf("parallel Frames failed: %v", err)
	}
	for i, got := range seen {
		if want := uint8(i * 20); got != want {
			t.Fatalf("frame %d R=%d, want %d", i, got, want)
		}
	}

	// Interactive Player (O(1) Seek, RenderFrame, RenderFrameBGRA, Next)
	player, err := h.NewPlayer(comp, h.PlayerOptions{Renderer: h.Auto})
	if err != nil {
		t.Fatalf("NewPlayer failed: %v", err)
	}
	defer player.Close()
	if player.Duration() != 400*time.Millisecond {
		t.Fatalf("Duration = %v, want 400ms", player.Duration())
	}
	if _, err := player.Seek(200 * time.Millisecond); err != nil {
		t.Fatalf("Seek failed: %v", err)
	}
	pf, err := player.Next()
	if err != nil {
		t.Fatalf("Next after Seek failed: %v", err)
	}
	if pf.Index != 6 || pf.Image.RGBAAt(10, 10).R != 120 {
		t.Fatalf("unexpected frame after seek: index=%d R=%d", pf.Index, pf.Image.RGBAAt(10, 10).R)
	}
	bgra, err := player.RenderFrameBGRA(10, nil)
	if err != nil {
		t.Fatalf("RenderFrameBGRA failed: %v", err)
	}
	// BGRA order: B=200, G=40, R=200, A=255
	if bgra[0] != 200 || bgra[1] != 40 || bgra[2] != 200 || bgra[3] != 255 {
		t.Fatalf("unexpected BGRA pixel %v", bgra[:4])
	}
	player.SeekFrame(11)
	if _, err := player.Next(); err != nil {
		t.Fatalf("last Next failed: %v", err)
	}
	if _, err := player.Next(); err != io.EOF {
		t.Fatalf("expected io.EOF at end, got %v", err)
	}

	// PNG Images export (opaque RGB + transparent premultiplied RGBA round-trip)
	dir := t.TempDir()
	pattern := filepath.Join(dir, "frame-%03d.png")
	if err := h.Images(context.Background(), comp, pattern, h.Options{Renderer: h.CPU, From: 0, To: 3}); err != nil {
		t.Fatalf("Images failed: %v", err)
	}
	for i := range 3 {
		p := filepath.Join(dir, "frame-00"+string(rune('0'+i))+".png")
		f, err := os.Open(p)
		if err != nil {
			t.Fatalf("open PNG frame %d: %v", i, err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			t.Fatalf("decode PNG frame %d: %v", i, err)
		}
		r, g, b, a := img.At(10, 10).RGBA()
		if uint8(r>>8) != uint8(i*20) || uint8(g>>8) != 40 || uint8(b>>8) != 200 || uint8(a>>8) != 255 {
			t.Fatalf("frame %d pixel = (%d,%d,%d,%d), want (%d,40,200,255)", i, r>>8, g>>8, b>>8, a>>8, i*20)
		}
	}

	transComp := h.Composition{
		Width: 64, Height: 32, FPS: 30, Frames: 1, Transparent: true,
		Draw: func(p *h.Painter, _ h.Frame) {
			p.Fill(geom.Rect{X: 8, Y: 4, W: 24, H: 16}, h.RGBA(200, 100, 50, 0.5), 0)
		},
	}
	transPat := filepath.Join(dir, "trans-%03d.png")
	if err := h.Images(context.Background(), transComp, transPat, h.Options{Renderer: h.CPU}); err != nil {
		t.Fatalf("transparent Images failed: %v", err)
	}
	tf, err := os.Open(filepath.Join(dir, "trans-000.png"))
	if err != nil {
		t.Fatalf("open transparent PNG: %v", err)
	}
	timg, err := png.Decode(tf)
	tf.Close()
	if err != nil {
		t.Fatalf("decode transparent PNG: %v", err)
	}
	if _, _, _, a := timg.At(0, 0).RGBA(); a != 0 {
		t.Fatalf("expected transparent corner alpha=0, got %d", a>>8)
	}
	nrgba, ok := timg.(*image.NRGBA)
	if !ok {
		t.Fatalf("expected *image.NRGBA for transparent PNG, got %T", timg)
	}
	px := nrgba.NRGBAAt(16, 10)
	if px.A < 126 || px.A > 129 || px.R < 198 || px.R > 202 || px.G < 98 || px.G > 102 || px.B < 48 || px.B > 52 {
		t.Fatalf("unexpected transparent PNG pixel %+v", px)
	}

	// Raw pixel streaming (RawRGB24, transparent RawRGBA, RawBGRA)
	var rgbBuf bytes.Buffer
	if err := h.Raw(context.Background(), comp, &rgbBuf, h.RawRGB24, h.Options{Renderer: h.CPU, From: 0, To: 2}); err != nil {
		t.Fatalf("Raw RGB24 failed: %v", err)
	}
	if want := 2 * 64 * 48 * 3; rgbBuf.Len() != want {
		t.Fatalf("Raw RGB24 len=%d, want %d", rgbBuf.Len(), want)
	}
	off := (64*48 + 10*64 + 10) * 3 // frame 1, pixel (10,10)
	if b := rgbBuf.Bytes()[off : off+3]; b[0] != 20 || b[1] != 40 || b[2] != 200 {
		t.Fatalf("Raw RGB24 frame 1 pixel = %v, want [20 40 200]", b)
	}

	var rgbaBuf bytes.Buffer
	if err := h.Raw(context.Background(), transComp, &rgbaBuf, h.RawRGBA, h.Options{Renderer: h.CPU}); err != nil {
		t.Fatalf("Raw RGBA failed: %v", err)
	}
	if want := 64 * 32 * 4; rgbaBuf.Len() != want {
		t.Fatalf("Raw RGBA len=%d, want %d", rgbaBuf.Len(), want)
	}
	offA := (10*64 + 16) * 4
	if b := rgbaBuf.Bytes()[offA : offA+4]; b[3] < 126 || b[3] > 129 || b[0] < 198 || b[0] > 202 || b[1] < 98 || b[1] > 102 || b[2] < 48 || b[2] > 52 {
		t.Fatalf("Raw RGBA transparent pixel = %v, want ~[200 100 50 128]", b)
	}
}

func TestVideoExportWithAudio(t *testing.T) {
	// Generate a 0.5s 440Hz sine wave sound.
	const rate = 48000
	samples := make([]float32, rate/2)
	for i := range samples {
		samples[i] = float32(0.25 * math.Sin(2*math.Pi*440*float64(i)/rate))
	}
	tone := audio.NewSound(rate, 1, samples)

	comp := h.Composition{
		Width: 256, Height: 144, FPS: 30, Frames: 15,
		Background: h.Hex("#18181b"),
		Audio: []h.AudioClip{
			{Sound: tone, From: 0, Volume: 0.8},
		},
		Draw: func(p *h.Painter, f h.Frame) {
			x := float32(f.Interpolate([]float64{0, 14}, []float64{10, 110}))
			p.Fill(geom.Rect{X: x, Y: 25, W: 40, H: 40}, h.Hex("#6366f1"), 8)
		},
	}

	out := filepath.Join(t.TempDir(), "test.mp4")
	var lastProgress h.Progress
	err := h.Video(context.Background(), comp, out, h.Options{
		Renderer: h.Auto,
		Progress: func(pr h.Progress) { lastProgress = pr },
	})
	if errors.Is(err, errors.ErrUnsupported) {
		t.Skipf("system video encoder unavailable on this host: %v", err)
	}
	if err != nil {
		t.Fatalf("Video export failed: %v", err)
	}
	info, err := os.Stat(out)
	if err != nil || info.Size() < 1024 {
		t.Fatalf("expected non-empty mp4 output, stat=%v err=%v", info, err)
	}
	if lastProgress.Done != 15 {
		t.Fatalf("expected Progress.Done=15, got %d (renderer=%q)", lastProgress.Done, lastProgress.Renderer)
	}
	t.Logf("Exported %s (%d bytes) using %s", out, info.Size(), lastProgress.Renderer)
}

func TestVideoExportWithMotionBlur(t *testing.T) {
	comp := h.Composition{
		Width: 256, Height: 144, FPS: 30, Frames: 10,
		Background: h.Hex("#09090b"),
		MotionBlur: h.MotionBlur{Samples: 4, Shutter: 180},
		Draw: func(p *h.Painter, f h.Frame) {
			x := float32(f.Interpolate([]float64{0, 9}, []float64{10, 110}))
			p.Fill(geom.Rect{X: x, Y: 25, W: 36, H: 40}, h.Hex("#38bdf8"), 6)
		},
	}
	// Always verify MotionBlur frame accumulation (works on GPU/CPU regardless of system video encoder).
	var gotFrames int
	if err := h.Frames(context.Background(), comp, h.Options{Renderer: h.Auto}, func(idx int, img *image.RGBA) error {
		gotFrames++
		return nil
	}); err != nil {
		t.Fatalf("Frames with MotionBlur failed: %v", err)
	}
	if gotFrames != 10 {
		t.Fatalf("expected 10 motion-blur frames, got %d", gotFrames)
	}

	out := filepath.Join(t.TempDir(), "blur.mp4")
	var last h.Progress
	if err := h.Video(context.Background(), comp, out, h.Options{
		Renderer: h.Auto,
		Progress: func(pr h.Progress) { last = pr },
	}); err != nil {
		if errors.Is(err, errors.ErrUnsupported) {
			t.Skipf("system video encoder unavailable for MotionBlur on this host: %v", err)
		}
		t.Fatalf("Video with MotionBlur failed: %v", err)
	}
	info, err := os.Stat(out)
	if err != nil || info.Size() < 1024 {
		t.Fatalf("expected non-empty motion-blur mp4, stat=%v err=%v", info, err)
	}
	if last.Done != 10 {
		t.Fatalf("expected Progress.Done=10, got %d", last.Done)
	}
	t.Logf("Exported motion-blur %s (%d bytes) using %s", out, info.Size(), last.Renderer)
}
