package gputest

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// Stats3D reports GPU 3D resource allocation and batching counts for tests.
type Stats3D struct {
	CreateBufs     uint64
	CreateTexs     uint64
	OpaqueBatches  int
	FirstBatchInst int
}

// Session3D is a single GPU 3D test renderer bound to a target size.
type Session3D interface {
	Draw(s *scene.Scene) (pix []byte, stride int, err error)
	Stats() Stats3D
	CheckWarnings(t *testing.T)
	Close()
}

// TimedSession3D runs timed steady-state renders for the 1080p determinism test.
type TimedSession3D interface {
	RenderTimed(s *scene.Scene) (time.Duration, error)
	Read() (pix []byte, stride int, err error)
	Stats() Stats3D
	Close()
}

// Backend3D adapts a GPU backend (D3D11, Metal, Vulkan) to the shared 3D test suite.
type Backend3D struct {
	Name            string
	NewSession      func(t *testing.T, w, h int) Session3D
	NewTimedSession func(t *testing.T, w, h int) TimedSession3D
	RenderOnce      func(s *scene.Scene) (pix []byte, stride int, err error)
	RenderWorker    func(w, h int, s *scene.Scene) (pix []byte, err error)
}

// Run3DTests runs the complete 8-test 3D GPU verification suite against b.
func Run3DTests(t *testing.T, b Backend3D) {
	t.Run("DepthBufferOcclusion", func(t *testing.T) { test3DDepthBufferOcclusion(t, b) })
	t.Run("SoftShadowsAndAlphaTest", func(t *testing.T) { test3DSoftShadowsAndAlphaTest(t, b) })
	t.Run("2DStateIsolation", func(t *testing.T) { test3D2DStateIsolation(t, b) })
	t.Run("PBRIBLAndZeroBufferChurn", func(t *testing.T) { test3DPBRIBLAndZeroBufferChurn(t, b) })
	t.Run("1080pGPUTimingAndDeterminism", func(t *testing.T) { test3D1080pGPUTimingAndDeterminism(t, b) })
	t.Run("CustomShaderDisplaceShadowPBRAndBlending", func(t *testing.T) { test3DCustomShader(t, b) })
	t.Run("SupersampleMitchellRCASAndBatching", func(t *testing.T) { test3DSupersampleAndBatching(t, b) })
	t.Run("ToonEdgeAndDynamicSubMesh", func(t *testing.T) { test3DToonEdgeAndDynamicSubMesh(t, b) })
}

func makeUnitQuadMesh3D(size float32) *scene.Mesh3D {
	h := size * 0.5
	return scene.NewMesh3D([]scene.Vertex3D{
		{Pos: [3]float32{-h, -h, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{0, 0}},
		{Pos: [3]float32{h, -h, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{1, 0}},
		{Pos: [3]float32{h, h, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{1, 1}},
		{Pos: [3]float32{-h, h, 0}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{0, 1}},
	}, nil, []uint32{0, 1, 2, 0, 2, 3})
}

func makeSphereMesh3D(r float32, wSeg, hSeg int) *scene.Mesh3D {
	verts := make([]scene.Vertex3D, 0, (wSeg+1)*(hSeg+1))
	idx := make([]uint32, 0, wSeg*hSeg*6)
	for iy := 0; iy <= hSeg; iy++ {
		v := float32(iy) / float32(hSeg)
		phi := float64(v) * math.Pi
		for ix := 0; ix <= wSeg; ix++ {
			u := float32(ix) / float32(wSeg)
			theta := float64(u) * math.Pi * 2
			nx := float32(-math.Cos(theta) * math.Sin(phi))
			ny := float32(math.Cos(phi))
			nz := float32(math.Sin(theta) * math.Sin(phi))
			verts = append(verts, scene.Vertex3D{
				Pos: [3]float32{nx * r, ny * r, nz * r}, Normal: [3]float32{nx, ny, nz}, UV: [2]float32{u, 1 - v},
			})
		}
	}
	stride := uint32(wSeg + 1)
	for iy := 0; iy < hSeg; iy++ {
		for ix := 0; ix < wSeg; ix++ {
			a := uint32(iy)*stride + uint32(ix)
			b, c := a+1, a+stride
			idx = append(idx, a, c, b, b, c, c+1)
		}
	}
	return scene.NewMesh3D(verts, nil, idx)
}

func translateInst3D(x, y, z float32) scene.Instance3D {
	return scene.Instance3D{
		World: [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1},
		Color: [4]float32{1, 1, 1, 1},
	}
}

func perspectiveRHGL(fovDeg, aspect, near, far float32) [16]float32 {
	f := float32(1.0 / math.Tan(float64(fovDeg)*math.Pi/360.0))
	nf := 1.0 / (near - far)
	return [16]float32{
		f / aspect, 0, 0, 0,
		0, f, 0, 0,
		0, 0, (far + near) * nf, -1,
		0, 0, 2 * far * near * nf, 0,
	}
}

func orthoRHGL(left, right, bottom, top, near, far float32) [16]float32 {
	rl, tb, fn := 1.0/(right-left), 1.0/(top-bottom), 1.0/(far-near)
	return [16]float32{
		2 * rl, 0, 0, 0,
		0, 2 * tb, 0, 0,
		0, 0, -2 * fn, 0,
		-(right + left) * rl, -(top + bottom) * tb, -(far + near) * fn, 1,
	}
}

func lookAtRH(eye, target, up [3]float32) [16]float32 {
	sub := func(a, b [3]float32) [3]float32 { return [3]float32{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
	cross := func(a, b [3]float32) [3]float32 {
		return [3]float32{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
	}
	dot := func(a, b [3]float32) float32 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
	norm := func(v [3]float32) [3]float32 {
		l := float32(math.Sqrt(float64(dot(v, v))))
		if l < 1e-6 {
			return [3]float32{0, 0, 1}
		}
		return [3]float32{v[0] / l, v[1] / l, v[2] / l}
	}
	z := norm(sub(eye, target))
	x := norm(cross(up, z))
	y := cross(z, x)
	return [16]float32{
		x[0], y[0], z[0], 0,
		x[1], y[1], z[1], 0,
		x[2], y[2], z[2], 0,
		-dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
	}
}

func defaultCam3D(ex, ey, ez, aspect float32) scene.Camera3D {
	return scene.Camera3D{
		View:     lookAtRH([3]float32{ex, ey, ez}, [3]float32{0, 0, 0}, [3]float32{0, 1, 0}),
		Proj:     perspectiveRHGL(45, aspect, 0.1, 100),
		Position: [3]float32{ex, ey, ez},
		Near:     0.1, Far: 100, GLDepth: true,
	}
}

func sampleBGRA3D(pix []byte, stride, x, y int) (r, g, b, a uint8) {
	off := y*stride + x*4
	return pix[off+2], pix[off+1], pix[off], pix[off+3]
}

func absInt3D(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func wrapCanvas3D(cv *scene.Image) *scene.Scene {
	w, h := float32(cv.W), float32(cv.H)
	return &scene.Scene{
		Width: cv.W, Height: cv.H, Scale: 1,
		Canvases: []*scene.Image{cv},
		Ops: []scene.Op{{
			Kind: scene.OpImage, Rect: scene.Rect{W: w, H: h},
			Image: cv, Src: scene.Rect{W: w, H: h}, Opacity: 1,
		}},
	}
}

func render3D(t *testing.T, sess Session3D, s3d *scene.Scene3D) ([]byte, int) {
	t.Helper()
	cv := scene.NewCanvas3D(s3d.Width, s3d.Height)
	cv.Scene3D = s3d
	pix, stride, err := sess.Draw(wrapCanvas3D(cv))
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}
	return pix, stride
}

func draw3D(t *testing.T, sess Session3D, root *scene.Scene, cv *scene.Image, label string) ([]byte, int) {
	t.Helper()
	cv.Changed()
	pix, stride, err := sess.Draw(root)
	if err != nil {
		t.Fatalf("%s failed: %v", label, err)
	}
	return pix, stride
}

func diffPixels(a, b []byte) int {
	diff := 0
	for i := 0; i < len(a) && i < len(b); i += 4 {
		if a[i] != b[i] || a[i+1] != b[i+1] || a[i+2] != b[i+2] || a[i+3] != b[i+3] {
			diff++
		}
	}
	return diff
}

func tightBGRA(pix []byte, stride, w, h int) []byte {
	rowBytes := w * 4
	if stride == rowBytes && len(pix) == rowBytes*h {
		return pix
	}
	out := make([]byte, rowBytes*h)
	for y := range h {
		copy(out[y*rowBytes:(y+1)*rowBytes], pix[y*stride:y*stride+rowBytes])
	}
	return out
}

// Test 1: Hardware Z-Buffer occlusion + 4x MSAA Resolve.
func test3DDepthBufferOcclusion(t *testing.T, b Backend3D) {
	const w, h = 128, 128
	sess := b.NewSession(t, w, h)
	defer sess.Close()

	quad := makeUnitQuadMesh3D(2.0)
	pix, stride := render3D(t, sess, &scene.Scene3D{
		Width: w, Height: h, MSAA: 4,
		ClearColor:  [4]float32{0, 0, 0, 1},
		ToneMapping: scene.ToneMappingNone,
		Exposure:    1,
		Camera:      defaultCam3D(0, 0, 5, 1),
		Draws: []scene.DrawCmd3D{
			{
				Mesh: quad,
				Material: scene.Material3D{
					Kind: scene.MaterialBasic, Color: [4]float32{1, 0, 0, 1},
					Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
				},
				Instances: []scene.Instance3D{translateInst3D(0, 0, 1)},
			},
			{
				Mesh: quad,
				Material: scene.Material3D{
					Kind: scene.MaterialBasic, Color: [4]float32{0, 0, 1, 1},
					Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
				},
				Instances: []scene.Instance3D{translateInst3D(0, 0, -1)},
			},
		},
	})
	cr, cg, cb, ca := sampleBGRA3D(pix, stride, w/2, h/2)
	if cr < 220 || cg > 20 || cb > 20 || ca < 250 {
		t.Fatalf("Z-Buffer occlusion failed: center pixel=(%d,%d,%d,%d), want red", cr, cg, cb, ca)
	}
	sess.CheckWarnings(t)
}

// Test 2: PCF & VSM soft shadows + alphaTest cutout silhouette shadow.
func test3DSoftShadowsAndAlphaTest(t *testing.T, b Backend3D) {
	const w, h, tw, th = 256, 256, 64, 64
	ringPix := make([]byte, tw*th*4)
	for y := range th {
		for x := range tw {
			if dist := math.Hypot(float64(x)-31.5, float64(y)-31.5); dist >= 11 && dist <= 26 {
				off := (y*tw + x) * 4
				ringPix[off], ringPix[off+1], ringPix[off+2], ringPix[off+3] = 255, 255, 255, 255
			}
		}
	}
	ringImg := scene.NewImageRGBA(tw, th, ringPix)

	for _, tc := range []struct {
		name string
		kind scene.ShadowType3D
	}{{"PCF", scene.ShadowPCF}, {"VSM", scene.ShadowVSM}} {
		t.Run(tc.name, func(t *testing.T) {
			sess := b.NewSession(t, w, h)
			defer sess.Close()

			lightPos := [3]float32{3, 0, 8}
			lightTarget := [3]float32{0, 0, -2}
			lLen := float32(math.Hypot(3, 10))
			lightDir := [3]float32{3 / lLen, 0, 10 / lLen}
			lightVP := scene.MulMat4Col(orthoRHGL(-6, 6, -6, 6, 1, 25), lookAtRH(lightPos, lightTarget, [3]float32{0, 1, 0}))
			camPos := [3]float32{-1.8, 0, 6}
			camTarget := [3]float32{-0.3, 0, -2}

			s3d := &scene.Scene3D{
				Width: w, Height: h, MSAA: 4,
				ClearColor:  [4]float32{0.05, 0.05, 0.08, 1},
				ToneMapping: scene.ToneMappingNone, Exposure: 1, EnvPreset: scene.EnvNone,
				Camera: scene.Camera3D{
					View: lookAtRH(camPos, camTarget, [3]float32{0, 1, 0}),
					Proj: perspectiveRHGL(45, 1, 0.1, 100), Position: camPos,
					Near: 0.1, Far: 100, GLDepth: true,
				},
				Lights: scene.LightRig3D{
					Ambient:  [4]float32{0.18, 0.18, 0.18, 1},
					DirCount: 1,
					DirLights: [4]scene.DirLight3D{{
						Dir: lightDir, Color: [4]float32{1, 1, 1, 0.85},
					}},
					Shadow: scene.ShadowConfig3D{
						Enabled: true, Type: tc.kind, LightIndex: 0, MapSize: 1024,
						Radius: 3.0, Bias: 0.002, NormalBias: 0.02,
						LightViewProj: lightVP, GLDepth: true,
					},
				},
				Draws: []scene.DrawCmd3D{
					{
						Mesh: makeUnitQuadMesh3D(10.0), ReceiveShadow: true,
						Material: scene.Material3D{
							Kind: scene.MaterialPBR, Color: [4]float32{0.9, 0.9, 0.9, 1}, Roughness: 0.95,
							Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
						},
						Instances: []scene.Instance3D{translateInst3D(0, 0, -2)},
					},
					{
						Mesh: makeUnitQuadMesh3D(2.4), CastShadow: true,
						Material: scene.Material3D{
							Kind: scene.MaterialBasic, Color: [4]float32{1, 1, 1, 1}, AlphaTest: 0.5,
							Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
							Map: scene.TextureSlot3D{Image: ringImg, FlipY: true, SRGB: true},
						},
						Instances: []scene.Instance3D{translateInst3D(1.5, 0, 3)},
					},
				},
			}
			pix, stride := render3D(t, sess, s3d)

			vp := scene.MulMat4Col(scene.RemapGLToZO(s3d.Camera.Proj), s3d.Camera.View)
			lumaAtWorld := func(wx, wy, wz float32) int {
				cx := vp[0]*wx + vp[4]*wy + vp[8]*wz + vp[12]
				cy := vp[1]*wx + vp[5]*wy + vp[9]*wz + vp[13]
				cw := vp[3]*wx + vp[7]*wy + vp[11]*wz + vp[15]
				px := min(max(int(math.Round(float64((cx/cw*0.5+0.5)*float32(w)))), 0), w-1)
				py := min(max(int(math.Round(float64((0.5-cy/cw*0.5)*float32(h)))), 0), h-1)
				rr, gg, bb, _ := sampleBGRA3D(pix, stride, px, py)
				return (int(rr) + int(gg) + int(bb)) / 3
			}

			unlitWall := lumaAtWorld(-2.8, 0, -2)
			ringHole := lumaAtWorld(0.0, 0.0, -2)
			ringShadow := lumaAtWorld(0.0, 0.72, -2)
			t.Logf("%s luma: unlitWall=%d, ringHole=%d, ringShadow=%d", tc.name, unlitWall, ringHole, ringShadow)

			if unlitWall-ringShadow < 40 {
				t.Errorf("%s shadow too weak: unlit=%d shadow=%d (diff=%d, want >40)", tc.name, unlitWall, ringShadow, unlitWall-ringShadow)
			}
			if absInt3D(unlitWall-ringHole) > 25 {
				t.Errorf("%s alphaTest failed (center hole shadowed): unlit=%d hole=%d", tc.name, unlitWall, ringHole)
			}
			midCount, lo, hi := 0, ringShadow+8, unlitWall-8
			for step := range 40 {
				if l := lumaAtWorld(0, float32(step)*0.72/39.0, -2); l > lo && l < hi {
					midCount++
				}
			}
			if midCount == 0 {
				t.Errorf("%s shadow edge not soft (no intermediate gray pixels between %d and %d)", tc.name, ringShadow, unlitWall)
			}
			sess.CheckWarnings(t)
		})
	}
}

// Test 3: 2D -> 3D (sampling 2D Canvas RenderTexture) -> 2D overlay state isolation.
func test3D2DStateIsolation(t *testing.T, b Backend3D) {
	const w, h = 160, 160
	sess := b.NewSession(t, w, h)
	defer sess.Close()

	texCanvas := scene.NewCanvas(64, 64)
	texCanvas.Scene.Ops = []scene.Op{{
		Kind: scene.OpFill, Rect: scene.Rect{W: 64, H: 64},
		Color: scene.Color{R: 34, G: 197, B: 94, A: 255}, Opacity: 1,
	}}

	cv3d := scene.NewCanvas3D(w, h)
	cv3d.Scene3D = &scene.Scene3D{
		Width: w, Height: h, MSAA: 4,
		ClearColor:  [4]float32{0, 0, 0, 0},
		ToneMapping: scene.ToneMappingNone, Exposure: 1,
		Camera: defaultCam3D(0, 0, 5, 1),
		Draws: []scene.DrawCmd3D{{
			Mesh: makeUnitQuadMesh3D(2.6),
			Material: scene.Material3D{
				Kind: scene.MaterialBasic, Color: [4]float32{1, 1, 1, 1},
				Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
				Map: scene.TextureSlot3D{Image: texCanvas, FlipY: true, SRGB: true},
			},
			Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
		}},
	}
	root := &scene.Scene{
		Width: w, Height: h, Scale: 1,
		Clear:    scene.Color{R: 29, G: 78, B: 216, A: 255},
		Canvases: []*scene.Image{cv3d},
		Ops: []scene.Op{
			{Kind: scene.OpFill, Rect: scene.Rect{W: w, H: h}, Color: scene.Color{R: 29, G: 78, B: 216, A: 255}, Opacity: 1},
			{Kind: scene.OpImage, Rect: scene.Rect{W: w, H: h}, Image: cv3d, Src: scene.Rect{W: w, H: h}, Opacity: 1},
			{Kind: scene.OpFill, Rect: scene.Rect{X: 40, Y: 70, W: 80, H: 20}, Color: scene.Color{R: 250, G: 204, B: 21, A: 255}, Opacity: 1},
		},
	}
	pix, stride, err := sess.Draw(root)
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}
	br, bg, bb, _ := sampleBGRA3D(pix, stride, 4, 4)
	if bb < 180 || br > 60 {
		t.Errorf("2D background corrupted at corner: (%d,%d,%d), want blue", br, bg, bb)
	}
	gr, gg, gb, _ := sampleBGRA3D(pix, stride, 80, 56)
	if gg < 170 || gr > 70 || gb > 120 {
		t.Errorf("3D RenderTexture quad failed at (80,56): (%d,%d,%d), want green", gr, gg, gb)
	}
	yr, yg, yb, _ := sampleBGRA3D(pix, stride, 80, 80)
	if yr < 220 || yg < 180 || yb > 50 {
		t.Errorf("2D foreground overlay corrupted at (80,80): (%d,%d,%d), want yellow", yr, yg, yb)
	}
	sess.CheckWarnings(t)
}

// Test 4: PBR Clearcoat + HDRI IBL + transparent sorting + zero per-frame GPU alloc churn.
func test3DPBRIBLAndZeroBufferChurn(t *testing.T, b Backend3D) {
	const w, h = 128, 128
	sess := b.NewSession(t, w, h)
	defer sess.Close()

	hdr := make([]float32, 16*8*4)
	for y := range 8 {
		for x := range 16 {
			o := (y*16 + x) * 4
			if y < 4 {
				hdr[o], hdr[o+1], hdr[o+2], hdr[o+3] = 2.0, 2.2, 2.8, 1
			} else {
				hdr[o], hdr[o+1], hdr[o+2], hdr[o+3] = 0.4, 0.3, 0.25, 1
			}
		}
	}
	envMap := scene.NewEnvMap3D(16, 8, hdr)
	quad := makeUnitQuadMesh3D(1.8)
	cv := scene.NewCanvas3D(w, h)
	root := wrapCanvas3D(cv)

	var warm Stats3D
	for frame := range 30 {
		cv.Scene3D = &scene.Scene3D{
			Width: w, Height: h, MSAA: 4,
			ClearColor: [4]float32{0.05, 0.05, 0.08, 1}, ToneMapping: scene.ToneMappingNeutral, Exposure: 1,
			EnvPreset: scene.EnvHDRI, EnvMap: envMap, EnvIntensity: 1, EnvBackground: true,
			Camera: defaultCam3D(0, 0, 5, 1),
			Lights: scene.LightRig3D{
				DirCount:  1,
				DirLights: [4]scene.DirLight3D{{Dir: [3]float32{0.4, 0.7, 0.6}, Color: [4]float32{1, 0.95, 0.9, 1.5}}},
			},
			Draws: []scene.DrawCmd3D{
				{
					Mesh: quad,
					Material: scene.Material3D{
						Kind: scene.MaterialPBR, Color: [4]float32{0.8, 0.85, 0.95, 1},
						Roughness: 0.15, Metalness: 0.7, Clearcoat: 1, ClearcoatRoughness: 0.05,
						Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
					},
					Instances: []scene.Instance3D{translateInst3D(float32(frame)*0.01, 0, 0)},
				},
				{
					Mesh: quad,
					Material: scene.Material3D{
						Kind: scene.MaterialBasic, Color: [4]float32{1, 0.2, 0.4, 0.5},
						Transparent: true, Side: scene.SideDouble, DepthTest: true, DepthWrite: false,
					},
					Instances: []scene.Instance3D{translateInst3D(0, 0, 1.2)},
				},
			},
		}
		draw3D(t, sess, root, cv, "PBR/IBL frame")
		if frame == 0 {
			warm = sess.Stats()
		}
	}
	got := sess.Stats()
	if got.CreateBufs != warm.CreateBufs || got.CreateTexs != warm.CreateTexs {
		t.Fatalf("per-frame GPU allocation churn detected: bufs %d->%d, texs %d->%d",
			warm.CreateBufs, got.CreateBufs, warm.CreateTexs, got.CreateTexs)
	}
	sess.CheckWarnings(t)
}

// Test 5: 1080p 4x MSAA + 2048 PCF shadow + 100 instances + Clearcoat sphere timing & determinism.
func test3D1080pGPUTimingAndDeterminism(t *testing.T, b Backend3D) {
	const w, h = 1920, 1080
	var timed TimedSession3D
	if b.NewTimedSession != nil {
		timed = b.NewTimedSession(t, w, h)
	} else {
		timed = &sessionTimedAdapter{s: b.NewSession(t, w, h)}
	}
	defer timed.Close()

	floor := makeUnitQuadMesh3D(24)
	sphere := makeSphereMesh3D(0.95, 48, 32)
	cube := makeUnitQuadMesh3D(0.35)
	insts := make([]scene.Instance3D, 100)
	for i := range 100 {
		ang := float64(i)/100.0*math.Pi*2 + 0.35
		rad := 3.2 + math.Sin(float64(i)/100.0*math.Pi*6)*0.35
		insts[i] = translateInst3D(float32(math.Cos(ang)*rad), 0.6, float32(math.Sin(ang)*rad))
		insts[i].Color = [4]float32{0.35, 0.7, 0.95, 1}
	}
	lightVP := scene.MulMat4Col(orthoRHGL(-12, 12, -12, 12, 1, 36), lookAtRH([3]float32{6, 10, 9}, [3]float32{0, 0, 0}, [3]float32{0, 1, 0}))

	buildScene := func() (*scene.Scene, *scene.Image) {
		cv := scene.NewCanvas3D(w, h)
		cv.Scene3D = &scene.Scene3D{
			Width: w, Height: h, MSAA: 4,
			ClearColor: [4]float32{0.03, 0.04, 0.08, 1}, ToneMapping: scene.ToneMappingNeutral, Exposure: 1,
			EnvPreset: scene.EnvRoom, EnvIntensity: 1,
			Camera: defaultCam3D(0, 1.8, 7.2, float32(w)/float32(h)),
			Lights: scene.LightRig3D{
				HemiSky: [4]float32{1, 0.97, 0.94, 0.55}, HemiGround: [4]float32{0.12, 0.16, 0.23, 0}, HemiDir: [3]float32{0, 1, 0},
				DirCount:   1,
				DirLights:  [4]scene.DirLight3D{{Dir: [3]float32{0.4, 0.68, 0.61}, Color: [4]float32{1, 1, 1, 1.7}}},
				PointCount: 1,
				PointLights: [8]scene.PointLight3D{{
					Pos: [3]float32{2.2, 1.8, 1.5}, Color: [4]float32{0.96, 0.45, 0.71, 5}, Distance: 12, Decay: 2,
				}},
				Shadow: scene.ShadowConfig3D{
					Enabled: true, Type: scene.ShadowPCF, LightIndex: 0,
					MapSize: 2048, Radius: 2.5, Bias: 0.001, NormalBias: 0.02,
					LightViewProj: lightVP, GLDepth: true,
				},
			},
			Draws: []scene.DrawCmd3D{
				{
					Mesh: floor, ReceiveShadow: true,
					Material: scene.Material3D{
						Kind: scene.MaterialPBR, Color: [4]float32{0.12, 0.16, 0.23, 1},
						Roughness: 0.75, Metalness: 0.15, Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
					},
					Instances: []scene.Instance3D{translateInst3D(0, -0.5, -2)},
				},
				{
					Mesh: sphere, CastShadow: true, ReceiveShadow: true,
					Material: scene.Material3D{
						Kind: scene.MaterialPBR, Color: [4]float32{0.88, 0.11, 0.28, 1},
						Roughness: 0.07, Metalness: 0.15, Clearcoat: 1, ClearcoatRoughness: 0.04,
						Side: scene.SideFront, DepthTest: true, DepthWrite: true,
					},
					Instances: []scene.Instance3D{translateInst3D(0.8, 1.0, 0)},
				},
				{
					Mesh: cube, CastShadow: true, ReceiveShadow: true,
					Material: scene.Material3D{
						Kind: scene.MaterialPBR, Color: [4]float32{1, 1, 1, 1},
						Roughness: 0.22, Metalness: 0.85, Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
					},
					Instances: insts,
				},
			},
		}
		return wrapCanvas3D(cv), cv
	}

	root, cv := buildScene()
	for range 3 {
		cv.Changed()
		if _, err := timed.RenderTimed(root); err != nil {
			t.Fatalf("warmup render failed: %v", err)
		}
	}
	warm := timed.Stats()

	const N = 20
	var total time.Duration
	for range N {
		cv.Changed()
		dt, err := timed.RenderTimed(root)
		if err != nil {
			t.Fatalf("timed render failed: %v", err)
		}
		total += dt
	}
	avgMs := float64(total.Microseconds()) / float64(N) / 1000.0
	t.Logf("%s 1080p 4x MSAA + 2048 PCF shadow + 100 instances + Clearcoat sphere: avg = %.3f ms/frame (%.0f fps)", b.Name, avgMs, 1000.0/max(avgMs, 0.001))

	got := timed.Stats()
	if got.CreateBufs != warm.CreateBufs || got.CreateTexs != warm.CreateTexs {
		t.Fatalf("GPU allocation churn during 1080p steady-state: bufs %d->%d, texs %d->%d",
			warm.CreateBufs, got.CreateBufs, warm.CreateTexs, got.CreateTexs)
	}

	rawA, strideA, err := timed.Read()
	if err != nil {
		t.Fatalf("read A failed: %v", err)
	}
	pixA := tightBGRA(rawA, strideA, w, h)

	if b.RenderOnce != nil {
		root2, _ := buildScene()
		rawB, strideB, err := b.RenderOnce(root2)
		if err != nil {
			t.Fatalf("RenderOnce B failed: %v", err)
		}
		pixB := tightBGRA(rawB, strideB, w, h)
		if !bytes.Equal(pixA, pixB) {
			t.Fatalf("non-deterministic %s 3D render across two devices: %d differing pixels", b.Name, diffPixels(pixA, pixB))
		}
	}

	if b.RenderWorker != nil {
		type wres struct {
			pix []byte
			err error
		}
		ch := make(chan wres, 4)
		for range 4 {
			go func() {
				sc, _ := buildScene()
				out, err := b.RenderWorker(w, h, sc)
				ch <- wres{pix: out, err: err}
			}()
		}
		for k := range 4 {
			res := <-ch
			if res.err != nil {
				t.Fatalf("worker %d failed: %v", k, res.err)
			}
			if !bytes.Equal(pixA, res.pix) {
				t.Fatalf("concurrent %s Frames worker %d differed from single render by %d pixels", b.Name, k, diffPixels(pixA, res.pix))
			}
		}
	}
}

type sessionTimedAdapter struct {
	s       Session3D
	lastPix []byte
	stride  int
}

func (a *sessionTimedAdapter) RenderTimed(sc *scene.Scene) (time.Duration, error) {
	t0 := time.Now()
	pix, stride, err := a.s.Draw(sc)
	a.lastPix, a.stride = pix, stride
	return time.Since(t0), err
}
func (a *sessionTimedAdapter) Read() ([]byte, int, error) { return a.lastPix, a.stride, nil }
func (a *sessionTimedAdapter) Stats() Stats3D             { return a.s.Stats() }
func (a *sessionTimedAdapter) Close()                     { a.s.Close() }

// Test 6: Custom HLSL+MSL displace + surface + shadow + _amEvalPBR + discard + Additive + Wireframe + FlipY.
func test3DCustomShader(t *testing.T, b Backend3D) {
	const w, h = 160, 160
	sess := b.NewSession(t, w, h)
	defer sess.Close()

	dispShader := scene.NewShader3D(scene.Shader3DSpec{
		HLSLUniforms: `
cbuffer UserUniforms : register(b3) {
    float U_shift : packoffset(c0.x);
    float3 U_tint : packoffset(c1.x);
};`,
		HLSLDisplace: `
float3 _user_displace(VertCtx3D v) {
    return v.worldPos + float3(U_shift, 0.0, 0.0);
}`,
		HLSLSurface: `
float4 _user_surface(SurfCtx3D ctx) {
    float4 t = _amSampleTexPS_0(ctx.uv);
    return float4(t.rgb * U_tint, 1.0);
}`,
		MSLUniforms: `
struct _AmUserU {
    float  U_shift;
    float3 U_tint;
};
inline _AmUserU _amLoadUserU(constant float4* _amURegs) {
    _AmUserU u;
    u.U_shift = _amURegs[0].x;
    u.U_tint = _amURegs[1].xyz;
    return u;
}`,
		MSLDisplace: `
inline float3 _user_displace(_AM_VS_PARAMS, VertCtx3D v) {
    return v.worldPos + float3(_u.U_shift, 0.0f, 0.0f);
}`,
		MSLSurface: `
inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) {
    float4 t = _amSampleTexPS_0(ctx.uv);
    return float4(t.rgb * _u.U_tint, 1.0f);
}`,
		GLSLUniforms: `
layout(set = 0, binding = 3, std140) uniform UserUniforms {
    float U_shift;
    float _pad0, _pad1, _pad2;
    vec3  U_tint;
    float _pad3;
};`,
		GLSLDisplace: `
vec3 _user_displace(VertCtx3D v) {
    return v.worldPos + vec3(U_shift, 0.0, 0.0);
}`,
		GLSLSurface: `
vec4 _user_surface(SurfCtx3D ctx) {
    vec4 t = _amSampleTexPS_0(ctx.uv);
    return vec4(t.rgb * U_tint, 1.0);
}`,
		UniformSize: 32, TexCount: 1, HasDisplace: true, HasSurface: true,
	})

	uBuf := make([]byte, 32)
	binary.LittleEndian.PutUint32(uBuf[0:], math.Float32bits(1.4))
	binary.LittleEndian.PutUint32(uBuf[16:], math.Float32bits(0.1))
	binary.LittleEndian.PutUint32(uBuf[20:], math.Float32bits(0.9))
	binary.LittleEndian.PutUint32(uBuf[24:], math.Float32bits(0.2))

	whitePix := bytes.Repeat([]byte{255}, 4*4*4)
	whiteImg := scene.NewImageRGBA(4, 4, whitePix)
	wall, caster := makeUnitQuadMesh3D(10.0), makeUnitQuadMesh3D(1.2)
	lightProj := orthoRHGL(-5, 5, -5, 5, 1, 20)
	lightVP := scene.MulMat4Col(lightProj, lookAtRH([3]float32{0, 0, 10}, [3]float32{0, 0, 0}, [3]float32{0, 1, 0}))

	cv := scene.NewCanvas3D(w, h)
	cv.Scene3D = &scene.Scene3D{
		Width: w, Height: h, MSAA: 4,
		ClearColor: [4]float32{0.05, 0.05, 0.05, 1}, ToneMapping: scene.ToneMappingNone, Exposure: 1, EnvPreset: scene.EnvNone,
		Camera: defaultCam3D(0, 0, 7, 1),
		Lights: scene.LightRig3D{
			Ambient:   [4]float32{0.1, 0.1, 0.1, 1},
			DirCount:  1,
			DirLights: [4]scene.DirLight3D{{Dir: [3]float32{0, 0, 1}, Color: [4]float32{1, 1, 1, 2.0}}},
			Shadow: scene.ShadowConfig3D{
				Enabled: true, Type: scene.ShadowPCF, LightIndex: 0, MapSize: 512,
				Radius: 1.0, Bias: 0.002, NormalBias: 0.01, LightViewProj: lightVP, GLDepth: true,
			},
		},
		Draws: []scene.DrawCmd3D{
			{
				Mesh: wall, ReceiveShadow: true,
				Material: scene.Material3D{
					Kind: scene.MaterialPBR, Color: [4]float32{0.8, 0.8, 0.8, 1}, Roughness: 0.9,
					Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
				},
				Instances: []scene.Instance3D{translateInst3D(0, 0, -2)},
			},
			{
				Mesh: caster, CastShadow: true,
				Material: scene.Material3D{
					Kind: scene.MaterialBasic, Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
					Shader: dispShader, ShaderUniforms: uBuf,
					ShaderTextures: [7]scene.TextureSlot3D{{Image: whiteImg, SRGB: true}},
				},
				Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
			},
		},
	}
	root := wrapCanvas3D(cv)
	pix, stride := draw3D(t, sess, root, cv, "custom displace+surface")
	cr, cg, cb, _ := sampleBGRA3D(pix, stride, 80, 80)
	if cr < 140 || cg < 140 || cb < 140 {
		t.Fatalf("center should be lit white wall after +X displacement, got (%d,%d,%d)", cr, cg, cb)
	}
	dr, dg, db, _ := sampleBGRA3D(pix, stride, 115, 80)
	if dg < 180 || dr > 110 || db > 140 {
		t.Fatalf("displaced caster at (115,80) expected green custom surface, got (%d,%d,%d)", dr, dg, db)
	}

	cv.Scene3D.Lights.Shadow.LightViewProj = scene.MulMat4Col(lightProj, lookAtRH([3]float32{4, 0, 10}, [3]float32{0, 0, 0}, [3]float32{0, 1, 0}))
	cv.Scene3D.Lights.DirLights[0].Dir = [3]float32{0.371, 0, 0.928}
	pixSh, strideSh := draw3D(t, sess, root, cv, "angled shadow")
	lr, _, _, _ := sampleBGRA3D(pixSh, strideSh, 25, 80)
	sr, _, _, _ := sampleBGRA3D(pixSh, strideSh, 93, 80)
	if lr-sr < 35 {
		t.Fatalf("displaced caster shadow did not shift onto wall: lit=(%d) vs shadow=(%d)", lr, sr)
	}

	cutoutPBR := scene.NewShader3D(scene.Shader3DSpec{
		HLSLSurface: `
float4 _user_surface(SurfCtx3D ctx) {
    float2 d = ctx.uv - float2(0.5, 0.5);
    float r = length(d);
    if (r < 0.22 || r > 0.45) { discard; }
    float3 lit = _amEvalPBR(ctx, float3(0.9, 0.3, 0.2), 0.35, 0.1, ctx.worldNormal);
    return float4(lit, 1.0);
}`,
		MSLSurface: `
inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) {
    float2 d = ctx.uv - float2(0.5f, 0.5f);
    float r = length(d);
    if (r < 0.22f || r > 0.45f) { discard_fragment(); }
    float3 env = _amEnvDiffuse(ctx.worldNormal) * 0.05f;
    float3 lit = _amEvalPBR(ctx, float3(0.9f, 0.3f, 0.2f), 0.35f, 0.1f, ctx.worldNormal);
    return float4(lit + env, 1.0f);
}`,
		GLSLSurface: `
vec4 _user_surface(SurfCtx3D ctx) {
    vec2 d = ctx.uv - vec2(0.5, 0.5);
    float r = length(d);
    if (r < 0.22 || r > 0.45) { discard; }
    vec3 lit = _amEvalPBR(ctx, vec3(0.9, 0.3, 0.2), 0.35, 0.1, ctx.worldNormal);
    return vec4(lit, 1.0);
}`,
		HasSurface: true, UsesDiscard: true,
	})
	addGlow := scene.NewShader3D(scene.Shader3DSpec{
		HLSLSurface: `float4 _user_surface(SurfCtx3D ctx) { return float4(0.0, 0.4, 0.8, 0.8); }`,
		MSLSurface:  `inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) { return float4(0.0f, 0.4f, 0.8f, 0.8f); }`,
		GLSLSurface: `vec4 _user_surface(SurfCtx3D ctx) { return vec4(0.0, 0.4, 0.8, 0.8); }`,
		HasSurface:  true,
	})

	cv.Scene3D.Lights.Shadow.LightViewProj = lightVP
	cv.Scene3D.Lights.DirLights[0].Dir = [3]float32{0, 0, 1}
	cv.Scene3D.Camera = defaultCam3D(0, 0, 6.5, 1)
	cv.Scene3D.Draws = []scene.DrawCmd3D{
		{
			Mesh: wall, ReceiveShadow: true,
			Material: scene.Material3D{
				Kind: scene.MaterialPBR, Color: [4]float32{0.85, 0.85, 0.85, 1}, Roughness: 0.9,
				Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
			},
			Instances: []scene.Instance3D{translateInst3D(0, 0, -2)},
		},
		{
			Mesh: makeUnitQuadMesh3D(2.0), CastShadow: true, ReceiveShadow: true,
			Material: scene.Material3D{
				Kind: scene.MaterialPBR, Side: scene.SideDouble, DepthTest: true, DepthWrite: true, Shader: cutoutPBR,
			},
			Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
		},
		{
			Mesh: makeUnitQuadMesh3D(1.5),
			Material: scene.Material3D{
				Kind: scene.MaterialBasic, Side: scene.SideDouble,
				Blending: scene.BlendingAdditive, Transparent: true,
				DepthTest: true, DepthWrite: false, Wireframe: true, Shader: addGlow,
			},
			Instances: []scene.Instance3D{translateInst3D(-2.0, 0, 0.5)},
		},
	}
	pix2, stride2 := draw3D(t, sess, root, cv, "custom PBR+discard+additive+wireframe")
	hr, hg, hb, _ := sampleBGRA3D(pix2, stride2, 80, 80)
	if hr < 140 || hg < 140 || hb < 140 {
		t.Fatalf("cutout ring center (80,80) should be lit wall (discard in forward+shadow), got (%d,%d,%d)", hr, hg, hb)
	}
	rr, rg, rb, _ := sampleBGRA3D(pix2, stride2, 100, 80)
	if rr < 110 || rr <= rb+35 {
		t.Fatalf("cutout ring body (100,80) expected reddish _amEvalPBR output, got (%d,%d,%d)", rr, rg, rb)
	}

	splitPix := make([]byte, 4*4*4)
	for y := range 4 {
		for x := range 4 {
			o := (y*4 + x) * 4
			if y < 2 {
				splitPix[o], splitPix[o+3] = 255, 255
			} else {
				splitPix[o+2], splitPix[o+3] = 255, 255
			}
		}
	}
	splitImg := scene.NewImageRGBA(4, 4, splitPix)
	uvShader := scene.NewShader3D(scene.Shader3DSpec{
		HLSLSurface: `float4 _user_surface(SurfCtx3D ctx) { return _amSampleTexPS_0(ctx.uv); }`,
		MSLSurface:  `inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) { return _amSampleTexPS_0(ctx.uv); }`,
		TexCount:    1, HasSurface: true,
	})
	cv.Scene3D.Draws = []scene.DrawCmd3D{{
		Mesh: makeUnitQuadMesh3D(3.0),
		Material: scene.Material3D{
			Kind: scene.MaterialBasic, Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
			Map:            scene.TextureSlot3D{Image: splitImg, FlipY: true, SRGB: true},
			Shader:         uvShader,
			ShaderTextures: [7]scene.TextureSlot3D{{Image: splitImg, FlipY: true, SRGB: true}},
		},
		Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
	}}
	pix3, stride3 := draw3D(t, sess, root, cv, "custom FlipY orientation")
	tr, _, tb, _ := sampleBGRA3D(pix3, stride3, 80, 62)
	br, _, bb, _ := sampleBGRA3D(pix3, stride3, 80, 98)
	if tr < 200 || tb > 30 || bb < 200 || br > 30 {
		t.Fatalf("custom shader FlipY orientation inverted: top=(%d,*,%d) want red, bottom=(%d,*,%d) want blue", tr, tb, br, bb)
	}
	sess.CheckWarnings(t)
}

// Test 7: GPU supersample={2} Mitchell-Netravali + spatial RCAS + auto-instancing batching + zero churn.
func test3DSupersampleAndBatching(t *testing.T, b Backend3D) {
	const w, h = 160, 160
	sess := b.NewSession(t, w, h)
	defer sess.Close()

	quad := makeUnitQuadMesh3D(0.9)
	cv := scene.NewCanvas3D(w, h)
	cv.Scene3D = &scene.Scene3D{
		Width: w, Height: h, MSAA: 4, Supersample: 2.0, Sharpen: 0.35,
		ClearColor: [4]float32{0.05, 0.05, 0.08, 1}, ToneMapping: scene.ToneMappingNone, Exposure: 1, EnvPreset: scene.EnvNone,
		Camera: defaultCam3D(0, 0, 6, 1),
		Draws: []scene.DrawCmd3D{
			{
				Mesh: quad,
				Material: scene.Material3D{
					Kind: scene.MaterialBasic, Color: [4]float32{1, 0, 0, 1},
					Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
				},
				Instances: []scene.Instance3D{translateInst3D(-1.2, 0, 0)},
			},
			{
				Mesh: quad,
				Material: scene.Material3D{
					Kind: scene.MaterialBasic, Color: [4]float32{0, 1, 0, 1},
					Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
				},
				Instances: []scene.Instance3D{translateInst3D(1.2, 0, 0)},
			},
		},
	}
	root := wrapCanvas3D(cv)
	pix, stride := draw3D(t, sess, root, cv, "supersample+RCAS")
	st := sess.Stats()
	if st.OpaqueBatches != 1 || st.FirstBatchInst != 2 {
		t.Fatalf("expected 2 compatible quads to coalesce into 1 batch of 2 instances, got batches=%d insts=%d",
			st.OpaqueBatches, st.FirstBatchInst)
	}
	lr, lg, lb, _ := sampleBGRA3D(pix, stride, 46, 80)
	rr, rg, rb, _ := sampleBGRA3D(pix, stride, 114, 80)
	if lr < 200 || lg > 30 || lb > 30 {
		t.Fatalf("left coalesced quad expected red, got (%d,%d,%d)", lr, lg, lb)
	}
	if rg < 200 || rr > 30 || rb > 30 {
		t.Fatalf("right coalesced quad expected green, got (%d,%d,%d)", rr, rg, rb)
	}

	draw3D(t, sess, root, cv, "supersample+RCAS frame 2")
	st2 := sess.Stats()
	if st2.CreateTexs != st.CreateTexs || st2.CreateBufs != st.CreateBufs {
		t.Fatalf("supersample+RCAS GPU churn detected: tex %d->%d, buf %d->%d",
			st.CreateTexs, st2.CreateTexs, st.CreateBufs, st2.CreateBufs)
	}
	sess.CheckWarnings(t)
}

// Test 8: MaterialToon + MatCap .spa + MaterialEdge outline + NewDynamicMesh3D sub-mesh slicing with zero churn.
func test3DToonEdgeAndDynamicSubMesh(t *testing.T, b Backend3D) {
	const w, h = 160, 160
	sess := b.NewSession(t, w, h)
	defer sess.Close()

	toonPix := make([]byte, 16*4)
	for y := range 16 {
		o := y * 4
		if y < 8 {
			toonPix[o], toonPix[o+1], toonPix[o+2], toonPix[o+3] = 255, 255, 255, 255
		} else {
			toonPix[o], toonPix[o+1], toonPix[o+2], toonPix[o+3] = 90, 110, 220, 255
		}
	}
	toonImg := scene.NewImageRGBA(1, 16, toonPix)

	matcapPix := make([]byte, 16*16*4)
	for y := range 16 {
		for x := range 16 {
			dx, dy := float64(x-8)/8.0, float64(y-8)/8.0
			v := byte(0)
			if dx*dx+dy*dy < 0.25 {
				v = 110
			}
			o := (y*16 + x) * 4
			matcapPix[o], matcapPix[o+1], matcapPix[o+2], matcapPix[o+3] = v/2, v/2, v, 255
		}
	}
	matcapImg := scene.NewImageRGBA(16, 16, matcapPix)

	buildDualMesh := func(shiftY float32) *scene.Mesh3D {
		var verts []scene.Vertex3D
		var tans [][4]float32
		var idxs []uint32
		addQuad := func(cx, cy, cz, half, edgeScale float32) {
			base := uint32(len(verts))
			verts = append(verts,
				scene.Vertex3D{Pos: [3]float32{cx - half, cy - half, cz}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{0, 0}},
				scene.Vertex3D{Pos: [3]float32{cx + half, cy - half, cz}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{1, 0}},
				scene.Vertex3D{Pos: [3]float32{cx + half, cy + half, cz}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{1, 1}},
				scene.Vertex3D{Pos: [3]float32{cx - half, cy + half, cz}, Normal: [3]float32{0, 0, 1}, UV: [2]float32{0, 1}},
			)
			for range 4 {
				tans = append(tans, [4]float32{1, 0, 0, edgeScale})
			}
			idxs = append(idxs, base, base+1, base+2, base, base+2, base+3)
		}
		addQuad(-1.1, shiftY, 0, 0.75, 1.0)
		addQuad(1.1, shiftY, 0, 0.75, 1.0)
		return scene.NewDynamicMesh3D(0xC0FFEE, verts, tans, idxs)
	}

	makeScene := func(shiftY float32) *scene.Scene3D {
		m := buildDualMesh(shiftY)
		return &scene.Scene3D{
			Width: w, Height: h, MSAA: 4,
			ClearColor: [4]float32{0.05, 0.05, 0.05, 1}, ToneMapping: scene.ToneMappingNone, Exposure: 1, EnvPreset: scene.EnvNone,
			Camera: defaultCam3D(0, 0, 5.5, 1),
			Lights: scene.LightRig3D{
				HemiSky: [4]float32{1, 1, 1, 0.6}, HemiGround: [4]float32{0.7, 0.7, 0.8, 0.6},
				DirCount:  1,
				DirLights: [4]scene.DirLight3D{{Dir: [3]float32{0, 0, 1}, Color: [4]float32{1, 1, 1, 1.1}}},
			},
			Draws: []scene.DrawCmd3D{
				{
					Mesh: m, IndexStart: 0, IndexCount: 6,
					Material: scene.Material3D{
						Kind: scene.MaterialToon, Color: [4]float32{0.9, 0.15, 0.15, 1},
						Specular: [3]float32{0.5, 0.5, 0.5}, SpecularPower: 16, SphereMode: 2,
						ToonMap: scene.TextureSlot3D{Image: toonImg, SRGB: true}, SphereMap: scene.TextureSlot3D{Image: matcapImg, SRGB: true},
						Side: scene.SideDouble, DepthTest: true, DepthWrite: true,
					},
					Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
				},
				{
					Mesh: m, IndexStart: 6, IndexCount: 6,
					Material: scene.Material3D{
						Kind: scene.MaterialToon, Color: [4]float32{0.15, 0.9, 0.2, 1},
						Specular: [3]float32{0.3, 0.3, 0.3}, SpecularPower: 8,
						ToonMap: scene.TextureSlot3D{Image: toonImg, SRGB: true},
						Side:    scene.SideDouble, DepthTest: true, DepthWrite: true,
					},
					Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
				},
				{
					Mesh: m, IndexStart: 0, IndexCount: 6,
					Material: scene.Material3D{
						Kind: scene.MaterialEdge, Color: [4]float32{0.1, 0.1, 0.2, 1},
						EdgeSize: 2.0, Side: scene.SideBack, DepthTest: true, DepthWrite: true,
					},
					Instances: []scene.Instance3D{translateInst3D(0, 0, 0)},
				},
			},
		}
	}

	cv := scene.NewCanvas3D(w, h)
	cv.Scene3D = makeScene(0.0)
	root := wrapCanvas3D(cv)
	pix, stride := draw3D(t, sess, root, cv, "toon/edge dynamic sub-mesh frame 1")
	lr, lg, lb, _ := sampleBGRA3D(pix, stride, 48, 80)
	rr, rg, rb, _ := sampleBGRA3D(pix, stride, 112, 80)
	if lr < 200 || lr <= lg {
		t.Fatalf("left toon+matcap sub-mesh expected bright red, got (%d,%d,%d)", lr, lg, lb)
	}
	if rg < 180 || rg <= rr || rg <= rb {
		t.Fatalf("right toon sub-mesh expected bright green, got (%d,%d,%d)", rr, rg, rb)
	}

	bufBefore := sess.Stats().CreateBufs
	cv.Scene3D = makeScene(0.35)
	draw3D(t, sess, root, cv, "toon/edge dynamic sub-mesh frame 2")
	if got := sess.Stats().CreateBufs; got != bufBefore {
		t.Fatalf("dynamic mesh CacheKey caused GPU buffer churn: %d -> %d", bufBefore, got)
	}
	sess.CheckWarnings(t)
}
