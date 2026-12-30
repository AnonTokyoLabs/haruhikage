//go:build windows

package shader

import (
	"testing"

	hk "github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/d3d11"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

func verifyHLSLPlatform(t *testing.T, hlslSrc string) {
	t.Helper()
	if _, err := d3d11.CompileEffect(hlslSrc); err != nil {
		t.Fatalf("d3d11.CompileEffect failed: %v\n--- HLSL ---\n%s", err, hlslSrc)
	}
}

func TestDirectHLSLVsCPUParity(t *testing.T) {
	js := `
const grad = shader((pos, ctx) => {
  const uv = pos.div(max(ctx.size, vec2(1.0)));
  const r = saturate(uv.x * gain);
  const g = saturate(uv.y * 0.8 + tint.y * 0.2);
  const b = saturate(0.5 + 0.5 * sin(uv.x * 6.2831853));
  return vec4(r, g, b, 1.0);
});
`
	transformed, err := TransformJSShaders("parity.js", js)
	if err != nil {
		t.Fatalf("TransformJSShaders: %v", err)
	}
	astID := extractAstID(t, transformed, "shader.__ast(")
	res, err := CompileAST(CompileASTRequest{
		AstID:     astID,
		EntryKind: "Fragment",
		Externals: map[string]ExtVal{
			"gain": {Kind: ExtNumber, Num: 0.9},
			"tint": {Kind: ExtVec, Lanes: 3, Floats: []float64{0.2, 0.7, 0.4}},
		},
	})
	if err != nil {
		t.Fatalf("CompileAST: %v", err)
	}
	verifyDirectBackends(t, res.Shader)

	renderWith := func(renderer hk.Renderer) []byte {
		comp := hk.Composition{
			Width: 64, Height: 64, FPS: 30, Frames: 1,
			Draw: func(p *hk.Painter, _ hk.Frame) {
				res.Shader.Draw(p, geom.Rect{W: 64, H: 64}, Options{Uniforms: res.Uniforms})
			},
		}
		img, err := hk.Still(comp, 0, hk.Options{Renderer: renderer})
		if err != nil {
			t.Fatalf("Still(%v): %v", renderer, err)
		}
		return img.Pix
	}
	gpuPix := renderWith(hk.GPU)
	cpuPix := renderWith(hk.CPU)
	if len(gpuPix) != len(cpuPix) {
		t.Fatalf("pixel length mismatch: gpu=%d cpu=%d", len(gpuPix), len(cpuPix))
	}
	maxDiff := 0
	for i := range gpuPix {
		d := int(gpuPix[i]) - int(cpuPix[i])
		if d < 0 {
			d = -d
		}
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1 {
		t.Fatalf("GPU HLSL vs CPU interp max channel diff = %d (want <= 1)", maxDiff)
	}
}
