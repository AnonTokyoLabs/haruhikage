//go:generate go run ./internal/gen

package glass

import (
	_ "embed"
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

var (
	//go:embed glass.metal
	metalSource string
	//go:embed glass.hlsl
	hlslSource string
	//go:embed glass.glsl
	glslSource string
	//go:embed blur.metal
	blurMetalSource string
	//go:embed blur.hlsl
	blurHLSLSource string
	//go:embed blur.glsl
	blurGLSLSource string
)

// effect is the Liquid Glass backdrop shader effect.
var effect = &scene.Effect{
	Name:     "glass",
	Backdrop: true,
	Metal:    scene.EffectCode{Source: metalSource, Compiled: metalLibrary, Sum: metalSum},
	HLSL:     scene.EffectCode{Source: hlslSource, Compiled: hlslBytecode, Sum: hlslSum},
	GLSL:     glslSource,
	SPIRV:    scene.EffectCode{Source: glslSource, Compiled: spirvModule, Sum: spirvSum},
	Pixels:   func() scene.EffectPixels { return &pixels{} },
}

var blurEffect = &scene.Effect{
	Name:     "blur",
	Backdrop: true,
	Metal:    scene.EffectCode{Source: blurMetalSource, Compiled: blurMetalLibrary, Sum: blurMetalSum},
	HLSL:     scene.EffectCode{Source: blurHLSLSource, Compiled: blurBytecode, Sum: blurHLSLSum},
	GLSL:     blurGLSLSource,
	SPIRV:    scene.EffectCode{Source: blurGLSLSource, Compiled: blurSPIRVModule, Sum: blurSPIRVSum},
	Pixels:   func() scene.EffectPixels { return &blurPixels{} },
}

type material struct {
	blur                         float32
	bezel, refraction            float32
	low, high, curve, saturation float32
	tint, wideTint               [4]float32
	rim, rimWidth, light         float32
}

func (m *material) params() [5][4]float32 {
	return [5][4]float32{
		{m.bezel, m.refraction, m.rim, m.rimWidth},
		m.tint,
		{m.low, m.high, m.curve, m.saturation},
		{float32(math.Cos(float64(m.light))), float32(math.Sin(float64(m.light)))},
		m.wideTint,
	}
}

func lens(t, bezel float32) float32 {
	if bezel <= 0 || t >= bezel {
		return 0
	}
	u := 1 - max(t, 0)/bezel
	v := 1 - u*u*u*u
	a := sqrt(v * sqrt(v))
	b := u * u * u
	n := sqrt(a*a + b*b)
	s, c := b/n, a/n
	st := s / 1.5
	ct := sqrt(1 - st*st)
	return (s*ct - c*st) / (c*ct + s*st) / 1.1180340
}

func normal(px, py float32, r scene.Rect, radii [4]float32) (gx, gy float32) {
	hx, hy := r.W/2, r.H/2
	cx, cy := px-r.X-hx, py-r.Y-hy
	var rad float32
	switch {
	case cx < 0 && cy < 0:
		rad = radii[0]
	case cx >= 0 && cy < 0:
		rad = radii[1]
	case cx >= 0:
		rad = radii[2]
	default:
		rad = radii[3]
	}
	rad = min(rad*1.5, hx, hy)
	qx, qy := abs(cx)-(hx-rad), abs(cy)-(hy-rad)
	if qx > 0 || qy > 0 {
		mx, my := max(qx, 0), max(qy, 0)
		n := sqrt(mx*mx + my*my)
		return sign(cx) * mx / n, sign(cy) * my / n
	}
	if qx > qy {
		return sign(cx), 0
	}
	return 0, sign(cy)
}

func toneAt(c [3]float32, l, t float32, m *material) [3]float32 {
	k := (m.high - m.low) * m.saturation
	for i := range c {
		c[i] = min(max(t+(c[i]-l)*k, 0), 1)
	}
	return c
}

func sqrt(v float32) float32   { return float32(math.Sqrt(float64(v))) }
func pow(x, y float32) float32 { return float32(math.Pow(float64(x), float64(y))) }

func abs(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

func sign(v float32) float32 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	}
	return 0
}
