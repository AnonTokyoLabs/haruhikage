package gfx3d

import (
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/math/lin"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

// Shared IBL prefilter dimensions across all 3D backends.
const (
	IBLBRDFSize      = 256
	IBLIrradianceW   = 128
	IBLIrradianceH   = 64
	IBLPrefilterW    = 512
	IBLPrefilterH    = 256
	IBLPrefilterMips = 6 // mip 0 (512x256) .. mip 5 (16x8)
)

// PassKind identifies a 3D GPU render pass.
type PassKind uint8

const (
	PassShadowPCF PassKind = iota
	PassShadowVSM
	PassForward
)

// BlendMode identifies a 3D forward pass blend state.
type BlendMode uint8

const (
	BlendOpaque BlendMode = iota
	BlendAlpha
	BlendAdditive
	BlendMultiply
)

// TargetKind identifies render targets used by the 3D post-process chain.
type TargetKind uint8

const (
	TargetCanvas TargetKind = iota
	TargetHDR
	TargetSSResolve
	TargetSSTmp
	TargetSSRCAS
)

// PostStep describes one fullscreen post-process pass (ToneMap / Mitchell / RCAS).
type PostStep struct {
	Shader        ShaderID
	Src           TargetKind
	SrcMSAA       bool
	Dst           TargetKind
	DstW, DstH    int
	Extra         CBExtra
	NeedClampSamp bool
}

// ShadowShaderChoice selects the VS/PS pair and texture needs for a shadow batch.
type ShadowShaderChoice struct {
	VS           ShaderID
	PS           ShaderID
	CustomVS     bool
	CustomPS     bool
	HasPS        bool
	NeedAlphaTex bool
}

// BatchDraw carries all pre-resolved state for a single instanced 3D draw call.
type BatchDraw struct {
	Cmd           *scene.DrawCmd3D
	Mesh          any
	HasTangent    bool
	IndexStart    uint32
	IndexCount    uint32
	StartInst     int
	InstCount     int
	Shader        any
	Mat           CBMaterial
	Blend         BlendMode
	Shadow        ShadowShaderChoice
	FastOpaque    bool
	UseCustomVS   bool
	UseCustomPS   bool
	UserUniforms  []byte
	UserTexImgs   [7]*scene.Image
	UserTexWrap   [7]int
	UserTexNear   [7]int
	UserTexMeta   [7][4]float32
	MatTexImgs    [7]*scene.Image
	MatFlatNormal bool
	MatSampWrap   int
	MatSampNear   int
}

// ComputeRenderSize resolves the internal supersampled render target dimensions.
func ComputeRenderSize(w, h int, supersample float32) (rtW, rtH int, useSS bool) {
	ss := supersample
	if ss <= 1.01 {
		ss = 1
	} else if ss > 2 {
		ss = 2
	}
	rtW = max(w, int(math.Round(float64(w)*float64(ss))))
	rtH = max(h, int(math.Round(float64(h)*float64(ss))))
	return rtW, rtH, rtW > w || rtH > h
}

// PickMSAA selects the highest supported MSAA sample count <= want (default 4).
func PickMSAA(want int, supported func(samples int) bool) int {
	if want <= 0 {
		want = 4
	}
	if want <= 1 {
		return 1
	}
	for _, sc := range [3]int{8, 4, 2} {
		if sc <= want && supported(sc) {
			return sc
		}
	}
	return 1
}

// ClampShadowSize normalizes shadow map resolution across all backends.
func ClampShadowSize(size int) int {
	if size <= 0 {
		return 1024
	}
	return min(max(size, 256), 4096)
}

// WrapIndex maps scene3d.Wrap to [0..2] (Clamp, Repeat, Mirror).
func WrapIndex(w scene3d.Wrap) int {
	switch w {
	case scene3d.WrapRepeat:
		return 1
	case scene3d.WrapMirror:
		return 2
	default:
		return 0
	}
}

// SamplerIdx returns the [0..8] wrap index and [0..1] nearest flag for slot.
func SamplerIdx(slot scene.TextureSlot3D) (wrapIdx, near int) {
	if slot.Nearest {
		near = 1
	}
	return WrapIndex(slot.WrapS)*3 + WrapIndex(slot.WrapT), near
}

// BlendModeFor returns the forward blend mode for a transparent or opaque draw.
func BlendModeFor(m *scene.Material3D, transparent bool) BlendMode {
	if !transparent {
		return BlendOpaque
	}
	switch m.Blending {
	case scene3d.BlendingAdditive:
		return BlendAdditive
	case scene3d.BlendingMultiply:
		return BlendMultiply
	default:
		return BlendAlpha
	}
}

// MaterialTextures resolves the 7 built-in material texture slots, whether slot 1
// falls back to flatNormal (PBR) vs white (Toon), and the primary sampler slot.
func MaterialTextures(m *scene.Material3D) (imgs [7]*scene.Image, flatNormalSlot1 bool, primary scene.TextureSlot3D) {
	slot1, slot2 := m.NormalMap.Image, m.RoughnessMap.Image
	flatNormalSlot1 = true
	if m.Kind == scene3d.MaterialToon {
		slot1, slot2 = m.ToonMap.Image, m.SphereMap.Image
		flatNormalSlot1 = false
	}
	imgs = [7]*scene.Image{
		m.Map.Image, slot1, slot2,
		m.MetalnessMap.Image, m.EmissiveMap.Image, m.AOMap.Image, m.AlphaMap.Image,
	}
	return imgs, flatNormalSlot1, PrimaryTextureSlot(m)
}

// PackUserTextures resolves the 7 custom shader texture slots, samplers, and UserTexMeta.
func PackUserTextures(m *scene.Material3D) (imgs [7]*scene.Image, wrap, near [7]int, meta [7][4]float32) {
	for k := range 7 {
		slot := m.ShaderTextures[k]
		if k == 0 && slot.Image == nil && m.Map.Image != nil {
			slot = m.Map
		}
		imgs[k] = slot.Image
		wrap[k], near[k] = SamplerIdx(slot)
		w, h := float32(1), float32(1)
		if slot.Image != nil && slot.Image.W > 0 && slot.Image.H > 0 {
			w, h = float32(slot.Image.W), float32(slot.Image.H)
		}
		meta[k] = [4]float32{w, h, BoolF32(slot.SRGB), BoolF32(slot.FlipY)}
	}
	return imgs, wrap, near, meta
}

// PackInstances writes coalesced opaque, transparent, and shadow batch instances
// into dst, populating each batch's StartInst and per-command instOffsets.
func PackInstances(
	dst []scene3d.Instance,
	draws []scene.DrawCmd3D,
	opaqueOrder []DrawItem, opaqueBatches []DrawBatch,
	transOrder []DrawItem, transBatches []DrawBatch,
	shadowOrder []ShadowItem, shadowBatches []ShadowBatch,
	instOffsets []int,
) {
	cursor := 0
	writeGroup := func(order []DrawItem, batches []DrawBatch) {
		oi := 0
		for bi := range batches {
			b := &batches[bi]
			b.StartInst = cursor
			rem := b.InstCount
			for rem > 0 && oi < len(order) {
				cmdIdx := order[oi].CmdIdx
				oi++
				d := &draws[cmdIdx]
				instOffsets[cmdIdx] = cursor
				n := len(d.Instances)
				if b.BakeColor {
					mc := d.Material.Color
					for k := range n {
						in := d.Instances[k]
						in.Color = [4]float32{
							in.Color[0] * mc[0], in.Color[1] * mc[1],
							in.Color[2] * mc[2], in.Color[3] * mc[3],
						}
						dst[cursor+k] = in
					}
				} else {
					copy(dst[cursor:], d.Instances)
				}
				cursor += n
				rem -= n
			}
		}
	}
	writeGroup(opaqueOrder, opaqueBatches)
	writeGroup(transOrder, transBatches)
	for bi := range shadowBatches {
		b := &shadowBatches[bi]
		if b.CmdCount <= 1 {
			b.StartInst = instOffsets[b.FirstCmdIdx]
			continue
		}
		b.StartInst = cursor
		for k := range b.CmdCount {
			d := &draws[shadowOrder[b.OrderStart+k].CmdIdx]
			copy(dst[cursor:], d.Instances)
			cursor += len(d.Instances)
		}
	}
}

// SelectShadowShaders chooses built-in/custom VS & PS shaders for a shadow batch.
func SelectShadowShaders(b ShadowBatch, d *scene.DrawCmd3D, isVSM bool) ShadowShaderChoice {
	var c ShadowShaderChoice
	if b.UseCustom {
		if d.Material.Shader != nil && d.Material.Shader.HasDisplace {
			c.CustomVS = true
		} else {
			c.VS = ShaderShadowFullVS
		}
		if b.CustomCutout {
			c.CustomPS = true
			c.HasPS = true
		} else if isVSM {
			c.PS = ShaderShadowVSMPS
			c.HasPS = true
		} else if d.Material.AlphaTest > 0 {
			c.PS = ShaderShadowPCFPS
			c.HasPS = true
		}
	} else {
		c.VS = ShaderShadowVS
		if isVSM {
			c.PS = ShaderShadowVSMPS
			c.HasPS = true
		} else if d.Material.AlphaTest > 0 {
			c.PS = ShaderShadowPCFPS
			c.HasPS = true
		}
	}
	c.NeedAlphaTex = !c.CustomPS && d.Material.AlphaTest > 0
	return c
}

// VSMBlurPasses computes the horizontal & vertical Gaussian blur passes for VSM.
func VSMBlurPasses(size int, radius float32) (pH, pV gpu.Pass, ok bool) {
	if radius <= 0.25 {
		return gpu.Pass{}, gpu.Pass{}, false
	}
	rad := int32(min(max(int(math.Ceil(float64(radius))), 1), 8))
	pH = gpu.Pass{
		Limit:  [2]int32{int32(size - 1), int32(size - 1)},
		Dir:    [2]int32{1, 0},
		Radius: rad,
		Sigma:  radius * 0.5,
	}
	pV = pH
	pV.Dir = [2]int32{0, 1}
	return pH, pV, true
}

// BuildPostSteps constructs the 1..4 fullscreen post-process passes:
// ToneMap(MSAA) -> optional Mitchell H/V -> optional spatial RCAS.
func BuildPostSteps(w, h, rtW, rtH, msaa int, toneMapping scene3d.ToneMapping, exposure, sharpen float32, useSS, useRCAS bool) (steps [4]PostStep, n int) {
	toneDst := TargetCanvas
	if useSS {
		toneDst = TargetSSResolve
	} else if useRCAS {
		toneDst = TargetSSRCAS
	}
	tmShader := ShaderTonemapPS
	if msaa > 1 {
		tmShader = ShaderTonemapMSAAPS
	}
	steps[n] = PostStep{
		Shader:        tmShader,
		Src:           TargetHDR,
		SrcMSAA:       msaa > 1,
		Dst:           toneDst,
		DstW:          rtW,
		DstH:          rtH,
		Extra:         CBExtra{Params: [4]float32{float32(toneMapping), exposure, float32(msaa), 0}},
		NeedClampSamp: msaa <= 1,
	}
	n++

	if useSS {
		steps[n] = PostStep{
			Shader: ShaderMitchellPS,
			Src:    TargetSSResolve,
			Dst:    TargetSSTmp,
			DstW:   w,
			DstH:   rtH,
			Extra: CBExtra{
				Params:  [4]float32{float32(rtW), float32(rtH), float32(w), float32(rtH)},
				Params1: [4]float32{1, 0, float32(rtW) / float32(w), 0},
			},
		}
		n++

		vDst := TargetCanvas
		if useRCAS {
			vDst = TargetSSRCAS
		}
		steps[n] = PostStep{
			Shader: ShaderMitchellPS,
			Src:    TargetSSTmp,
			Dst:    vDst,
			DstW:   w,
			DstH:   h,
			Extra: CBExtra{
				Params:  [4]float32{float32(w), float32(rtH), float32(w), float32(h)},
				Params1: [4]float32{0, 1, float32(rtH) / float32(h), 0},
			},
		}
		n++
	}

	if useRCAS {
		steps[n] = PostStep{
			Shader: ShaderRCASPS,
			Src:    TargetSSRCAS,
			Dst:    TargetCanvas,
			DstW:   w,
			DstH:   h,
			Extra: CBExtra{
				Params:  [4]float32{float32(w), float32(h), 0, 0},
				Params1: [4]float32{0, 0, Clamp01f(sharpen), 0},
			},
		}
		n++
	}
	return steps, n
}

// LinearClearColor converts a straight sRGB clear color into premultiplied linear RGBA.
func LinearClearColor(c [4]float32) [4]float32 {
	a := Clamp01f(c[3])
	return [4]float32{
		SRGBToLinearScalar(c[0]) * a,
		SRGBToLinearScalar(c[1]) * a,
		SRGBToLinearScalar(c[2]) * a,
		a,
	}
}

// BuildCBFrame constructs the per-frame constant buffer plus resolved envPreset & exposure.
func BuildCBFrame(s3 *scene.Scene3D, shadowSize int, shadowActive bool, iblMaxMip float32, hasIBL bool) (cb CBFrame, envPreset scene3d.EnvPreset, exposure float32) {
	proj := lin.Mat4(s3.Camera.Proj)
	if s3.Camera.GLDepth {
		proj = proj.RemapGLToZO()
	}
	viewProj := proj.Mul(s3.Camera.View)
	invViewProj := viewProj.Invert()

	lightVP := lin.Mat4(s3.Lights.Shadow.LightViewProj)
	if s3.Lights.Shadow.GLDepth {
		lightVP = lightVP.RemapGLToZO()
	}

	envPreset = s3.EnvPreset
	if hasIBL {
		envPreset = scene3d.EnvHDRI
	}
	envIntensity := s3.EnvIntensity
	if envIntensity <= 0 && envPreset != scene3d.EnvNone {
		envIntensity = 1
	}
	exposure = s3.Exposure
	if exposure <= 0 {
		exposure = 1
	}

	cb = CBFrame{
		ViewProj:      viewProj,
		InvViewProj:   invViewProj,
		LightViewProj: lightVP,
		View:          s3.Camera.View,
		CameraPos:     [4]float32{s3.Camera.Position[0], s3.Camera.Position[1], s3.Camera.Position[2], s3.EnvRotation},
		EnvParams:     [4]float32{float32(envPreset), envIntensity, s3.EnvBackgroundBlur, 0},
		FogColor:      [4]float32{s3.Fog.Color[0], s3.Fog.Color[1], s3.Fog.Color[2], float32(s3.Fog.Mode)},
		FogParams:     [4]float32{s3.Fog.Near, s3.Fog.Far, s3.Fog.Density, exposure},
		ShadowParams:  [4]float32{float32(s3.Lights.Shadow.Type), 1.0 / float32(shadowSize), s3.Lights.Shadow.Radius, s3.Lights.Shadow.NormalBias},
		ShadowBias:    [4]float32{s3.Lights.Shadow.Bias, float32(s3.Lights.Shadow.LightIndex), BoolF32(shadowActive), 0},
	}
	if hasIBL {
		cb.EnvParams[3] = iblMaxMip
	}
	return cb, envPreset, exposure
}
