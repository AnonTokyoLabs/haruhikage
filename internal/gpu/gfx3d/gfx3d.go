// Package gfx3d holds the single-source 3D shader core, HLSL/MSL adapters,
// custom shader shell templates, 16-byte aligned constant buffer layouts,
// draw batching, and shared 3D rendering engine/cache helpers.
package gfx3d

import (
	"bytes"
	"cmp"
	_ "embed"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	mcolor "github.com/AnonTokyoLabs/haruhikage/math/color"
	"github.com/AnonTokyoLabs/haruhikage/math/lin"
)

//go:embed gfx3d_core.shader
var coreShaderSource string

//go:embed gfx3d_hlsl.hlsl
var hlslTemplateSource string

//go:embed gfx3d_custom.hlsl
var hlslCustomTemplateSource string

const (
	builtinSplitMarker    = "// === BUILTIN_ONLY_START ==="
	builtinHeaderMarker   = "// === BUILTIN_HEADER ==="
	builtinEntriesMarker  = "// === BUILTIN_ENTRIES ==="
	emptyUniformsMarker   = "// === EMPTY_UNIFORMS ==="
	customVSEntriesMarker = "// === CUSTOM_VS_ENTRIES ==="
	customPSEntriesMarker = "// === CUSTOM_PS_ENTRIES ==="
)

// ShaderID identifies each of the 15 built-in 3D shaders shared by all backends.
type ShaderID uint8

const (
	ShaderVS ShaderID = iota
	ShaderPS
	ShaderShadowVS
	ShaderShadowFullVS
	ShaderShadowPCFPS
	ShaderShadowVSMPS
	ShaderSkyPS
	ShaderFSVS
	ShaderTonemapPS
	ShaderTonemapMSAAPS
	ShaderMitchellPS
	ShaderRCASPS
	ShaderBRDFLUTPS
	ShaderIBLIrradiancePS
	ShaderIBLPrefilterPS
	NumBuiltinShaders
)

// ShaderSpec describes one built-in 3D shader entry point.
type ShaderSpec struct {
	Entry  string
	Vertex bool
}

// BuiltinShaders lists all 15 built-in 3D shader entry points in ShaderID order.
var BuiltinShaders = [NumBuiltinShaders]ShaderSpec{
	ShaderVS:              {"vs3d", true},
	ShaderPS:              {"ps3d", false},
	ShaderShadowVS:        {"vs3d_shadow", true},
	ShaderShadowFullVS:    {"vs3d_shadow_full", true},
	ShaderShadowPCFPS:     {"ps3d_shadow_pcf", false},
	ShaderShadowVSMPS:     {"ps3d_shadow_vsm", false},
	ShaderSkyPS:           {"ps3d_sky", false},
	ShaderFSVS:            {"vs3d_fs", true},
	ShaderTonemapPS:       {"ps3d_tonemap", false},
	ShaderTonemapMSAAPS:   {"ps3d_tonemap_msaa", false},
	ShaderMitchellPS:      {"ps3d_mitchell", false},
	ShaderRCASPS:          {"ps3d_rcas", false},
	ShaderBRDFLUTPS:       {"ps3d_brdf_lut", false},
	ShaderIBLIrradiancePS: {"ps3d_ibl_irradiance", false},
	ShaderIBLPrefilterPS:  {"ps3d_ibl_prefilter", false},
}

var (
	coreSplitOnce sync.Once
	coreCommonSrc string
	coreBuiltSrc  string

	hlslSrcOnce          sync.Once
	hlslFullSrc          string
	hlslCommonSrc        string
	hlslCustomShellHdr   string
	hlslCustomVSEntries  string
	hlslCustomPSEntries  string
)

func normalizeLF(s string) string { return strings.ReplaceAll(s, "\r\n", "\n") }

func cutSection(s, marker string) (before, after string) {
	before, after, ok := strings.Cut(s, marker)
	if !ok {
		panic("gfx3d: missing shader section marker " + marker)
	}
	return before, after
}

func splitCore() (common, builtin string) {
	coreSplitOnce.Do(func() {
		coreCommonSrc, coreBuiltSrc = cutSection(normalizeLF(coreShaderSource), builtinSplitMarker)
	})
	return coreCommonSrc, coreBuiltSrc
}

func composeBackendSource(header, builtinHeader, entries string) (full, common string) {
	c, b := splitCore()
	common = header + c
	full = common + "\n" + builtinSplitMarker + "\n" + builtinHeader + b + entries
	return full, common
}

func initHLSL() {
	hlslSrcOnce.Do(func() {
		header, rest := cutSection(normalizeLF(hlslTemplateSource), builtinHeaderMarker)
		builtinHdr, entries := cutSection(rest, builtinEntriesMarker)
		hlslFullSrc, hlslCommonSrc = composeBackendSource(header, builtinHdr, entries)

		shellHdr, customRest := cutSection(normalizeLF(hlslCustomTemplateSource), customVSEntriesMarker)
		hlslCustomShellHdr = shellHdr
		hlslCustomVSEntries, hlslCustomPSEntries = cutSection(customRest, customPSEntriesMarker)
	})
}

// Source returns the full built-in 3D HLSL source shared by D3D11 and Vulkan.
func Source() string { initHLSL(); return hlslFullSrc }

// CommonPrefix returns the shared helper/uniform prefix of the 3D HLSL source
// before built-in-only entry points, used as the shell prefix for custom shaders.
func CommonPrefix() string { initHLSL(); return hlslCommonSrc }

// Constant buffer structs (16-byte aligned, matching b0..b3).
type CBFrame struct {
	ViewProj      [16]float32
	InvViewProj   [16]float32
	LightViewProj [16]float32
	View          [16]float32
	CameraPos     [4]float32 // xyz=pos, w=envRotation
	EnvParams     [4]float32 // x=preset, y=intensity, z=bgBlur, w=iblMaxMip
	FogColor      [4]float32 // rgb=linear, w=mode
	FogParams     [4]float32 // x=near, y=far, z=density, w=exposure
	ShadowParams  [4]float32 // x=type, y=invMapSize, z=radius, w=normalBias
	ShadowBias    [4]float32 // x=bias, y=lightIdx, z=enabled, w=0
}

type CBLights struct {
	Ambient    [4]float32
	HemiSky    [4]float32
	HemiGround [4]float32
	HemiDir    [4]float32
	Counts     [4]uint32 // x=dir, y=point, z=spot, w=0
	DirDir     [4][4]float32
	DirColor   [4][4]float32
	PointPos   [8][4]float32
	PointColor [8][4]float32
	SpotPos    [4][4]float32
	SpotDir    [4][4]float32
	SpotColor  [4][4]float32
	SpotExtra  [4][4]float32
}

type CBMaterial struct {
	BaseColor [4]float32
	Emissive  [4]float32
	PBR0      [4]float32 // roughness, metalness, clearcoat, clearcoatRoughness
	PBR1      [4]float32 // envMapIntensity, aoIntensity, alphaTest, edgeSize
	Flags0    [4]float32 // kind, receiveShadow, flatShading, hasTangent
	Flags1    [4]float32 // normalScaleX, normalScaleY, transparent, toneMapped
	TexMask0  [4]float32 // hasMap, hasNormal, hasRough, hasMetal
	TexMask1  [4]float32 // hasEmissive, hasAO, hasAlpha, mapSRGB
	UVRow0    [4]float32 // affine row0 xyz, w=flipY
	UVRow1    [4]float32 // affine row1 xyz, w=emissiveSRGB
}

type CBExtra struct {
	Params  [4]float32
	Params1 [4]float32
}

type DrawItem struct {
	CmdIdx   int
	DepthSq  float32
	Order    int32
	ShaderID uint64
	MeshID   uint64
	MatKind  scene.MaterialKind3D
	Side     scene.Side3D
	DepthW   bool
	DepthT   bool
}

type DrawBatch struct {
	FirstCmdIdx int
	StartInst   int
	InstCount   int
	BakeColor   bool
}

type ShadowItem struct {
	CmdIdx       int
	MeshID       uint64
	IndexStart   uint32
	IndexCount   uint32
	ShaderID     uint64
	FastOpaque   bool
	UseCustom    bool
	CustomCutout bool
}

type ShadowBatch struct {
	FirstCmdIdx  int
	OrderStart   int
	CmdCount     int
	StartInst    int
	InstCount    int
	FastOpaque   bool
	UseCustom    bool
	CustomCutout bool
}

func assembleCustomShader(stageMacro string, shadowPass bool, prefix, shellHeader, uniforms, emptyUniforms, helpers, body, entries string) string {
	var b strings.Builder
	b.WriteString(stageMacro)
	if shadowPass {
		b.WriteString("#define AM_SHADOW_PASS 1\n")
	}
	b.WriteString(prefix)
	b.WriteString(shellHeader)
	if uniforms != "" {
		b.WriteByte('\n')
		b.WriteString(uniforms)
		b.WriteByte('\n')
	} else if emptyUniforms != "" {
		b.WriteString(emptyUniforms)
	}
	if helpers != "" {
		b.WriteByte('\n')
		b.WriteString(helpers)
		b.WriteByte('\n')
	}
	b.WriteByte('\n')
	b.WriteString(body)
	b.WriteByte('\n')
	b.WriteString(entries)
	return b.String()
}

func BuildCustomVSSource(sh *scene.Shader3D) string {
	initHLSL()
	return assembleCustomShader("#define AM_STAGE_VS 1\n", false, hlslCommonSrc, hlslCustomShellHdr, sh.HLSLUniforms, "", sh.HLSLHelpers, sh.HLSLDisplace, hlslCustomVSEntries)
}

func BuildCustomPSSource(sh *scene.Shader3D, shadowPass bool) string {
	initHLSL()
	return assembleCustomShader("#define AM_STAGE_PS 1\n", shadowPass, hlslCommonSrc, hlslCustomShellHdr, sh.HLSLUniforms, "", sh.HLSLHelpers, sh.HLSLSurface, hlslCustomPSEntries)
}

func SameTexSlot(a, b scene.TextureSlot3D) bool {
	return a.Image == b.Image &&
		a.WrapS == b.WrapS && a.WrapT == b.WrapT &&
		a.Repeat == b.Repeat && a.Offset == b.Offset && a.Center == b.Center &&
		a.Rotation == b.Rotation && a.FlipY == b.FlipY && a.SRGB == b.SRGB && a.Nearest == b.Nearest
}

func sameCustomShaderBindings(ma, mb *scene.Material3D) bool {
	if !bytes.Equal(ma.ShaderUniforms, mb.ShaderUniforms) {
		return false
	}
	if ma.Shader != nil && ma.Shader.TexCount > 0 {
		for k := range 7 {
			if !SameTexSlot(ma.ShaderTextures[k], mb.ShaderTextures[k]) {
				return false
			}
		}
	}
	return true
}

func CanCoalesceDraws(a, b *scene.DrawCmd3D) (ok bool, bakeColor bool) {
	if a.Mesh.ID() != b.Mesh.ID() || a.IndexStart != b.IndexStart || a.IndexCount != b.IndexCount || a.ReceiveShadow != b.ReceiveShadow {
		return false, false
	}
	ma, mb := &a.Material, &b.Material
	if ma.Shader != mb.Shader ||
		ma.Side != mb.Side || ma.Blending != mb.Blending ||
		ma.Wireframe != mb.Wireframe || ma.Transparent != mb.Transparent ||
		ma.DepthWrite != mb.DepthWrite || ma.DepthTest != mb.DepthTest ||
		ma.FlatShading != mb.FlatShading || ma.ToneMapped != mb.ToneMapped ||
		ma.NoFog != mb.NoFog || ma.AlphaTest != mb.AlphaTest {
		return false, false
	}
	if ma.Shader != nil {
		return sameCustomShaderBindings(ma, mb), false
	}
	if ma.Kind != mb.Kind ||
		ma.Emissive != mb.Emissive ||
		ma.Roughness != mb.Roughness || ma.Metalness != mb.Metalness ||
		ma.Clearcoat != mb.Clearcoat || ma.ClearcoatRoughness != mb.ClearcoatRoughness ||
		ma.EnvMapIntensity != mb.EnvMapIntensity || ma.NormalScale != mb.NormalScale ||
		ma.AOIntensity != mb.AOIntensity ||
		ma.Specular != mb.Specular || ma.SpecularPower != mb.SpecularPower ||
		ma.SphereMode != mb.SphereMode || ma.EdgeSize != mb.EdgeSize ||
		!SameTexSlot(ma.Map, mb.Map) ||
		!SameTexSlot(ma.NormalMap, mb.NormalMap) ||
		!SameTexSlot(ma.RoughnessMap, mb.RoughnessMap) ||
		!SameTexSlot(ma.MetalnessMap, mb.MetalnessMap) ||
		!SameTexSlot(ma.EmissiveMap, mb.EmissiveMap) ||
		!SameTexSlot(ma.AOMap, mb.AOMap) ||
		!SameTexSlot(ma.AlphaMap, mb.AlphaMap) ||
		!SameTexSlot(ma.ToonMap, mb.ToonMap) ||
		!SameTexSlot(ma.SphereMap, mb.SphereMap) {
		return false, false
	}
	if ma.Color != mb.Color {
		if ma.AlphaTest > 0 {
			return false, false
		}
		return true, true
	}
	return true, false
}

func BuildBatches(draws []scene.DrawCmd3D, order []DrawItem, dst []DrawBatch) []DrawBatch {
	dst = dst[:0]
	for i := 0; i < len(order); {
		firstIdx := order[i].CmdIdx
		first := &draws[firstIdx]
		total := len(first.Instances)
		bake := false
		j := i + 1
		for j < len(order) {
			next := &draws[order[j].CmdIdx]
			ok, needBake := CanCoalesceDraws(first, next)
			if !ok {
				break
			}
			bake = bake || needBake
			total += len(next.Instances)
			j++
		}
		dst = append(dst, DrawBatch{FirstCmdIdx: firstIdx, InstCount: total, BakeColor: bake})
		i = j
	}
	return dst
}

func boolOrder(b bool) int {
	if b {
		return 1
	}
	return 0
}

func CanCoalesceShadowDraws(a, b *scene.DrawCmd3D, aItem, bItem ShadowItem) bool {
	if aItem.MeshID != bItem.MeshID || aItem.IndexStart != bItem.IndexStart || aItem.IndexCount != bItem.IndexCount ||
		aItem.FastOpaque != bItem.FastOpaque || aItem.UseCustom != bItem.UseCustom || aItem.CustomCutout != bItem.CustomCutout {
		return false
	}
	if aItem.FastOpaque {
		return true
	}
	ma, mb := &a.Material, &b.Material
	if ma.Shader != mb.Shader || ma.AlphaTest != mb.AlphaTest {
		return false
	}
	if aItem.UseCustom && !sameCustomShaderBindings(ma, mb) {
		return false
	}
	if ma.AlphaTest > 0 && (ma.Color[3] != mb.Color[3] || !SameTexSlot(ma.Map, mb.Map) || !SameTexSlot(ma.AlphaMap, mb.AlphaMap)) {
		return false
	}
	return true
}

func BuildShadowBatches(
	draws []scene.DrawCmd3D,
	hasMesh func(cmdIdx int) bool,
	order []ShadowItem,
	batches []ShadowBatch,
) ([]ShadowItem, []ShadowBatch, int) {
	order = order[:0]
	batches = batches[:0]
	for i := range draws {
		d := &draws[i]
		if !d.CastShadow || d.Material.Kind == scene.MaterialEdge || len(d.Instances) == 0 || !hasMesh(i) {
			continue
		}
		sh := d.Material.Shader
		var shID uint64
		if sh != nil {
			shID = sh.ID()
		}
		customCutout := sh != nil && sh.HasSurface && (sh.UsesDiscard || d.Material.AlphaTest > 0)
		useCustom := sh != nil && (sh.HasDisplace || customCutout)
		fastOpaque := !useCustom && d.Material.AlphaTest <= 0
		if fastOpaque {
			shID = 0
		}
		order = append(order, ShadowItem{
			CmdIdx: i, MeshID: d.Mesh.ID(), IndexStart: d.IndexStart, IndexCount: d.IndexCount,
			ShaderID: shID, FastOpaque: fastOpaque, UseCustom: useCustom, CustomCutout: customCutout,
		})
	}
	slices.SortStableFunc(order, func(a, b ShadowItem) int {
		return cmp.Or(
			cmp.Compare(boolOrder(!a.FastOpaque), boolOrder(!b.FastOpaque)),
			cmp.Compare(boolOrder(a.UseCustom), boolOrder(b.UseCustom)),
			cmp.Compare(a.ShaderID, b.ShaderID),
			cmp.Compare(a.MeshID, b.MeshID),
			cmp.Compare(a.IndexStart, b.IndexStart),
			cmp.Compare(a.IndexCount, b.IndexCount),
			cmp.Compare(a.CmdIdx, b.CmdIdx),
		)
	})

	extraInst := 0
	for i := 0; i < len(order); {
		first := order[i]
		firstCmd := &draws[first.CmdIdx]
		total := len(firstCmd.Instances)
		j := i + 1
		for j < len(order) {
			next := order[j]
			if !CanCoalesceShadowDraws(firstCmd, &draws[next.CmdIdx], first, next) {
				break
			}
			total += len(draws[next.CmdIdx].Instances)
			j++
		}
		cmdCount := j - i
		if cmdCount > 1 {
			extraInst += total
		}
		batches = append(batches, ShadowBatch{
			FirstCmdIdx: first.CmdIdx, OrderStart: i, CmdCount: cmdCount, InstCount: total,
			FastOpaque: first.FastOpaque, UseCustom: first.UseCustom, CustomCutout: first.CustomCutout,
		})
		i = j
	}
	return order, batches, extraInst
}

func PrimaryTextureSlot(m *scene.Material3D) scene.TextureSlot3D {
	for _, s := range [4]scene.TextureSlot3D{m.Map, m.NormalMap, m.RoughnessMap, m.EmissiveMap} {
		if s.Image != nil {
			return s
		}
	}
	return m.Map
}

func PackMaterial(m *scene.Material3D, hasTangent, receiveShadow, bakeColor bool) CBMaterial {
	emInt := m.Emissive[3]
	if emInt == 0 && (m.Emissive[0] != 0 || m.Emissive[1] != 0 || m.Emissive[2] != 0) {
		emInt = 1
	}
	envInt := m.EnvMapIntensity
	if envInt <= 0 {
		envInt = 1
	}
	aoInt := m.AOIntensity
	if aoInt <= 0 {
		aoInt = 1
	}
	nScale := m.NormalScale
	if nScale[0] == 0 && nScale[1] == 0 {
		nScale = [2]float32{1, 1}
	}

	var uv0, uv1 [4]float32
	if m.Shader != nil && m.Shader.HasSurface {
		uv0 = [4]float32{1, 0, 0, 0}
		uv1 = [4]float32{0, 1, 0, 0}
	} else {
		slot := PrimaryTextureSlot(m)
		rx, ry := slot.Repeat[0], slot.Repeat[1]
		if rx == 0 && ry == 0 {
			rx, ry = 1, 1
		}
		c, s := float32(math.Cos(float64(slot.Rotation))), float32(math.Sin(float64(slot.Rotation)))
		cx, cy, ox, oy := slot.Center[0], slot.Center[1], slot.Offset[0], slot.Offset[1]
		uv0 = [4]float32{rx * c, rx * s, -rx*(c*cx+s*cy) + cx + ox, BoolF32(slot.FlipY)}
		uv1 = [4]float32{-ry * s, ry * c, -ry*(-s*cx+c*cy) + cy + oy, BoolF32(m.EmissiveMap.SRGB)}
	}

	pbr0 := [4]float32{m.Roughness, m.Metalness, m.Clearcoat, m.ClearcoatRoughness}
	pbr1 := [4]float32{envInt, aoInt, m.AlphaTest, m.EdgeSize}
	flags1 := [4]float32{nScale[0], nScale[1], BoolF32(m.Transparent), BoolF32(m.ToneMapped)}
	texMask0 := [4]float32{BoolF32(m.Map.Image != nil), BoolF32(m.NormalMap.Image != nil), BoolF32(m.RoughnessMap.Image != nil), BoolF32(m.MetalnessMap.Image != nil)}
	if m.Kind == scene.MaterialToon {
		spPow := m.SpecularPower
		if spPow <= 0 {
			spPow = 5
		}
		pbr0 = [4]float32{m.Specular[0], m.Specular[1], m.Specular[2], spPow}
		pbr1 = [4]float32{float32(m.SphereMode), aoInt, m.AlphaTest, m.EdgeSize}
		flags1 = [4]float32{BoolF32(m.SphereMap.SRGB), BoolF32(m.SphereMap.FlipY), BoolF32(m.Transparent), BoolF32(m.ToneMapped)}
		texMask0 = [4]float32{BoolF32(m.Map.Image != nil), BoolF32(m.ToonMap.Image != nil), BoolF32(m.SphereMap.Image != nil), BoolF32(m.ToonMap.SRGB)}
	}

	baseColor := m.Color
	if bakeColor {
		baseColor = [4]float32{1, 1, 1, 1}
	}
	return CBMaterial{
		BaseColor: baseColor,
		Emissive:  [4]float32{m.Emissive[0] * emInt, m.Emissive[1] * emInt, m.Emissive[2] * emInt, BoolF32(m.NoFog)},
		PBR0:      pbr0,
		PBR1:      pbr1,
		Flags0:    [4]float32{float32(m.Kind), BoolF32(receiveShadow), BoolF32(m.FlatShading), BoolF32(hasTangent)},
		Flags1:    flags1,
		TexMask0:  texMask0,
		TexMask1:  [4]float32{BoolF32(m.EmissiveMap.Image != nil), BoolF32(m.AOMap.Image != nil), BoolF32(m.AlphaMap.Image != nil), BoolF32(m.Map.SRGB)},
		UVRow0:    uv0,
		UVRow1:    uv1,
	}
}

func PackLights(l *scene.LightRig3D) CBLights {
	ambI, hemiI := l.Ambient[3], l.HemiSky[3]
	hd := l.HemiDir
	if hd == [3]float32{} {
		hd = [3]float32{0, 1, 0}
	}
	out := CBLights{
		Ambient:    [4]float32{l.Ambient[0] * ambI, l.Ambient[1] * ambI, l.Ambient[2] * ambI, 0},
		HemiSky:    [4]float32{l.HemiSky[0] * hemiI, l.HemiSky[1] * hemiI, l.HemiSky[2] * hemiI, 0},
		HemiGround: [4]float32{l.HemiGround[0] * hemiI, l.HemiGround[1] * hemiI, l.HemiGround[2] * hemiI, 0},
		HemiDir:    [4]float32{hd[0], hd[1], hd[2], 0},
		Counts:     [4]uint32{uint32(min(l.DirCount, 4)), uint32(min(l.PointCount, 8)), uint32(min(l.SpotCount, 4)), 0},
	}
	for i := range int(out.Counts[0]) {
		dl := l.DirLights[i]
		out.DirDir[i] = [4]float32{dl.Dir[0], dl.Dir[1], dl.Dir[2], 0}
		out.DirColor[i] = [4]float32{dl.Color[0] * dl.Color[3], dl.Color[1] * dl.Color[3], dl.Color[2] * dl.Color[3], 0}
	}
	for i := range int(out.Counts[1]) {
		pl := l.PointLights[i]
		decay := pl.Decay
		if decay <= 0 {
			decay = 2
		}
		out.PointPos[i] = [4]float32{pl.Pos[0], pl.Pos[1], pl.Pos[2], pl.Distance}
		out.PointColor[i] = [4]float32{pl.Color[0] * pl.Color[3], pl.Color[1] * pl.Color[3], pl.Color[2] * pl.Color[3], decay}
	}
	for i := range int(out.Counts[2]) {
		sl := l.SpotLights[i]
		decay := sl.Decay
		if decay <= 0 {
			decay = 2
		}
		out.SpotPos[i] = [4]float32{sl.Pos[0], sl.Pos[1], sl.Pos[2], sl.Distance}
		out.SpotDir[i] = [4]float32{sl.Dir[0], sl.Dir[1], sl.Dir[2], decay}
		out.SpotColor[i] = [4]float32{sl.Color[0] * sl.Color[3], sl.Color[1] * sl.Color[3], sl.Color[2] * sl.Color[3], sl.CosInner}
		out.SpotExtra[i] = [4]float32{sl.CosOuter, 0, 0, 0}
	}
	return out
}

func BoolF32(b bool) float32 {
	if b {
		return 1
	}
	return 0
}

func DrawIndexRange(d *scene.DrawCmd3D, total uint32) (start, count uint32) {
	if d.IndexStart >= total {
		return 0, 0
	}
	rem := total - d.IndexStart
	if d.IndexCount == 0 || d.IndexCount > rem {
		return d.IndexStart, rem
	}
	return d.IndexStart, d.IndexCount
}

func Clamp01f(v float32) float32 { return min(max(v, 0), 1) }

func SRGBToLinearScalar(c float32) float32 {
	return mcolor.SRGBToLinear32(Clamp01f(c))
}

func RemapGLToZO(m [16]float32) [16]float32    { return lin.Mat4(m).RemapGLToZO() }
func MulMat4Col(a, b [16]float32) [16]float32 { return lin.Mat4(a).Mul(b) }

// InvertMat4Col computes the inverse of a column-major 4x4 matrix via adjugate cofactors.
func InvertMat4Col(m [16]float32) [16]float32 { return lin.Mat4(m).Invert() }
