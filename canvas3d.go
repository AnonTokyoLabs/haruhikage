package haruhikage

import "github.com/AnonTokyoLabs/haruhikage/internal/scene"

// 3D types exported for callers building hardware-accelerated 3D scenes
// composited seamlessly with 2D shapes, text, and custom shader effects.
type (
	Vertex3D       = scene.Vertex3D
	Instance3D     = scene.Instance3D
	Mesh3D         = scene.Mesh3D
	EnvMap3D       = scene.EnvMap3D
	Shader3D       = scene.Shader3D
	MaterialKind3D = scene.MaterialKind3D
	Side3D         = scene.Side3D
	Blending3D     = scene.Blending3D
	Wrap3D         = scene.Wrap3D
	ToneMapping3D  = scene.ToneMapping3D
	ShadowType3D   = scene.ShadowType3D
	EnvPreset3D    = scene.EnvPreset3D
	FogMode3D      = scene.FogMode3D
	Shader3DSpec   = scene.Shader3DSpec
	Camera3D       = scene.Camera3D
	DirLight3D     = scene.DirLight3D
	PointLight3D   = scene.PointLight3D
	SpotLight3D    = scene.SpotLight3D
	ShadowConfig3D = scene.ShadowConfig3D
	LightRig3D     = scene.LightRig3D
	Fog3D          = scene.Fog3D
)

const (
	MaterialBasic = scene.MaterialBasic
	MaterialPBR   = scene.MaterialPBR
	MaterialToon  = scene.MaterialToon
	MaterialEdge  = scene.MaterialEdge

	SideFront  = scene.SideFront
	SideBack   = scene.SideBack
	SideDouble = scene.SideDouble

	BlendingNormal   = scene.BlendingNormal
	BlendingAdditive = scene.BlendingAdditive
	BlendingMultiply = scene.BlendingMultiply

	WrapClamp  = scene.WrapClamp
	WrapRepeat = scene.WrapRepeat
	WrapMirror = scene.WrapMirror

	ToneMappingNone    = scene.ToneMappingNone
	ToneMappingNeutral = scene.ToneMappingNeutral
	ToneMappingACES    = scene.ToneMappingACES
	ToneMappingAgX     = scene.ToneMappingAgX

	ShadowNone = scene.ShadowNone
	ShadowPCF  = scene.ShadowPCF
	ShadowVSM  = scene.ShadowVSM

	EnvNone   = scene.EnvNone
	EnvRoom   = scene.EnvRoom
	EnvStudio = scene.EnvStudio
	EnvHDRI   = scene.EnvHDRI

	FogNone   = scene.FogNone
	FogLinear = scene.FogLinear
	FogExp2   = scene.FogExp2
)

// NewMesh3D creates an immutable indexed triangle mesh.
func NewMesh3D(vertices []Vertex3D, tangents [][4]float32, indices []uint32) *Mesh3D {
	return scene.NewMesh3D(vertices, tangents, indices)
}

// NewDynamicMesh3D creates an immutable per-frame mesh tagged with cacheKey
// so GPU backends reuse one dynamic vertex buffer slot across frames.
func NewDynamicMesh3D(cacheKey uint64, vertices []Vertex3D, tangents [][4]float32, indices []uint32) *Mesh3D {
	return scene.NewDynamicMesh3D(cacheKey, vertices, tangents, indices)
}

// NewEnvMap3D creates an immutable equirectangular linear HDR environment map.
func NewEnvMap3D(w, h int, rgba32f []float32) *EnvMap3D {
	return scene.NewEnvMap3D(w, h, rgba32f)
}

// NewShader3D creates an immutable custom 3D shader program from spec.
func NewShader3D(spec Shader3DSpec) *Shader3D {
	return scene.NewShader3D(spec)
}

// TextureSlot3D binds a Bitmap (static image, Canvas, or Canvas3D) to a 3D material channel.
type TextureSlot3D struct {
	Bitmap   *Bitmap
	WrapS    Wrap3D
	WrapT    Wrap3D
	Repeat   [2]float32
	Offset   [2]float32
	Center   [2]float32
	Rotation float32
	FlipY    bool
	SRGB     bool
	Nearest  bool
}

func (t TextureSlot3D) toScene() scene.TextureSlot3D {
	var img *scene.Image
	if t.Bitmap != nil {
		img = t.Bitmap.img
	}
	return scene.TextureSlot3D{
		Image: img, WrapS: t.WrapS, WrapT: t.WrapT, Repeat: t.Repeat, Offset: t.Offset,
		Center: t.Center, Rotation: t.Rotation, FlipY: t.FlipY, SRGB: t.SRGB, Nearest: t.Nearest,
	}
}

// Material3D describes surface shading and texture bindings for a DrawCmd3D.
type Material3D struct {
	Kind               MaterialKind3D
	Color              [4]float32
	Emissive           [4]float32
	Roughness          float32
	Metalness          float32
	Clearcoat          float32
	ClearcoatRoughness float32
	EnvMapIntensity    float32
	NormalScale        [2]float32
	AOIntensity        float32
	Specular           [3]float32
	SpecularPower      float32
	SphereMode         uint8
	EdgeSize           float32
	AlphaTest          float32
	Side               Side3D
	Blending           Blending3D
	Transparent        bool
	DepthWrite         bool
	DepthTest          bool
	FlatShading        bool
	ToneMapped         bool
	Wireframe          bool
	NoFog              bool

	Map          TextureSlot3D
	NormalMap    TextureSlot3D
	RoughnessMap TextureSlot3D
	MetalnessMap TextureSlot3D
	EmissiveMap  TextureSlot3D
	AOMap        TextureSlot3D
	AlphaMap     TextureSlot3D
	ToonMap      TextureSlot3D
	SphereMap    TextureSlot3D

	Shader         *Shader3D
	ShaderUniforms []byte
	ShaderTextures [7]TextureSlot3D
}

func (m *Material3D) toScene() scene.Material3D {
	var stex [7]scene.TextureSlot3D
	if m.Shader != nil {
		for i := range stex {
			stex[i] = m.ShaderTextures[i].toScene()
		}
	}
	return scene.Material3D{
		Kind: m.Kind, Color: m.Color, Emissive: m.Emissive,
		Roughness: m.Roughness, Metalness: m.Metalness,
		Clearcoat: m.Clearcoat, ClearcoatRoughness: m.ClearcoatRoughness,
		EnvMapIntensity: m.EnvMapIntensity, NormalScale: m.NormalScale, AOIntensity: m.AOIntensity,
		Specular: m.Specular, SpecularPower: m.SpecularPower,
		SphereMode: m.SphereMode, EdgeSize: m.EdgeSize, AlphaTest: m.AlphaTest,
		Side: m.Side, Blending: m.Blending, Transparent: m.Transparent,
		DepthWrite: m.DepthWrite, DepthTest: m.DepthTest, FlatShading: m.FlatShading,
		ToneMapped: m.ToneMapped, Wireframe: m.Wireframe, NoFog: m.NoFog,
		Map: m.Map.toScene(), NormalMap: m.NormalMap.toScene(),
		RoughnessMap: m.RoughnessMap.toScene(), MetalnessMap: m.MetalnessMap.toScene(),
		EmissiveMap: m.EmissiveMap.toScene(), AOMap: m.AOMap.toScene(),
		AlphaMap: m.AlphaMap.toScene(), ToonMap: m.ToonMap.toScene(), SphereMap: m.SphereMap.toScene(),
		Shader: m.Shader, ShaderUniforms: m.ShaderUniforms, ShaderTextures: stex,
	}
}

// DrawCmd3D draws one Mesh3D (or a sub-mesh index slice when IndexCount > 0)
// with one Material3D across Instances.
type DrawCmd3D struct {
	Mesh          *Mesh3D
	IndexStart    uint32
	IndexCount    uint32
	Material      Material3D
	Instances     []Instance3D
	RenderOrder   int32
	CastShadow    bool
	ReceiveShadow bool
}

// Frame3D is the complete per-frame 3D scene description passed to Canvas3D.Draw3D.
type Frame3D struct {
	MSAA              int
	Supersample       float32
	Sharpen           float32
	ClearColor        [4]float32
	ToneMapping       ToneMapping3D
	Exposure          float32
	EnvPreset         EnvPreset3D
	EnvMap            *EnvMap3D
	EnvIntensity      float32
	EnvRotation       float32
	EnvBackground     bool
	EnvBackgroundBlur float32
	Camera            Camera3D
	Lights            LightRig3D
	Fog               Fog3D
	Draws             []DrawCmd3D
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
	s3.Width, s3.Height = cv.img.W, cv.img.H
	s3.MSAA, s3.Supersample, s3.Sharpen = f.MSAA, f.Supersample, f.Sharpen
	s3.ClearColor, s3.ToneMapping = f.ClearColor, f.ToneMapping
	s3.Exposure = f.Exposure
	if s3.Exposure <= 0 {
		s3.Exposure = 1
	}
	s3.EnvPreset, s3.EnvMap = f.EnvPreset, f.EnvMap
	s3.EnvIntensity, s3.EnvRotation = f.EnvIntensity, f.EnvRotation
	s3.EnvBackground, s3.EnvBackgroundBlur = f.EnvBackground, f.EnvBackgroundBlur
	s3.Camera, s3.Lights, s3.Fog = f.Camera, f.Lights, f.Fog

	draws := s3.Draws[:0]
	for i := range f.Draws {
		d := &f.Draws[i]
		if d.Mesh == nil || len(d.Instances) == 0 {
			continue
		}
		draws = append(draws, scene.DrawCmd3D{
			Mesh: d.Mesh, IndexStart: d.IndexStart, IndexCount: d.IndexCount,
			Material: d.Material.toScene(), Instances: d.Instances,
			RenderOrder: d.RenderOrder, CastShadow: d.CastShadow, ReceiveShadow: d.ReceiveShadow,
		})
	}
	s3.Draws = draws

	cv.img.Changed()
	p.top.Canvases = append(p.top.Canvases, cv.img)
}
