// Package scene3d defines device-agnostic 3D geometry, materials, lighting,
// cameras, and custom shader types shared across haruhikage's 3D renderers.
package scene3d

import (
	"crypto/sha256"
	"encoding/hex"
	"sync/atomic"
)

// Vertex is a 32-byte interleaved 3D mesh vertex in right-handed Y-up space.
type Vertex struct {
	Pos    [3]float32
	Normal [3]float32
	UV     [2]float32
}

// Instance is a 96-byte per-instance transform and color override (6 float4s).
// World uses column-major layout (matching Three.js Matrix4.elements).
// Color is a linear RGBA multiplier (default {1, 1, 1, 1}).
// Emissive holds linear RGB + intensity add/override (default {0, 0, 0, 0}).
type Instance struct {
	World    [16]float32
	Color    [4]float32
	Emissive [4]float32
}

var lastMeshID atomic.Uint64

// Mesh is an immutable, device-agnostic indexed triangle mesh shared safely
// across renderers and worker threads. Each GPU renderer uploads and caches
// vertex/index buffers keyed by ID on its own device.
type Mesh struct {
	id       uint64
	cacheKey uint64 // non-zero reuses one dynamic GPU vertex buffer slot per logical skinned/morphed character
	Vertices []Vertex
	Tangents [][4]float32 // optional per-vertex tangent (xyz + handedness w; abs(w) also carries MMD edgeScale)
	Indices  []uint32
}

// NewMesh creates an immutable indexed triangle mesh.
func NewMesh(vertices []Vertex, tangents [][4]float32, indices []uint32) *Mesh {
	return newMeshWithKey(0, vertices, tangents, indices)
}

// NewDynamicMesh creates an immutable per-frame mesh (e.g. skinned or morphed
// character geometry) tagged with cacheKey so GPU backends reuse one dynamic
// vertex buffer slot across frames without CreateBuffer churn.
func NewDynamicMesh(cacheKey uint64, vertices []Vertex, tangents [][4]float32, indices []uint32) *Mesh {
	return newMeshWithKey(cacheKey, vertices, tangents, indices)
}

func newMeshWithKey(cacheKey uint64, vertices []Vertex, tangents [][4]float32, indices []uint32) *Mesh {
	m := &Mesh{
		id:       lastMeshID.Add(1),
		cacheKey: cacheKey,
		Vertices: vertices,
		Indices:  indices,
	}
	if len(tangents) == len(vertices) {
		m.Tangents = tangents
	}
	return m
}

// VertexCount returns the number of vertices in the mesh.
func (m *Mesh) VertexCount() int {
	if m == nil {
		return 0
	}
	return len(m.Vertices)
}

// IndexCount returns the number of triangle indices in the mesh.
func (m *Mesh) IndexCount() int {
	if m == nil {
		return 0
	}
	return len(m.Indices)
}

// ID uniquely identifies this immutable mesh snapshot for GPU buffer caches.
func (m *Mesh) ID() uint64 {
	if m == nil {
		return 0
	}
	return m.id
}

// CacheKey returns the logical dynamic-buffer reuse slot (0 for static meshes).
func (m *Mesh) CacheKey() uint64 {
	if m == nil {
		return 0
	}
	return m.cacheKey
}

var lastEnvMapID atomic.Uint64

// EnvMap holds an immutable equirectangular linear HDR environment map
// (RGBA32F, 4 floats per pixel) shared safely across renderers and workers.
type EnvMap struct {
	id      uint64
	W, H    int
	RGBA32F []float32
}

// NewEnvMap creates an immutable HDR environment map from RGBA32F pixels.
func NewEnvMap(w, h int, rgba32f []float32) *EnvMap {
	return &EnvMap{
		id:      lastEnvMapID.Add(1),
		W:       w,
		H:       h,
		RGBA32F: rgba32f,
	}
}

// ID uniquely identifies the environment map for GPU IBL prefilter caches.
func (e *EnvMap) ID() uint64 {
	if e == nil {
		return 0
	}
	return e.id
}

var lastShaderID atomic.Uint64

// ShaderSpec defines a custom 3D shader program injected into the 3D pipeline
// shell (built-in lighting, shadows, IBL, fog, MSAA, and tone mapping).
type ShaderSpec struct {
	Key          string // optional precomputed cache key (auto-hashed if empty)
	HLSLUniforms string // cbuffer UserUniforms : register(b3) { ... }
	HLSLHelpers  string // user helper functions shared by displace & surface
	HLSLDisplace string // float3 _user_displace(VertCtx3D v) { ... }
	HLSLSurface  string // float4 _user_surface(SurfCtx3D ctx) { ... }
	MSLUniforms  string // struct _AmUserU + _amLoadUserU(constant float4* _amURegs)
	MSLHelpers   string // MSL helper functions shared by displace & surface
	MSLDisplace  string // float3 _user_displace(_AM_VS_PARAMS, VertCtx3D v) { ... }
	MSLSurface   string // float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) { ... }
	GLSLUniforms string // layout(set = 0, binding = 3, std140) uniform UserUniforms { ... };
	GLSLHelpers  string // GLSL 450 helper functions shared by displace & surface
	GLSLDisplace string // vec3 _user_displace(VertCtx3D v) { ... }
	GLSLSurface  string // vec4 _user_surface(SurfCtx3D ctx) { ... }
	UniformSize  int    // 16-byte aligned byte size of b3 / buffer(3) / binding 3
	TexCount     int    // 0..7 user texture slots (t0..t6 / texture(0..6))
	HasDisplace  bool
	HasSurface   bool
	UsesVSTex    bool
	UsesDiscard  bool
}

// Shader is an immutable, device-agnostic custom 3D shader shared safely
// across renderers and worker goroutines.
type Shader struct {
	id uint64
	ShaderSpec
}

// NewShader creates an immutable Shader and computes a deterministic cache Key.
func NewShader(spec ShaderSpec) *Shader {
	if spec.Key == "" {
		h := sha256.New()
		for _, part := range [...]string{
			spec.HLSLUniforms, spec.HLSLHelpers, spec.HLSLDisplace, spec.HLSLSurface,
			spec.MSLUniforms, spec.MSLHelpers, spec.MSLDisplace, spec.MSLSurface,
			spec.GLSLUniforms, spec.GLSLHelpers, spec.GLSLDisplace, spec.GLSLSurface,
		} {
			h.Write([]byte(part))
			h.Write([]byte{0})
		}
		var flags byte
		for i, b := range [...]bool{spec.HasDisplace, spec.HasSurface, spec.UsesVSTex, spec.UsesDiscard} {
			if b {
				flags |= 1 << i
			}
		}
		h.Write([]byte{flags, byte(spec.TexCount)})
		spec.Key = hex.EncodeToString(h.Sum(nil))
	}
	return &Shader{
		id:         lastShaderID.Add(1),
		ShaderSpec: spec,
	}
}

// ID uniquely identifies the custom 3D shader.
func (s *Shader) ID() uint64 {
	if s == nil {
		return 0
	}
	return s.id
}

// Blending controls alpha blending for transparent 3D materials.
type Blending uint8

const (
	BlendingNormal Blending = iota
	BlendingAdditive
	BlendingMultiply
)

// MaterialKind selects the shading model for a 3D draw command.
type MaterialKind uint8

const (
	MaterialBasic MaterialKind = iota // Unlit (MeshBasicMaterial)
	MaterialPBR                       // Metallic-roughness PBR + optional Clearcoat
	MaterialToon                      // Cel / MMD Toon Ramp + MatCap (.sph/.spa) + Blinn-Phong specular
	MaterialEdge                      // Backface normal-extruded outline pass (MMD DrawEdge)
)

// Side controls triangle face culling (front faces are CCW).
type Side uint8

const (
	SideFront  Side = iota // Cull back faces
	SideBack               // Cull front faces
	SideDouble             // No face culling
)

// Wrap controls UV texture addressing mode.
type Wrap uint8

const (
	WrapClamp Wrap = iota
	WrapRepeat
	WrapMirror
)

// ToneMapping selects the HDR-to-LDR tone mapping curve.
type ToneMapping uint8

const (
	ToneMappingNone ToneMapping = iota
	ToneMappingNeutral
	ToneMappingACES
	ToneMappingAgX
)

// ShadowType selects the directional shadow filter.
type ShadowType uint8

const (
	ShadowNone ShadowType = iota
	ShadowPCF             // D32_FLOAT + 16-tap Poisson PCF (zero light bleeding)
	ShadowVSM             // R32G32_FLOAT variance shadow map blurred with 2D blurPS
)

// EnvPreset selects built-in procedural IBL when no HDRI EnvMap is bound.
type EnvPreset uint8

const (
	EnvNone EnvPreset = iota
	EnvRoom
	EnvStudio
	EnvHDRI
)

// Camera defines the active 3D view and projection matrices (column-major).
type Camera struct {
	View     [16]float32
	Proj     [16]float32
	Position [3]float32
	Near     float32
	Far      float32
	// GLDepth indicates Proj outputs OpenGL [-1, 1] clip Z and should be
	// remapped to [0, 1] by D3D11/Metal/Vulkan backends.
	GLDepth bool
}

// DirLight is an infinite directional light. Dir points FROM the surface
// TOWARD the light (unit vector). Color holds linear RGB + intensity in [3].
type DirLight struct {
	Dir   [3]float32
	Color [4]float32
}

// PointLight is an omnidirectional point light with physically-based decay.
type PointLight struct {
	Pos      [3]float32
	Color    [4]float32 // linear RGB + intensity in [3]
	Distance float32    // 0 = infinite range
	Decay    float32    // default 2.0
}

// SpotLight is a cone spotlight. Dir points FROM the light TOWARD the target.
type SpotLight struct {
	Pos      [3]float32
	Dir      [3]float32
	Color    [4]float32 // linear RGB + intensity in [3]
	Distance float32
	Decay    float32
	CosInner float32 // cos(angle * (1 - penumbra))
	CosOuter float32 // cos(angle)
}

// ShadowConfig configures directional shadow mapping.
type ShadowConfig struct {
	Enabled       bool
	Type          ShadowType
	LightIndex    int
	MapSize       int     // default 1024 or 2048
	Radius        float32 // filter radius in shadow texels
	Bias          float32
	NormalBias    float32
	LightViewProj [16]float32 // column-major
	GLDepth       bool
}

// LightRig holds all active lights for a 3D frame.
type LightRig struct {
	Ambient     [4]float32 // linear RGB + intensity
	HemiSky     [4]float32 // linear RGB + intensity
	HemiGround  [4]float32 // linear RGB + unused
	HemiDir     [3]float32 // default {0, 1, 0}
	DirLights   [4]DirLight
	DirCount    int
	PointLights [8]PointLight
	PointCount  int
	SpotLights  [4]SpotLight
	SpotCount   int
	Shadow      ShadowConfig
}

// FogMode selects distance fog calculation.
type FogMode uint8

const (
	FogNone FogMode = iota
	FogLinear
	FogExp2
)

// Fog configures distance fog in linear RGB.
type Fog struct {
	Mode    FogMode
	Color   [3]float32
	Near    float32
	Far     float32
	Density float32
}

// TextureSlot binds a texture handle (such as *haruhikage.Bitmap or internal
// *scene.Image) to a 3D material channel with Three.js-compatible UV transform.
type TextureSlot[T comparable] struct {
	Image    T
	WrapS    Wrap
	WrapT    Wrap
	Repeat   [2]float32 // {0, 0} defaults to {1, 1}
	Offset   [2]float32
	Center   [2]float32
	Rotation float32 // radians
	FlipY    bool    // true matches Three.js Texture.flipY default
	SRGB     bool    // decode sRGB -> Linear on sample
	Nearest  bool    // point sampling instead of anisotropic linear
}

// MapTextureSlot converts a TextureSlot's texture handle via fn while copying
// all sampler and UV transform fields.
func MapTextureSlot[T, U comparable](t TextureSlot[T], fn func(T) U) TextureSlot[U] {
	return TextureSlot[U]{
		Image:    fn(t.Image),
		WrapS:    t.WrapS,
		WrapT:    t.WrapT,
		Repeat:   t.Repeat,
		Offset:   t.Offset,
		Center:   t.Center,
		Rotation: t.Rotation,
		FlipY:    t.FlipY,
		SRGB:     t.SRGB,
		Nearest:  t.Nearest,
	}
}

// Material describes surface shading parameters and texture bindings for a DrawCmd.
type Material[T comparable] struct {
	Kind MaterialKind

	// Base color in linear RGB + opacity alpha [0, 1].
	Color [4]float32
	// Emissive linear RGB + intensity scalar in [3].
	Emissive [4]float32

	// PBR parameters.
	Roughness          float32
	Metalness          float32
	Clearcoat          float32
	ClearcoatRoughness float32
	EnvMapIntensity    float32
	NormalScale        [2]float32
	AOIntensity        float32

	// Toon / MMD parameters.
	Specular      [3]float32 // linear RGB specular color for MaterialToon
	SpecularPower float32    // Blinn-Phong shininess exponent for MaterialToon
	SphereMode    uint8      // 0=none, 1=multiply (.sph), 2=additive (.spa)
	EdgeSize      float32    // distance-adaptive outline thickness for MaterialEdge

	// Rasterization / blending controls.
	AlphaTest   float32 // >0 discards fragments with alpha < AlphaTest
	Side        Side
	Blending    Blending
	Transparent bool
	DepthWrite  bool
	DepthTest   bool
	FlatShading bool
	ToneMapped  bool
	Wireframe   bool
	NoFog       bool

	// Standard texture channels (zero Image means unbound).
	Map          TextureSlot[T]
	NormalMap    TextureSlot[T]
	RoughnessMap TextureSlot[T]
	MetalnessMap TextureSlot[T]
	EmissiveMap  TextureSlot[T]
	AOMap        TextureSlot[T]
	AlphaMap     TextureSlot[T]
	ToonMap      TextureSlot[T] // 1D/2D toon gradient LUT (t1 for MaterialToon)
	SphereMap    TextureSlot[T] // MatCap .sph/.spa sphere map (t2 for MaterialToon)

	// Optional custom 3D shader program, packed b3 uniform bytes (16B aligned),
	// and up to 7 user texture bindings (t0..t6).
	Shader         *Shader
	ShaderUniforms []byte
	ShaderTextures [7]TextureSlot[T]
}

// TexSlot returns a pointer to the standard texture slot for channel index 0..8
// (Map, NormalMap, RoughnessMap, MetalnessMap, EmissiveMap, AOMap, AlphaMap,
// ToonMap, SphereMap), or nil if ch is out of range.
func (m *Material[T]) TexSlot(ch int) *TextureSlot[T] {
	switch ch {
	case 0:
		return &m.Map
	case 1:
		return &m.NormalMap
	case 2:
		return &m.RoughnessMap
	case 3:
		return &m.MetalnessMap
	case 4:
		return &m.EmissiveMap
	case 5:
		return &m.AOMap
	case 6:
		return &m.AlphaMap
	case 7:
		return &m.ToonMap
	case 8:
		return &m.SphereMap
	default:
		return nil
	}
}

// EachImage invokes fn for every non-zero texture bound to m's material slots
// (including custom ShaderTextures when m.Shader != nil).
func (m *Material[T]) EachImage(fn func(T)) {
	var zero T
	for ch := range 9 {
		if img := m.TexSlot(ch).Image; img != zero {
			fn(img)
		}
	}
	if m.Shader != nil {
		for k := range m.ShaderTextures {
			if img := m.ShaderTextures[k].Image; img != zero {
				fn(img)
			}
		}
	}
}

// MapMaterial converts a Material's texture handles via fn while preserving all
// shading parameters.
func MapMaterial[T, U comparable](m *Material[T], fn func(T) U) Material[U] {
	out := Material[U]{
		Kind:               m.Kind,
		Color:              m.Color,
		Emissive:           m.Emissive,
		Roughness:          m.Roughness,
		Metalness:          m.Metalness,
		Clearcoat:          m.Clearcoat,
		ClearcoatRoughness: m.ClearcoatRoughness,
		EnvMapIntensity:    m.EnvMapIntensity,
		NormalScale:        m.NormalScale,
		AOIntensity:        m.AOIntensity,
		Specular:           m.Specular,
		SpecularPower:      m.SpecularPower,
		SphereMode:         m.SphereMode,
		EdgeSize:           m.EdgeSize,
		AlphaTest:          m.AlphaTest,
		Side:               m.Side,
		Blending:           m.Blending,
		Transparent:        m.Transparent,
		DepthWrite:         m.DepthWrite,
		DepthTest:          m.DepthTest,
		FlatShading:        m.FlatShading,
		ToneMapped:         m.ToneMapped,
		Wireframe:          m.Wireframe,
		NoFog:              m.NoFog,
		Shader:             m.Shader,
		ShaderUniforms:     m.ShaderUniforms,
	}
	for ch := range 9 {
		*out.TexSlot(ch) = MapTextureSlot(*m.TexSlot(ch), fn)
	}
	if m.Shader != nil {
		for k := range out.ShaderTextures {
			out.ShaderTextures[k] = MapTextureSlot(m.ShaderTextures[k], fn)
		}
	}
	return out
}

// DrawCmd draws one Mesh (or a sub-mesh index slice when IndexCount > 0)
// with one Material across one or more instances.
type DrawCmd[T comparable] struct {
	Mesh          *Mesh
	IndexStart    uint32 // first index in Mesh.Indices (0 = start)
	IndexCount    uint32 // number of indices to draw (0 = all remaining indices in Mesh.Indices)
	Material      Material[T]
	Instances     []Instance
	RenderOrder   int32
	CastShadow    bool
	ReceiveShadow bool
}

// IndexRange resolves the clamped (start, count) index range for d.
func (d *DrawCmd[T]) IndexRange() (start, count uint32) {
	if d == nil || d.Mesh == nil {
		return 0, 0
	}
	total := uint32(len(d.Mesh.Indices))
	if d.IndexStart >= total {
		return 0, 0
	}
	avail := total - d.IndexStart
	count = d.IndexCount
	if count == 0 || count > avail {
		count = avail
	}
	return d.IndexStart, count
}

// Frame is the complete per-frame 3D scene description.
type Frame[T comparable] struct {
	MSAA              int         // 1, 2, 4, or 8 (0 defaults to 4)
	Supersample       float32     // internal render scale [1..2] downsampled via GPU Mitchell-Netravali (0/1 = off)
	Sharpen           float32     // optional spatial RCAS contrast-adaptive sharpening [0..1]
	ClearColor        [4]float32  // straight sRGB RGBA (alpha 0 = transparent canvas)
	ToneMapping       ToneMapping // default ToneMappingNeutral
	Exposure          float32     // default 1.0
	EnvPreset         EnvPreset
	EnvMap            *EnvMap
	EnvIntensity      float32
	EnvRotation       float32 // Y-axis rotation in radians
	EnvBackground     bool
	EnvBackgroundBlur float32 // [0..1] roughness level for skybox blur
	Camera            Camera
	Lights            LightRig
	Fog               Fog
	Draws             []DrawCmd[T]
}

// EachImage invokes fn for every non-zero texture referenced by f's draws.
func (f *Frame[T]) EachImage(fn func(T)) {
	if f == nil {
		return
	}
	for i := range f.Draws {
		f.Draws[i].Material.EachImage(fn)
	}
}

// MapFrame converts a Frame's draw textures via fn, appending non-empty draws
// into dst (reusing its backing slice).
func MapFrame[T, U comparable](f Frame[T], fn func(T) U, dst []DrawCmd[U]) Frame[U] {
	draws := dst[:0]
	for i := range f.Draws {
		d := &f.Draws[i]
		if d.Mesh == nil || len(d.Instances) == 0 {
			continue
		}
		draws = append(draws, DrawCmd[U]{
			Mesh:          d.Mesh,
			IndexStart:    d.IndexStart,
			IndexCount:    d.IndexCount,
			Material:      MapMaterial(&d.Material, fn),
			Instances:     d.Instances,
			RenderOrder:   d.RenderOrder,
			CastShadow:    d.CastShadow,
			ReceiveShadow: d.ReceiveShadow,
		})
	}
	return Frame[U]{
		MSAA:              f.MSAA,
		Supersample:       f.Supersample,
		Sharpen:           f.Sharpen,
		ClearColor:        f.ClearColor,
		ToneMapping:       f.ToneMapping,
		Exposure:          f.Exposure,
		EnvPreset:         f.EnvPreset,
		EnvMap:            f.EnvMap,
		EnvIntensity:      f.EnvIntensity,
		EnvRotation:       f.EnvRotation,
		EnvBackground:     f.EnvBackground,
		EnvBackgroundBlur: f.EnvBackgroundBlur,
		Camera:            f.Camera,
		Lights:            f.Lights,
		Fog:               f.Fog,
		Draws:             draws,
	}
}
