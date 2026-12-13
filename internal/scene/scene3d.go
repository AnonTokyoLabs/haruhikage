package scene

import (
	"crypto/sha256"
	"encoding/hex"
	"sync/atomic"

	"github.com/AnonTokyoLabs/haruhikage/math/lin"
)

// Vertex3D is a 32-byte interleaved 3D mesh vertex in right-handed Y-up space.
type Vertex3D struct {
	Pos    [3]float32
	Normal [3]float32
	UV     [2]float32
}

// Instance3D is a 96-byte per-instance transform and color override (6 float4s).
// World uses column-major layout (matching Three.js Matrix4.elements).
// Color is a linear RGBA multiplier (default {1, 1, 1, 1}).
// Emissive holds linear RGB + intensity add/override (default {0, 0, 0, 0}).
type Instance3D struct {
	World    [16]float32
	Color    [4]float32
	Emissive [4]float32
}

var lastMesh3DID atomic.Uint64

// Mesh3D is an immutable, device-agnostic indexed triangle mesh shared safely
// across renderers and worker threads. Each GPU renderer uploads and caches
// vertex/index buffers keyed by ID on its own device.
type Mesh3D struct {
	id       uint64
	cacheKey uint64 // non-zero reuses one dynamic GPU vertex buffer slot per logical skinned/morphed character
	Vertices []Vertex3D
	Tangents [][4]float32 // optional per-vertex tangent (xyz + handedness w; abs(w) also carries MMD edgeScale)
	Indices  []uint32
}

// NewMesh3D creates an immutable Mesh3D.
func NewMesh3D(vertices []Vertex3D, tangents [][4]float32, indices []uint32) *Mesh3D {
	return newMesh3DWithKey(0, vertices, tangents, indices)
}

// NewDynamicMesh3D creates an immutable per-frame Mesh3D (e.g. skinned or
// morphed character geometry) tagged with cacheKey so GPU backends reuse one
// dynamic vertex buffer slot across frames without CreateBuffer churn.
func NewDynamicMesh3D(cacheKey uint64, vertices []Vertex3D, tangents [][4]float32, indices []uint32) *Mesh3D {
	return newMesh3DWithKey(cacheKey, vertices, tangents, indices)
}

func newMesh3DWithKey(cacheKey uint64, vertices []Vertex3D, tangents [][4]float32, indices []uint32) *Mesh3D {
	m := &Mesh3D{
		id:       lastMesh3DID.Add(1),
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
func (m *Mesh3D) VertexCount() int {
	if m == nil {
		return 0
	}
	return len(m.Vertices)
}

// IndexCount returns the number of triangle indices in the mesh.
func (m *Mesh3D) IndexCount() int {
	if m == nil {
		return 0
	}
	return len(m.Indices)
}

// ID uniquely identifies this immutable mesh snapshot for GPU buffer caches.
func (m *Mesh3D) ID() uint64 {
	if m == nil {
		return 0
	}
	return m.id
}

// CacheKey returns the logical dynamic-buffer reuse slot (0 for static meshes).
func (m *Mesh3D) CacheKey() uint64 {
	if m == nil {
		return 0
	}
	return m.cacheKey
}

var lastEnvMap3DID atomic.Uint64

// EnvMap3D holds an immutable equirectangular linear HDR environment map
// (RGBA32F, 4 floats per pixel) shared safely across renderers and workers.
type EnvMap3D struct {
	id      uint64
	W, H    int
	RGBA32F []float32
}

// NewEnvMap3D creates an immutable HDR environment map from RGBA32F pixels.
func NewEnvMap3D(w, h int, rgba32f []float32) *EnvMap3D {
	return &EnvMap3D{
		id:      lastEnvMap3DID.Add(1),
		W:       w,
		H:       h,
		RGBA32F: rgba32f,
	}
}

// ID uniquely identifies the environment map for GPU IBL prefilter caches.
func (e *EnvMap3D) ID() uint64 {
	if e == nil {
		return 0
	}
	return e.id
}

var lastShader3DID atomic.Uint64

// Shader3DSpec defines a custom 3D shader program injected into the 3D pipeline
// shell (built-in lighting, shadows, IBL, fog, MSAA, and tone mapping).
type Shader3DSpec struct {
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

// Shader3D is an immutable, device-agnostic custom 3D shader shared safely
// across renderers and worker goroutines.
type Shader3D struct {
	id uint64
	Shader3DSpec
}

// NewShader3D creates an immutable Shader3D and computes a deterministic cache Key.
func NewShader3D(spec Shader3DSpec) *Shader3D {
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
	return &Shader3D{
		id:           lastShader3DID.Add(1),
		Shader3DSpec: spec,
	}
}

// ID uniquely identifies the custom 3D shader.
func (s *Shader3D) ID() uint64 {
	if s == nil {
		return 0
	}
	return s.id
}

// Blending3D controls alpha blending for transparent 3D materials.
type Blending3D uint8

const (
	BlendingNormal Blending3D = iota
	BlendingAdditive
	BlendingMultiply
)

// MaterialKind3D selects the shading model for a 3D draw command.
type MaterialKind3D uint8

const (
	MaterialBasic MaterialKind3D = iota // Unlit (MeshBasicMaterial)
	MaterialPBR                         // Metallic-roughness PBR + optional Clearcoat
	MaterialToon                        // Cel / MMD Toon Ramp + MatCap (.sph/.spa) + Blinn-Phong specular
	MaterialEdge                        // Backface normal-extruded outline pass (MMD DrawEdge)
)

// Side3D controls triangle face culling (front faces are CCW).
type Side3D uint8

const (
	SideFront  Side3D = iota // Cull back faces
	SideBack                 // Cull front faces
	SideDouble               // No face culling
)

// Wrap3D controls UV texture addressing mode.
type Wrap3D uint8

const (
	WrapClamp Wrap3D = iota
	WrapRepeat
	WrapMirror
)

// TextureSlot3D binds a 2D scene.Image (static bitmap, RenderTexture, or
// Canvas) to a 3D material channel with Three.js-compatible UV transform.
type TextureSlot3D struct {
	Image    *Image
	WrapS    Wrap3D
	WrapT    Wrap3D
	Repeat   [2]float32 // {0, 0} defaults to {1, 1}
	Offset   [2]float32
	Center   [2]float32
	Rotation float32 // radians
	FlipY    bool    // true matches Three.js Texture.flipY default
	SRGB     bool    // decode sRGB -> Linear on sample
	Nearest  bool    // point sampling instead of anisotropic linear
}

// Material3D holds shading parameters and texture bindings for a DrawCmd3D.
type Material3D struct {
	Kind MaterialKind3D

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
	Side        Side3D
	Blending    Blending3D
	Transparent bool
	DepthWrite  bool
	DepthTest   bool
	FlatShading bool
	ToneMapped  bool
	Wireframe   bool
	NoFog       bool

	// Texture slots (zero Image means unbound).
	Map          TextureSlot3D
	NormalMap    TextureSlot3D
	RoughnessMap TextureSlot3D
	MetalnessMap TextureSlot3D
	EmissiveMap  TextureSlot3D
	AOMap        TextureSlot3D
	AlphaMap     TextureSlot3D
	ToonMap      TextureSlot3D // 1D/2D toon gradient LUT (t1 for MaterialToon)
	SphereMap    TextureSlot3D // MatCap .sph/.spa sphere map (t2 for MaterialToon)

	// Optional custom 3D shader program, packed b3 uniform bytes (16B aligned),
	// and up to 7 user texture bindings (t0..t6).
	Shader         *Shader3D
	ShaderUniforms []byte
	ShaderTextures [7]TextureSlot3D
}

// ToneMapping3D selects the HDR-to-LDR tone mapping curve.
type ToneMapping3D uint8

const (
	ToneMappingNone ToneMapping3D = iota
	ToneMappingNeutral
	ToneMappingACES
	ToneMappingAgX
)

// ShadowType3D selects the directional shadow filter.
type ShadowType3D uint8

const (
	ShadowNone ShadowType3D = iota
	ShadowPCF               // D32_FLOAT + 16-tap Poisson PCF (zero light bleeding)
	ShadowVSM               // R32G32_FLOAT variance shadow map blurred with 2D blurPS
)

// EnvPreset3D selects built-in procedural IBL when no HDRI EnvMap is bound.
type EnvPreset3D uint8

const (
	EnvNone EnvPreset3D = iota
	EnvRoom
	EnvStudio
	EnvHDRI
)

// Camera3D defines the active 3D view and projection matrices (column-major).
type Camera3D struct {
	View     [16]float32
	Proj     [16]float32
	Position [3]float32
	Near     float32
	Far      float32
	// GLDepth indicates Proj outputs OpenGL [-1, 1] clip Z and should be
	// remapped to [0, 1] by D3D11/Metal/Vulkan backends.
	GLDepth bool
}

// DirLight3D is an infinite directional light. Dir points FROM the surface
// TOWARD the light (unit vector). Color holds linear RGB + intensity in [3].
type DirLight3D struct {
	Dir   [3]float32
	Color [4]float32
}

// PointLight3D is an omnidirectional point light with physically-based decay.
type PointLight3D struct {
	Pos      [3]float32
	Color    [4]float32 // linear RGB + intensity in [3]
	Distance float32    // 0 = infinite range
	Decay    float32    // default 2.0
}

// SpotLight3D is a cone spotlight. Dir points FROM the light TOWARD the target.
type SpotLight3D struct {
	Pos      [3]float32
	Dir      [3]float32
	Color    [4]float32 // linear RGB + intensity in [3]
	Distance float32
	Decay    float32
	CosInner float32 // cos(angle * (1 - penumbra))
	CosOuter float32 // cos(angle)
}

// ShadowConfig3D configures directional shadow mapping.
type ShadowConfig3D struct {
	Enabled       bool
	Type          ShadowType3D
	LightIndex    int
	MapSize       int     // default 1024 or 2048
	Radius        float32 // filter radius in shadow texels
	Bias          float32
	NormalBias    float32
	LightViewProj [16]float32 // column-major
	GLDepth       bool
}

// LightRig3D holds all active lights for a 3D frame.
type LightRig3D struct {
	Ambient     [4]float32 // linear RGB + intensity
	HemiSky     [4]float32 // linear RGB + intensity
	HemiGround  [4]float32 // linear RGB + unused
	HemiDir     [3]float32 // default {0, 1, 0}
	DirLights   [4]DirLight3D
	DirCount    int
	PointLights [8]PointLight3D
	PointCount  int
	SpotLights  [4]SpotLight3D
	SpotCount   int
	Shadow      ShadowConfig3D
}

// FogMode3D selects distance fog calculation.
type FogMode3D uint8

const (
	FogNone FogMode3D = iota
	FogLinear
	FogExp2
)

// Fog3D configures distance fog in linear RGB.
type Fog3D struct {
	Mode    FogMode3D
	Color   [3]float32
	Near    float32
	Far     float32
	Density float32
}

// DrawCmd3D draws one Mesh3D (or a sub-mesh index slice when IndexCount > 0)
// with one Material3D across one or more instances.
type DrawCmd3D struct {
	Mesh          *Mesh3D
	IndexStart    uint32 // first index in Mesh.Indices (0 = start)
	IndexCount    uint32 // number of indices to draw (0 = all remaining indices in Mesh.Indices)
	Material      Material3D
	Instances     []Instance3D
	RenderOrder   int32
	CastShadow    bool
	ReceiveShadow bool
}

// Scene3D is the per-frame hardware 3D display list attached to a canvas Image.
type Scene3D struct {
	Width, Height     int
	MSAA              int           // 1, 2, 4, or 8 (0 defaults to 4)
	Supersample       float32       // internal render scale [1..2] downsampled via GPU Mitchell-Netravali (0/1 = off)
	Sharpen           float32       // optional spatial RCAS contrast-adaptive sharpening [0..1]
	ClearColor        [4]float32    // straight sRGB RGBA (alpha 0 = transparent canvas)
	ToneMapping       ToneMapping3D // default ToneMappingNeutral
	Exposure          float32       // default 1.0
	EnvPreset         EnvPreset3D
	EnvMap            *EnvMap3D
	EnvIntensity      float32
	EnvRotation       float32 // Y-axis rotation in radians
	EnvBackground     bool
	EnvBackgroundBlur float32 // [0..1] roughness level for skybox blur
	Camera            Camera3D
	Lights            LightRig3D
	Fog               Fog3D
	Draws             []DrawCmd3D
}

// EachImage invokes fn for every non-nil Image bound to m's material slots
// (including custom ShaderTextures when m.Shader != nil).
func (m *Material3D) EachImage(fn func(*Image)) {
	for _, img := range [9]*Image{
		m.Map.Image, m.NormalMap.Image, m.RoughnessMap.Image,
		m.MetalnessMap.Image, m.EmissiveMap.Image, m.AOMap.Image, m.AlphaMap.Image,
		m.ToonMap.Image, m.SphereMap.Image,
	} {
		if img != nil {
			fn(img)
		}
	}
	if m.Shader != nil {
		for k := range m.ShaderTextures {
			if img := m.ShaderTextures[k].Image; img != nil {
				fn(img)
			}
		}
	}
}

// EachImage invokes fn for every non-nil texture Image referenced by s's draws.
func (s *Scene3D) EachImage(fn func(*Image)) {
	if s == nil {
		return
	}
	for i := range s.Draws {
		s.Draws[i].Material.EachImage(fn)
	}
}

// eachTextureCanvas invokes fn for every 2D/3D canvas image referenced by s's
// material texture slots so renderers draw them before the 3D pass.
func (s *Scene3D) eachTextureCanvas(fn func(*Image)) {
	s.EachImage(func(img *Image) {
		if img.Scene != nil || img.Scene3D != nil {
			fn(img)
		}
	})
}

// RemapGLToZO converts a column-major OpenGL [-1, 1] clip-Z projection matrix
// into a [0, 1] clip-Z projection matrix for D3D11, Metal, Vulkan, and CPU.
func RemapGLToZO(m [16]float32) [16]float32 { return lin.Mat4(m).RemapGLToZO() }

// MulMat4Col multiplies two column-major 4×4 matrices (a * b).
func MulMat4Col(a, b [16]float32) [16]float32 { return lin.Mat4(a).Mul(b) }

// DrawIndexRange resolves the clamped (start, count) index range for a DrawCmd3D.
func DrawIndexRange(d *DrawCmd3D) (start, count uint32) {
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
