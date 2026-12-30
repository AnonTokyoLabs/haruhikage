package shader

import (
	"fmt"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/build"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/glslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/hlslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/mslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

// ExtKind identifies the JS value kind of a captured shader external.
type ExtKind = capture.ExtKind

const (
	ExtNull     = capture.ExtNull
	ExtNumber   = capture.ExtNumber
	ExtBool     = capture.ExtBool
	ExtVec      = capture.ExtVec
	ExtMat      = capture.ExtMat
	ExtArray    = capture.ExtArray
	ExtFunc     = capture.ExtFunc
	ExtImage    = capture.ExtImage
	ExtObject   = capture.ExtObject
	ExtObjRef   = capture.ExtObjRef
	ExtComptime = capture.ExtComptime
)

// ExtTexMeta carries optional 3D texture sampling flags extracted from a Texture object.
type ExtTexMeta = capture.ExtTexMeta

// ExtVal describes a live captured JS value passed into CompileAST / CompileMaterial3D.
type ExtVal = capture.ExtVal

// EffectKind identifies a 2D effect shader's entry stage for IR fusion.
type EffectKind = ir.EffectKind

const (
	EffectUnknown    = ir.EffectUnknown
	EffectColor      = ir.EffectColor
	EffectLayer      = ir.EffectLayer
	EffectDistortion = ir.EffectDistortion
)

// HLSL emits the Direct3D 11 HLSL source for a 2D Shader on demand.
func (s *Shader) HLSL() string {
	if s == nil || s.mod == nil {
		return ""
	}
	return hlslgen.Emit2D(s.mod).HLSL
}

// MSL emits the Apple Metal Shading Language source for a 2D Shader on demand.
func (s *Shader) MSL() string {
	if s == nil || s.mod == nil {
		return ""
	}
	return mslgen.Emit2D(s.mod).MSL
}

// GLSL emits the Vulkan GLSL 4.50 source for a 2D Shader on demand.
func (s *Shader) GLSL() string {
	if s == nil || s.mod == nil {
		return ""
	}
	return glslgen.Emit2D(s.mod).GLSL
}

// Inspect returns a 2D effect shader's entry kind and whether it can participate in IR fusion.
func (s *Shader) Inspect() (EffectKind, bool) {
	if s == nil || s.mod == nil {
		return EffectUnknown, false
	}
	return ir.CanFuse(s.mod)
}

// CompileASTRequest carries a registered AST ID, entry kind, and live captured externals.
type CompileASTRequest struct {
	AstID     string
	EntryKind string            // "Fragment" | "ColorEffect" | "DistortionEffect" | "LayerEffect"
	Externals map[string]ExtVal // live captured closure values
}

// CompiledASTResult holds the compiled *Shader, template cache key, live uniforms, and image slots.
type CompiledASTResult struct {
	Shader      *Shader
	TemplateKey string
	Uniforms    map[string]any
	ImageIDs    [4]int64
}

// Material3DSource holds the generated GPU shader snippets for a 3D custom material.
type Material3DSource struct {
	Uniforms string
	Displace string
	Surface  string
}

// FlatExtShape describes one flat captured runtime variable for monomorphic fast packing.
type FlatExtShape struct {
	Kind  ExtKind
	Lanes int
}

// UniformPackKind identifies how a uniform slot packs into the 16-byte aligned HLSL/MSL cbuffer.
type UniformPackKind uint8

const (
	PackFloat UniformPackKind = iota
	PackInt
	PackUint
	PackBool
	PackVec2
	PackVec3
	PackVec4
	PackIVec2
	PackIVec3
	PackIVec4
	PackUVec2
	PackUVec3
	PackUVec4
	PackMat2
	PackMat3
	PackMat4
)

var packKindToIRKind = [...]types.Kind{
	PackFloat: types.Float, PackInt: types.Int, PackUint: types.Uint, PackBool: types.Bool,
	PackVec2: types.Vec2, PackVec3: types.Vec3, PackVec4: types.Vec4,
	PackIVec2: types.IVec2, PackIVec3: types.IVec3, PackIVec4: types.IVec4,
	PackUVec2: types.UVec2, PackUVec3: types.UVec3, PackUVec4: types.UVec4,
	PackMat2: types.Mat2, PackMat3: types.Mat3, PackMat4: types.Mat4,
}

var kindToPackKind = map[types.Kind]UniformPackKind{
	types.Float: PackFloat, types.Int: PackInt, types.Uint: PackUint, types.Bool: PackBool,
	types.Vec2: PackVec2, types.Vec3: PackVec3, types.Vec4: PackVec4,
	types.IVec2: PackIVec2, types.IVec3: PackIVec3, types.IVec4: PackIVec4,
	types.UVec2: PackUVec2, types.UVec3: PackUVec3, types.UVec4: PackUVec4,
	types.Mat2: PackMat2, types.Mat3: PackMat3, types.Mat4: PackMat4,
}

// PackUniformSlot encodes one flat uniform value into a 16-byte aligned HLSL/MSL cbuffer at byte offset off.
func PackUniformSlot(buf []byte, off int, pk UniformPackKind, num float64, b, isBool bool, floats []float64) {
	if int(pk) < len(packKindToIRKind) {
		hlslgen.WritePackedSlot(buf, off, packKindToIRKind[pk], num, b, isBool, floats)
	}
}

// UniformPackSlot maps one flat captured variable directly to its cbuffer byte offset.
type UniformPackSlot struct {
	Stage      uint8 // 0 = displace ("d."), 1 = surface ("s.")
	Name       string
	ByteOffset int
	Kind       UniformPackKind
}

// ImagePackSlot maps one flat captured image/texture variable directly to its 3D shader texture slot.
type ImagePackSlot struct {
	Stage    uint8 // 0 = displace ("d."), 1 = surface ("s.")
	Name     string
	TexIndex int // 0..6
}

// Material3DTemplate is an immutable compiled 3D shader template whose captures
// are all flat runtime leaves, enabling direct JS->cbuffer packing without rebuilding ExtVal maps.
type Material3DTemplate struct {
	Shader3D     *scene3d.Shader
	TotalBytes   int
	UniformSlots []UniformPackSlot
	ImageSlots   []ImagePackSlot
	MapSlot      int
	HLSL         Material3DSource
	MSL          Material3DSource
	DispShapes   map[string]FlatExtShape
	SurfShapes   map[string]FlatExtShape
}

// CompileMaterial3DRequest carries optional displace & surface AST IDs and live captured externals.
type CompileMaterial3DRequest struct {
	DisplaceAstID     string
	DisplaceExternals map[string]ExtVal
	SurfaceAstID      string
	SurfaceExternals  map[string]ExtVal
}

// CompiledMaterial3DResult holds the cached *scene3d.Shader, packed b3 uniform bytes, and 7 texture sources.
type CompiledMaterial3DResult struct {
	Shader3D     *scene3d.Shader
	UniformData  []byte
	Textures     [7]ExtVal
	MapSlot      int // 0..6 if shader references ctx.map, else -1
	HLSL         Material3DSource
	MSL          Material3DSource
	FastTemplate *Material3DTemplate
}

// FuseStage identifies one compiled effect stage for FuseEffects / FuseWithImageBase.
type FuseStage struct {
	Key    string
	Shader *Shader
}

// FusedResult holds a fused multi-stage GPU shader and per-stage uniform rename maps.
type FusedResult struct {
	Shader      *Shader
	UniformMaps []map[string]string
}

type compiledTemplate struct {
	key             string
	shader          *Shader
	uniformBindings []build.UniformBinding
	imageSources    []string
}

type compiledMat3DTemplate struct {
	shader3D     *scene3d.Shader
	layout       hlslgen.UniformLayout
	imageSources []string
	hlslSrc      Material3DSource
	mslSrc       Material3DSource
	fastTmpl     *Material3DTemplate
}

type fusedEffectEntry struct {
	shader      *Shader
	uniformMaps []map[string]string
}

var (
	compiledASTCache   adt.SyncMap[string, *compiledTemplate]
	compiledMat3DCache adt.SyncMap[string, *compiledMat3DTemplate]
	fusedEffectCache   adt.SyncMap[string, *fusedEffectEntry]
)

// TransformJSShaders rewrites `"use gpu"` functions and `shader[.<kind>](...)` calls
// in esbuild-transpiled ES2022 JS, registering immutable ASTs in the internal registry.
func TransformJSShaders(filename, jsSrc string) (string, error) {
	return capture.TransformJS(filename, jsSrc)
}

// CompileAST lowers and caches a registered GPU function + captured externals directly
// into a compiled *Shader + live uniform map.
func CompileAST(req CompileASTRequest) (*CompiledASTResult, error) {
	fn, ok := capture.Lookup(req.AstID)
	if !ok {
		return nil, fmt.Errorf("shader: unknown shader AST %q", req.AstID)
	}
	exts := req.Externals
	cacheKey := capture.CacheKey(fn, req.EntryKind, exts)
	tmpl, hit := compiledASTCache.Load(cacheKey)
	if !hit {
		built, err := build.Build(fn, req.EntryKind, exts)
		if err != nil {
			return nil, err
		}
		sh, err := compileModule(built.Module)
		if err != nil {
			return nil, err
		}
		tmpl = &compiledTemplate{
			key:             cacheKey,
			shader:          sh,
			uniformBindings: built.UniformBindings,
			imageSources:    built.ImageSources,
		}
		tmpl, _ = compiledASTCache.LoadOrStore(cacheKey, tmpl)
	}

	objByID, _ := capture.IndexObjects(exts)
	uniforms := make(map[string]any, len(tmpl.uniformBindings))
	for _, ub := range tmpl.uniformBindings {
		if val, found := capture.ResolvePath(exts, ub.SourcePath, objByID); found {
			uniforms[ub.Name] = capture.ToUniformGo(val)
		}
	}
	var imgIDs [4]int64
	for i, srcPath := range tmpl.imageSources {
		if i >= 4 {
			break
		}
		if val, found := capture.ResolvePath(exts, srcPath, objByID); found && val.Kind == capture.ExtImage {
			imgIDs[i] = val.AssetID
		}
	}
	return &CompiledASTResult{
		Shader:      tmpl.shader,
		TemplateKey: tmpl.key,
		Uniforms:    uniforms,
		ImageIDs:    imgIDs,
	}, nil
}

// LookupTemplate retrieves a previously compiled 2D template's *Shader by TemplateKey.
func LookupTemplate(key string) (*Shader, bool) {
	if tmpl, ok := compiledASTCache.Load(key); ok {
		return tmpl.shader, true
	}
	return nil, false
}

// CompileMaterial3D compiles and caches a 3D shader material (displace + surface)
// once per AST+shape signature, packing live uniforms into a 16-byte aligned byte buffer.
func CompileMaterial3D(req CompileMaterial3DRequest) (*CompiledMaterial3DResult, error) {
	var dispFn, surfFn *capture.Func
	if req.DisplaceAstID != "" {
		fn, ok := capture.Lookup(req.DisplaceAstID)
		if !ok {
			return nil, fmt.Errorf("shader: unknown 3D displace AST %q", req.DisplaceAstID)
		}
		dispFn = fn
	}
	if req.SurfaceAstID != "" {
		fn, ok := capture.Lookup(req.SurfaceAstID)
		if !ok {
			return nil, fmt.Errorf("shader: unknown 3D surface AST %q", req.SurfaceAstID)
		}
		surfFn = fn
	}
	if dispFn == nil && surfFn == nil {
		return nil, fmt.Errorf("shader: 3D material requires at least a displace or surface function")
	}

	dispExt := req.DisplaceExternals
	surfExt := req.SurfaceExternals

	cacheKey := capture.Material3DCacheKey(dispFn, dispExt, surfFn, surfExt)
	tmpl, hit := compiledMat3DCache.Load(cacheKey)
	if !hit {
		built, err := build.BuildMaterial3D(dispFn, dispExt, surfFn, surfExt)
		if err != nil {
			return nil, err
		}
		em := hlslgen.EmitMaterial3D(built.Module, built.UniformBindings)
		emMSL := mslgen.EmitMaterial3D(built.Module, em.Layout)
		sh3d := scene3d.NewShader(scene3d.ShaderSpec{
			HLSLUniforms: em.HLSLUniforms,
			HLSLDisplace: em.HLSLDisplace,
			HLSLSurface:  em.HLSLSurface,
			MSLUniforms:  emMSL.MSLUniforms,
			MSLDisplace:  emMSL.MSLDisplace,
			MSLSurface:   emMSL.MSLSurface,
			UniformSize:  em.Layout.TotalBytes,
			TexCount:     len(built.ImageSources),
			HasDisplace:  built.Module.Displace != nil,
			HasSurface:   built.Module.Surface != nil,
			UsesVSTex:    built.Module.UsesVSTex,
			UsesDiscard:  built.Module.UsesDiscard,
		})
		tmpl = &compiledMat3DTemplate{
			shader3D:     sh3d,
			layout:       em.Layout,
			imageSources: built.ImageSources,
			hlslSrc:      Material3DSource{Uniforms: em.HLSLUniforms, Displace: em.HLSLDisplace, Surface: em.HLSLSurface},
			mslSrc:       Material3DSource{Uniforms: emMSL.MSLUniforms, Displace: emMSL.MSLDisplace, Surface: emMSL.MSLSurface},
		}
		tmpl.fastTmpl = buildFastMat3DTemplate(dispFn, dispExt, surfFn, surfExt, tmpl)
		tmpl, _ = compiledMat3DCache.LoadOrStore(cacheKey, tmpl)
	}

	dObjByID, _ := capture.IndexObjects(dispExt)
	sObjByID, _ := capture.IndexObjects(surfExt)
	resolve := func(sourcePath string) (capture.ExtVal, bool) {
		if strings.HasPrefix(sourcePath, "d.") {
			return capture.ResolvePath(dispExt, sourcePath[2:], dObjByID)
		}
		if strings.HasPrefix(sourcePath, "s.") {
			return capture.ResolvePath(surfExt, sourcePath[2:], sObjByID)
		}
		return capture.ExtVal{}, false
	}

	uniformData := hlslgen.PackUniforms(tmpl.layout, resolve)
	var textures [7]ExtVal
	mapSlot := -1
	for i, srcPath := range tmpl.imageSources {
		if i >= 7 {
			break
		}
		if srcPath == "__map__" {
			mapSlot = i
			continue
		}
		if val, found := resolve(srcPath); found && val.Kind == capture.ExtImage {
			textures[i] = val
		}
	}
	return &CompiledMaterial3DResult{
		Shader3D:     tmpl.shader3D,
		UniformData:  uniformData,
		Textures:     textures,
		MapSlot:      mapSlot,
		HLSL:         tmpl.hlslSrc,
		MSL:          tmpl.mslSrc,
		FastTemplate: tmpl.fastTmpl,
	}, nil
}

func fuseAndCache(cacheKey string, fuse func() (*ir.Module, []map[string]string, error)) (*FusedResult, error) {
	if cacheKey != "" {
		if ent, ok := fusedEffectCache.Load(cacheKey); ok {
			return &FusedResult{Shader: ent.shader, UniformMaps: ent.uniformMaps}, nil
		}
	}
	fusedMod, uniformMaps, err := fuse()
	if err != nil {
		return nil, err
	}
	sh, err := compileModule(fusedMod)
	if err != nil {
		return nil, err
	}
	ent := &fusedEffectEntry{shader: sh, uniformMaps: uniformMaps}
	if cacheKey != "" {
		ent, _ = fusedEffectCache.LoadOrStore(cacheKey, ent)
	}
	return &FusedResult{Shader: ent.shader, UniformMaps: ent.uniformMaps}, nil
}

// FuseEffects fuses and caches a base effect (Color, Layer, or Distortion) followed by
// one or more ColorEffects directly at the Typed IR level.
func FuseEffects(stages []FuseStage) (*FusedResult, error) {
	if len(stages) < 2 {
		return nil, fmt.Errorf("shader.FuseEffects: need at least 2 stages")
	}
	var keyB strings.Builder
	mods := make([]*ir.Module, len(stages))
	for i, st := range stages {
		if st.Shader == nil || st.Shader.mod == nil {
			return nil, fmt.Errorf("shader.FuseEffects: stage %d has nil shader", i)
		}
		if i > 0 {
			keyB.WriteByte(0)
		}
		keyB.WriteString(st.Key)
		mods[i] = st.Shader.mod
	}
	return fuseAndCache(keyB.String(), func() (*ir.Module, []map[string]string, error) {
		return ir.Fuse(mods)
	})
}

// FuseWithImageBase fuses and caches a base LayerEffect that samples image0..image2
// (such as a multi-pass glow composite) with one or more fusible ColorEffects.
func FuseWithImageBase(baseKey string, base *Shader, trailing []FuseStage) (*FusedResult, error) {
	if base == nil || base.mod == nil || len(trailing) == 0 {
		return nil, fmt.Errorf("shader.FuseWithImageBase: need base shader and at least 1 trailing ColorEffect")
	}
	var keyB strings.Builder
	keyB.WriteString("IMGBASE:")
	keyB.WriteString(baseKey)
	colorMods := make([]*ir.Module, len(trailing))
	for i, st := range trailing {
		if st.Shader == nil || st.Shader.mod == nil {
			return nil, fmt.Errorf("shader.FuseWithImageBase: trailing stage %d has nil shader", i)
		}
		keyB.WriteByte(0)
		keyB.WriteString(st.Key)
		colorMods[i] = st.Shader.mod
	}
	return fuseAndCache(keyB.String(), func() (*ir.Module, []map[string]string, error) {
		return ir.FuseImageBase(base.mod, colorMods)
	})
}

// --- 3D fast-packing helpers ---

func collectFlatShapes(fn *capture.Func, exts map[string]capture.ExtVal) (map[string]FlatExtShape, bool) {
	if len(exts) == 0 {
		return nil, true
	}
	shapes := make(map[string]FlatExtShape, len(exts))
	for k, v := range exts {
		if fn != nil && fn.TopConsts.Has(k) {
			return nil, false
		}
		switch v.Kind {
		case capture.ExtNumber, capture.ExtBool, capture.ExtImage:
			shapes[k] = FlatExtShape{Kind: ExtKind(v.Kind)}
		case capture.ExtVec, capture.ExtMat:
			if v.Lanes < 2 || v.Lanes > 4 {
				return nil, false
			}
			shapes[k] = FlatExtShape{Kind: ExtKind(v.Kind), Lanes: v.Lanes}
		default:
			return nil, false
		}
	}
	return shapes, true
}

func parseStageLeafPath(path string) (uint8, string, bool) {
	var stage uint8
	var rest string
	if strings.HasPrefix(path, "d.") {
		stage, rest = 0, path[2:]
	} else if strings.HasPrefix(path, "s.") {
		stage, rest = 1, path[2:]
	} else {
		return 0, "", false
	}
	if rest == "" || strings.ContainsRune(rest, '.') {
		return 0, "", false
	}
	return stage, rest, true
}

func buildFastMat3DTemplate(
	dispFn *capture.Func, dispExt map[string]capture.ExtVal,
	surfFn *capture.Func, surfExt map[string]capture.ExtVal,
	tmpl *compiledMat3DTemplate,
) *Material3DTemplate {
	dispShapes, ok := collectFlatShapes(dispFn, dispExt)
	if !ok {
		return nil
	}
	surfShapes, ok := collectFlatShapes(surfFn, surfExt)
	if !ok {
		return nil
	}
	uSlots := make([]UniformPackSlot, 0, len(tmpl.layout.Slots))
	for _, sl := range tmpl.layout.Slots {
		stage, name, ok := parseStageLeafPath(sl.SourcePath)
		if !ok {
			return nil
		}
		pk, ok := kindToPackKind[sl.Type.Kind]
		if !ok {
			return nil
		}
		uSlots = append(uSlots, UniformPackSlot{
			Stage:      stage,
			Name:       name,
			ByteOffset: sl.ByteOffset,
			Kind:       pk,
		})
	}
	mapSlot := -1
	var iSlots []ImagePackSlot
	for i, srcPath := range tmpl.imageSources {
		if i >= 7 {
			break
		}
		if srcPath == "__map__" {
			mapSlot = i
			continue
		}
		stage, name, ok := parseStageLeafPath(srcPath)
		if !ok {
			return nil
		}
		iSlots = append(iSlots, ImagePackSlot{Stage: stage, Name: name, TexIndex: i})
	}
	return &Material3DTemplate{
		Shader3D:     tmpl.shader3D,
		TotalBytes:   tmpl.layout.TotalBytes,
		UniformSlots: uSlots,
		ImageSlots:   iSlots,
		MapSlot:      mapSlot,
		HLSL:         tmpl.hlslSrc,
		MSL:          tmpl.mslSrc,
		DispShapes:   dispShapes,
		SurfShapes:   surfShapes,
	}
}
