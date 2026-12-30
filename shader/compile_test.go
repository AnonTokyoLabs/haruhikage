package shader

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/glslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/interp"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

func transformFixture(t *testing.T, relPath string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", filepath.FromSlash(relPath)))
	if err != nil {
		t.Fatalf("read %s: %v", relPath, err)
	}
	out, err := TransformJSShaders(relPath, string(raw))
	if err != nil {
		t.Fatalf("TransformJSShaders(%s): %v", relPath, err)
	}
	return out
}

func extractAstID(t *testing.T, transformed, marker string) string {
	t.Helper()
	idx := strings.Index(transformed, marker)
	if idx < 0 {
		t.Fatalf("missing marker %q in:\n%s", marker, transformed)
	}
	rest := transformed[idx:]
	p := strings.Index(rest, `id:"`)
	if p < 0 {
		t.Fatalf("missing id after %q", marker)
	}
	rest = rest[p+4:]
	return rest[:strings.IndexByte(rest, '"')]
}

func verifyDirectBackends(t *testing.T, sh *Shader) (hlslSrc, mslSrc, glslSrc string) {
	t.Helper()
	hlslSrc = sh.HLSL()
	mslSrc = sh.MSL()
	glslSrc = sh.GLSL()
	if hlslSrc == "" || !strings.Contains(hlslSrc, "float4 effect(float2 p, Effect e)") {
		t.Fatalf("missing direct HLSL 2D effect entry:\n%s", hlslSrc)
	}
	if mslSrc == "" || !strings.Contains(mslSrc, "shaderMain(") {
		t.Fatalf("missing direct MSL 2D shaderMain entry:\n%s", mslSrc)
	}
	if glslSrc == "" || !strings.Contains(glslSrc, "vec4 effect(vec2 p, Effect e)") {
		t.Fatalf("missing direct GLSL 2D effect entry:\n%s", glslSrc)
	}
	if _, err := interp.New(sh.mod); err != nil {
		t.Fatalf("tsshader/interp.New failed: %v", err)
	}
	verifyHLSLPlatform(t, hlslSrc)
	return hlslSrc, mslSrc, glslSrc
}

func TestTransformCompileAndCache(t *testing.T) {
	out := transformFixture(t, "compile_outline.js")
	for _, want := range []string{"__gpu(ringTap,", "shader.layer.__ast(", ").padding(w + 2)"} {
		if !strings.Contains(out, want) {
			t.Fatalf("expected %q in transformed output:\n%s", want, out)
		}
	}

	ringID := extractAstID(t, out, "__gpu(ringTap,")
	outlineID := extractAstID(t, out, "shader.layer.__ast(")
	dirsVal := ExtVal{
		Kind: ExtArray,
		Items: []ExtVal{
			{Kind: ExtVec, Lanes: 2, Floats: []float64{1, 0}},
			{Kind: ExtVec, Lanes: 2, Floats: []float64{0, 1}},
			{Kind: ExtVec, Lanes: 2, Floats: []float64{-1, 0}},
			{Kind: ExtVec, Lanes: 2, Floats: []float64{0, -1}},
		},
	}
	makeExts := func(w float64) map[string]ExtVal {
		return map[string]ExtVal{
			"w":     {Kind: ExtNumber, Num: w},
			"color": {Kind: ExtVec, Lanes: 4, Floats: []float64{1, 0.5, 0.2, 1}},
			"ringTap": {
				Kind:  ExtFunc,
				AstID: ringID,
				Externals: map[string]ExtVal{
					"TAPS": {Kind: ExtNumber, Num: 4},
					"DIRS": dirsVal,
				},
			},
		}
	}

	res1, err := CompileAST(CompileASTRequest{AstID: outlineID, EntryKind: "LayerEffect", Externals: makeExts(4)})
	if err != nil {
		t.Fatalf("CompileAST: %v", err)
	}
	if res1.Shader == nil {
		t.Fatalf("expected non-nil compiled *shader.Shader")
	}
	hlslSrc, _, _ := verifyDirectBackends(t, res1.Shader)
	for _, want := range []string{"float _uv_U_w : packoffset(", "float4 _uv_U_color : packoffset(", "_am2d_layerSample("} {
		if !strings.Contains(hlslSrc, want) {
			t.Fatalf("expected %q in HLSL:\n%s", want, hlslSrc)
		}
	}

	res2, err := CompileAST(CompileASTRequest{AstID: outlineID, EntryKind: "LayerEffect", Externals: makeExts(9)})
	if err != nil {
		t.Fatalf("CompileAST (cache hit): %v", err)
	}
	if res2.Shader != res1.Shader || res2.Uniforms["U_w"] != float32(9) {
		t.Fatalf("cache hit mismatch: sameShader=%v U_w=%#v", res2.Shader == res1.Shader, res2.Uniforms["U_w"])
	}
}

func TestFuseEffectsAndDeduplicateHelpers(t *testing.T) {
	out := transformFixture(t, "fuse_effects.js")
	uID := extractAstID(t, out, "__gpu(unpremul,")
	pID := extractAstID(t, out, "__gpu(premul,")
	shared := func(key string, val float64) map[string]ExtVal {
		return map[string]ExtVal{
			key:        {Kind: ExtNumber, Num: val},
			"unpremul": {Kind: ExtFunc, AstID: uID},
			"premul":   {Kind: ExtFunc, AstID: pID},
		}
	}
	compile := func(marker, kind, key string, val float64) FuseStage {
		res, err := CompileAST(CompileASTRequest{
			AstID:     extractAstID(t, out, marker),
			EntryKind: kind,
			Externals: shared(key, val),
		})
		if err != nil {
			t.Fatalf("compile %s: %v", marker, err)
		}
		return FuseStage{Key: res.TemplateKey, Shader: res.Shader}
	}

	layerSt := compile("function layerStage", "LayerEffect", "intensity", 1.0)
	brightSt := compile("function colorBright", "ColorEffect", "amt", 1.2)
	contrastSt := compile("function colorContrast", "ColorEffect", "amt", 1.3)
	distortSt := compile("function distortStage", "DistortionEffect", "amp", 4.0)

	cases := []struct {
		name      string
		stages    []FuseStage
		wantEntry string
		wantDedup bool
	}{
		{"layer+2color", []FuseStage{layerSt, brightSt, contrastSt}, "float4 _u_LayerEffect(", true},
		{"2color", []FuseStage{brightSt, contrastSt}, "float4 _u_ColorEffect(", true},
		{"distort+color", []FuseStage{distortSt, contrastSt}, "float4 _u_LayerEffect(", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fused, err := FuseEffects(tc.stages)
			if err != nil {
				t.Fatalf("FuseEffects: %v", err)
			}
			hlslSrc, _, _ := verifyDirectBackends(t, fused.Shader)
			if !strings.Contains(hlslSrc, tc.wantEntry) {
				t.Fatalf("expected %q in fused HLSL:\n%s", tc.wantEntry, hlslSrc)
			}
			if tc.wantDedup {
				if c := strings.Count(hlslSrc, "float3 _u_unpremul("); c != 1 {
					t.Fatalf("expected 1 deduplicated unpremul helper, got %d:\n%s", c, hlslSrc)
				}
				if c := strings.Count(hlslSrc, "float4 _u_premul("); c != 1 {
					t.Fatalf("expected 1 deduplicated premul helper, got %d:\n%s", c, hlslSrc)
				}
			}
			if len(fused.UniformMaps) != len(tc.stages) {
				t.Fatalf("uniformMaps len = %d, want %d", len(fused.UniformMaps), len(tc.stages))
			}
		})
	}
}

func TestCompileDiagnostics(t *testing.T) {
	entries, err := os.ReadDir(filepath.Join("testdata", "errors"))
	if err != nil {
		t.Fatalf("ReadDir(testdata/errors): %v", err)
	}
	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".js") {
			continue
		}
		t.Run(strings.TrimSuffix(de.Name(), ".js"), func(t *testing.T) {
			rel := "errors/" + de.Name()
			raw, err := os.ReadFile(filepath.Join("testdata", "errors", de.Name()))
			if err != nil {
				t.Fatalf("read %s: %v", rel, err)
			}
			firstLine, _, _ := strings.Cut(string(raw), "\n")
			wantErr := strings.TrimSpace(strings.TrimPrefix(firstLine, "// want-err:"))
			if wantErr == "" {
				t.Fatalf("%s missing leading `// want-err: ...` directive", rel)
			}
			out, err := TransformJSShaders(rel, string(raw))
			if err != nil {
				t.Fatalf("TransformJSShaders: %v", err)
			}
			entryKind := "Fragment"
			marker := "shader.__ast("
			switch {
			case strings.Contains(out, "shader.color.__ast("):
				entryKind, marker = "ColorEffect", "shader.color.__ast("
			case strings.Contains(out, "shader.layer.__ast("):
				entryKind, marker = "LayerEffect", "shader.layer.__ast("
			case strings.Contains(out, "shader.distort.__ast("):
				entryKind, marker = "DistortionEffect", "shader.distort.__ast("
			}
			exts := map[string]ExtVal{
				"n": {Kind: ExtNumber, Num: 4},
				"params": {
					Kind:   ExtObject,
					ObjID:  1,
					Fields: map[string]ExtVal{"steps": {Kind: ExtNumber, Num: 4}},
				},
			}
			scan := out
			for {
				idx := strings.Index(scan, "__gpu(")
				if idx < 0 {
					break
				}
				scan = scan[idx+len("__gpu("):]
				comma := strings.IndexByte(scan, ',')
				if comma <= 0 {
					break
				}
				hName := strings.TrimSpace(scan[:comma])
				if hName != "" && !strings.ContainsAny(hName, " (){") {
					exts[hName] = ExtVal{Kind: ExtFunc, AstID: extractAstID(t, out, "__gpu("+hName+",")}
				}
			}

			astID := extractAstID(t, out, marker)
			_, err = CompileAST(CompileASTRequest{
				AstID:     astID,
				EntryKind: entryKind,
				Externals: exts,
			})
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", wantErr)
			}
			if !strings.Contains(err.Error(), wantErr) {
				t.Fatalf("error = %q, want substring %q", err.Error(), wantErr)
			}
		})
	}
}

func TestHelperClosureDistinctSpecializations(t *testing.T) {
	out := transformFixture(t, "closure_spec.js")
	helperID := extractAstID(t, out, "__gpu(")
	entryID := extractAstID(t, out, "shader.__ast(")

	res, err := CompileAST(CompileASTRequest{
		AstID:     entryID,
		EntryKind: "Fragment",
		Externals: map[string]ExtVal{
			"tintA": {
				Kind:  ExtFunc,
				AstID: helperID,
				Externals: map[string]ExtVal{
					"c": {Kind: ExtVec, Lanes: 3, Floats: []float64{1, 0, 0}},
				},
			},
			"tintB": {
				Kind:  ExtFunc,
				AstID: helperID,
				Externals: map[string]ExtVal{
					"c": {Kind: ExtVec, Lanes: 3, Floats: []float64{0, 0, 1}},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("CompileAST: %v", err)
	}
	hlslSrc, _, _ := verifyDirectBackends(t, res.Shader)
	for _, want := range []string{"U_tintA_c", "U_tintB_c"} {
		if !strings.Contains(hlslSrc, want) {
			t.Fatalf("expected %q in HLSL:\n%s", want, hlslSrc)
		}
		if _, ok := res.Uniforms[want]; !ok {
			t.Fatalf("missing uniform %q in %#v", want, res.Uniforms)
		}
	}
}

func TestFuseTransitiveUniformAndComptimeHelpers(t *testing.T) {
	out := transformFixture(t, "fuse_transitive.js")
	innerID := extractAstID(t, out, "__gpu(inner,")
	outerID := extractAstID(t, out, "__gpu(outer,")
	ctID := extractAstID(t, out, "__gpu(comptimeScale,")
	s0ID := extractAstID(t, out, "export const s0 = shader.color.__ast(")
	s1ID := extractAstID(t, out, "export const s1 = shader.color.__ast(")

	compileStage := func(astID string, gain, factor float64) FuseStage {
		res, err := CompileAST(CompileASTRequest{
			AstID:     astID,
			EntryKind: "ColorEffect",
			Externals: map[string]ExtVal{
				"outer": {
					Kind:  ExtFunc,
					AstID: outerID,
					Externals: map[string]ExtVal{
						"inner": {
							Kind:  ExtFunc,
							AstID: innerID,
							Externals: map[string]ExtVal{
								"gain": {Kind: ExtNumber, Num: gain},
							},
						},
					},
				},
				"comptimeScale": {
					Kind:  ExtFunc,
					AstID: ctID,
					Externals: map[string]ExtVal{
						"factor": {Kind: ExtComptime, Inner: &ExtVal{Kind: ExtNumber, Num: factor}},
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("CompileAST: %v", err)
		}
		return FuseStage{Key: res.TemplateKey, Shader: res.Shader}
	}

	st0 := compileStage(s0ID, 1.2, 2.0)
	st1 := compileStage(s1ID, 0.8, 3.0)
	fused, err := FuseEffects([]FuseStage{st0, st1})
	if err != nil {
		t.Fatalf("FuseEffects: %v", err)
	}
	hlslSrc, _, _ := verifyDirectBackends(t, fused.Shader)
	for _, want := range []string{"_u__s0_outer(", "_u__s1_outer(", "_u__s0_inner(", "_u__s1_inner(", "2.0", "3.0"} {
		if !strings.Contains(hlslSrc, want) {
			t.Fatalf("expected %q in fused HLSL:\n%s", want, hlslSrc)
		}
	}
}

func TestHelperCapturedImageAutoSlot(t *testing.T) {
	out := transformFixture(t, "helper_img.js")
	helperID := extractAstID(t, out, "__gpu(sampleTex,")
	entryID := extractAstID(t, out, "shader.__ast(")

	res, err := CompileAST(CompileASTRequest{
		AstID:     entryID,
		EntryKind: "Fragment",
		Externals: map[string]ExtVal{
			"sampleTex": {
				Kind:  ExtFunc,
				AstID: helperID,
				Externals: map[string]ExtVal{
					"tex": {Kind: ExtImage, AssetID: 42},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("CompileAST: %v", err)
	}
	hlslSrc, _, _ := verifyDirectBackends(t, res.Shader)
	if res.ImageIDs[0] != 42 {
		t.Fatalf("expected ImageIDs[0] = 42, got %v (HLSL:\n%s)", res.ImageIDs, hlslSrc)
	}
	if !strings.Contains(hlslSrc, "_am2d_image0Sample(") {
		t.Fatalf("expected _am2d_image0Sample in HLSL:\n%s", hlslSrc)
	}
}

func TestTernaryIfElseAndContextDestructuring(t *testing.T) {
	out := transformFixture(t, "ternary_ctx.js")
	fragID := extractAstID(t, out, "export const frag = shader.__ast(")

	res, err := CompileAST(CompileASTRequest{AstID: fragID, EntryKind: "Fragment"})
	if err != nil {
		t.Fatalf("CompileAST(frag): %v", err)
	}
	hlslSrc, _, _ := verifyDirectBackends(t, res.Shader)
	if !strings.Contains(hlslSrc, "} else {") {
		t.Fatalf("expected non-trivial ternary to emit if/else branch:\n%s", hlslSrc)
	}
	if !strings.Contains(hlslSrc, "customDst.a") {
		t.Fatalf("expected customDst parameter name in HLSL:\n%s", hlslSrc)
	}
}

func TestTransformDoesNotRewriteShadowedShaderIdent(t *testing.T) {
	out := transformFixture(t, "shadowed_shader.js")
	if strings.Contains(out, ".__ast(") {
		t.Fatalf("shadowed local parameter `shader` should not be rewritten:\n%s", out)
	}
}

func TestSplatHoistingCompoundIntAndLanesBounds(t *testing.T) {
	out := transformFixture(t, "splat_and_compound.js")
	expID := extractAstID(t, out, "__gpu(expensive,")
	entryID := extractAstID(t, out, "export const s = shader.__ast(")

	res, err := CompileAST(CompileASTRequest{
		AstID:     entryID,
		EntryKind: "Fragment",
		Externals: map[string]ExtVal{
			"expensive": {Kind: ExtFunc, AstID: expID},
		},
	})
	if err != nil {
		t.Fatalf("CompileAST: %v", err)
	}
	hlslSrc, _, _ := verifyDirectBackends(t, res.Shader)
	_, fragBody, found := strings.Cut(hlslSrc, "float4 _u_Fragment(")
	if !found {
		t.Fatalf("missing _u_Fragment in HLSL:\n%s", hlslSrc)
	}
	if calls := strings.Count(fragBody, "_u_expensive("); calls != 1 {
		t.Fatalf("expected vec4(expensive(...)) to hoist call once, got %d calls:\n%s", calls, hlslSrc)
	}

	for _, bad := range []int{-1, 0, 1, 5} {
		if got := types.MatOf(bad); got.Kind != types.Unknown {
			t.Fatalf("MatOf(%d) = %v, want Unknown", bad, got)
		}
		if bad != 1 {
			if got := types.VecOf(types.TypeInt, bad); got.Kind != types.Unknown {
				t.Fatalf("VecOf(int, %d) = %v, want Unknown", bad, got)
			}
			if got := types.VecOf(types.TypeUint, bad); got.Kind != types.Unknown {
				t.Fatalf("VecOf(uint, %d) = %v, want Unknown", bad, got)
			}
		}
		if got := capture.TypeOf(ExtVal{Kind: ExtMat, Lanes: bad}); got.Kind != types.Unknown {
			t.Fatalf("capture.TypeOf(ExtMat(Lanes=%d)) = %v, want Unknown", bad, got)
		}
	}
}

func TestMaterial3DTransformHLSLAndLayout(t *testing.T) {
	out := transformFixture(t, "material3d_hologram.js")
	for _, want := range []string{
		"__gpu(hash12,",
		"displace: __gpu((v) =>",
		"surface: __gpu((ctx) =>",
		"surface:__gpu(function(){},",
		"shader.material.__ast(",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("expected %q in transformed 3D shader output:\n%s", want, out)
		}
	}

	hashID := extractAstID(t, out, "__gpu(hash12,")
	dispID := extractAstID(t, out, "displace: __gpu((v) =>")
	surfID := extractAstID(t, out, "surface: __gpu((ctx) =>")
	mat2SurfID := extractAstID(t, out, "surface:__gpu(function(){},")
	mat3DispID := extractAstID(t, out, "displace: __gpu(({ worldPos")
	mat3SurfID := extractAstID(t, out, "surface: __gpu(({ worldNormal")

	makeExts := func(sec, spd float64) (map[string]ExtVal, map[string]ExtVal) {
		fObj := ExtVal{Kind: ExtObject, ObjID: 1, Fields: map[string]ExtVal{
			"seconds": {Kind: ExtNumber, Num: sec},
		}}
		dispExt := map[string]ExtVal{
			"f":     fObj,
			"speed": {Kind: ExtNumber, Num: spd},
		}
		surfExt := map[string]ExtVal{
			"tint":   {Kind: ExtVec, Lanes: 3, Floats: []float64{0.95, 0.45, 0.72}},
			"albedo": {Kind: ExtImage, AssetKind: "image", AssetID: 42},
			"hash12": {Kind: ExtFunc, AstID: hashID},
			"xform":  {Kind: ExtMat, Lanes: 4, Floats: []float64{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1}},
		}
		return dispExt, surfExt
	}

	dExt1, sExt1 := makeExts(1.25, 6.0)
	res1, err := CompileMaterial3D(CompileMaterial3DRequest{
		DisplaceAstID:     dispID,
		DisplaceExternals: dExt1,
		SurfaceAstID:      surfID,
		SurfaceExternals:  sExt1,
	})
	if err != nil {
		t.Fatalf("CompileMaterial3D: %v", err)
	}
	for _, want := range []string{
		"cbuffer UserUniforms : register(b3)",
		"column_major float4x4",
		"packoffset(c",
	} {
		if !strings.Contains(res1.HLSL.Uniforms, want) {
			t.Fatalf("expected %q in HLSL.Uniforms:\n%s", want, res1.HLSL.Uniforms)
		}
	}
	if !strings.Contains(res1.HLSL.Displace, "float3 _user_displace(VertCtx3D v)") {
		t.Fatalf("unexpected HLSL.Displace:\n%s", res1.HLSL.Displace)
	}
	for _, want := range []string{
		"float hash12(float2 p)",
		"float4 _user_surface(SurfCtx3D ctx)",
		"_amSampleTexPS_0(ctx.uv)",
		"saturate(dot(ctx.worldNormal, ctx.viewDir))",
		"_amEvalPBR(ctx,",
		"mul(",
	} {
		if !strings.Contains(res1.HLSL.Surface, want) {
			t.Fatalf("expected %q in HLSL.Surface:\n%s", want, res1.HLSL.Surface)
		}
	}
	if res1.Textures[0].AssetID != 42 || res1.MapSlot != -1 {
		t.Fatalf("unexpected texture slots: tex0=%+v mapSlot=%d", res1.Textures[0], res1.MapSlot)
	}
	if len(res1.UniformData) == 0 || len(res1.UniformData)%16 != 0 {
		t.Fatalf("uniform buffer length %d must be non-empty multiple of 16", len(res1.UniformData))
	}

	dExt2, sExt2 := makeExts(3.5, 9.0)
	res2, err := CompileMaterial3D(CompileMaterial3DRequest{
		DisplaceAstID:     dispID,
		DisplaceExternals: dExt2,
		SurfaceAstID:      surfID,
		SurfaceExternals:  sExt2,
	})
	if err != nil {
		t.Fatalf("CompileMaterial3D (cache hit): %v", err)
	}
	if res2.Shader3D != res1.Shader3D {
		t.Fatalf("expected cache hit to reuse identical *Shader3D")
	}
	gotSec := math.Float32frombits(binary.LittleEndian.Uint32(res2.UniformData[0:4]))
	if math.Abs(float64(gotSec)-3.5) > 1e-5 {
		t.Fatalf("expected updated f.seconds=3.5 at offset 0, got %v", gotSec)
	}

	resMap, err := CompileMaterial3D(CompileMaterial3DRequest{SurfaceAstID: mat2SurfID})
	if err != nil {
		t.Fatalf("CompileMaterial3D (mat2 ctx.map): %v", err)
	}
	if resMap.MapSlot != 0 || !strings.Contains(resMap.HLSL.Surface, "_amSampleTexPS_0(ctx.uv)") {
		t.Fatalf("expected MapSlot=0 and _amSampleTexPS_0, got slot=%d\n%s", resMap.MapSlot, resMap.HLSL.Surface)
	}

	resDestr, err := CompileMaterial3D(CompileMaterial3DRequest{DisplaceAstID: mat3DispID, SurfaceAstID: mat3SurfID})
	if err != nil {
		t.Fatalf("CompileMaterial3D (mat3 destructured): %v", err)
	}
	if !strings.Contains(resDestr.HLSL.Displace, "_v.worldPos") ||
		!strings.Contains(resDestr.HLSL.Surface, "_ctx.worldNormal") ||
		!strings.Contains(resDestr.HLSL.Surface, "_ctx.keyLightDir") ||
		!strings.Contains(resDestr.HLSL.Surface, "_ctx.keyLightColor") ||
		!strings.Contains(resDestr.HLSL.Surface, "_ctx.ambientColor") {
		t.Fatalf("destructured 3D contexts failed:\nVS:\n%s\nPS:\n%s", resDestr.HLSL.Displace, resDestr.HLSL.Surface)
	}

	for _, want := range []string{
		"struct _AmUserU {",
		"float4x4 ",
		"inline _AmUserU _amLoadUserU(constant float4* _amURegs)",
		"_amURegs[",
	} {
		if !strings.Contains(res1.MSL.Uniforms, want) {
			t.Fatalf("expected %q in MSL.Uniforms:\n%s", want, res1.MSL.Uniforms)
		}
	}
	for _, want := range []string{
		"inline float3 _user_displace(_AM_VS_PARAMS, VertCtx3D v)",
		"_u.",
	} {
		if !strings.Contains(res1.MSL.Displace, want) {
			t.Fatalf("expected %q in MSL.Displace:\n%s", want, res1.MSL.Displace)
		}
	}
	for _, want := range []string{
		"inline float hash12(_AM_PS_PARAMS, float2 p)",
		"inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx)",
		"_amSampleTexPS_0(ctx.uv)",
		"saturate(dot(ctx.worldNormal, ctx.viewDir))",
		"_amEvalPBR(ctx,",
		"hash12(_AM_PS_ARGS,",
	} {
		if !strings.Contains(res1.MSL.Surface, want) {
			t.Fatalf("expected %q in MSL.Surface:\n%s", want, res1.MSL.Surface)
		}
	}
	allMSL := res1.MSL.Uniforms + "\n" + res1.MSL.Displace + "\n" + res1.MSL.Surface
	for _, forbidden := range []string{"cbuffer ", "packoffset(", "mul(", "lerp(", "frac(", "ddx(", "ddy("} {
		if strings.Contains(allMSL, forbidden) {
			t.Fatalf("MSL output contains stray HLSL token %q:\n%s", forbidden, allMSL)
		}
	}
	if res1.Shader3D == nil {
		t.Fatalf("CompileMaterial3D returned nil Shader3D handle")
	}
}

func TestMaterial3DVertexStageValidation(t *testing.T) {
	cases := []struct {
		file    string
		wantErr string
	}{
		{"material3d_displace_discard.js", "discard() cannot be used inside a 3D displace"},
		{"material3d_displace_dfdx.js", "dfdx() cannot be used inside a 3D displace"},
	}
	for _, tc := range cases {
		t.Run(tc.file, func(t *testing.T) {
			out := transformFixture(t, tc.file)
			dispID := extractAstID(t, out, "displace: __gpu((v) =>")
			_, err := CompileMaterial3D(CompileMaterial3DRequest{DisplaceAstID: dispID})
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("CompileMaterial3D(%s) err = %v, want substring %q", tc.file, err, tc.wantErr)
			}
		})
	}
}

func TestGLSLStd140Vec3AndReservedIdents(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "glsl_std140_reserved.ts"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	sh, err := Compile(string(raw))
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	em := glslgen.Emit2D(sh.mod)
	// Bridge uniforms occupy 43 words (lanes 0..42), followed by:
	//   T0    (float, 1 lane): offset 224
	//   Color (vec3,  3 lanes): aligned to 16 -> offset 240, 244, 248 (size 12 in std140)
	//   Alpha (float, 1 lane): packed immediately at offset 252 (NOT 256!)
	const bridgeWords = 43
	if len(em.Lanes) != bridgeWords+5 {
		t.Fatalf("expected %d lanes, got %d", bridgeWords+5, len(em.Lanes))
	}
	got := em.Lanes[bridgeWords:]
	want := []int32{224, 240, 244, 248, 252}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("std140 user lane[%d] = %d, want %d (all=%v)", i, got[i], want[i], got)
		}
	}
	for _, wantStr := range []string{"float _uv_T0;", "vec3 _uv_Color;", "float _uv_Alpha;", "float _g_active ="} {
		if !strings.Contains(em.GLSL, wantStr) {
			t.Fatalf("expected %q in GLSL:\n%s", wantStr, em.GLSL)
		}
	}
	verifyDirectBackends(t, sh)
}
