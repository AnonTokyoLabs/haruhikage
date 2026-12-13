package gfx3d

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

func TestBuiltinSourcesIntegrity(t *testing.T) {
	cases := []struct {
		name      string
		source    func() string
		prefix    func() string
		forbidden []string
		wantPref  []string
	}{
		{
			name:      "HLSL",
			source:    Source,
			prefix:    CommonPrefix,
			forbidden: []string{"#include <metal_stdlib>", "[[stage_in]]", "discard_fragment()", "dfdx(", "dfdy("},
			wantPref:  []string{"cbuffer Frame3D", "cbuffer Lights3D", "cbuffer Material3D", "evalShadow(", "evalScenePBR(", "applySceneFog("},
		},
		{
			name:      "MSL",
			source:    MetalSource,
			prefix:    MetalCommonPrefix,
			forbidden: []string{"cbuffer ", "SV_Position", "SV_Target", "SV_IsFrontFace", "SampleCmpLevelZero", "packoffset(", "lerp(", "ddx(", "ddy(", "clip("},
			wantPref:  []string{"struct Frame3D", "struct Lights3D", "struct Material3D", "evalShadow(", "evalScenePBR(", "evalEnvDiffuse(", "evalEnvSpecular(", "applySceneFog("},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := tc.source()
			if src == "" {
				t.Fatal("empty builtin shader source")
			}
			for _, spec := range BuiltinShaders {
				if !strings.Contains(src, spec.Entry+"(") {
					t.Errorf("missing built-in shader entry %q", spec.Entry)
				}
			}
			for _, bad := range tc.forbidden {
				if strings.Contains(src, bad) {
					t.Errorf("contains stray cross-language token %q", bad)
				}
			}
			pref := tc.prefix()
			if strings.Contains(pref, builtinSplitMarker) || strings.Contains(pref, "vs3d(") {
				t.Fatal("CommonPrefix failed to split at BUILTIN_ONLY_START")
			}
			for _, want := range tc.wantPref {
				if !strings.Contains(pref, want) {
					t.Errorf("CommonPrefix missing %q", want)
				}
			}
		})
	}

	t.Run("GLSL", func(t *testing.T) {
		pref := GLSLCommonPrefix()
		for _, want := range []string{"uniform Frame3D", "uniform Lights3D", "uniform Material3D", "evalShadow(", "evalScenePBR(", "applySceneFog("} {
			if !strings.Contains(pref, want) {
				t.Errorf("GLSLCommonPrefix missing %q", want)
			}
		}
		for i, sp := range BuiltinShaders {
			src := GLSLSource(ShaderID(i))
			if !strings.HasPrefix(src, "#version 450\n") {
				t.Errorf("%s: missing #version 450 header", sp.Entry)
			}
			if !strings.Contains(src, "void main()") {
				t.Errorf("%s: missing void main()", sp.Entry)
			}
		}
	})
}

func TestCustomShaderShellAssembly(t *testing.T) {
	shWithU := scene.NewShader3D(scene.Shader3DSpec{
		HLSLUniforms: `cbuffer UserUniforms : register(b3) { float U_t : packoffset(c0.x); };`,
		HLSLDisplace: `float3 _user_displace(VertCtx3D v) { return v.worldPos + v.worldNormal * sin(U_t); }`,
		HLSLSurface:  `float4 _user_surface(SurfCtx3D ctx) { return float4(_amEvalPBR(ctx, float3(1,1,1), 0.3, 0.2, ctx.worldNormal), 1.0); }`,
		MSLUniforms:  `struct _AmUserU { float U_t; }; inline _AmUserU _amLoadUserU(constant float4* r) { _AmUserU u; u.U_t = r[0].x; return u; }`,
		MSLDisplace:  `inline float3 _user_displace(_AM_VS_PARAMS, VertCtx3D v) { return v.worldPos + v.worldNormal * sin(_u.U_t); }`,
		MSLSurface:   `inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) { return float4(_amEvalPBR(ctx, float3(1.0f), 0.3f, 0.2f, ctx.worldNormal), 1.0f); }`,
		GLSLUniforms: `layout(set = 0, binding = 3, std140) uniform UserUniforms { float U_t; vec3 _pad; };`,
		GLSLDisplace: `vec3 _user_displace(VertCtx3D v) { return v.worldPos + v.worldNormal * sin(U_t); }`,
		GLSLSurface:  `vec4 _user_surface(SurfCtx3D ctx) { return vec4(_amEvalPBR(ctx, vec3(1.0), 0.3, 0.2, ctx.worldNormal), 1.0); }`,
		HasDisplace:  true, HasSurface: true, UniformSize: 16,
	})
	shNoU := scene.NewShader3D(scene.Shader3DSpec{
		HLSLSurface: `float4 _user_surface(SurfCtx3D ctx) { return float4(1,1,1,1); }`,
		MSLSurface:  `inline float4 _user_surface(_AM_PS_PARAMS, SurfCtx3D ctx) { return float4(1.0f); }`,
		GLSLSurface: `vec4 _user_surface(SurfCtx3D ctx) { return vec4(1.0); }`,
		HasSurface:  true,
	})
	if shWithU.Key == shNoU.Key {
		t.Fatal("distinct shaders produced identical Shader3D.Key")
	}

	cases := []struct {
		name   string
		src    string
		want   []string
		absent []string
	}{
		{"HLSL VS", BuildCustomVSSource(shWithU), []string{"#define AM_STAGE_VS 1", "vs3d_custom(", "vs3d_custom_shadow(", "_user_displace("}, nil},
		{"HLSL PS forward", BuildCustomPSSource(shWithU, false), []string{"#define AM_STAGE_PS 1", "ps3d_custom(", "_amEvalPBR("}, []string{"#define AM_SHADOW_PASS 1"}},
		{"HLSL PS shadow", BuildCustomPSSource(shWithU, true), []string{"#define AM_SHADOW_PASS 1", "ps3d_custom_shadow_pcf(", "ps3d_custom_shadow_vsm("}, nil},
		{"MSL VS", BuildCustomMetalVSSource(shWithU), []string{"#define AM_STAGE_VS 1", "vs3d_custom(", "vs3d_custom_shadow(", "_amLoadUserU("}, []string{"int _dummy;"}},
		{"MSL PS forward", BuildCustomMetalPSSource(shWithU, false), []string{"#define AM_STAGE_PS 1", "ps3d_custom(", "_amEvalShadow(", "_amEnvDiffuse("}, []string{"#define AM_SHADOW_PASS 1"}},
		{"MSL PS shadow", BuildCustomMetalPSSource(shWithU, true), []string{"#define AM_SHADOW_PASS 1", "ps3d_custom_shadow_pcf(", "ps3d_custom_shadow_vsm("}, nil},
		{"MSL PS empty uniforms", BuildCustomMetalPSSource(shNoU, false), []string{"int _dummy;"}, nil},
		{"GLSL VS", BuildCustomGLSLVSSource(shWithU, false), []string{"#version 450", "#define AM_STAGE_VS 1", "_user_displace("}, []string{"#define AM_SHADOW_PASS 1"}},
		{"GLSL VS shadow", BuildCustomGLSLVSSource(shWithU, true), []string{"#define AM_SHADOW_PASS 1", "gLightViewProj"}, nil},
		{"GLSL PS forward", BuildCustomGLSLPSSource(shWithU, false, false), []string{"#define AM_STAGE_PS 1", "_amEvalPBR("}, []string{"#define AM_SHADOW_PASS 1"}},
		{"GLSL PS shadow PCF", BuildCustomGLSLPSSource(shWithU, true, false), []string{"#define AM_SHADOW_PASS 1"}, []string{"#define AM_SHADOW_VSM 1"}},
		{"GLSL PS shadow VSM", BuildCustomGLSLPSSource(shWithU, true, true), []string{"#define AM_SHADOW_PASS 1", "#define AM_SHADOW_VSM 1"}, nil},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, w := range tc.want {
				if !strings.Contains(tc.src, w) {
					t.Errorf("missing %q", w)
				}
			}
			for _, a := range tc.absent {
				if strings.Contains(tc.src, a) {
					t.Errorf("unexpected %q", a)
				}
			}
		})
	}

	// If glslangValidator or glslang is available, compile custom GLSL stages to SPIR-V.
	var glslang string
	for _, name := range []string{"glslangValidator", "glslang"} {
		if p, err := exec.LookPath(name); err == nil {
			glslang = p
			break
		}
	}
	if glslang != "" {
		dir := t.TempDir()
		for _, c := range []struct{ name, stage, src string }{
			{"custom_vs", "vert", BuildCustomGLSLVSSource(shWithU, false)},
			{"custom_vs_shadow", "vert", BuildCustomGLSLVSSource(shWithU, true)},
			{"custom_ps", "frag", BuildCustomGLSLPSSource(shWithU, false, false)},
			{"custom_ps_pcf", "frag", BuildCustomGLSLPSSource(shWithU, true, false)},
			{"custom_ps_vsm", "frag", BuildCustomGLSLPSSource(shWithU, true, true)},
		} {
			inPath := filepath.Join(dir, c.name+"."+c.stage)
			outPath := filepath.Join(dir, c.name+".spv")
			if err := os.WriteFile(inPath, []byte(c.src), 0o600); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command(glslang, "-V", "--target-env", "vulkan1.1", "-S", c.stage, "-o", outPath, inPath).CombinedOutput(); err != nil {
				t.Fatalf("glslang %s: %v\n%s", c.name, err, out)
			}
		}
	}
}
