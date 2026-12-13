package gfx3d

import (
	_ "embed"
	"strings"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

//go:embed gfx3d_glsl.glsl
var glslTemplateSource string

//go:embed gfx3d_custom.glsl
var glslCustomTemplateSource string

const glslPreamble = "#version 450\n#extension GL_EXT_samplerless_texture_functions : enable\n"

var (
	glslSrcOnce         sync.Once
	glslFullBody        string
	glslCommonBody      string
	glslCustomShellHdr  string
	glslCustomVSEntries string
	glslCustomPSEntries string
	glslSourceSum       string
)

func initGLSL() {
	glslSrcOnce.Do(func() {
		coreNorm := normalizeLF(coreShaderSource)
		tmplNorm := normalizeLF(glslTemplateSource)
		glslSourceSum = gpu.SourceSum(coreNorm + tmplNorm)

		header, rest := cutSection(tmplNorm, builtinHeaderMarker)
		builtinHdr, entries := cutSection(rest, builtinEntriesMarker)
		glslFullBody, glslCommonBody = composeBackendSource(header, builtinHdr, entries)

		shellHdr, customRest := cutSection(normalizeLF(glslCustomTemplateSource), customVSEntriesMarker)
		glslCustomShellHdr = shellHdr
		glslCustomVSEntries, glslCustomPSEntries = cutSection(customRest, customPSEntriesMarker)
	})
}

// GLSLSourceSum returns the SHA-256 of the built-in 3D GLSL sources
// (gfx3d_core.shader + gfx3d_glsl.glsl), used to verify precompiled SPIR-V.
func GLSLSourceSum() string { initGLSL(); return glslSourceSum }

// GLSLSource returns the full Vulkan GLSL 450 source for built-in shader id.
func GLSLSource(id ShaderID) string {
	initGLSL()
	sp := BuiltinShaders[id]
	stage := "#define AM_STAGE_PS 1\n"
	if sp.Vertex {
		stage = "#define AM_STAGE_VS 1\n"
	}
	entryMacro := "#define ENTRY_" + strings.ToUpper(sp.Entry) + " 1\n"
	return glslPreamble + stage + entryMacro + glslFullBody
}

// GLSLCommonPrefix returns the shared helper/uniform prefix of the 3D GLSL 450
// source before built-in-only entry points (without #version).
func GLSLCommonPrefix() string { initGLSL(); return glslCommonBody }

func BuildCustomGLSLVSSource(sh *scene.Shader3D, shadowPass bool) string {
	initGLSL()
	return glslPreamble + assembleCustomShader("#define AM_STAGE_VS 1\n", shadowPass, glslCommonBody, glslCustomShellHdr, sh.GLSLUniforms, "", sh.GLSLHelpers, sh.GLSLDisplace, glslCustomVSEntries)
}

func BuildCustomGLSLPSSource(sh *scene.Shader3D, shadowPass, isVSM bool) string {
	initGLSL()
	stage := "#define AM_STAGE_PS 1\n"
	if shadowPass && isVSM {
		stage += "#define AM_SHADOW_VSM 1\n"
	}
	return glslPreamble + assembleCustomShader(stage, shadowPass, glslCommonBody, glslCustomShellHdr, sh.GLSLUniforms, "", sh.GLSLHelpers, sh.GLSLSurface, glslCustomPSEntries)
}
