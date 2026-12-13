package gfx3d

import (
	_ "embed"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

//go:embed gfx3d_metal.metal
var metalTemplateSource string

//go:embed gfx3d_custom.metal
var metalCustomTemplateSource string

var (
	metalSrcOnce         sync.Once
	metalFullSrc         string
	metalCommonSrc       string
	metalCustomShellHdr  string
	metalEmptyUniforms   string
	metalCustomVSEntries string
	metalCustomPSEntries string
)

func initMetal() {
	metalSrcOnce.Do(func() {
		header, entries := cutSection(normalizeLF(metalTemplateSource), builtinEntriesMarker)
		metalFullSrc, metalCommonSrc = composeBackendSource(header, "", entries)

		shellHdr, rest := cutSection(normalizeLF(metalCustomTemplateSource), emptyUniformsMarker)
		emptyU, rest := cutSection(rest, customVSEntriesMarker)
		vsEntries, psEntries := cutSection(rest, customPSEntriesMarker)
		metalCustomShellHdr = shellHdr
		metalEmptyUniforms = emptyU
		metalCustomVSEntries = vsEntries
		metalCustomPSEntries = psEntries
	})
}

// MetalSource returns the full built-in 3D MSL source for macOS Metal.
func MetalSource() string { initMetal(); return metalFullSrc }

// MetalCommonPrefix returns the shared helper/uniform prefix of the 3D MSL source
// before built-in-only entry points, used as the shell prefix for custom shaders.
func MetalCommonPrefix() string { initMetal(); return metalCommonSrc }

func BuildCustomMetalVSSource(sh *scene.Shader3D) string {
	initMetal()
	return assembleCustomShader("#define AM_STAGE_VS 1\n", false, metalCommonSrc, metalCustomShellHdr, sh.MSLUniforms, metalEmptyUniforms, sh.MSLHelpers, sh.MSLDisplace, metalCustomVSEntries)
}

func BuildCustomMetalPSSource(sh *scene.Shader3D, shadowPass bool) string {
	initMetal()
	return assembleCustomShader("#define AM_STAGE_PS 1\n", shadowPass, metalCommonSrc, metalCustomShellHdr, sh.MSLUniforms, metalEmptyUniforms, sh.MSLHelpers, sh.MSLSurface, metalCustomPSEntries)
}
