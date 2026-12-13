//go:build !js

package vulkan

import (
	"strings"
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gfx3d"
)

// TestShadersUpToDate checks that shaders_gen.go was generated from the
// shaders as they are: go generate ./internal/gpu/vulkan.
func TestShadersUpToDate(t *testing.T) {
	if gpu.SourceSum(shaderSource+effectSource) != shaderSum {
		t.Fatal("shader.glsl or effect.glsl changed since shaders_gen.go was generated: go generate ./internal/gpu/vulkan")
	}
}

// TestShaders3DUpToDate checks that shaders3d_gen.go matches the current 3D
// GLSL sources and every embedded 3D SPIR-V module has a valid SPIR-V header.
func TestShaders3DUpToDate(t *testing.T) {
	if gfx3d.GLSLSourceSum() != shaders3dSum {
		t.Fatal("gfx3d GLSL sources changed since shaders3d_gen.go was generated: go generate ./internal/gpu/vulkan")
	}
	for i, sp := range gfx3d.BuiltinShaders {
		b := builtin3DSPIRV[i]
		if len(b) < 20 || len(b)%4 != 0 {
			t.Fatalf("%s: invalid SPIR-V byte length %d", sp.Entry, len(b))
		}
		if w := words(b); w[0] != 0x07230203 {
			t.Fatalf("%s: invalid SPIR-V magic 0x%08x", sp.Entry, w[0])
		}
	}
}

// TestEffectSource checks the source of effects: the version line, the
// shader with EFFECT defined, the effect's function between the head and
// the tail.
func TestEffectSource(t *testing.T) {
	src := EffectSource("vec4 effect(vec2 p, Effect e) { return vec4(1.0); }")
	if !strings.HasPrefix(src, "#version 450\n#define EFFECT\n") || !strings.Contains(src, "struct Effect {") ||
		strings.Index(src, "return vec4(1.0)") > strings.LastIndex(src, "void main()") {
		t.Fatal("EffectSource puts the effect elsewhere")
	}
	if w := ShaderEffectStub(); len(w) < 5 || w[0] != 0x07230203 {
		t.Fatal("ShaderEffectStub is no SPIR-V")
	}
}
