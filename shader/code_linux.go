//go:build linux && (amd64 || arm64)

package shader

import (
	"log"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/vulkan"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/glslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
)

func code(mod *ir.Module, fx *scene.Effect) {
	em := glslgen.Emit2D(mod)
	fx.GLSL = em.GLSL
	spv, err := vulkan.CompileEffect(em.GLSL)
	if err == nil {
		fx.SPIRV.Compiled = spv
	} else {
		log.Printf("haruhikage: shader: SPIR-V: %v", err)
	}
	fx.Shader = &scene.ShaderLayout{
		Lanes: em.Lanes,
		Size:  em.Size,
	}
}
