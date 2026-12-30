//go:build darwin

package shader

import (
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/metal"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/mslgen"
)

func code(mod *ir.Module, fx *scene.Effect) {
	em := mslgen.Emit2D(mod)
	fx.Metal.Source = metal.ShaderSource(em.MSL)
	metal.PrecompileShader(fx.Metal.Source)
	fx.Shader = &scene.ShaderLayout{
		Lanes: em.Lanes,
		Size:  em.Size,
	}
}
