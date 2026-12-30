//go:build windows

package shader

import (
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/d3d11"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/hlslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
)

func code(mod *ir.Module, fx *scene.Effect) {
	em := hlslgen.Emit2D(mod)
	fx.HLSL.Source = em.HLSL
	d3d11.PrecompileEffect(fx.HLSL.Source)
	fx.Shader = &scene.ShaderLayout{
		Lanes: em.Lanes,
		Size:  em.Size,
	}
}
