//go:build windows

package shader

import (
	_ "embed"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/d3d11"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/shader"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir/hlsl"
)

//go:embed effect.hlsl
var effectHLSL string

func code(p *shaderir.Program, fx *scene.Effect) ([]int, int) {
	fx.HLSL.Source = hlsl.Fragment(p, "shaderFragment", 2, 6, shader.InstanceUniform) + "\n" + effectHLSL
	d3d11.PrecompileEffect(fx.HLSL.Source)
	return hlsl.UniformLanes(p)
}
