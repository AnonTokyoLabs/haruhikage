//go:build darwin

package shader

import (
	_ "embed"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/metal"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/shader"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir/msl"
)

//go:embed effect.metal
var effectMetal string

func code(p *shaderir.Program, fx *scene.Effect) ([]int, int) {
	fx.Metal.Source = metal.ShaderSource(msl.Fragment(p, "shaderFragment", shader.InstanceUniform) + "\n" + effectMetal)
	metal.PrecompileShader(fx.Metal.Source)
	return msl.UniformLanes(p)
}
