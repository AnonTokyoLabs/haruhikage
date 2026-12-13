//go:build linux && (amd64 || arm64)

package shader

import (
	"bytes"
	"log"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/vulkan"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/shader"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir/spirv"
)

func code(p *shaderir.Program, fx *scene.Effect) ([]int, int) {
	stub := vulkan.ShaderEffectStub()
	o := spirv.Options{Instance: shader.InstanceUniform}
	words, err := spirv.Effect(p, stub, o)
	if err == nil {
		o.Demote = true
		if demoted, err := spirv.Effect(p, stub, o); err == nil && !bytes.Equal(spirv.Bytes(demoted), spirv.Bytes(words)) && vulkan.Demote() {
			words = demoted
		}
		fx.SPIRV.Compiled = spirv.Bytes(words)
	} else {
		log.Printf("haruhikage: shader: SPIR-V: %v", err)
	}
	return spirv.UniformLanes(p)
}
