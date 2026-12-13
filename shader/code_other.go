//go:build !windows && !darwin && !(linux && (amd64 || arm64))

package shader

import (
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir"
)

func code(*shaderir.Program, *scene.Effect) ([]int, int) { return nil, 0 }
