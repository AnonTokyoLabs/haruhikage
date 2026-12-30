//go:build !windows && !darwin && !(linux && (amd64 || arm64))

package shader

import (
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
)

func code(*ir.Module, *scene.Effect) {}
