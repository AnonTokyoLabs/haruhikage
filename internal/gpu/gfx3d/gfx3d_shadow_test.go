package gfx3d

import (
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

func TestBuildShadowBatchesCoalescing(t *testing.T) {
	m1 := scene3d.NewMesh([]scene3d.Vertex{{Pos: [3]float32{0, 0, 0}}}, nil, []uint32{0, 0, 0})
	m2 := scene3d.NewMesh([]scene3d.Vertex{{Pos: [3]float32{1, 0, 0}}}, nil, []uint32{0, 0, 0})
	shSurfaceOnly := scene3d.NewShader(scene3d.ShaderSpec{
		HasSurface:  true,
		HLSLSurface: "return float4(1,0,0,1);",
	})
	shDisplace := scene3d.NewShader(scene3d.ShaderSpec{
		HasDisplace:  true,
		HLSLDisplace: "return v.worldPos;",
	})

	inst := []scene3d.Instance{{World: [16]float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, Color: [4]float32{1, 1, 1, 1}}}

	draws := []scene.DrawCmd3D{
		// Two different custom surface-only materials on m1: must coalesce into 1 FastOpaque shadow batch!
		{
			Mesh:       m1,
			Material:   scene.Material3D{Color: [4]float32{1, 0, 0, 1}, Shader: shSurfaceOnly, ShaderUniforms: []byte{1, 2, 3, 4}},
			Instances:  inst,
			CastShadow: true,
		},
		{
			Mesh:       m2,
			Material:   scene.Material3D{Color: [4]float32{0, 1, 0, 1}},
			Instances:  inst,
			CastShadow: true,
		},
		{
			Mesh:       m1,
			Material:   scene.Material3D{Color: [4]float32{0, 0, 1, 1}, Shader: shSurfaceOnly, ShaderUniforms: []byte{9, 8, 7, 6}},
			Instances:  inst,
			CastShadow: true,
		},
		// Built-in opaque draw on m1 also coalesces with the surface-only draws on m1!
		{
			Mesh:       m1,
			Material:   scene.Material3D{Color: [4]float32{0.5, 0.5, 0.5, 1}},
			Instances:  inst,
			CastShadow: true,
		},
		// Displaced custom shader on m1 must NOT coalesce into FastOpaque.
		{
			Mesh:       m1,
			Material:   scene.Material3D{Shader: shDisplace, ShaderUniforms: []byte{1, 1, 1, 1}},
			Instances:  inst,
			CastShadow: true,
		},
		// Non-shadow-caster must be ignored.
		{
			Mesh:       m1,
			Material:   scene.Material3D{Color: [4]float32{1, 1, 1, 1}},
			Instances:  inst,
			CastShadow: false,
		},
	}

	order, batches, extraInst := BuildShadowBatches(draws, func(int) bool { return true }, nil, nil)
	if len(order) != 5 {
		t.Fatalf("got %d shadow items, want 5", len(order))
	}
	if len(batches) != 3 {
		t.Fatalf("got %d shadow batches (%+v), want 3 (m1 FastOpaque x3, m2 FastOpaque x1, m1 Displace x1)", len(batches), batches)
	}
	// First two batches must be FastOpaque (m1 coalesced x3, m2 x1), last must be UseCustom (m1 displace).
	var foundM1Coalesced, foundM2, foundDisplace bool
	for _, b := range batches {
		if b.FastOpaque && b.CmdCount == 3 && b.InstCount == 3 {
			foundM1Coalesced = true
		} else if b.FastOpaque && b.CmdCount == 1 && b.InstCount == 1 {
			foundM2 = true
		} else if b.UseCustom && !b.FastOpaque && b.CmdCount == 1 && b.InstCount == 1 {
			foundDisplace = true
		}
	}
	if !foundM1Coalesced || !foundM2 || !foundDisplace {
		t.Fatalf("unexpected shadow batches: %+v", batches)
	}
	if extraInst != 3 {
		t.Fatalf("extraInst = %d, want 3 (only multi-cmd coalesced batch allocates tail slots)", extraInst)
	}
}
