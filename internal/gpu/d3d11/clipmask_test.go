//go:build windows

package d3d11

import (
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gputest"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// TestGPUClipMaskMatchesCPU verifies that GPU-rendered clip masks (single
// transformed rounded clip, even/odd nested clip ping-pong, transformed image
// mask, and perspective clip) match the CPU renderer.
func TestGPUClipMaskMatchesCPU(t *testing.T) {
	maskImg := scene.NewImageRGBA(64, 64, make([]byte, 64*64*4))
	for y := range 64 {
		for x := range 64 {
			dx, dy := float32(x)-31.5, float32(y)-31.5
			if dx*dx+dy*dy <= 26*26 {
				maskImg.Pix[(y*64+x)*4+3] = 255
			}
		}
	}

	cases := []struct {
		name string
		ops  []scene.Op
	}{
		{
			name: "rotated-rounded",
			ops: []scene.Op{
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 20, Y: 20, W: 88, H: 64}, Radii: [4]float32{14, 14, 14, 14}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(22)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpFill, Rect: scene.Rect{W: 128, H: 128}, Color: scene.Color{R: 230, G: 80, B: 40, A: 255}},
				{Kind: scene.OpPopClip},
			},
		},
		{
			name: "nested-even-pingpong",
			ops: []scene.Op{
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 16, Y: 16, W: 96, H: 96}, Radii: [4]float32{18, 18, 18, 18}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(15)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 24, Y: 24, W: 80, H: 80}, Radii: [4]float32{12, 12, 12, 12}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(-25)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpFill, Rect: scene.Rect{W: 128, H: 128}, Color: scene.Color{R: 40, G: 180, B: 220, A: 255}},
				{Kind: scene.OpPopClip},
				{Kind: scene.OpPopClip},
			},
		},
		{
			name: "nested-odd-three",
			ops: []scene.Op{
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 10, Y: 10, W: 108, H: 108}, Radii: [4]float32{16, 16, 16, 16}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(10)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 20, Y: 20, W: 88, H: 88}, Radii: [4]float32{10, 10, 10, 10}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(-18)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 30, Y: 18, W: 68, H: 92}, Radii: [4]float32{8, 8, 8, 8}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(33)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpFill, Rect: scene.Rect{W: 128, H: 128}, Color: scene.Color{R: 120, G: 210, B: 90, A: 255}},
				{Kind: scene.OpPopClip},
				{Kind: scene.OpPopClip},
				{Kind: scene.OpPopClip},
			},
		},
		{
			name: "transformed-image-mask",
			ops: []scene.Op{
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 32, Y: 32, W: 64, H: 64}, ImageIdx: 1, Src: scene.Rect{W: 64, H: 64}, Transform: scene.Translation(64, 64).Mul(scene.Rotation(28)).Mul(scene.Scaling(1.3, 0.9)).Mul(scene.Translation(-64, -64))},
				{Kind: scene.OpFill, Rect: scene.Rect{W: 128, H: 128}, Color: scene.Color{R: 250, G: 200, B: 50, A: 255}},
				{Kind: scene.OpPopClip},
			},
		},
		{
			name: "perspective-clip",
			ops: []scene.Op{
				{Kind: scene.OpPushClip, Rect: scene.Rect{X: 20, Y: 20, W: 88, H: 88}, Radii: [4]float32{12, 12, 12, 12}, Transform: scene.Projective(1, 0, 0, 1, 0, 0, 0.002, 0.001)},
				{Kind: scene.OpFill, Rect: scene.Rect{W: 128, H: 128}, Color: scene.Color{R: 190, G: 70, B: 230, A: 255}},
				{Kind: scene.OpPopClip},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := &scene.Scene{Width: 128, Height: 128, Clear: scene.Color{R: 15, G: 20, B: 30, A: 255}, Images: []*scene.Image{maskImg}, Ops: tc.ops}
			gpuPix, stride, err := RenderOffscreen(s)
			if err != nil {
				t.Fatalf("RenderOffscreen: %v", err)
			}
			gputest.Compare(t, tc.name, gpuPix, stride, s)
		})
	}
}
