package scene

import "github.com/AnonTokyoLabs/haruhikage/scene3d"

// Internal 3D scene types bound to *scene.Image textures.
type (
	TextureSlot3D = scene3d.TextureSlot[*Image]
	Material3D    = scene3d.Material[*Image]
	DrawCmd3D     = scene3d.DrawCmd[*Image]
	Scene3D       = scene3d.Frame[*Image]
)

// eachTextureCanvas3D invokes fn for every 2D/3D canvas image referenced by
// s's material texture slots so renderers draw them before the 3D pass.
func eachTextureCanvas3D(s *Scene3D, fn func(*Image)) {
	s.EachImage(func(img *Image) {
		if img.Scene != nil || img.Scene3D != nil {
			fn(img)
		}
	})
}
