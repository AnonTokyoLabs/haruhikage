package scene

import mcolor "github.com/AnonTokyoLabs/haruhikage/math/color"

// Oklab returns c, in sRGB, in the Oklab color space, as the renderers
// mix gradients in it: the CPU's from this, the GPU's from the stops'
// values it gives them, or from the same math in their shaders.
func Oklab(c Color) [3]float32 {
	return mcolor.SRGBToOklab32(float32(c.R)/255, float32(c.G)/255, float32(c.B)/255)
}

func toLinear(c float32) float32 {
	return mcolor.SRGBToLinear32(c)
}
