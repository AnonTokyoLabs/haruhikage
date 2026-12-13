# haruhikage (春日影)

Standalone, zero-GUI 2D+3D offscreen rendering and video export engine in pure Go (`CGO_ENABLED=0`), extracted and decoupled from `mygo` for **Windows, macOS, and Linux**.

- **Zero dependency on `mygo`** — no desktop window, no retained UI widget tree, no signal graph.
- **Stateless immediate-mode 2D + 3D API** — shapes, gradients (sRGB / Oklab), wide-gamut colors (Display P3 / Oklch), vector paths (stroke / dash / miter / trim / clip), transformed clipping (`ClipTransformed`), text shaping & rasterization (`ShapeText`, `ShapeRichText`, `RasterizeSpan`), SVG & YUV bitmaps, offscreen 2D `Canvas`, offscreen hardware 3D `Canvas3D` (PBR / Toon / Edge / Basic / IBL / Shadows / Fog / MSAA / Supersampling), and offscreen `Layer` / `Blur` effects (`ExactLayerSizeEffect`).
- **Custom Kage-style Go fragment shaders (`shader/`)** — compiles once to HLSL (Direct3D 11), MSL (Metal), SPIR-V (Vulkan), and the CPU interpreter, supporting `Draw`, `DrawInstances`, `Fill`, and `LayerEffect`.
- **Cross-platform GPU + CPU rendering** — Direct3D 11 (Windows), Metal (macOS), Vulkan (Linux), and matching CPU rasterizer fallback.
- **Hardware-accelerated video export + audio mixing** — zero-copy D3D11→NVENC (including GPU RGBA32F motion-blur accumulation), Media Foundation, AVFoundation/VideoToolbox (IOSurface zero-copy), Vulkan DMA-BUF→VA-API, GStreamer, and async ring-buffered FFmpeg, with 48 kHz Kaiser-sinc audio mixing (WAV + `audio/mp3`, `vorbis`, `flac`, `aac`).
- **Interactive headless preview (`Player`)** — dedicated OS-locked render thread with O(1) instant `Seek`, `RenderFrame` (RGBA), and `RenderFrameBGRA` (BGRA) for embedding smoothly into any GUI viewport (such as `mygo`) without contending with the host UI's render thread.
- **Modular pure-Go subpackages** — optional opt-in packages for per-frame flexbox layout & themed widgets (`ui/`), GPU 2D Canvas command replay & stroke/text shaders (`canvas/`), 3D glTF/HDRI/skinning/procedural geometry (`three/`), MikuMikuDance PMX/VMD/CCD-IK/XPBD cloth & silk physics (`mmd/`), GIF/WebP/streaming FFmpeg video & remote disk cache (`media/`), and audio FFT/waveform/sidechain-ducking DSP (`audio/dsp/`).

## Quick Example

```go
package main

import (
	"context"

	h "github.com/AnonTokyoLabs/haruhikage"
)

func main() {
	comp := h.Composition{
		Width: 1920, Height: 1080, FPS: 60, Frames: 180,
		Background: h.Hex("#09090b"),
		MotionBlur: h.MotionBlur{Samples: 8, Shutter: 180},
		Draw: func(p *h.Painter, f h.Frame) {
			x := float32(f.Interpolate([]float64{0, 179}, []float64{100, 1600}, h.Interpolation{Easing: h.EaseInOut}))
			p.FillGradient(h.Rect{X: x, Y: 440, W: 220, H: 200}, h.LinearGradient{
				From: h.Hex("#38bdf8"), To: h.Hex("#f472b6"), Angle: 135, Oklab: true,
			}, 24)
			l := p.ShapeText("Haruhikage", h.TextStyle{Size: 72, Weight: h.WeightBold}, 0)
			p.Text(l, 120, 120, h.White)
		},
	}
	if err := h.Video(context.Background(), comp, "out.mp4", h.Options{}); err != nil {
		panic(err)
	}
}
```

## Acknowledgments

Special thanks to [MyGo](https://github.com/egoist/mygo) and all MyGo contributors. `haruhikage` is extracted from and built upon the pure-Go GPU backends (Direct3D 11, Metal, Vulkan), CPU rasterizer, shader compiler (`shaderir`), text shaping, audio decoding, and video rendering pipelines originally created in [MyGo](https://github.com/egoist/mygo) (licensed under the MIT License).

## License

Licensed under the [MIT License](./LICENSE).

