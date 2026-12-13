//go:build windows

package d3d11

import (
	"image"
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

func (r *Renderer) touchClipMask(id uint64) uintptr {
	if r.clipMasks == nil {
		return 0
	}
	t := r.clipMasks[id]
	if t == nil || t.srv == 0 {
		return 0
	}
	t.lastFrame = r.frame
	return t.srv
}

// renderClipMask renders the combined coverage mask for shapes over area directly
// on the GPU into a cached render target keyed by id, avoiding CPU pixel
// resampling in raster.ClipMask. Returns 0 when shapes requires CPU fallback
// (continuous corners or gradient-masked clips).
func (r *Renderer) renderClipMask(id uint64, shapes []scene.ClipShape, area image.Rectangle) uintptr {
	w, h := area.Dx(), area.Dy()
	if w <= 0 || h <= 0 {
		return 0
	}
	ax0, ay0 := float32(area.Min.X), float32(area.Min.Y)
	ax1, ay1 := float32(area.Max.X), float32(area.Max.Y)

	// Filter out enclosing axis-aligned integer clips and reject unsupported modes.
	var activeBuf [8]int
	active := activeBuf[:0]
	var maskViewsBuf [8]uintptr
	maskViews := maskViewsBuf[:0]
	emptyResult := false

	for i := range shapes {
		s := &shapes[i]
		if s.Continuous || s.Paint != scene.PaintSolid {
			return 0
		}
		if s.Rect.W <= 0 || s.Rect.H <= 0 {
			emptyResult = true
			continue
		}
		if s.Transform.Set {
			if _, ok := s.Transform.Inverse(); !ok {
				emptyResult = true
				continue
			}
		} else if !s.Masks() && s.Radii == [4]float32{} && gpu.IntegerClip(s.Rect) &&
			s.Rect.X <= ax0 && s.Rect.Y <= ay0 && s.Rect.X+s.Rect.W >= ax1 && s.Rect.Y+s.Rect.H >= ay1 {
			continue
		}
		var mv uintptr
		if s.Mask != nil {
			if s.Mask.W <= 0 || s.Mask.H <= 0 || (!s.Transform.Set && !gpu.IntegerClip(s.Rect)) {
				return 0
			}
			mv = r.imageView(s.Mask)
			if mv == 0 {
				return 0
			}
		}
		active = append(active, i)
		maskViews = append(maskViews, mv)
	}

	if r.clipMasks == nil {
		r.clipMasks = map[uint64]*texture{}
	}
	dst := r.clipMasks[id]
	if dst == nil {
		dst = &texture{}
		r.clipMasks[id] = dst
	}
	if dst.tex == 0 || dst.w != w || dst.h != h {
		if err := r.newTarget(dst, w, h, true); err != nil {
			return 0
		}
	}
	dst.lastFrame = r.frame

	ctx := r.ctx
	// Ensure no clip target is bound as SRV before rendering into it.
	var zero [6]uintptr
	ctxCall(ctx, ctxPSSetShaderResources, 0, 6, uintptr(unsafe.Pointer(&zero[0])))

	if emptyResult {
		clear := [4]float32{0, 0, 0, 0}
		ctxCall(ctx, ctxClearRenderTargetView, dst.rtv, uintptr(unsafe.Pointer(&clear[0])))
		return dst.srv
	}
	if len(active) == 0 {
		clear := [4]float32{0, 0, 0, 1}
		ctxCall(ctx, ctxClearRenderTargetView, dst.rtv, uintptr(unsafe.Pointer(&clear[0])))
		return dst.srv
	}

	if r.clipInstBuf == 0 {
		bd := bufferDesc{
			ByteWidth:      uint32(gpu.InstanceSize),
			Usage:          usageDynamic,
			BindFlags:      bindVertexBuffer,
			CPUAccessFlags: cpuAccessWrite,
		}
		if failed(call(r.device, devCreateBuffer, uintptr(unsafe.Pointer(&bd)), 0, uintptr(unsafe.Pointer(&r.clipInstBuf)))) {
			return 0
		}
	}

	if len(active) > 1 && (r.clipTmp.tex == 0 || r.clipTmp.w < w || r.clipTmp.h < h) {
		tw, th := max(w, r.clipTmp.w), max(h, r.clipTmp.h)
		if err := r.newTarget(&r.clipTmp, tw, th, true); err != nil {
			return 0
		}
	}

	// Choose ping-pong order so the final pass always lands in dst.
	cur, prev := dst, &r.clipTmp
	if len(active)%2 == 0 {
		cur, prev = &r.clipTmp, dst
	}

	// Bind static 2D pipeline state once for all clip passes.
	ctxCall(ctx, ctxRSSetState, r.raster)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxIASetInputLayout, r.layout)
	stride, offset := uint32(gpu.InstanceSize), uint32(0)
	ctxCall(ctx, ctxIASetVertexBuffers, 0, 1, uintptr(unsafe.Pointer(&r.clipInstBuf)), uintptr(unsafe.Pointer(&stride)), uintptr(unsafe.Pointer(&offset)))
	ctxCall(ctx, ctxVSSetShader, r.vs, 0, 0)
	ctxCall(ctx, ctxVSSetConstantBuffers, 0, 1, uintptr(unsafe.Pointer(&r.cbuf)))
	ctxCall(ctx, ctxPSSetShader, r.ps, 0, 0)
	ctxCall(ctx, ctxPSSetSamplers, 0, 1, uintptr(unsafe.Pointer(&r.samp)))
	ctxCall(ctx, ctxOMSetBlendState, r.blend, 0, 0xffffffff)

	sc := gpu.Scissor{Right: int32(w), Bottom: int32(h)}
	ctxCall(ctx, ctxRSSetScissorRects, 1, uintptr(unsafe.Pointer(&sc)))
	zeroColor := [4]float32{0, 0, 0, 0}

	for step, si := range active {
		s := &shapes[si]
		mv := maskViews[step]

		var in gpu.Instance
		in.Color = [4]float32{1, 1, 1, 1}
		in.Radii = scene.Corners(s.Rect, s.Radii, false)
		if mv != 0 {
			iw, ih := float32(s.Mask.W), float32(s.Mask.H)
			in.UV = [4]float32{
				s.MaskSrc.X / iw,
				s.MaskSrc.Y / ih,
				(s.MaskSrc.X + s.MaskSrc.W) / iw,
				(s.MaskSrc.Y + s.MaskSrc.H) / ih,
			}
			in.Params = [4]float32{4, 0, 0, 1}
		} else {
			in.Params = [4]float32{0, 0, 0, 1}
		}

		clipMode := float32(3) // no clip on first shape
		if step > 0 {
			clipMode = 1 // multiply by previous pass's clip mask in t5
			in.Clip = [4]float32{0, 0, float32(prev.w), float32(prev.h)}
		}

		if s.Transform.Set {
			m := s.Transform
			w0 := float32(1)
			if m.Behind {
				w0 = -1
			}
			in.Rect = [4]float32{s.Rect.X, s.Rect.Y, s.Rect.W, s.Rect.H}
			in.Transform0 = [4]float32{m.A - ax0*m.G, m.C - ax0*m.H, m.X - ax0*w0, 1}
			in.Transform1 = [4]float32{m.B - ay0*m.G, m.D - ay0*m.H, m.Y - ay0*w0, clipMode}
			in.Transform2 = [4]float32{m.G, m.H, 0, 0}
			if m.Behind {
				in.Transform2[2] = 1
			}
		} else {
			in.Rect = [4]float32{s.Rect.X - ax0, s.Rect.Y - ay0, s.Rect.W, s.Rect.H}
			in.Transform0 = [4]float32{1, 0, 0, 0}
			in.Transform1 = [4]float32{0, 1, 0, clipMode}
		}

		// Upload single instance.
		var mappedBuf mapped
		if failed(ctxCall(ctx, ctxMap, r.clipInstBuf, 0, mapWriteDiscard, 0, uintptr(unsafe.Pointer(&mappedBuf)))) {
			return 0
		}
		*(*gpu.Instance)(ptr(mappedBuf.Data)) = in
		ctxCall(ctx, ctxUnmap, r.clipInstBuf, 0)

		// Unbind clipTex SRV before binding cur as RTV to avoid RTV/SRV hazard.
		var noSRV uintptr
		ctxCall(ctx, ctxPSSetShaderResources, 5, 1, uintptr(unsafe.Pointer(&noSRV)))
		ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&cur.rtv)), 0)
		ctxCall(ctx, ctxClearRenderTargetView, cur.rtv, uintptr(unsafe.Pointer(&zeroColor[0])))

		vp := viewport{W: float32(cur.w), H: float32(cur.h), MaxDepth: 1}
		ctxCall(ctx, ctxRSSetViewports, 1, uintptr(unsafe.Pointer(&vp)))
		globals := [4]float32{float32(cur.w), float32(cur.h), 0, 0}
		ctxCall(ctx, ctxUpdateSubresource, r.cbuf, 0, 0, uintptr(unsafe.Pointer(&globals[0])), 0, 0)

		if mv != 0 {
			ctxCall(ctx, ctxPSSetShaderResources, 2, 1, uintptr(unsafe.Pointer(&mv)))
		}
		if step > 0 {
			prevSRV := prev.srv
			ctxCall(ctx, ctxPSSetShaderResources, 5, 1, uintptr(unsafe.Pointer(&prevSRV)))
		}

		ctxCall(ctx, ctxDrawInstanced, 4, 1, 0, 0)
		cur, prev = prev, cur
	}

	// Unbind RTV and SRVs so dst.srv can safely be bound in drawBuilt.
	var noRTV uintptr
	ctxCall(ctx, ctxOMSetRenderTargets, 0, uintptr(unsafe.Pointer(&noRTV)), 0)
	ctxCall(ctx, ctxPSSetShaderResources, 0, 6, uintptr(unsafe.Pointer(&zero[0])))
	return dst.srv
}

func (r *Renderer) sweepClipMasks() {
	if len(r.clipMasks) == 0 {
		return
	}
	keep := r.imageKeep()
	for id, t := range r.clipMasks {
		if r.frame-t.lastFrame > keep {
			freeTexture(t)
			delete(r.clipMasks, id)
		}
	}
}

func (r *Renderer) releaseClipMasks() {
	for _, t := range r.clipMasks {
		freeTexture(t)
	}
	r.clipMasks = nil
	freeTexture(&r.clipTmp)
	free(&r.clipInstBuf)
}
