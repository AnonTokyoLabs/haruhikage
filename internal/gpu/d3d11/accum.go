//go:build windows

package d3d11

import (
	_ "embed"
	"fmt"
	"sync"
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

//go:embed accum.hlsl
var accumHLSL string

var accumShaderCache struct {
	once             sync.Once
	addDXBC, resDXBC []byte
	err              error
}

func compileAccumShaders() ([]byte, []byte, error) {
	accumShaderCache.once.Do(func() {
		var err error
		if accumShaderCache.addDXBC, err = compile(accumHLSL, "accumAddPS", "ps_4_0"); err != nil {
			accumShaderCache.err = fmt.Errorf("d3d11: accum add shader: %w", err)
			return
		}
		if accumShaderCache.resDXBC, err = compile(accumHLSL, "accumResolvePS", "ps_4_0"); err != nil {
			accumShaderCache.err = fmt.Errorf("d3d11: accum resolve shader: %w", err)
		}
	})
	return accumShaderCache.addDXBC, accumShaderCache.resDXBC, accumShaderCache.err
}

type accumState struct {
	addPS, resolvePS uintptr
	addBlend         uintptr
	cb               uintptr
	sample, sum      texture
	hasSample        bool
}

func (a *accumState) release() {
	if a == nil {
		return
	}
	freeTexture(&a.sample)
	freeTexture(&a.sum)
	free(&a.cb)
	free(&a.addBlend)
	free(&a.resolvePS)
	free(&a.addPS)
	a.hasSample = false
}

func (f *Frames) ensureAccum(w, h int) (*accumState, error) {
	r := f.r
	if f.accum == nil {
		addBC, resBC, err := compileAccumShaders()
		if err != nil {
			return nil, err
		}
		a := &accumState{}
		if failed(call(r.device, devCreatePixelShader, uintptr(unsafe.Pointer(&addBC[0])), uintptr(len(addBC)), 0, uintptr(unsafe.Pointer(&a.addPS)))) ||
			failed(call(r.device, devCreatePixelShader, uintptr(unsafe.Pointer(&resBC[0])), uintptr(len(resBC)), 0, uintptr(unsafe.Pointer(&a.resolvePS)))) {
			a.release()
			return nil, fmt.Errorf("d3d11: cannot create accum pixel shaders")
		}
		bd := blendDesc{}
		bd.RenderTarget[0] = rtBlend{
			BlendEnable: 1,
			SrcBlend:    2, DestBlend: 2, BlendOp: 1, // ONE + ONE
			SrcBlendAlpha: 2, DestBlendAlpha: 2, BlendOpAlpha: 1,
			WriteMask: 0xf,
		}
		cd := bufferDesc{ByteWidth: 16, Usage: usageDefault, BindFlags: bindConstantBuffer}
		if failed(call(r.device, devCreateBlendState, uintptr(unsafe.Pointer(&bd)), uintptr(unsafe.Pointer(&a.addBlend)))) ||
			failed(call(r.device, devCreateBuffer, uintptr(unsafe.Pointer(&cd)), 0, uintptr(unsafe.Pointer(&a.cb)))) {
			a.release()
			return nil, fmt.Errorf("d3d11: cannot create accum pipeline state")
		}
		f.accum = a
	}
	a := f.accum
	if a.sample.tex == 0 || a.sample.w != w || a.sample.h != h {
		if err := r.newTarget(&a.sample, w, h, true); err != nil {
			return nil, err
		}
		a.hasSample = false
	}
	if a.sum.tex == 0 || a.sum.w != w || a.sum.h != h {
		if err := r.newTargetFormat(&a.sum, w, h, formatR32G32B32A32Float, true); err != nil {
			return nil, err
		}
	}
	return a, nil
}

func (f *Frames) drawAccumPass(dstRTV, srcSRV, ps, blend, cb uintptr, w, h int) {
	r := f.r
	ctx := r.ctx
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&dstRTV)), 0)
	ctxCall(ctx, ctxOMSetBlendState, blend, 0, 0xffffffff)
	ctxCall(ctx, ctxRSSetState, r.raster)
	vp := viewport{W: float32(w), H: float32(h), MaxDepth: 1}
	ctxCall(ctx, ctxRSSetViewports, 1, uintptr(unsafe.Pointer(&vp)))
	sc := gpu.Scissor{Right: int32(w), Bottom: int32(h)}
	ctxCall(ctx, ctxRSSetScissorRects, 1, uintptr(unsafe.Pointer(&sc)))
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxIASetInputLayout, 0)
	ctxCall(ctx, ctxVSSetShader, r.passVS, 0, 0)
	ctxCall(ctx, ctxPSSetShader, ps, 0, 0)
	if cb != 0 {
		ctxCall(ctx, ctxPSSetConstantBuffers, 1, 1, uintptr(unsafe.Pointer(&cb)))
	}
	ctxCall(ctx, ctxPSSetShaderResources, 4, 1, uintptr(unsafe.Pointer(&srcSRV)))
	ctxCall(ctx, ctxDrawInstanced, 4, 1, 0, 0)

	var zero uintptr
	ctxCall(ctx, ctxPSSetShaderResources, 4, 1, uintptr(unsafe.Pointer(&zero)))
	ctxCall(ctx, ctxOMSetRenderTargets, 0, uintptr(unsafe.Pointer(&zero)), 0)
}

// AccumSample renders motion-blur sub-sample s (skipping re-rendering when
// same is true and the previous sample is still held) and accumulates exact
// 0..255 channel integers into an RGBA32F render target on the GPU.
func (f *Frames) AccumSample(s *scene.Scene, first, same bool) error {
	a, err := f.ensureAccum(s.Width, s.Height)
	if err != nil {
		return err
	}
	ctx := f.r.ctx
	var zero uintptr
	if !same || !a.hasSample {
		ctxCall(ctx, ctxPSSetShaderResources, 4, 1, uintptr(unsafe.Pointer(&zero)))
		if err := f.drawSceneInto(s, a.sample.rtv); err != nil {
			return err
		}
		ctxCall(ctx, ctxOMSetRenderTargets, 0, uintptr(unsafe.Pointer(&zero)), 0)
		a.hasSample = true
	}
	if first {
		var z [4]float32
		ctxCall(ctx, ctxClearRenderTargetView, a.sum.rtv, uintptr(unsafe.Pointer(&z[0])))
	}
	f.drawAccumPass(a.sum.rtv, a.sample.srv, a.addPS, a.addBlend, 0, a.sum.w, a.sum.h)
	return nil
}

func (f *Frames) resolveAccumInto(n int, dstRTV uintptr, w, h int) error {
	a := f.accum
	if a == nil || a.sum.srv == 0 {
		return fmt.Errorf("d3d11: no accumulated motion-blur samples to resolve")
	}
	cb := [4]uint32{uint32(n), uint32(n / 2), 0, 0}
	ctxCall(f.r.ctx, ctxUpdateSubresource, a.cb, 0, 0, uintptr(unsafe.Pointer(&cb[0])), 0, 0)
	f.drawAccumPass(dstRTV, a.sum.srv, a.resolvePS, 0, a.cb, w, h)
	return nil
}

// ResolveAccum resolves the n accumulated motion-blur samples into the swap
// chain back buffer and copies it to the next alternating staging slot.
func (f *Frames) ResolveAccum(n int) error {
	a := f.accum
	if a == nil || a.sum.w <= 0 || a.sum.h <= 0 {
		return fmt.Errorf("d3d11: no accumulated motion-blur samples")
	}
	if err := f.r.resize(a.sum.w, a.sum.h); err != nil {
		return err
	}
	if err := f.resolveAccumInto(n, f.r.rtv, a.sum.w, a.sum.h); err != nil {
		return err
	}
	return f.copyBackToStaging()
}

// ResolveAccumTarget resolves the n accumulated motion-blur samples directly
// into caller-owned render target rtv (such as a registered NVENC VRAM surface).
func (f *Frames) ResolveAccumTarget(n int, rtv uintptr) error {
	a := f.accum
	if a == nil || a.sum.w <= 0 || a.sum.h <= 0 {
		return fmt.Errorf("d3d11: no accumulated motion-blur samples")
	}
	if err := f.resolveAccumInto(n, rtv, a.sum.w, a.sum.h); err != nil {
		return err
	}
	f.r.sweepIfDue()
	call(f.r.ctx, ctxFlush)
	return nil
}
