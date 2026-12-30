//go:build darwin

package metal

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gfx3d"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

const (
	pixelFormatRG16Float                                = 65
	pixelFormatRG32Float                                = 105
	pixelFormatDepth32Float                             = 252
	texType2D, texType2DMS                              = 2, 4
	storagePrivate                                      = 2
	primitiveTriangle                                   = 3
	indexTypeUInt32                                     = 1
	windingCCW                                          = 1
	cullNone, cullFront, cullBack                       = 0, 1, 2
	fillModeFill, fillModeLines                         = 0, 1
	cmpLessEqual, cmpAlways                             = 3, 7
	addrClampToEdge, addrRepeat, addrMirrorRepeat       = 0, 2, 3
	filterNearest                                       = 0
	mipFilterNone, mipFilterLinear                      = 0, 2
	blendSrcAlpha, blendOneMinusSrcAlpha, blendDstColor = 4, 5, 6
	storeActionDontCare                                 = 0
)

type mtlViewport struct {
	OriginX, OriginY, Width, Height, ZNear, ZFar float64
}

type mtlPipe3DKey struct {
	vsFn, fsFn                        id
	colorFormat, depthFormat, samples uint
	blending                          gfx3d.BlendMode
}

type mtlMesh3D struct {
	vb, ib, tb   id
	vbOff, tbOff int
	vbFrame      uint64
	isDyn        bool
	idxCount     uint32
	hasTan       bool
}

func (m *mtlMesh3D) free() {
	if m == nil {
		return
	}
	if !m.isDyn {
		release(&m.vb)
		release(&m.tb)
	}
	release(&m.ib)
}

type mtlUploadChunk struct {
	buf id
	cap int
	off int
}

type mtlShader3D struct {
	libVS, libPS, libPSShadow                            id
	fnVS, fnVSShadow, fnPS, fnPSShadowPCF, fnPSShadowVSM id
}

func (s *mtlShader3D) free() {
	if s == nil {
		return
	}
	for _, p := range [8]*id{&s.fnVS, &s.fnVSShadow, &s.fnPS, &s.fnPSShadowPCF, &s.fnPSShadowVSM, &s.libVS, &s.libPS, &s.libPSShadow} {
		release(p)
	}
}

type mtlIBL3D struct{ irradiance, prefilter id }

func (b *mtlIBL3D) free() {
	if b != nil {
		release(&b.irradiance)
		release(&b.prefilter)
	}
}

var (
	metal3DLibMu    sync.Mutex
	metal3DLibCache = map[id]id{}
)

// gfx3dState implements gfx3d.Driver on a single Metal Renderer.
type gfx3dState struct {
	r   *Renderer
	eng *gfx3d.Engine
	cb  id
	dst *canvasTexture

	lib3D       id
	fns         [gfx3d.NumBuiltinShaders]id
	vsmBlurPipe id
	pipes       map[mtlPipe3DKey]id

	dsOpaque, dsTransparent, dsNoDepth           id
	matSamps                                     [9][2]id
	sampShadowCmp, sampClamp, sampIBL            id
	whiteTex, flatNormalTex, dummyDepthTex, brdf id
	dummyTangentBuf, zeroUniformBuf              id

	uploads     [ringSize][]mtlUploadChunk
	uploadFrame [ringSize]uint64
	curInst     id
	curInstOff  int

	rtW, rtH, rtMSAA         int
	colorMSAA, colorResolved id
	depthTex                 id
	postTex                  [5]id // indexed by gfx3d.TargetKind
	shadowDepth, vsmDepth    id
	vsm                      [2]id

	// Active frame & pass state
	cbFrame  *gfx3d.CBFrame
	cbLights *gfx3d.CBLights
	enc      id
	lastPipe id
	lastDS   id
	lastMesh *mtlMesh3D
	lastCull uintptr
	lastFill uintptr
	defMat   bool
	passFmt  uint

	selDrawIndexed  objc.SEL
	selSetVBufOff   objc.SEL
	selSetViewports objc.SEL
}

func (r *Renderer) ensure3D() (*gfx3dState, error) {
	if r.g3d != nil {
		return r.g3d, nil
	}
	g := &gfx3dState{r: r, pipes: map[mtlPipe3DKey]id{}}
	g.eng = gfx3d.NewEngine(g)
	if err := g.init(); err != nil {
		g.release()
		return nil, err
	}
	r.g3d = g
	return g, nil
}

func (r *Renderer) drawCanvas3D(cb id, c *scene.Image, dst *canvasTexture) error {
	g, err := r.ensure3D()
	if err != nil {
		return err
	}
	g.cb, g.dst = cb, dst
	err = g.eng.Draw(c.W, c.H, c.Scene3D, r.frame)
	g.cb, g.dst = 0, nil
	return err
}

func (r *Renderer) release3DTargets() {
	if r.g3d != nil {
		r.g3d.freeTargets()
		r.g3d.eng.ResetTargets()
	}
}

func (r *Renderer) release3D() {
	if r.g3d != nil {
		r.g3d.release()
		r.g3d = nil
	}
}

func (r *Renderer) sweep3D() {
	if r.g3d == nil {
		return
	}
	keep := r.sweepMaxAge
	if keep == 0 {
		keep = sweepKeep
	}
	r.g3d.eng.Sweep(r.frame, keep)
}

func (g *gfx3dState) compileLib(src, label string) (id, error) {
	var errObj id
	lib := send(g.r.device, "newLibraryWithSource:options:error:", nsString(src), 0, uintptr(unsafe.Pointer(&errObj)))
	if lib == 0 {
		return 0, fmt.Errorf("metal gfx3d: compile %s failed: %s", label, describe(errObj))
	}
	return lib, nil
}

func (g *gfx3dState) builtinLibrary() (id, error) {
	dev := g.r.device
	metal3DLibMu.Lock()
	lib := metal3DLibCache[dev]
	metal3DLibMu.Unlock()
	if lib != 0 {
		return lib, nil
	}
	lib, err := g.compileLib(gfx3d.MetalSource(), "built-in 3D MSL")
	if err != nil {
		return 0, err
	}
	metal3DLibMu.Lock()
	if existing := metal3DLibCache[dev]; existing != 0 {
		release(&lib)
		lib = existing
	} else {
		metal3DLibCache[dev] = lib
	}
	metal3DLibMu.Unlock()
	return lib, nil
}

func (g *gfx3dState) makeSampler(flt, mip, addrS, addrT, aniso, cmpFn uintptr) (id, error) {
	sd := send(send(class("MTLSamplerDescriptor"), "alloc"), "init")
	if sd == 0 {
		return 0, errors.New("metal gfx3d: alloc MTLSamplerDescriptor failed")
	}
	defer release(&sd)
	send(sd, "setMinFilter:", flt)
	send(sd, "setMagFilter:", flt)
	send(sd, "setMipFilter:", mip)
	send(sd, "setSAddressMode:", addrS)
	send(sd, "setTAddressMode:", addrT)
	if aniso > 1 {
		send(sd, "setMaxAnisotropy:", aniso)
	}
	if cmpFn != 0 {
		send(sd, "setCompareFunction:", cmpFn)
	}
	s := send(g.r.device, "newSamplerStateWithDescriptor:", sd)
	if s == 0 {
		return 0, errors.New("metal gfx3d: newSamplerStateWithDescriptor failed")
	}
	return s, nil
}

func (g *gfx3dState) init() error {
	r := g.r
	lib, err := g.builtinLibrary()
	if err != nil {
		return err
	}
	g.lib3D = send(lib, "retain")
	for i, sp := range gfx3d.BuiltinShaders {
		fn := send(g.lib3D, "newFunctionWithName:", nsString(sp.Entry))
		if fn == 0 {
			return fmt.Errorf("metal gfx3d: missing shader function %s", sp.Entry)
		}
		g.fns[i] = fn
	}

	makeDS := func(cmpFn uintptr, write bool) (id, error) {
		desc := send(send(class("MTLDepthStencilDescriptor"), "alloc"), "init")
		if desc == 0 {
			return 0, errors.New("metal gfx3d: alloc MTLDepthStencilDescriptor failed")
		}
		defer release(&desc)
		send(desc, "setDepthCompareFunction:", cmpFn)
		if write {
			send(desc, "setDepthWriteEnabled:", 1)
		}
		ds := send(r.device, "newDepthStencilStateWithDescriptor:", desc)
		if ds == 0 {
			return 0, errors.New("metal gfx3d: newDepthStencilStateWithDescriptor failed")
		}
		return ds, nil
	}
	if g.dsOpaque, err = makeDS(cmpLessEqual, true); err != nil {
		return err
	}
	if g.dsTransparent, err = makeDS(cmpLessEqual, false); err != nil {
		return err
	}
	if g.dsNoDepth, err = makeDS(cmpAlways, false); err != nil {
		return err
	}

	addrs := [3]uintptr{addrClampToEdge, addrRepeat, addrMirrorRepeat}
	for ws := range 3 {
		for wt := range 3 {
			for near := range 2 {
				flt, mip, aniso := uintptr(filterLinear), uintptr(mipFilterLinear), uintptr(8)
				if near == 1 {
					flt, mip, aniso = filterNearest, mipFilterNone, 1
				}
				if g.matSamps[ws*3+wt][near], err = g.makeSampler(flt, mip, addrs[ws], addrs[wt], aniso, 0); err != nil {
					return err
				}
			}
		}
	}
	if g.sampShadowCmp, err = g.makeSampler(filterLinear, mipFilterNone, addrClampToEdge, addrClampToEdge, 1, cmpLessEqual); err != nil {
		return err
	}
	if g.sampClamp, err = g.makeSampler(filterLinear, mipFilterNone, addrClampToEdge, addrClampToEdge, 1, 0); err != nil {
		return err
	}
	if g.sampIBL, err = g.makeSampler(filterLinear, mipFilterLinear, addrRepeat, addrClampToEdge, 1, 0); err != nil {
		return err
	}

	g.whiteTex = r.newTexture(1, 1, pixelFormatRGBA8Unorm, usageShaderRead, []byte{255, 255, 255, 255}, 4)
	g.flatNormalTex = r.newTexture(1, 1, pixelFormatRGBA8Unorm, usageShaderRead, []byte{128, 128, 255, 255}, 4)
	if g.whiteTex == 0 || g.flatNormalTex == 0 {
		return errors.New("metal gfx3d: default 1x1 textures failed")
	}
	if g.dummyDepthTex, err = g.newTex3D(1, 1, 1, 1, pixelFormatDepth32Float, usageShaderRead, false); err != nil {
		return err
	}
	dummyTan := [4]float32{1, 0, 0, 1}
	g.dummyTangentBuf = send(r.device, "newBufferWithBytes:length:options:", uintptr(unsafe.Pointer(&dummyTan[0])), unsafe.Sizeof(dummyTan), 0)
	var zeroU [4]float32
	g.zeroUniformBuf = send(r.device, "newBufferWithBytes:length:options:", uintptr(unsafe.Pointer(&zeroU[0])), unsafe.Sizeof(zeroU), 0)
	if g.dummyTangentBuf == 0 || g.zeroUniformBuf == 0 {
		return errors.New("metal gfx3d: default dummy buffers failed")
	}

	g.selDrawIndexed = sel("drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:")
	g.selSetVBufOff = sel("setVertexBufferOffset:atIndex:")
	g.selSetViewports = sel("setViewports:count:")
	return nil
}

func (g *gfx3dState) freeTargets() {
	for _, p := range [...]*id{&g.colorMSAA, &g.colorResolved, &g.depthTex, &g.shadowDepth, &g.vsm[0], &g.vsm[1], &g.vsmDepth} {
		release(p)
	}
	for i := range g.postTex {
		release(&g.postTex[i])
	}
	g.rtW, g.rtH, g.rtMSAA = 0, 0, 0
}

func (g *gfx3dState) release() {
	if g == nil {
		return
	}
	g.eng.Release()
	g.freeTargets()
	release(&g.brdf)
	for s := range g.uploads {
		for i := range g.uploads[s] {
			release(&g.uploads[s][i].buf)
		}
		g.uploads[s] = nil
	}
	for i := range g.matSamps {
		release(&g.matSamps[i][0])
		release(&g.matSamps[i][1])
	}
	for k, p := range g.pipes {
		release(&p)
		delete(g.pipes, k)
	}
	for i := range g.fns {
		release(&g.fns[i])
	}
	for _, p := range [...]*id{
		&g.dummyTangentBuf, &g.zeroUniformBuf, &g.dummyDepthTex, &g.whiteTex, &g.flatNormalTex,
		&g.sampShadowCmp, &g.sampClamp, &g.sampIBL, &g.dsOpaque, &g.dsTransparent, &g.dsNoDepth,
		&g.vsmBlurPipe, &g.lib3D,
	} {
		release(p)
	}
}

func (g *gfx3dState) newTex3D(w, h, mips, samples int, format, usage uint, track bool) (id, error) {
	desc := send(class("MTLTextureDescriptor"), "texture2DDescriptorWithPixelFormat:width:height:mipmapped:", uintptr(format), uintptr(w), uintptr(h), 0)
	if desc == 0 {
		return 0, errors.New("metal gfx3d: alloc MTLTextureDescriptor failed")
	}
	if samples > 1 {
		send(desc, "setTextureType:", texType2DMS)
		send(desc, "setSampleCount:", uintptr(samples))
	} else {
		send(desc, "setTextureType:", texType2D)
		send(desc, "setSampleCount:", 1)
	}
	if mips > 1 {
		send(desc, "setMipmapLevelCount:", uintptr(mips))
	}
	send(desc, "setUsage:", uintptr(usage))
	send(desc, "setStorageMode:", storagePrivate)
	tex := send(g.r.device, "newTextureWithDescriptor:", desc)
	if tex == 0 {
		return 0, fmt.Errorf("metal gfx3d: newTexture %dx%d fmt=%d failed", w, h, format)
	}
	if track {
		g.eng.NoteTex()
	}
	return tex, nil
}

func (g *gfx3dState) allocUpload(n int) (id, int, []byte, error) {
	if n <= 0 {
		n = 16
	}
	aligned := (n + 255) &^ 255
	slot := g.r.inUse
	if g.uploadFrame[slot] != g.r.frame {
		g.uploadFrame[slot] = g.r.frame
		for i := range g.uploads[slot] {
			g.uploads[slot][i].off = 0
		}
	}
	for i := range g.uploads[slot] {
		c := &g.uploads[slot][i]
		if c.cap-c.off >= aligned {
			off := c.off
			c.off += aligned
			raw := unsafe.Slice((*byte)(unsafe.Add(ptr(send(c.buf, "contents")), off)), n)
			return c.buf, off, raw, nil
		}
	}
	newCap := max(aligned, 256*1024)
	if k := len(g.uploads[slot]); k > 0 {
		newCap = max(newCap, g.uploads[slot][k-1].cap*2)
	}
	buf := send(g.r.device, "newBufferWithLength:options:", uintptr(newCap), 0)
	if buf == 0 {
		return 0, 0, nil, errors.New("metal gfx3d: newBufferWithLength failed")
	}
	g.eng.NoteBuf()
	g.uploads[slot] = append(g.uploads[slot], mtlUploadChunk{buf: buf, cap: newCap, off: aligned})
	raw := unsafe.Slice((*byte)(ptr(send(buf, "contents"))), n)
	return buf, 0, raw, nil
}

func (g *gfx3dState) getPipe(key mtlPipe3DKey) (id, error) {
	if p := g.pipes[key]; p != 0 {
		return p, nil
	}
	desc := send(send(class("MTLRenderPipelineDescriptor"), "alloc"), "init")
	if desc == 0 {
		return 0, errors.New("metal gfx3d: alloc MTLRenderPipelineDescriptor failed")
	}
	defer release(&desc)
	send(desc, "setVertexFunction:", key.vsFn)
	if key.fsFn != 0 {
		send(desc, "setFragmentFunction:", key.fsFn)
	}
	sc := max(key.samples, uint(1))
	if respondsTo(desc, "setRasterSampleCount:") {
		send(desc, "setRasterSampleCount:", uintptr(sc))
	} else {
		send(desc, "setSampleCount:", uintptr(sc))
	}
	if key.depthFormat != 0 {
		send(desc, "setDepthAttachmentPixelFormat:", uintptr(key.depthFormat))
	}
	if key.colorFormat != 0 {
		ca := send(send(desc, "colorAttachments"), "objectAtIndexedSubscript:", 0)
		send(ca, "setPixelFormat:", uintptr(key.colorFormat))
		switch key.blending {
		case gfx3d.BlendAlpha:
			send(ca, "setBlendingEnabled:", 1)
			send(ca, "setSourceRGBBlendFactor:", blendSrcAlpha)
			send(ca, "setDestinationRGBBlendFactor:", blendOneMinusSrcAlpha)
			send(ca, "setSourceAlphaBlendFactor:", blendOne)
			send(ca, "setDestinationAlphaBlendFactor:", blendOneMinusSrcAlpha)
		case gfx3d.BlendAdditive:
			send(ca, "setBlendingEnabled:", 1)
			send(ca, "setSourceRGBBlendFactor:", blendSrcAlpha)
			send(ca, "setDestinationRGBBlendFactor:", blendOne)
			send(ca, "setSourceAlphaBlendFactor:", blendOne)
			send(ca, "setDestinationAlphaBlendFactor:", blendOne)
		case gfx3d.BlendMultiply:
			send(ca, "setBlendingEnabled:", 1)
			send(ca, "setSourceRGBBlendFactor:", blendDstColor)
			send(ca, "setDestinationRGBBlendFactor:", blendOneMinusSrcAlpha)
			send(ca, "setSourceAlphaBlendFactor:", blendOne)
			send(ca, "setDestinationAlphaBlendFactor:", blendOneMinusSrcAlpha)
		}
	}
	var errObj id
	pipe := send(g.r.device, "newRenderPipelineStateWithDescriptor:error:", desc, uintptr(unsafe.Pointer(&errObj)))
	if pipe == 0 {
		return 0, fmt.Errorf("metal gfx3d: newRenderPipelineState failed: %s", describe(errObj))
	}
	g.pipes[key] = pipe
	return pipe, nil
}

func (g *gfx3dState) setViewport(enc id, w, h int) {
	vp := mtlViewport{Width: float64(w), Height: float64(h), ZNear: 0, ZFar: 1}
	purego.SyscallN(msgSend, enc, uintptr(g.selSetViewports), uintptr(unsafe.Pointer(&vp)), 1)
	g.r.setScissor(enc, gpu.Scissor{Right: int32(w), Bottom: int32(h)})
}

func (g *gfx3dState) runFSPass(fsFn, srcTex, msaaTex, dstTex id, dstMip, dstW, dstH int, dstFmt uint, extra *gfx3d.CBExtra, samp id, sampSlot uintptr) error {
	pipe, err := g.getPipe(mtlPipe3DKey{vsFn: g.fns[gfx3d.ShaderFSVS], fsFn: fsFn, colorFormat: dstFmt, samples: 1})
	if err != nil {
		return err
	}
	rpd := send(renderPass, "renderPassDescriptor")
	ca := send(send(rpd, "colorAttachments"), "objectAtIndexedSubscript:", 0)
	send(ca, "setTexture:", dstTex)
	send(ca, "setLevel:", uintptr(dstMip))
	send(ca, "setLoadAction:", loadActionDontCare)
	send(ca, "setStoreAction:", storeActionStore)
	enc := send(g.cb, "renderCommandEncoderWithDescriptor:", rpd)
	send(enc, "setRenderPipelineState:", pipe)
	g.setViewport(enc, dstW, dstH)
	if extra != nil {
		send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(extra)), unsafe.Sizeof(*extra), 3)
	}
	if srcTex != 0 {
		send(enc, "setFragmentTexture:atIndex:", srcTex, 0)
	}
	if msaaTex != 0 {
		send(enc, "setFragmentTexture:atIndex:", msaaTex, 12)
	}
	if samp != 0 {
		send(enc, "setFragmentSamplerState:atIndex:", samp, sampSlot)
	}
	send(enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", primitiveTriStrip, 0, 4, 1)
	send(enc, "endEncoding")
	return nil
}

// ---------- gfx3d.Driver Implementation ----------

func (g *gfx3dState) SupportsMSAA(samples int) bool {
	return byte(send(g.r.device, "supportsTextureSampleCount:", uintptr(samples))) != 0
}

func (g *gfx3dState) PreuploadTextures(s3 *scene.Scene3D) error {
	s3.EachImage(func(img *scene.Image) { g.r.imageTexture(img) })
	return nil
}

func (g *gfx3dState) EnsureMainRT(w, h, msaa int) error {
	release(&g.colorMSAA)
	release(&g.colorResolved)
	release(&g.depthTex)
	var err error
	if msaa > 1 {
		g.colorMSAA, err = g.newTex3D(w, h, 1, msaa, pixelFormatRGBA16Float, usageRenderTarget|usageShaderRead, true)
	} else {
		g.colorResolved, err = g.newTex3D(w, h, 1, 1, pixelFormatRGBA16Float, usageRenderTarget|usageShaderRead, true)
	}
	if err != nil {
		return err
	}
	if g.depthTex, err = g.newTex3D(w, h, 1, msaa, pixelFormatDepth32Float, usageRenderTarget, true); err != nil {
		return err
	}
	g.rtW, g.rtH, g.rtMSAA = w, h, msaa
	return nil
}

func (g *gfx3dState) EnsurePostRT(kind gfx3d.TargetKind, w, h int) error {
	release(&g.postTex[kind])
	tex, err := g.newTex3D(w, h, 1, 1, pixelFormatBGRA8Unorm, usageRenderTarget|usageShaderRead, true)
	if err != nil {
		return err
	}
	g.postTex[kind] = tex
	return nil
}

func (g *gfx3dState) EnsureShadowRT(size int, kind scene3d.ShadowType) error {
	release(&g.shadowDepth)
	release(&g.vsm[0])
	release(&g.vsm[1])
	release(&g.vsmDepth)
	var err error
	switch kind {
	case scene3d.ShadowPCF:
		g.shadowDepth, err = g.newTex3D(size, size, 1, 1, pixelFormatDepth32Float, usageRenderTarget|usageShaderRead, true)
	case scene3d.ShadowVSM:
		if g.vsm[0], err = g.newTex3D(size, size, 1, 1, pixelFormatRG32Float, usageRenderTarget|usageShaderRead, true); err != nil {
			return err
		}
		if g.vsm[1], err = g.newTex3D(size, size, 1, 1, pixelFormatRG32Float, usageRenderTarget|usageShaderRead, true); err != nil {
			return err
		}
		if g.vsmDepth, err = g.newTex3D(size, size, 1, 1, pixelFormatDepth32Float, usageRenderTarget, true); err != nil {
			return err
		}
		if g.vsmBlurPipe == 0 {
			if g.r.lib == 0 {
				if err = g.r.makePipelines(&g.r.formats[0]); err != nil {
					return err
				}
			}
			g.vsmBlurPipe, err = g.r.passPipeline(g.r.lib, "blur", pixelFormatRG32Float)
		}
	}
	return err
}

func (g *gfx3dState) newBytesBuf(p unsafe.Pointer, n uintptr) (id, error) {
	b := send(g.r.device, "newBufferWithBytes:length:options:", uintptr(p), n, 0)
	if b == 0 {
		return 0, errors.New("metal gfx3d: newBufferWithBytes failed")
	}
	g.eng.NoteBuf()
	return b, nil
}

func (g *gfx3dState) UploadStaticMesh(m *scene3d.Mesh) (any, error) {
	gm := &mtlMesh3D{idxCount: uint32(len(m.Indices))}
	var err error
	if gm.vb, err = g.newBytesBuf(unsafe.Pointer(&m.Vertices[0]), uintptr(len(m.Vertices))*unsafe.Sizeof(scene3d.Vertex{})); err != nil {
		return nil, err
	}
	if gm.ib, err = g.newBytesBuf(unsafe.Pointer(&m.Indices[0]), uintptr(len(m.Indices))*4); err != nil {
		gm.free()
		return nil, err
	}
	if len(m.Tangents) == len(m.Vertices) && len(m.Tangents) > 0 {
		if gm.tb, err = g.newBytesBuf(unsafe.Pointer(&m.Tangents[0]), uintptr(len(m.Tangents))*16); err != nil {
			gm.free()
			return nil, err
		}
		gm.hasTan = true
	}
	return gm, nil
}

func (g *gfx3dState) UploadDynamicMesh(prev any, m *scene3d.Mesh, sameMeshID bool) (any, error) {
	gm, _ := prev.(*mtlMesh3D)
	if gm != nil && sameMeshID && gm.vb != 0 && gm.ib != 0 && gm.vbFrame == g.r.frame {
		return gm, nil
	}
	if gm == nil {
		gm = &mtlMesh3D{isDyn: true}
	}
	vBytes := len(m.Vertices) * int(unsafe.Sizeof(scene3d.Vertex{}))
	vb, vbOff, vRaw, err := g.allocUpload(vBytes)
	if err != nil {
		return gm, err
	}
	copy(unsafe.Slice((*scene3d.Vertex)(unsafe.Pointer(&vRaw[0])), len(m.Vertices)), m.Vertices)
	gm.vb, gm.vbOff, gm.vbFrame = vb, vbOff, g.r.frame

	if nIdx := uint32(len(m.Indices)); gm.ib == 0 || gm.idxCount != nIdx {
		release(&gm.ib)
		if gm.ib, err = g.newBytesBuf(unsafe.Pointer(&m.Indices[0]), uintptr(nIdx)*4); err != nil {
			return gm, err
		}
		gm.idxCount = nIdx
	}
	if len(m.Tangents) == len(m.Vertices) && len(m.Tangents) > 0 {
		tBytes := len(m.Tangents) * 16
		tb, tbOff, tRaw, err := g.allocUpload(tBytes)
		if err != nil {
			return gm, err
		}
		copy(unsafe.Slice((*[4]float32)(unsafe.Pointer(&tRaw[0])), len(m.Tangents)), m.Tangents)
		gm.tb, gm.tbOff, gm.hasTan = tb, tbOff, true
	} else {
		gm.tb, gm.tbOff, gm.hasTan = 0, 0, false
	}
	return gm, nil
}

func (g *gfx3dState) FreeMesh(h any, _ bool) {
	if gm, _ := h.(*mtlMesh3D); gm != nil {
		gm.free()
	}
}

func (g *gfx3dState) CreateCustomShader(sh *scene3d.Shader) (any, error) {
	gs := &mtlShader3D{}
	var err error
	if sh.HasDisplace {
		if sh.MSLDisplace == "" {
			return nil, fmt.Errorf("metal gfx3d: custom shader %s missing MSLDisplace", sh.Key)
		}
		if gs.libVS, err = g.compileLib(gfx3d.BuildCustomMetalVSSource(sh), "custom VS"); err != nil {
			gs.free()
			return nil, err
		}
		gs.fnVS = send(gs.libVS, "newFunctionWithName:", nsString("vs3d_custom"))
		gs.fnVSShadow = send(gs.libVS, "newFunctionWithName:", nsString("vs3d_custom_shadow"))
		if gs.fnVS == 0 || gs.fnVSShadow == 0 {
			gs.free()
			return nil, errors.New("metal gfx3d: missing vs3d_custom / vs3d_custom_shadow")
		}
	}
	if sh.HasSurface {
		if sh.MSLSurface == "" {
			gs.free()
			return nil, fmt.Errorf("metal gfx3d: custom shader %s missing MSLSurface", sh.Key)
		}
		if gs.libPS, err = g.compileLib(gfx3d.BuildCustomMetalPSSource(sh, false), "custom PS"); err != nil {
			gs.free()
			return nil, err
		}
		gs.fnPS = send(gs.libPS, "newFunctionWithName:", nsString("ps3d_custom"))
		if gs.fnPS == 0 {
			gs.free()
			return nil, errors.New("metal gfx3d: missing ps3d_custom")
		}
	}
	return gs, nil
}

func (g *gfx3dState) EnsureCustomShadowPS(h any, sh *scene3d.Shader, _ bool) error {
	gs, _ := h.(*mtlShader3D)
	if gs == nil || !sh.HasSurface || gs.libPSShadow != 0 {
		return nil
	}
	var err error
	if gs.libPSShadow, err = g.compileLib(gfx3d.BuildCustomMetalPSSource(sh, true), "custom shadow PS"); err != nil {
		return err
	}
	gs.fnPSShadowPCF = send(gs.libPSShadow, "newFunctionWithName:", nsString("ps3d_custom_shadow_pcf"))
	gs.fnPSShadowVSM = send(gs.libPSShadow, "newFunctionWithName:", nsString("ps3d_custom_shadow_vsm"))
	if gs.fnPSShadowPCF == 0 || gs.fnPSShadowVSM == 0 {
		return errors.New("metal gfx3d: missing ps3d_custom_shadow_pcf/vsm")
	}
	return nil
}

func (g *gfx3dState) FreeCustomShader(h any) {
	gs, _ := h.(*mtlShader3D)
	if gs == nil {
		return
	}
	for pk, p := range g.pipes {
		if (gs.fnVS != 0 && pk.vsFn == gs.fnVS) || (gs.fnVSShadow != 0 && pk.vsFn == gs.fnVSShadow) ||
			(gs.fnPS != 0 && pk.fsFn == gs.fnPS) || (gs.fnPSShadowPCF != 0 && pk.fsFn == gs.fnPSShadowPCF) ||
			(gs.fnPSShadowVSM != 0 && pk.fsFn == gs.fnPSShadowVSM) {
			release(&p)
			delete(g.pipes, pk)
		}
	}
	gs.free()
}

func (g *gfx3dState) BuildIBL(env *scene3d.EnvMap, needBRDF bool) (any, error) {
	if needBRDF && g.brdf == 0 {
		tex, err := g.newTex3D(gfx3d.IBLBRDFSize, gfx3d.IBLBRDFSize, 1, 1, pixelFormatRG16Float, usageRenderTarget|usageShaderRead, true)
		if err != nil {
			return nil, err
		}
		if err := g.runFSPass(g.fns[gfx3d.ShaderBRDFLUTPS], 0, 0, tex, 0, gfx3d.IBLBRDFSize, gfx3d.IBLBRDFSize, pixelFormatRG16Float, nil, 0, 0); err != nil {
			release(&tex)
			return nil, err
		}
		g.brdf = tex
	}

	rawBytes := unsafe.Slice((*byte)(unsafe.Pointer(&env.RGBA32F[0])), env.W*env.H*16)
	equirect := g.r.newTexture(env.W, env.H, pixelFormatRGBA32Float, usageShaderRead, rawBytes, env.W*16)
	if equirect == 0 {
		return nil, errors.New("metal gfx3d: upload hdr equirect failed")
	}
	defer release(&equirect)

	ibl := &mtlIBL3D{}
	var err error
	if ibl.irradiance, err = g.newTex3D(gfx3d.IBLIrradianceW, gfx3d.IBLIrradianceH, 1, 1, pixelFormatRGBA16Float, usageRenderTarget|usageShaderRead, true); err != nil {
		return nil, err
	}
	if err = g.runFSPass(g.fns[gfx3d.ShaderIBLIrradiancePS], equirect, 0, ibl.irradiance, 0, gfx3d.IBLIrradianceW, gfx3d.IBLIrradianceH, pixelFormatRGBA16Float, nil, g.sampIBL, 3); err != nil {
		ibl.free()
		return nil, err
	}
	if ibl.prefilter, err = g.newTex3D(gfx3d.IBLPrefilterW, gfx3d.IBLPrefilterH, gfx3d.IBLPrefilterMips, 1, pixelFormatRGBA16Float, usageRenderTarget|usageShaderRead, true); err != nil {
		ibl.free()
		return nil, err
	}
	for mip := range gfx3d.IBLPrefilterMips {
		mw, mh := max(gfx3d.IBLPrefilterW>>mip, 1), max(gfx3d.IBLPrefilterH>>mip, 1)
		extra := gfx3d.CBExtra{Params: [4]float32{float32(mip) / float32(gfx3d.IBLPrefilterMips-1), 0, 0, 0}}
		if err = g.runFSPass(g.fns[gfx3d.ShaderIBLPrefilterPS], equirect, 0, ibl.prefilter, mip, mw, mh, pixelFormatRGBA16Float, &extra, g.sampIBL, 3); err != nil {
			ibl.free()
			return nil, err
		}
	}
	return ibl, nil
}

func (g *gfx3dState) FreeIBL(h any) {
	if ibl, _ := h.(*mtlIBL3D); ibl != nil {
		ibl.free()
	}
}

func (g *gfx3dState) UploadInstances(total int, write func(dst []scene3d.Instance)) error {
	const instSize = int(unsafe.Sizeof(scene3d.Instance{}))
	buf, off, raw, err := g.allocUpload(max(total, 1) * instSize)
	if err != nil {
		return err
	}
	g.curInst, g.curInstOff = buf, off
	if total > 0 {
		write(unsafe.Slice((*scene3d.Instance)(unsafe.Pointer(&raw[0])), total))
	}
	return nil
}

func (g *gfx3dState) BeginFrame(frame *gfx3d.CBFrame, lights *gfx3d.CBLights) error {
	g.cbFrame, g.cbLights = frame, lights
	return nil
}

func (g *gfx3dState) EndFrame() { g.cbFrame, g.cbLights = nil, nil }

func (g *gfx3dState) bindPassGlobals(enc, shadowDepth, shadowVSM, irr, pref id) {
	send(enc, "setVertexBytes:length:atIndex:", uintptr(unsafe.Pointer(g.cbFrame)), unsafe.Sizeof(*g.cbFrame), 0)
	send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(g.cbFrame)), unsafe.Sizeof(*g.cbFrame), 0)
	send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(g.cbLights)), unsafe.Sizeof(*g.cbLights), 1)
	send(enc, "setVertexBuffer:offset:atIndex:", g.curInst, uintptr(g.curInstOff), 6)
	send(enc, "setFragmentTexture:atIndex:", shadowDepth, 7)
	send(enc, "setFragmentTexture:atIndex:", shadowVSM, 8)
	send(enc, "setFragmentTexture:atIndex:", irr, 9)
	send(enc, "setFragmentTexture:atIndex:", pref, 10)
	send(enc, "setFragmentTexture:atIndex:", or(g.brdf, g.whiteTex), 11)
	send(enc, "setFragmentSamplerState:atIndex:", g.sampShadowCmp, 1)
	send(enc, "setFragmentSamplerState:atIndex:", g.sampClamp, 2)
	send(enc, "setFragmentSamplerState:atIndex:", g.sampIBL, 3)
}

func (g *gfx3dState) BeginPass(kind gfx3d.PassKind, w, h int, clearLinear [4]float32, shadowType scene3d.ShadowType, shadowActive bool, iblHandle any) error {
	rpd := send(renderPass, "renderPassDescriptor")
	da := send(rpd, "depthAttachment")
	send(da, "setLoadAction:", loadActionClear)
	msgSetFloat(da, sel("setClearDepth:"), 1.0)

	g.lastPipe, g.lastDS, g.lastMesh, g.lastCull, g.lastFill, g.defMat = 0, 0, nil, 99, 99, false

	if kind != gfx3d.PassForward {
		g.passFmt = 0
		if kind == gfx3d.PassShadowVSM {
			g.passFmt = pixelFormatRG32Float
			ca := send(send(rpd, "colorAttachments"), "objectAtIndexedSubscript:", 0)
			send(ca, "setTexture:", g.vsm[0])
			send(ca, "setLoadAction:", loadActionClear)
			send(ca, "setStoreAction:", storeActionStore)
			msgSetClearColor(ca, sel("setClearColor:"), mtlClearColor{1, 1, 0, 1})
			send(da, "setTexture:", g.vsmDepth)
			send(da, "setStoreAction:", storeActionDontCare)
		} else {
			send(da, "setTexture:", g.shadowDepth)
			send(da, "setStoreAction:", storeActionStore)
		}
		enc := send(g.cb, "renderCommandEncoderWithDescriptor:", rpd)
		g.enc = enc
		g.setViewport(enc, w, h)
		send(enc, "setFrontFacingWinding:", windingCCW)
		send(enc, "setCullMode:", cullNone)
		send(enc, "setDepthStencilState:", g.dsOpaque)
		if kind == gfx3d.PassShadowPCF {
			msgSetDepthBias(enc, sel("setDepthBias:slopeScale:clamp:"), 1.5, 2.0, 0)
		}
		g.bindPassGlobals(enc, g.dummyDepthTex, g.whiteTex, g.whiteTex, g.whiteTex)
		return nil
	}

	g.passFmt = pixelFormatRGBA16Float
	targetTex := g.colorResolved
	if g.rtMSAA > 1 {
		targetTex = g.colorMSAA
	}
	ca := send(send(rpd, "colorAttachments"), "objectAtIndexedSubscript:", 0)
	send(ca, "setTexture:", targetTex)
	send(ca, "setLoadAction:", loadActionClear)
	send(ca, "setStoreAction:", storeActionStore)
	msgSetClearColor(ca, sel("setClearColor:"), mtlClearColor{float64(clearLinear[0]), float64(clearLinear[1]), float64(clearLinear[2]), float64(clearLinear[3])})
	send(da, "setTexture:", g.depthTex)
	send(da, "setStoreAction:", storeActionDontCare)

	enc := send(g.cb, "renderCommandEncoderWithDescriptor:", rpd)
	g.enc = enc
	g.setViewport(enc, w, h)
	send(enc, "setFrontFacingWinding:", windingCCW)
	sdTex, svTex, irrTex, prefTex := g.dummyDepthTex, g.whiteTex, g.whiteTex, g.whiteTex
	if shadowActive && shadowType == scene3d.ShadowPCF && g.shadowDepth != 0 {
		sdTex = g.shadowDepth
	}
	if shadowActive && shadowType == scene3d.ShadowVSM && g.vsm[0] != 0 {
		svTex = g.vsm[0]
	}
	if ibl, _ := iblHandle.(*mtlIBL3D); ibl != nil {
		irrTex, prefTex = ibl.irradiance, ibl.prefilter
	}
	g.bindPassGlobals(enc, sdTex, svTex, irrTex, prefTex)
	return nil
}

func (g *gfx3dState) texOr(img *scene.Image, fb id) id {
	if img != nil {
		if t := id(g.r.imageTexture(img)); t != 0 {
			return t
		}
	}
	return fb
}

func (g *gfx3dState) bindUserResources(b *gfx3d.BatchDraw, bindVS, bindPS bool) {
	enc := g.enc
	uBytes := b.UserUniforms
	var tempUBuf id
	if len(uBytes) > maxBytes {
		tempUBuf = send(g.r.device, "newBufferWithBytes:length:options:", uintptr(unsafe.Pointer(&uBytes[0])), uintptr(len(uBytes)), 0)
		defer release(&tempUBuf)
	}
	bindU := func(bufSel, bytesSel string) {
		if tempUBuf != 0 {
			send(enc, bufSel, tempUBuf, 0, 3)
		} else if len(uBytes) > 0 {
			send(enc, bytesSel, uintptr(unsafe.Pointer(&uBytes[0])), uintptr(len(uBytes)), 3)
		} else {
			send(enc, bufSel, g.zeroUniformBuf, 0, 3)
		}
	}
	if bindVS {
		bindU("setVertexBuffer:offset:atIndex:", "setVertexBytes:length:atIndex:")
	}
	if bindPS {
		bindU("setFragmentBuffer:offset:atIndex:", "setFragmentBytes:length:atIndex:")
	}
	sampSlots := [7]uintptr{0, 4, 5, 6, 7, 8, 9}
	var texIDs, sampIDs [7]id
	for k := range 7 {
		texIDs[k] = g.texOr(b.UserTexImgs[k], g.whiteTex)
		sampIDs[k] = g.matSamps[b.UserTexWrap[k]][b.UserTexNear[k]]
	}
	if bindVS {
		send(enc, "setVertexBytes:length:atIndex:", uintptr(unsafe.Pointer(&b.UserTexMeta[0])), unsafe.Sizeof(b.UserTexMeta), 4)
		for k := range 7 {
			send(enc, "setVertexTexture:atIndex:", texIDs[k], uintptr(k))
			send(enc, "setVertexSamplerState:atIndex:", sampIDs[k], sampSlots[k])
		}
	}
	if bindPS {
		send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(&b.UserTexMeta[0])), unsafe.Sizeof(b.UserTexMeta), 4)
		for k := range 7 {
			send(enc, "setFragmentTexture:atIndex:", texIDs[k], uintptr(k))
			send(enc, "setFragmentSamplerState:atIndex:", sampIDs[k], sampSlots[k])
		}
	}
}

func (g *gfx3dState) DrawBatch(kind gfx3d.PassKind, b *gfx3d.BatchDraw) error {
	enc := g.enc
	gm := b.Mesh.(*mtlMesh3D)
	gs, _ := b.Shader.(*mtlShader3D)

	var vsFn, fsFn id
	var key mtlPipe3DKey
	if kind != gfx3d.PassForward {
		vsFn = g.fns[b.Shadow.VS]
		if b.Shadow.CustomVS && gs != nil {
			vsFn = gs.fnVSShadow
		}
		if b.Shadow.HasPS {
			if b.Shadow.CustomPS && gs != nil {
				if kind == gfx3d.PassShadowVSM {
					fsFn = gs.fnPSShadowVSM
				} else {
					fsFn = gs.fnPSShadowPCF
				}
			} else {
				fsFn = g.fns[b.Shadow.PS]
			}
		}
		key = mtlPipe3DKey{vsFn: vsFn, fsFn: fsFn, colorFormat: g.passFmt, depthFormat: pixelFormatDepth32Float, samples: 1}
	} else {
		vsFn, fsFn = g.fns[gfx3d.ShaderVS], g.fns[gfx3d.ShaderPS]
		if b.UseCustomVS && gs != nil && gs.fnVS != 0 {
			vsFn = gs.fnVS
		}
		if b.UseCustomPS && gs != nil && gs.fnPS != 0 {
			fsFn = gs.fnPS
		}
		key = mtlPipe3DKey{vsFn: vsFn, fsFn: fsFn, colorFormat: g.passFmt, depthFormat: pixelFormatDepth32Float, samples: uint(g.rtMSAA), blending: b.Blend}
	}

	pipe, err := g.getPipe(key)
	if err != nil {
		return err
	}
	if pipe != g.lastPipe {
		send(enc, "setRenderPipelineState:", pipe)
		g.lastPipe = pipe
	}

	if kind != gfx3d.PassForward {
		if b.FastOpaque {
			if !g.defMat {
				var zero gfx3d.CBMaterial
				send(enc, "setVertexBytes:length:atIndex:", uintptr(unsafe.Pointer(&zero)), unsafe.Sizeof(zero), 2)
				if fsFn != 0 {
					send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(&zero)), unsafe.Sizeof(zero), 2)
					send(enc, "setFragmentTexture:atIndex:", g.whiteTex, 0)
					send(enc, "setFragmentTexture:atIndex:", g.whiteTex, 6)
					send(enc, "setFragmentSamplerState:atIndex:", g.sampClamp, 0)
				}
				g.defMat = true
			}
		} else {
			g.defMat = false
			send(enc, "setVertexBytes:length:atIndex:", uintptr(unsafe.Pointer(&b.Mat)), unsafe.Sizeof(b.Mat), 2)
			if fsFn != 0 {
				send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(&b.Mat)), unsafe.Sizeof(b.Mat), 2)
			}
			if b.UseCustomVS || b.UseCustomPS {
				g.bindUserResources(b, b.UseCustomVS, b.UseCustomPS)
			} else if fsFn != 0 {
				send(enc, "setFragmentTexture:atIndex:", g.texOr(b.MatTexImgs[0], g.whiteTex), 0)
				send(enc, "setFragmentTexture:atIndex:", g.texOr(b.MatTexImgs[6], g.whiteTex), 6)
				send(enc, "setFragmentSamplerState:atIndex:", g.matSamps[b.MatSampWrap][b.MatSampNear], 0)
			}
		}
	} else {
		mat := &b.Cmd.Material
		ds := g.dsOpaque
		if !mat.DepthTest {
			ds = g.dsNoDepth
		} else if !mat.DepthWrite {
			ds = g.dsTransparent
		}
		if ds != g.lastDS {
			send(enc, "setDepthStencilState:", ds)
			g.lastDS = ds
		}
		cull := uintptr(cullBack)
		switch mat.Side {
		case scene3d.SideBack:
			cull = cullFront
		case scene3d.SideDouble:
			cull = cullNone
		}
		if cull != g.lastCull {
			send(enc, "setCullMode:", cull)
			g.lastCull = cull
		}
		fill := uintptr(fillModeFill)
		if mat.Wireframe {
			fill = fillModeLines
		}
		if fill != g.lastFill {
			send(enc, "setTriangleFillMode:", fill)
			g.lastFill = fill
		}
		send(enc, "setVertexBytes:length:atIndex:", uintptr(unsafe.Pointer(&b.Mat)), unsafe.Sizeof(b.Mat), 2)
		send(enc, "setFragmentBytes:length:atIndex:", uintptr(unsafe.Pointer(&b.Mat)), unsafe.Sizeof(b.Mat), 2)
		if gs != nil {
			g.bindUserResources(b, b.UseCustomVS, b.UseCustomPS)
		}
		if !b.UseCustomPS {
			for k := range 7 {
				fb := g.whiteTex
				if k == 1 && b.MatFlatNormal {
					fb = g.flatNormalTex
				}
				send(enc, "setFragmentTexture:atIndex:", g.texOr(b.MatTexImgs[k], fb), uintptr(k))
			}
			send(enc, "setFragmentSamplerState:atIndex:", g.matSamps[b.MatSampWrap][b.MatSampNear], 0)
		}
	}

	if gm != g.lastMesh {
		send(enc, "setVertexBuffer:offset:atIndex:", gm.vb, uintptr(gm.vbOff), 5)
		if gm.hasTan && gm.tb != 0 {
			send(enc, "setVertexBuffer:offset:atIndex:", gm.tb, uintptr(gm.tbOff), 7)
		} else {
			send(enc, "setVertexBuffer:offset:atIndex:", g.dummyTangentBuf, 0, 7)
		}
		g.lastMesh = gm
	}
	purego.SyscallN(msgSend, enc, uintptr(g.selSetVBufOff), uintptr(g.curInstOff+b.StartInst*int(unsafe.Sizeof(scene3d.Instance{}))), 6)
	purego.SyscallN(msgSend, enc, uintptr(g.selDrawIndexed), primitiveTriangle, uintptr(b.IndexCount), indexTypeUInt32, gm.ib, uintptr(b.IndexStart)*4, uintptr(b.InstCount), 0, 0)
	return nil
}

func (g *gfx3dState) DrawSkybox() error {
	skyPipe, err := g.getPipe(mtlPipe3DKey{
		vsFn: g.fns[gfx3d.ShaderFSVS], fsFn: g.fns[gfx3d.ShaderSkyPS],
		colorFormat: pixelFormatRGBA16Float, depthFormat: pixelFormatDepth32Float, samples: uint(g.rtMSAA),
	})
	if err != nil {
		return err
	}
	send(g.enc, "setRenderPipelineState:", skyPipe)
	send(g.enc, "setDepthStencilState:", g.dsTransparent)
	send(g.enc, "setCullMode:", cullNone)
	send(g.enc, "setTriangleFillMode:", fillModeFill)
	send(g.enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:", primitiveTriStrip, 0, 4, 1)
	g.lastPipe, g.lastDS, g.lastCull, g.lastFill = skyPipe, g.dsTransparent, cullNone, fillModeFill
	return nil
}

func (g *gfx3dState) EndPass(gfx3d.PassKind) error {
	if g.enc != 0 {
		send(g.enc, "endEncoding")
		g.enc = 0
	}
	return nil
}

func (g *gfx3dState) BlurVSM(size int, pH, pV gpu.Pass) error {
	g.r.pass(g.cb, g.vsmBlurPipe, g.vsm[0], g.vsm[1], size, size, &pH)
	g.r.pass(g.cb, g.vsmBlurPipe, g.vsm[1], g.vsm[0], size, size, &pV)
	return nil
}

func (g *gfx3dState) RunPostPass(step *gfx3d.PostStep) error {
	dstTex := g.dst.tex
	if step.Dst != gfx3d.TargetCanvas {
		dstTex = g.postTex[step.Dst]
	}
	var srcTex, msaaTex, samp id
	if step.Src == gfx3d.TargetHDR {
		if step.SrcMSAA {
			msaaTex = g.colorMSAA
		} else {
			srcTex = g.colorResolved
		}
	} else {
		srcTex = g.postTex[step.Src]
	}
	if step.NeedClampSamp {
		samp = g.sampClamp
	}
	return g.runFSPass(g.fns[step.Shader], srcTex, msaaTex, dstTex, 0, step.DstW, step.DstH, pixelFormatBGRA8Unorm, &step.Extra, samp, 2)
}
