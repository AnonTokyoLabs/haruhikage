//go:build windows

package d3d11

import (
	"bytes"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gfx3d"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

type depthStencilOpDesc struct{ FailOp, DepthFailOp, PassOp, Func uint32 }

type depthStencilDesc struct {
	DepthEnable      int32
	DepthWriteMask   uint32
	DepthFunc        uint32
	StencilEnable    int32
	StencilReadMask  uint8
	StencilWriteMask uint8
	_                [2]byte
	FrontFace        depthStencilOpDesc
	BackFace         depthStencilOpDesc
}

type dsvDesc struct {
	Format, ViewDimension, Flags, MipSlice uint32
	_                                      [2]uint32
}

type srvDesc struct {
	Format, ViewDimension, MostDetailedMip, MipLevels uint32
	_                                                 [2]uint32
}

type rtvDesc struct {
	Format, ViewDimension, MipSlice uint32
	_                               [2]uint32
}

const (
	dsvDimTex2D, dsvDimTex2DMS                                    = 3, 5
	srvDimTex2D, srvDimTex2DMS                                    = 4, 6
	rtvDimTex2D, rtvDimTex2DMS                                    = 4, 6
	clearDepthFlag                                                = 1
	depthFuncLessEqual                                            = 4
	depthFuncAlways                                               = 8
	cullNone, cullFront, cullBack                                 = 1, 2, 3
	filterPoint, filterLinear, filterAnisotropic, filterCmpLinear = 0x00, 0x15, 0x55, 0x94
	addrWrap, addrMirror, addrClamp, addrBorder                   = 1, 2, 3, 4
)

var (
	dxbcCache3D = gpu.NewBytecodeCache("ShaderCache3D", ".dxbc", 512, 0, validDXBC)
	builtin3D   struct {
		once sync.Once
		code [gfx3d.NumBuiltinShaders][]byte
		err  error
	}
)

func compileCached3D(src, entry, target string) ([]byte, error) {
	key := target + " " + entry + " O3 IEEE\n" + src
	return dxbcCache3D.GetOrCompile(key, func() ([]byte, error) {
		return compile(src, entry, target)
	})
}

func builtinCode3D() ([gfx3d.NumBuiltinShaders][]byte, error) {
	builtin3D.once.Do(func() {
		src := gfx3d.Source()
		for i, sp := range gfx3d.BuiltinShaders {
			target := "ps_4_0"
			if sp.Vertex {
				target = "vs_4_0"
			} else if gfx3d.ShaderID(i) == gfx3d.ShaderTonemapMSAAPS {
				target = "ps_4_1"
			}
			bc, err := compileCached3D(src, sp.Entry, target)
			if err != nil {
				builtin3D.err = err
				return
			}
			builtin3D.code[i] = bc
		}
	})
	return builtin3D.code, builtin3D.err
}

type d3dMesh3D struct {
	vb, ib, tanVB uintptr
	vbCap, tanCap uint32
	indexCount    uint32
	hasTangent    bool
}

func (m *d3dMesh3D) free() { free(&m.tanVB); free(&m.ib); free(&m.vb) }

type d3dShader3D struct {
	vsMain, vsShadow                 uintptr
	psMain, psShadowPCF, psShadowVSM uintptr
}

func (s *d3dShader3D) free() {
	for _, p := range [5]*uintptr{&s.psShadowVSM, &s.psShadowPCF, &s.psMain, &s.vsShadow, &s.vsMain} {
		free(p)
	}
}

type d3dIBL3D struct{ irradiance, prefilter texture }

func (b *d3dIBL3D) free() { freeTexture(&b.prefilter); freeTexture(&b.irradiance) }

type passState3D struct {
	blend, rs, dss, vs, ps uintptr
	mesh                   *d3dMesh3D
	hasCBMat               bool
	lastCBMat              gfx3d.CBMaterial
	hasSRVs                bool
	srvs                   [7]uintptr
	samp0                  uintptr
	userCBsVS, userCBsPS   bool
	hasUserUni             bool
	lastUserUni            []byte
	hasUserTex             bool
	lastUserSRVs           [7]uintptr
	lastUserSamps          [7]uintptr
	lastUserMeta           [7][4]float32
}

// gfx3dState implements gfx3d.Driver on a single D3D11 Renderer's device.
type gfx3dState struct {
	r   *Renderer
	eng *gfx3d.Engine
	dst *canvasTexture // current Draw destination canvas

	layout  uintptr
	shaders [gfx3d.NumBuiltinShaders]uintptr

	cbFrame, cbLights, cbMaterial, cbExtra, cbUserTexMeta uintptr
	cbUser                                                uintptr
	cbUserCap                                             uint32

	dsOpaque, dsTransparent, dsNoDepth, dsClearDepth uintptr
	rs                                               [2][3]uintptr // [wireframe][side: 0=Front,1=Back,2=Double]
	rsShadow                                         uintptr
	blends                                           [4]uintptr // indexed by gfx3d.BlendMode

	matSamps                          [9][2]uintptr
	sampShadowCmp, sampClamp, sampIBL uintptr
	dummyTangentVB                    uintptr
	whiteTex, flatNormalTex, brdf     texture

	instBuf uintptr
	instCap uint32 // byte capacity

	rtW, rtH, rtMSAA         int
	colorMSAA, colorResolved texture
	depthTex, depthDSV       uintptr
	ssResolve, ssTmp, ssRCAS texture

	shadowDepthTex, shadowDepthDSV, shadowDepthSRV uintptr
	vsm                                            [2]texture
	vsmDepthTex, vsmDepthDSV                       uintptr

	pst passState3D
}

func (r *Renderer) ensure3D() (*gfx3dState, error) {
	if r.gfx3d != nil {
		return r.gfx3d, nil
	}
	g := &gfx3dState{r: r}
	g.eng = gfx3d.NewEngine(g)
	if err := g.init(); err != nil {
		g.release()
		return nil, err
	}
	r.gfx3d = g
	return g, nil
}

func (r *Renderer) drawCanvas3D(c *scene.Image, dst *canvasTexture) error {
	g, err := r.ensure3D()
	if err != nil {
		return err
	}
	g.dst = dst
	err = g.eng.Draw(c.W, c.H, c.Scene3D, r.frame)
	g.dst = nil
	return err
}

func (r *Renderer) release3D() {
	if r.gfx3d != nil {
		r.gfx3d.release()
		r.gfx3d = nil
	}
}

func (r *Renderer) sweep3D() {
	if r.gfx3d != nil {
		r.gfx3d.eng.Sweep(r.frame, r.imageKeep())
	}
}

func (g *gfx3dState) createShader(bc []byte, vertex bool, name string) (uintptr, error) {
	if len(bc) == 0 {
		return 0, fmt.Errorf("d3d11 gfx3d: empty bytecode for %s", name)
	}
	vtbl := devCreatePixelShader
	if vertex {
		vtbl = devCreateVertexShader
	}
	var out uintptr
	if hr := call(g.r.device, vtbl, uintptr(unsafe.Pointer(&bc[0])), uintptr(len(bc)), 0, uintptr(unsafe.Pointer(&out))); failed(hr) {
		return 0, fmt.Errorf("d3d11 gfx3d: create %s: %#x", name, uint32(hr))
	}
	return out, nil
}

func (g *gfx3dState) createImmutableBuf(data unsafe.Pointer, byteWidth, bindFlags uint32) (uintptr, error) {
	bd := bufferDesc{ByteWidth: byteWidth, Usage: usageImmutable, BindFlags: bindFlags}
	sd := subresourceData{SysMem: uintptr(data)}
	var out uintptr
	if hr := call(g.r.device, devCreateBuffer, uintptr(unsafe.Pointer(&bd)), uintptr(unsafe.Pointer(&sd)), uintptr(unsafe.Pointer(&out))); failed(hr) {
		return 0, fmt.Errorf("d3d11 gfx3d: create immutable buffer (%dB): %#x", byteWidth, uint32(hr))
	}
	g.eng.NoteBuf()
	return out, nil
}

func (g *gfx3dState) ensureDynamicBuf(buf *uintptr, capBytes *uint32, needBytes, minCap, bindFlags uint32) (bool, error) {
	if *buf != 0 && *capBytes >= needBytes {
		return false, nil
	}
	free(buf)
	newCap := max(needBytes, max(*capBytes*3/2, minCap))
	bd := bufferDesc{ByteWidth: newCap, Usage: usageDynamic, BindFlags: bindFlags, CPUAccessFlags: cpuAccessWrite}
	if hr := call(g.r.device, devCreateBuffer, uintptr(unsafe.Pointer(&bd)), 0, uintptr(unsafe.Pointer(buf))); failed(hr) {
		*capBytes = 0
		return false, fmt.Errorf("d3d11 gfx3d: create dynamic buffer (%dB): %#x", newCap, uint32(hr))
	}
	*capBytes = newCap
	g.eng.NoteBuf()
	return true, nil
}

func (g *gfx3dState) mapWrite(buf uintptr, write func(p unsafe.Pointer)) error {
	var mp mapped
	if hr := ctxCall(g.r.ctx, ctxMap, buf, 0, mapWriteDiscard, 0, uintptr(unsafe.Pointer(&mp))); failed(hr) {
		return fmt.Errorf("d3d11 gfx3d: map buffer: %#x", uint32(hr))
	}
	write(ptr(mp.Data))
	ctxCall(g.r.ctx, ctxUnmap, buf, 0)
	return nil
}

func (g *gfx3dState) init() error {
	r := g.r
	code, err := builtinCode3D()
	if err != nil {
		return err
	}
	for i, sp := range gfx3d.BuiltinShaders {
		if g.shaders[i], err = g.createShader(code[i], sp.Vertex, sp.Entry); err != nil {
			return err
		}
	}

	specs := [...]struct {
		name                             string
		index, fmt, slot, off, cls, step uint32
	}{
		{"POSITION", 0, formatR32G32B32Float, 0, 0, 0, 0},
		{"NORMAL", 0, formatR32G32B32Float, 0, 12, 0, 0},
		{"TEXCOORD", 0, formatR32G32Float, 0, 24, 0, 0},
		{"WORLD", 0, formatR32G32B32A32Float, 1, 0, 1, 1},
		{"WORLD", 1, formatR32G32B32A32Float, 1, 16, 1, 1},
		{"WORLD", 2, formatR32G32B32A32Float, 1, 32, 1, 1},
		{"WORLD", 3, formatR32G32B32A32Float, 1, 48, 1, 1},
		{"INSTCOLOR", 0, formatR32G32B32A32Float, 1, 64, 1, 1},
		{"INSTEMISSIVE", 0, formatR32G32B32A32Float, 1, 80, 1, 1},
		{"TANGENT", 0, formatR32G32B32A32Float, 2, 0, 0, 0},
	}
	var elems [len(specs)]inputElement
	var cstrs [len(specs)][]byte
	for i, sp := range specs {
		cstrs[i] = append([]byte(sp.name), 0)
		elems[i] = inputElement{&cstrs[i][0], sp.index, sp.fmt, sp.slot, sp.off, sp.cls, sp.step}
	}
	vsBC := code[gfx3d.ShaderVS]
	if hr := call(r.device, devCreateInputLayout, uintptr(unsafe.Pointer(&elems[0])), uintptr(len(elems)),
		uintptr(unsafe.Pointer(&vsBC[0])), uintptr(len(vsBC)), uintptr(unsafe.Pointer(&g.layout))); failed(hr) {
		return fmt.Errorf("d3d11 gfx3d: create input layout: %#x", uint32(hr))
	}

	for _, cb := range [...]struct {
		size uintptr
		out  *uintptr
	}{
		{unsafe.Sizeof(gfx3d.CBFrame{}), &g.cbFrame},
		{unsafe.Sizeof(gfx3d.CBLights{}), &g.cbLights},
		{unsafe.Sizeof(gfx3d.CBMaterial{}), &g.cbMaterial},
		{unsafe.Sizeof(gfx3d.CBExtra{}), &g.cbExtra},
		{7 * 16, &g.cbUserTexMeta},
	} {
		bd := bufferDesc{ByteWidth: uint32(cb.size), Usage: usageDefault, BindFlags: bindConstantBuffer}
		if hr := call(r.device, devCreateBuffer, uintptr(unsafe.Pointer(&bd)), 0, uintptr(unsafe.Pointer(cb.out))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: create cbuffer: %#x", uint32(hr))
		}
	}

	defaultOp := depthStencilOpDesc{1, 1, 1, depthFuncAlways}
	for _, ds := range [...]struct {
		enable int32
		write  uint32
		fn     uint32
		out    *uintptr
	}{
		{1, 1, depthFuncLessEqual, &g.dsOpaque},
		{1, 0, depthFuncLessEqual, &g.dsTransparent},
		{0, 0, depthFuncAlways, &g.dsNoDepth},
		{1, 1, depthFuncAlways, &g.dsClearDepth},
	} {
		desc := depthStencilDesc{ds.enable, ds.write, ds.fn, 0, 0xff, 0xff, [2]byte{}, defaultOp, defaultOp}
		if hr := call(r.device, devCreateDepthStencilState, uintptr(unsafe.Pointer(&desc)), uintptr(unsafe.Pointer(ds.out))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: create depth stencil state: %#x", uint32(hr))
		}
	}

	culls := [3]uint32{cullBack, cullFront, cullNone}
	fills := [2]uint32{3, 2} // 3=SOLID, 2=WIREFRAME
	for wf := range 2 {
		for s := range 3 {
			desc := rasterizerDesc{FillMode: fills[wf], CullMode: culls[s], FrontCCW: 1, DepthClip: 1, Scissor: 1, Multisample: 1}
			if hr := call(r.device, devCreateRasterizerState, uintptr(unsafe.Pointer(&desc)), uintptr(unsafe.Pointer(&g.rs[wf][s]))); failed(hr) {
				return fmt.Errorf("d3d11 gfx3d: create rasterizer state: %#x", uint32(hr))
			}
		}
	}
	rsShad := rasterizerDesc{FillMode: 3, CullMode: cullNone, FrontCCW: 1, DepthBias: 4, SlopeScaledDepthBias: 1.5, DepthClip: 1, Scissor: 1}
	if hr := call(r.device, devCreateRasterizerState, uintptr(unsafe.Pointer(&rsShad)), uintptr(unsafe.Pointer(&g.rsShadow))); failed(hr) {
		return fmt.Errorf("d3d11 gfx3d: create shadow rasterizer: %#x", uint32(hr))
	}

	rtBlends := [4]rtBlend{
		gfx3d.BlendOpaque:   {BlendEnable: 0, WriteMask: 0xf},
		gfx3d.BlendAlpha:    {BlendEnable: 1, SrcBlend: 5, DestBlend: 6, BlendOp: 1, SrcBlendAlpha: 2, DestBlendAlpha: 6, BlendOpAlpha: 1, WriteMask: 0xf},
		gfx3d.BlendAdditive: {BlendEnable: 1, SrcBlend: 5, DestBlend: 2, BlendOp: 1, SrcBlendAlpha: 2, DestBlendAlpha: 2, BlendOpAlpha: 1, WriteMask: 0xf},
		gfx3d.BlendMultiply: {BlendEnable: 1, SrcBlend: 9, DestBlend: 6, BlendOp: 1, SrcBlendAlpha: 2, DestBlendAlpha: 6, BlendOpAlpha: 1, WriteMask: 0xf},
	}
	for i, rtb := range rtBlends {
		var bd blendDesc
		bd.RenderTarget[0] = rtb
		if hr := call(r.device, devCreateBlendState, uintptr(unsafe.Pointer(&bd)), uintptr(unsafe.Pointer(&g.blends[i]))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: create blend state %d: %#x", i, uint32(hr))
		}
	}

	makeSamp := func(sd samplerDesc, out *uintptr) error {
		if hr := call(r.device, devCreateSamplerState, uintptr(unsafe.Pointer(&sd)), uintptr(unsafe.Pointer(out))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: create sampler: %#x", uint32(hr))
		}
		return nil
	}
	addrs := [3]uint32{addrClamp, addrWrap, addrMirror}
	for ws := range 3 {
		for wt := range 3 {
			for near := range 2 {
				sd := samplerDesc{Filter: filterAnisotropic, AddressU: addrs[ws], AddressV: addrs[wt], AddressW: addrClamp, MaxAnisotropy: 8, ComparisonFunc: 1, MaxLOD: math.MaxFloat32}
				if near == 1 {
					sd.Filter, sd.MaxAnisotropy = filterPoint, 1
				}
				if err := makeSamp(sd, &g.matSamps[ws*3+wt][near]); err != nil {
					return err
				}
			}
		}
	}
	if err := makeSamp(samplerDesc{Filter: filterCmpLinear, AddressU: addrBorder, AddressV: addrBorder, AddressW: addrBorder, MaxAnisotropy: 1, ComparisonFunc: depthFuncLessEqual, BorderColor: [4]float32{1, 1, 1, 1}, MaxLOD: math.MaxFloat32}, &g.sampShadowCmp); err != nil {
		return err
	}
	if err := makeSamp(samplerDesc{Filter: filterLinear, AddressU: addrClamp, AddressV: addrClamp, AddressW: addrClamp, MaxAnisotropy: 1, ComparisonFunc: 1, MaxLOD: math.MaxFloat32}, &g.sampClamp); err != nil {
		return err
	}
	if err := makeSamp(samplerDesc{Filter: filterLinear, AddressU: addrWrap, AddressV: addrClamp, AddressW: addrClamp, MaxAnisotropy: 1, ComparisonFunc: 1, MaxLOD: math.MaxFloat32}, &g.sampIBL); err != nil {
		return err
	}

	dummyTan := [4]float32{1, 0, 0, 1}
	tbd := bufferDesc{ByteWidth: 16, Usage: usageImmutable, BindFlags: bindVertexBuffer}
	tsd := subresourceData{SysMem: uintptr(unsafe.Pointer(&dummyTan[0]))}
	if hr := call(r.device, devCreateBuffer, uintptr(unsafe.Pointer(&tbd)), uintptr(unsafe.Pointer(&tsd)), uintptr(unsafe.Pointer(&g.dummyTangentVB))); failed(hr) {
		return fmt.Errorf("d3d11 gfx3d: create dummy tangent vb: %#x", uint32(hr))
	}
	if err := r.newTexture(&g.whiteTex, 1, 1, formatR8G8B8A8Unorm, []byte{255, 255, 255, 255}, 4); err != nil {
		return err
	}
	return r.newTexture(&g.flatNormalTex, 1, 1, formatR8G8B8A8Unorm, []byte{128, 128, 255, 255}, 4)
}

func (g *gfx3dState) freeMainRTs() {
	for _, t := range [...]*texture{&g.colorMSAA, &g.colorResolved} {
		freeTexture(t)
	}
	free(&g.depthDSV)
	free(&g.depthTex)
	g.rtW, g.rtH, g.rtMSAA = 0, 0, 0
}

func (g *gfx3dState) freeRTs() {
	g.freeMainRTs()
	for _, t := range [...]*texture{&g.ssResolve, &g.ssTmp, &g.ssRCAS} {
		freeTexture(t)
	}
}

func (g *gfx3dState) freeShadowRTs() {
	free(&g.shadowDepthSRV)
	free(&g.shadowDepthDSV)
	free(&g.shadowDepthTex)
	freeTexture(&g.vsm[0])
	freeTexture(&g.vsm[1])
	free(&g.vsmDepthDSV)
	free(&g.vsmDepthTex)
}

func (g *gfx3dState) release() {
	if g == nil {
		return
	}
	g.eng.Release()
	g.freeRTs()
	g.freeShadowRTs()
	freeTexture(&g.brdf)
	freeTexture(&g.whiteTex)
	freeTexture(&g.flatNormalTex)
	for ws := range g.matSamps {
		free(&g.matSamps[ws][0])
		free(&g.matSamps[ws][1])
	}
	for i := range g.rs {
		for j := range g.rs[i] {
			free(&g.rs[i][j])
		}
	}
	for i := range g.blends {
		free(&g.blends[i])
	}
	for i := range g.shaders {
		free(&g.shaders[i])
	}
	for _, p := range [...]*uintptr{
		&g.instBuf, &g.dummyTangentVB, &g.sampIBL, &g.sampClamp, &g.sampShadowCmp,
		&g.rsShadow, &g.dsClearDepth, &g.dsNoDepth, &g.dsTransparent, &g.dsOpaque,
		&g.cbUserTexMeta, &g.cbUser, &g.cbExtra, &g.cbMaterial, &g.cbLights, &g.cbFrame, &g.layout,
	} {
		free(p)
	}
	g.cbUserCap, g.instCap = 0, 0
}

// ---------- gfx3d.Driver Implementation ----------

func (g *gfx3dState) SupportsMSAA(samples int) bool {
	var qColor, qDepth uint32
	hr1 := call(g.r.device, devCheckMultisampleQualityLvls, formatR16G16B16A16Float, uintptr(samples), uintptr(unsafe.Pointer(&qColor)))
	hr2 := call(g.r.device, devCheckMultisampleQualityLvls, formatD24UnormS8Uint, uintptr(samples), uintptr(unsafe.Pointer(&qDepth)))
	return !failed(hr1) && !failed(hr2) && qColor > 0 && qDepth > 0
}

func (g *gfx3dState) PreuploadTextures(*scene.Scene3D) error { return nil }

func (g *gfx3dState) EnsureMainRT(w, h, msaa int) error {
	r := g.r
	g.freeMainRTs()
	if msaa > 1 {
		msDesc := texture2DDesc{Width: uint32(w), Height: uint32(h), MipLevels: 1, ArraySize: 1, Format: formatR16G16B16A16Float, SampleCount: uint32(msaa), Usage: usageDefault, BindFlags: bindRenderTarget | bindShaderResource}
		if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&msDesc)), 0, uintptr(unsafe.Pointer(&g.colorMSAA.tex))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: msaa color rt: %#x", uint32(hr))
		}
		g.eng.NoteTex()
		rd := rtvDesc{Format: formatR16G16B16A16Float, ViewDimension: rtvDimTex2DMS}
		if hr := call(r.device, devCreateRenderTargetView, g.colorMSAA.tex, uintptr(unsafe.Pointer(&rd)), uintptr(unsafe.Pointer(&g.colorMSAA.rtv))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: msaa rtv: %#x", uint32(hr))
		}
		sd := srvDesc{Format: formatR16G16B16A16Float, ViewDimension: srvDimTex2DMS}
		if hr := call(r.device, devCreateShaderResourceView, g.colorMSAA.tex, uintptr(unsafe.Pointer(&sd)), uintptr(unsafe.Pointer(&g.colorMSAA.srv))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: msaa srv: %#x", uint32(hr))
		}
		g.colorMSAA.w, g.colorMSAA.h = w, h
	} else {
		if err := r.newTargetFormat(&g.colorResolved, w, h, formatR16G16B16A16Float, true); err != nil {
			return err
		}
		g.eng.NoteTex()
	}

	dDesc := texture2DDesc{Width: uint32(w), Height: uint32(h), MipLevels: 1, ArraySize: 1, Format: formatD24UnormS8Uint, SampleCount: uint32(msaa), Usage: usageDefault, BindFlags: bindDepthStencil}
	if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&dDesc)), 0, uintptr(unsafe.Pointer(&g.depthTex))); failed(hr) {
		return fmt.Errorf("d3d11 gfx3d: depth tex: %#x", uint32(hr))
	}
	g.eng.NoteTex()
	dv := dsvDesc{Format: formatD24UnormS8Uint, ViewDimension: dsvDimTex2D}
	if msaa > 1 {
		dv.ViewDimension = dsvDimTex2DMS
	}
	if hr := call(r.device, devCreateDepthStencilView, g.depthTex, uintptr(unsafe.Pointer(&dv)), uintptr(unsafe.Pointer(&g.depthDSV))); failed(hr) {
		return fmt.Errorf("d3d11 gfx3d: depth dsv: %#x", uint32(hr))
	}
	g.rtW, g.rtH, g.rtMSAA = w, h, msaa
	return nil
}

func (g *gfx3dState) postTarget(kind gfx3d.TargetKind) *texture {
	switch kind {
	case gfx3d.TargetSSResolve:
		return &g.ssResolve
	case gfx3d.TargetSSTmp:
		return &g.ssTmp
	case gfx3d.TargetSSRCAS:
		return &g.ssRCAS
	}
	return nil
}

func (g *gfx3dState) EnsurePostRT(kind gfx3d.TargetKind, w, h int) error {
	t := g.postTarget(kind)
	if err := g.r.newTargetFormat(t, w, h, formatB8G8R8A8Unorm, true); err != nil {
		return err
	}
	g.eng.NoteTex()
	return nil
}

func (g *gfx3dState) EnsureShadowRT(size int, kind scene3d.ShadowType) error {
	r := g.r
	g.freeShadowRTs()
	switch kind {
	case scene3d.ShadowPCF:
		desc := texture2DDesc{Width: uint32(size), Height: uint32(size), MipLevels: 1, ArraySize: 1, Format: formatR32Typeless, SampleCount: 1, Usage: usageDefault, BindFlags: bindDepthStencil | bindShaderResource}
		if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&desc)), 0, uintptr(unsafe.Pointer(&g.shadowDepthTex))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: pcf shadow tex: %#x", uint32(hr))
		}
		g.eng.NoteTex()
		dv := dsvDesc{Format: formatD32Float, ViewDimension: dsvDimTex2D}
		if hr := call(r.device, devCreateDepthStencilView, g.shadowDepthTex, uintptr(unsafe.Pointer(&dv)), uintptr(unsafe.Pointer(&g.shadowDepthDSV))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: pcf shadow dsv: %#x", uint32(hr))
		}
		sv := srvDesc{Format: formatR32Float, ViewDimension: srvDimTex2D, MipLevels: 1}
		if hr := call(r.device, devCreateShaderResourceView, g.shadowDepthTex, uintptr(unsafe.Pointer(&sv)), uintptr(unsafe.Pointer(&g.shadowDepthSRV))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: pcf shadow srv: %#x", uint32(hr))
		}
	case scene3d.ShadowVSM:
		for i := range g.vsm {
			if err := r.newTargetFormat(&g.vsm[i], size, size, formatR32G32Float, true); err != nil {
				return err
			}
			g.eng.NoteTex()
		}
		dDesc := texture2DDesc{Width: uint32(size), Height: uint32(size), MipLevels: 1, ArraySize: 1, Format: formatD24UnormS8Uint, SampleCount: 1, Usage: usageDefault, BindFlags: bindDepthStencil}
		if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&dDesc)), 0, uintptr(unsafe.Pointer(&g.vsmDepthTex))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: vsm depth tex: %#x", uint32(hr))
		}
		g.eng.NoteTex()
		dv := dsvDesc{Format: formatD24UnormS8Uint, ViewDimension: dsvDimTex2D}
		if hr := call(r.device, devCreateDepthStencilView, g.vsmDepthTex, uintptr(unsafe.Pointer(&dv)), uintptr(unsafe.Pointer(&g.vsmDepthDSV))); failed(hr) {
			return fmt.Errorf("d3d11 gfx3d: vsm depth dsv: %#x", uint32(hr))
		}
	}
	return nil
}

func (g *gfx3dState) UploadStaticMesh(mesh *scene3d.Mesh) (any, error) {
	gm := &d3dMesh3D{indexCount: uint32(len(mesh.Indices))}
	var err error
	if gm.vb, err = g.createImmutableBuf(unsafe.Pointer(&mesh.Vertices[0]), uint32(len(mesh.Vertices))*uint32(unsafe.Sizeof(scene3d.Vertex{})), bindVertexBuffer); err != nil {
		return nil, err
	}
	if gm.ib, err = g.createImmutableBuf(unsafe.Pointer(&mesh.Indices[0]), uint32(len(mesh.Indices)*4), bindIndexBuffer); err != nil {
		gm.free()
		return nil, err
	}
	if len(mesh.Tangents) == len(mesh.Vertices) && len(mesh.Tangents) > 0 {
		if gm.tanVB, err = g.createImmutableBuf(unsafe.Pointer(&mesh.Tangents[0]), uint32(len(mesh.Tangents)*16), bindVertexBuffer); err != nil {
			gm.free()
			return nil, err
		}
		gm.hasTangent = true
	}
	return gm, nil
}

func (g *gfx3dState) UploadDynamicMesh(prev any, mesh *scene3d.Mesh, sameMeshID bool) (any, error) {
	gm, _ := prev.(*d3dMesh3D)
	if gm != nil && sameMeshID && gm.vb != 0 && gm.ib != 0 {
		return gm, nil
	}
	if gm == nil {
		gm = &d3dMesh3D{}
	}
	vBytes := uint32(len(mesh.Vertices)) * uint32(unsafe.Sizeof(scene3d.Vertex{}))
	if _, err := g.ensureDynamicBuf(&gm.vb, &gm.vbCap, vBytes, vBytes, bindVertexBuffer); err != nil {
		return gm, err
	}
	if err := g.mapWrite(gm.vb, func(p unsafe.Pointer) {
		copy(unsafe.Slice((*scene3d.Vertex)(p), len(mesh.Vertices)), mesh.Vertices)
	}); err != nil {
		return gm, err
	}
	nIdx := uint32(len(mesh.Indices))
	if gm.ib == 0 || gm.indexCount != nIdx {
		free(&gm.ib)
		var err error
		if gm.ib, err = g.createImmutableBuf(unsafe.Pointer(&mesh.Indices[0]), nIdx*4, bindIndexBuffer); err != nil {
			return gm, err
		}
		gm.indexCount = nIdx
	}
	if len(mesh.Tangents) == len(mesh.Vertices) && len(mesh.Tangents) > 0 {
		tBytes := uint32(len(mesh.Tangents) * 16)
		if _, err := g.ensureDynamicBuf(&gm.tanVB, &gm.tanCap, tBytes, tBytes, bindVertexBuffer); err != nil {
			return gm, err
		}
		if err := g.mapWrite(gm.tanVB, func(p unsafe.Pointer) {
			copy(unsafe.Slice((*[4]float32)(p), len(mesh.Tangents)), mesh.Tangents)
		}); err != nil {
			return gm, err
		}
		gm.hasTangent = true
	} else {
		gm.hasTangent = false
	}
	return gm, nil
}

func (g *gfx3dState) FreeMesh(h any, _ bool) {
	if gm, _ := h.(*d3dMesh3D); gm != nil {
		gm.free()
	}
}

func (g *gfx3dState) CreateCustomShader(sh *scene3d.Shader) (any, error) {
	gs := &d3dShader3D{}
	compileAndCreate := func(src, entry, target string, vertex bool, dst *uintptr) error {
		bc, err := compileCached3D(src, entry, target)
		if err != nil {
			return err
		}
		*dst, err = g.createShader(bc, vertex, entry)
		return err
	}
	if sh.HasDisplace {
		vsSrc := gfx3d.BuildCustomVSSource(sh)
		if err := compileAndCreate(vsSrc, "vs3d_custom", "vs_4_0", true, &gs.vsMain); err != nil {
			gs.free()
			return nil, err
		}
		if err := compileAndCreate(vsSrc, "vs3d_custom_shadow", "vs_4_0", true, &gs.vsShadow); err != nil {
			gs.free()
			return nil, err
		}
	}
	if sh.HasSurface {
		if err := compileAndCreate(gfx3d.BuildCustomPSSource(sh, false), "ps3d_custom", "ps_4_0", false, &gs.psMain); err != nil {
			gs.free()
			return nil, err
		}
	}
	return gs, nil
}

func (g *gfx3dState) EnsureCustomShadowPS(h any, sh *scene3d.Shader, isVSM bool) error {
	gs, _ := h.(*d3dShader3D)
	if gs == nil || !sh.HasSurface {
		return nil
	}
	entry, dst := "ps3d_custom_shadow_pcf", &gs.psShadowPCF
	if isVSM {
		entry, dst = "ps3d_custom_shadow_vsm", &gs.psShadowVSM
	}
	if *dst != 0 {
		return nil
	}
	bc, err := compileCached3D(gfx3d.BuildCustomPSSource(sh, true), entry, "ps_4_0")
	if err != nil {
		return err
	}
	*dst, err = g.createShader(bc, false, entry)
	return err
}

func (g *gfx3dState) FreeCustomShader(h any) {
	if gs, _ := h.(*d3dShader3D); gs != nil {
		gs.free()
	}
}

func (g *gfx3dState) setViewport3D(w, h int) {
	vp := viewport{W: float32(w), H: float32(h), MaxDepth: 1}
	sc := gpu.Scissor{Right: int32(w), Bottom: int32(h)}
	ctxCall(g.r.ctx, ctxRSSetViewports, 1, uintptr(unsafe.Pointer(&vp)))
	ctxCall(g.r.ctx, ctxRSSetScissorRects, 1, uintptr(unsafe.Pointer(&sc)))
}

func (g *gfx3dState) runFSPass3D(ps, dstRTV, srv0, srv12, samp uintptr, sampSlot uintptr, w, h int, extra *gfx3d.CBExtra) {
	ctx := g.r.ctx
	var noRT uintptr
	var zeroSRVs [13]uintptr
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&noRT)), 0)
	ctxCall(ctx, ctxPSSetShaderResources, 0, 13, uintptr(unsafe.Pointer(&zeroSRVs[0])))
	if extra != nil {
		ctxCall(ctx, ctxUpdateSubresource, g.cbExtra, 0, 0, uintptr(unsafe.Pointer(extra)), 0, 0)
		ctxCall(ctx, ctxPSSetConstantBuffers, 3, 1, uintptr(unsafe.Pointer(&g.cbExtra)))
	}
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&dstRTV)), 0)
	ctxCall(ctx, ctxOMSetDepthStencilState, g.dsNoDepth, 0)
	ctxCall(ctx, ctxOMSetBlendState, g.blends[gfx3d.BlendOpaque], 0, 0xffffffff)
	ctxCall(ctx, ctxRSSetState, g.rs[0][2])
	g.setViewport3D(w, h)
	ctxCall(ctx, ctxIASetInputLayout, 0)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxVSSetShader, g.shaders[gfx3d.ShaderFSVS], 0, 0)
	ctxCall(ctx, ctxPSSetShader, ps, 0, 0)
	if srv0 != 0 {
		ctxCall(ctx, ctxPSSetShaderResources, 0, 1, uintptr(unsafe.Pointer(&srv0)))
	}
	if srv12 != 0 {
		ctxCall(ctx, ctxPSSetShaderResources, 12, 1, uintptr(unsafe.Pointer(&srv12)))
	}
	if samp != 0 {
		ctxCall(ctx, ctxPSSetSamplers, sampSlot, 1, uintptr(unsafe.Pointer(&samp)))
	}
	ctxCall(ctx, ctxDrawInstanced, 4, 1, 0, 0)
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&noRT)), 0)
	ctxCall(ctx, ctxPSSetShaderResources, 0, 13, uintptr(unsafe.Pointer(&zeroSRVs[0])))
}

func (g *gfx3dState) BuildIBL(env *scene3d.EnvMap, needBRDF bool) (any, error) {
	r := g.r
	if needBRDF && g.brdf.srv == 0 {
		if err := r.newTargetFormat(&g.brdf, gfx3d.IBLBRDFSize, gfx3d.IBLBRDFSize, formatR16G16Float, true); err != nil {
			return nil, err
		}
		g.eng.NoteTex()
		g.runFSPass3D(g.shaders[gfx3d.ShaderBRDFLUTPS], g.brdf.rtv, 0, 0, 0, 0, gfx3d.IBLBRDFSize, gfx3d.IBLBRDFSize, nil)
		free(&g.brdf.rtv)
	}

	var srcTex, srcSRV uintptr
	srcDesc := texture2DDesc{Width: uint32(env.W), Height: uint32(env.H), MipLevels: 1, ArraySize: 1, Format: formatR32G32B32A32Float, SampleCount: 1, Usage: usageImmutable, BindFlags: bindShaderResource}
	initData := subresourceData{SysMem: uintptr(unsafe.Pointer(&env.RGBA32F[0])), SysMemPitch: uint32(env.W * 16)}
	if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&srcDesc)), uintptr(unsafe.Pointer(&initData)), uintptr(unsafe.Pointer(&srcTex))); failed(hr) {
		return nil, fmt.Errorf("d3d11 gfx3d: hdr src tex: %#x", uint32(hr))
	}
	defer free(&srcTex)
	if hr := call(r.device, devCreateShaderResourceView, srcTex, 0, uintptr(unsafe.Pointer(&srcSRV))); failed(hr) {
		return nil, fmt.Errorf("d3d11 gfx3d: hdr src srv: %#x", uint32(hr))
	}
	defer free(&srcSRV)

	ibl := &d3dIBL3D{}
	if err := r.newTargetFormat(&ibl.irradiance, gfx3d.IBLIrradianceW, gfx3d.IBLIrradianceH, formatR16G16B16A16Float, true); err != nil {
		return nil, err
	}
	g.eng.NoteTex()

	pfDesc := texture2DDesc{Width: gfx3d.IBLPrefilterW, Height: gfx3d.IBLPrefilterH, MipLevels: gfx3d.IBLPrefilterMips, ArraySize: 1, Format: formatR16G16B16A16Float, SampleCount: 1, Usage: usageDefault, BindFlags: bindRenderTarget | bindShaderResource}
	if hr := call(r.device, devCreateTexture2D, uintptr(unsafe.Pointer(&pfDesc)), 0, uintptr(unsafe.Pointer(&ibl.prefilter.tex))); failed(hr) {
		ibl.free()
		return nil, fmt.Errorf("d3d11 gfx3d: prefilter tex: %#x", uint32(hr))
	}
	g.eng.NoteTex()
	pfSRV := srvDesc{Format: formatR16G16B16A16Float, ViewDimension: srvDimTex2D, MipLevels: gfx3d.IBLPrefilterMips}
	if hr := call(r.device, devCreateShaderResourceView, ibl.prefilter.tex, uintptr(unsafe.Pointer(&pfSRV)), uintptr(unsafe.Pointer(&ibl.prefilter.srv))); failed(hr) {
		ibl.free()
		return nil, fmt.Errorf("d3d11 gfx3d: prefilter srv: %#x", uint32(hr))
	}
	ibl.prefilter.w, ibl.prefilter.h = gfx3d.IBLPrefilterW, gfx3d.IBLPrefilterH

	g.runFSPass3D(g.shaders[gfx3d.ShaderIBLIrradiancePS], ibl.irradiance.rtv, srcSRV, 0, g.sampIBL, 3, gfx3d.IBLIrradianceW, gfx3d.IBLIrradianceH, nil)
	free(&ibl.irradiance.rtv)

	for mip := range gfx3d.IBLPrefilterMips {
		mw, mh := max(gfx3d.IBLPrefilterW>>mip, 1), max(gfx3d.IBLPrefilterH>>mip, 1)
		var mipRTV uintptr
		rd := rtvDesc{Format: formatR16G16B16A16Float, ViewDimension: rtvDimTex2D, MipSlice: uint32(mip)}
		if hr := call(r.device, devCreateRenderTargetView, ibl.prefilter.tex, uintptr(unsafe.Pointer(&rd)), uintptr(unsafe.Pointer(&mipRTV))); failed(hr) {
			ibl.free()
			return nil, fmt.Errorf("d3d11 gfx3d: prefilter mip %d rtv: %#x", mip, uint32(hr))
		}
		cb := gfx3d.CBExtra{Params: [4]float32{float32(mip) / float32(gfx3d.IBLPrefilterMips-1), 0, 0, 0}}
		g.runFSPass3D(g.shaders[gfx3d.ShaderIBLPrefilterPS], mipRTV, srcSRV, 0, g.sampIBL, 3, mw, mh, &cb)
		free(&mipRTV)
	}
	return ibl, nil
}

func (g *gfx3dState) FreeIBL(h any) {
	if ibl, _ := h.(*d3dIBL3D); ibl != nil {
		ibl.free()
	}
}

func (g *gfx3dState) UploadInstances(total int, write func(dst []scene3d.Instance)) error {
	if total == 0 {
		return nil
	}
	const instSize = uint32(unsafe.Sizeof(scene3d.Instance{}))
	if _, err := g.ensureDynamicBuf(&g.instBuf, &g.instCap, uint32(total)*instSize, 256*instSize, bindVertexBuffer); err != nil {
		return err
	}
	return g.mapWrite(g.instBuf, func(p unsafe.Pointer) {
		write(unsafe.Slice((*scene3d.Instance)(p), total))
	})
}

func (g *gfx3dState) BeginFrame(frame *gfx3d.CBFrame, lights *gfx3d.CBLights) error {
	ctx := g.r.ctx
	var zeroSRVs [13]uintptr
	var noRT uintptr
	ctxCall(ctx, ctxPSSetShaderResources, 0, 13, uintptr(unsafe.Pointer(&zeroSRVs[0])))
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&noRT)), 0)
	ctxCall(ctx, ctxUpdateSubresource, g.cbFrame, 0, 0, uintptr(unsafe.Pointer(frame)), 0, 0)
	ctxCall(ctx, ctxUpdateSubresource, g.cbLights, 0, 0, uintptr(unsafe.Pointer(lights)), 0, 0)
	return nil
}

func (g *gfx3dState) EndFrame() {
	ctx := g.r.ctx
	var noRT uintptr
	var zeroSRVs [13]uintptr
	var zeroSamps [10]uintptr
	var zeroCBs [5]uintptr
	var zeroVBs [3]uintptr
	var zeroU32 [3]uint32
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&noRT)), 0)
	ctxCall(ctx, ctxOMSetDepthStencilState, 0, 0)
	ctxCall(ctx, ctxPSSetShaderResources, 0, 13, uintptr(unsafe.Pointer(&zeroSRVs[0])))
	ctxCall(ctx, ctxVSSetShaderResources, 0, 7, uintptr(unsafe.Pointer(&zeroSRVs[0])))
	ctxCall(ctx, ctxPSSetSamplers, 0, 10, uintptr(unsafe.Pointer(&zeroSamps[0])))
	ctxCall(ctx, ctxVSSetSamplers, 0, 10, uintptr(unsafe.Pointer(&zeroSamps[0])))
	ctxCall(ctx, ctxVSSetConstantBuffers, 0, 5, uintptr(unsafe.Pointer(&zeroCBs[0])))
	ctxCall(ctx, ctxPSSetConstantBuffers, 0, 5, uintptr(unsafe.Pointer(&zeroCBs[0])))
	ctxCall(ctx, ctxIASetVertexBuffers, 0, 3, uintptr(unsafe.Pointer(&zeroVBs[0])), uintptr(unsafe.Pointer(&zeroU32[0])), uintptr(unsafe.Pointer(&zeroU32[0])))
	ctxCall(ctx, ctxIASetIndexBuffer, 0, formatR32Uint, 0)
	ctxCall(ctx, ctxIASetInputLayout, g.r.layout)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxRSSetState, g.r.raster)
	ctxCall(ctx, ctxOMSetBlendState, g.r.blend, 0, 0xffffffff)
}

func (g *gfx3dState) clearDepth1(dsv uintptr, w, h int) {
	if runtime.GOARCH == "amd64" {
		ctxCall(g.r.ctx, ctxClearDepthStencilView, dsv, clearDepthFlag, uintptr(math.Float32bits(1.0)), 0)
		return
	}
	ctx := g.r.ctx
	var noRT uintptr
	ctxCall(ctx, ctxOMSetRenderTargets, 0, uintptr(unsafe.Pointer(&noRT)), dsv)
	g.setViewport3D(w, h)
	ctxCall(ctx, ctxRSSetState, g.rs[0][2])
	ctxCall(ctx, ctxOMSetDepthStencilState, g.dsClearDepth, 0)
	ctxCall(ctx, ctxIASetInputLayout, 0)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxVSSetShader, g.shaders[gfx3d.ShaderFSVS], 0, 0)
	ctxCall(ctx, ctxPSSetShader, 0, 0, 0)
	ctxCall(ctx, ctxDrawInstanced, 4, 1, 0, 0)
}

func (g *gfx3dState) BeginPass(kind gfx3d.PassKind, w, h int, clearLinear [4]float32, shadowType scene3d.ShadowType, shadowActive bool, iblHandle any) error {
	ctx := g.r.ctx
	vsCBs := [3]uintptr{g.cbFrame, g.cbLights, g.cbMaterial}
	g.pst = passState3D{}

	if kind != gfx3d.PassForward {
		dsv := g.shadowDepthDSV
		if kind == gfx3d.PassShadowVSM {
			dsv = g.vsmDepthDSV
		}
		g.clearDepth1(dsv, w, h)
		g.setViewport3D(w, h)
		ctxCall(ctx, ctxRSSetState, g.rsShadow)
		ctxCall(ctx, ctxOMSetDepthStencilState, g.dsOpaque, 0)
		ctxCall(ctx, ctxOMSetBlendState, g.blends[gfx3d.BlendOpaque], 0, 0xffffffff)
		ctxCall(ctx, ctxIASetInputLayout, g.layout)
		ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleList)
		ctxCall(ctx, ctxVSSetConstantBuffers, 0, 3, uintptr(unsafe.Pointer(&vsCBs[0])))
		ctxCall(ctx, ctxPSSetConstantBuffers, 0, 3, uintptr(unsafe.Pointer(&vsCBs[0])))
		ctxCall(ctx, ctxVSSetShader, g.shaders[gfx3d.ShaderShadowVS], 0, 0)
		g.pst.vs = g.shaders[gfx3d.ShaderShadowVS]
		if kind == gfx3d.PassShadowVSM {
			ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&g.vsm[0].rtv)), dsv)
			ctxCall(ctx, ctxClearRenderTargetView, g.vsm[0].rtv, uintptr(unsafe.Pointer(&clearLinear[0])))
			ctxCall(ctx, ctxPSSetShader, g.shaders[gfx3d.ShaderShadowVSMPS], 0, 0)
			g.pst.ps = g.shaders[gfx3d.ShaderShadowVSMPS]
		} else {
			var noRT uintptr
			ctxCall(ctx, ctxOMSetRenderTargets, 0, uintptr(unsafe.Pointer(&noRT)), dsv)
			g.pst.ps = ^uintptr(0)
		}
		return nil
	}

	targetRTV := g.colorResolved.rtv
	if g.rtMSAA > 1 {
		targetRTV = g.colorMSAA.rtv
	}
	g.clearDepth1(g.depthDSV, w, h)
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&targetRTV)), g.depthDSV)
	ctxCall(ctx, ctxClearRenderTargetView, targetRTV, uintptr(unsafe.Pointer(&clearLinear[0])))
	g.setViewport3D(w, h)
	ctxCall(ctx, ctxIASetInputLayout, g.layout)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleList)
	ctxCall(ctx, ctxVSSetShader, g.shaders[gfx3d.ShaderVS], 0, 0)
	ctxCall(ctx, ctxPSSetShader, g.shaders[gfx3d.ShaderPS], 0, 0)
	ctxCall(ctx, ctxVSSetConstantBuffers, 0, 3, uintptr(unsafe.Pointer(&vsCBs[0])))
	ctxCall(ctx, ctxPSSetConstantBuffers, 0, 3, uintptr(unsafe.Pointer(&vsCBs[0])))
	sharedSamps := [3]uintptr{g.sampShadowCmp, g.sampClamp, g.sampIBL}
	ctxCall(ctx, ctxPSSetSamplers, 1, 3, uintptr(unsafe.Pointer(&sharedSamps[0])))
	var sharedSRVs [5]uintptr
	if shadowActive && shadowType == scene3d.ShadowPCF {
		sharedSRVs[0] = g.shadowDepthSRV
	}
	if shadowActive && shadowType == scene3d.ShadowVSM {
		sharedSRVs[1] = g.vsm[0].srv
	}
	if ibl, _ := iblHandle.(*d3dIBL3D); ibl != nil {
		sharedSRVs[2], sharedSRVs[3], sharedSRVs[4] = ibl.irradiance.srv, ibl.prefilter.srv, g.brdf.srv
	}
	ctxCall(ctx, ctxPSSetShaderResources, 7, 5, uintptr(unsafe.Pointer(&sharedSRVs[0])))
	ctxCall(ctx, ctxOMSetBlendState, g.blends[gfx3d.BlendOpaque], 0, 0xffffffff)
	g.pst = passState3D{blend: g.blends[gfx3d.BlendOpaque], vs: g.shaders[gfx3d.ShaderVS], ps: g.shaders[gfx3d.ShaderPS]}
	return nil
}

func (g *gfx3dState) resolveTex(img *scene.Image, fallback uintptr) uintptr {
	if img != nil {
		if srv := g.r.imageView(img); srv != 0 {
			return srv
		}
	}
	return fallback
}

func (g *gfx3dState) bindMesh(gm *d3dMesh3D) {
	tanBuf, tanStride := g.dummyTangentVB, uint32(0)
	if gm.hasTangent && gm.tanVB != 0 {
		tanBuf, tanStride = gm.tanVB, 16
	}
	vbs := [3]uintptr{gm.vb, g.instBuf, tanBuf}
	strides := [3]uint32{uint32(unsafe.Sizeof(scene3d.Vertex{})), uint32(unsafe.Sizeof(scene3d.Instance{})), tanStride}
	var offsets [3]uint32
	ctxCall(g.r.ctx, ctxIASetVertexBuffers, 0, 3, uintptr(unsafe.Pointer(&vbs[0])), uintptr(unsafe.Pointer(&strides[0])), uintptr(unsafe.Pointer(&offsets[0])))
	ctxCall(g.r.ctx, ctxIASetIndexBuffer, gm.ib, formatR32Uint, 0)
}

func (g *gfx3dState) bindUserShader(b *gfx3d.BatchDraw, bindVS, bindPS bool) error {
	ctx, st, sh := g.r.ctx, &g.pst, b.Cmd.Material.Shader
	needBytes := min(max(sh.UniformSize, len(b.UserUniforms)), 65536)
	if needBytes > 0 {
		aligned := uint32((needBytes + 255) &^ 255)
		realloc, err := g.ensureDynamicBuf(&g.cbUser, &g.cbUserCap, aligned, 256, bindConstantBuffer)
		if err != nil {
			return err
		}
		if realloc {
			st.userCBsVS, st.userCBsPS, st.hasUserUni = false, false, false
		}
		if realloc || !st.hasUserUni || !bytes.Equal(st.lastUserUni, b.UserUniforms) {
			if err := g.mapWrite(g.cbUser, func(p unsafe.Pointer) {
				dst := unsafe.Slice((*byte)(p), int(g.cbUserCap))
				n := min(len(b.UserUniforms), len(dst))
				copy(dst[:n], b.UserUniforms[:n])
				clear(dst[n:needBytes])
			}); err != nil {
				return err
			}
			st.lastUserUni, st.hasUserUni = b.UserUniforms, true
		}
	}

	var srvs, samps [7]uintptr
	texChanged := false
	if sh.TexCount > 0 {
		for k := range 7 {
			srvs[k] = g.resolveTex(b.UserTexImgs[k], g.whiteTex.srv)
			samps[k] = g.matSamps[b.UserTexWrap[k]][b.UserTexNear[k]]
		}
		if !st.hasUserTex || b.UserTexMeta != st.lastUserMeta {
			ctxCall(ctx, ctxUpdateSubresource, g.cbUserTexMeta, 0, 0, uintptr(unsafe.Pointer(&b.UserTexMeta[0])), 0, 0)
			st.lastUserMeta = b.UserTexMeta
		}
		texChanged = !st.hasUserTex || srvs != st.lastUserSRVs || samps != st.lastUserSamps
	}

	userCBs := [2]uintptr{g.cbUser, g.cbUserTexMeta}
	if bindVS {
		if !st.userCBsVS {
			ctxCall(ctx, ctxVSSetConstantBuffers, 3, 2, uintptr(unsafe.Pointer(&userCBs[0])))
			st.userCBsVS = true
		}
		if sh.UsesVSTex && sh.TexCount > 0 {
			ctxCall(ctx, ctxVSSetShaderResources, 0, 7, uintptr(unsafe.Pointer(&srvs[0])))
			ctxCall(ctx, ctxVSSetSamplers, 0, 1, uintptr(unsafe.Pointer(&samps[0])))
			ctxCall(ctx, ctxVSSetSamplers, 4, 6, uintptr(unsafe.Pointer(&samps[1])))
		}
	}
	if bindPS {
		if !st.userCBsPS {
			ctxCall(ctx, ctxPSSetConstantBuffers, 3, 2, uintptr(unsafe.Pointer(&userCBs[0])))
			st.userCBsPS = true
		}
		if sh.TexCount > 0 && (texChanged || st.hasSRVs) {
			ctxCall(ctx, ctxPSSetShaderResources, 0, 7, uintptr(unsafe.Pointer(&srvs[0])))
			ctxCall(ctx, ctxPSSetSamplers, 0, 1, uintptr(unsafe.Pointer(&samps[0])))
			ctxCall(ctx, ctxPSSetSamplers, 4, 6, uintptr(unsafe.Pointer(&samps[1])))
			st.samp0, st.lastUserSRVs, st.lastUserSamps = samps[0], srvs, samps
			st.hasUserTex, st.hasSRVs = true, false
		}
	}
	return nil
}

func (g *gfx3dState) DrawBatch(kind gfx3d.PassKind, b *gfx3d.BatchDraw) error {
	ctx, st := g.r.ctx, &g.pst
	gm := b.Mesh.(*d3dMesh3D)
	gs, _ := b.Shader.(*d3dShader3D)

	if kind != gfx3d.PassForward {
		if !b.FastOpaque || kind == gfx3d.PassShadowVSM {
			if !st.hasCBMat || b.Mat != st.lastCBMat {
				ctxCall(ctx, ctxUpdateSubresource, g.cbMaterial, 0, 0, uintptr(unsafe.Pointer(&b.Mat)), 0, 0)
				st.lastCBMat, st.hasCBMat = b.Mat, true
			}
		}
		if b.UseCustomVS || b.UseCustomPS {
			if err := g.bindUserShader(b, b.UseCustomVS, b.UseCustomPS); err != nil {
				return err
			}
		}
		wantVS := g.shaders[b.Shadow.VS]
		if b.Shadow.CustomVS && gs != nil {
			wantVS = gs.vsShadow
		}
		var wantPS uintptr
		if b.Shadow.HasPS {
			if b.Shadow.CustomPS && gs != nil {
				if kind == gfx3d.PassShadowVSM {
					wantPS = gs.psShadowVSM
				} else {
					wantPS = gs.psShadowPCF
				}
			} else {
				wantPS = g.shaders[b.Shadow.PS]
			}
		}
		if b.Shadow.NeedAlphaTex {
			s0 := g.resolveTex(b.MatTexImgs[0], g.whiteTex.srv)
			s6 := g.resolveTex(b.MatTexImgs[6], g.whiteTex.srv)
			samp := g.matSamps[b.MatSampWrap][b.MatSampNear]
			ctxCall(ctx, ctxPSSetShaderResources, 0, 1, uintptr(unsafe.Pointer(&s0)))
			ctxCall(ctx, ctxPSSetShaderResources, 6, 1, uintptr(unsafe.Pointer(&s6)))
			ctxCall(ctx, ctxPSSetSamplers, 0, 1, uintptr(unsafe.Pointer(&samp)))
		}
		if wantVS != st.vs {
			ctxCall(ctx, ctxVSSetShader, wantVS, 0, 0)
			st.vs = wantVS
		}
		if wantPS != st.ps {
			ctxCall(ctx, ctxPSSetShader, wantPS, 0, 0)
			st.ps = wantPS
		}
	} else {
		mat := &b.Cmd.Material
		if wantBlend := g.blends[b.Blend]; wantBlend != st.blend {
			ctxCall(ctx, ctxOMSetBlendState, wantBlend, 0, 0xffffffff)
			st.blend = wantBlend
		}
		wf, side := 0, 0
		if mat.Wireframe {
			wf = 1
		}
		switch mat.Side {
		case scene3d.SideBack:
			side = 1
		case scene3d.SideDouble:
			side = 2
		}
		if wantRS := g.rs[wf][side]; wantRS != st.rs {
			ctxCall(ctx, ctxRSSetState, wantRS)
			st.rs = wantRS
		}
		wantDSS := g.dsOpaque
		if !mat.DepthTest {
			wantDSS = g.dsNoDepth
		} else if !mat.DepthWrite {
			wantDSS = g.dsTransparent
		}
		if wantDSS != st.dss {
			ctxCall(ctx, ctxOMSetDepthStencilState, wantDSS, 0)
			st.dss = wantDSS
		}
		if !st.hasCBMat || b.Mat != st.lastCBMat {
			ctxCall(ctx, ctxUpdateSubresource, g.cbMaterial, 0, 0, uintptr(unsafe.Pointer(&b.Mat)), 0, 0)
			st.lastCBMat, st.hasCBMat = b.Mat, true
		}
		vs, ps := g.shaders[gfx3d.ShaderVS], g.shaders[gfx3d.ShaderPS]
		if b.UseCustomVS && gs != nil && gs.vsMain != 0 {
			vs = gs.vsMain
		}
		if b.UseCustomPS && gs != nil && gs.psMain != 0 {
			ps = gs.psMain
		}
		if vs != st.vs {
			ctxCall(ctx, ctxVSSetShader, vs, 0, 0)
			st.vs = vs
		}
		if ps != st.ps {
			ctxCall(ctx, ctxPSSetShader, ps, 0, 0)
			st.ps = ps
		}
		if mat.Shader != nil {
			if err := g.bindUserShader(b, b.UseCustomVS, b.UseCustomPS); err != nil {
				return err
			}
		}
		if !b.UseCustomPS {
			var srvs [7]uintptr
			for k := range 7 {
				fb := g.whiteTex.srv
				if k == 1 && b.MatFlatNormal {
					fb = g.flatNormalTex.srv
				}
				srvs[k] = g.resolveTex(b.MatTexImgs[k], fb)
			}
			if !st.hasSRVs || srvs != st.srvs {
				ctxCall(ctx, ctxPSSetShaderResources, 0, 7, uintptr(unsafe.Pointer(&srvs[0])))
				st.srvs, st.hasSRVs, st.hasUserTex = srvs, true, false
			}
			if samp := g.matSamps[b.MatSampWrap][b.MatSampNear]; samp != st.samp0 {
				ctxCall(ctx, ctxPSSetSamplers, 0, 1, uintptr(unsafe.Pointer(&samp)))
				st.samp0 = samp
			}
		}
	}

	if st.mesh != gm {
		g.bindMesh(gm)
		st.mesh = gm
	}
	ctxCall(ctx, ctxDrawIndexedInstanced, uintptr(b.IndexCount), uintptr(b.InstCount), uintptr(b.IndexStart), 0, uintptr(b.StartInst))
	return nil
}

func (g *gfx3dState) DrawSkybox() error {
	ctx := g.r.ctx
	ctxCall(ctx, ctxOMSetDepthStencilState, g.dsTransparent, 0)
	ctxCall(ctx, ctxOMSetBlendState, g.blends[gfx3d.BlendOpaque], 0, 0xffffffff)
	ctxCall(ctx, ctxRSSetState, g.rs[0][2])
	ctxCall(ctx, ctxIASetInputLayout, 0)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxVSSetShader, g.shaders[gfx3d.ShaderFSVS], 0, 0)
	ctxCall(ctx, ctxPSSetShader, g.shaders[gfx3d.ShaderSkyPS], 0, 0)
	ctxCall(ctx, ctxDrawInstanced, 4, 1, 0, 0)
	// Re-arm mesh input topology & invalidate pass state cache for any following transparent batches.
	ctxCall(ctx, ctxIASetInputLayout, g.layout)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleList)
	ctxCall(ctx, ctxVSSetShader, g.shaders[gfx3d.ShaderVS], 0, 0)
	ctxCall(ctx, ctxPSSetShader, g.shaders[gfx3d.ShaderPS], 0, 0)
	g.pst.blend, g.pst.rs, g.pst.dss = g.blends[gfx3d.BlendOpaque], g.rs[0][2], g.dsTransparent
	g.pst.vs, g.pst.ps, g.pst.mesh = g.shaders[gfx3d.ShaderVS], g.shaders[gfx3d.ShaderPS], nil
	return nil
}

func (g *gfx3dState) EndPass(gfx3d.PassKind) error {
	ctx := g.r.ctx
	var noRT uintptr
	var zeroSRVs [13]uintptr
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&noRT)), 0)
	ctxCall(ctx, ctxPSSetShaderResources, 0, 13, uintptr(unsafe.Pointer(&zeroSRVs[0])))
	ctxCall(ctx, ctxVSSetShaderResources, 0, 7, uintptr(unsafe.Pointer(&zeroSRVs[0])))
	return nil
}

func (g *gfx3dState) BlurVSM(size int, pH, pV gpu.Pass) error {
	r, ctx := g.r, g.r.ctx
	ctxCall(ctx, ctxOMSetDepthStencilState, 0, 0)
	ctxCall(ctx, ctxOMSetBlendState, 0, 0, 0xffffffff)
	ctxCall(ctx, ctxRSSetState, r.raster)
	ctxCall(ctx, ctxIASetPrimitiveTopology, topologyTriangleStrip)
	ctxCall(ctx, ctxIASetInputLayout, 0)
	ctxCall(ctx, ctxVSSetShader, r.passVS, 0, 0)
	ctxCall(ctx, ctxPSSetConstantBuffers, 1, 1, uintptr(unsafe.Pointer(&r.passCB)))
	r.pass(r.blurPS, g.vsm[0].srv, &g.vsm[1], size, size, pH)
	r.pass(r.blurPS, g.vsm[1].srv, &g.vsm[0], size, size, pV)
	var noRT uintptr
	ctxCall(ctx, ctxOMSetRenderTargets, 1, uintptr(unsafe.Pointer(&noRT)), 0)
	return nil
}

func (g *gfx3dState) RunPostPass(step *gfx3d.PostStep) error {
	dstRTV := g.dst.rtv
	if t := g.postTarget(step.Dst); t != nil {
		dstRTV = t.rtv
	}
	var srv0, srv12, samp uintptr
	if step.Src == gfx3d.TargetHDR {
		if step.SrcMSAA {
			srv12 = g.colorMSAA.srv
		} else {
			srv0 = g.colorResolved.srv
		}
	} else if t := g.postTarget(step.Src); t != nil {
		srv0 = t.srv
	}
	if step.NeedClampSamp {
		samp = g.sampClamp
	}
	g.runFSPass3D(g.shaders[step.Shader], dstRTV, srv0, srv12, samp, 2, step.DstW, step.DstH, &step.Extra)
	return nil
}
