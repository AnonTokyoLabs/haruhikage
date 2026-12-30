package gfx3d

import (
	"cmp"
	"slices"
	"weak"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

// Driver abstracts the minimal GPU primitives needed by Engine so D3D11, Metal,
// and Vulkan share all 3D frame planning, batching, caching, and pass orchestration.
type Driver interface {
	SupportsMSAA(samples int) bool
	PreuploadTextures(s3 *scene.Scene3D) error

	EnsureMainRT(w, h, msaa int) error
	EnsurePostRT(kind TargetKind, w, h int) error
	EnsureShadowRT(size int, kind scene3d.ShadowType) error

	UploadStaticMesh(mesh *scene3d.Mesh) (handle any, err error)
	UploadDynamicMesh(prev any, mesh *scene3d.Mesh, sameMeshID bool) (handle any, err error)
	FreeMesh(handle any, dynamic bool)

	CreateCustomShader(sh *scene3d.Shader) (handle any, err error)
	EnsureCustomShadowPS(handle any, sh *scene3d.Shader, isVSM bool) error
	FreeCustomShader(handle any)

	BuildIBL(env *scene3d.EnvMap, needBRDF bool) (handle any, err error)
	FreeIBL(handle any)

	UploadInstances(total int, write func(dst []scene3d.Instance)) error
	BeginFrame(frame *CBFrame, lights *CBLights) error
	EndFrame()

	BeginPass(kind PassKind, w, h int, clearLinear [4]float32, shadowType scene3d.ShadowType, shadowActive bool, ibl any) error
	DrawBatch(kind PassKind, b *BatchDraw) error
	DrawSkybox() error
	EndPass(kind PassKind) error
	BlurVSM(size int, pH, pV gpu.Pass) error
	RunPostPass(step *PostStep) error
}

type meshEntry struct {
	handle     any
	indexCount uint32
	hasTangent bool
	lastMeshID uint64
	lastFrame  uint64
	source     weak.Pointer[scene3d.Mesh]
}

type shaderEntry struct {
	handle      any
	hasShadowPS [2]bool
	lastFrame   uint64
}

type iblEntry struct {
	handle    any
	maxMip    float32
	lastFrame uint64
	source    weak.Pointer[scene3d.EnvMap]
}

// Engine owns platform-independent 3D resource caches, RT size tracking,
// zero-allocation frame scratch buffers, and multi-pass orchestration.
type Engine struct {
	drv Driver

	meshes        map[uint64]*meshEntry
	dynMeshes     map[uint64]*meshEntry
	customShaders map[string]*shaderEntry
	ibls          map[uint64]*iblEntry
	brdfReady     bool

	rtW, rtH, rtMSAA int
	postSize         [5][2]int // indexed by TargetKind
	shadowSize       int
	shadowType       scene3d.ShadowType

	gpuMeshes     []*meshEntry
	gpuShaders    []*shaderEntry
	instOffsets   []int
	opaqueOrder   []DrawItem
	transOrder    []DrawItem
	opaqueBatches []DrawBatch
	transBatches  []DrawBatch
	shadowOrder   []ShadowItem
	shadowBatches []ShadowBatch

	// Telemetry counters (incremented by drivers via NoteBuf/NoteTex for churn tests).
	CreateBufCount uint64
	CreateTexCount uint64
}

// NewEngine creates a shared 3D engine backed by drv.
func NewEngine(drv Driver) *Engine {
	return &Engine{
		drv:           drv,
		meshes:        map[uint64]*meshEntry{},
		dynMeshes:     map[uint64]*meshEntry{},
		customShaders: map[string]*shaderEntry{},
		ibls:          map[uint64]*iblEntry{},
	}
}

func (e *Engine) NoteBuf() { e.CreateBufCount++ }
func (e *Engine) NoteTex() { e.CreateTexCount++ }

// BatchStats returns the last frame's opaque batch count and first batch instance count.
func (e *Engine) BatchStats() (opaqueBatches, firstBatchInst int) {
	if len(e.opaqueBatches) > 0 {
		firstBatchInst = e.opaqueBatches[0].InstCount
	}
	return len(e.opaqueBatches), firstBatchInst
}

// ResetTargets clears cached render target sizes (e.g. after Metal surface trim).
func (e *Engine) ResetTargets() {
	e.rtW, e.rtH, e.rtMSAA = 0, 0, 0
	e.postSize = [5][2]int{}
	e.shadowSize = 0
	e.shadowType = scene3d.ShadowNone
}

// Sweep evicts stale or garbage-collected meshes, dynamic meshes, IBLs, and custom shaders.
func (e *Engine) Sweep(frame, keep uint64) {
	adt.Sweep(e.meshes,
		func(m *meshEntry) bool { return m.source.Value() == nil || frame-m.lastFrame > keep },
		func(m *meshEntry) { e.drv.FreeMesh(m.handle, false) },
	)
	adt.Sweep(e.dynMeshes,
		func(m *meshEntry) bool { return frame-m.lastFrame > keep },
		func(m *meshEntry) { e.drv.FreeMesh(m.handle, true) },
	)
	adt.Sweep(e.ibls,
		func(b *iblEntry) bool { return b.source.Value() == nil || frame-b.lastFrame > keep },
		func(b *iblEntry) { e.drv.FreeIBL(b.handle) },
	)
	adt.Sweep(e.customShaders,
		func(s *shaderEntry) bool { return frame-s.lastFrame > keep },
		func(s *shaderEntry) { e.drv.FreeCustomShader(s.handle) },
	)
}

// Release frees all cached GPU resources held by the engine.
func (e *Engine) Release() {
	for _, m := range e.meshes {
		e.drv.FreeMesh(m.handle, false)
	}
	for _, m := range e.dynMeshes {
		e.drv.FreeMesh(m.handle, true)
	}
	for _, s := range e.customShaders {
		e.drv.FreeCustomShader(s.handle)
	}
	for _, b := range e.ibls {
		e.drv.FreeIBL(b.handle)
	}
	clear(e.meshes)
	clear(e.dynMeshes)
	clear(e.customShaders)
	clear(e.ibls)
	e.brdfReady = false
	e.ResetTargets()
}

func (e *Engine) ensureMesh(mesh *scene3d.Mesh, frame uint64) (*meshEntry, error) {
	if mesh == nil || len(mesh.Vertices) == 0 || len(mesh.Indices) == 0 {
		return nil, nil
	}
	if key := mesh.CacheKey(); key != 0 {
		me := e.dynMeshes[key]
		if me == nil {
			me = &meshEntry{}
			e.dynMeshes[key] = me
		}
		sameID := me.lastMeshID == mesh.ID()
		if sameID && me.lastFrame == frame && me.handle != nil {
			return me, nil
		}
		h, err := e.drv.UploadDynamicMesh(me.handle, mesh, sameID)
		if err != nil {
			return nil, err
		}
		me.handle = h
		me.indexCount = uint32(len(mesh.Indices))
		me.hasTangent = len(mesh.Tangents) == len(mesh.Vertices) && len(mesh.Tangents) > 0
		me.lastMeshID = mesh.ID()
		me.lastFrame = frame
		return me, nil
	}
	id := mesh.ID()
	if me := e.meshes[id]; me != nil {
		me.lastFrame = frame
		return me, nil
	}
	h, err := e.drv.UploadStaticMesh(mesh)
	if err != nil {
		return nil, err
	}
	me := &meshEntry{
		handle:     h,
		indexCount: uint32(len(mesh.Indices)),
		hasTangent: len(mesh.Tangents) == len(mesh.Vertices) && len(mesh.Tangents) > 0,
		lastMeshID: id,
		lastFrame:  frame,
		source:     weak.Make(mesh),
	}
	e.meshes[id] = me
	return me, nil
}

func (e *Engine) ensureCustomShader(sh *scene3d.Shader, frame uint64) (*shaderEntry, error) {
	if sh == nil {
		return nil, nil
	}
	if se := e.customShaders[sh.Key]; se != nil {
		se.lastFrame = frame
		return se, nil
	}
	h, err := e.drv.CreateCustomShader(sh)
	if err != nil {
		return nil, err
	}
	se := &shaderEntry{handle: h, lastFrame: frame}
	e.customShaders[sh.Key] = se
	return se, nil
}

func (e *Engine) ensureIBL(env *scene3d.EnvMap, frame uint64) (*iblEntry, error) {
	if env == nil || env.W <= 0 || env.H <= 0 || len(env.RGBA32F) < env.W*env.H*4 {
		return nil, nil
	}
	id := env.ID()
	if ibl := e.ibls[id]; ibl != nil {
		ibl.lastFrame = frame
		return ibl, nil
	}
	h, err := e.drv.BuildIBL(env, !e.brdfReady)
	if err != nil {
		return nil, err
	}
	e.brdfReady = true
	ibl := &iblEntry{
		handle:    h,
		maxMip:    float32(IBLPrefilterMips - 1),
		lastFrame: frame,
		source:    weak.Make(env),
	}
	e.ibls[id] = ibl
	return ibl, nil
}

func (e *Engine) ensurePostRT(kind TargetKind, w, h int) error {
	if e.postSize[kind] == [2]int{w, h} {
		return nil
	}
	if err := e.drv.EnsurePostRT(kind, w, h); err != nil {
		return err
	}
	e.postSize[kind] = [2]int{w, h}
	return nil
}

// Draw executes the full 3D rendering pipeline for s3 into a w x h destination canvas.
func (e *Engine) Draw(w, h int, s3 *scene.Scene3D, frame uint64) error {
	if s3 == nil || w <= 0 || h <= 0 {
		return nil
	}
	defer e.drv.EndFrame()

	rtW, rtH, useSS := ComputeRenderSize(w, h, s3.Supersample)
	useRCAS := s3.Sharpen > 0.001
	msaa := PickMSAA(s3.MSAA, e.drv.SupportsMSAA)

	if e.rtW != rtW || e.rtH != rtH || e.rtMSAA != msaa {
		if err := e.drv.EnsureMainRT(rtW, rtH, msaa); err != nil {
			return err
		}
		e.rtW, e.rtH, e.rtMSAA = rtW, rtH, msaa
	}
	if useSS {
		if err := e.ensurePostRT(TargetSSResolve, rtW, rtH); err != nil {
			return err
		}
		if err := e.ensurePostRT(TargetSSTmp, w, rtH); err != nil {
			return err
		}
	}
	if useRCAS {
		if err := e.ensurePostRT(TargetSSRCAS, w, h); err != nil {
			return err
		}
	}

	if err := e.drv.PreuploadTextures(s3); err != nil {
		return err
	}

	nDraws := len(s3.Draws)
	if cap(e.gpuMeshes) < nDraws {
		e.gpuMeshes = make([]*meshEntry, nDraws)
	} else {
		e.gpuMeshes = e.gpuMeshes[:nDraws]
	}
	defer clear(e.gpuMeshes)
	if cap(e.gpuShaders) < nDraws {
		e.gpuShaders = make([]*shaderEntry, nDraws)
	} else {
		e.gpuShaders = e.gpuShaders[:nDraws]
	}
	defer clear(e.gpuShaders)
	if cap(e.instOffsets) < nDraws {
		e.instOffsets = make([]int, nDraws)
	} else {
		e.instOffsets = e.instOffsets[:nDraws]
	}
	clear(e.instOffsets)

	e.opaqueOrder = e.opaqueOrder[:0]
	e.transOrder = e.transOrder[:0]
	camPos := s3.Camera.Position
	totalInst := 0

	for i := range s3.Draws {
		d := &s3.Draws[i]
		if len(d.Instances) == 0 {
			e.gpuMeshes[i], e.gpuShaders[i] = nil, nil
			continue
		}
		gm, err := e.ensureMesh(d.Mesh, frame)
		if err != nil {
			return err
		}
		e.gpuMeshes[i] = gm
		if gm == nil {
			e.gpuShaders[i] = nil
			continue
		}
		var gs *shaderEntry
		if d.Material.Shader != nil {
			if gs, err = e.ensureCustomShader(d.Material.Shader, frame); err != nil {
				return err
			}
		}
		e.gpuShaders[i] = gs
		totalInst += len(d.Instances)

		w0 := d.Instances[0].World
		dx, dy, dz := w0[12]-camPos[0], w0[13]-camPos[1], w0[14]-camPos[2]
		var shID uint64
		if d.Material.Shader != nil {
			shID = d.Material.Shader.ID()
		}
		item := DrawItem{
			CmdIdx: i, DepthSq: dx*dx + dy*dy + dz*dz, Order: d.RenderOrder,
			ShaderID: shID, MeshID: d.Mesh.ID(), MatKind: d.Material.Kind,
			Side: d.Material.Side, DepthW: d.Material.DepthWrite, DepthT: d.Material.DepthTest,
		}
		if d.Material.Transparent || d.Material.Blending != scene3d.BlendingNormal {
			e.transOrder = append(e.transOrder, item)
		} else {
			e.opaqueOrder = append(e.opaqueOrder, item)
		}
	}

	var ibl *iblEntry
	if s3.EnvMap != nil && (s3.EnvPreset == scene3d.EnvHDRI || s3.EnvPreset == scene3d.EnvRoom || s3.EnvPreset == scene3d.EnvNone) {
		var err error
		if ibl, err = e.ensureIBL(s3.EnvMap, frame); err != nil {
			return err
		}
	}

	// Sort opaque front-to-back within state groups (fixes Metal missing DepthSq sort)
	// and transparent strictly back-to-front within each RenderOrder.
	slices.SortStableFunc(e.opaqueOrder, func(a, b DrawItem) int {
		return cmp.Or(
			cmp.Compare(a.Order, b.Order),
			cmp.Compare(a.ShaderID, b.ShaderID),
			cmp.Compare(a.Side, b.Side),
			cmp.Compare(a.MeshID, b.MeshID),
			cmp.Compare(a.DepthSq, b.DepthSq),
			cmp.Compare(a.CmdIdx, b.CmdIdx),
		)
	})
	slices.SortStableFunc(e.transOrder, func(a, b DrawItem) int {
		return cmp.Or(cmp.Compare(a.Order, b.Order), cmp.Compare(b.DepthSq, a.DepthSq), cmp.Compare(a.CmdIdx, b.CmdIdx))
	})

	e.opaqueBatches = BuildBatches(s3.Draws, e.opaqueOrder, e.opaqueBatches)
	e.transBatches = BuildBatches(s3.Draws, e.transOrder, e.transBatches)

	shadowActive := s3.Lights.Shadow.Enabled && s3.Lights.Shadow.Type != scene3d.ShadowNone && s3.Lights.DirCount > 0
	shadowExtra := 0
	if shadowActive {
		e.shadowOrder, e.shadowBatches, shadowExtra = BuildShadowBatches(
			s3.Draws,
			func(i int) bool { return e.gpuMeshes[i] != nil },
			e.shadowOrder, e.shadowBatches,
		)
	} else {
		e.shadowBatches = e.shadowBatches[:0]
	}

	if err := e.drv.UploadInstances(totalInst+shadowExtra, func(dst []scene3d.Instance) {
		PackInstances(dst, s3.Draws, e.opaqueOrder, e.opaqueBatches, e.transOrder, e.transBatches, e.shadowOrder, e.shadowBatches, e.instOffsets)
	}); err != nil {
		return err
	}

	shadowSize := ClampShadowSize(s3.Lights.Shadow.MapSize)
	if shadowActive {
		if e.shadowSize != shadowSize || e.shadowType != s3.Lights.Shadow.Type {
			if err := e.drv.EnsureShadowRT(shadowSize, s3.Lights.Shadow.Type); err != nil {
				return err
			}
			e.shadowSize = shadowSize
			e.shadowType = s3.Lights.Shadow.Type
		}
	}

	var iblHandle any
	var iblMaxMip float32
	if ibl != nil {
		iblHandle = ibl.handle
		iblMaxMip = ibl.maxMip
	}
	cbFrame, envPreset, exposure := BuildCBFrame(s3, shadowSize, shadowActive, iblMaxMip, ibl != nil)
	cbLights := PackLights(&s3.Lights)
	if err := e.drv.BeginFrame(&cbFrame, &cbLights); err != nil {
		return err
	}

	// Pass 1: Shadow Map (PCF or VSM + separable Gaussian blur).
	if shadowActive {
		isVSM := s3.Lights.Shadow.Type == scene3d.ShadowVSM
		passKind := PassShadowPCF
		if isVSM {
			passKind = PassShadowVSM
		}
		if err := e.drv.BeginPass(passKind, shadowSize, shadowSize, [4]float32{1, 1, 0, 0}, s3.Lights.Shadow.Type, true, iblHandle); err != nil {
			return err
		}
		var passErr error
		for bi := range e.shadowBatches {
			sb := e.shadowBatches[bi]
			d := &s3.Draws[sb.FirstCmdIdx]
			gm := e.gpuMeshes[sb.FirstCmdIdx]
			if gm == nil || sb.InstCount == 0 {
				continue
			}
			idxStart, idxCount := d.IndexRange()
			if idxCount == 0 {
				continue
			}
			gs := e.gpuShaders[sb.FirstCmdIdx]
			choice := SelectShadowShaders(sb, d, isVSM)
			var shHandle any
			if gs != nil {
				shHandle = gs.handle
				if choice.CustomPS {
					vsmIdx := 0
					if isVSM {
						vsmIdx = 1
					}
					if !gs.hasShadowPS[vsmIdx] {
						if err := e.drv.EnsureCustomShadowPS(gs.handle, d.Material.Shader, isVSM); err != nil {
							passErr = err
							break
						}
						gs.hasShadowPS[vsmIdx] = true
					}
				}
			}
			bd := BatchDraw{
				Cmd: d, Mesh: gm.handle, HasTangent: gm.hasTangent,
				IndexStart: idxStart, IndexCount: idxCount,
				StartInst: sb.StartInst, InstCount: sb.InstCount,
				Shader: shHandle, Shadow: choice, FastOpaque: sb.FastOpaque,
				UseCustomVS: choice.CustomVS, UseCustomPS: choice.CustomPS,
			}
			if !sb.FastOpaque {
				bd.Mat = PackMaterial(&d.Material, gm.hasTangent, false, false)
				if sb.UseCustom {
					bd.UserUniforms = d.Material.ShaderUniforms
					bd.UserTexImgs, bd.UserTexWrap, bd.UserTexNear, bd.UserTexMeta = PackUserTextures(&d.Material)
				}
				if choice.NeedAlphaTex {
					bd.MatTexImgs[0] = d.Material.Map.Image
					bd.MatTexImgs[6] = d.Material.AlphaMap.Image
					bd.MatSampWrap, bd.MatSampNear = SamplerIdx(d.Material.Map)
				}
			}
			if err := e.drv.DrawBatch(passKind, &bd); err != nil {
				passErr = err
				break
			}
		}
		if err := e.drv.EndPass(passKind); err != nil && passErr == nil {
			passErr = err
		}
		if passErr != nil {
			return passErr
		}
		if isVSM {
			if pH, pV, ok := VSMBlurPasses(shadowSize, s3.Lights.Shadow.Radius); ok {
				if err := e.drv.BlurVSM(shadowSize, pH, pV); err != nil {
					return err
				}
			}
		}
	}

	// Pass 2: Forward 3D HDR (Opaque + Skybox + Transparent).
	if err := e.drv.BeginPass(PassForward, rtW, rtH, LinearClearColor(s3.ClearColor), s3.Lights.Shadow.Type, shadowActive, iblHandle); err != nil {
		return err
	}
	drawGroup := func(batches []DrawBatch, transparent bool) error {
		for bi := range batches {
			b := batches[bi]
			d := &s3.Draws[b.FirstCmdIdx]
			gm := e.gpuMeshes[b.FirstCmdIdx]
			if gm == nil || b.InstCount == 0 {
				continue
			}
			idxStart, idxCount := d.IndexRange()
			if idxCount == 0 {
				continue
			}
			gs := e.gpuShaders[b.FirstCmdIdx]
			sh := d.Material.Shader
			var shHandle any
			if gs != nil {
				shHandle = gs.handle
			}
			bd := BatchDraw{
				Cmd: d, Mesh: gm.handle, HasTangent: gm.hasTangent,
				IndexStart: idxStart, IndexCount: idxCount,
				StartInst: b.StartInst, InstCount: b.InstCount,
				Shader: shHandle,
				Mat:    PackMaterial(&d.Material, gm.hasTangent, d.ReceiveShadow, b.BakeColor),
				Blend:  BlendModeFor(&d.Material, transparent),
			}
			if sh != nil && gs != nil {
				bd.UseCustomVS = sh.HasDisplace
				bd.UseCustomPS = sh.HasSurface
				bd.UserUniforms = d.Material.ShaderUniforms
				bd.UserTexImgs, bd.UserTexWrap, bd.UserTexNear, bd.UserTexMeta = PackUserTextures(&d.Material)
			}
			if !bd.UseCustomPS {
				var prim scene.TextureSlot3D
				bd.MatTexImgs, bd.MatFlatNormal, prim = MaterialTextures(&d.Material)
				bd.MatSampWrap, bd.MatSampNear = SamplerIdx(prim)
			}
			if err := e.drv.DrawBatch(PassForward, &bd); err != nil {
				return err
			}
		}
		return nil
	}

	var fwdErr error
	if err := drawGroup(e.opaqueBatches, false); err != nil {
		fwdErr = err
	}
	if fwdErr == nil && s3.EnvBackground && envPreset != scene3d.EnvNone {
		fwdErr = e.drv.DrawSkybox()
	}
	if fwdErr == nil {
		fwdErr = drawGroup(e.transBatches, true)
	}
	if err := e.drv.EndPass(PassForward); err != nil && fwdErr == nil {
		fwdErr = err
	}
	if fwdErr != nil {
		return fwdErr
	}

	// Pass 3: Resolve + ToneMap + optional Mitchell-Netravali SSAA + optional RCAS.
	steps, nSteps := BuildPostSteps(w, h, rtW, rtH, msaa, s3.ToneMapping, exposure, s3.Sharpen, useSS, useRCAS)
	for i := range nSteps {
		if err := e.drv.RunPostPass(&steps[i]); err != nil {
			return err
		}
	}
	return nil
}
