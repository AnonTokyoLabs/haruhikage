//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gfx3d"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/scene3d"
)

// ---------- GLSL / HLSL -> SPIR-V Compiler (runtime custom-shader fallback) & Precompiled Built-in SPIR-V ----------

const (
	shadercStageVertex     = 0
	shadercStageFragment   = 1
	shadercLangGLSL        = 0
	shadercLangHLSL        = 1
	shadercOptPerf         = 2
	shadercTargetVulkan    = 0
	shadercVulkan11Version = (1 << 22) | (1 << 12)
	shadercUniformSampler  = 1
	shadercUniformTexture  = 2
	shadercUniformBuffer   = 3
	shadercStatusSuccess   = 0
)

var shadercLib struct {
	once        sync.Once
	err         error
	mu          sync.Mutex
	compiler    uintptr
	initComp    func() uintptr
	initOpts    func() uintptr
	relOpts     func(uintptr)
	setLang     func(uintptr, int32)
	setOpt      func(uintptr, int32)
	setTarget   func(uintptr, int32, uint32)
	setHLSLOff  func(uintptr, bool)
	setHLSLIO   func(uintptr, bool)
	setAutoMap  func(uintptr, bool)
	setBindBase func(uintptr, int32, uint32)
	addMacro    func(uintptr, uintptr, uintptr, uintptr, uintptr)
	compileSPV  func(uintptr, uintptr, uintptr, int32, uintptr, uintptr, uintptr) uintptr
	resStatus   func(uintptr) int32
	resErrMsg   func(uintptr) uintptr
	resLen      func(uintptr) uintptr
	resBytes    func(uintptr) uintptr
	resRel      func(uintptr)
}

func loadShaderc() error {
	shadercLib.once.Do(func() {
		var lib uintptr
		var err error
		for _, name := range []string{"libshaderc_shared.so.1", "libshaderc_shared.so"} {
			if lib, err = purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_LOCAL); err == nil {
				break
			}
		}
		if lib == 0 {
			shadercLib.err = fmt.Errorf("vulkan gfx3d: libshaderc_shared.so.1 not found: %w", err)
			return
		}
		defer func() {
			if v := recover(); v != nil {
				shadercLib.err = fmt.Errorf("vulkan gfx3d: shaderc symbols: %v", v)
			}
		}()
		purego.RegisterLibFunc(&shadercLib.initComp, lib, "shaderc_compiler_initialize")
		purego.RegisterLibFunc(&shadercLib.initOpts, lib, "shaderc_compile_options_initialize")
		purego.RegisterLibFunc(&shadercLib.relOpts, lib, "shaderc_compile_options_release")
		purego.RegisterLibFunc(&shadercLib.setLang, lib, "shaderc_compile_options_set_source_language")
		purego.RegisterLibFunc(&shadercLib.setOpt, lib, "shaderc_compile_options_set_optimization_level")
		purego.RegisterLibFunc(&shadercLib.setTarget, lib, "shaderc_compile_options_set_target_env")
		purego.RegisterLibFunc(&shadercLib.setHLSLOff, lib, "shaderc_compile_options_set_hlsl_offsets")
		purego.RegisterLibFunc(&shadercLib.setHLSLIO, lib, "shaderc_compile_options_set_hlsl_io_mapping")
		purego.RegisterLibFunc(&shadercLib.setAutoMap, lib, "shaderc_compile_options_set_auto_map_locations")
		purego.RegisterLibFunc(&shadercLib.setBindBase, lib, "shaderc_compile_options_set_binding_base")
		purego.RegisterLibFunc(&shadercLib.addMacro, lib, "shaderc_compile_options_add_macro_definition")
		purego.RegisterLibFunc(&shadercLib.compileSPV, lib, "shaderc_compile_into_spv")
		purego.RegisterLibFunc(&shadercLib.resStatus, lib, "shaderc_result_get_compilation_status")
		purego.RegisterLibFunc(&shadercLib.resErrMsg, lib, "shaderc_result_get_error_message")
		purego.RegisterLibFunc(&shadercLib.resLen, lib, "shaderc_result_get_length")
		purego.RegisterLibFunc(&shadercLib.resBytes, lib, "shaderc_result_get_bytes")
		purego.RegisterLibFunc(&shadercLib.resRel, lib, "shaderc_result_release")
		if shadercLib.compiler = shadercLib.initComp(); shadercLib.compiler == 0 {
			shadercLib.err = errors.New("vulkan gfx3d: shaderc_compiler_initialize failed")
		}
	})
	return shadercLib.err
}

func cstrFromPtr(p uintptr) string {
	if p == 0 {
		return ""
	}
	n := 0
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}
	return string(unsafe.Slice((*byte)(unsafe.Pointer(p)), n))
}

// CompileEffect compiles a 2D shader's GLSL 4.50 fragment snippet wrapped in
// EffectSource(src) into a Vulkan SPIR-V binary using libshaderc or glslc/glslangValidator.
func CompileEffect(src string) ([]byte, error) {
	return compileToSPIRV(EffectSource(src), "main", shadercStageFragment, shadercLangGLSL)
}

func compileToSPIRV(src, entry string, stage, lang int32) ([]byte, error) {
	if loadShaderc() == nil {
		shadercLib.mu.Lock()
		defer shadercLib.mu.Unlock()
		opts := shadercLib.initOpts()
		defer shadercLib.relOpts(opts)
		shadercLib.setLang(opts, lang)
		shadercLib.setOpt(opts, shadercOptPerf)
		shadercLib.setTarget(opts, shadercTargetVulkan, shadercVulkan11Version)
		fileName := []byte("gfx3d.glsl\x00")
		if lang == shadercLangHLSL {
			fileName = []byte("gfx3d.hlsl\x00")
			shadercLib.setHLSLOff(opts, true)
			shadercLib.setHLSLIO(opts, true)
			shadercLib.setAutoMap(opts, true)
			shadercLib.setBindBase(opts, shadercUniformBuffer, 0)
			shadercLib.setBindBase(opts, shadercUniformTexture, 10)
			shadercLib.setBindBase(opts, shadercUniformSampler, 24)
			mName, mVal := []byte("AM_VULKAN"), []byte("1")
			shadercLib.addMacro(opts, uintptr(unsafe.Pointer(&mName[0])), uintptr(len(mName)), uintptr(unsafe.Pointer(&mVal[0])), uintptr(len(mVal)))
		}

		srcBytes, entryBytes := []byte(src), append([]byte(entry), 0)
		res := shadercLib.compileSPV(shadercLib.compiler, uintptr(unsafe.Pointer(&srcBytes[0])), uintptr(len(srcBytes)), stage, uintptr(unsafe.Pointer(&fileName[0])), uintptr(unsafe.Pointer(&entryBytes[0])), opts)
		if res == 0 {
			return nil, fmt.Errorf("vulkan gfx3d: shaderc returned nil for %s", entry)
		}
		defer shadercLib.resRel(res)
		if st := shadercLib.resStatus(res); st != shadercStatusSuccess {
			return nil, fmt.Errorf("vulkan gfx3d: compile %s (status %d): %s", entry, st, strings.TrimSpace(cstrFromPtr(shadercLib.resErrMsg(res))))
		}
		n := int(shadercLib.resLen(res))
		if n == 0 || n%4 != 0 {
			return nil, fmt.Errorf("vulkan gfx3d: invalid SPIR-V length %d for %s", n, entry)
		}
		out := make([]byte, n)
		copy(out, unsafe.Slice((*byte)(unsafe.Pointer(shadercLib.resBytes(res))), n))
		return out, nil
	}
	return compileSPVCLI(src, entry, stage, lang)
}

func compileSPVCLI(src, entry string, stage, lang int32) ([]byte, error) {
	stageName, glslcStage := "frag", "fragment"
	if stage == shadercStageVertex {
		stageName, glslcStage = "vert", "vertex"
	}
	tmpDir, err := os.MkdirTemp("", "haruhikage-spv-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmpDir)
	ext := "glsl"
	if lang == shadercLangHLSL {
		ext = "hlsl"
	}
	inPath, outPath := filepath.Join(tmpDir, "shader."+ext), filepath.Join(tmpDir, "shader.spv")
	if err := os.WriteFile(inPath, []byte(src), 0o600); err != nil {
		return nil, err
	}
	for _, name := range []string{"glslangValidator", "glslang"} {
		if bin, err := exec.LookPath(name); err == nil {
			args := []string{"-V", "--target-env", "vulkan1.1", "-S", stageName}
			if lang == shadercLangHLSL {
				args = append(args, "-D", "-e", entry, "-DAM_VULKAN=1", "--hlsl-offsets", "--hlsl-iomap", "--auto-map-locations",
					"--shift-cbuffer-binding", "0", "--shift-texture-binding", "10", "--shift-sampler-binding", "24")
			}
			args = append(args, "-o", outPath, inPath)
			if out, err := exec.Command(bin, args...).CombinedOutput(); err != nil {
				return nil, fmt.Errorf("vulkan gfx3d: %s %s: %w: %s", name, entry, err, strings.TrimSpace(string(out)))
			}
			return os.ReadFile(outPath)
		}
	}
	if bin, err := exec.LookPath("glslc"); err == nil {
		args := []string{"-fshader-stage=" + glslcStage, "-O", "--target-env=vulkan1.1"}
		if lang == shadercLangHLSL {
			args = append([]string{"-x", "hlsl", "-fentry-point=" + entry, "-DAM_VULKAN=1", "-fhlsl-offsets", "-fhlsl-iomap", "-fauto-map-locations",
				"-fcbuffer-binding-base", "0", "-ftexture-binding-base", "10", "-fsampler-binding-base", "24"}, args...)
		}
		args = append(args, "-o", outPath, inPath)
		if out, err := exec.Command(bin, args...).CombinedOutput(); err != nil {
			return nil, fmt.Errorf("vulkan gfx3d: glslc %s: %w: %s", entry, err, strings.TrimSpace(string(out)))
		}
		return os.ReadFile(outPath)
	}
	return nil, errors.New("vulkan gfx3d: no SPIR-V compiler found for custom shader (install libshaderc_shared.so.1, glslangValidator, or glslc)")
}

var (
	spvCache3D = gpu.NewBytecodeCache("ShaderCache3D", ".spv", 512, 0, func(b []byte) bool { return len(b) >= 20 && len(b)%4 == 0 })
	builtinSPV struct {
		once sync.Once
		code [gfx3d.NumBuiltinShaders][]byte
		err  error
	}
)

func compileCachedSPV3D(src, entry string, stage, lang int32) ([]byte, error) {
	key := fmt.Sprintf("vk11-v2 %d %d %s\n%s", lang, stage, entry, src)
	return spvCache3D.GetOrCompile(key, func() ([]byte, error) {
		return compileToSPIRV(src, entry, stage, lang)
	})
}

func builtinShaders3DSPV() ([gfx3d.NumBuiltinShaders][]byte, error) {
	// Fast path: use precompiled embedded SPIR-V from shaders3d_gen.go with zero runtime compiler dependency.
	if gfx3d.GLSLSourceSum() == shaders3dSum {
		return builtin3DSPIRV, nil
	}
	builtinSPV.once.Do(func() {
		for i, sp := range gfx3d.BuiltinShaders {
			st := int32(shadercStageFragment)
			if sp.Vertex {
				st = shadercStageVertex
			}
			spv, err := compileCachedSPV3D(gfx3d.GLSLSource(gfx3d.ShaderID(i)), "main", st, shadercLangGLSL)
			if err != nil {
				builtinSPV.err = err
				return
			}
			builtinSPV.code[i] = spv
		}
	})
	return builtinSPV.code, builtinSPV.err
}

// ---------- Vulkan 3D Resource & Pipeline Types ----------

type gpuVertex3D struct {
	Pos     [3]float32
	Normal  [3]float32
	UV      [2]float32
	Tangent [4]float32
}

type vkMesh3D struct {
	vb, ib     uintptr
	vbOff      uint64
	vbAl, ibAl allocation
	indexCount uint32
	hasTangent bool
	isDyn      bool
}

type vkShaderMod struct {
	mod   uintptr
	entry *byte
}

type vkShader3D struct {
	vsMain, vsShadow                 vkShaderMod
	psMain, psShadowPCF, psShadowVSM vkShaderMod
}

type vkIBL3D struct{ irradiance, prefilter *vkImage }

type vkPipe3DKey struct {
	vsMod, psMod                                            uintptr
	colorFmt, depthFmt, samples, depthOp, cullMode          uint32
	meshInput, depthTest, depthWrite, wireframe, shadowBias bool
	blendMode                                               gfx3d.BlendMode
}

type descData3D struct {
	bufs  [5]bufRange // non-zero buf -> bindings 0..4
	views [13]uintptr // non-zero view -> bindings 10..22
	samps [10]uintptr // non-zero samp -> bindings 24..33
}

// gfx3dState implements gfx3d.Driver on a single Vulkan Renderer.
type gfx3dState struct {
	r   *Renderer
	eng *gfx3d.Engine
	dst *canvasTexture

	mods       [gfx3d.NumBuiltinShaders]vkShaderMod
	setLayout  uintptr
	pipeLayout uintptr
	pipes      map[vkPipe3DKey]uintptr

	matSamps                          [9][2]uintptr
	sampShadowCmp, sampClamp, sampIBL uintptr
	whiteTex, flatNormalTex, brdf     *vkImage

	rtMSAA                   uint32
	colorMSAA, colorResolved *vkImage
	depthImg                 *vkImage
	postImg                  [5]*vkImage // indexed by gfx3d.TargetKind
	shadowDepth, vsmDepth    *vkImage
	vsm                      [2]*vkImage

	// Active frame & pass state
	instBuf, frameCurPipe, frameCurIB uintptr
	instBaseOff                       uint64
	frameBuf, lightsBuf, defMatBuf    bufRange
	baseDesc                          descData3D
	fastShadowSet                     uintptr
	passColorFmt                      uint32
	inRenderPass                      bool

	descWrites [28]writeDescriptorSet
	descBufs   [5]descriptorBufferInfo
	descImgs   [13]descriptorImageInfo
	descSamps  [10]descriptorImageInfo
}

func (r *Renderer) ensure3D() (*gfx3dState, error) {
	if r.g3d != nil {
		return r.g3d, nil
	}
	g := &gfx3dState{r: r, pipes: map[vkPipe3DKey]uintptr{}}
	g.eng = gfx3d.NewEngine(g)
	if err := g.init(); err != nil {
		g.release()
		return nil, err
	}
	r.g3d = g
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

func (g *gfx3dState) makeShaderMod(spv []byte, entry string) (vkShaderMod, error) {
	mod, err := g.r.d.shaderModule(words(spv))
	if err != nil {
		return vkShaderMod{}, err
	}
	return vkShaderMod{mod: mod, entry: cstr(entry)}, nil
}

func (g *gfx3dState) destroyShaderMod(sm *vkShaderMod) {
	if sm.mod != 0 {
		call(g.r.d.vk.destroyShaderModule, g.r.d.dev, sm.mod, 0)
		sm.mod = 0
	}
}

func (g *gfx3dState) makeSampler(sci samplerCreateInfo) (uintptr, error) {
	var s uintptr
	if err := check("vkCreateSampler(3d)", call(g.r.d.vk.createSampler, g.r.d.dev, uintptr(unsafe.Pointer(&sci)), 0, uintptr(unsafe.Pointer(&s)))); err != nil {
		return 0, err
	}
	return s, nil
}

func (g *gfx3dState) init() error {
	r, d := g.r, g.r.d
	code, err := builtinShaders3DSPV()
	if err != nil {
		return err
	}
	for i, sp := range gfx3d.BuiltinShaders {
		if g.mods[i], err = g.makeShaderMod(code[i], "main"); err != nil {
			return fmt.Errorf("vulkan gfx3d: module %s: %w", sp.Entry, err)
		}
	}

	const vf = shaderStageVertex | shaderStageFragment
	var bindings [28]descriptorSetLayoutBinding
	for i := uint32(0); i < 5; i++ {
		bindings[i] = descriptorSetLayoutBinding{binding: i, descriptorType: descriptorUniformBuffer, count: 1, stages: vf}
	}
	for i := uint32(0); i < 13; i++ {
		bindings[5+i] = descriptorSetLayoutBinding{binding: 10 + i, descriptorType: descriptorSampledImage, count: 1, stages: vf}
	}
	for i := uint32(0); i < 10; i++ {
		bindings[18+i] = descriptorSetLayoutBinding{binding: 24 + i, descriptorType: descriptorSampler, count: 1, stages: vf}
	}
	slci := descriptorSetLayoutCreateInfo{sType: stDescriptorSetLayoutCreateInfo, bindingCount: uint32(len(bindings)), bindings: unsafe.Pointer(&bindings[0])}
	if err := check("vkCreateDescriptorSetLayout(3d)", call(d.vk.createDescriptorSetLayout, d.dev, uintptr(unsafe.Pointer(&slci)), 0, uintptr(unsafe.Pointer(&g.setLayout)))); err != nil {
		return err
	}
	plci := pipelineLayoutCreateInfo{sType: stPipelineLayoutCreateInfo, setCount: 1, sets: unsafe.Pointer(&g.setLayout)}
	if err := check("vkCreatePipelineLayout(3d)", call(d.vk.createPipelineLayout, d.dev, uintptr(unsafe.Pointer(&plci)), 0, uintptr(unsafe.Pointer(&g.pipeLayout)))); err != nil {
		return err
	}

	addrs := [3]uint32{samplerAddressClampToEdge, samplerAddressRepeat, samplerAddressMirroredRepeat}
	for ws := range 3 {
		for wt := range 3 {
			for near := range 2 {
				sci := samplerCreateInfo{
					sType: stSamplerCreateInfo, magFilter: filterLinear, minFilter: filterLinear, mipmapMode: mipmapModeLinear,
					addressU: addrs[ws], addressV: addrs[wt], addrW: samplerAddressClampToEdge, maxLod: 1000,
				}
				if near == 1 {
					sci.magFilter, sci.minFilter, sci.mipmapMode = filterNearest, filterNearest, mipmapModeNearest
				} else if d.anisotropy {
					sci.anisotropy, sci.maxAnisotropy = 1, 8
				}
				if g.matSamps[ws*3+wt][near], err = g.makeSampler(sci); err != nil {
					return err
				}
			}
		}
	}
	if g.sampShadowCmp, err = g.makeSampler(samplerCreateInfo{
		sType: stSamplerCreateInfo, magFilter: filterLinear, minFilter: filterLinear, mipmapMode: mipmapModeNearest,
		addressU: samplerAddressClampToBorder, addressV: samplerAddressClampToBorder, addrW: samplerAddressClampToBorder,
		compare: 1, compareOp: compareOpLessOrEqual, maxLod: 1000, borderColor: borderColorFloatOpaqueWhite,
	}); err != nil {
		return err
	}
	if g.sampClamp, err = g.makeSampler(samplerCreateInfo{
		sType: stSamplerCreateInfo, magFilter: filterLinear, minFilter: filterLinear, mipmapMode: mipmapModeLinear,
		addressU: samplerAddressClampToEdge, addressV: samplerAddressClampToEdge, addrW: samplerAddressClampToEdge, maxLod: 1000,
	}); err != nil {
		return err
	}
	if g.sampIBL, err = g.makeSampler(samplerCreateInfo{
		sType: stSamplerCreateInfo, magFilter: filterLinear, minFilter: filterLinear, mipmapMode: mipmapModeLinear,
		addressU: samplerAddressRepeat, addressV: samplerAddressClampToEdge, addrW: samplerAddressClampToEdge, maxLod: 1000,
	}); err != nil {
		return err
	}

	upload1x1 := func(pix []byte) (*vkImage, error) {
		im, err := r.newImage(1, 1, formatR8G8B8A8Unorm, imageUsageSampled|imageUsageTransferDst)
		if err != nil {
			return nil, err
		}
		if err := r.uploadImage(im, pix, 4, 4, []rectXYWH{{w: 1, h: 1}}); err != nil {
			r.destroyImage(im)
			return nil, err
		}
		return im, nil
	}
	if g.whiteTex, err = upload1x1([]byte{255, 255, 255, 255}); err != nil {
		return err
	}
	g.flatNormalTex, err = upload1x1([]byte{128, 128, 255, 255})
	return err
}

func (g *gfx3dState) dropBuf(buf uintptr, al allocation) {
	if buf == 0 && al.mem == 0 {
		return
	}
	r := g.r
	i := r.inUse
	if !r.recording {
		i = (r.slot + ringSize - 1) % ringSize
		if !r.slots[i].busy {
			if buf != 0 {
				call(r.d.vk.destroyBuffer, r.d.dev, buf, 0)
			}
			r.mem.free(al)
			return
		}
	}
	r.slots[i].bufGarbage = append(r.slots[i].bufGarbage, vkBufAlloc{buf: buf, al: al})
}

func (g *gfx3dState) release() {
	if g == nil {
		return
	}
	r, d := g.r, g.r.d
	g.eng.Release()
	for _, p := range g.pipes {
		if p != 0 {
			call(d.vk.destroyPipeline, d.dev, p, 0)
		}
	}
	g.pipes = nil
	for _, im := range [...]*vkImage{
		g.brdf, g.whiteTex, g.flatNormalTex,
		g.colorMSAA, g.colorResolved, g.depthImg,
		g.shadowDepth, g.vsm[0], g.vsm[1], g.vsmDepth,
	} {
		r.destroyImage(im)
	}
	for i := range g.postImg {
		r.destroyImage(g.postImg[i])
		g.postImg[i] = nil
	}
	for i := range g.matSamps {
		for j := range 2 {
			if g.matSamps[i][j] != 0 {
				call(d.vk.destroySampler, d.dev, g.matSamps[i][j], 0)
			}
		}
	}
	for _, s := range [3]uintptr{g.sampShadowCmp, g.sampClamp, g.sampIBL} {
		if s != 0 {
			call(d.vk.destroySampler, d.dev, s, 0)
		}
	}
	if g.pipeLayout != 0 {
		call(d.vk.destroyPipelineLayout, d.dev, g.pipeLayout, 0)
	}
	if g.setLayout != 0 {
		call(d.vk.destroyDescriptorSetLayout, d.dev, g.setLayout, 0)
	}
	for i := range g.mods {
		g.destroyShaderMod(&g.mods[i])
	}
}

func (g *gfx3dState) writeDescSet(d3 *descData3D) (uintptr, error) {
	s := &g.r.slots[g.r.inUse]
	sizes := [3]descriptorPoolSize{
		{descriptorUniformBuffer, 5 * 256},
		{descriptorSampledImage, 13 * 256},
		{descriptorSampler, 10 * 256},
	}
	set, err := g.r.allocDescSetFrom(&s.descPools3D, &s.descPool3D, g.setLayout, sizes[:])
	if err != nil {
		return 0, err
	}
	nw := 0
	for i, b := range d3.bufs {
		if b.buf == 0 {
			continue
		}
		g.descBufs[i] = descriptorBufferInfo{buffer: b.buf, offset: b.off, rangE: b.size}
		g.descWrites[nw] = writeDescriptorSet{sType: stWriteDescriptorSet, set: set, binding: uint32(i), count: 1, descriptorType: descriptorUniformBuffer, buffer: unsafe.Pointer(&g.descBufs[i])}
		nw++
	}
	for i, v := range d3.views {
		if v == 0 {
			continue
		}
		g.descImgs[i] = descriptorImageInfo{view: v, layout: layoutShaderRead}
		g.descWrites[nw] = writeDescriptorSet{sType: stWriteDescriptorSet, set: set, binding: uint32(10 + i), count: 1, descriptorType: descriptorSampledImage, image: unsafe.Pointer(&g.descImgs[i])}
		nw++
	}
	for i, samp := range d3.samps {
		if samp == 0 {
			continue
		}
		g.descSamps[i] = descriptorImageInfo{sampler: samp}
		g.descWrites[nw] = writeDescriptorSet{sType: stWriteDescriptorSet, set: set, binding: uint32(24 + i), count: 1, descriptorType: descriptorSampler, image: unsafe.Pointer(&g.descSamps[i])}
		nw++
	}
	if nw > 0 {
		call(g.r.d.vk.updateDescriptorSets, g.r.d.dev, uintptr(nw), uintptr(unsafe.Pointer(&g.descWrites[0])), 0, 0)
	}
	return set, nil
}

func (g *gfx3dState) pipe3D(key vkPipe3DKey, vs, ps vkShaderMod) (uintptr, error) {
	if key.wireframe && !g.r.d.wireframe {
		key.wireframe = false
	}
	if key.samples == 0 {
		key.samples = sampleCount1
	}
	if p := g.pipes[key]; p != 0 {
		return p, nil
	}
	var stages [2]pipelineShaderStageCreateInfo
	stageCount := uint32(1)
	stages[0] = pipelineShaderStageCreateInfo{sType: stPipelineShaderStageCreateInfo, stage: shaderStageVertex, module: vs.mod, name: vs.entry}
	if ps.mod != 0 {
		stages[1] = pipelineShaderStageCreateInfo{sType: stPipelineShaderStageCreateInfo, stage: shaderStageFragment, module: ps.mod, name: ps.entry}
		stageCount = 2
	}
	vi := pipelineVertexInputStateCreateInfo{sType: stPipelineVertexInputStateInfo}
	var bindings [2]vertexInputBindingDescription
	var attrs [10]vertexInputAttributeDescription
	topo := uint32(topologyTriangleStrip)
	if key.meshInput {
		topo = topologyTriangleList
		bindings = [2]vertexInputBindingDescription{
			{binding: 0, stride: uint32(unsafe.Sizeof(gpuVertex3D{})), inputRate: vertexInputRateVertex},
			{binding: 1, stride: uint32(unsafe.Sizeof(scene3d.Instance{})), inputRate: vertexInputRateInstance},
		}
		attrs = [10]vertexInputAttributeDescription{
			{0, 0, formatR32G32B32Float, 0}, {1, 0, formatR32G32B32Float, 12}, {2, 0, formatR32G32Float, 24},
			{3, 1, formatR32G32B32A32Float, 0}, {4, 1, formatR32G32B32A32Float, 16}, {5, 1, formatR32G32B32A32Float, 32},
			{6, 1, formatR32G32B32A32Float, 48}, {7, 1, formatR32G32B32A32Float, 64}, {8, 1, formatR32G32B32A32Float, 80},
			{9, 0, formatR32G32B32A32Float, 32},
		}
		vi.bindingCount, vi.bindings = uint32(len(bindings)), unsafe.Pointer(&bindings[0])
		vi.attributeCount, vi.attributes = uint32(len(attrs)), unsafe.Pointer(&attrs[0])
	}
	ia := pipelineInputAssemblyStateCreateInfo{sType: stPipelineInputAssemblyStateInfo, topology: topo}
	vp := pipelineViewportStateCreateInfo{sType: stPipelineViewportStateInfo, viewportCount: 1, scissorCount: 1}
	polyMode := uint32(polygonModeFill)
	if key.wireframe {
		polyMode = polygonModeLine
	}
	rs := pipelineRasterizationStateCreateInfo{sType: stPipelineRasterizationStateInfo, polygonMode: polyMode, cullMode: key.cullMode, frontFace: frontFaceCounterClockwise, lineWidth: 1}
	if key.shadowBias {
		rs.depthBias, rs.depthBiasConstant, rs.slope = 1, 4.0, 1.5
	}
	ms := pipelineMultisampleStateCreateInfo{sType: stPipelineMultisampleStateInfo, samples: key.samples}
	depthOp := key.depthOp
	if depthOp == 0 {
		depthOp = compareOpLessOrEqual
	}
	dss := pipelineDepthStencilStateCreateInfo{sType: stPipelineDepthStencilStateInfo, depthCompareOp: depthOp}
	if key.depthTest {
		dss.depthTestEnable = 1
	}
	if key.depthWrite {
		dss.depthWriteEnable = 1
	}
	blendAtt := pipelineColorBlendAttachmentState{writeMask: colorComponentAll}
	switch key.blendMode {
	case gfx3d.BlendAlpha:
		blendAtt.enable, blendAtt.srcColor, blendAtt.dstColor, blendAtt.srcAlpha, blendAtt.dstAlpha = 1, blendSrcAlpha, blendOneMinusSrcAlpha, blendOne, blendOneMinusSrcAlpha
	case gfx3d.BlendAdditive:
		blendAtt.enable, blendAtt.srcColor, blendAtt.dstColor, blendAtt.srcAlpha, blendAtt.dstAlpha = 1, blendSrcAlpha, blendOne, blendOne, blendOne
	case gfx3d.BlendMultiply:
		blendAtt.enable, blendAtt.srcColor, blendAtt.dstColor, blendAtt.srcAlpha, blendAtt.dstAlpha = 1, blendDstColor, blendOneMinusSrcAlpha, blendOne, blendOneMinusSrcAlpha
	}
	cb := pipelineColorBlendStateCreateInfo{sType: stPipelineColorBlendStateInfo}
	rendering := pipelineRenderingCreateInfo{sType: stPipelineRenderingCreateInfo, depthFormat: key.depthFmt}
	colorFmt := key.colorFmt
	if colorFmt != 0 {
		cb.attachmentCount, cb.attachments = 1, unsafe.Pointer(&blendAtt)
		rendering.colorCount, rendering.colorFormats = 1, unsafe.Pointer(&colorFmt)
	}
	dyn := [2]uint32{dynamicViewport, dynamicScissor}
	ds := pipelineDynamicStateCreateInfo{sType: stPipelineDynamicStateInfo, count: 2, states: unsafe.Pointer(&dyn[0])}
	ci := graphicsPipelineCreateInfo{
		sType: stGraphicsPipelineCreateInfo, next: unsafe.Pointer(&rendering),
		stageCount: stageCount, stages: unsafe.Pointer(&stages[0]),
		vertexInput: unsafe.Pointer(&vi), inputAssembly: unsafe.Pointer(&ia), viewport: unsafe.Pointer(&vp),
		rasterization: unsafe.Pointer(&rs), multisample: unsafe.Pointer(&ms), depthStencil: unsafe.Pointer(&dss),
		colorBlend: unsafe.Pointer(&cb), dynamic: unsafe.Pointer(&ds), layout: g.pipeLayout, basePipelineIx: -1,
	}
	var p uintptr
	if err := check("vkCreateGraphicsPipelines(3d)", call(g.r.d.vk.createGraphicsPipelines, g.r.d.dev, g.r.d.cache, 1, uintptr(unsafe.Pointer(&ci)), 0, uintptr(unsafe.Pointer(&p)))); err != nil {
		return 0, err
	}
	g.pipes[key] = p
	g.r.d.mu.Lock()
	g.r.d.cacheSaveDirty = true
	g.r.d.mu.Unlock()
	return p, nil
}

func (g *gfx3dState) setViewport(w, h int) {
	r, vk := g.r, &g.r.d.vk
	r.scratch.viewport = viewport{x: 0, y: float32(h), w: float32(w), h: -float32(h), minDepth: 0, maxDepth: 1}
	call(vk.cmdSetViewport, r.cb, 0, 1, uintptr(unsafe.Pointer(&r.scratch.viewport)))
	r.scratch.scissor = rect2D{w: uint32(w), h: uint32(h)}
	call(vk.cmdSetScissor, r.cb, 0, 1, uintptr(unsafe.Pointer(&r.scratch.scissor)))
}

func (g *gfx3dState) runFSPass(ps vkShaderMod, dstView uintptr, dstFmt uint32, w, h int, d3 *descData3D) error {
	r, vk := g.r, &g.r.d.vk
	pipe, err := g.pipe3D(vkPipe3DKey{vsMod: g.mods[gfx3d.ShaderFSVS].mod, psMod: ps.mod, colorFmt: dstFmt, samples: sampleCount1, cullMode: cullNone}, g.mods[gfx3d.ShaderFSVS], ps)
	if err != nil {
		return err
	}
	var set uintptr
	if d3 != nil {
		if set, err = g.writeDescSet(d3); err != nil {
			return err
		}
	}
	r.scratch.color = renderingAttachmentInfo{sType: stRenderingAttachmentInfo, view: dstView, layout: layoutColor, loadOp: loadOpDontCare, storeOp: storeOpStore}
	r.scratch.rendering = renderingInfo{sType: stRenderingInfo, area: rect2D{w: uint32(w), h: uint32(h)}, layerCount: 1, colorCount: 1, colors: unsafe.Pointer(&r.scratch.color)}
	call(vk.cmdBeginRendering, r.cb, uintptr(unsafe.Pointer(&r.scratch.rendering)))
	g.setViewport(w, h)
	call(vk.cmdBindPipeline, r.cb, pipelineBindGraphics, pipe)
	if set != 0 {
		r.scratch.sets[0] = set
		call(vk.cmdBindDescriptorSets, r.cb, pipelineBindGraphics, g.pipeLayout, 0, 1, uintptr(unsafe.Pointer(&r.scratch.sets[0])), 0, 0)
	}
	call(vk.cmdDraw, r.cb, 4, 1, 0, 0)
	call(vk.cmdEndRendering, r.cb)
	return nil
}

func (g *gfx3dState) newDeviceBuffer(srcBuf uintptr, srcOff, size uint64, usage uint32) (uintptr, allocation, error) {
	r, d := g.r, g.r.d
	ci := bufferCreateInfo{sType: stBufferCreateInfo, size: size, usage: usage | bufferUsageTransferDst}
	var buf uintptr
	if err := check("vkCreateBuffer(3d)", call(d.vk.createBuffer, d.dev, uintptr(unsafe.Pointer(&ci)), 0, uintptr(unsafe.Pointer(&buf)))); err != nil {
		return 0, allocation{}, err
	}
	var req memoryRequirements
	call(d.vk.getBufferMemoryRequirements, d.dev, buf, uintptr(unsafe.Pointer(&req)))
	al, err := r.mem.alloc(req, memoryDeviceLocal, 0, false, nil)
	if err != nil {
		call(d.vk.destroyBuffer, d.dev, buf, 0)
		return 0, allocation{}, err
	}
	if err := check("vkBindBufferMemory(3d)", call(d.vk.bindBufferMemory, d.dev, buf, al.mem, uintptr(al.offset))); err != nil {
		call(d.vk.destroyBuffer, d.dev, buf, 0)
		r.mem.free(al)
		return 0, allocation{}, err
	}
	cp := bufferCopy{srcOffset: srcOff, size: size}
	call(d.vk.cmdCopyBuffer, r.cb, srcBuf, buf, 1, uintptr(unsafe.Pointer(&cp)))
	mb := memoryBarrier{sType: stMemoryBarrier, src: accessTransferWrite, dst: accessMemoryRead}
	call(d.vk.cmdPipelineBarrier, r.cb, stageTransfer, stageAll, 0, 1, uintptr(unsafe.Pointer(&mb)), 0, 0, 0, 0)
	g.eng.NoteBuf()
	return buf, al, nil
}

func (g *gfx3dState) uploadIndices(indices []uint32) (uintptr, allocation, error) {
	iBytes := len(indices) * 4
	srcBuf, srcOff, raw, err := g.r.upload(iBytes)
	if err != nil {
		return 0, allocation{}, err
	}
	copy(raw, unsafe.Slice((*byte)(unsafe.Pointer(&indices[0])), iBytes))
	return g.newDeviceBuffer(srcBuf, srcOff, uint64(iBytes), bufferUsageIndex)
}

func fillGPUVertices3D(vRaw []byte, src []scene3d.Vertex, tangents [][4]float32, hasTan bool) {
	verts := unsafe.Slice((*gpuVertex3D)(unsafe.Pointer(&vRaw[0])), len(src))
	for i, v := range src {
		t := [4]float32{1, 0, 0, 1}
		if hasTan {
			t = tangents[i]
		}
		verts[i] = gpuVertex3D{Pos: v.Pos, Normal: v.Normal, UV: v.UV, Tangent: t}
	}
}

// ---------- gfx3d.Driver Implementation ----------

func (g *gfx3dState) SupportsMSAA(samples int) bool {
	return g.r.d.msaaMask&uint32(samples) != 0
}

func (g *gfx3dState) PreuploadTextures(s3 *scene.Scene3D) error {
	g.r.buildErr = nil
	s3.EachImage(func(img *scene.Image) {
		if g.r.buildErr == nil {
			g.r.imageTexture(img)
		}
	})
	err := g.r.buildErr
	g.r.buildErr = nil
	return err
}

func (g *gfx3dState) EnsureMainRT(w, h, msaa int) error {
	r := g.r
	r.drop(g.colorMSAA)
	r.drop(g.colorResolved)
	r.drop(g.depthImg)
	g.colorMSAA, g.colorResolved, g.depthImg = nil, nil, nil
	sc := uint32(msaa)
	im, err := r.newImageEx(w, h, 1, sc, formatR16G16B16A16Float, imageUsageColor|imageUsageSampled, aspectColor)
	if err != nil {
		return err
	}
	g.eng.NoteTex()
	if sc > sampleCount1 {
		g.colorMSAA = im
	} else {
		g.colorResolved = im
	}
	dim, err := r.newImageEx(w, h, 1, sc, r.d.depthFmt, imageUsageDepthStencil, aspectDepth)
	if err != nil {
		return err
	}
	g.depthImg = dim
	g.eng.NoteTex()
	g.rtMSAA = sc
	return nil
}

func (g *gfx3dState) EnsurePostRT(kind gfx3d.TargetKind, w, h int) error {
	g.r.drop(g.postImg[kind])
	g.postImg[kind] = nil
	im, err := g.r.newImage(w, h, formatB8G8R8A8Unorm, imageUsageColor|imageUsageSampled)
	if err != nil {
		return err
	}
	g.postImg[kind] = im
	g.eng.NoteTex()
	return nil
}

func (g *gfx3dState) EnsureShadowRT(size int, kind scene3d.ShadowType) error {
	r := g.r
	r.drop(g.shadowDepth)
	r.drop(g.vsm[0])
	r.drop(g.vsm[1])
	r.drop(g.vsmDepth)
	g.shadowDepth, g.vsm[0], g.vsm[1], g.vsmDepth = nil, nil, nil, nil
	var err error
	switch kind {
	case scene3d.ShadowPCF:
		if g.shadowDepth, err = r.newImageEx(size, size, 1, sampleCount1, r.d.depthFmt, imageUsageDepthStencil|imageUsageSampled, aspectDepth); err != nil {
			return err
		}
		g.eng.NoteTex()
	case scene3d.ShadowVSM:
		for i := range g.vsm {
			if g.vsm[i], err = r.newImage(size, size, formatR32G32Float, imageUsageColor|imageUsageSampled); err != nil {
				return err
			}
			g.eng.NoteTex()
		}
		if g.vsmDepth, err = r.newImageEx(size, size, 1, sampleCount1, r.d.depthFmt, imageUsageDepthStencil, aspectDepth); err != nil {
			return err
		}
		g.eng.NoteTex()
	}
	return nil
}

func (g *gfx3dState) UploadStaticMesh(mesh *scene3d.Mesh) (any, error) {
	hasTan := len(mesh.Tangents) == len(mesh.Vertices) && len(mesh.Tangents) > 0
	vBytes := len(mesh.Vertices) * int(unsafe.Sizeof(gpuVertex3D{}))
	vSrcBuf, vSrcOff, vRaw, err := g.r.upload(vBytes)
	if err != nil {
		return nil, err
	}
	fillGPUVertices3D(vRaw, mesh.Vertices, mesh.Tangents, hasTan)
	vb, vbAl, err := g.newDeviceBuffer(vSrcBuf, vSrcOff, uint64(vBytes), bufferUsageVertex)
	if err != nil {
		return nil, err
	}
	ib, ibAl, err := g.uploadIndices(mesh.Indices)
	if err != nil {
		g.dropBuf(vb, vbAl)
		return nil, err
	}
	return &vkMesh3D{vb: vb, vbAl: vbAl, ib: ib, ibAl: ibAl, indexCount: uint32(len(mesh.Indices)), hasTangent: hasTan}, nil
}

func (g *gfx3dState) UploadDynamicMesh(prev any, mesh *scene3d.Mesh, _ bool) (any, error) {
	gm, _ := prev.(*vkMesh3D)
	if gm == nil {
		gm = &vkMesh3D{isDyn: true}
	}
	hasTan := len(mesh.Tangents) == len(mesh.Vertices) && len(mesh.Tangents) > 0
	vBytes := len(mesh.Vertices) * int(unsafe.Sizeof(gpuVertex3D{}))
	vSrcBuf, vSrcOff, vRaw, err := g.r.upload(vBytes)
	if err != nil {
		return gm, err
	}
	fillGPUVertices3D(vRaw, mesh.Vertices, mesh.Tangents, hasTan)
	gm.vb, gm.vbOff, gm.hasTangent = vSrcBuf, vSrcOff, hasTan
	if nIdx := uint32(len(mesh.Indices)); gm.ib == 0 || gm.indexCount != nIdx {
		g.dropBuf(gm.ib, gm.ibAl)
		gm.ib, gm.ibAl = 0, allocation{}
		if gm.ib, gm.ibAl, err = g.uploadIndices(mesh.Indices); err != nil {
			return gm, err
		}
		gm.indexCount = nIdx
	}
	return gm, nil
}

func (g *gfx3dState) FreeMesh(h any, dynamic bool) {
	gm, _ := h.(*vkMesh3D)
	if gm == nil {
		return
	}
	if !dynamic {
		g.dropBuf(gm.vb, gm.vbAl)
	}
	g.dropBuf(gm.ib, gm.ibAl)
}

func (g *gfx3dState) CreateCustomShader(sh *scene3d.Shader) (any, error) {
	gs := &vkShader3D{}
	compileMod := func(src, entry string, stage, lang int32, dst *vkShaderMod) error {
		spv, err := compileCachedSPV3D(src, entry, stage, lang)
		if err != nil {
			return err
		}
		*dst, err = g.makeShaderMod(spv, entry)
		return err
	}
	cleanup := func(err error) (any, error) {
		g.destroyShaderMod(&gs.vsMain)
		g.destroyShaderMod(&gs.vsShadow)
		g.destroyShaderMod(&gs.psMain)
		return nil, err
	}
	if sh.HasDisplace {
		if sh.GLSLDisplace != "" {
			if err := compileMod(gfx3d.BuildCustomGLSLVSSource(sh, false), "main", shadercStageVertex, shadercLangGLSL, &gs.vsMain); err != nil {
				return cleanup(err)
			}
			if err := compileMod(gfx3d.BuildCustomGLSLVSSource(sh, true), "main", shadercStageVertex, shadercLangGLSL, &gs.vsShadow); err != nil {
				return cleanup(err)
			}
		} else {
			vsSrc := gfx3d.BuildCustomVSSource(sh)
			if err := compileMod(vsSrc, "vs3d_custom", shadercStageVertex, shadercLangHLSL, &gs.vsMain); err != nil {
				return cleanup(err)
			}
			if err := compileMod(vsSrc, "vs3d_custom_shadow", shadercStageVertex, shadercLangHLSL, &gs.vsShadow); err != nil {
				return cleanup(err)
			}
		}
	}
	if sh.HasSurface {
		if sh.GLSLSurface != "" {
			if err := compileMod(gfx3d.BuildCustomGLSLPSSource(sh, false, false), "main", shadercStageFragment, shadercLangGLSL, &gs.psMain); err != nil {
				return cleanup(err)
			}
		} else {
			if err := compileMod(gfx3d.BuildCustomPSSource(sh, false), "ps3d_custom", shadercStageFragment, shadercLangHLSL, &gs.psMain); err != nil {
				return cleanup(err)
			}
		}
	}
	return gs, nil
}

func (g *gfx3dState) EnsureCustomShadowPS(h any, sh *scene3d.Shader, isVSM bool) error {
	gs, _ := h.(*vkShader3D)
	if gs == nil || !sh.HasSurface {
		return nil
	}
	dst := &gs.psShadowPCF
	if isVSM {
		dst = &gs.psShadowVSM
	}
	if dst.mod != 0 {
		return nil
	}
	var src, entry string
	var lang int32
	if sh.GLSLSurface != "" {
		src, entry, lang = gfx3d.BuildCustomGLSLPSSource(sh, true, isVSM), "main", shadercLangGLSL
	} else {
		entry = "ps3d_custom_shadow_pcf"
		if isVSM {
			entry = "ps3d_custom_shadow_vsm"
		}
		src, lang = gfx3d.BuildCustomPSSource(sh, true), shadercLangHLSL
	}
	spv, err := compileCachedSPV3D(src, entry, shadercStageFragment, lang)
	if err != nil {
		return err
	}
	*dst, err = g.makeShaderMod(spv, entry)
	return err
}

func (g *gfx3dState) FreeCustomShader(h any) {
	gs, _ := h.(*vkShader3D)
	if gs == nil {
		return
	}
	for pk, p := range g.pipes {
		if (gs.vsMain.mod != 0 && pk.vsMod == gs.vsMain.mod) || (gs.vsShadow.mod != 0 && pk.vsMod == gs.vsShadow.mod) ||
			(gs.psMain.mod != 0 && pk.psMod == gs.psMain.mod) || (gs.psShadowPCF.mod != 0 && pk.psMod == gs.psShadowPCF.mod) ||
			(gs.psShadowVSM.mod != 0 && pk.psMod == gs.psShadowVSM.mod) {
			if p != 0 {
				call(g.r.d.vk.destroyPipeline, g.r.d.dev, p, 0)
			}
			delete(g.pipes, pk)
		}
	}
	for _, sm := range [5]*vkShaderMod{&gs.vsMain, &gs.vsShadow, &gs.psMain, &gs.psShadowPCF, &gs.psShadowVSM} {
		g.destroyShaderMod(sm)
	}
}

func (g *gfx3dState) BuildIBL(env *scene3d.EnvMap, needBRDF bool) (any, error) {
	r := g.r
	if needBRDF && g.brdf == nil {
		im, err := r.newImage(gfx3d.IBLBRDFSize, gfx3d.IBLBRDFSize, formatR16G16Float, imageUsageColor|imageUsageSampled)
		if err != nil {
			return nil, err
		}
		g.eng.NoteTex()
		r.barrier(im, layoutColor)
		if err := g.runFSPass(g.mods[gfx3d.ShaderBRDFLUTPS], im.view, formatR16G16Float, gfx3d.IBLBRDFSize, gfx3d.IBLBRDFSize, nil); err != nil {
			r.destroyImage(im)
			return nil, err
		}
		r.barrier(im, layoutShaderRead)
		g.brdf = im
	}

	src, err := r.newImage(env.W, env.H, formatR32G32B32A32Float, imageUsageSampled|imageUsageTransferDst)
	if err != nil {
		return nil, err
	}
	defer r.drop(src)
	srcBytes := unsafe.Slice((*byte)(unsafe.Pointer(&env.RGBA32F[0])), env.W*env.H*16)
	if err := r.uploadImage(src, srcBytes, env.W*16, 16, []rectXYWH{{w: env.W, h: env.H}}); err != nil {
		return nil, err
	}

	irr, err := r.newImage(gfx3d.IBLIrradianceW, gfx3d.IBLIrradianceH, formatR16G16B16A16Float, imageUsageColor|imageUsageSampled)
	if err != nil {
		return nil, err
	}
	g.eng.NoteTex()
	pf, err := r.newImageEx(gfx3d.IBLPrefilterW, gfx3d.IBLPrefilterH, gfx3d.IBLPrefilterMips, sampleCount1, formatR16G16B16A16Float, imageUsageColor|imageUsageSampled, aspectColor)
	if err != nil {
		r.drop(irr)
		return nil, err
	}
	g.eng.NoteTex()

	var d3 descData3D
	d3.views[0] = src.view
	d3.samps[3] = g.sampIBL
	r.barrier(irr, layoutColor)
	if err := g.runFSPass(g.mods[gfx3d.ShaderIBLIrradiancePS], irr.view, formatR16G16B16A16Float, gfx3d.IBLIrradianceW, gfx3d.IBLIrradianceH, &d3); err != nil {
		r.drop(irr)
		r.drop(pf)
		return nil, err
	}
	r.barrier(irr, layoutShaderRead)

	r.barrier(pf, layoutColor)
	s := &r.slots[r.inUse]
	for mip := range gfx3d.IBLPrefilterMips {
		mw, mh := max(gfx3d.IBLPrefilterW>>mip, 1), max(gfx3d.IBLPrefilterH>>mip, 1)
		vci := imageViewCreateInfo{
			sType: stImageViewCreateInfo, image: pf.img, viewType: imageViewType2D, format: formatR16G16B16A16Float,
			subresourceRange: subresourceRange{aspect: aspectColor, baseMip: uint32(mip), levels: 1, layers: 1},
		}
		var mipView uintptr
		if err := check("vkCreateImageView(iblMip)", call(r.d.vk.createImageView, r.d.dev, uintptr(unsafe.Pointer(&vci)), 0, uintptr(unsafe.Pointer(&mipView)))); err != nil {
			r.drop(irr)
			r.drop(pf)
			return nil, err
		}
		s.viewGarbage = append(s.viewGarbage, mipView)
		cb := gfx3d.CBExtra{Params: [4]float32{float32(mip) / float32(gfx3d.IBLPrefilterMips-1), 0, 0, 0}}
		if d3.bufs[3], err = r.uploadSlice(unsafe.Pointer(&cb), int(unsafe.Sizeof(cb))); err != nil {
			r.drop(irr)
			r.drop(pf)
			return nil, err
		}
		if err := g.runFSPass(g.mods[gfx3d.ShaderIBLPrefilterPS], mipView, formatR16G16B16A16Float, mw, mh, &d3); err != nil {
			r.drop(irr)
			r.drop(pf)
			return nil, err
		}
	}
	r.barrier(pf, layoutShaderRead)
	return &vkIBL3D{irradiance: irr, prefilter: pf}, nil
}

func (g *gfx3dState) FreeIBL(h any) {
	if ibl, _ := h.(*vkIBL3D); ibl != nil {
		g.r.drop(ibl.irradiance)
		g.r.drop(ibl.prefilter)
	}
}

func (g *gfx3dState) UploadInstances(total int, write func(dst []scene3d.Instance)) error {
	if total == 0 {
		g.instBuf, g.instBaseOff = 0, 0
		return nil
	}
	const instSize = int(unsafe.Sizeof(scene3d.Instance{}))
	buf, off, raw, err := g.r.upload(total * instSize)
	if err != nil {
		return err
	}
	write(unsafe.Slice((*scene3d.Instance)(unsafe.Pointer(&raw[0])), total))
	g.instBuf, g.instBaseOff = buf, off
	return nil
}

func (g *gfx3dState) BeginFrame(frame *gfx3d.CBFrame, lights *gfx3d.CBLights) error {
	var err error
	if g.frameBuf, err = g.r.uploadSlice(unsafe.Pointer(frame), int(unsafe.Sizeof(*frame))); err != nil {
		return err
	}
	if g.lightsBuf, err = g.r.uploadSlice(unsafe.Pointer(lights), int(unsafe.Sizeof(*lights))); err != nil {
		return err
	}
	var zeroMat gfx3d.CBMaterial
	g.defMatBuf, err = g.r.uploadSlice(unsafe.Pointer(&zeroMat), int(unsafe.Sizeof(zeroMat)))
	return err
}

func (g *gfx3dState) EndFrame() {}

func (g *gfx3dState) BeginPass(kind gfx3d.PassKind, w, h int, clearLinear [4]float32, shadowType scene3d.ShadowType, shadowActive bool, iblHandle any) error {
	r, vk := g.r, &g.r.d.vk
	g.frameCurPipe, g.frameCurIB, g.fastShadowSet = 0, 0, 0

	var depthView uintptr
	var hasColor bool
	if kind != gfx3d.PassForward {
		g.passColorFmt = 0
		if kind == gfx3d.PassShadowVSM {
			g.passColorFmt = formatR32G32Float
			r.barrierAlways(g.vsm[0], layoutColor)
			r.barrierAlways(g.vsmDepth, layoutDepthStencil)
			depthView, hasColor = g.vsmDepth.view, true
			r.scratch.color = renderingAttachmentInfo{sType: stRenderingAttachmentInfo, view: g.vsm[0].view, layout: layoutColor, loadOp: loadOpClear, storeOp: storeOpStore, clear: clearLinear}
		} else {
			r.barrierAlways(g.shadowDepth, layoutDepthStencil)
			depthView = g.shadowDepth.view
		}
	} else {
		g.passColorFmt, hasColor = formatR16G16B16A16Float, true
		target := g.colorResolved
		if g.rtMSAA > sampleCount1 {
			target = g.colorMSAA
		}
		r.barrierAlways(target, layoutColor)
		r.barrierAlways(g.depthImg, layoutDepthStencil)
		depthView = g.depthImg.view
		r.scratch.color = renderingAttachmentInfo{sType: stRenderingAttachmentInfo, view: target.view, layout: layoutColor, loadOp: loadOpClear, storeOp: storeOpStore, clear: clearLinear}

		g.baseDesc = descData3D{}
		g.baseDesc.bufs[0], g.baseDesc.bufs[1] = g.frameBuf, g.lightsBuf
		g.baseDesc.samps[1], g.baseDesc.samps[2], g.baseDesc.samps[3] = g.sampShadowCmp, g.sampClamp, g.sampIBL
		for k := 7; k <= 11; k++ {
			g.baseDesc.views[k] = g.whiteTex.view
		}
		if shadowActive && shadowType == scene3d.ShadowPCF && g.shadowDepth != nil {
			g.baseDesc.views[7] = g.shadowDepth.view
		}
		if shadowActive && shadowType == scene3d.ShadowVSM && g.vsm[0] != nil {
			g.baseDesc.views[8] = g.vsm[0].view
		}
		if ibl, _ := iblHandle.(*vkIBL3D); ibl != nil {
			g.baseDesc.views[9], g.baseDesc.views[10], g.baseDesc.views[11] = ibl.irradiance.view, ibl.prefilter.view, g.brdf.view
		}
	}

	depthAtt := renderingAttachmentInfo{sType: stRenderingAttachmentInfo, view: depthView, layout: layoutDepthStencil, loadOp: loadOpClear, storeOp: storeOpStore, clear: [4]float32{1, 0, 0, 0}}
	r.scratch.rendering = renderingInfo{sType: stRenderingInfo, area: rect2D{w: uint32(w), h: uint32(h)}, layerCount: 1, depth: unsafe.Pointer(&depthAtt)}
	if hasColor {
		r.scratch.rendering.colorCount, r.scratch.rendering.colors = 1, unsafe.Pointer(&r.scratch.color)
	}
	call(vk.cmdBeginRendering, r.cb, uintptr(unsafe.Pointer(&r.scratch.rendering)))
	g.inRenderPass = true
	g.setViewport(w, h)
	return nil
}

func (g *gfx3dState) resolveTex(img *scene.Image, fb uintptr) uintptr {
	if img == nil {
		return fb
	}
	if img.Scene != nil || img.Scene3D != nil {
		if c := g.r.canvases[img.ID()]; c != nil && c.im != nil {
			return c.im.view
		}
		return fb
	}
	if t := g.r.images[img.ID()]; t != nil && t.im != nil {
		t.lastFrame = g.r.frame
		return t.im.view
	}
	return fb
}

func (g *gfx3dState) fillUserDesc(d3 *descData3D, b *gfx3d.BatchDraw) error {
	sh := b.Cmd.Material.Shader
	if need := min(max(sh.UniformSize, len(b.UserUniforms)), 65536); need > 0 {
		aligned := (need + 15) &^ 15
		buf, off, dst, err := g.r.upload(aligned)
		if err != nil {
			return err
		}
		n := min(len(b.UserUniforms), aligned)
		copy(dst[:n], b.UserUniforms[:n])
		clear(dst[n:aligned])
		d3.bufs[3] = bufRange{buf: buf, off: off, size: uint64(aligned)}
	}
	if sh.TexCount > 0 {
		for k := range 7 {
			d3.views[k] = g.resolveTex(b.UserTexImgs[k], g.whiteTex.view)
			samp := g.matSamps[b.UserTexWrap[k]][b.UserTexNear[k]]
			if k == 0 {
				d3.samps[0] = samp
			} else {
				d3.samps[3+k] = samp
			}
		}
		metaBuf, err := g.r.uploadSlice(unsafe.Pointer(&b.UserTexMeta[0]), int(unsafe.Sizeof(b.UserTexMeta)))
		if err != nil {
			return err
		}
		d3.bufs[4] = metaBuf
	}
	return nil
}

func (g *gfx3dState) drawMeshIndexed(gm *vkMesh3D, pipe, set uintptr, b *gfx3d.BatchDraw) {
	r, vk := g.r, &g.r.d.vk
	if pipe != g.frameCurPipe {
		call(vk.cmdBindPipeline, r.cb, pipelineBindGraphics, pipe)
		g.frameCurPipe = pipe
	}
	r.scratch.sets[0] = set
	call(vk.cmdBindDescriptorSets, r.cb, pipelineBindGraphics, g.pipeLayout, 0, 1, uintptr(unsafe.Pointer(&r.scratch.sets[0])), 0, 0)
	const instSize = uint64(unsafe.Sizeof(scene3d.Instance{}))
	vbs := [2]uintptr{gm.vb, g.instBuf}
	offs := [2]uint64{gm.vbOff, g.instBaseOff + uint64(b.StartInst)*instSize}
	call(vk.cmdBindVertexBuffers, r.cb, 0, 2, uintptr(unsafe.Pointer(&vbs[0])), uintptr(unsafe.Pointer(&offs[0])))
	if g.frameCurIB != gm.ib {
		call(vk.cmdBindIndexBuffer, r.cb, gm.ib, 0, indexTypeUint32)
		g.frameCurIB = gm.ib
	}
	call(vk.cmdDrawIndexed, r.cb, uintptr(b.IndexCount), uintptr(b.InstCount), uintptr(b.IndexStart), 0, 0)
}

func (g *gfx3dState) DrawBatch(kind gfx3d.PassKind, b *gfx3d.BatchDraw) error {
	gm := b.Mesh.(*vkMesh3D)
	gs, _ := b.Shader.(*vkShader3D)

	if kind != gfx3d.PassForward {
		wantVS := g.mods[b.Shadow.VS]
		if b.Shadow.CustomVS && gs != nil {
			wantVS = gs.vsShadow
		}
		var wantPS vkShaderMod
		if b.Shadow.HasPS {
			if b.Shadow.CustomPS && gs != nil {
				if kind == gfx3d.PassShadowVSM {
					wantPS = gs.psShadowVSM
				} else {
					wantPS = gs.psShadowPCF
				}
			} else {
				wantPS = g.mods[b.Shadow.PS]
			}
		}
		pipe, err := g.pipe3D(vkPipe3DKey{
			vsMod: wantVS.mod, psMod: wantPS.mod, colorFmt: g.passColorFmt, depthFmt: g.r.d.depthFmt,
			samples: sampleCount1, meshInput: true, depthTest: true, depthWrite: true,
			depthOp: compareOpLessOrEqual, cullMode: cullNone, shadowBias: true,
		}, wantVS, wantPS)
		if err != nil {
			return err
		}
		var set uintptr
		if b.FastOpaque {
			if g.fastShadowSet == 0 {
				var fd descData3D
				fd.bufs[0], fd.bufs[1], fd.bufs[2] = g.frameBuf, g.lightsBuf, g.defMatBuf
				fd.views[0], fd.views[6], fd.samps[0] = g.whiteTex.view, g.whiteTex.view, g.sampClamp
				if g.fastShadowSet, err = g.writeDescSet(&fd); err != nil {
					return err
				}
			}
			set = g.fastShadowSet
		} else {
			matBuf, err := g.r.uploadSlice(unsafe.Pointer(&b.Mat), int(unsafe.Sizeof(b.Mat)))
			if err != nil {
				return err
			}
			var sd descData3D
			sd.bufs[0], sd.bufs[1], sd.bufs[2] = g.frameBuf, g.lightsBuf, matBuf
			sd.samps[1], sd.samps[2], sd.samps[3] = g.sampShadowCmp, g.sampClamp, g.sampIBL
			for k := 7; k <= 11; k++ {
				sd.views[k] = g.whiteTex.view
			}
			if b.UseCustomVS || b.UseCustomPS {
				if err := g.fillUserDesc(&sd, b); err != nil {
					return err
				}
			}
			if !b.UseCustomPS {
				sd.views[0] = g.resolveTex(b.MatTexImgs[0], g.whiteTex.view)
				sd.views[6] = g.resolveTex(b.MatTexImgs[6], g.whiteTex.view)
				sd.samps[0] = g.matSamps[b.MatSampWrap][b.MatSampNear]
			}
			if set, err = g.writeDescSet(&sd); err != nil {
				return err
			}
		}
		g.drawMeshIndexed(gm, pipe, set, b)
		return nil
	}

	mat := &b.Cmd.Material
	cull := uint32(cullBack)
	switch mat.Side {
	case scene3d.SideBack:
		cull = cullFront
	case scene3d.SideDouble:
		cull = cullNone
	}
	depthOp := uint32(compareOpLessOrEqual)
	if !mat.DepthTest {
		depthOp = compareOpAlways
	}
	vs, ps := g.mods[gfx3d.ShaderVS], g.mods[gfx3d.ShaderPS]
	if b.UseCustomVS && gs != nil && gs.vsMain.mod != 0 {
		vs = gs.vsMain
	}
	if b.UseCustomPS && gs != nil && gs.psMain.mod != 0 {
		ps = gs.psMain
	}
	pipe, err := g.pipe3D(vkPipe3DKey{
		vsMod: vs.mod, psMod: ps.mod, colorFmt: formatR16G16B16A16Float, depthFmt: g.r.d.depthFmt,
		samples: g.rtMSAA, meshInput: true, depthTest: mat.DepthTest, depthWrite: mat.DepthWrite && mat.DepthTest,
		depthOp: depthOp, cullMode: cull, wireframe: mat.Wireframe, blendMode: b.Blend,
	}, vs, ps)
	if err != nil {
		return err
	}
	matBuf, err := g.r.uploadSlice(unsafe.Pointer(&b.Mat), int(unsafe.Sizeof(b.Mat)))
	if err != nil {
		return err
	}
	d3 := g.baseDesc
	d3.bufs[2] = matBuf
	if mat.Shader != nil {
		if err := g.fillUserDesc(&d3, b); err != nil {
			return err
		}
	}
	if !b.UseCustomPS {
		for k := range 7 {
			fb := g.whiteTex.view
			if k == 1 && b.MatFlatNormal {
				fb = g.flatNormalTex.view
			}
			d3.views[k] = g.resolveTex(b.MatTexImgs[k], fb)
		}
		d3.samps[0] = g.matSamps[b.MatSampWrap][b.MatSampNear]
	}
	set, err := g.writeDescSet(&d3)
	if err != nil {
		return err
	}
	g.drawMeshIndexed(gm, pipe, set, b)
	return nil
}

func (g *gfx3dState) DrawSkybox() error {
	r, vk := g.r, &g.r.d.vk
	vs, ps := g.mods[gfx3d.ShaderFSVS], g.mods[gfx3d.ShaderSkyPS]
	skyPipe, err := g.pipe3D(vkPipe3DKey{
		vsMod: vs.mod, psMod: ps.mod, colorFmt: formatR16G16B16A16Float, depthFmt: r.d.depthFmt,
		samples: g.rtMSAA, depthTest: true, depthOp: compareOpLessOrEqual, cullMode: cullNone,
	}, vs, ps)
	if err != nil {
		return err
	}
	var skyDesc descData3D
	skyDesc.bufs[0] = g.frameBuf
	skyDesc.views[9], skyDesc.views[10], skyDesc.views[11] = g.baseDesc.views[9], g.baseDesc.views[10], g.baseDesc.views[11]
	skyDesc.samps[2], skyDesc.samps[3] = g.sampClamp, g.sampIBL
	skySet, err := g.writeDescSet(&skyDesc)
	if err != nil {
		return err
	}
	call(vk.cmdBindPipeline, r.cb, pipelineBindGraphics, skyPipe)
	r.scratch.sets[0] = skySet
	call(vk.cmdBindDescriptorSets, r.cb, pipelineBindGraphics, g.pipeLayout, 0, 1, uintptr(unsafe.Pointer(&r.scratch.sets[0])), 0, 0)
	call(vk.cmdDraw, r.cb, 4, 1, 0, 0)
	g.frameCurPipe = skyPipe
	return nil
}

func (g *gfx3dState) EndPass(kind gfx3d.PassKind) error {
	if g.inRenderPass {
		call(g.r.d.vk.cmdEndRendering, g.r.cb)
		g.inRenderPass = false
	}
	switch kind {
	case gfx3d.PassShadowPCF:
		g.r.barrier(g.shadowDepth, layoutShaderRead)
	case gfx3d.PassShadowVSM:
		g.r.barrier(g.vsm[0], layoutShaderRead)
	case gfx3d.PassForward:
		if g.rtMSAA > sampleCount1 {
			g.r.barrier(g.colorMSAA, layoutShaderRead)
		} else {
			g.r.barrier(g.colorResolved, layoutShaderRead)
		}
	}
	return nil
}

func (g *gfx3dState) BlurVSM(size int, pH, pV gpu.Pass) error {
	if err := g.r.pass(true, formatR32G32Float, g.vsm[0], g.vsm[1], size, size, &pH); err != nil {
		return err
	}
	return g.r.pass(true, formatR32G32Float, g.vsm[1], g.vsm[0], size, size, &pV)
}

func (g *gfx3dState) RunPostPass(step *gfx3d.PostStep) error {
	dstIm := g.dst.im
	if step.Dst != gfx3d.TargetCanvas {
		dstIm = g.postImg[step.Dst]
	}
	cbBuf, err := g.r.uploadSlice(unsafe.Pointer(&step.Extra), int(unsafe.Sizeof(step.Extra)))
	if err != nil {
		return err
	}
	var d3 descData3D
	d3.bufs[3] = cbBuf
	if step.Src == gfx3d.TargetHDR {
		if step.SrcMSAA {
			d3.views[12] = g.colorMSAA.view
		} else {
			d3.views[0] = g.colorResolved.view
		}
	} else {
		d3.views[0] = g.postImg[step.Src].view
	}
	if step.NeedClampSamp {
		d3.samps[2] = g.sampClamp
	}
	g.r.barrierAlways(dstIm, layoutColor)
	if err := g.runFSPass(g.mods[step.Shader], dstIm.view, dstIm.format, step.DstW, step.DstH, &d3); err != nil {
		return err
	}
	g.r.barrier(dstIm, layoutShaderRead)
	return nil
}
