// Package build lowers moejs/syntax JS ASTs + captured externals into a typed,
// validated ir.Module.
package build

import (
	"fmt"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/MoeForge/moejs/syntax"
)

// UniformBinding maps a captured JS source path (e.g. "w" or "u.Time") to an exported uniform name.
type UniformBinding struct {
	Name       string
	SourcePath string
	Type       types.Type
	IsBoolFlag bool
}

// Result holds the lowered IR module and its runtime uniform / image slot bindings.
type Result struct {
	Module          *ir.Module
	UniformBindings []UniformBinding
	ImageSources    []string
}

type localSym struct {
	name       string
	typ        types.Type
	sampler    types.SamplerSlot
	isContext  bool
	ctxProp    string // non-empty for destructured ctx properties (size, pixelScale, dst, instanceIndex, instanceData)
	isUniform  bool
	isBoolFlag bool
}

type helperKey struct {
	astID  string
	sig    string
	extKey string
}

type helperParamSpec struct {
	typ       types.Type
	isSampler bool
	sampler   types.SamplerSlot
}

type builder struct {
	mod             *ir.Module
	uniformBySource map[string]UniformBinding
	uniformOrder    []UniformBinding
	uniformNames    adt.Set[string]
	imageBySource   map[string]types.SamplerSlot
	imageSources    []string
	compiledHelpers map[helperKey]string
	inProgress      adt.Set[helperKey]
	helperNames     adt.Set[string]
	objByID          map[int]capture.ExtVal
	objPathByID      map[int]string
	explicitUniforms map[string]UniformBinding
	tmpSeq           int
}

const (
	stage2D     uint8 = 0
	stage3DVert uint8 = 1
	stage3DSurf uint8 = 2
)

type funcScope struct {
	b            *builder
	fn           *capture.Func
	externals    map[string]capture.ExtVal
	extPrefix    string
	dstParamName string
	ctxParamName string
	stage        uint8
	locals       []map[string]localSym
	preStmts     *[]ir.Stmt
	funcDecls    []ir.Stmt
	hoistedArrs  map[string]string
	expectedRet  types.Type
	inferredRet  types.Type
	hasReturn    bool
}

func newBuilder(entryKind string, reserved ...string) *builder {
	helperNames := adt.NewSet(reserved...)
	if entryKind != "" {
		helperNames.Add(entryKind)
	}
	return &builder{
		mod:             &ir.Module{EntryKind: entryKind},
		uniformBySource: make(map[string]UniformBinding),
		uniformNames:    adt.NewSet[string](),
		imageBySource:   make(map[string]types.SamplerSlot),
		compiledHelpers: make(map[helperKey]string),
		inProgress:      adt.NewSet[helperKey](),
		helperNames:     helperNames,
	}
}

func (b *builder) resolve2DCtxSampler(prop string) (types.SamplerSlot, bool) {
	switch prop {
	case "backdrop":
		return types.SamplerBackdrop, true
	case "source", "image0":
		b.mod.UsesImages = true
		return types.SamplerImage0, true
	case "image1":
		b.mod.UsesImages = true
		return types.SamplerImage1, true
	case "image2":
		b.mod.UsesImages = true
		return types.SamplerImage2, true
	case "image3":
		b.mod.UsesImages = true
		return types.SamplerImage3, true
	}
	return types.SamplerNone, false
}

// Build lowers an entry capture.Func and its live captured externals into a typed ir.Module.
func Build(entryFn *capture.Func, entryKind string, externals map[string]capture.ExtVal) (*Result, error) {
	b := newBuilder(entryKind)
	b.objByID, b.objPathByID = capture.IndexObjects(externals)
	return b.finishEntry2D(entryFn, entryKind, externals, entryFn.File)
}

func (b *builder) finishEntry2D(entryFn *capture.Func, entryKind string, externals map[string]capture.ExtVal, filename string) (*Result, error) {
	sc := b.newScope(entryFn, externals)
	entrySpan := types.Span{File: entryFn.File, Line: entryFn.Line}
	paramName := func(idx int, fallback string) string {
		if idx < len(entryFn.Params) && entryFn.Params[idx].Name != "" {
			return sc.safeIdent(entryFn.Params[idx].Name)
		}
		return fallback
	}
	bindParam := func(idx int, sym localSym) error {
		if idx >= len(entryFn.Params) {
			return nil
		}
		p := entryFn.Params[idx]
		if len(p.Destructured) > 0 {
			if !sym.isContext {
				return entrySpan.Errorf("destructured parameter is only supported for shader context (ctx)")
			}
			for _, pb := range p.Destructured {
				safeLocal := sc.safeIdent(pb.Local)
				if slot, ok := b.resolve2DCtxSampler(pb.Key); ok {
					sc.declare(pb.Local, localSym{name: safeLocal, typ: types.TypeSampler, sampler: slot})
					continue
				}
				switch pb.Key {
				case "size", "pixelScale", "instanceIndex", "dst", "instanceData":
					sc.declare(pb.Local, localSym{name: safeLocal, ctxProp: pb.Key})
				default:
					return entrySpan.Errorf("unknown shader context property %q in destructured parameter", pb.Key)
				}
			}
			return nil
		}
		if p.Name != "" {
			sc.declare(p.Name, sym)
		}
		return nil
	}

	posName := paramName(0, "_pos")
	if err := bindParam(0, localSym{name: posName, typ: types.TypeVec2}); err != nil {
		return nil, err
	}

	var params []ir.Param
	var retTyp types.Type
	switch entryKind {
	case "Fragment":
		dstName := paramName(2, "_dst")
		sc.dstParamName = dstName
		if err := bindParam(1, localSym{name: paramName(1, "_ctx"), typ: types.TypeContext, isContext: true}); err != nil {
			return nil, err
		}
		if err := bindParam(2, localSym{name: dstName, typ: types.TypeVec4}); err != nil {
			return nil, err
		}
		params = []ir.Param{{Name: dstName, Type: types.TypeVec4}, {Name: posName, Type: types.TypeVec2}}
		retTyp = types.TypeVec4
	case "ColorEffect":
		colName := paramName(1, "_color")
		if err := bindParam(1, localSym{name: colName, typ: types.TypeVec4}); err != nil {
			return nil, err
		}
		if err := bindParam(2, localSym{name: paramName(2, "_ctx"), typ: types.TypeContext, isContext: true}); err != nil {
			return nil, err
		}
		params = []ir.Param{{Name: posName, Type: types.TypeVec2}, {Name: colName, Type: types.TypeVec4}}
		retTyp = types.TypeVec4
	case "LayerEffect":
		if err := bindParam(1, localSym{name: paramName(1, "_layer"), typ: types.TypeSampler, sampler: types.SamplerLayer}); err != nil {
			return nil, err
		}
		if err := bindParam(2, localSym{name: paramName(2, "_ctx"), typ: types.TypeContext, isContext: true}); err != nil {
			return nil, err
		}
		params = []ir.Param{{Name: posName, Type: types.TypeVec2}}
		retTyp = types.TypeVec4
	case "DistortionEffect":
		if err := bindParam(1, localSym{name: paramName(1, "_ctx"), typ: types.TypeContext, isContext: true}); err != nil {
			return nil, err
		}
		params = []ir.Param{{Name: posName, Type: types.TypeVec2}}
		retTyp = types.TypeVec2
	default:
		return nil, fmt.Errorf("tsshader: unknown entry kind %q", entryKind)
	}

	sc.expectedRet = retTyp
	body, err := sc.compileFuncBody(entryFn)
	if err != nil {
		return nil, err
	}
	b.mod.Entry = &ir.Func{Name: entryKind, Params: params, Return: retTyp, Body: body}
	if err := ir.Validate(b.mod, filename); err != nil {
		return nil, err
	}
	return &Result{
		Module:          b.mod,
		UniformBindings: b.uniformOrder,
		ImageSources:    b.imageSources,
	}, nil
}

func (b *builder) newScope(fn *capture.Func, externals map[string]capture.ExtVal) *funcScope {
	return &funcScope{
		b:           b,
		fn:          fn,
		externals:   externals,
		locals:      []map[string]localSym{{}},
		hoistedArrs: make(map[string]string),
	}
}

func (b *builder) liftUniform(sourcePath string, typ types.Type, isBoolFlag bool) string {
	if ub, exists := b.uniformBySource[sourcePath]; exists {
		return ub.Name
	}
	clean := sanitizeIdent(sourcePath)
	base := "U_" + clean
	name := base
	for idx := 1; b.uniformNames.Has(name); idx++ {
		name = fmt.Sprintf("%s_%d", base, idx)
	}
	b.uniformNames.Add(name)
	ub := UniformBinding{Name: name, SourcePath: sourcePath, Type: typ, IsBoolFlag: isBoolFlag}
	b.uniformBySource[sourcePath] = ub
	b.uniformOrder = append(b.uniformOrder, ub)
	b.mod.Uniforms = append(b.mod.Uniforms, ir.Uniform{Name: name, Type: typ, Source: sourcePath})
	return name
}

func (b *builder) bindImageSlot(sourcePath string, span types.Span) (types.SamplerSlot, error) {
	if slot, exists := b.imageBySource[sourcePath]; exists {
		return slot, nil
	}
	maxSlots := 4
	if b.mod.EntryKind == "Material3D" {
		maxSlots = 7
	}
	idx := len(b.imageSources)
	if idx >= maxSlots {
		if maxSlots == 7 {
			return types.SamplerNone, span.Errorf("3D material shader references more than 7 textures (slots 0..6)")
		}
		return types.SamplerNone, span.Errorf("shader references more than 4 images (supports at most image0..image3)")
	}
	slot := types.SamplerImage0 + types.SamplerSlot(idx)
	b.imageBySource[sourcePath] = slot
	b.imageSources = append(b.imageSources, sourcePath)
	b.mod.UsesImages = true
	b.mod.TexCount = len(b.imageSources)
	return slot, nil
}

func (b *builder) nextTmp() string {
	name := fmt.Sprintf("_t%d", b.tmpSeq)
	b.tmpSeq++
	return name
}

func (b *builder) compileHelper(
	hFn *capture.Func,
	preferredName string,
	exts map[string]capture.ExtVal,
	extPrefix string,
	stage uint8,
	specs []helperParamSpec,
	specSig string,
	hk helperKey,
) (string, error) {
	base := hFn.Name
	if base == "" {
		base = preferredName
	}
	base = types.HLSLSafeIdent(base)
	emittedName := base
	if b.helperNames.Has(emittedName) {
		suffix := sanitizeIdent(specSig)
		emittedName = base + "__" + suffix
		for idx := 2; b.helperNames.Has(emittedName); idx++ {
			emittedName = fmt.Sprintf("%s__%s_%d", base, suffix, idx)
		}
	}
	b.helperNames.Add(emittedName)
	b.compiledHelpers[hk] = emittedName

	hsc := b.newScope(hFn, exts)
	hsc.extPrefix = extPrefix
	hsc.stage = stage
	var irParams []ir.Param
	for i, p := range hFn.Params {
		if len(p.Destructured) > 0 {
			return "", types.Span{File: hFn.File, Line: hFn.Line}.Errorf("destructured parameters are not supported in GPU helper functions")
		}
		if i >= len(specs) {
			break
		}
		sp := specs[i]
		safeP := hsc.safeIdent(p.Name)
		if sp.isSampler {
			hsc.declare(p.Name, localSym{name: safeP, typ: types.TypeSampler, sampler: sp.sampler})
			continue
		}
		hsc.declare(p.Name, localSym{name: safeP, typ: sp.typ})
		irParams = append(irParams, ir.Param{Name: safeP, Type: sp.typ})
	}

	body, err := hsc.compileFuncBody(hFn)
	if err != nil {
		return "", err
	}
	retTyp := types.TypeVoid
	if hsc.hasReturn {
		retTyp = hsc.inferredRet
	}
	sourceID := hFn.ID + "|" + specSig
	if extSig := capture.ExternalsSignature(hFn, exts); extSig != "" {
		sourceID += "|" + extSig
	}
	hf := &ir.Func{
		Name:     emittedName,
		Params:   irParams,
		Return:   retTyp,
		Body:     body,
		SourceID: sourceID,
	}
	b.mod.Helpers = append(b.mod.Helpers, hf)
	switch stage {
	case stage3DVert:
		b.mod.DisplaceHelpers = append(b.mod.DisplaceHelpers, hf)
	case stage3DSurf:
		b.mod.SurfaceHelpers = append(b.mod.SurfaceHelpers, hf)
	}
	return emittedName, nil
}

func (sc *funcScope) pushScope() { sc.locals = append(sc.locals, make(map[string]localSym)) }
func (sc *funcScope) popScope()  { sc.locals = sc.locals[:len(sc.locals)-1] }

func (sc *funcScope) declare(name string, sym localSym) {
	sc.locals[len(sc.locals)-1][name] = sym
}

func (sc *funcScope) lookup(name string) (localSym, bool) {
	for i := len(sc.locals) - 1; i >= 0; i-- {
		if sym, ok := sc.locals[i][name]; ok {
			return sym, true
		}
	}
	return localSym{}, false
}

func (sc *funcScope) nodeSpan(n syntax.Node) types.Span {
	line := sc.fn.Line
	if n != nil && sc.fn.SyntaxFile != nil {
		pos, _ := n.Range()
		if l := sc.fn.SyntaxFile.Line(pos); l > 0 {
			line = l
		}
	}
	return types.Span{File: sc.fn.File, Line: line}
}

func sanitizeIdent(s string) string {
	return strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' {
			return r
		}
		return '_'
	}, s)
}
