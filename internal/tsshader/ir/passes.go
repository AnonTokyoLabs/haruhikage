package ir

import (
	"fmt"
	"strconv"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// Validate checks cross-GPU portability invariants (Direct3D 11 FXC / Metal / Vulkan / CPU).
func Validate(mod *Module, file string) error {
	if mod.UsesDiscard && mod.UsesBackdrop {
		return fmt.Errorf("%s: portability error: cannot combine discard() with backdrop sampling (incompatible with Direct3D 11 FXC); return vec4(0.0) instead", file)
	}
	if mod.EntryKind == "Material3D" && mod.Displace != nil {
		if bad := findForbiddenVertexCall(mod.Displace, mod.DisplaceHelpers); bad != "" {
			return fmt.Errorf("%s: portability error: %s() cannot be used inside a 3D displace (vertex) shader", file, bad)
		}
	}
	return nil
}

func findForbiddenVertexCall(entry *Func, helpers []*Func) string {
	forbidden := ""
	checkBody := func(stmts []Stmt) {
		if forbidden != "" {
			return
		}
		VisitStmts(stmts, nil, func(e Expr, _ adt.Set[string]) bool {
			if forbidden != "" {
				return false
			}
			if c, ok := e.(*Call); ok {
				switch c.Callee {
				case "discard", "dfdx", "dfdy", "fwidth", "_amEvalShadow", "_amEvalPBR":
					forbidden = c.Callee
					return false
				}
			}
			return true
		})
	}
	checkBody(entry.Body)
	for _, h := range helpers {
		checkBody(h.Body)
	}
	return forbidden
}

// CanFuse reports whether a Module can participate in effect fusion and its EffectKind.
func CanFuse(mod *Module) (EffectKind, bool) {
	if mod == nil || mod.Entry == nil || mod.UsesBackdrop || mod.UsesImages {
		return EffectUnknown, false
	}
	switch mod.EntryKind {
	case "ColorEffect":
		return EffectColor, true
	case "LayerEffect":
		return EffectLayer, true
	case "DistortionEffect":
		return EffectDistortion, true
	}
	return EffectUnknown, false
}

// Fuse merges a base effect (Color, Layer, or Distortion) followed by one or more
// ColorEffects into a single Module, automatically deduplicating pure shared helpers.
func Fuse(mods []*Module) (*Module, []map[string]string, error) {
	if len(mods) < 2 {
		return nil, nil, fmt.Errorf("ir.Fuse: need at least 2 modules")
	}
	baseKind, ok := CanFuse(mods[0])
	if !ok {
		return nil, nil, fmt.Errorf("ir.Fuse: stage 0 (%s) is not fusible", mods[0].EntryKind)
	}
	return fuseWithKind(baseKind, mods, false)
}

// FuseImageBase merges a base LayerEffect that may read image0..image2 (such as
// a multi-pass glow composite) with one or more fusible ColorEffects that do not
// sample external images, preserving exact uniform names for the base stage.
func FuseImageBase(base *Module, colorMods []*Module) (*Module, []map[string]string, error) {
	if base == nil || base.Entry == nil || base.EntryKind != "LayerEffect" || base.UsesBackdrop {
		return nil, nil, fmt.Errorf("ir.FuseImageBase: base must be a non-backdrop LayerEffect")
	}
	if len(colorMods) == 0 {
		return nil, nil, fmt.Errorf("ir.FuseImageBase: need at least 1 trailing ColorEffect")
	}
	mods := make([]*Module, 0, 1+len(colorMods))
	mods = append(mods, base)
	mods = append(mods, colorMods...)
	return fuseWithKind(EffectLayer, mods, true)
}

func fuseWithKind(baseKind EffectKind, mods []*Module, keepBaseUniformNames bool) (*Module, []map[string]string, error) {
	for i := 1; i < len(mods); i++ {
		k, ok := CanFuse(mods[i])
		if !ok || k != EffectColor {
			return nil, nil, fmt.Errorf("ir.Fuse: stage %d must be a fusible ColorEffect", i)
		}
	}

	fused := &Module{
		EntryKind:  mods[0].EntryKind,
		UsesImages: mods[0].UsesImages,
		TexCount:   mods[0].TexCount,
	}
	if baseKind == EffectDistortion {
		fused.EntryKind = "LayerEffect"
	}

	uniformMaps := make([]map[string]string, len(mods))
	entryNames := make([]string, len(mods))
	sharedHelpers := make(map[string]string) // SourceID -> emitted helper name
	usedHelperNames := adt.NewSet(fused.EntryKind)

	for idx, m := range mods {
		if m.UsesDiscard {
			fused.UsesDiscard = true
		}
		stagePrefix := "_s" + strconv.Itoa(idx) + "_"
		varPrefix := "S" + strconv.Itoa(idx) + "_"

		uMap := make(map[string]string, len(m.Uniforms))
		identRename := make(map[string]string, len(m.Uniforms)+len(m.Consts)+len(m.Helpers))
		stageImpure := adt.NewSetWithCap[string](len(m.Uniforms) + len(m.Consts) + len(m.Helpers))

		for _, u := range m.Uniforms {
			renamed := varPrefix + u.Name
			if keepBaseUniformNames && idx == 0 {
				renamed = u.Name
			}
			uMap[u.Name] = renamed
			identRename[u.Name] = renamed
			stageImpure.Add(u.Name)
			fused.Uniforms = append(fused.Uniforms, Uniform{Name: renamed, Type: u.Type, Source: u.Source})
		}
		for _, c := range m.Consts {
			renamed := stagePrefix + c.Name
			identRename[c.Name] = renamed
			stageImpure.Add(c.Name)
			fused.Consts = append(fused.Consts, Const{Name: renamed, Type: c.Type, Literal: c.Literal})
		}

		// m.Helpers is in bottom-up topological order (callees before callers), so tracking
		// impure helpers in stageImpure catches transitive uniform/const dependencies too.
		for _, h := range m.Helpers {
			if h.SourceID != "" && !FuncUsesAnyIdent(h, stageImpure) {
				if existingName, dup := sharedHelpers[h.SourceID]; dup {
					identRename[h.Name] = existingName
					continue
				}
				emittedName := h.Name
				if usedHelperNames.Has(emittedName) {
					emittedName = stagePrefix + h.Name
				}
				usedHelperNames.Add(emittedName)
				sharedHelpers[h.SourceID] = emittedName
				identRename[h.Name] = emittedName
				fused.Helpers = append(fused.Helpers, CloneFuncWithRename(h, emittedName, identRename))
				continue
			}
			emittedName := stagePrefix + h.Name
			usedHelperNames.Add(emittedName)
			identRename[h.Name] = emittedName
			stageImpure.Add(h.Name)
			fused.Helpers = append(fused.Helpers, CloneFuncWithRename(h, emittedName, identRename))
		}

		stageEntryName := stagePrefix + m.Entry.Name
		entryNames[idx] = stageEntryName
		fused.Helpers = append(fused.Helpers, CloneFuncWithRename(m.Entry, stageEntryName, identRename))
		uniformMaps[idx] = uMap
	}

	posRef := &Ident{Name: "_amPos", Typ: types.TypeVec2}
	colRef := &Ident{Name: "_amCol", Typ: types.TypeVec4}

	var (
		body     []Stmt
		trailing []string
		params   = []Param{{Name: "_amPos", Type: types.TypeVec2}}
		entry    = "LayerEffect"
	)
	switch baseKind {
	case EffectColor:
		entry = "ColorEffect"
		params = append(params, Param{Name: "_amCol", Type: types.TypeVec4})
		trailing = entryNames
	case EffectLayer:
		body = append(body, &VarStmt{
			Name: "_amCol",
			Type: types.TypeVec4,
			Init: &Call{Callee: entryNames[0], Args: []Expr{posRef}, Typ: types.TypeVec4},
		})
		trailing = entryNames[1:]
	case EffectDistortion:
		body = append(body, &VarStmt{
			Name: "_amCol",
			Type: types.TypeVec4,
			Init: &Call{
				Callee: "layerSample",
				Args:   []Expr{&Call{Callee: entryNames[0], Args: []Expr{posRef}, Typ: types.TypeVec2}},
				Typ:    types.TypeVec4,
			},
		})
		trailing = entryNames[1:]
	}
	for _, fnName := range trailing {
		body = append(body, &AssignStmt{
			Op:    "=",
			Left:  colRef,
			Right: &Call{Callee: fnName, Args: []Expr{posRef, colRef}, Typ: types.TypeVec4},
		})
	}
	body = append(body, &ReturnStmt{Value: colRef})
	fused.Entry = &Func{Name: entry, Params: params, Return: types.TypeVec4, Body: body}

	return fused, uniformMaps, nil
}
