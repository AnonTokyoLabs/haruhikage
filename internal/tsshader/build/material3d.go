package build

import (
	"fmt"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/MoeForge/moejs/syntax"
)

func (sc *funcScope) safeIdent(name string) string {
	return types.HLSLSafeIdent(name)
}

var vert3DProps = map[string]types.Type{
	"localPos":         types.TypeVec3,
	"worldPos":         types.TypeVec3,
	"localNormal":      types.TypeVec3,
	"worldNormal":      types.TypeVec3,
	"uv":               types.TypeVec2,
	"instanceIndex":    types.TypeInt,
	"instanceColor":    types.TypeVec4,
	"instanceEmissive": types.TypeVec4,
}

var surf3DProps = map[string]types.Type{
	"localPos":         types.TypeVec3,
	"worldPos":         types.TypeVec3,
	"localNormal":      types.TypeVec3,
	"worldNormal":      types.TypeVec3,
	"worldTangent":     types.TypeVec3,
	"viewDir":          types.TypeVec3,
	"cameraPos":        types.TypeVec3,
	"keyLightDir":      types.TypeVec3,
	"keyLightColor":    types.TypeVec3,
	"ambientColor":     types.TypeVec3,
	"uv":               types.TypeVec2,
	"fragCoord":        types.TypeVec2,
	"frontFacing":      types.TypeBool,
	"instanceIndex":    types.TypeInt,
	"instanceColor":    types.TypeVec4,
	"instanceEmissive": types.TypeVec4,
}

var surf3DMethods = adt.NewSet("shadow", "pbr", "envDiffuse", "envSpecular")

// BuildMaterial3D lowers an optional vertex displacement function and/or fragment
// surface function into a single shared Material3D ir.Module (sharing b3 uniforms,
// t0..t6 texture slots, and stage-specialized `"use gpu"` helpers).
func BuildMaterial3D(
	displaceFn *capture.Func, displaceExt map[string]capture.ExtVal,
	surfaceFn *capture.Func, surfaceExt map[string]capture.ExtVal,
) (*Result, error) {
	if displaceFn == nil && surfaceFn == nil {
		return nil, fmt.Errorf("tsshader: 3D material requires at least a displace or surface function")
	}

	b := newBuilder("Material3D", "_user_displace", "_user_surface", "vs3d_custom", "ps3d_custom")

	diagFile := ""
	if surfaceFn != nil {
		diagFile = surfaceFn.File
	} else {
		diagFile = displaceFn.File
	}

	if displaceFn != nil {
		fn, err := b.compileMaterial3DStage(displaceFn, displaceExt, "d.", stage3DVert, "_v", "_user_displace", types.TypeVec3)
		if err != nil {
			return nil, err
		}
		b.mod.Displace = fn
	}
	if surfaceFn != nil {
		fn, err := b.compileMaterial3DStage(surfaceFn, surfaceExt, "s.", stage3DSurf, "_ctx", "_user_surface", types.TypeVec4)
		if err != nil {
			return nil, err
		}
		b.mod.Surface = fn
	}

	if err := ir.Validate(b.mod, diagFile); err != nil {
		return nil, err
	}
	return &Result{
		Module:          b.mod,
		UniformBindings: b.uniformOrder,
		ImageSources:    b.imageSources,
	}, nil
}

func (b *builder) compileMaterial3DStage(
	fn *capture.Func, ext map[string]capture.ExtVal,
	prefix string, stage uint8, defaultCtx, irName string, retTyp types.Type,
) (*ir.Func, error) {
	objByID, objPathByID := capture.IndexObjects(ext)
	b.objByID = objByID
	b.objPathByID = prefixObjPaths(objPathByID, prefix)

	sc := b.newScope(fn, ext)
	sc.extPrefix = prefix
	sc.stage = stage
	sc.expectedRet = retTyp
	ctxName := defaultCtx
	if len(fn.Params) > 0 && fn.Params[0].Name != "" {
		ctxName = sc.safeIdent(fn.Params[0].Name)
	}
	sc.ctxParamName = ctxName
	if err := bind3DContextParam(sc, fn, ctxName, stage); err != nil {
		return nil, err
	}
	body, err := sc.compileFuncBody(fn)
	if err != nil {
		return nil, err
	}
	return &ir.Func{
		Name:   irName,
		Params: []ir.Param{{Name: ctxName, Type: types.TypeContext}},
		Return: retTyp,
		Body:   body,
	}, nil
}

func prefixObjPaths(paths map[int]string, prefix string) map[int]string {
	if len(paths) == 0 {
		return nil
	}
	out := make(map[int]string, len(paths))
	for id, p := range paths {
		out[id] = prefix + p
	}
	return out
}

func bind3DContextParam(sc *funcScope, fn *capture.Func, ctxName string, stage uint8) error {
	if len(fn.Params) == 0 {
		return nil
	}
	p := fn.Params[0]
	span := types.Span{File: fn.File, Line: fn.Line}
	if len(p.Destructured) > 0 {
		for _, pb := range p.Destructured {
			safeLocal := sc.safeIdent(pb.Local)
			if stage == stage3DVert {
				if _, ok := vert3DProps[pb.Key]; !ok {
					return span.Errorf("unknown 3D vertex context property %q in destructured parameter", pb.Key)
				}
				sc.declare(pb.Local, localSym{name: safeLocal, ctxProp: pb.Key})
				continue
			}
			if pb.Key == "map" {
				slot, err := sc.b.bindImageSlot("__map__", span)
				if err != nil {
					return err
				}
				sc.declare(pb.Local, localSym{name: safeLocal, typ: types.TypeSampler, sampler: slot})
				continue
			}
			if _, ok := surf3DProps[pb.Key]; ok || surf3DMethods.Has(pb.Key) {
				sc.declare(pb.Local, localSym{name: safeLocal, ctxProp: pb.Key})
				continue
			}
			return span.Errorf("unknown 3D surface context property %q in destructured parameter", pb.Key)
		}
		return nil
	}
	if p.Name != "" {
		sc.declare(p.Name, localSym{name: ctxName, typ: types.TypeContext, isContext: true})
	}
	return nil
}

func (sc *funcScope) compile3DCtxMethod(method string, rawArgs []syntax.Expr, span types.Span) (ir.Expr, bool, error) {
	ctxIdent := &ir.Ident{Name: sc.ctxParamName, Typ: types.TypeContext}
	switch method {
	case "pbr":
		if sc.stage != stage3DSurf {
			return nil, true, span.Errorf("ctx.pbr() is only available inside 3D surface shaders")
		}
		if len(rawArgs) < 3 || len(rawArgs) > 4 {
			return nil, true, span.Errorf("ctx.pbr(albedo, roughness, metalness[, normal]) expects 3 or 4 arguments")
		}
		args, err := sc.compileArgList(rawArgs)
		if err != nil {
			return nil, true, err
		}
		albedo, err := sc.coerceExpr(args[0], types.TypeVec3, span)
		if err != nil {
			return nil, true, span.Errorf("ctx.pbr() albedo must be Vec3: %v", err)
		}
		rough := promoteIntToFloat(args[1])
		if rough.Type().Kind != types.Float {
			return nil, true, span.Errorf("ctx.pbr() roughness must be Float, got %s", rough.Type())
		}
		metal := promoteIntToFloat(args[2])
		if metal.Type().Kind != types.Float {
			return nil, true, span.Errorf("ctx.pbr() metalness must be Float, got %s", metal.Type())
		}
		var normal ir.Expr = &ir.Swizzle{X: ctxIdent, Fields: "worldNormal", Typ: types.TypeVec3}
		if len(args) == 4 {
			normal, err = sc.coerceExpr(args[3], types.TypeVec3, span)
			if err != nil {
				return nil, true, span.Errorf("ctx.pbr() normal must be Vec3: %v", err)
			}
		}
		sc.b.mod.UsesPBR = true
		return &ir.Call{
			Callee: "_amEvalPBR",
			Args:   []ir.Expr{ctxIdent, albedo, rough, metal, normal},
			Typ:    types.TypeVec3,
		}, true, nil

	case "envDiffuse":
		if sc.stage != stage3DSurf {
			return nil, true, span.Errorf("ctx.envDiffuse() is only available inside 3D surface shaders")
		}
		if len(rawArgs) != 1 {
			return nil, true, span.Errorf("ctx.envDiffuse(dir) expects 1 Vec3 argument")
		}
		args, err := sc.compileArgList(rawArgs)
		if err != nil {
			return nil, true, err
		}
		dir, err := sc.coerceExpr(args[0], types.TypeVec3, span)
		if err != nil {
			return nil, true, err
		}
		return &ir.Call{Callee: "evalEnvDiffuse", Args: []ir.Expr{dir}, Typ: types.TypeVec3}, true, nil

	case "envSpecular":
		if sc.stage != stage3DSurf {
			return nil, true, span.Errorf("ctx.envSpecular() is only available inside 3D surface shaders")
		}
		if len(rawArgs) != 2 {
			return nil, true, span.Errorf("ctx.envSpecular(dir, roughness) expects 2 arguments")
		}
		args, err := sc.compileArgList(rawArgs)
		if err != nil {
			return nil, true, err
		}
		dir, err := sc.coerceExpr(args[0], types.TypeVec3, span)
		if err != nil {
			return nil, true, err
		}
		rough := promoteIntToFloat(args[1])
		if rough.Type().Kind != types.Float {
			return nil, true, span.Errorf("ctx.envSpecular() roughness must be Float, got %s", rough.Type())
		}
		return &ir.Call{Callee: "evalEnvSpecular", Args: []ir.Expr{dir, rough}, Typ: types.TypeVec3}, true, nil
	}
	return nil, false, nil
}
