package build

import (
	"fmt"
	"math"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/MoeForge/moejs/syntax"
)

// BuildSource parses and lowers a standalone JS/TS-subset 2D shader module:
//
//	const Tint = uniform.vec4();
//	function helper(x) { return x * 2.0; }
//	function Fragment(pos, ctx) { return Tint; }
//
// Supported entry functions: Fragment, ColorEffect, LayerEffect, DistortionEffect.
// Uniforms declared via `const Name = uniform.<type>()` retain their exact name
// so Go callers can address them via Shader.Uniform(name) or Options.Uniforms[name].
func BuildSource(filename, src string) (*Result, error) {
	if filename == "" {
		filename = "shader.ts"
	}
	mod, err := syntax.ParseModule(filename, src, syntax.Options{})
	if err != nil {
		return nil, fmt.Errorf("tsshader: parse %s: %w", filename, err)
	}

	b := newBuilder("")

	type rawHelper struct {
		name string
		fn   *capture.Func
	}
	var helpers []rawHelper
	var entryFn *capture.Func
	var entryKind string
	topConsts := make(map[string]capture.ExtVal)
	declaredUniforms := make(map[string]UniformBinding)

	handleVarDecl := func(vd *syntax.VarDecl) error {
		for _, d := range vd.Decls {
			id, ok := d.Target.(*syntax.Ident)
			if !ok {
				return fmt.Errorf("%s:%d: unsupported top-level destructuring in shader", filename, mod.File.Line(d.Pos))
			}
			if uTyp, isUniform, err := parseUniformDecl(mod.File, d.Init); err != nil {
				return err
			} else if isUniform {
				if b.uniformNames.Has(id.Name) {
					return fmt.Errorf("%s:%d: duplicate uniform %q", filename, mod.File.Line(d.Pos), id.Name)
				}
				b.uniformNames.Add(id.Name)
				ub := UniformBinding{Name: id.Name, SourcePath: id.Name, Type: uTyp}
				b.uniformBySource[id.Name] = ub
				b.uniformOrder = append(b.uniformOrder, ub)
				b.mod.Uniforms = append(b.mod.Uniforms, ir.Uniform{Name: id.Name, Type: uTyp, Source: id.Name})
				declaredUniforms[id.Name] = ub
				continue
			}
			if val, ok := evalStaticConst(d.Init); ok {
				topConsts[id.Name] = capture.ExtVal{Kind: capture.ExtComptime, Inner: &val}
				continue
			}
			return fmt.Errorf("%s:%d: unsupported top-level initializer for %q (expected uniform.<type>() or constant literal)", filename, mod.File.Line(d.Pos), id.Name)
		}
		return nil
	}

	handleFuncDecl := func(fd *syntax.FuncDecl) error {
		if fd.Func == nil || fd.Func.Name == nil {
			return nil
		}
		name := fd.Func.Name.Name
		tf, err := capture.ConvertSyntaxFunc(mod.File, fd.Func, name)
		if err != nil {
			return err
		}
		capture.Register(tf)
		switch name {
		case "Fragment", "ColorEffect", "LayerEffect", "DistortionEffect":
			if entryFn != nil {
				return fmt.Errorf("%s: shader defines both %s and %s (only one entry point allowed)", filename, entryKind, name)
			}
			entryFn = tf
			entryKind = name
		default:
			helpers = append(helpers, rawHelper{name: name, fn: tf})
		}
		return nil
	}

	for _, st := range mod.Body {
		switch node := st.(type) {
		case *syntax.EmptyStmt:
			continue
		case *syntax.ExprStmt:
			if sl, ok := node.X.(*syntax.StringLit); ok && (sl.Value == "use strict" || sl.Value == "use gpu" || sl.Value == "use shader") {
				continue
			}
			return nil, fmt.Errorf("%s:%d: unexpected top-level statement in shader", filename, mod.File.Line(node.Pos))
		case *syntax.VarDecl:
			if err := handleVarDecl(node); err != nil {
				return nil, err
			}
		case *syntax.FuncDecl:
			if err := handleFuncDecl(node); err != nil {
				return nil, err
			}
		case *syntax.ExportDecl:
			switch d := node.Decl.(type) {
			case *syntax.VarDecl:
				if err := handleVarDecl(d); err != nil {
					return nil, err
				}
			case *syntax.FuncDecl:
				if err := handleFuncDecl(d); err != nil {
					return nil, err
				}
			}
		default:
			return nil, fmt.Errorf("%s: unsupported top-level declaration %T in shader", filename, st)
		}
	}

	if entryFn == nil {
		return nil, fmt.Errorf("%s: shader must define Fragment, ColorEffect, LayerEffect, or DistortionEffect", filename)
	}
	b.mod.EntryKind = entryKind
	b.helperNames.Add(entryKind)

	// Build shared externals map containing top-level constants and all helper functions
	// (each helper gets references to all earlier helpers + top-level constants).
	sharedExt := make(map[string]capture.ExtVal, len(topConsts)+len(helpers))
	for k, v := range topConsts {
		sharedExt[k] = v
	}
	for _, h := range helpers {
		subExt := make(map[string]capture.ExtVal, len(sharedExt))
		for k, v := range sharedExt {
			subExt[k] = v
		}
		sharedExt[h.name] = capture.ExtVal{
			Kind:      capture.ExtFunc,
			AstID:     h.fn.ID,
			Externals: subExt,
		}
	}

	b.explicitUniforms = declaredUniforms
	return b.finishEntry2D(entryFn, entryKind, sharedExt, filename)
}

func parseUniformDecl(file *syntax.File, init syntax.Expr) (types.Type, bool, error) {
	call, ok := init.(*syntax.CallExpr)
	if !ok {
		return types.Type{}, false, nil
	}
	mem, ok := call.Callee.(*syntax.MemberExpr)
	if !ok || mem.Computed {
		return types.Type{}, false, nil
	}
	obj, ok := mem.Object.(*syntax.Ident)
	if !ok || obj.Name != "uniform" {
		return types.Type{}, false, nil
	}
	prop, ok := mem.Prop.(*syntax.Ident)
	if !ok {
		return types.Type{}, false, nil
	}
	if prop.Name == "array" {
		if len(call.Args) != 2 {
			return types.Type{}, true, fmt.Errorf("%s:%d: uniform.array(elemType, length) expects 2 arguments", file.Name, file.Line(call.Pos))
		}
		sl, ok1 := call.Args[0].(*syntax.StringLit)
		nl, ok2 := call.Args[1].(*syntax.NumberLit)
		if !ok1 || !ok2 || nl.Value < 1 || nl.Value != math.Trunc(nl.Value) {
			return types.Type{}, true, fmt.Errorf("%s:%d: uniform.array expects (typeNameString, positiveInt)", file.Name, file.Line(call.Pos))
		}
		elem, ok := types.Parse(sl.Value)
		if !ok || elem.Kind == types.Void || elem.Kind == types.Sampler || elem.Kind == types.Context {
			return types.Type{}, true, fmt.Errorf("%s:%d: invalid uniform.array element type %q", file.Name, file.Line(call.Pos), sl.Value)
		}
		return types.ArrayOf(elem, int(nl.Value)), true, nil
	}
	t, ok := types.Parse(prop.Name)
	if !ok || t.Kind == types.Void || t.Kind == types.Sampler || t.Kind == types.Context {
		return types.Type{}, true, fmt.Errorf("%s:%d: unknown uniform type %q", file.Name, file.Line(call.Pos), prop.Name)
	}
	return t, true, nil
}

func evalStaticConst(e syntax.Expr) (capture.ExtVal, bool) {
	switch x := e.(type) {
	case *syntax.NumberLit:
		return capture.ExtVal{Kind: capture.ExtNumber, Num: x.Value}, true
	case *syntax.BoolLit:
		return capture.ExtVal{Kind: capture.ExtBool, Bool: x.Value}, true
	case *syntax.UnaryExpr:
		inner, ok := evalStaticConst(x.X)
		if !ok || inner.Kind != capture.ExtNumber {
			return capture.ExtVal{}, false
		}
		if x.Op.String() == "-" {
			return capture.ExtVal{Kind: capture.ExtNumber, Num: -inner.Num}, true
		}
		if x.Op.String() == "+" {
			return inner, true
		}
	case *syntax.CallExpr:
		id, ok := x.Callee.(*syntax.Ident)
		if !ok {
			return capture.ExtVal{}, false
		}
		if strings.HasPrefix(id.Name, "vec") && len(id.Name) == 4 {
			lanes := int(id.Name[3] - '0')
			if lanes >= 2 && lanes <= 4 {
				floats := make([]float64, 0, lanes)
				for _, a := range x.Args {
					v, ok := evalStaticConst(a)
					if !ok || v.Kind != capture.ExtNumber {
						return capture.ExtVal{}, false
					}
					floats = append(floats, v.Num)
				}
				if len(floats) == 1 {
					for len(floats) < lanes {
						floats = append(floats, floats[0])
					}
				}
				if len(floats) == lanes {
					return capture.ExtVal{Kind: capture.ExtVec, Lanes: lanes, Floats: floats}, true
				}
			}
		}
	case *syntax.ArrayLit:
		items := make([]capture.ExtVal, len(x.Elems))
		for i, el := range x.Elems {
			v, ok := evalStaticConst(el)
			if !ok {
				return capture.ExtVal{}, false
			}
			items[i] = v
		}
		return capture.ExtVal{Kind: capture.ExtArray, Items: items}, true
	}
	return capture.ExtVal{}, false
}
