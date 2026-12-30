package build

import (
	"math"
	"strconv"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/MoeForge/moejs/syntax"
)

func (sc *funcScope) compileBoolExpr(e syntax.Expr) (ir.Expr, error) {
	ex, err := sc.compileExpr(e, false)
	if err != nil {
		return nil, err
	}
	return ensureBool(ex, sc.nodeSpan(e))
}

// resolveExtObjectPath checks whether mem is a dotted path rooted at an external
// ExtObject (dereferencing ExtComptime and ExtObjRef). When isObj is true,
// parts/path/fullPath identify the member path and found/val report whether the
// leaf resolved.
func (sc *funcScope) resolveExtObjectPath(mem *syntax.MemberExpr) (parts []string, path, fullPath string, val capture.ExtVal, found, isObj bool) {
	path, ok := extractMemberPath(mem)
	if !ok {
		return nil, "", "", capture.ExtVal{}, false, false
	}
	parts = strings.Split(path, ".")
	if _, isLocal := sc.lookup(parts[0]); isLocal {
		return nil, "", "", capture.ExtVal{}, false, false
	}
	rootExt, exists := sc.externals[parts[0]]
	if !exists {
		return nil, "", "", capture.ExtVal{}, false, false
	}
	unwrapped := capture.Unwrap(rootExt)
	objID := unwrapped.ObjID
	if unwrapped.Kind == capture.ExtObjRef && sc.b.objByID != nil {
		unwrapped = sc.b.objByID[objID]
	}
	if unwrapped.Kind != capture.ExtObject {
		return nil, "", "", capture.ExtVal{}, false, false
	}
	fullPath = sc.extPrefix + path
	if objID > 0 {
		if canonObj, ok := sc.b.objPathByID[objID]; ok {
			fullPath = canonObj + "." + strings.Join(parts[1:], ".")
		}
	}
	val, found = capture.ResolvePath(sc.externals, path, sc.b.objByID)
	return parts, path, fullPath, val, found, true
}

func (sc *funcScope) tryResolveSampler(e syntax.Expr) (types.SamplerSlot, bool, error) {
	if e == nil {
		return types.SamplerNone, false, nil
	}
	if id, ok := e.(*syntax.Ident); ok {
		if sym, ok := sc.lookup(id.Name); ok && sym.typ.Kind == types.Sampler {
			return sym.sampler, true, nil
		}
		if ext, ok := sc.externals[id.Name]; ok && capture.Unwrap(ext).Kind == capture.ExtImage {
			slot, err := sc.b.bindImageSlot(sc.extPrefix+id.Name, sc.nodeSpan(e))
			return slot, true, err
		}
	}
	if mem, ok := e.(*syntax.MemberExpr); ok && !mem.Computed {
		objID, isObjID := mem.Object.(*syntax.Ident)
		propID, isPropID := mem.Prop.(*syntax.Ident)
		if isObjID && isPropID {
			if sym, ok := sc.lookup(objID.Name); ok && sym.isContext {
				if sc.stage == stage3DSurf && propID.Name == "map" {
					slot, err := sc.b.bindImageSlot("__map__", sc.nodeSpan(e))
					return slot, true, err
				}
				if slot, ok := sc.b.resolve2DCtxSampler(propID.Name); ok {
					return slot, true, nil
				}
			}
		}
		if _, _, fullPath, fv, found, isObj := sc.resolveExtObjectPath(mem); isObj && found && fv.Kind == capture.ExtImage {
			slot, err := sc.b.bindImageSlot(fullPath, sc.nodeSpan(e))
			return slot, true, err
		}
	}
	return types.SamplerNone, false, nil
}

func (sc *funcScope) compileExpr(e syntax.Expr, preferInt bool) (ir.Expr, error) {
	if e == nil {
		return nil, nil
	}
	span := sc.nodeSpan(e)

	switch x := e.(type) {
	case *syntax.NumberLit:
		raw := ""
		if sc.fn.SyntaxFile != nil && x.Pos >= 0 && x.End <= len(sc.fn.SyntaxFile.Src) && x.End > x.Pos {
			raw = strings.ReplaceAll(sc.fn.SyntaxFile.Src[x.Pos:x.End], "_", "")
		}
		if raw != "" && !strings.ContainsAny(raw, ".eE") {
			if v, err := strconv.ParseInt(raw, 0, 64); err == nil {
				if preferInt {
					return &ir.LitInt{Val: v}, nil
				}
				return &ir.LitFloat{Val: float64(v)}, nil
			}
		}
		if preferInt && x.Value == math.Trunc(x.Value) && math.Abs(x.Value) < 1e15 {
			return &ir.LitInt{Val: int64(x.Value)}, nil
		}
		return &ir.LitFloat{Val: x.Value}, nil

	case *syntax.BoolLit:
		return &ir.LitBool{Val: x.Value}, nil

	case *syntax.Ident:
		return sc.compileIdent(x.Name, span)

	case *syntax.UnaryExpr:
		arg, err := sc.compileExpr(x.X, preferInt)
		if err != nil {
			return nil, err
		}
		op := x.Op.String()
		if op == "+" {
			return arg, nil
		}
		if op == "!" {
			bArg, err := ensureBool(arg, span)
			if err != nil {
				return nil, err
			}
			return &ir.Unary{Op: "!", X: bArg, Typ: types.TypeBool}, nil
		}
		return &ir.Unary{Op: op, X: arg, Typ: arg.Type()}, nil

	case *syntax.LogicalExpr:
		l, err := sc.compileBoolExpr(x.X)
		if err != nil {
			return nil, err
		}
		r, err := sc.compileBoolExpr(x.Y)
		if err != nil {
			return nil, err
		}
		return &ir.Binary{Op: x.Op.String(), Left: l, Right: r, Typ: types.TypeBool}, nil

	case *syntax.BinaryExpr:
		op := x.Op.String()
		if op == "===" {
			op = "=="
		} else if op == "!==" {
			op = "!="
		}
		if op == "**" {
			l, err := sc.compileExpr(x.X, false)
			if err != nil {
				return nil, err
			}
			r, err := sc.compileExpr(x.Y, false)
			if err != nil {
				return nil, err
			}
			return sc.compileBuiltinCall("pow", []ir.Expr{l, r}, span)
		}
		l, err := sc.compileExpr(x.X, preferInt)
		if err != nil {
			return nil, err
		}
		r, err := sc.compileExpr(x.Y, preferInt)
		if err != nil {
			return nil, err
		}
		return sc.buildBinary(op, l, r, span)

	case *syntax.CondExpr:
		cond, err := sc.compileBoolExpr(x.Test)
		if err != nil {
			return nil, err
		}
		var preT, preF []ir.Stmt
		prevPre := sc.preStmts
		sc.preStmts = &preF
		elseV, err := sc.compileExpr(x.Alt, preferInt)
		sc.preStmts = prevPre
		if err != nil {
			return nil, err
		}
		sc.preStmts = &preT
		thenV, err := sc.compileExpr(x.Cons, preferInt)
		sc.preStmts = prevPre
		if err != nil {
			return nil, err
		}
		resTyp := types.UnifyBranch(thenV.Type(), elseV.Type())
		thenV, err = sc.coerceExpr(thenV, resTyp, span)
		if err != nil {
			return nil, err
		}
		elseV, err = sc.coerceExpr(elseV, resTyp, span)
		if err != nil {
			return nil, err
		}
		tmp := sc.b.nextTmp()
		if len(preF) == 0 && isTrivialPureExpr(elseV) {
			*sc.preStmts = append(*sc.preStmts,
				&ir.VarStmt{Name: tmp, Type: resTyp, Init: elseV},
				&ir.IfStmt{
					Cond: cond,
					Then: append(preT, &ir.AssignStmt{Op: "=", Left: &ir.Ident{Name: tmp, Typ: resTyp}, Right: thenV}),
				},
			)
		} else {
			*sc.preStmts = append(*sc.preStmts,
				&ir.VarStmt{Name: tmp, Type: resTyp},
				&ir.IfStmt{
					Cond: cond,
					Then: append(preT, &ir.AssignStmt{Op: "=", Left: &ir.Ident{Name: tmp, Typ: resTyp}, Right: thenV}),
					Else: append(preF, &ir.AssignStmt{Op: "=", Left: &ir.Ident{Name: tmp, Typ: resTyp}, Right: elseV}),
				},
			)
		}
		return &ir.Ident{Name: tmp, Typ: resTyp}, nil

	case *syntax.MemberExpr:
		if x.Computed {
			return sc.compileIndex(x, span)
		}
		return sc.compileMember(x, span)

	case *syntax.ArrayLit:
		if len(x.Elems) == 0 {
			return nil, span.Errorf("empty array literal is not supported in shaders")
		}
		items := make([]ir.Expr, len(x.Elems))
		var elemTyp types.Type
		for i, a := range x.Elems {
			it, err := sc.compileExpr(a, false)
			if err != nil {
				return nil, err
			}
			if lit, ok := it.(*ir.LitInt); ok {
				it = &ir.LitFloat{Val: float64(lit.Val)}
			}
			if i == 0 {
				elemTyp = it.Type()
			} else if !it.Type().Equals(elemTyp) {
				return nil, span.Errorf("array element %d has type %s, expected %s", i, it.Type(), elemTyp)
			}
			items[i] = it
		}
		return &ir.ArrayLit{Elem: elemTyp, Items: items}, nil

	case *syntax.CallExpr:
		return sc.compileCall(x, span)

	case *syntax.AssignExpr:
		st, err := sc.compileExprAsStmt(x, preferInt)
		if err != nil {
			return nil, err
		}
		*sc.preStmts = append(*sc.preStmts, st)
		targetExpr, ok := x.Target.(syntax.Expr)
		if !ok {
			return nil, span.Errorf("unsupported assignment target in GPU function")
		}
		return sc.compileExpr(targetExpr, preferInt)
	}

	return nil, span.Errorf("unsupported shader expression %T", e)
}

func (sc *funcScope) compileContextProp(prop string, span types.Span) (ir.Expr, error) {
	if sc.stage == stage3DVert {
		ctxIdent := &ir.Ident{Name: sc.ctxParamName, Typ: types.TypeContext}
		if t, ok := vert3DProps[prop]; ok {
			return &ir.Swizzle{X: ctxIdent, Fields: prop, Typ: t}, nil
		}
		return nil, span.Errorf("unknown 3D vertex context property %q", prop)
	}
	if sc.stage == stage3DSurf {
		ctxIdent := &ir.Ident{Name: sc.ctxParamName, Typ: types.TypeContext}
		if t, ok := surf3DProps[prop]; ok {
			return &ir.Swizzle{X: ctxIdent, Fields: prop, Typ: t}, nil
		}
		if prop == "shadow" {
			sc.b.mod.UsesShadow = true
			return &ir.Call{Callee: "_amEvalShadow", Args: []ir.Expr{ctxIdent}, Typ: types.TypeFloat}, nil
		}
		return nil, span.Errorf("unknown 3D surface context property %q", prop)
	}
	switch prop {
	case "size":
		return &ir.Call{Callee: "rectSize", Typ: types.TypeVec2}, nil
	case "pixelScale":
		return &ir.Call{Callee: "pixelScale", Typ: types.TypeFloat}, nil
	case "instanceIndex":
		return &ir.Call{Callee: "instanceIndex", Typ: types.TypeInt}, nil
	case "dst":
		if sc.dstParamName == "" {
			return nil, span.Errorf("ctx.dst is only available in Fragment shaders")
		}
		return &ir.Ident{Name: sc.dstParamName, Typ: types.TypeVec4}, nil
	default:
		return nil, span.Errorf("unknown shader context property %q", prop)
	}
}

func (sc *funcScope) compileIdent(name string, span types.Span) (ir.Expr, error) {
	if sym, ok := sc.lookup(name); ok {
		if sym.ctxProp != "" {
			return sc.compileContextProp(sym.ctxProp, span)
		}
		if sym.isBoolFlag {
			return &ir.Binary{Op: ">", Left: &ir.Ident{Name: sym.name, Typ: types.TypeFloat}, Right: &ir.LitFloat{Val: 0.5}, Typ: types.TypeBool}, nil
		}
		return &ir.Ident{Name: sym.name, Typ: sym.typ}, nil
	}
	if ub, ok := sc.b.explicitUniforms[name]; ok {
		return &ir.Ident{Name: ub.Name, Typ: ub.Type}, nil
	}
	if ext, ok := sc.externals[name]; ok {
		return sc.compileExternalVal(name, ext, sc.fn.TopConsts.Has(name), span)
	}
	return nil, span.Errorf("undefined shader identifier %q", name)
}

func (sc *funcScope) compileExternalVal(sourcePath string, ext capture.ExtVal, isConst bool, span types.Span) (ir.Expr, error) {
	return sc.compileExternalValAt(sc.extPrefix+sourcePath, sourcePath, ext, isConst, span)
}

func (sc *funcScope) compileExternalValAt(fullPath, sourcePath string, ext capture.ExtVal, isConst bool, span types.Span) (ir.Expr, error) {
	if ext.Kind == capture.ExtComptime && ext.Inner != nil {
		return sc.compileExternalValAt(fullPath, sourcePath, *ext.Inner, true, span)
	}
	switch ext.Kind {
	case capture.ExtNumber:
		if isConst {
			if ext.Num == math.Trunc(ext.Num) && math.Abs(ext.Num) < 1e15 {
				return &ir.LitInt{Val: int64(ext.Num)}, nil
			}
			return &ir.LitFloat{Val: ext.Num}, nil
		}
		return &ir.Ident{Name: sc.b.liftUniform(fullPath, types.TypeFloat, false), Typ: types.TypeFloat}, nil

	case capture.ExtBool:
		if isConst {
			return &ir.LitBool{Val: ext.Bool}, nil
		}
		uName := sc.b.liftUniform(fullPath, types.TypeFloat, true)
		return &ir.Binary{Op: ">", Left: &ir.Ident{Name: uName, Typ: types.TypeFloat}, Right: &ir.LitFloat{Val: 0.5}, Typ: types.TypeBool}, nil

	case capture.ExtVec:
		vt := types.FloatVec(ext.Lanes)
		if isConst {
			args := make([]ir.Expr, ext.Lanes)
			for i := 0; i < ext.Lanes; i++ {
				args[i] = &ir.LitFloat{Val: ext.Floats[i]}
			}
			return &ir.Call{Callee: vt.Name(), Args: args, Typ: vt}, nil
		}
		return &ir.Ident{Name: sc.b.liftUniform(fullPath, vt, false), Typ: vt}, nil

	case capture.ExtMat:
		mt := types.MatOf(ext.Lanes)
		if mt.Kind == types.Unknown {
			return nil, span.Errorf("invalid matrix dimension %d for %q", ext.Lanes, sourcePath)
		}
		return &ir.Ident{Name: sc.b.liftUniform(fullPath, mt, false), Typ: mt}, nil

	case capture.ExtArray:
		if len(ext.Items) == 0 {
			return nil, span.Errorf("captured array %q is empty", sourcePath)
		}
		elemTyp := capture.TypeOf(ext.Items[0])
		if elemTyp.Kind == types.Unknown {
			return nil, span.Errorf("captured array %q has unsupported element type", sourcePath)
		}
		arrTyp := types.ArrayOf(elemTyp, len(ext.Items))
		if isConst {
			return &ir.Ident{Name: sc.hoistConstArray(sourcePath, elemTyp, ext.Items), Typ: arrTyp}, nil
		}
		return &ir.Ident{Name: sc.b.liftUniform(fullPath, arrTyp, false), Typ: arrTyp}, nil

	case capture.ExtImage:
		return nil, span.Errorf("image %q must be sampled with .sample(pos), .at(pos), or .size", sourcePath)

	case capture.ExtObject:
		return nil, span.Errorf("captured object %q must access a numeric/vector field (e.g. %s.seconds)", sourcePath, sourcePath)

	default:
		return nil, span.Errorf("captured value %q cannot be used in a GPU shader", sourcePath)
	}
}

func (sc *funcScope) hoistConstArray(sourcePath string, elemTyp types.Type, items []capture.ExtVal) string {
	if existing, ok := sc.hoistedArrs[sourcePath]; ok {
		return existing
	}
	name := "_arr_" + sanitizeIdent(sourcePath)
	irItems := make([]ir.Expr, len(items))
	for i, it := range items {
		switch it.Kind {
		case capture.ExtNumber:
			irItems[i] = &ir.LitFloat{Val: it.Num}
		case capture.ExtVec:
			vt := types.FloatVec(it.Lanes)
			args := make([]ir.Expr, it.Lanes)
			for j := 0; j < it.Lanes; j++ {
				args[j] = &ir.LitFloat{Val: it.Floats[j]}
			}
			irItems[i] = &ir.Call{Callee: vt.Name(), Args: args, Typ: vt}
		}
	}
	sc.hoistedArrs[sourcePath] = name
	sc.funcDecls = append(sc.funcDecls, &ir.VarStmt{
		Name: name,
		Type: types.ArrayOf(elemTyp, len(items)),
		Init: &ir.ArrayLit{Elem: elemTyp, Items: irItems},
	})
	return name
}

func (sc *funcScope) compileMember(e *syntax.MemberExpr, span types.Span) (ir.Expr, error) {
	propID, ok := e.Prop.(*syntax.Ident)
	if !ok {
		return nil, span.Errorf("unsupported member property in GPU function")
	}
	prop := propID.Name

	if objID, ok := e.Object.(*syntax.Ident); ok && objID.Name == "Math" {
		if c, ok := mathConsts[prop]; ok {
			return &ir.LitFloat{Val: c}, nil
		}
		return nil, span.Errorf("unsupported Math property %q", prop)
	}

	if prop == "size" {
		slot, ok, err := sc.tryResolveSampler(e.Object)
		if err != nil {
			return nil, err
		}
		if ok {
			return &ir.Call{Callee: slot.SizeFn(), Typ: types.TypeVec2}, nil
		}
	}

	if objID, ok := e.Object.(*syntax.Ident); ok {
		if sym, ok := sc.lookup(objID.Name); ok && sym.isContext {
			return sc.compileContextProp(prop, span)
		}
	}

	if prop == "length" {
		if objID, ok := e.Object.(*syntax.Ident); ok {
			if ext, ok := sc.externals[objID.Name]; ok {
				if inner := capture.Unwrap(ext); inner.Kind == capture.ExtArray {
					return &ir.LitInt{Val: int64(len(inner.Items))}, nil
				}
			}
		}
	}

	if parts, path, fullPath, fv, found, isObj := sc.resolveExtObjectPath(e); isObj {
		if found {
			return sc.compileExternalValAt(fullPath, path, fv, sc.fn.TopConsts.Has(parts[0]), span)
		}
		parentPath := strings.Join(parts[:len(parts)-1], ".")
		if pv, pFound := capture.ResolvePath(sc.externals, parentPath, sc.b.objByID); pFound {
			pv = capture.Unwrap(pv)
			if pv.Kind == capture.ExtArray && prop == "length" {
				return &ir.LitInt{Val: int64(len(pv.Items))}, nil
			}
			if pv.Kind != capture.ExtObject {
				goto memberSwizzle
			}
		}
		return nil, span.Errorf("captured object %q has no field %q", parts[0], strings.Join(parts[1:], "."))
	}

memberSwizzle:
	recv, err := sc.compileExpr(e.Object, false)
	if err != nil {
		return nil, err
	}
	rt := recv.Type()
	if !rt.IsVec() {
		return nil, span.Errorf("cannot access property %q on non-vector type %s", prop, rt)
	}
	swizTyp, err := types.CheckSwizzle(rt, prop, span)
	if err != nil {
		return nil, err
	}
	return &ir.Swizzle{X: recv, Fields: prop, Typ: swizTyp}, nil
}

func extractMemberPath(e syntax.Expr) (string, bool) {
	switch x := e.(type) {
	case *syntax.Ident:
		return x.Name, true
	case *syntax.MemberExpr:
		if x.Computed {
			return "", false
		}
		propID, ok := x.Prop.(*syntax.Ident)
		if !ok {
			return "", false
		}
		base, ok := extractMemberPath(x.Object)
		if !ok {
			return "", false
		}
		return base + "." + propID.Name, true
	}
	return "", false
}

func (sc *funcScope) compileIndex(e *syntax.MemberExpr, span types.Span) (ir.Expr, error) {
	if objID, ok := e.Object.(*syntax.Ident); ok {
		if numLit, ok := e.Prop.(*syntax.NumberLit); ok && numLit.Value == math.Trunc(numLit.Value) {
			if ext, ok := sc.externals[objID.Name]; ok && (sc.fn.TopConsts.Has(objID.Name) || ext.Kind == capture.ExtComptime) {
				if inner := capture.Unwrap(ext); inner.Kind == capture.ExtArray {
					idx := int(numLit.Value)
					if idx >= 0 && idx < len(inner.Items) {
						return sc.compileExternalVal(objID.Name, inner.Items[idx], true, span)
					}
				}
			}
		}
	}

	arr, err := sc.compileExpr(e.Object, false)
	if err != nil {
		return nil, err
	}
	idx, err := sc.compileExpr(e.Prop, true)
	if err != nil {
		return nil, err
	}
	if !idx.Type().IsInt() {
		idx = &ir.Cast{Target: types.TypeInt, X: idx}
	}
	at := arr.Type()
	switch {
	case at.Kind == types.Array && at.Elem != nil:
		return &ir.Index{X: arr, Index: idx, Typ: *at.Elem}, nil
	case at.IsVec():
		return &ir.Index{X: arr, Index: idx, Typ: at.ScalarType()}, nil
	case at.IsMat():
		return &ir.Index{X: arr, Index: idx, Typ: types.FloatVec(at.Lanes())}, nil
	default:
		return nil, span.Errorf("cannot index type %s", at)
	}
}

func (sc *funcScope) compileCall(e *syntax.CallExpr, span types.Span) (ir.Expr, error) {
	if mem, ok := e.Callee.(*syntax.MemberExpr); ok && !mem.Computed {
		propID, ok := mem.Prop.(*syntax.Ident)
		if !ok {
			return nil, span.Errorf("unsupported method call")
		}
		method := propID.Name
		if objID, ok := mem.Object.(*syntax.Ident); ok && objID.Name == "Math" && mathBuiltins.Has(method) {
			args, err := sc.compileArgList(e.Args)
			if err != nil {
				return nil, err
			}
			return sc.compileBuiltinCall(method, args, span)
		}
		if method == "sample" || method == "sampleRaw" || method == "at" {
			slot, ok, err := sc.tryResolveSampler(mem.Object)
			if err != nil {
				return nil, err
			}
			if ok {
				if method == "sampleRaw" && sc.b.mod.EntryKind != "Material3D" {
					return nil, span.Errorf(".sampleRaw() is only supported in 3D material shaders")
				}
				if len(e.Args) != 1 {
					return nil, span.Errorf("%s.%s expects 1 argument (pos: Vec2)", slot.Key(), method)
				}
				posArg, err := sc.compileExpr(e.Args[0], false)
				if err != nil {
					return nil, err
				}
				if posArg.Type().Kind != types.Vec2 {
					return nil, span.Errorf("%s.%s expects Vec2 position, got %s", slot.Key(), method, posArg.Type())
				}
				if slot == types.SamplerBackdrop {
					sc.b.mod.UsesBackdrop = true
				}
				if sc.stage == stage3DVert {
					sc.b.mod.UsesVSTex = true
				}
				callee := slot.SampleFn()
				if method == "sampleRaw" {
					callee = slot.SampleRawFn()
				} else if method == "at" {
					callee = slot.AtFn()
				}
				return &ir.Call{Callee: callee, Args: []ir.Expr{posArg}, Typ: types.TypeVec4}, nil
			}
		}
		if objID, ok := mem.Object.(*syntax.Ident); ok {
			if sym, ok := sc.lookup(objID.Name); ok && sym.isContext {
				if method == "instanceData" {
					args, err := sc.compileArgList(e.Args)
					if err != nil {
						return nil, err
					}
					return sc.compileBuiltinCall("instanceData", args, span)
				}
				if sc.stage == stage3DSurf || sc.stage == stage3DVert {
					if res, handled, err := sc.compile3DCtxMethod(method, e.Args, span); handled {
						return res, err
					}
				}
			}
		}
		if op, isVecOp := vecMethodOps[method]; isVecOp {
			if len(e.Args) != 1 {
				return nil, span.Errorf(".%s() expects 1 argument", method)
			}
			recv, err := sc.compileExpr(mem.Object, false)
			if err != nil {
				return nil, err
			}
			rhs, err := sc.compileExpr(e.Args[0], false)
			if err != nil {
				return nil, err
			}
			return sc.buildBinary(op, recv, rhs, span)
		}
		if method == "neg" {
			recv, err := sc.compileExpr(mem.Object, false)
			if err != nil {
				return nil, err
			}
			return &ir.Unary{Op: "-", X: recv, Typ: recv.Type()}, nil
		}
		return nil, span.Errorf("unsupported method call .%s()", method)
	}

	calleeID, ok := e.Callee.(*syntax.Ident)
	if !ok {
		return nil, span.Errorf("indirect function calls are not supported in shaders")
	}
	fnName := calleeID.Name

	if op, isVecOp := vecMethodOps[fnName]; isVecOp {
		if len(e.Args) != 2 {
			return nil, span.Errorf("%s() expects 2 arguments", fnName)
		}
		l, err := sc.compileExpr(e.Args[0], false)
		if err != nil {
			return nil, err
		}
		r, err := sc.compileExpr(e.Args[1], false)
		if err != nil {
			return nil, err
		}
		return sc.buildBinary(op, l, r, span)
	}
	switch fnName {
	case "neg":
		if len(e.Args) != 1 {
			return nil, span.Errorf("neg() expects 1 argument")
		}
		x, err := sc.compileExpr(e.Args[0], false)
		if err != nil {
			return nil, err
		}
		return &ir.Unary{Op: "-", X: x, Typ: x.Type()}, nil
	case "comptime":
		if len(e.Args) != 1 {
			return nil, span.Errorf("comptime() expects 1 argument")
		}
		if id, ok := e.Args[0].(*syntax.Ident); ok {
			if ext, ok := sc.externals[id.Name]; ok {
				return sc.compileExternalVal(id.Name, ext, true, span)
			}
		}
		return sc.compileExpr(e.Args[0], true)
	}

	if sym, ok := sc.lookup(fnName); ok && sym.ctxProp != "" {
		if sym.ctxProp == "instanceData" {
			args, err := sc.compileArgList(e.Args)
			if err != nil {
				return nil, err
			}
			return sc.compileBuiltinCall("instanceData", args, span)
		}
		if sc.stage == stage3DSurf || sc.stage == stage3DVert {
			if res, handled, err := sc.compile3DCtxMethod(sym.ctxProp, e.Args, span); handled {
				return res, err
			}
		}
	}

	if ext, ok := sc.externals[fnName]; ok && ext.Kind == capture.ExtFunc {
		return sc.compileHelperCall(fnName, ext, e.Args, span)
	}

	args, err := sc.compileArgList(e.Args)
	if err != nil {
		return nil, err
	}
	return sc.compileBuiltinCall(fnName, args, span)
}

func (sc *funcScope) compileHelperCall(callName string, ext capture.ExtVal, rawArgs []syntax.Expr, span types.Span) (ir.Expr, error) {
	hFn, ok := capture.Lookup(ext.AstID)
	if !ok {
		return nil, span.Errorf("helper %q is missing GPU AST metadata (add \"use gpu\" as its first statement)", callName)
	}

	var irArgs []ir.Expr
	var paramSpecs []helperParamSpec
	var specSigParts []string

	for _, rawArg := range rawArgs {
		slot, isSampler, err := sc.tryResolveSampler(rawArg)
		if err != nil {
			return nil, err
		}
		if isSampler {
			paramSpecs = append(paramSpecs, helperParamSpec{isSampler: true, sampler: slot})
			specSigParts = append(specSigParts, "S:"+slot.Key())
			continue
		}
		argExpr, err := sc.compileExpr(rawArg, false)
		if err != nil {
			return nil, err
		}
		argTyp := argExpr.Type()
		if lit, isLit := argExpr.(*ir.LitInt); isLit {
			argExpr = &ir.LitFloat{Val: float64(lit.Val)}
			argTyp = types.TypeFloat
		}
		paramSpecs = append(paramSpecs, helperParamSpec{typ: argTyp})
		specSigParts = append(specSigParts, argTyp.Name())
		irArgs = append(irArgs, argExpr)
	}

	specSig := strings.Join(specSigParts, ",")
	if sc.stage == stage3DVert {
		specSig = "V:" + specSig
	} else if sc.stage == stage3DSurf {
		specSig = "S:" + specSig
	}
	extKey := ""
	if len(ext.Externals) > 0 {
		extSig := capture.ExternalsSignature(hFn, ext.Externals)
		if hasPathDependentCapture(hFn, ext.Externals) {
			extKey = sc.extPrefix + callName + "|" + extSig
		} else {
			extKey = extSig
		}
	}
	hk := helperKey{astID: hFn.ID, sig: specSig, extKey: extKey}

	emittedName, alreadyCompiled := sc.b.compiledHelpers[hk]
	if !alreadyCompiled {
		if sc.b.inProgress.Has(hk) {
			return nil, span.Errorf("recursive GPU function call to %q is not supported in GPU shaders", callName)
		}
		sc.b.inProgress.Add(hk)
		var err error
		emittedName, err = sc.b.compileHelper(hFn, callName, ext.Externals, sc.extPrefix+callName+".", sc.stage, paramSpecs, specSig, hk)
		sc.b.inProgress.Delete(hk)
		if err != nil {
			return nil, err
		}
	}

	retTyp := types.TypeFloat
	for _, hf := range sc.b.mod.Helpers {
		if hf.Name == emittedName {
			retTyp = hf.Return
			break
		}
	}
	return &ir.Call{Callee: emittedName, Args: irArgs, Typ: retTyp}, nil
}

// isTrivialPureExpr reports whether e is a cheap, side-effect-free value (literal, ident,
// swizzle, or vector constructor of trivial values) that is safe to pre-initialize before an `if`
// so D3D11 FXC can lower simple ternaries to branchless movc instead of complex CFG diamonds.
func isTrivialPureExpr(e ir.Expr) bool {
	switch x := e.(type) {
	case *ir.LitFloat, *ir.LitInt, *ir.LitBool, *ir.Ident:
		return true
	case *ir.Swizzle:
		return isTrivialPureExpr(x.X)
	case *ir.Unary:
		return isTrivialPureExpr(x.X)
	case *ir.Cast:
		return isTrivialPureExpr(x.X)
	case *ir.Call:
		switch x.Callee {
		case "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4":
			for _, a := range x.Args {
				if !isTrivialPureExpr(a) {
					return false
				}
			}
			return true
		}
	}
	return false
}

// hasPathDependentCapture reports whether exts (or any helper transitively captured in exts)
// binds a non-constant, non-deduplicated leaf value whose uniform/image source path depends
// on the caller's extPrefix + callName.
func hasPathDependentCapture(fn *capture.Func, exts map[string]capture.ExtVal) bool {
	for k, v := range exts {
		if fn != nil && fn.TopConsts.Has(k) {
			continue
		}
		switch v.Kind {
		case capture.ExtComptime, capture.ExtObjRef:
			continue
		case capture.ExtObject:
			if v.ObjID > 0 {
				continue
			}
			return true
		case capture.ExtFunc:
			subFn, _ := capture.Lookup(v.AstID)
			if hasPathDependentCapture(subFn, v.Externals) {
				return true
			}
		default:
			return true
		}
	}
	return false
}

func (sc *funcScope) compileArgList(raw []syntax.Expr) ([]ir.Expr, error) {
	out := make([]ir.Expr, len(raw))
	for i, a := range raw {
		ex, err := sc.compileExpr(a, false)
		if err != nil {
			return nil, err
		}
		out[i] = ex
	}
	return out, nil
}
