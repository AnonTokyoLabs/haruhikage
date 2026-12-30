package build

import (
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/MoeForge/moejs/syntax"
)

func (sc *funcScope) compileFuncBody(fn *capture.Func) ([]ir.Stmt, error) {
	if fn.ExprBody != nil {
		var pre []ir.Stmt
		prevPre := sc.preStmts
		sc.preStmts = &pre
		val, err := sc.compileExpr(fn.ExprBody, false)
		sc.preStmts = prevPre
		if err != nil {
			return nil, err
		}
		if sc.expectedRet.Kind != types.Unknown && sc.expectedRet.Kind != types.Void {
			val, err = sc.coerceExpr(val, sc.expectedRet, sc.nodeSpan(fn.ExprBody))
			if err != nil {
				return nil, err
			}
		} else if lit, ok := val.(*ir.LitInt); ok {
			val = &ir.LitFloat{Val: float64(lit.Val)}
		}
		sc.hasReturn = true
		sc.inferredRet = val.Type()
		out := make([]ir.Stmt, 0, len(sc.funcDecls)+len(pre)+1)
		out = append(out, sc.funcDecls...)
		out = append(out, pre...)
		out = append(out, &ir.ReturnStmt{Value: val})
		return out, nil
	}
	out, err := sc.compileStmtList(fn.Body)
	if err != nil {
		return nil, err
	}
	if len(sc.funcDecls) > 0 {
		combined := make([]ir.Stmt, 0, len(sc.funcDecls)+len(out))
		combined = append(combined, sc.funcDecls...)
		combined = append(combined, out...)
		return combined, nil
	}
	return out, nil
}

func (sc *funcScope) compileStmtList(stmts []syntax.Stmt) ([]ir.Stmt, error) {
	var out []ir.Stmt
	for _, s := range stmts {
		if err := sc.compileStmt(s, &out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (sc *funcScope) compileStmtAsBlock(s syntax.Stmt) ([]ir.Stmt, error) {
	if s == nil {
		return nil, nil
	}
	if blk, ok := s.(*syntax.BlockStmt); ok {
		sc.pushScope()
		out, err := sc.compileStmtList(blk.Body)
		sc.popScope()
		return out, err
	}
	var out []ir.Stmt
	err := sc.compileStmt(s, &out)
	return out, err
}

func (sc *funcScope) compileStmt(s syntax.Stmt, out *[]ir.Stmt) error {
	if s == nil {
		return nil
	}
	prevPre := sc.preStmts
	sc.preStmts = out
	defer func() { sc.preStmts = prevPre }()

	switch st := s.(type) {
	case *syntax.EmptyStmt:
		return nil

	case *syntax.BlockStmt:
		sc.pushScope()
		body, err := sc.compileStmtList(st.Body)
		sc.popScope()
		if err != nil {
			return err
		}
		*out = append(*out, &ir.BlockStmt{Body: body})

	case *syntax.VarDecl:
		for _, d := range st.Decls {
			id, ok := d.Target.(*syntax.Ident)
			if !ok {
				return sc.nodeSpan(d).Errorf("destructuring variable declarations are not supported inside GPU functions")
			}
			safeName := sc.safeIdent(id.Name)
			if d.Init == nil {
				sc.declare(id.Name, localSym{name: safeName, typ: types.TypeFloat})
				*out = append(*out, &ir.VarStmt{Name: safeName, Type: types.TypeFloat})
				continue
			}
			slot, ok, err := sc.tryResolveSampler(d.Init)
			if err != nil {
				return err
			}
			if ok {
				sc.declare(id.Name, localSym{name: safeName, typ: types.TypeSampler, sampler: slot})
				continue
			}
			initExpr, err := sc.compileExpr(d.Init, false)
			if err != nil {
				return err
			}
			typ := initExpr.Type()
			if lit, isLit := initExpr.(*ir.LitInt); isLit {
				initExpr = &ir.LitFloat{Val: float64(lit.Val)}
				typ = types.TypeFloat
			}
			sym := localSym{
				name:      safeName,
				typ:       typ,
				isUniform: sc.exprUsesUniform(initExpr),
			}
			sc.declare(id.Name, sym)
			*out = append(*out, &ir.VarStmt{Name: safeName, Type: typ, Init: initExpr})
		}

	case *syntax.IfStmt:
		cond, err := sc.compileBoolExpr(st.Cond)
		if err != nil {
			return err
		}
		thenB, err := sc.compileStmtAsBlock(st.Then)
		if err != nil {
			return err
		}
		var elseB []ir.Stmt
		if st.Else != nil {
			if _, isElseIf := st.Else.(*syntax.IfStmt); isElseIf {
				if err := sc.compileStmt(st.Else, &elseB); err != nil {
					return err
				}
			} else {
				elseB, err = sc.compileStmtAsBlock(st.Else)
				if err != nil {
					return err
				}
			}
		}
		*out = append(*out, &ir.IfStmt{Cond: cond, Then: thenB, Else: elseB})

	case *syntax.ForStmt:
		sc.pushScope()
		defer sc.popScope()
		var initSt ir.Stmt
		if st.Init != nil {
			switch ini := st.Init.(type) {
			case *syntax.VarDecl:
				if len(ini.Decls) == 1 {
					d := ini.Decls[0]
					id, ok := d.Target.(*syntax.Ident)
					if !ok {
						return sc.nodeSpan(d).Errorf("unsupported for-loop initializer")
					}
					safeName := sc.safeIdent(id.Name)
					var initVal ir.Expr = &ir.LitInt{Val: 0}
					if d.Init != nil {
						var err error
						initVal, err = sc.compileExpr(d.Init, true)
						if err != nil {
							return err
						}
					}
					typ := initVal.Type()
					sc.declare(id.Name, localSym{name: safeName, typ: typ})
					initSt = &ir.VarStmt{Name: safeName, Type: typ, Init: initVal}
				}
			case syntax.Expr:
				es, err := sc.compileExprAsStmt(ini, true)
				if err != nil {
					return err
				}
				initSt = es
			}
		}
		var cond ir.Expr
		var condPre []ir.Stmt
		if st.Cond != nil {
			sc.preStmts = &condPre
			var err error
			cond, err = sc.compileForCond(st.Cond, sc.nodeSpan(st.Cond))
			sc.preStmts = out
			if err != nil {
				return err
			}
		}
		var upd ir.Stmt
		var updPre []ir.Stmt
		if st.Update != nil {
			sc.preStmts = &updPre
			var err error
			upd, err = sc.compileExprAsStmt(st.Update, true)
			sc.preStmts = out
			if err != nil {
				return err
			}
			if len(updPre) > 0 {
				return sc.nodeSpan(st.Update).Errorf("complex expressions (such as ternary) are not supported in for-loop update")
			}
		}
		body, err := sc.compileStmtAsBlock(st.Body)
		if err != nil {
			return err
		}
		if len(condPre) > 0 {
			check := append(condPre, &ir.IfStmt{
				Cond: &ir.Unary{Op: "!", X: cond, Typ: types.TypeBool},
				Then: []ir.Stmt{&ir.BreakStmt{}},
			})
			body = append(check, body...)
			cond = nil
		}
		*out = append(*out, &ir.ForStmt{Init: initSt, Cond: cond, Update: upd, Body: body})

	case *syntax.WhileStmt:
		cond, err := sc.compileBoolExpr(st.Cond)
		if err != nil {
			return err
		}
		body, err := sc.compileStmtAsBlock(st.Body)
		if err != nil {
			return err
		}
		*out = append(*out, &ir.WhileStmt{Cond: cond, Body: body})

	case *syntax.ReturnStmt:
		span := sc.nodeSpan(st)
		if st.Result == nil {
			if sc.expectedRet.Kind != types.Unknown && sc.expectedRet.Kind != types.Void {
				return span.Errorf("missing return value (expected %s)", sc.expectedRet)
			}
			if sc.hasReturn && sc.inferredRet.Kind != types.Void {
				return span.Errorf("inconsistent return in GPU helper: bare return vs %s", sc.inferredRet)
			}
			sc.hasReturn = true
			sc.inferredRet = types.TypeVoid
			*out = append(*out, &ir.ReturnStmt{})
			return nil
		}
		val, err := sc.compileExpr(st.Result, false)
		if err != nil {
			return err
		}
		if sc.expectedRet.Kind != types.Unknown && sc.expectedRet.Kind != types.Void {
			val, err = sc.coerceExpr(val, sc.expectedRet, span)
			if err != nil {
				return err
			}
		} else if lit, ok := val.(*ir.LitInt); ok {
			val = &ir.LitFloat{Val: float64(lit.Val)}
		}
		if sc.expectedRet.Kind == types.Unknown && sc.hasReturn {
			if sc.inferredRet.Kind == types.Void {
				return span.Errorf("inconsistent return in GPU helper: void vs %s", val.Type())
			}
			if !sc.inferredRet.Equals(val.Type()) {
				coerced, cerr := sc.coerceExpr(val, sc.inferredRet, span)
				if cerr != nil {
					return span.Errorf("inconsistent return types in GPU helper: %s vs %s", sc.inferredRet, val.Type())
				}
				val = coerced
			}
		} else {
			sc.inferredRet = val.Type()
		}
		sc.hasReturn = true
		*out = append(*out, &ir.ReturnStmt{Value: val})

	case *syntax.BreakStmt:
		*out = append(*out, &ir.BreakStmt{})

	case *syntax.ContinueStmt:
		*out = append(*out, &ir.ContStmt{})

	case *syntax.ExprStmt:
		if sl, ok := st.X.(*syntax.StringLit); ok && (sl.Value == "use gpu" || sl.Value == "use shader" || sl.Value == "use strict") {
			return nil
		}
		est, err := sc.compileExprAsStmt(st.X, false)
		if err != nil {
			return err
		}
		*out = append(*out, est)

	default:
		return sc.nodeSpan(s).Errorf("unsupported statement %T in GPU function", s)
	}
	return nil
}

func (sc *funcScope) exprUsesUniform(e ir.Expr) bool {
	used := false
	ir.VisitExpr(e, func(cur ir.Expr) bool {
		if id, ok := cur.(*ir.Ident); ok {
			if sc.b.uniformNames.Has(id.Name) {
				used = true
				return false
			}
		}
		return true
	})
	return used
}

func (sc *funcScope) compileForCond(e syntax.Expr, span types.Span) (ir.Expr, error) {
	if bin, ok := e.(*syntax.BinaryExpr); ok {
		switch bin.Op.String() {
		case "<", "<=", ">", ">=":
			if err := sc.checkConstForBound(bin.X, span); err != nil {
				return nil, err
			}
			if err := sc.checkConstForBound(bin.Y, span); err != nil {
				return nil, err
			}
		}
	}
	return sc.compileExpr(e, true)
}

func (sc *funcScope) checkConstForBound(e syntax.Expr, span types.Span) error {
	if e == nil {
		return nil
	}
	switch x := e.(type) {
	case *syntax.NumberLit:
		return nil
	case *syntax.UnaryExpr:
		return sc.checkConstForBound(x.X, span)
	case *syntax.BinaryExpr:
		if err := sc.checkConstForBound(x.X, span); err != nil {
			return err
		}
		return sc.checkConstForBound(x.Y, span)
	case *syntax.MemberExpr:
		if !x.Computed {
			if path, ok := extractMemberPath(x); ok {
				parts := strings.Split(path, ".")
				if _, isLocal := sc.lookup(parts[0]); !isLocal {
					if rootExt, ok := sc.externals[parts[0]]; ok {
						prop := parts[len(parts)-1]
						if prop == "length" {
							parentPath := strings.Join(parts[:len(parts)-1], ".")
							if pv, pFound := capture.ResolvePath(sc.externals, parentPath, sc.b.objByID); pFound && pv.Kind == capture.ExtArray {
								return nil
							}
						}
						if sc.fn.TopConsts.Has(parts[0]) || rootExt.Kind == capture.ExtComptime {
							return nil
						}
						// Check whether the resolved leaf itself was wrapped with comptime(...).
						cur := rootExt
						for _, field := range parts[1:] {
							if cur.Kind == capture.ExtObjRef && sc.b.objByID != nil {
								cur = sc.b.objByID[cur.ObjID]
							}
							if cur.Kind == capture.ExtObject {
								cur = cur.Fields[field]
							} else {
								break
							}
						}
						if cur.Kind == capture.ExtComptime {
							return nil
						}
						return span.Errorf("for loop bound %q is a dynamic closure property (auto-uniform); use a top-level const or wrap with comptime(%s)", path, path)
					}
				}
			}
		}
	case *syntax.Ident:
		if sym, ok := sc.lookup(x.Name); ok {
			if sym.isUniform {
				return span.Errorf("for loop bound %q is a uniform; use a top-level const or wrap with comptime(%s) for cross-GPU compatibility", x.Name, x.Name)
			}
			return nil
		}
		if ext, ok := sc.externals[x.Name]; ok {
			if ext.Kind == capture.ExtComptime || sc.fn.TopConsts.Has(x.Name) {
				return nil
			}
			return span.Errorf("for loop bound %q is a dynamic closure variable (auto-uniform); use a top-level const or wrap with comptime(%s)", x.Name, x.Name)
		}
	}
	return nil
}

func (sc *funcScope) compileExprAsStmt(e syntax.Expr, keepInt bool) (ir.Stmt, error) {
	if upd, ok := e.(*syntax.UpdateExpr); ok {
		x, err := sc.compileExpr(upd.X, true)
		if err != nil {
			return nil, err
		}
		return &ir.IncDecStmt{Op: upd.Op.String(), X: x}, nil
	}
	if asg, ok := e.(*syntax.AssignExpr); ok {
		targetExpr, ok := asg.Target.(syntax.Expr)
		if !ok {
			return nil, sc.nodeSpan(asg).Errorf("unsupported assignment target in GPU function")
		}
		lhs, err := sc.compileExpr(targetExpr, true)
		if err != nil {
			return nil, err
		}
		lt := lhs.Type()
		rhs, err := sc.compileExpr(asg.Value, lt.IsInt())
		if err != nil {
			return nil, err
		}
		asgOp := asg.Op.String()
		span := sc.nodeSpan(asg)
		if asgOp == "=" {
			rhs, err = sc.coerceExpr(rhs, lt, span)
			if err != nil {
				return nil, err
			}
			return &ir.AssignStmt{Op: "=", Left: lhs, Right: rhs}, nil
		}
		if asgOp == "%=" && !lt.IsInt() {
			modCall, err := makeFloatMod(lhs, rhs, span)
			if err != nil {
				return nil, err
			}
			return &ir.AssignStmt{Op: "=", Left: lhs, Right: modCall}, nil
		}
		op := strings.TrimSuffix(asgOp, "=")
		bin, err := sc.buildBinary(op, lhs, rhs, span)
		if err != nil {
			return nil, err
		}
		if !bin.Type().Equals(lt) {
			coerced, cerr := sc.coerceExpr(bin, lt, span)
			if cerr != nil {
				return nil, cerr
			}
			return &ir.AssignStmt{Op: "=", Left: lhs, Right: coerced}, nil
		}
		if irBin, ok := bin.(*ir.Binary); ok && !irBin.Right.Type().Equals(lt) && (op == "+" || op == "-" || irBin.Right.Type().IsMat()) {
			return &ir.AssignStmt{Op: "=", Left: lhs, Right: irBin}, nil
		}
		if irBin, ok := bin.(*ir.Binary); ok {
			return &ir.AssignStmt{Op: asgOp, Left: lhs, Right: irBin.Right}, nil
		}
		return &ir.AssignStmt{Op: "=", Left: lhs, Right: bin}, nil
	}
	ex, err := sc.compileExpr(e, keepInt)
	if err != nil {
		return nil, err
	}
	return &ir.ExprStmt{Expr: ex}, nil
}
