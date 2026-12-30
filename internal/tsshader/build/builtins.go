package build

import (
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

var vecMethodOps = map[string]string{
	"add": "+", "sub": "-", "mul": "*", "scale": "*", "div": "/",
}

var mathConsts = map[string]float64{
	"PI":      math.Pi,
	"E":       math.E,
	"SQRT2":   math.Sqrt2,
	"SQRT1_2": 1 / math.Sqrt2,
	"LN2":     math.Ln2,
	"LN10":    math.Ln10,
	"LOG2E":   math.Log2E,
	"LOG10E":  math.Log10E,
}

var mathBuiltins = adt.NewSet(
	"sin", "cos", "tan", "asin", "acos", "atan", "atan2",
	"pow", "exp", "exp2", "log", "log2", "sqrt",
	"abs", "sign", "floor", "ceil", "trunc", "min", "max",
)

var unaryFloatBuiltins = adt.NewSet(
	"sin", "cos", "tan", "asin", "acos", "atan",
	"exp", "exp2", "log", "log2", "sqrt", "inversesqrt",
	"abs", "sign", "floor", "ceil", "trunc", "fract",
	"saturate", "normalize", "dfdx", "dfdy", "fwidth",
)

var binaryBroadcastBuiltins = adt.NewSet(
	"atan2", "pow", "min", "max", "mod", "reflect", "step",
)

func (sc *funcScope) buildBinary(op string, l, r ir.Expr, span types.Span) (ir.Expr, error) {
	lt, rt := l.Type(), r.Type()

	// Comparisons
	switch op {
	case "<", "<=", ">", ">=", "==", "!=":
		l, r, lt, rt = harmonizeScalarOperands(l, r, lt, rt)
		if lt.IsVec() && rt.IsVec() && !lt.Equals(rt) {
			return nil, span.Errorf("cannot compare %s and %s", lt, rt)
		}
		return &ir.Binary{Op: op, Left: l, Right: r, Typ: types.TypeBool}, nil
	}

	// Matrix * Vector / Matrix * Matrix
	if op == "*" {
		if lt.IsMat() && rt.IsFloatVec() {
			if lt.Lanes() != rt.Lanes() {
				return nil, span.Errorf("cannot multiply %s by %s", lt, rt)
			}
			return &ir.Binary{Op: "*", Left: l, Right: r, Typ: rt}, nil
		}
		if lt.IsFloatVec() && rt.IsMat() {
			if lt.Lanes() != rt.Lanes() {
				return nil, span.Errorf("cannot multiply %s by %s", lt, rt)
			}
			return &ir.Binary{Op: "*", Left: l, Right: r, Typ: lt}, nil
		}
		if lt.IsMat() && rt.IsMat() {
			if !lt.Equals(rt) {
				return nil, span.Errorf("cannot multiply %s by %s", lt, rt)
			}
			return &ir.Binary{Op: "*", Left: l, Right: r, Typ: lt}, nil
		}
	}

	if lt.IsVec() && rt.IsVec() && !lt.Equals(rt) {
		return nil, span.Errorf("cannot apply %q to %s and %s", op, lt, rt)
	}

	l, r, lt, rt = harmonizeScalarOperands(l, r, lt, rt)
	if lt.IsInt() && rt.IsFloatVec() {
		l, lt = castToFloat(l), types.TypeFloat
	} else if lt.IsFloatVec() && rt.IsInt() {
		r, rt = castToFloat(r), types.TypeFloat
	}

	if op == "%" && !(lt.IsInt() && rt.IsInt()) {
		return makeFloatMod(l, r, span)
	}

	if lt.IsFloatVec() && rt.Kind == types.Float {
		if op == "+" || op == "-" {
			r = sc.splatVec(r, lt.Lanes())
		}
		return &ir.Binary{Op: op, Left: l, Right: r, Typ: lt}, nil
	}
	if lt.Kind == types.Float && rt.IsFloatVec() {
		if op == "+" || op == "-" || op == "/" {
			l = sc.splatVec(l, rt.Lanes())
		}
		return &ir.Binary{Op: op, Left: l, Right: r, Typ: rt}, nil
	}

	if lt.Equals(rt) {
		return &ir.Binary{Op: op, Left: l, Right: r, Typ: lt}, nil
	}
	return nil, span.Errorf("incompatible types for %q: %s and %s", op, lt, rt)
}

func harmonizeScalarOperands(l, r ir.Expr, lt, rt types.Type) (ir.Expr, ir.Expr, types.Type, types.Type) {
	if lt.IsInt() && rt.Kind == types.Float {
		if lit, ok := r.(*ir.LitFloat); ok && lit.Val == math.Trunc(lit.Val) && math.Abs(lit.Val) < 1e15 {
			return l, &ir.LitInt{Val: int64(lit.Val)}, lt, lt
		}
		return castToFloat(l), r, types.TypeFloat, types.TypeFloat
	}
	if lt.Kind == types.Float && rt.IsInt() {
		if lit, ok := l.(*ir.LitFloat); ok && lit.Val == math.Trunc(lit.Val) && math.Abs(lit.Val) < 1e15 {
			return &ir.LitInt{Val: int64(lit.Val)}, r, rt, rt
		}
		return l, castToFloat(r), types.TypeFloat, types.TypeFloat
	}
	return l, r, lt, rt
}

func makeFloatMod(l, r ir.Expr, span types.Span) (ir.Expr, error) {
	l, r = promoteIntToFloat(l), promoteIntToFloat(r)
	lt, rt := l.Type(), r.Type()
	if (lt.IsFloatVec() && rt.Kind == types.Float) || lt.Equals(rt) {
		return &ir.Call{Callee: "mod", Args: []ir.Expr{l, r}, Typ: lt}, nil
	}
	return nil, span.Errorf("incompatible types for mod: %s and %s", lt, rt)
}

func (sc *funcScope) compileBuiltinCall(fn string, args []ir.Expr, span types.Span) (ir.Expr, error) {
	if unaryFloatBuiltins.Has(fn) {
		if len(args) != 1 {
			return nil, span.Errorf("%s() expects 1 argument", fn)
		}
		a0 := promoteIntToFloat(args[0])
		return &ir.Call{Callee: fn, Args: []ir.Expr{a0}, Typ: a0.Type()}, nil
	}

	if binaryBroadcastBuiltins.Has(fn) {
		if len(args) != 2 {
			return nil, span.Errorf("%s() expects 2 arguments", fn)
		}
		a0, a1 := promoteIntToFloat(args[0]), promoteIntToFloat(args[1])
		t0, t1 := a0.Type(), a1.Type()
		if t0.IsFloatVec() && t1.Kind == types.Float {
			return &ir.Call{Callee: fn, Args: []ir.Expr{a0, sc.splatVec(a1, t0.Lanes())}, Typ: t0}, nil
		}
		if t0.Kind == types.Float && t1.IsFloatVec() {
			return &ir.Call{Callee: fn, Args: []ir.Expr{sc.splatVec(a0, t1.Lanes()), a1}, Typ: t1}, nil
		}
		if !t0.Equals(t1) {
			return nil, span.Errorf("%s() arguments have mismatched types %s and %s", fn, t0, t1)
		}
		return &ir.Call{Callee: fn, Args: []ir.Expr{a0, a1}, Typ: t0}, nil
	}

	switch fn {
	case "vec2", "vec3", "vec4":
		lanes := int(fn[3] - '0')
		vt := types.FloatVec(lanes)
		if len(args) == 1 && (args[0].Type().Kind == types.Float || args[0].Type().IsInt()) {
			return sc.splatVec(promoteIntToFloat(args[0]), lanes), nil
		}
		total := 0
		for i, a := range args {
			args[i] = promoteIntToFloat(a)
			total += args[i].Type().Lanes()
		}
		if total != lanes {
			return nil, span.Errorf("%s() expects %d scalar components, got %d", fn, lanes, total)
		}
		return &ir.Call{Callee: fn, Args: args, Typ: vt}, nil

	case "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4":
		vt, _ := types.Parse(fn)
		return &ir.Call{Callee: fn, Args: args, Typ: vt}, nil

	case "mat2", "mat3", "mat4":
		mt, _ := types.Parse(fn)
		for i, a := range args {
			args[i] = promoteIntToFloat(a)
		}
		return &ir.Call{Callee: fn, Args: args, Typ: mt}, nil

	case "float":
		if len(args) != 1 {
			return nil, span.Errorf("float() expects 1 argument")
		}
		return castToFloat(args[0]), nil

	case "int", "uint":
		if len(args) != 1 {
			return nil, span.Errorf("%s() expects 1 argument", fn)
		}
		target := types.TypeInt
		if fn == "uint" {
			target = types.TypeUint
		}
		return &ir.Cast{Target: target, X: args[0]}, nil

	case "clamp":
		if len(args) != 3 {
			return nil, span.Errorf("clamp() expects 3 arguments")
		}
		x, lo, hi := promoteIntToFloat(args[0]), promoteIntToFloat(args[1]), promoteIntToFloat(args[2])
		xt := x.Type()
		if xt.IsFloatVec() {
			if lo.Type().Kind == types.Float {
				lo = sc.splatVec(lo, xt.Lanes())
			}
			if hi.Type().Kind == types.Float {
				hi = sc.splatVec(hi, xt.Lanes())
			}
		}
		return &ir.Call{Callee: "clamp", Args: []ir.Expr{x, lo, hi}, Typ: xt}, nil

	case "mix":
		if len(args) != 3 {
			return nil, span.Errorf("mix() expects 3 arguments")
		}
		a, b, t := promoteIntToFloat(args[0]), promoteIntToFloat(args[1]), promoteIntToFloat(args[2])
		if !a.Type().Equals(b.Type()) {
			return nil, span.Errorf("mix() first two arguments must match (%s vs %s)", a.Type(), b.Type())
		}
		return &ir.Call{Callee: "mix", Args: []ir.Expr{a, b, t}, Typ: a.Type()}, nil

	case "smoothstep":
		if len(args) != 3 {
			return nil, span.Errorf("smoothstep() expects 3 arguments")
		}
		e0, e1, x := promoteIntToFloat(args[0]), promoteIntToFloat(args[1]), promoteIntToFloat(args[2])
		xt := x.Type()
		if xt.IsFloatVec() {
			if e0.Type().Kind == types.Float {
				e0 = sc.splatVec(e0, xt.Lanes())
			}
			if e1.Type().Kind == types.Float {
				e1 = sc.splatVec(e1, xt.Lanes())
			}
		}
		return &ir.Call{Callee: "smoothstep", Args: []ir.Expr{e0, e1, x}, Typ: xt}, nil

	case "length":
		if len(args) != 1 {
			return nil, span.Errorf("length() expects 1 argument")
		}
		return &ir.Call{Callee: "length", Args: []ir.Expr{promoteIntToFloat(args[0])}, Typ: types.TypeFloat}, nil

	case "distance", "dot":
		if len(args) != 2 {
			return nil, span.Errorf("%s() expects 2 arguments", fn)
		}
		a0, a1 := promoteIntToFloat(args[0]), promoteIntToFloat(args[1])
		if !a0.Type().Equals(a1.Type()) {
			return nil, span.Errorf("%s() arguments must have the same type (%s vs %s)", fn, a0.Type(), a1.Type())
		}
		return &ir.Call{Callee: fn, Args: []ir.Expr{a0, a1}, Typ: types.TypeFloat}, nil

	case "cross":
		if len(args) != 2 {
			return nil, span.Errorf("cross() expects 2 arguments")
		}
		if args[0].Type().Kind != types.Vec3 || args[1].Type().Kind != types.Vec3 {
			return nil, span.Errorf("cross() requires Vec3 arguments")
		}
		return &ir.Call{Callee: "cross", Args: args, Typ: types.TypeVec3}, nil

	case "refract":
		if len(args) != 3 {
			return nil, span.Errorf("refract() expects 3 arguments")
		}
		a0, a1, eta := promoteIntToFloat(args[0]), promoteIntToFloat(args[1]), promoteIntToFloat(args[2])
		return &ir.Call{Callee: "refract", Args: []ir.Expr{a0, a1, eta}, Typ: a0.Type()}, nil

	case "discard":
		sc.b.mod.UsesDiscard = true
		return &ir.Call{Callee: "discard", Typ: types.TypeVoid}, nil

	case "instanceData":
		if len(args) != 1 {
			return nil, span.Errorf("instanceData() expects 1 integer argument")
		}
		a0 := args[0]
		if !a0.Type().IsInt() {
			a0 = &ir.Cast{Target: types.TypeInt, X: a0}
		}
		return &ir.Call{Callee: "instanceData", Args: []ir.Expr{a0}, Typ: types.TypeFloat}, nil

	case "rectSize":
		if len(args) != 0 {
			return nil, span.Errorf("rectSize() expects 0 arguments")
		}
		return &ir.Call{Callee: "rectSize", Typ: types.TypeVec2}, nil

	case "pixelScale":
		if len(args) != 0 {
			return nil, span.Errorf("pixelScale() expects 0 arguments")
		}
		return &ir.Call{Callee: "pixelScale", Typ: types.TypeFloat}, nil

	case "instanceIndex":
		if len(args) != 0 {
			return nil, span.Errorf("instanceIndex() expects 0 arguments")
		}
		return &ir.Call{Callee: "instanceIndex", Typ: types.TypeInt}, nil

	case "layerAt", "layerSample", "backdropAt", "backdropSample":
		if len(args) != 1 {
			return nil, span.Errorf("%s() expects 1 argument (pos: Vec2)", fn)
		}
		if args[0].Type().Kind != types.Vec2 {
			return nil, span.Errorf("%s() expects Vec2 position, got %s", fn, args[0].Type())
		}
		if fn == "backdropAt" || fn == "backdropSample" {
			sc.b.mod.UsesBackdrop = true
		}
		return &ir.Call{Callee: fn, Args: args, Typ: types.TypeVec4}, nil
	}

	if _, op, ok := codegen.ParseImageBridge2D(fn); ok {
		sc.b.mod.UsesImages = true
		if op == "Size" {
			if len(args) != 0 {
				return nil, span.Errorf("%s() expects 0 arguments", fn)
			}
			return &ir.Call{Callee: fn, Typ: types.TypeVec2}, nil
		}
		if len(args) != 1 {
			return nil, span.Errorf("%s() expects 1 argument (pos: Vec2)", fn)
		}
		if args[0].Type().Kind != types.Vec2 {
			return nil, span.Errorf("%s() expects Vec2 position, got %s", fn, args[0].Type())
		}
		return &ir.Call{Callee: fn, Args: args, Typ: types.TypeVec4}, nil
	}

	return nil, span.Errorf("unknown shader function %q (add \"use gpu\" to call custom TS functions)", fn)
}

func ensureBool(ex ir.Expr, span types.Span) (ir.Expr, error) {
	if ex.Type().Kind == types.Bool {
		return ex, nil
	}
	if ex.Type().Kind == types.Float {
		return &ir.Binary{Op: ">", Left: ex, Right: &ir.LitFloat{Val: 0.5}, Typ: types.TypeBool}, nil
	}
	return nil, span.Errorf("expected bool, got %s", ex.Type())
}

func promoteIntToFloat(e ir.Expr) ir.Expr {
	if lit, ok := e.(*ir.LitInt); ok {
		return &ir.LitFloat{Val: float64(lit.Val)}
	}
	if e.Type().IsInt() {
		return &ir.Cast{Target: types.TypeFloat, X: e}
	}
	return e
}

func castToFloat(e ir.Expr) ir.Expr {
	if e.Type().Kind == types.Float {
		return e
	}
	if lit, ok := e.(*ir.LitInt); ok {
		return &ir.LitFloat{Val: float64(lit.Val)}
	}
	return &ir.Cast{Target: types.TypeFloat, X: e}
}

func isAtomicSplatExpr(e ir.Expr) bool {
	switch x := e.(type) {
	case *ir.LitFloat, *ir.LitInt, *ir.LitBool, *ir.Ident:
		return true
	case *ir.Swizzle:
		return isAtomicSplatExpr(x.X)
	case *ir.Unary:
		return isAtomicSplatExpr(x.X)
	case *ir.Cast:
		return isAtomicSplatExpr(x.X)
	}
	return false
}

func (sc *funcScope) splatVec(scalar ir.Expr, lanes int) ir.Expr {
	s := promoteIntToFloat(scalar)
	if sc != nil && sc.preStmts != nil && !isAtomicSplatExpr(s) {
		tmp := sc.b.nextTmp()
		*sc.preStmts = append(*sc.preStmts, &ir.VarStmt{Name: tmp, Type: s.Type(), Init: s})
		s = &ir.Ident{Name: tmp, Typ: s.Type()}
	}
	args := make([]ir.Expr, lanes)
	for i := range lanes {
		args[i] = s
	}
	vt := types.FloatVec(lanes)
	return &ir.Call{Callee: vt.Name(), Args: args, Typ: vt}
}

func (sc *funcScope) coerceExpr(e ir.Expr, target types.Type, span types.Span) (ir.Expr, error) {
	et := e.Type()
	if et.Equals(target) {
		return e, nil
	}
	if target.Kind == types.Float && et.IsInt() {
		return castToFloat(e), nil
	}
	if target.IsInt() && et.Kind == types.Float {
		if lit, ok := e.(*ir.LitFloat); ok && lit.Val == math.Trunc(lit.Val) {
			return &ir.LitInt{Val: int64(lit.Val)}, nil
		}
		return &ir.Cast{Target: target, X: e}, nil
	}
	if target.IsFloatVec() && (et.Kind == types.Float || et.IsInt()) {
		return sc.splatVec(e, target.Lanes()), nil
	}
	return nil, span.Errorf("cannot convert %s to %s", et, target)
}
