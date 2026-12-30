// Package interp executes validated 2D tsshader ir.Module trees directly on
// the CPU for haruhikage's software renderer fallback. At compile time (New),
// identifiers, helper calls, swizzles, and bridge calls are resolved to flat
// integer slots so per-pixel execution uses a reusable Runner stack with zero
// map lookups or per-pixel slice allocations.
package interp

import (
	"cmp"
	"fmt"
	"math"
	"strconv"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

const (
	MaxImages       = 4
	MaxInstanceData = 16
	BackdropImage   = MaxImages - 2 // 2
	LayerImage      = MaxImages - 1 // 3

	imgSizesWord = 0
	rectSizeWord = 2 * MaxImages    // 8
	scaleWord    = rectSizeWord + 2 // 10
	insetWord    = scaleWord + 1    // 11
	row0Word     = insetWord + 2    // 13
	row1Word     = row0Word + 3     // 16
	areaWord     = row1Word + 3     // 19
	instanceWord = areaWord + 4     // 23
	BridgeWords  = instanceWord + 4*(MaxInstanceData/4+1) // 43
)

// Image is an image a shader reads: its size in pixels, and its pixels,
// premultiplied RGBA in [0, 1].
type Image interface {
	Size() (w, h int)
	At(x, y int) [4]float32
}

// Inputs supplies uniform words and bound images for one shader evaluation.
type Inputs struct {
	Uniforms []uint32
	Images   []Image
}

type uniformSlot struct {
	typ  types.Type
	word int
	n    int
}

// Program is an immutable compiled CPU evaluator for a 2D *ir.Module, safe for
// concurrent use across render workers (each worker owns its own Runner).
type Program struct {
	uniforms  []uniformSlot
	consts    []val
	funcs     []cFunc
	entryIdx  int
	words     int
	entryKind string
}

// runner holds per-invocation local-slot scratch storage on the goroutine stack
// (spilling to heap only when active local slots exceed 48), keeping Program.Color
// both 100% goroutine-safe and zero-allocation in the common case.
type runner struct {
	inline  [48]val
	stack   []val
	discard bool
}

// val holds any shader value (scalars, vec2..4, mat2..4 inline; arrays in extra).
type val struct {
	typ   types.Type
	w     [16]uint32
	extra []uint32
}

func (v *val) slice() []uint32 {
	if v.extra != nil {
		return v.extra
	}
	n := min(v.typ.WordCount(), len(v.w))
	return v.w[:n]
}

func zeroVal(t types.Type) val {
	n := t.WordCount()
	v := val{typ: t}
	if t.Kind == types.Array || n > len(v.w) {
		v.extra = make([]uint32, n)
	}
	return v
}

func cloneVal(v val) val {
	if v.extra != nil {
		cp := make([]uint32, len(v.extra))
		copy(cp, v.extra)
		v.extra = cp
	}
	return v
}

func makeFloat(x float32) val { return val{typ: types.TypeFloat, w: [16]uint32{bits(x)}} }
func makeInt(x int32) val     { return val{typ: types.TypeInt, w: [16]uint32{uint32(x)}} }
func makeUint(x uint32) val   { return val{typ: types.TypeUint, w: [16]uint32{x}} }
func makeBool(b bool) val {
	if b {
		return val{typ: types.TypeBool, w: [16]uint32{1}}
	}
	return val{typ: types.TypeBool}
}
func makeVec2(x, y float32) val {
	return val{typ: types.TypeVec2, w: [16]uint32{bits(x), bits(y)}}
}
func makeVec3(x, y, z float32) val {
	return val{typ: types.TypeVec3, w: [16]uint32{bits(x), bits(y), bits(z)}}
}
func makeVec4(x, y, z, w float32) val {
	return val{typ: types.TypeVec4, w: [16]uint32{bits(x), bits(y), bits(z), bits(w)}}
}
func makeVec4Arr(c [4]float32) val { return makeVec4(c[0], c[1], c[2], c[3]) }

// --- Pre-resolved IR representation (flat integer slots & direct call targets) ---

type cFunc struct {
	numParams int
	numSlots  int
	paramTyps []types.Type
	body      []cStmt
}

type stmtKind uint8

const (
	stmtBlock stmtKind = iota
	stmtVar
	stmtAssign
	stmtIncDec
	stmtIf
	stmtFor
	stmtWhile
	stmtReturn
	stmtBreak
	stmtContinue
	stmtExpr
)

type cStmt struct {
	kind       stmtKind
	slot       int
	typ        types.Type
	op         string
	left, expr *cExpr
	init, upd  *cStmt
	body, els  []cStmt
}

type exprKind uint8

const (
	exprLit exprKind = iota
	exprLocal
	exprUniform
	exprConst
	exprUnary
	exprBinary
	exprSwizzle
	exprIndex
	exprCast
	exprArrayLit
	exprCall
)

type callKind uint8

const (
	callBuiltin callKind = iota
	callMath1
	callMath2
	callUser
	callDiscard
	callRectSize
	callInstanceIndex
	callInstanceData
	callPixelScale
	callImageSize
	callImageAt
	callImageSample
	callLayerAt
	callLayerSample
	callBackdropAt
	callBackdropSample
)

type cExpr struct {
	kind     exprKind
	typ      types.Type
	lit      val
	idx      int // local slot, uniform index, const index, user func index, or image slot
	op       string
	a, b     *cExpr
	args     []cExpr
	swiz     [4]int8
	swizLen  int8
	callKind callKind
	fn1      func(float64) float64
	fn2      func(float64, float64) float64
}

var unaryMathBuiltins = map[string]func(float64) float64{
	"sin":         math.Sin,
	"cos":         math.Cos,
	"tan":         math.Tan,
	"asin":        math.Asin,
	"acos":        math.Acos,
	"exp":         math.Exp,
	"exp2":        math.Exp2,
	"log":         math.Log,
	"log2":        math.Log2,
	"sqrt":        math.Sqrt,
	"inversesqrt": func(x float64) float64 { return 1.0 / math.Sqrt(x) },
	"floor":       math.Floor,
	"ceil":        math.Ceil,
	"trunc":       math.Trunc,
	"fract":       func(x float64) float64 { return x - math.Floor(x) },
	"saturate": func(x float64) float64 {
		if !(x > 0) {
			return 0
		}
		return min(x, 1)
	},
}

var binaryMathBuiltins = map[string]func(float64, float64) float64{
	"atan2": math.Atan2,
	"pow":   math.Pow,
	"mod":   func(x, y float64) float64 { return x - y*math.Floor(x/y) },
	"min":   func(a, b float64) float64 { return min(a, b) },
	"max":   func(a, b float64) float64 { return max(a, b) },
	"step": func(edge, x float64) float64 {
		if x < edge {
			return 0
		}
		return 1
	},
}

func signFloat(x float64) float64 {
	if x > 0 {
		return 1
	}
	if x < 0 {
		return -1
	}
	return 0
}

// New compiles a validated 2D *ir.Module into a slot-indexed CPU Program.
func New(mod *ir.Module) (*Program, error) {
	if mod == nil || mod.Entry == nil {
		return nil, fmt.Errorf("tsshader/interp: nil module or entry")
	}
	p := &Program{
		uniforms:  make([]uniformSlot, len(mod.Uniforms)),
		consts:    make([]val, len(mod.Consts)),
		funcs:     make([]cFunc, len(mod.Helpers)+1),
		entryIdx:  len(mod.Helpers),
		words:     BridgeWords,
		entryKind: mod.EntryKind,
	}
	uIndex := make(map[string]int, len(mod.Uniforms))
	for i, u := range mod.Uniforms {
		n := u.Type.WordCount()
		p.uniforms[i] = uniformSlot{typ: u.Type, word: p.words, n: n}
		uIndex[u.Name] = i
		p.words += n
	}
	cIndex := make(map[string]int, len(mod.Consts))
	for i, c := range mod.Consts {
		p.consts[i] = parseConst(c.Type, c.Literal)
		cIndex[c.Name] = i
	}
	fnIndex := make(map[string]int, len(mod.Helpers)+1)
	for i, h := range mod.Helpers {
		fnIndex[h.Name] = i
	}
	fnIndex[mod.Entry.Name] = p.entryIdx

	comp := &compiler{uIndex: uIndex, cIndex: cIndex, fnIndex: fnIndex}
	for i, h := range mod.Helpers {
		p.funcs[i] = comp.compileFunc(h)
	}
	p.funcs[p.entryIdx] = comp.compileFunc(mod.Entry)
	return p, nil
}

type compiler struct {
	uIndex  map[string]int
	cIndex  map[string]int
	fnIndex map[string]int
	scopes  []map[string]int
	next    int
}

func (c *compiler) push() { c.scopes = append(c.scopes, make(map[string]int, 4)) }
func (c *compiler) pop()  { c.scopes = c.scopes[:len(c.scopes)-1] }

func (c *compiler) alloc(name string) int {
	slot := c.next
	c.next++
	c.scopes[len(c.scopes)-1][name] = slot
	return slot
}

func (c *compiler) lookupLocal(name string) (int, bool) {
	for i := len(c.scopes) - 1; i >= 0; i-- {
		if slot, ok := c.scopes[i][name]; ok {
			return slot, true
		}
	}
	return -1, false
}

func (c *compiler) compileFunc(fn *ir.Func) cFunc {
	c.scopes = nil
	c.next = 0
	c.push()
	paramTyps := make([]types.Type, len(fn.Params))
	for i, p := range fn.Params {
		paramTyps[i] = p.Type
		c.alloc(p.Name)
	}
	body := c.compileStmts(fn.Body)
	return cFunc{
		numParams: len(fn.Params),
		numSlots:  c.next,
		paramTyps: paramTyps,
		body:      body,
	}
}

func (c *compiler) compileStmts(stmts []ir.Stmt) []cStmt {
	out := make([]cStmt, len(stmts))
	for i, s := range stmts {
		out[i] = c.compileStmt(s)
	}
	return out
}

func (c *compiler) compileStmt(s ir.Stmt) cStmt {
	switch x := s.(type) {
	case *ir.BlockStmt:
		c.push()
		body := c.compileStmts(x.Body)
		c.pop()
		return cStmt{kind: stmtBlock, body: body}
	case *ir.VarStmt:
		var initExpr *cExpr
		if x.Init != nil {
			e := c.compileExpr(x.Init)
			initExpr = &e
		}
		return cStmt{kind: stmtVar, slot: c.alloc(x.Name), typ: x.Type, expr: initExpr}
	case *ir.AssignStmt:
		l := c.compileExpr(x.Left)
		r := c.compileExpr(x.Right)
		return cStmt{kind: stmtAssign, op: x.Op, left: &l, expr: &r}
	case *ir.IncDecStmt:
		l := c.compileExpr(x.X)
		return cStmt{kind: stmtIncDec, op: x.Op, left: &l}
	case *ir.IfStmt:
		cond := c.compileExpr(x.Cond)
		c.push()
		then := c.compileStmts(x.Then)
		c.pop()
		var els []cStmt
		if len(x.Else) > 0 {
			c.push()
			els = c.compileStmts(x.Else)
			c.pop()
		}
		return cStmt{kind: stmtIf, expr: &cond, body: then, els: els}
	case *ir.ForStmt:
		c.push()
		var initS, updS *cStmt
		if x.Init != nil {
			st := c.compileStmt(x.Init)
			initS = &st
		}
		var cond *cExpr
		if x.Cond != nil {
			e := c.compileExpr(x.Cond)
			cond = &e
		}
		if x.Update != nil {
			st := c.compileStmt(x.Update)
			updS = &st
		}
		c.push()
		body := c.compileStmts(x.Body)
		c.pop()
		c.pop()
		return cStmt{kind: stmtFor, init: initS, expr: cond, upd: updS, body: body}
	case *ir.WhileStmt:
		var cond *cExpr
		if x.Cond != nil {
			e := c.compileExpr(x.Cond)
			cond = &e
		}
		c.push()
		body := c.compileStmts(x.Body)
		c.pop()
		return cStmt{kind: stmtWhile, expr: cond, body: body}
	case *ir.ReturnStmt:
		var v *cExpr
		if x.Value != nil {
			e := c.compileExpr(x.Value)
			v = &e
		}
		return cStmt{kind: stmtReturn, expr: v}
	case *ir.BreakStmt:
		return cStmt{kind: stmtBreak}
	case *ir.ContStmt:
		return cStmt{kind: stmtContinue}
	case *ir.ExprStmt:
		e := c.compileExpr(x.Expr)
		return cStmt{kind: stmtExpr, expr: &e}
	}
	return cStmt{}
}

func (c *compiler) compileExpr(e ir.Expr) cExpr {
	switch x := e.(type) {
	case *ir.LitFloat:
		return cExpr{kind: exprLit, typ: types.TypeFloat, lit: makeFloat(float32(x.Val))}
	case *ir.LitInt:
		return cExpr{kind: exprLit, typ: types.TypeInt, lit: makeInt(int32(x.Val))}
	case *ir.LitBool:
		return cExpr{kind: exprLit, typ: types.TypeBool, lit: makeBool(x.Val)}
	case *ir.Ident:
		if slot, ok := c.lookupLocal(x.Name); ok {
			return cExpr{kind: exprLocal, typ: x.Typ, idx: slot}
		}
		if ui, ok := c.uIndex[x.Name]; ok {
			return cExpr{kind: exprUniform, typ: x.Typ, idx: ui}
		}
		if ci, ok := c.cIndex[x.Name]; ok {
			return cExpr{kind: exprConst, typ: x.Typ, idx: ci}
		}
		return cExpr{kind: exprLit, typ: x.Typ, lit: zeroVal(x.Typ)}
	case *ir.Unary:
		a := c.compileExpr(x.X)
		return cExpr{kind: exprUnary, typ: x.Typ, op: x.Op, a: &a}
	case *ir.Binary:
		a, b := c.compileExpr(x.Left), c.compileExpr(x.Right)
		return cExpr{kind: exprBinary, typ: x.Typ, op: x.Op, a: &a, b: &b}
	case *ir.Swizzle:
		a := c.compileExpr(x.X)
		var sw [4]int8
		n := min(len(x.Fields), 4)
		for i := range n {
			sw[i] = int8(swizzleLane(x.Fields[i]))
		}
		return cExpr{kind: exprSwizzle, typ: x.Typ, a: &a, swiz: sw, swizLen: int8(n)}
	case *ir.Index:
		a, b := c.compileExpr(x.X), c.compileExpr(x.Index)
		return cExpr{kind: exprIndex, typ: x.Typ, a: &a, b: &b}
	case *ir.Cast:
		a := c.compileExpr(x.X)
		return cExpr{kind: exprCast, typ: x.Target, a: &a}
	case *ir.ArrayLit:
		args := make([]cExpr, len(x.Items))
		for i, it := range x.Items {
			args[i] = c.compileExpr(it)
		}
		return cExpr{kind: exprArrayLit, typ: x.Type(), args: args}
	case *ir.Call:
		args := make([]cExpr, len(x.Args))
		for i, a := range x.Args {
			args[i] = c.compileExpr(a)
		}
		ce := cExpr{kind: exprCall, typ: x.Typ, op: x.Callee, args: args}
		if imgIdx, imgOp, ok := codegen.ParseImageBridge2D(x.Callee); ok {
			ce.idx = imgIdx
			switch imgOp {
			case "Size":
				ce.callKind = callImageSize
			case "At":
				ce.callKind = callImageAt
			case "Sample":
				ce.callKind = callImageSample
			}
			return ce
		}
		switch x.Callee {
		case "discard":
			ce.callKind = callDiscard
		case "rectSize":
			ce.callKind = callRectSize
		case "instanceIndex":
			ce.callKind = callInstanceIndex
		case "instanceData":
			ce.callKind = callInstanceData
		case "pixelScale":
			ce.callKind = callPixelScale
		case "layerAt":
			ce.callKind = callLayerAt
		case "layerSample":
			ce.callKind = callLayerSample
		case "backdropAt":
			ce.callKind = callBackdropAt
		case "backdropSample":
			ce.callKind = callBackdropSample
		default:
			if fi, ok := c.fnIndex[x.Callee]; ok {
				ce.callKind = callUser
				ce.idx = fi
			} else if fn1, ok := unaryMathBuiltins[x.Callee]; ok {
				ce.callKind = callMath1
				ce.fn1 = fn1
			} else if fn2, ok := binaryMathBuiltins[x.Callee]; ok {
				ce.callKind = callMath2
				ce.fn2 = fn2
			} else if x.Callee == "atan" {
				if len(args) == 2 {
					ce.callKind = callMath2
					ce.fn2 = math.Atan2
				} else {
					ce.callKind = callMath1
					ce.fn1 = math.Atan
				}
			} else if x.Callee == "abs" && x.Typ.ScalarType().Kind != types.Int {
				ce.callKind = callMath1
				ce.fn1 = math.Abs
			} else if x.Callee == "sign" && x.Typ.ScalarType().Kind != types.Int {
				ce.callKind = callMath1
				ce.fn1 = signFloat
			}
		}
		return ce
	}
	return cExpr{}
}

// --- Execution ---

// Color evaluates the shader at pixel center dst=(px, py, 0, 1) and DIP position (posX, posY).
// Safe for concurrent calls across render worker goroutines.
func (p *Program) Color(in *Inputs, dst [4]float32, posX, posY float32) ([4]float32, bool) {
	if len(in.Uniforms) < p.words {
		return [4]float32{}, false
	}
	var r runner
	r.stack = r.inline[:0]
	return r.color(p, in, dst, posX, posY)
}

func (r *runner) color(p *Program, in *Inputs, dst [4]float32, posX, posY float32) ([4]float32, bool) {

	scale := f32(in.Uniforms[scaleWord])
	if scale == 0 {
		scale = 1
	}
	insetX, insetY := f32(in.Uniforms[insetWord]), f32(in.Uniforms[insetWord+1])

	var argBuf [2]val
	var res val
	switch p.entryKind {
	case "Fragment":
		argBuf[0] = makeVec4(dst[0], dst[1], dst[2], dst[3])
		argBuf[1] = makeVec2(posX, posY)
		res = r.callFunc(p, in, p.entryIdx, argBuf[:2])
	case "ColorEffect":
		qx, qy := posX-insetX/scale, posY-insetY/scale
		c := layerAt(in, qx, qy)
		argBuf[0] = makeVec2(qx, qy)
		argBuf[1] = makeVec4(c[0], c[1], c[2], c[3])
		res = r.callFunc(p, in, p.entryIdx, argBuf[:2])
	case "DistortionEffect":
		qx, qy := posX-insetX/scale, posY-insetY/scale
		argBuf[0] = makeVec2(qx, qy)
		pt := r.callFunc(p, in, p.entryIdx, argBuf[:1])
		if r.discard {
			return [4]float32{}, false
		}
		return layerSample(in, f32(pt.w[0]), f32(pt.w[1])), true
	case "LayerEffect":
		qx, qy := posX-insetX/scale, posY-insetY/scale
		argBuf[0] = makeVec2(qx, qy)
		res = r.callFunc(p, in, p.entryIdx, argBuf[:1])
	default:
		return [4]float32{}, false
	}
	if r.discard {
		return [4]float32{}, false
	}
	return [4]float32{f32(res.w[0]), f32(res.w[1]), f32(res.w[2]), f32(res.w[3])}, true
}

type control uint8

const (
	ctrlNext control = iota
	ctrlBreak
	ctrlContinue
	ctrlReturn
)

func (r *runner) callFunc(p *Program, in *Inputs, fnIdx int, args []val) val {
	fn := &p.funcs[fnIdx]
	base := len(r.stack)
	need := base + fn.numSlots
	if cap(r.stack) < need {
		grown := make([]val, need, max(need*2, 16))
		copy(grown, r.stack)
		r.stack = grown
	} else {
		r.stack = r.stack[:need]
	}
	for i := range fn.numParams {
		if i < len(args) {
			r.stack[base+i] = cloneVal(args[i])
		} else {
			r.stack[base+i] = zeroVal(fn.paramTyps[i])
		}
	}
	var ret val
	r.execStmts(p, in, base, fn.body, &ret)
	r.stack = r.stack[:base]
	return ret
}

func (r *runner) execStmts(p *Program, in *Inputs, base int, stmts []cStmt, ret *val) control {
	for i := range stmts {
		if c := r.execStmt(p, in, base, &stmts[i], ret); c != ctrlNext {
			return c
		}
		if r.discard {
			return ctrlReturn
		}
	}
	return ctrlNext
}

func (r *runner) execStmt(p *Program, in *Inputs, base int, st *cStmt, ret *val) control {
	switch st.kind {
	case stmtBlock:
		return r.execStmts(p, in, base, st.body, ret)
	case stmtVar:
		if st.expr == nil {
			r.stack[base+st.slot] = zeroVal(st.typ)
		} else {
			r.stack[base+st.slot] = cloneVal(r.evalExpr(p, in, base, st.expr))
		}
	case stmtAssign:
		rhs := r.evalExpr(p, in, base, st.expr)
		if st.op != "=" {
			lhs := r.evalExpr(p, in, base, st.left)
			rhs = evalBinary(st.op[:len(st.op)-1], lhs, rhs, st.left.typ)
		}
		r.assignExpr(p, in, base, st.left, rhs)
	case stmtIncDec:
		cur := r.evalExpr(p, in, base, st.left)
		var delta val
		switch cur.typ.Kind {
		case types.Float:
			delta = makeFloat(1)
		case types.Uint:
			delta = makeUint(1)
		default:
			delta = makeInt(1)
		}
		op := "+"
		if st.op == "--" {
			op = "-"
		}
		r.assignExpr(p, in, base, st.left, evalBinary(op, cur, delta, cur.typ))
	case stmtIf:
		if r.evalExpr(p, in, base, st.expr).w[0] != 0 {
			return r.execStmts(p, in, base, st.body, ret)
		}
		if len(st.els) > 0 {
			return r.execStmts(p, in, base, st.els, ret)
		}
	case stmtFor:
		if st.init != nil {
			r.execStmt(p, in, base, st.init, ret)
		}
		for range 1000000 {
			if st.expr != nil && r.evalExpr(p, in, base, st.expr).w[0] == 0 {
				break
			}
			c := r.execStmts(p, in, base, st.body, ret)
			if r.discard || c == ctrlReturn {
				return ctrlReturn
			}
			if c == ctrlBreak {
				break
			}
			if st.upd != nil {
				r.execStmt(p, in, base, st.upd, ret)
			}
		}
	case stmtWhile:
		for range 1000000 {
			if st.expr != nil && r.evalExpr(p, in, base, st.expr).w[0] == 0 {
				break
			}
			c := r.execStmts(p, in, base, st.body, ret)
			if r.discard || c == ctrlReturn {
				return ctrlReturn
			}
			if c == ctrlBreak {
				break
			}
		}
	case stmtReturn:
		if st.expr != nil {
			*ret = r.evalExpr(p, in, base, st.expr)
		}
		return ctrlReturn
	case stmtBreak:
		return ctrlBreak
	case stmtContinue:
		return ctrlContinue
	case stmtExpr:
		r.evalExpr(p, in, base, st.expr)
	}
	return ctrlNext
}

func (r *runner) assignExpr(p *Program, in *Inputs, base int, target *cExpr, rhs val) {
	switch target.kind {
	case exprLocal:
		r.stack[base+target.idx] = cloneVal(rhs)
	case exprSwizzle:
		v := r.evalExpr(p, in, base, target.a)
		bs, rs := v.slice(), rhs.slice()
		for i := 0; i < int(target.swizLen) && i < len(rs); i++ {
			if lane := int(target.swiz[i]); lane >= 0 && lane < len(bs) {
				bs[lane] = rs[i]
			}
		}
		r.assignExpr(p, in, base, target.a, v)
	case exprIndex:
		v := r.evalExpr(p, in, base, target.a)
		idx := int(int32(r.evalExpr(p, in, base, target.b).w[0]))
		bs, rs := v.slice(), rhs.slice()
		if elemN := len(rs); elemN > 0 && idx >= 0 && (idx+1)*elemN <= len(bs) {
			copy(bs[idx*elemN:(idx+1)*elemN], rs)
		}
		r.assignExpr(p, in, base, target.a, v)
	}
}

func (r *runner) evalExpr(p *Program, in *Inputs, base int, e *cExpr) val {
	switch e.kind {
	case exprLit:
		return e.lit
	case exprLocal:
		return r.stack[base+e.idx]
	case exprUniform:
		u := p.uniforms[e.idx]
		v := zeroVal(u.typ)
		copy(v.slice(), in.Uniforms[u.word:u.word+u.n])
		return v
	case exprConst:
		return p.consts[e.idx]
	case exprUnary:
		return evalUnary(e.op, r.evalExpr(p, in, base, e.a), e.typ)
	case exprBinary:
		if e.op == "&&" {
			if r.evalExpr(p, in, base, e.a).w[0] == 0 {
				return makeBool(false)
			}
			return makeBool(r.evalExpr(p, in, base, e.b).w[0] != 0)
		}
		if e.op == "||" {
			if r.evalExpr(p, in, base, e.a).w[0] != 0 {
				return makeBool(true)
			}
			return makeBool(r.evalExpr(p, in, base, e.b).w[0] != 0)
		}
		return evalBinary(e.op, r.evalExpr(p, in, base, e.a), r.evalExpr(p, in, base, e.b), e.typ)
	case exprSwizzle:
		v := r.evalExpr(p, in, base, e.a)
		bs := v.slice()
		out := zeroVal(e.typ)
		os := out.slice()
		for i := 0; i < int(e.swizLen) && i < len(os); i++ {
			if lane := int(e.swiz[i]); lane >= 0 && lane < len(bs) {
				os[i] = bs[lane]
			}
		}
		return out
	case exprIndex:
		v := r.evalExpr(p, in, base, e.a)
		idx := int(int32(r.evalExpr(p, in, base, e.b).w[0]))
		out := zeroVal(e.typ)
		bs, os := v.slice(), out.slice()
		if elemN := len(os); elemN > 0 {
			if count := len(bs) / elemN; count > 0 {
				idx = min(max(idx, 0), count-1)
				copy(os, bs[idx*elemN:(idx+1)*elemN])
			}
		}
		return out
	case exprCast:
		return evalCast(r.evalExpr(p, in, base, e.a), e.typ)
	case exprArrayLit:
		out := zeroVal(e.typ)
		os := out.slice()
		elemN := e.typ.Elem.WordCount()
		for i := range e.args {
			iv := r.evalExpr(p, in, base, &e.args[i])
			if (i+1)*elemN <= len(os) {
				copy(os[i*elemN:(i+1)*elemN], iv.slice())
			}
		}
		return out
	case exprCall:
		return r.evalCall(p, in, base, e)
	}
	return val{}
}

func (r *runner) evalCall(p *Program, in *Inputs, base int, e *cExpr) val {
	if e.callKind == callDiscard {
		r.discard = true
		return val{}
	}
	var argBuf [8]val
	var args []val
	if len(e.args) <= len(argBuf) {
		args = argBuf[:len(e.args)]
	} else {
		args = make([]val, len(e.args))
	}
	for i := range e.args {
		args[i] = r.evalExpr(p, in, base, &e.args[i])
	}

	switch e.callKind {
	case callRectSize:
		if f32(in.Uniforms[instanceWord+19]) > 0 {
			return makeVec2(f32(in.Uniforms[instanceWord+17]), f32(in.Uniforms[instanceWord+18]))
		}
		return makeVec2(f32(in.Uniforms[rectSizeWord]), f32(in.Uniforms[rectSizeWord+1]))
	case callInstanceIndex:
		return makeInt(int32(f32(in.Uniforms[instanceWord+16])))
	case callInstanceData:
		if i := int(int32(args[0].w[0])); i >= 0 && i < MaxInstanceData {
			return makeFloat(f32(in.Uniforms[instanceWord+i]))
		}
		return makeFloat(0)
	case callPixelScale:
		return makeFloat(f32(in.Uniforms[scaleWord]))
	case callImageSize:
		return makeVec2(f32(in.Uniforms[imgSizesWord+2*e.idx]), f32(in.Uniforms[imgSizesWord+2*e.idx+1]))
	case callImageAt:
		return makeVec4Arr(imageAt(in, e.idx, f32(args[0].w[0]), f32(args[0].w[1])))
	case callImageSample:
		return makeVec4Arr(imageSample(in, e.idx, f32(args[0].w[0]), f32(args[0].w[1])))
	case callLayerAt:
		return makeVec4Arr(layerAt(in, f32(args[0].w[0]), f32(args[0].w[1])))
	case callLayerSample:
		return makeVec4Arr(layerSample(in, f32(args[0].w[0]), f32(args[0].w[1])))
	case callBackdropAt:
		bx, by := backdropTexel(in, f32(args[0].w[0]), f32(args[0].w[1]))
		return makeVec4Arr(imageAt(in, BackdropImage, bx, by))
	case callBackdropSample:
		bx, by := backdropTexel(in, f32(args[0].w[0]), f32(args[0].w[1]))
		return makeVec4Arr(imageSample(in, BackdropImage, bx, by))
	case callMath1:
		return map1f(args[0], e.typ, e.fn1)
	case callMath2:
		return map2f(args[0], args[1], e.typ, e.fn2)
	case callUser:
		return r.callFunc(p, in, e.idx, args)
	}
	return evalBuiltin(e.op, args, e.typ)
}

// --- Image & backdrop bridge helpers ---

func imageAt(in *Inputs, idx int, px, py float32) [4]float32 {
	szX, szY := f32(in.Uniforms[imgSizesWord+2*idx]), f32(in.Uniforms[imgSizesWord+2*idx+1])
	if px < 0 || py < 0 || px >= szX || py >= szY || idx >= len(in.Images) || in.Images[idx] == nil {
		return [4]float32{}
	}
	img := in.Images[idx]
	w, h := img.Size()
	ix, iy := int(math.Floor(float64(px))), int(math.Floor(float64(py)))
	if ix < 0 || iy < 0 || ix >= w || iy >= h {
		return [4]float32{}
	}
	return img.At(ix, iy)
}

func imageSample(in *Inputs, idx int, px, py float32) [4]float32 {
	if idx >= len(in.Images) || in.Images[idx] == nil {
		return [4]float32{}
	}
	img := in.Images[idx]
	w, h := img.Size()
	if w <= 0 || h <= 0 {
		return [4]float32{}
	}
	szX, szY := f32(in.Uniforms[imgSizesWord+2*idx]), f32(in.Uniforms[imgSizesWord+2*idx+1])
	cx := min(max(px, float32(0.5)), max(szX-0.5, float32(0.5)))
	cy := min(max(py, float32(0.5)), max(szY-0.5, float32(0.5)))
	qx, qy := float64(cx)-0.5, float64(cy)-0.5
	fx, fy := math.Floor(qx), math.Floor(qy)
	wx, wy := float32(qx-fx), float32(qy-fy)
	x0, y0 := min(max(int(fx), 0), w-1), min(max(int(fy), 0), h-1)
	x1, y1 := min(max(int(fx)+1, 0), w-1), min(max(int(fy)+1, 0), h-1)
	p00, p10 := img.At(x0, y0), img.At(x1, y0)
	p01, p11 := img.At(x0, y1), img.At(x1, y1)
	var out [4]float32
	for k := range 4 {
		top := p00[k]*(1-wx) + p10[k]*wx
		bot := p01[k]*(1-wx) + p11[k]*wx
		out[k] = top*(1-wy) + bot*wy
	}
	return out
}

func layerAt(in *Inputs, px, py float32) [4]float32 {
	sc := f32(in.Uniforms[scaleWord])
	ix, iy := f32(in.Uniforms[insetWord]), f32(in.Uniforms[insetWord+1])
	return imageAt(in, LayerImage, px*sc+ix, py*sc+iy)
}

func layerSample(in *Inputs, px, py float32) [4]float32 {
	sc := f32(in.Uniforms[scaleWord])
	ix, iy := f32(in.Uniforms[insetWord]), f32(in.Uniforms[insetWord+1])
	qx, qy := px*sc+ix, py*sc+iy
	szX, szY := f32(in.Uniforms[imgSizesWord+2*LayerImage]), f32(in.Uniforms[imgSizesWord+2*LayerImage+1])
	if qx < 0 || qy < 0 || qx >= szX || qy >= szY {
		return [4]float32{}
	}
	return imageSample(in, LayerImage, qx, qy)
}

func backdropTexel(in *Inputs, px, py float32) (float32, float32) {
	u := in.Uniforms
	qx := f32(u[row0Word])*px + f32(u[row0Word+1])*py + f32(u[row0Word+2])
	qy := f32(u[row1Word])*px + f32(u[row1Word+1])*py + f32(u[row1Word+2])
	ax, ay, az := f32(u[areaWord]), f32(u[areaWord+1]), f32(u[areaWord+2])
	if az == 0 {
		return 0, 0
	}
	return (qx - ax) / az, (qy - ay) / az
}

// --- Operators & math builtins ---

func evalOrd[T cmp.Ordered](op string, a, b T) bool {
	switch op {
	case "<":
		return a < b
	case "<=":
		return a <= b
	case ">":
		return a > b
	case ">=":
		return a >= b
	}
	return false
}

func evalIntOp[T ~int32 | ~uint32](op string, a, b T) T {
	switch op {
	case "+":
		return a + b
	case "-":
		return a - b
	case "*":
		return a * b
	case "/":
		if b != 0 {
			return a / b
		}
	case "%":
		if b != 0 {
			return a % b
		}
	case "&":
		return a & b
	case "|":
		return a | b
	case "^":
		return a ^ b
	case "<<":
		return a << (uint32(b) & 31)
	case ">>":
		return a >> (uint32(b) & 31)
	}
	return 0
}

func evalUnary(op string, a val, retTyp types.Type) val {
	out := zeroVal(retTyp)
	n := retTyp.WordCount()
	switch op {
	case "!":
		if a.w[0] == 0 {
			out.w[0] = 1
		}
		return out
	case "-":
		sc := retTyp.ScalarType().Kind
		for i := range n {
			if sc == types.Float {
				out.w[i] = bits(-f32(a.w[i]))
			} else {
				out.w[i] = uint32(-int32(a.w[i]))
			}
		}
		return out
	case "~", "^":
		for i := range n {
			out.w[i] = ^a.w[i]
		}
		return out
	}
	return a
}

func evalBinary(op string, l, r val, retTyp types.Type) val {
	if op == "*" && (l.typ.IsMat() || r.typ.IsMat()) {
		return evalMatMul(l, r, retTyp)
	}
	switch op {
	case "==", "!=":
		n := max(l.typ.WordCount(), r.typ.WordCount())
		isF := l.typ.ScalarType().Kind == types.Float
		eq := true
		for i := range n {
			li, ri := laneAt(l, i), laneAt(r, i)
			if (isF && f32(li) != f32(ri)) || (!isF && li != ri) {
				eq = false
				break
			}
		}
		if op == "!=" {
			eq = !eq
		}
		return makeBool(eq)
	case "<", "<=", ">", ">=":
		switch l.typ.ScalarType().Kind {
		case types.Float:
			return makeBool(evalOrd(op, f32(l.w[0]), f32(r.w[0])))
		case types.Uint:
			return makeBool(evalOrd(op, l.w[0], r.w[0]))
		default:
			return makeBool(evalOrd(op, int32(l.w[0]), int32(r.w[0])))
		}
	}

	out := zeroVal(retTyp)
	n := retTyp.WordCount()
	switch retTyp.ScalarType().Kind {
	case types.Float:
		for i := range n {
			a, b := f32(laneAt(l, i)), f32(laneAt(r, i))
			var res float32
			switch op {
			case "+":
				res = a + b
			case "-":
				res = a - b
			case "*":
				res = a * b
			case "/":
				res = a / b
			}
			out.w[i] = bits(res)
		}
	case types.Uint:
		for i := range n {
			out.w[i] = evalIntOp(op, laneAt(l, i), laneAt(r, i))
		}
	default:
		for i := range n {
			out.w[i] = uint32(evalIntOp(op, int32(laneAt(l, i)), int32(laneAt(r, i))))
		}
	}
	return out
}

func evalMatMul(l, r val, retTyp types.Type) val {
	out := zeroVal(retTyp)
	if l.typ.IsMat() && r.typ.IsMat() {
		d := l.typ.Lanes()
		for col := range d {
			for row := range d {
				var sum float32
				for k := range d {
					sum += f32(l.w[k*d+row]) * f32(r.w[col*d+k])
				}
				out.w[col*d+row] = bits(sum)
			}
		}
		return out
	}
	if l.typ.IsMat() && r.typ.IsFloatVec() {
		d := l.typ.Lanes()
		for row := range d {
			var sum float32
			for col := range d {
				sum += f32(l.w[col*d+row]) * f32(r.w[col])
			}
			out.w[row] = bits(sum)
		}
		return out
	}
	if l.typ.IsFloatVec() && r.typ.IsMat() {
		d := r.typ.Lanes()
		for col := range d {
			var sum float32
			for row := range d {
				sum += f32(l.w[row]) * f32(r.w[col*d+row])
			}
			out.w[col] = bits(sum)
		}
	}
	return out
}

func evalCast(a val, target types.Type) val {
	out := zeroVal(target)
	switch target.Kind {
	case types.Float:
		switch a.typ.Kind {
		case types.Float:
			out.w[0] = a.w[0]
		case types.Int:
			out.w[0] = bits(float32(int32(a.w[0])))
		case types.Uint:
			out.w[0] = bits(float32(a.w[0]))
		case types.Bool:
			if a.w[0] != 0 {
				out.w[0] = bits(1)
			}
		}
	case types.Int, types.Uint:
		if a.typ.Kind == types.Float {
			out.w[0] = uint32(int32(f32(a.w[0])))
		} else {
			out.w[0] = a.w[0]
		}
	case types.Bool:
		if (a.typ.Kind == types.Float && f32(a.w[0]) != 0) || (a.typ.Kind != types.Float && a.w[0] != 0) {
			out.w[0] = 1
		}
	}
	return out
}

func packVec(args []val, retTyp types.Type) val {
	out := zeroVal(retTyp)
	n := retTyp.WordCount()
	scalar := retTyp.ScalarType()
	if len(args) == 1 && args[0].typ.IsScalar() {
		s := evalCast(args[0], scalar).w[0]
		for i := range n {
			out.w[i] = s
		}
		return out
	}
	idx := 0
	for _, a := range args {
		aScalar := a.typ.ScalarType()
		needCast := aScalar.Kind != scalar.Kind
		for _, w := range a.slice() {
			if idx >= n {
				break
			}
			if needCast {
				out.w[idx] = evalCast(val{typ: aScalar, w: [16]uint32{w}}, scalar).w[0]
			} else {
				out.w[idx] = w
			}
			idx++
		}
	}
	return out
}

func evalBuiltin(name string, args []val, retTyp types.Type) val {
	out := zeroVal(retTyp)
	n := retTyp.WordCount()

	switch name {
	case "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4":
		return packVec(args, retTyp)
	case "mat2", "mat3", "mat4":
		d := retTyp.Lanes()
		if len(args) == 1 && args[0].typ.IsScalar() {
			s := evalCast(args[0], types.TypeFloat).w[0]
			for i := range d {
				out.w[i*d+i] = s
			}
			return out
		}
		idx := 0
		for _, a := range args {
			for _, w := range a.slice() {
				if idx < d*d {
					out.w[idx] = w
					idx++
				}
			}
		}
		return out
	case "abs":
		for i := range n {
			v := int32(args[0].w[i])
			if v < 0 {
				v = -v
			}
			out.w[i] = uint32(v)
		}
		return out
	case "sign":
		for i := range n {
			if v := int32(args[0].w[i]); v > 0 {
				out.w[i] = 1
			} else if v < 0 {
				out.w[i] = ^uint32(0)
			}
		}
		return out
	case "clamp":
		for i := range n {
			x, lo, hi := f32(laneAt(args[0], i)), f32(laneAt(args[1], i)), f32(laneAt(args[2], i))
			out.w[i] = bits(min(max(x, lo), hi))
		}
		return out
	case "mix":
		for i := range n {
			a, b, t := f32(laneAt(args[0], i)), f32(laneAt(args[1], i)), f32(laneAt(args[2], i))
			out.w[i] = bits(a*(1-t) + b*t)
		}
		return out
	case "step":
		return map2f(args[0], args[1], retTyp, func(edge, x float64) float64 {
			if x < edge {
				return 0
			}
			return 1
		})
	case "smoothstep":
		for i := range n {
			e0, e1, x := f32(laneAt(args[0], i)), f32(laneAt(args[1], i)), f32(laneAt(args[2], i))
			k := (x - e0) / (e1 - e0)
			if !(k > 0) {
				k = 0
			} else if k > 1 {
				k = 1
			}
			out.w[i] = bits(k * k * (3 - 2*k))
		}
		return out
	case "length":
		var sum float64
		for i := range args[0].typ.WordCount() {
			v := float64(f32(args[0].w[i]))
			sum += v * v
		}
		return makeFloat(float32(math.Sqrt(sum)))
	case "distance":
		var sum float64
		for i := range args[0].typ.WordCount() {
			d := float64(f32(args[0].w[i]) - f32(args[1].w[i]))
			sum += d * d
		}
		return makeFloat(float32(math.Sqrt(sum)))
	case "dot":
		var sum float64
		for i := range args[0].typ.WordCount() {
			sum += float64(f32(args[0].w[i])) * float64(f32(args[1].w[i]))
		}
		return makeFloat(float32(sum))
	case "cross":
		ax, ay, az := f32(args[0].w[0]), f32(args[0].w[1]), f32(args[0].w[2])
		bx, by, bz := f32(args[1].w[0]), f32(args[1].w[1]), f32(args[1].w[2])
		return makeVec3(ay*bz-az*by, az*bx-ax*bz, ax*by-ay*bx)
	case "normalize":
		var sum float64
		for i := range n {
			v := float64(f32(args[0].w[i]))
			sum += v * v
		}
		inv := float32(1.0 / math.Sqrt(sum))
		for i := range n {
			out.w[i] = bits(f32(args[0].w[i]) * inv)
		}
		return out
	case "reflect":
		var d float32
		for i := range n {
			d += f32(args[0].w[i]) * f32(args[1].w[i])
		}
		for i := range n {
			out.w[i] = bits(f32(args[0].w[i]) - 2*d*f32(args[1].w[i]))
		}
		return out
	case "refract":
		eta := f32(args[2].w[0])
		var d float32
		for i := range n {
			d += f32(args[0].w[i]) * f32(args[1].w[i])
		}
		if k := 1 - eta*eta*(1-d*d); k >= 0 {
			sk := float32(math.Sqrt(float64(k)))
			for i := range n {
				out.w[i] = bits(eta*f32(args[0].w[i]) - (eta*d+sk)*f32(args[1].w[i]))
			}
		}
		return out
	}
	return out
}

func map1f(a val, retTyp types.Type, fn func(float64) float64) val {
	out := zeroVal(retTyp)
	for i := range retTyp.WordCount() {
		out.w[i] = bits(float32(fn(float64(f32(laneAt(a, i))))))
	}
	return out
}

func map2f(a, b val, retTyp types.Type, fn func(float64, float64) float64) val {
	out := zeroVal(retTyp)
	for i := range retTyp.WordCount() {
		out.w[i] = bits(float32(fn(float64(f32(laneAt(a, i))), float64(f32(laneAt(b, i))))))
	}
	return out
}

func laneAt(v val, i int) uint32 {
	if v.typ.WordCount() == 1 {
		return v.w[0]
	}
	return v.w[i]
}

func swizzleLane(c byte) int {
	switch c {
	case 'x', 'r', 's':
		return 0
	case 'y', 'g', 't':
		return 1
	case 'z', 'b', 'p':
		return 2
	case 'w', 'a', 'q':
		return 3
	}
	return -1
}

func parseConst(t types.Type, lit string) val {
	switch t.Kind {
	case types.Int:
		v, _ := strconv.ParseInt(lit, 0, 64)
		return makeInt(int32(v))
	case types.Bool:
		return makeBool(lit == "true")
	default:
		v, _ := strconv.ParseFloat(lit, 64)
		return makeFloat(float32(v))
	}
}

func f32(w uint32) float32  { return math.Float32frombits(w) }
func bits(x float32) uint32 { return math.Float32bits(x) }
