// Package codegen provides a shared C-like IR statement and expression printer
// parameterized by target shader language Dialect (HLSL, MSL, GLSL) plus shared
// 2D/3D bridge helpers so all backends maintain a single source of truth.
package codegen

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// Dialect describes the syntax differences of a target GPU shading language.
type Dialect struct {
	TypeName         func(types.Type) string
	SafeIdent        func(string) string
	FuncName         func(string) string
	FuncQualifier    string // e.g. "inline " for MSL
	ExtraParams      string // e.g. "_AM2D_ENV_PARAMS" for MSL
	ArrayParamPrefix string // e.g. "thread " for MSL
	ContextTypeName  string // e.g. "VertCtx3D" / "SurfCtx3D" for 3D stages
	FloatSuffix      string // "f" for MSL, "" for HLSL/GLSL
	ZeroArrayInit    string // " = {}" for MSL, "" for HLSL/GLSL
	ZeroInit         func(types.Type) string
	DiscardStmt      func(indent string, ret types.Type) string
	FormatIdent      func(name string, isLocal bool) string
	FormatBinary     func(x *ir.Binary, left, right string) (string, bool)
	FormatIndex      func(x *ir.Index, base, idx string) string
	FormatCast       func(target types.Type, expr string) string
	FormatArrayLit   func(elem types.Type, items []string) string
	FormatCall       func(x *ir.Call, args []string) string
}

// EmitFunc emits one IR function declaration and body using d.
func EmitFunc(b *strings.Builder, d *Dialect, fn *ir.Func) {
	p := &printer{
		d:       d,
		locals:  make(map[string]bool, len(fn.Params)+8),
		retType: fn.Return,
	}
	params := make([]string, 0, len(fn.Params)+1)
	if d.ExtraParams != "" {
		params = append(params, d.ExtraParams)
	}
	for _, param := range fn.Params {
		p.locals[param.Name] = true
		safe := d.safe(param.Name)
		if param.Type.Kind == types.Array && param.Type.Elem != nil {
			params = append(params, fmt.Sprintf("%s%s %s[%d]", d.ArrayParamPrefix, d.TypeName(*param.Type.Elem), safe, param.Type.ArrayLen))
		} else {
			tn := d.TypeName(param.Type)
			if param.Type.Kind == types.Context && d.ContextTypeName != "" {
				tn = d.ContextTypeName
			}
			params = append(params, tn+" "+safe)
		}
	}
	ret := "void"
	if fn.Return.Kind != types.Void && fn.Return.Kind != types.Unknown {
		ret = d.TypeName(fn.Return)
	}
	fnName := fn.Name
	if d.FuncName != nil {
		fnName = d.FuncName(fn.Name)
	}
	fmt.Fprintf(b, "%s%s %s(%s) {\n", d.FuncQualifier, ret, fnName, strings.Join(params, ", "))
	p.emitStmts(b, fn.Body, "    ")
	b.WriteByte('}')
}

func (d *Dialect) safe(name string) string {
	if d.SafeIdent != nil {
		return d.SafeIdent(name)
	}
	return name
}

type printer struct {
	d       *Dialect
	locals  map[string]bool
	retType types.Type
}

func (p *printer) emitStmts(b *strings.Builder, stmts []ir.Stmt, indent string) {
	for _, s := range stmts {
		p.emitStmt(b, s, indent)
	}
}

func (p *printer) emitStmt(b *strings.Builder, s ir.Stmt, indent string) {
	d := p.d
	switch st := s.(type) {
	case *ir.BlockStmt:
		b.WriteString(indent + "{\n")
		p.emitStmts(b, st.Body, indent+"    ")
		b.WriteString(indent + "}\n")
	case *ir.VarStmt:
		p.locals[st.Name] = true
		safe := d.safe(st.Name)
		if st.Type.Kind == types.Array && st.Type.Elem != nil {
			elemName := d.TypeName(*st.Type.Elem)
			if st.Init == nil {
				fmt.Fprintf(b, "%s%s %s[%d]%s;\n", indent, elemName, safe, st.Type.ArrayLen, d.ZeroArrayInit)
			} else {
				fmt.Fprintf(b, "%s%s %s[%d] = %s;\n", indent, elemName, safe, st.Type.ArrayLen, p.emitExpr(st.Init))
			}
		} else if st.Init == nil {
			fmt.Fprintf(b, "%s%s %s = %s;\n", indent, d.TypeName(st.Type), safe, d.ZeroInit(st.Type))
		} else {
			fmt.Fprintf(b, "%s%s %s = %s;\n", indent, d.TypeName(st.Type), safe, p.emitExpr(st.Init))
		}
	case *ir.AssignStmt:
		fmt.Fprintf(b, "%s%s %s %s;\n", indent, p.emitExpr(st.Left), st.Op, p.emitExpr(st.Right))
	case *ir.IncDecStmt:
		fmt.Fprintf(b, "%s%s%s;\n", indent, p.emitExpr(st.X), st.Op)
	case *ir.IfStmt:
		fmt.Fprintf(b, "%sif (%s) {\n", indent, p.emitExpr(st.Cond))
		p.emitStmts(b, st.Then, indent+"    ")
		if len(st.Else) == 1 {
			if elseIf, ok := st.Else[0].(*ir.IfStmt); ok {
				var sub strings.Builder
				p.emitStmt(&sub, elseIf, indent)
				b.WriteString(indent + "} else " + strings.TrimLeft(sub.String(), "\t "))
				return
			}
		}
		if len(st.Else) > 0 {
			b.WriteString(indent + "} else {\n")
			p.emitStmts(b, st.Else, indent+"    ")
		}
		b.WriteString(indent + "}\n")
	case *ir.ForStmt:
		initStr, condStr, updStr := "", "", ""
		if st.Init != nil {
			initStr = strings.TrimSuffix(strings.TrimSpace(p.emitStmtInline(st.Init)), ";")
		}
		if st.Cond != nil {
			condStr = p.emitExpr(st.Cond)
		}
		if st.Update != nil {
			updStr = strings.TrimSuffix(strings.TrimSpace(p.emitStmtInline(st.Update)), ";")
		}
		fmt.Fprintf(b, "%sfor (%s; %s; %s) {\n", indent, initStr, condStr, updStr)
		p.emitStmts(b, st.Body, indent+"    ")
		b.WriteString(indent + "}\n")
	case *ir.WhileStmt:
		fmt.Fprintf(b, "%swhile (%s) {\n", indent, p.emitExpr(st.Cond))
		p.emitStmts(b, st.Body, indent+"    ")
		b.WriteString(indent + "}\n")
	case *ir.ReturnStmt:
		if st.Value == nil {
			b.WriteString(indent + "return;\n")
		} else {
			fmt.Fprintf(b, "%sreturn %s;\n", indent, p.emitExpr(st.Value))
		}
	case *ir.BreakStmt:
		b.WriteString(indent + "break;\n")
	case *ir.ContStmt:
		b.WriteString(indent + "continue;\n")
	case *ir.ExprStmt:
		if call, ok := st.Expr.(*ir.Call); ok && call.Callee == "discard" {
			b.WriteString(d.DiscardStmt(indent, p.retType))
			return
		}
		fmt.Fprintf(b, "%s%s;\n", indent, p.emitExpr(st.Expr))
	}
}

func (p *printer) emitStmtInline(s ir.Stmt) string {
	var b strings.Builder
	p.emitStmt(&b, s, "")
	return strings.TrimSuffix(b.String(), "\n")
}

func (p *printer) emitExpr(ex ir.Expr) string {
	d := p.d
	switch x := ex.(type) {
	case *ir.LitFloat:
		return FormatFloat(x.Val, d.FloatSuffix)
	case *ir.LitInt:
		return strconv.FormatInt(x.Val, 10)
	case *ir.LitBool:
		if x.Val {
			return "true"
		}
		return "false"
	case *ir.Ident:
		if d.FormatIdent != nil {
			return d.FormatIdent(x.Name, p.locals[x.Name])
		}
		return d.safe(x.Name)
	case *ir.Unary:
		return "(" + x.Op + p.emitExpr(x.X) + ")"
	case *ir.Binary:
		left, right := p.emitExpr(x.Left), p.emitExpr(x.Right)
		if d.FormatBinary != nil {
			if out, ok := d.FormatBinary(x, left, right); ok {
				return out
			}
		}
		return "(" + left + " " + x.Op + " " + right + ")"
	case *ir.Swizzle:
		return p.emitExpr(x.X) + "." + x.Fields
	case *ir.Index:
		base, idx := p.emitExpr(x.X), p.emitExpr(x.Index)
		if d.FormatIndex != nil {
			return d.FormatIndex(x, base, idx)
		}
		return base + "[" + idx + "]"
	case *ir.Cast:
		return d.FormatCast(x.Target, p.emitExpr(x.X))
	case *ir.Call:
		args := make([]string, len(x.Args))
		for i, a := range x.Args {
			args[i] = p.emitExpr(a)
		}
		return d.FormatCall(x, args)
	case *ir.ArrayLit:
		items := make([]string, len(x.Items))
		for i, it := range x.Items {
			items[i] = p.emitExpr(it)
		}
		if d.FormatArrayLit != nil {
			return d.FormatArrayLit(x.Elem, items)
		}
		return "{ " + strings.Join(items, ", ") + " }"
	}
	return ""
}

// FormatFloat formats a float64 literal with an optional suffix ("f" for MSL).
func FormatFloat(v float64, suffix string) string {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return "0.0" + suffix
	}
	s := strconv.FormatFloat(v, 'g', -1, 64)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s + suffix
}

// MapSamplerCall3D maps 3D image0..6 sampler builtins to the shared HLSL/MSL 3D runtime helpers.
func MapSamplerCall3D(callee string, isVert bool) (string, bool) {
	if !strings.HasPrefix(callee, "image") || len(callee) < 7 {
		return "", false
	}
	d := callee[5]
	if d < '0' || d > '6' {
		return "", false
	}
	idx := string(d)
	switch callee[6:] {
	case "Sample":
		if isVert {
			return "_amSampleTexVS_" + idx, true
		}
		return "_amSampleTexPS_" + idx, true
	case "SampleRaw":
		if isVert {
			return "_amSampleTexRawVS_" + idx, true
		}
		return "_amSampleTexRawPS_" + idx, true
	case "At":
		return "_amTexAt_" + idx, true
	case "Size":
		return "_amTexSize_" + idx, true
	}
	return "", false
}

// ParseImageBridge2D recognizes image0..3Size/At/Sample and returns its slot index (0..3) and op.
func ParseImageBridge2D(name string) (idx int, op string, ok bool) {
	if !strings.HasPrefix(name, "image") || len(name) < 8 {
		return 0, "", false
	}
	d := name[5]
	if d < '0' || d > '3' {
		return 0, "", false
	}
	switch name[6:] {
	case "Size", "At", "Sample":
		return int(d - '0'), name[6:], true
	}
	return 0, "", false
}

// IsBridge2D reports whether callee is a 2D bridge runtime function.
func IsBridge2D(callee string) bool {
	if _, _, ok := ParseImageBridge2D(callee); ok {
		return true
	}
	switch callee {
	case "rectSize", "instanceIndex", "instanceData", "pixelScale",
		"layerAt", "layerSample", "backdropAt", "backdropSample":
		return true
	}
	return false
}

// RoundUp rounds x up to the next multiple of a (for a > 1).
func RoundUp(x, a int) int {
	if a <= 1 {
		return x
	}
	return (x + a - 1) / a * a
}
