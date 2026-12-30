// Package capture extracts GPU shader ASTs from esbuild-transpiled ES2022 JS via
// moejs/syntax, manages the immutable function registry, and models runtime closure captures.
package capture

import (
	"fmt"
	"hash/fnv"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/MoeForge/moejs/syntax"
)

// ParamBinding represents one destructured property binding inside an object parameter.
type ParamBinding struct {
	Key   string
	Local string
}

// Param describes one function parameter (simple identifier or destructured object).
type Param struct {
	Name         string
	Destructured []ParamBinding
}

// Func holds the immutable moejs/syntax AST and resolved lexical capture metadata
// for a GPU shader entry or `"use gpu"` helper function.
type Func struct {
	ID         string
	Name       string
	File       string
	Line       int
	Directive  string // "use gpu" | "use shader" | ""
	SyntaxFile *syntax.File
	Params     []Param
	Body       []syntax.Stmt
	ExprBody   syntax.Expr
	FreeVars   []string        // unique free identifiers captured from outer scopes
	TopConsts  adt.Set[string] // subset of FreeVars that are module-level const bindings
}

var funcRegistry adt.SyncMap[string, *Func]

// Register stores an immutable parsed Func in the process-wide registry.
func Register(fn *Func) string {
	if fn.ID == "" {
		h := fnv.New64a()
		_, _ = h.Write([]byte(fn.File))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(fn.Name))
		_, _ = h.Write([]byte{0})
		fmt.Fprintf(h, "%d", fn.Line)
		fn.ID = fmt.Sprintf("%s:%s#%08x", fn.File, fn.Name, uint32(h.Sum64()))
	}
	funcRegistry.Store(fn.ID, fn)
	return fn.ID
}

// Lookup retrieves a previously registered Func by ID.
func Lookup(id string) (*Func, bool) {
	return funcRegistry.Load(id)
}

func contentID(file, name, rawSrc string, line int) string {
	h := fnv.New64a()
	_, _ = h.Write([]byte(file))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(name))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(rawSrc))
	if name == "" {
		name = fmt.Sprintf("L%d", line)
	}
	return fmt.Sprintf("%s:%s#%08x", file, name, uint32(h.Sum64()))
}

// ConvertSyntaxFunc extracts a Func directly from a parsed *syntax.Function
// without copying the AST, reusing moejs/syntax's scope & binding resolution to
// compute free variables and module-level consts.
func ConvertSyntaxFunc(file *syntax.File, fn *syntax.Function, fallbackName string) (*Func, error) {
	name := fallbackName
	if fn.Name != nil && fn.Name.Name != "" {
		name = fn.Name.Name
	}
	line := file.Line(fn.Pos)
	rawSrc := ""
	if fn.Pos >= 0 && fn.End <= len(file.Src) && fn.End >= fn.Pos {
		rawSrc = file.Src[fn.Pos:fn.End]
	}

	tf := &Func{
		ID:         contentID(file.Name, name, rawSrc, line),
		Name:       name,
		File:       file.Name,
		Line:       line,
		Directive:  extractFuncDirective(fn),
		SyntaxFile: file,
	}

	for _, pat := range fn.Params {
		p, err := convertSyntaxParam(file, pat)
		if err != nil {
			return nil, err
		}
		tf.Params = append(tf.Params, p)
	}

	if fn.Body != nil {
		body := fn.Body.Body
		if len(body) > 0 && isDirectiveStmt(body[0]) {
			body = body[1:]
		}
		tf.Body = body
	} else if fn.ExprBody != nil {
		tf.ExprBody = fn.ExprBody
	}

	seenFree := adt.NewSet[string]()
	topConsts := adt.NewSet[string]()
	recordIdent := func(id *syntax.Ident) {
		if id == nil || id.Name == "" {
			return
		}
		b := id.Binding
		if b != nil && fn.Scope != nil && isScopeInside(b.Scope, fn.Scope) {
			return
		}
		if shaderReservedBuiltins.Has(id.Name) && (b == nil || b.Kind == syntax.BindImport) {
			return
		}
		if seenFree.AddNew(id.Name) {
			tf.FreeVars = append(tf.FreeVars, id.Name)
		}
		if b != nil && b.Scope != nil && b.Scope.Kind == syntax.ScopeModule && b.Kind == syntax.BindConst {
			topConsts.Add(id.Name)
		}
	}

	var scanNode func(n syntax.Node)
	scanNode = func(n syntax.Node) {
		if n == nil {
			return
		}
		syntax.Inspect(n, func(cur syntax.Node) bool {
			if cur == nil {
				return false
			}
			switch x := cur.(type) {
			case *syntax.MemberExpr:
				scanNode(x.Object)
				if x.Computed {
					scanNode(x.Prop)
				}
				return false
			case *syntax.Declarator:
				scanNode(x.Init)
				return false
			case *syntax.Property:
				if x.Computed {
					scanNode(x.Key)
				}
				scanNode(x.Value)
				return false
			case *syntax.Ident:
				recordIdent(x)
				return false
			}
			return true
		})
	}
	for _, st := range tf.Body {
		scanNode(st)
	}
	if tf.ExprBody != nil {
		scanNode(tf.ExprBody)
	}
	if len(topConsts) > 0 {
		tf.TopConsts = topConsts
	}
	return tf, nil
}

func nodePos(n syntax.Node) int {
	if n == nil {
		return 0
	}
	pos, _ := n.Range()
	return pos
}

func isDirectiveStmt(s syntax.Stmt) bool {
	es, ok := s.(*syntax.ExprStmt)
	if !ok {
		return false
	}
	sl, ok := es.X.(*syntax.StringLit)
	return ok && (sl.Value == "use gpu" || sl.Value == "use shader" || sl.Value == "use strict")
}

func extractFuncDirective(fn *syntax.Function) string {
	if fn == nil || fn.Body == nil || len(fn.Body.Body) == 0 {
		return ""
	}
	if es, ok := fn.Body.Body[0].(*syntax.ExprStmt); ok {
		if sl, ok := es.X.(*syntax.StringLit); ok {
			if sl.Value == "use gpu" || sl.Value == "use shader" {
				return sl.Value
			}
		}
	}
	return ""
}

func convertSyntaxParam(file *syntax.File, pat syntax.Pattern) (Param, error) {
	if ap, ok := pat.(*syntax.AssignPattern); ok {
		pat = ap.Target
	}
	switch p := pat.(type) {
	case *syntax.Ident:
		return Param{Name: p.Name}, nil
	case *syntax.ObjectPattern:
		var bindings []ParamBinding
		for _, prop := range p.Props {
			var key string
			if id, ok := prop.Key.(*syntax.Ident); ok {
				key = id.Name
			} else if sl, ok := prop.Key.(*syntax.StringLit); ok {
				key = sl.Value
			} else {
				return Param{}, fmt.Errorf("%s:%d: unsupported destructured shader parameter key", file.Name, file.Line(nodePos(prop)))
			}
			val := prop.Value
			if ap, ok := val.(*syntax.AssignPattern); ok {
				val = ap.Target
			}
			locID, ok := val.(*syntax.Ident)
			if !ok {
				return Param{}, fmt.Errorf("%s:%d: nested destructuring is not supported in shader parameters", file.Name, file.Line(nodePos(prop)))
			}
			bindings = append(bindings, ParamBinding{Key: key, Local: locID.Name})
		}
		return Param{Destructured: bindings}, nil
	default:
		return Param{}, fmt.Errorf("%s:%d: unsupported shader parameter pattern", file.Name, file.Line(nodePos(pat)))
	}
}

func isScopeInside(inner, ancestor *syntax.Scope) bool {
	for s := inner; s != nil; s = s.Parent {
		if s == ancestor {
			return true
		}
	}
	return false
}

var shaderReservedBuiltins = adt.NewSet(
	"true", "false", "null", "undefined", "Math",
	"vec2", "vec3", "vec4",
	"ivec2", "ivec3", "ivec4",
	"uvec2", "uvec3", "uvec4",
	"mat2", "mat3", "mat4",
	"float", "int", "uint", "bool",
	"sin", "cos", "tan", "asin", "acos", "atan", "atan2",
	"pow", "exp", "exp2", "log", "log2", "sqrt", "inversesqrt",
	"abs", "sign", "floor", "ceil", "trunc", "fract", "mod",
	"min", "max", "clamp", "saturate", "mix", "step", "smoothstep",
	"length", "distance", "dot", "cross", "normalize",
	"reflect", "refract", "dfdx", "dfdy", "fwidth", "discard",
	"add", "sub", "mul", "div", "scale", "neg",
	"comptime",
)
