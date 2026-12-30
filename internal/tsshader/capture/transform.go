package capture

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/MoeForge/moejs/syntax"
)

func hasShaderConstructs(src string) bool {
	return strings.Contains(src, "use gpu") ||
		strings.Contains(src, "use shader") ||
		strings.Contains(src, "shader(") ||
		strings.Contains(src, "shader.color(") ||
		strings.Contains(src, "shader.layer(") ||
		strings.Contains(src, "shader.distort(") ||
		strings.Contains(src, "shader.material(") ||
		strings.Contains(src, "ShaderMaterial")
}

func buildMetaJS(tf *Func) string {
	idJSON, _ := json.Marshal(tf.ID)
	nameJSON, _ := json.Marshal(tf.Name)
	var ext strings.Builder
	ext.WriteString("()=>({")
	for idx, fv := range tf.FreeVars {
		if idx > 0 {
			ext.WriteByte(',')
		}
		ext.WriteString(fv)
	}
	ext.WriteString("})")
	return fmt.Sprintf("{id:%s,name:%s,ext:%s}", idJSON, nameJSON, ext.String())
}

type textEdit struct {
	pos, end int
	repl     string
}

// TransformJS parses esbuild-transpiled ES2022 JS using moejs/syntax's AST & scope
// resolver, registering Func entries for `"use gpu"` helpers and inline `shader[.<kind>](...)`
// callbacks and applying exact byte-span rewrites.
func TransformJS(filename, jsSrc string) (string, error) {
	if !hasShaderConstructs(jsSrc) {
		return jsSrc, nil
	}
	mod, err := syntax.ParseModule(filename, jsSrc, syntax.Options{})
	if err != nil {
		return "", fmt.Errorf("%s: parse JS for GPU shader transform: %w", filename, err)
	}

	var edits []textEdit
	var walkErr error
	consumed := adt.NewSet[*syntax.Function]()

	registerFunc := func(fn *syntax.Function, name string) (string, bool) {
		consumed.Add(fn)
		tf, err := ConvertSyntaxFunc(mod.File, fn, name)
		if err != nil {
			walkErr = err
			return "", false
		}
		Register(tf)
		return buildMetaJS(tf), true
	}

	var walk func(n syntax.Node, enclosingName string)
	rewriteMaterial3DObject := func(obj *syntax.ObjectLit, enclosingName string) {
		for _, prop := range obj.Props {
			if prop == nil || prop.Computed || (prop.Kind != syntax.PropInit && prop.Kind != syntax.PropMethod) {
				walk(prop, enclosingName)
				continue
			}
			keyName := propKeyName(prop.Key)
			if keyName == "displace" || keyName == "surface" {
				if fnVal, isFn := prop.Value.(*syntax.Function); isFn && !consumed.Has(fnVal) {
					name := keyName
					if enclosingName != "" {
						name = enclosingName + "." + keyName
					}
					metaJS, ok := registerFunc(fnVal, name)
					if !ok {
						return
					}
					if prop.Kind == syntax.PropMethod {
						edits = append(edits, textEdit{
							pos:  prop.Pos,
							end:  prop.End,
							repl: fmt.Sprintf("%s:__gpu(function(){},%s)", keyName, metaJS),
						})
					} else {
						edits = append(edits, textEdit{
							pos:  fnVal.Pos,
							end:  fnVal.End,
							repl: fmt.Sprintf("__gpu(%s,%s)", jsSrc[fnVal.Pos:fnVal.End], metaJS),
						})
					}
					continue
				}
			}
			walk(prop.Value, enclosingName)
		}
	}

	walk = func(n syntax.Node, enclosingName string) {
		if n == nil || walkErr != nil {
			return
		}
		switch node := n.(type) {
		case *syntax.Module:
			for _, st := range node.Body {
				walk(st, "")
			}

		case *syntax.ExportDecl:
			walk(node.Decl, enclosingName)

		case *syntax.ExportDefault:
			if fd, ok := node.Decl.(*syntax.FuncDecl); ok {
				if fd.Func != nil && extractFuncDirective(fd.Func) != "" {
					metaJS, ok := registerFunc(fd.Func, "default")
					if !ok {
						return
					}
					if fd.Func.Name != nil && fd.Func.Name.Name != "" {
						edits = append(edits, textEdit{
							pos:  fd.End,
							end:  fd.End,
							repl: fmt.Sprintf(";__gpu(%s,%s);", fd.Func.Name.Name, metaJS),
						})
					} else {
						edits = append(edits, textEdit{
							pos:  fd.Pos,
							end:  fd.End,
							repl: fmt.Sprintf("__gpu(%s,%s)", jsSrc[fd.Pos:fd.End], metaJS),
						})
					}
					return
				}
			}
			walk(node.Decl, "default")

		case *syntax.FuncDecl:
			fn := node.Func
			if fn == nil {
				return
			}
			fnName := enclosingName
			if fn.Name != nil && fn.Name.Name != "" {
				fnName = fn.Name.Name
			}
			if extractFuncDirective(fn) != "" {
				if metaJS, ok := registerFunc(fn, fnName); ok {
					edits = append(edits, textEdit{
						pos:  node.End,
						end:  node.End,
						repl: fmt.Sprintf(";__gpu(%s,%s);", fn.Name.Name, metaJS),
					})
				}
				return
			}
			if fn.Body != nil {
				for _, st := range fn.Body.Body {
					walk(st, fnName)
				}
			}

		case *syntax.VarDecl:
			for _, d := range node.Decls {
				dName := enclosingName
				if id, ok := d.Target.(*syntax.Ident); ok && id.Name != "" {
					dName = id.Name
				}
				walk(d.Init, dName)
			}

		case *syntax.NewExpr:
			if isShaderMaterialExpr(node.Callee) && len(node.Args) >= 1 {
				if objLit, ok := node.Args[0].(*syntax.ObjectLit); ok {
					rewriteMaterial3DObject(objLit, enclosingName)
					for _, extra := range node.Args[1:] {
						walk(extra, enclosingName)
					}
					return
				}
			}
			walk(node.Callee, enclosingName)
			for _, a := range node.Args {
				walk(a, enclosingName)
			}

		case *syntax.CallExpr:
			if sub, ok := matchShaderCall(node); ok && len(node.Args) >= 1 {
				if fnArg, isFn := node.Args[0].(*syntax.Function); isFn {
					metaJS, ok := registerFunc(fnArg, enclosingName)
					if !ok {
						return
					}
					_, fnArgEnd := fnArg.Range()
					edits = append(edits, textEdit{
						pos:  node.Pos,
						end:  fnArgEnd,
						repl: "shader" + sub + ".__ast(" + metaJS,
					})
					for _, extra := range node.Args[1:] {
						walk(extra, enclosingName)
					}
					return
				}
				if sub == ".material" {
					if objLit, isObj := node.Args[0].(*syntax.ObjectLit); isObj {
						rewriteMaterial3DObject(objLit, enclosingName)
						for _, extra := range node.Args[1:] {
							walk(extra, enclosingName)
						}
						return
					}
				}
			}
			if isJSXShaderMaterialCall(node) && len(node.Args) >= 2 {
				if objLit, isObj := node.Args[1].(*syntax.ObjectLit); isObj {
					rewriteMaterial3DObject(objLit, enclosingName)
					for _, extra := range node.Args[2:] {
						walk(extra, enclosingName)
					}
					return
				}
			}
			walk(node.Callee, enclosingName)
			for _, a := range node.Args {
				walk(a, enclosingName)
			}

		case *syntax.Function:
			if consumed.Has(node) {
				return
			}
			fnName := enclosingName
			if node.Name != nil && node.Name.Name != "" {
				fnName = node.Name.Name
			}
			if extractFuncDirective(node) != "" {
				if metaJS, ok := registerFunc(node, fnName); ok {
					edits = append(edits, textEdit{
						pos:  node.Pos,
						end:  node.End,
						repl: fmt.Sprintf("__gpu(%s,%s)", jsSrc[node.Pos:node.End], metaJS),
					})
				}
				return
			}
			if node.Body != nil {
				for _, st := range node.Body.Body {
					walk(st, fnName)
				}
			} else if node.ExprBody != nil {
				walk(node.ExprBody, fnName)
			}

		default:
			syntax.Inspect(n, func(child syntax.Node) bool {
				if child == nil || child == n || walkErr != nil {
					return child == n
				}
				switch child.(type) {
				case *syntax.FuncDecl, *syntax.VarDecl, *syntax.CallExpr, *syntax.NewExpr, *syntax.Function, *syntax.ExportDecl, *syntax.ExportDefault:
					walk(child, enclosingName)
					return false
				}
				return true
			})
		}
	}

	walk(mod, "")
	if walkErr != nil {
		return "", walkErr
	}
	if len(edits) == 0 {
		return jsSrc, nil
	}

	sort.Slice(edits, func(i, j int) bool {
		if edits[i].pos != edits[j].pos {
			return edits[i].pos > edits[j].pos
		}
		return edits[i].end > edits[j].end
	})
	out := jsSrc
	for _, ed := range edits {
		out = out[:ed.pos] + ed.repl + out[ed.end:]
	}
	return out, nil
}

func isShaderIdent(id *syntax.Ident) bool {
	if id == nil || id.Name != "shader" {
		return false
	}
	return id.Binding == nil || id.Binding.Kind == syntax.BindImport
}

func matchShaderCall(call *syntax.CallExpr) (sub string, ok bool) {
	if id, isID := call.Callee.(*syntax.Ident); isID && isShaderIdent(id) {
		return "", true
	}
	if mem, isMem := call.Callee.(*syntax.MemberExpr); isMem && !mem.Computed {
		if obj, isObj := mem.Object.(*syntax.Ident); isObj && isShaderIdent(obj) {
			if prop, isProp := mem.Prop.(*syntax.Ident); isProp {
				switch prop.Name {
				case "color", "layer", "distort", "material":
					return "." + prop.Name, true
				}
			}
		}
	}
	return "", false
}

func propKeyName(k syntax.Expr) string {
	switch x := k.(type) {
	case *syntax.Ident:
		return x.Name
	case *syntax.StringLit:
		return x.Value
	}
	return ""
}

func isShaderMaterialExpr(e syntax.Expr) bool {
	switch x := e.(type) {
	case *syntax.Ident:
		return x.Name == "ShaderMaterial" && (x.Binding == nil || x.Binding.Kind == syntax.BindImport)
	case *syntax.MemberExpr:
		if !x.Computed {
			if prop, ok := x.Prop.(*syntax.Ident); ok && prop.Name == "ShaderMaterial" {
				return true
			}
		}
	}
	return false
}

func isJSXShaderMaterialCall(call *syntax.CallExpr) bool {
	if len(call.Args) < 2 {
		return false
	}
	calleeName := ""
	switch c := call.Callee.(type) {
	case *syntax.Ident:
		calleeName = c.Name
	case *syntax.MemberExpr:
		if !c.Computed {
			if prop, ok := c.Prop.(*syntax.Ident); ok {
				calleeName = prop.Name
			}
		}
	}
	switch calleeName {
	case "jsx", "jsxs", "jsxDEV", "createElement", "_jsx", "_jsxs":
		return isShaderMaterialExpr(call.Args[0])
	}
	return false
}
