// Package mslgen emits Apple Metal Shading Language (MSL 2.0+) shaders
// directly from validated ir.Module trees for both 2D shaders/effects and
// 3D custom materials.
package mslgen

import (
	"fmt"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/hlslgen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// EmittedMaterial3D holds the MSL snippets for a custom 3D material shader.
type EmittedMaterial3D struct {
	MSLUniforms string
	MSLDisplace string
	MSLSurface  string
}

// EmitMaterial3D prints a validated Material3D *ir.Module into MSL snippets
// whose uniform unpacker reads the exact same packed byte layout as hlslgen.
func EmitMaterial3D(mod *ir.Module, layout hlslgen.UniformLayout) EmittedMaterial3D {
	uniformSet := adt.NewSetWithCap[string](len(layout.Slots))
	for _, sl := range layout.Slots {
		uniformSet.Add(sl.Name)
	}

	uSrc := emitUniformUnpacker(layout)

	emitStage := func(entry *ir.Func, helpers []*ir.Func, isVert bool) string {
		if entry == nil {
			return ""
		}
		helperSet := adt.NewSetWithCap[string](len(helpers))
		for _, h := range helpers {
			helperSet.Add(h.Name)
		}
		d := newMSL3DDialect(isVert, uniformSet, helperSet)
		var buf strings.Builder
		for _, h := range helpers {
			codegen.EmitFunc(&buf, d, h)
			buf.WriteString("\n\n")
		}
		codegen.EmitFunc(&buf, d, entry)
		buf.WriteByte('\n')
		return buf.String()
	}

	return EmittedMaterial3D{
		MSLUniforms: uSrc,
		MSLDisplace: emitStage(mod.Displace, mod.DisplaceHelpers, true),
		MSLSurface:  emitStage(mod.Surface, mod.SurfaceHelpers, false),
	}
}

func emitUniformUnpacker(layout hlslgen.UniformLayout) string {
	if len(layout.Slots) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("struct _AmUserU {\n")
	for _, sl := range layout.Slots {
		safeName := types.MSLSafeIdent(sl.Name)
		if sl.Type.Kind == types.Array && sl.Type.Elem != nil {
			fmt.Fprintf(&b, "    %s %s[%d];\n", sl.Type.Elem.MSLName(), safeName, max(sl.Type.ArrayLen, 1))
		} else {
			fmt.Fprintf(&b, "    %s %s;\n", sl.Type.MSLName(), safeName)
		}
	}
	b.WriteString("};\n\n")
	b.WriteString("inline _AmUserU _amLoadUserU(constant float4* _amURegs) {\n")
	b.WriteString("    _AmUserU u;\n")
	for _, sl := range layout.Slots {
		dw := sl.ByteOffset / 4
		emitSlotLoad(&b, "u."+types.MSLSafeIdent(sl.Name), sl.Type, dw/4, dw%4)
	}
	b.WriteString("    return u;\n")
	b.WriteString("}\n")
	return b.String()
}

func emitSlotLoad(b *strings.Builder, dst string, t types.Type, reg, rem int) {
	const comps = "xyzw"
	switch t.Kind {
	case types.Float:
		fmt.Fprintf(b, "    %s = _amURegs[%d].%c;\n", dst, reg, comps[rem])
	case types.Int:
		fmt.Fprintf(b, "    %s = as_type<int>(_amURegs[%d].%c);\n", dst, reg, comps[rem])
	case types.Uint:
		fmt.Fprintf(b, "    %s = as_type<uint>(_amURegs[%d].%c);\n", dst, reg, comps[rem])
	case types.Bool:
		fmt.Fprintf(b, "    %s = (as_type<uint>(_amURegs[%d].%c) != 0u);\n", dst, reg, comps[rem])
	case types.Vec2, types.Vec3:
		fmt.Fprintf(b, "    %s = _amURegs[%d].%s;\n", dst, reg, comps[rem:rem+t.Lanes()])
	case types.Vec4:
		fmt.Fprintf(b, "    %s = _amURegs[%d];\n", dst, reg)
	case types.IVec2, types.IVec3, types.UVec2, types.UVec3:
		fmt.Fprintf(b, "    %s = as_type<%s>(_amURegs[%d].%s);\n", dst, t.MSLName(), reg, comps[rem:rem+t.Lanes()])
	case types.IVec4, types.UVec4:
		fmt.Fprintf(b, "    %s = as_type<%s>(_amURegs[%d]);\n", dst, t.MSLName(), reg)
	case types.Mat2:
		fmt.Fprintf(b, "    %s = float2x2(_amURegs[%d].xy, _amURegs[%d].xy);\n", dst, reg, reg+1)
	case types.Mat3:
		fmt.Fprintf(b, "    %s = float3x3(_amURegs[%d].xyz, _amURegs[%d].xyz, _amURegs[%d].xyz);\n", dst, reg, reg+1, reg+2)
	case types.Mat4:
		fmt.Fprintf(b, "    %s = float4x4(_amURegs[%d], _amURegs[%d], _amURegs[%d], _amURegs[%d]);\n", dst, reg, reg+1, reg+2, reg+3)
	case types.Array:
		if t.Elem == nil {
			return
		}
		elemRegs := 1
		if t.Elem.IsMat() {
			elemRegs = t.Elem.Lanes()
		}
		for i := range max(t.ArrayLen, 1) {
			emitSlotLoad(b, fmt.Sprintf("%s[%d]", dst, i), *t.Elem, reg+i*elemRegs, 0)
		}
	}
}

func mslBaseDialect() codegen.Dialect {
	return codegen.Dialect{
		TypeName:         func(t types.Type) string { return t.MSLName() },
		SafeIdent:        types.MSLSafeIdent,
		FuncQualifier:    "inline ",
		ArrayParamPrefix: "thread ",
		FloatSuffix:      "f",
		ZeroArrayInit:    " = {}",
		ZeroInit:         func(t types.Type) string { return t.MSLName() + "(0)" },
		FormatBinary: func(x *ir.Binary, left, right string) (string, bool) {
			if x.Left.Type().IsVec() && x.Right.Type().IsVec() {
				if x.Op == "==" {
					return "all(" + left + " == " + right + ")", true
				}
				if x.Op == "!=" {
					return "any(" + left + " != " + right + ")", true
				}
			}
			return "", false
		},
		FormatCast: func(target types.Type, expr string) string {
			return target.MSLName() + "(" + expr + ")"
		},
	}
}

func emitMatCtor(dim int, args []string) string {
	matType := fmt.Sprintf("float%dx%d", dim, dim)
	if len(args) == dim*dim {
		vecType := fmt.Sprintf("float%d", dim)
		cols := make([]string, dim)
		for c := range dim {
			cols[c] = vecType + "(" + strings.Join(args[c*dim:(c+1)*dim], ", ") + ")"
		}
		return matType + "(" + strings.Join(cols, ", ") + ")"
	}
	return matType + "(" + strings.Join(args, ", ") + ")"
}

func formatMSLCommonCall(callee string, args []string) (string, bool) {
	joined := strings.Join(args, ", ")
	switch callee {
	case "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4":
		if t, ok := types.Parse(callee); ok {
			return t.MSLName() + "(" + joined + ")", true
		}
	case "mat2":
		return emitMatCtor(2, args), true
	case "mat3":
		return emitMatCtor(3, args), true
	case "mat4":
		return emitMatCtor(4, args), true
	case "inversesqrt":
		return "rsqrt(" + joined + ")", true
	case "atan":
		if len(args) == 2 {
			return "atan2(" + joined + ")", true
		}
		return "atan(" + joined + ")", true
	case "discard":
		return "discard_fragment()", true
	}
	return "", false
}

var msl3DCallRenames = map[string]string{
	"mix":             "_amMix",
	"pow":             "_amPow",
	"min":             "_amMin",
	"max":             "_amMax",
	"step":            "_amStep",
	"smoothstep":      "_amSmoothstep",
	"clamp":           "_amClamp",
	"mod":             "_amMod",
	"evalEnvDiffuse":  "_amEnvDiffuse",
	"evalEnvSpecular": "_amEnvSpecular",
}

func newMSL3DDialect(isVert bool, uniforms, helpers adt.Set[string]) *codegen.Dialect {
	d := mslBaseDialect()
	envArgs := "_AM_PS_ARGS"
	d.ExtraParams = "_AM_PS_PARAMS"
	d.ContextTypeName = "SurfCtx3D"
	if isVert {
		envArgs = "_AM_VS_ARGS"
		d.ExtraParams = "_AM_VS_PARAMS"
		d.ContextTypeName = "VertCtx3D"
	}
	d.FuncName = types.MSLSafeIdent
	d.DiscardStmt = func(indent string, _ types.Type) string { return indent + "discard_fragment();\n" }
	d.FormatIdent = func(name string, isLocal bool) string {
		if uniforms.Has(name) && !isLocal {
			return "_u." + types.MSLSafeIdent(name)
		}
		return types.MSLSafeIdent(name)
	}
	d.FormatCall = func(x *ir.Call, args []string) string {
		joined := strings.Join(args, ", ")
		if mapped, ok := codegen.MapSamplerCall3D(x.Callee, isVert); ok {
			return mapped + "(" + joined + ")"
		}
		if out, ok := formatMSLCommonCall(x.Callee, args); ok {
			return out
		}
		if renamed, ok := msl3DCallRenames[x.Callee]; ok {
			return renamed + "(" + joined + ")"
		}
		if helpers.Has(x.Callee) {
			safe := types.MSLSafeIdent(x.Callee)
			if len(args) == 0 {
				return safe + "(" + envArgs + ")"
			}
			return safe + "(" + envArgs + ", " + joined + ")"
		}
		return x.Callee + "(" + joined + ")"
	}
	return &d
}
