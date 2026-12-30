// Package glslgen emits Vulkan GLSL 4.50 fragment shaders and std140 uniform
// buffer layouts directly from validated 2D ir.Module trees.
package glslgen

import (
	"fmt"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// Emitted2D holds the directly emitted Vulkan GLSL 4.50 effect shader source
// (for vulkan.EffectSource) and its std140 uniform word-to-byte-offset layout.
type Emitted2D struct {
	GLSL  string
	Lanes []int32
	Size  int
}

const glsl2DBridgeHead = `vec4 _am2d_instance[5];

layout(set = 1, binding = 1) uniform sampler2D T0;
layout(set = 1, binding = 2) uniform sampler2D T1;
layout(set = 1, binding = 3) uniform sampler2D T2;
layout(set = 1, binding = 4) uniform sampler2D T3;

vec4 _am2d_texelAt(sampler2D t, vec2 p) {
    ivec2 sz = textureSize(t, 0);
    ivec2 ip = ivec2(floor(p));
    if (ip.x < 0 || ip.y < 0 || ip.x >= sz.x || ip.y >= sz.y) {
        return vec4(0.0);
    }
    return texelFetch(t, ip, 0);
}

vec4 _am2d_texelSample(sampler2D t, vec2 p) {
    vec2 sz = vec2(textureSize(t, 0));
    return texture(t, p / max(sz, vec2(1.0)));
}

vec2 _am2d_rectSize() {
    if (_am2d_instance[4].w > 0.0) {
        return _am2d_instance[4].yz;
    }
    return _amBridgeRectSize;
}

int _am2d_instanceIndex() { return int(_am2d_instance[4].x); }

float _am2d_instanceData(int i) {
    if (i < 0 || i >= 16) {
        return 0.0;
    }
    return _am2d_instance[i / 4][i % 4];
}

float _am2d_pixelScale() { return _amBridgeScale; }
`

const glsl2DBridgeTail = `vec4 _am2d_layerAt(vec2 p) {
    return _am2d_image3At(p * _amBridgeScale + _amBridgeLayerInset);
}

vec4 _am2d_layerSample(vec2 p) {
    vec2 q = p * _amBridgeScale + _amBridgeLayerInset;
    vec2 inside = step(vec2(0.0), q) - step(_amBridgeImageSizes[3], q);
    return _am2d_image3Sample(q) * (inside.x * inside.y);
}

vec2 _am2d_backdropTexel(vec2 p) {
    vec2 q = vec2(dot(_amBridgeBackdropRow0, vec3(p, 1.0)), dot(_amBridgeBackdropRow1, vec3(p, 1.0)));
    return (q - _amBridgeBackdropArea.xy) / _amBridgeBackdropArea.z;
}

vec4 _am2d_backdropAt(vec2 p) { return _am2d_image2At(_am2d_backdropTexel(p)); }
vec4 _am2d_backdropSample(vec2 p) { return _am2d_image2Sample(_am2d_backdropTexel(p)); }
`

func writeGLSL2DBridge(b *strings.Builder) {
	b.WriteString(glsl2DBridgeHead)
	for i := range 4 {
		fmt.Fprintf(b, `
vec2 _am2d_image%dSize() { return _amBridgeImageSizes[%d]; }
vec4 _am2d_image%dAt(vec2 p) {
    vec2 inside = step(vec2(0.0), p) - step(_amBridgeImageSizes[%d], p);
    return _am2d_texelAt(T%d, p) * (inside.x * inside.y);
}
vec4 _am2d_image%dSample(vec2 p) {
    vec2 hi = max(_amBridgeImageSizes[%d] - 0.5, vec2(0.5));
    return _am2d_texelSample(T%d, clamp(p, vec2(0.5), hi));
}
`, i, i, i, i, i, i, i, i)
	}
	b.WriteByte('\n')
	b.WriteString(glsl2DBridgeTail)
}

// Emit2D directly compiles a validated 2D *ir.Module into Vulkan GLSL 4.50 and
// its exact std140 uniform buffer lane layout.
func Emit2D(mod *ir.Module) Emitted2D {
	type uField struct {
		name string
		typ  types.Type
	}
	fields := []uField{
		{"_amBridgeImageSizes", types.ArrayOf(types.TypeVec2, 4)},
		{"_amBridgeRectSize", types.TypeVec2},
		{"_amBridgeScale", types.TypeFloat},
		{"_amBridgeLayerInset", types.TypeVec2},
		{"_amBridgeBackdropRow0", types.TypeVec3},
		{"_amBridgeBackdropRow1", types.TypeVec3},
		{"_amBridgeBackdropArea", types.TypeVec4},
		{"_amBridgeInstance", types.ArrayOf(types.TypeVec4, 5)},
	}
	uniformSet := make(map[string]bool, len(mod.Uniforms))
	for _, u := range mod.Uniforms {
		fields = append(fields, uField{name: "_uv_" + u.Name, typ: u.Type})
		uniformSet[u.Name] = true
	}

	var lanes []int32
	offset := 0
	for _, f := range fields {
		s, a := std140SizeAlign(f.typ)
		offset = codegen.RoundUp(offset, a)
		for _, off := range std140TypeLanes(f.typ) {
			lanes = append(lanes, int32(offset+off))
		}
		offset += s
	}
	size := codegen.RoundUp(offset, 16)

	var b strings.Builder
	b.WriteString("layout(set = 1, binding = 0, std140) uniform ShaderUniforms {\n")
	for _, f := range fields {
		safe := types.GLSLSafeIdent(f.name)
		if f.typ.Kind == types.Array && f.typ.Elem != nil {
			fmt.Fprintf(&b, "    %s %s[%d];\n", f.typ.Elem.GLSLName(), safe, max(f.typ.ArrayLen, 1))
		} else {
			fmt.Fprintf(&b, "    %s %s;\n", f.typ.GLSLName(), safe)
		}
	}
	b.WriteString("};\n\n")

	constSet := make(map[string]bool, len(mod.Consts))
	if len(mod.Consts) > 0 {
		for _, c := range mod.Consts {
			constSet[c.Name] = true
			fmt.Fprintf(&b, "const %s _uc_%s = %s;\n", c.Type.GLSLName(), c.Name, c.Literal)
		}
		b.WriteByte('\n')
	}

	writeGLSL2DBridge(&b)
	b.WriteByte('\n')

	helperSet := make(map[string]bool, len(mod.Helpers)+1)
	for _, h := range mod.Helpers {
		helperSet[h.Name] = true
	}
	if mod.Entry != nil {
		helperSet[mod.Entry.Name] = true
	}

	d := newGLSL2DDialect(uniformSet, constSet, helperSet)
	for _, h := range mod.Helpers {
		codegen.EmitFunc(&b, d, h)
		b.WriteString("\n\n")
	}
	if mod.Entry != nil {
		codegen.EmitFunc(&b, d, mod.Entry)
		b.WriteString("\n\n")
	}

	b.WriteString("vec4 effect(vec2 p, Effect e) {\n")
	b.WriteString("    bool many = e.p4.z > 1.5;\n")
	b.WriteString("    vec4 none = vec4(0.0);\n")
	b.WriteString("    _am2d_instance[0] = many ? e.p0 : none;\n")
	b.WriteString("    _am2d_instance[1] = many ? e.p1 : none;\n")
	b.WriteString("    _am2d_instance[2] = many ? e.p2 : none;\n")
	b.WriteString("    _am2d_instance[3] = many ? e.p3 : none;\n")
	b.WriteString("    _am2d_instance[4] = many ? vec4(e.p4.w, e.p4.xy, 1.0) : none;\n")
	b.WriteString("    vec2 pos = (p - (e.p4.z > 0.5 && !many ? e.p4.xy : e.rect.xy)) / _amBridgeScale;\n")
	switch mod.EntryKind {
	case "Fragment":
		b.WriteString("    return _u_Fragment(vec4(p, 0.0, 1.0), pos);\n")
	case "ColorEffect":
		b.WriteString("    vec2 q = pos - _amBridgeLayerInset / _amBridgeScale;\n")
		b.WriteString("    return _u_ColorEffect(q, _am2d_layerAt(q));\n")
	case "DistortionEffect":
		b.WriteString("    vec2 q = pos - _amBridgeLayerInset / _amBridgeScale;\n")
		b.WriteString("    return _am2d_layerSample(_u_DistortionEffect(q));\n")
	case "LayerEffect":
		b.WriteString("    vec2 q = pos - _amBridgeLayerInset / _amBridgeScale;\n")
		b.WriteString("    return _u_LayerEffect(q);\n")
	default:
		b.WriteString("    return vec4(0.0);\n")
	}
	b.WriteString("}\n")

	return Emitted2D{GLSL: b.String(), Lanes: lanes, Size: size}
}

func std140SizeAlign(t types.Type) (size, align int) {
	switch t.Kind {
	case types.Bool, types.Int, types.Uint, types.Float:
		return 4, 4
	case types.Vec2, types.IVec2, types.UVec2:
		return 8, 8
	case types.Vec3, types.IVec3, types.UVec3:
		return 12, 16
	case types.Vec4, types.IVec4, types.UVec4:
		return 16, 16
	case types.Mat2, types.Mat3, types.Mat4:
		return t.Lanes() * 16, 16
	case types.Array:
		if t.Elem == nil {
			return 0, 16
		}
		s, a := std140SizeAlign(*t.Elem)
		return max(t.ArrayLen, 1) * codegen.RoundUp(max(s, a), 16), 16
	}
	return 4, 4
}

func std140TypeLanes(t types.Type) []int {
	var out []int
	var walk func(t types.Type, base int)
	walk = func(t types.Type, base int) {
		switch t.Kind {
		case types.Array:
			if t.Elem == nil {
				return
			}
			s, a := std140SizeAlign(*t.Elem)
			stride := codegen.RoundUp(max(s, a), 16)
			for i := range max(t.ArrayLen, 1) {
				walk(*t.Elem, base+i*stride)
			}
		case types.Mat2, types.Mat3, types.Mat4:
			dim := t.Lanes()
			for c := range dim {
				for r := range dim {
					out = append(out, base+c*16+r*4)
				}
			}
		default:
			for i := range max(t.Lanes(), 1) {
				out = append(out, base+i*4)
			}
		}
	}
	walk(t, 0)
	return out
}

func newGLSL2DDialect(uniforms, consts, helpers map[string]bool) *codegen.Dialect {
	return &codegen.Dialect{
		TypeName:  func(t types.Type) string { return t.GLSLName() },
		SafeIdent: types.GLSLSafeIdent,
		FuncName:  func(name string) string { return "_u_" + name },
		ZeroInit:  func(t types.Type) string { return t.GLSLName() + "(0)" },
		DiscardStmt: func(indent string, _ types.Type) string {
			return indent + "discard;\n"
		},
		FormatIdent: func(name string, isLocal bool) string {
			if !isLocal {
				if uniforms[name] {
					return "_uv_" + name
				}
				if consts[name] {
					return "_uc_" + name
				}
			}
			return types.GLSLSafeIdent(name)
		},
		FormatCast: func(target types.Type, expr string) string {
			return target.GLSLName() + "(" + expr + ")"
		},
		FormatArrayLit: func(elem types.Type, items []string) string {
			return fmt.Sprintf("%s[%d](%s)", elem.GLSLName(), len(items), strings.Join(items, ", "))
		},
		FormatCall: func(x *ir.Call, args []string) string {
			joined := strings.Join(args, ", ")
			if codegen.IsBridge2D(x.Callee) {
				return "_am2d_" + x.Callee + "(" + joined + ")"
			}
			switch x.Callee {
			case "saturate":
				if len(args) == 1 {
					t := x.Args[0].Type()
					if t.IsFloatVec() {
						gn := t.GLSLName()
						return fmt.Sprintf("clamp(%s, %s(0.0), %s(1.0))", args[0], gn, gn)
					}
					return fmt.Sprintf("clamp(%s, 0.0, 1.0)", args[0])
				}
			case "atan2":
				return "atan(" + joined + ")"
			case "dfdx":
				return "dFdx(" + joined + ")"
			case "dfdy":
				return "dFdy(" + joined + ")"
			case "discard":
				return "discard"
			}
			if helpers[x.Callee] {
				return "_u_" + x.Callee + "(" + joined + ")"
			}
			return x.Callee + "(" + joined + ")"
		},
	}
}
