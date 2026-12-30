package mslgen

import (
	"fmt"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// Emitted2D holds the directly emitted Apple Metal Shading Language 2D shader
// source (ending with shaderMain for metal.ShaderSource) and its uniform buffer
// word-to-byte-offset layout.
type Emitted2D struct {
	MSL   string
	Lanes []int32
	Size  int
}

const msl2DPrelude = `constexpr sampler _am2d_texelSampler(coord::pixel, filter::nearest, address::clamp_to_zero);
constexpr sampler _am2d_linearSampler(coord::pixel, filter::linear, address::clamp_to_edge);

template<typename T, typename U>
inline T _am2d_mod(T x, U y) { return x - y * floor(x / y); }

template<typename T> inline T _am2d_mix(T a, T b, T t) { return mix(a, b, t); }
template<typename T> inline T _am2d_mix(T a, T b, float t) { return mix(a, b, T(t)); }

inline float _am2d_sign(float x) { return sign(x); }
inline int _am2d_sign(int x) { return int(x > 0) - int(x < 0); }
template<typename T> inline T _am2d_sign(T x) { return sign(x); }

#define _AM2D_ENV_PARAMS constant Uniforms& uniforms, texture2d<float> T0, texture2d<float> T1, texture2d<float> T2, texture2d<float> T3, thread const array<float4, 5>& shaderInstance
#define _AM2D_ENV_ARGS uniforms, T0, T1, T2, T3, shaderInstance
`

const msl2DBridgeHead = `inline float2 _am2d_rectSize(_AM2D_ENV_PARAMS) {
    if (shaderInstance[4].w > 0.0f) {
        return shaderInstance[4].yz;
    }
    return uniforms._amBridgeRectSize;
}

inline int _am2d_instanceIndex(_AM2D_ENV_PARAMS) { return int(shaderInstance[4].x); }

inline float _am2d_instanceData(_AM2D_ENV_PARAMS, int i) {
    if (i < 0 || i >= 16) {
        return 0.0f;
    }
    return shaderInstance[i / 4][i % 4];
}

inline float _am2d_pixelScale(_AM2D_ENV_PARAMS) { return uniforms._amBridgeScale; }
`

const msl2DBridgeTail = `inline float4 _am2d_layerAt(_AM2D_ENV_PARAMS, float2 p) {
    return _am2d_image3At(_AM2D_ENV_ARGS, p * uniforms._amBridgeScale + uniforms._amBridgeLayerInset);
}

inline float4 _am2d_layerSample(_AM2D_ENV_PARAMS, float2 p) {
    float2 q = p * uniforms._amBridgeScale + uniforms._amBridgeLayerInset;
    float2 inside = step(float2(0.0f), q) - step(uniforms._amBridgeImageSizes[3], q);
    return _am2d_image3Sample(_AM2D_ENV_ARGS, q) * (inside.x * inside.y);
}

inline float2 _am2d_backdropTexel(_AM2D_ENV_PARAMS, float2 p) {
    float2 q = float2(dot(uniforms._amBridgeBackdropRow0, float3(p, 1.0f)), dot(uniforms._amBridgeBackdropRow1, float3(p, 1.0f)));
    return (q - uniforms._amBridgeBackdropArea.xy) / uniforms._amBridgeBackdropArea.z;
}

inline float4 _am2d_backdropAt(_AM2D_ENV_PARAMS, float2 p) {
    return _am2d_image2At(_AM2D_ENV_ARGS, _am2d_backdropTexel(_AM2D_ENV_ARGS, p));
}

inline float4 _am2d_backdropSample(_AM2D_ENV_PARAMS, float2 p) {
    return _am2d_image2Sample(_AM2D_ENV_ARGS, _am2d_backdropTexel(_AM2D_ENV_ARGS, p));
}
`

func writeMSL2DBridge(b *strings.Builder) {
	b.WriteString(msl2DBridgeHead)
	for i := range 4 {
		fmt.Fprintf(b, `
inline float2 _am2d_image%dSize(_AM2D_ENV_PARAMS) { return uniforms._amBridgeImageSizes[%d]; }
inline float4 _am2d_image%dAt(_AM2D_ENV_PARAMS, float2 p) {
    float2 inside = step(float2(0.0f), p) - step(uniforms._amBridgeImageSizes[%d], p);
    return T%d.sample(_am2d_texelSampler, floor(p)) * (inside.x * inside.y);
}
inline float4 _am2d_image%dSample(_AM2D_ENV_PARAMS, float2 p) {
    float2 hi = max(uniforms._amBridgeImageSizes[%d] - 0.5f, float2(0.5f));
    return T%d.sample(_am2d_linearSampler, clamp(p, float2(0.5f), hi));
}
`, i, i, i, i, i, i, i, i)
	}
	b.WriteByte('\n')
	b.WriteString(msl2DBridgeTail)
}

// Emit2D directly compiles a validated 2D *ir.Module (Fragment, ColorEffect,
// DistortionEffect, or LayerEffect) into Apple Metal Shading Language and its
// exact struct Uniforms lane layout.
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
	size, maxAlign := 0, 1
	for _, f := range fields {
		s, a := mslSizeAlign(f.typ)
		size = codegen.RoundUp(size, a)
		for _, off := range mslTypeLanes(f.typ) {
			lanes = append(lanes, int32(size+off))
		}
		size += s
		maxAlign = max(maxAlign, a)
	}
	size = codegen.RoundUp(size, maxAlign)

	var b strings.Builder
	b.WriteString(msl2DPrelude)
	b.WriteByte('\n')

	b.WriteString("struct Uniforms {\n")
	for _, f := range fields {
		safe := types.MSLSafeIdent(f.name)
		if f.typ.Kind == types.Array && f.typ.Elem != nil {
			fmt.Fprintf(&b, "    array<%s, %d> %s;\n", f.typ.Elem.MSLName(), max(f.typ.ArrayLen, 1), safe)
		} else {
			fmt.Fprintf(&b, "    %s %s;\n", f.typ.MSLName(), safe)
		}
	}
	b.WriteString("};\n\n")

	constSet := make(map[string]bool, len(mod.Consts))
	if len(mod.Consts) > 0 {
		for _, c := range mod.Consts {
			constSet[c.Name] = true
			fmt.Fprintf(&b, "constant %s _uc_%s = %s;\n", c.Type.MSLName(), c.Name, c.Literal)
		}
		b.WriteByte('\n')
	}

	writeMSL2DBridge(&b)
	b.WriteByte('\n')

	helperSet := make(map[string]bool, len(mod.Helpers)+1)
	for _, h := range mod.Helpers {
		helperSet[h.Name] = true
	}
	if mod.Entry != nil {
		helperSet[mod.Entry.Name] = true
	}

	d := newMSL2DDialect(uniformSet, constSet, helperSet)
	for _, h := range mod.Helpers {
		codegen.EmitFunc(&b, d, h)
		b.WriteString("\n\n")
	}
	if mod.Entry != nil {
		codegen.EmitFunc(&b, d, mod.Entry)
		b.WriteString("\n\n")
	}

	// Entrypoint matching haruhikage/internal/gpu/metal/shadereffect.metal.
	b.WriteString("inline float4 shaderMain(constant Uniforms& uniforms, texture2d<float> T0, texture2d<float> T1, texture2d<float> T2, texture2d<float> T3, float2 p, float4 rect, thread const Inst& i) {\n")
	b.WriteString("    bool many = i.grad.z > 1.5f;\n")
	b.WriteString("    float4 none = float4(0.0f);\n")
	b.WriteString("    array<float4, 5> shaderInstance;\n")
	b.WriteString("    shaderInstance[0] = many ? i.inner : none;\n")
	b.WriteString("    shaderInstance[1] = many ? i.color : none;\n")
	b.WriteString("    shaderInstance[2] = many ? i.color2 : none;\n")
	b.WriteString("    shaderInstance[3] = many ? i.border : none;\n")
	b.WriteString("    shaderInstance[4] = many ? float4(i.grad.w, i.grad.xy, 1.0f) : none;\n")
	b.WriteString("    float2 pos = (p - rect.xy) / uniforms._amBridgeScale;\n")
	switch mod.EntryKind {
	case "Fragment":
		b.WriteString("    return _u_Fragment(_AM2D_ENV_ARGS, float4(p, 0.0f, 1.0f), pos);\n")
	case "ColorEffect":
		b.WriteString("    float2 q = pos - uniforms._amBridgeLayerInset / uniforms._amBridgeScale;\n")
		b.WriteString("    return _u_ColorEffect(_AM2D_ENV_ARGS, q, _am2d_layerAt(_AM2D_ENV_ARGS, q));\n")
	case "DistortionEffect":
		b.WriteString("    float2 q = pos - uniforms._amBridgeLayerInset / uniforms._amBridgeScale;\n")
		b.WriteString("    return _am2d_layerSample(_AM2D_ENV_ARGS, _u_DistortionEffect(_AM2D_ENV_ARGS, q));\n")
	case "LayerEffect":
		b.WriteString("    float2 q = pos - uniforms._amBridgeLayerInset / uniforms._amBridgeScale;\n")
		b.WriteString("    return _u_LayerEffect(_AM2D_ENV_ARGS, q);\n")
	default:
		b.WriteString("    return float4(0.0f);\n")
	}
	b.WriteString("}\n")

	return Emitted2D{MSL: b.String(), Lanes: lanes, Size: size}
}

func mslSizeAlign(t types.Type) (size, align int) {
	switch t.Kind {
	case types.Bool:
		return 1, 1
	case types.Int, types.Uint, types.Float:
		return 4, 4
	case types.Vec2, types.IVec2, types.UVec2:
		return 8, 8
	case types.Vec3, types.IVec3, types.UVec3, types.Vec4, types.IVec4, types.UVec4:
		return 16, 16
	case types.Mat2:
		return 16, 8
	case types.Mat3:
		return 48, 16
	case types.Mat4:
		return 64, 16
	case types.Array:
		if t.Elem == nil {
			return 0, 1
		}
		s, a := mslSizeAlign(*t.Elem)
		return max(t.ArrayLen, 1) * codegen.RoundUp(s, a), a
	}
	return 4, 4
}

func mslTypeLanes(t types.Type) []int {
	var out []int
	var walk func(t types.Type, base int)
	walk = func(t types.Type, base int) {
		switch t.Kind {
		case types.Array:
			if t.Elem == nil {
				return
			}
			s, a := mslSizeAlign(*t.Elem)
			stride := codegen.RoundUp(s, a)
			for i := range max(t.ArrayLen, 1) {
				walk(*t.Elem, base+i*stride)
			}
		case types.Mat2, types.Mat3, types.Mat4:
			dim := t.Lanes()
			col := types.FloatVec(dim)
			_, a := mslSizeAlign(col)
			for c := range dim {
				walk(col, base+c*codegen.RoundUp(4*dim, a))
			}
		case types.Bool:
			out = append(out, base)
		default:
			for i := range max(t.Lanes(), 1) {
				out = append(out, base+4*i)
			}
		}
	}
	walk(t, 0)
	return out
}

func newMSL2DDialect(uniforms, consts, helpers map[string]bool) *codegen.Dialect {
	d := mslBaseDialect()
	d.ExtraParams = "_AM2D_ENV_PARAMS"
	d.FuncName = func(name string) string { return "_u_" + name }
	d.FormatIdent = func(name string, isLocal bool) string {
		if !isLocal {
			if uniforms[name] {
				return "uniforms._uv_" + name
			}
			if consts[name] {
				return "_uc_" + name
			}
		}
		return types.MSLSafeIdent(name)
	}
	d.DiscardStmt = func(indent string, ret types.Type) string {
		s := indent + "discard_fragment();\n"
		if ret.Kind != types.Void && ret.Kind != types.Unknown {
			s += fmt.Sprintf("%sreturn %s(0);\n", indent, ret.MSLName())
		}
		return s
	}
	d.FormatCall = func(x *ir.Call, args []string) string {
		joined := strings.Join(args, ", ")
		if codegen.IsBridge2D(x.Callee) {
			if len(args) == 0 {
				return "_am2d_" + x.Callee + "(_AM2D_ENV_ARGS)"
			}
			return "_am2d_" + x.Callee + "(_AM2D_ENV_ARGS, " + joined + ")"
		}
		if out, ok := formatMSLCommonCall(x.Callee, args); ok {
			return out
		}
		switch x.Callee {
		case "mix":
			return "_am2d_mix(" + joined + ")"
		case "mod":
			return "_am2d_mod(" + joined + ")"
		case "sign":
			return "_am2d_sign(" + joined + ")"
		}
		if helpers[x.Callee] {
			if len(args) == 0 {
				return "_u_" + x.Callee + "(_AM2D_ENV_ARGS)"
			}
			return "_u_" + x.Callee + "(_AM2D_ENV_ARGS, " + joined + ")"
		}
		return x.Callee + "(" + joined + ")"
	}
	return &d
}
