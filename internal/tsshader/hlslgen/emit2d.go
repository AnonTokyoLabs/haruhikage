package hlslgen

import (
	"fmt"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// Emitted2D holds the directly emitted Direct3D 11 HLSL effect shader source
// (for d3d11.EffectSource) and the uniform word-to-byte-offset layout matching
// haruhikage/shader's EffectOp.Uniforms word stream.
type Emitted2D struct {
	HLSL  string
	Lanes []int32
	Size  int
}

const hlsl2DPrelude = `#define _am2d_mod(x, y) ((x) - (y) * floor((x) / (y)))
#define _am2d_modInt(x, y) (sign(x) * asint(asuint(abs(x)) % asuint(abs(y))))

float2x2 _am2d_mat2Scalar(float x) { return float2x2(x, 0.0, 0.0, x); }
float3x3 _am2d_mat3Scalar(float x) { return float3x3(x, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, x); }
float4x4 _am2d_mat4Scalar(float x) { return float4x4(x, 0.0, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, 0.0, x); }
`

const hlsl2DBridgeHead = `static float4 _am2d_instance[5];

Texture2D T0 : register(t6);
Texture2D T1 : register(t7);
Texture2D T2 : register(t8);
Texture2D T3 : register(t9);

float4 _am2d_texelSample(Texture2D t, float2 p) {
    float w, h;
    t.GetDimensions(w, h);
    return t.SampleLevel(samp, p / float2(w, h), 0);
}

float2 _am2d_rectSize() {
    if (_am2d_instance[4].w > 0.0) {
        return _am2d_instance[4].yz;
    }
    return _amBridgeRectSize;
}

int _am2d_instanceIndex() { return (int)_am2d_instance[4].x; }

float _am2d_instanceData(int i) {
    if (i < 0 || i >= 16) {
        return 0.0;
    }
    return _am2d_instance[i / 4][i % 4];
}

float _am2d_pixelScale() { return _amBridgeScale; }
`

const hlsl2DBridgeTail = `float4 _am2d_layerAt(float2 p) {
    return _am2d_image3At(p * _amBridgeScale + _amBridgeLayerInset);
}

float4 _am2d_layerSample(float2 p) {
    float2 q = p * _amBridgeScale + _amBridgeLayerInset;
    float2 inside = step(float2(0.0, 0.0), q) - step(_amBridgeImageSizes[3], q);
    return _am2d_image3Sample(q) * (inside.x * inside.y);
}

float2 _am2d_backdropTexel(float2 p) {
    float2 q = float2(dot(_amBridgeBackdropRow0, float3(p, 1.0)), dot(_amBridgeBackdropRow1, float3(p, 1.0)));
    return (q - _amBridgeBackdropArea.xy) / _amBridgeBackdropArea.z;
}

float4 _am2d_backdropAt(float2 p) { return _am2d_image2At(_am2d_backdropTexel(p)); }
float4 _am2d_backdropSample(float2 p) { return _am2d_image2Sample(_am2d_backdropTexel(p)); }
`

func writeHLSL2DBridge(b *strings.Builder) {
	b.WriteString(hlsl2DBridgeHead)
	for i := range 4 {
		fmt.Fprintf(b, `
float2 _am2d_image%dSize() { return _amBridgeImageSizes[%d]; }
float4 _am2d_image%dAt(float2 p) {
    float2 inside = step(float2(0.0, 0.0), p) - step(_amBridgeImageSizes[%d], p);
    return T%d.Load(int3(int2(floor(p)), 0)) * (inside.x * inside.y);
}
float4 _am2d_image%dSample(float2 p) {
    float2 hi = max(_amBridgeImageSizes[%d] - 0.5, float2(0.5, 0.5));
    return _am2d_texelSample(T%d, clamp(p, float2(0.5, 0.5), hi));
}
`, i, i, i, i, i, i, i, i)
	}
	b.WriteByte('\n')
	b.WriteString(hlsl2DBridgeTail)
}

// Emit2D directly compiles a validated 2D *ir.Module (Fragment, ColorEffect,
// DistortionEffect, or LayerEffect) into a Direct3D 11 HLSL effect shader and
// its exact uniform buffer lane layout.
func Emit2D(mod *ir.Module) Emitted2D {
	var lanes []int32
	var appendLanes func(t types.Type, dw int)
	appendLanes = func(t types.Type, dw int) {
		switch t.Kind {
		case types.Array:
			if t.Elem == nil {
				return
			}
			stride := hlslArrayStrideDwords(t.Elem)
			for i := range max(t.ArrayLen, 1) {
				appendLanes(*t.Elem, dw+i*stride)
			}
		case types.Mat2, types.Mat3, types.Mat4:
			dim := t.Lanes()
			for col := range dim {
				for row := range dim {
					lanes = append(lanes, int32(4*(dw+col*4+row)))
				}
			}
		default:
			for i := range max(t.Lanes(), 1) {
				lanes = append(lanes, int32(4*(dw+i)))
			}
		}
	}

	var b strings.Builder
	b.WriteString(hlsl2DPrelude)
	b.WriteByte('\n')

	// Bridge uniforms in cbuffer b2 (with c9..c13 reserved for __instance's 20 lanes).
	b.WriteString("cbuffer Uniforms : register(b2) {\n")
	b.WriteString("    float2 _amBridgeImageSizes[4] : packoffset(c0);\n")
	appendLanes(types.ArrayOf(types.TypeVec2, 4), 0)
	b.WriteString("    float2 _amBridgeRectSize : packoffset(c4);\n")
	appendLanes(types.TypeVec2, 16)
	b.WriteString("    float _amBridgeScale : packoffset(c4.z);\n")
	appendLanes(types.TypeFloat, 18)
	b.WriteString("    float2 _amBridgeLayerInset : packoffset(c5);\n")
	appendLanes(types.TypeVec2, 20)
	b.WriteString("    float3 _amBridgeBackdropRow0 : packoffset(c6);\n")
	appendLanes(types.TypeVec3, 24)
	b.WriteString("    float3 _amBridgeBackdropRow1 : packoffset(c7);\n")
	appendLanes(types.TypeVec3, 28)
	b.WriteString("    float4 _amBridgeBackdropArea : packoffset(c8);\n")
	appendLanes(types.TypeVec4, 32)
	// Reserve c9..c13 (dwords 36..55) for __instance's 20 words.
	appendLanes(types.ArrayOf(types.TypeVec4, 5), 36)

	uniformSet := make(map[string]bool, len(mod.Uniforms))
	head := 56 // c14
	for _, u := range mod.Uniforms {
		uniformSet[u.Name] = true
		start, next := placeCbuf(head, u.Type)
		if next > start {
			emitCbufField(&b, "_uv_"+u.Name, u.Type, start)
			appendLanes(u.Type, start)
			head = next
		}
	}
	b.WriteString("};\n\n")

	constSet := make(map[string]bool, len(mod.Consts))
	if len(mod.Consts) > 0 {
		for _, c := range mod.Consts {
			constSet[c.Name] = true
			fmt.Fprintf(&b, "static const %s _uc_%s = %s;\n", c.Type.HLSLName(), c.Name, c.Literal)
		}
		b.WriteByte('\n')
	}

	writeHLSL2DBridge(&b)
	b.WriteByte('\n')

	helperSet := make(map[string]bool, len(mod.Helpers)+1)
	for _, h := range mod.Helpers {
		helperSet[h.Name] = true
	}
	if mod.Entry != nil {
		helperSet[mod.Entry.Name] = true
	}

	d := newHLSL2DDialect(uniformSet, constSet, helperSet)
	for _, h := range mod.Helpers {
		codegen.EmitFunc(&b, d, h)
		b.WriteString("\n\n")
	}
	if mod.Entry != nil {
		codegen.EmitFunc(&b, d, mod.Entry)
		b.WriteString("\n\n")
	}

	// Entrypoint matching haruhikage/internal/gpu/d3d11/effect.hlsl.
	b.WriteString("float4 effect(float2 p, Effect e) {\n")
	b.WriteString("    bool many = e.p4.z > 1.5;\n")
	b.WriteString("    float4 none = float4(0.0, 0.0, 0.0, 0.0);\n")
	b.WriteString("    _am2d_instance[0] = many ? e.p0 : none;\n")
	b.WriteString("    _am2d_instance[1] = many ? e.p1 : none;\n")
	b.WriteString("    _am2d_instance[2] = many ? e.p2 : none;\n")
	b.WriteString("    _am2d_instance[3] = many ? e.p3 : none;\n")
	b.WriteString("    _am2d_instance[4] = many ? float4(e.p4.w, e.p4.xy, 1.0) : none;\n")
	b.WriteString("    float2 pos = (p - (e.p4.z > 0.5 && !many ? e.p4.xy : e.rect.xy)) / _amBridgeScale;\n")
	switch mod.EntryKind {
	case "Fragment":
		b.WriteString("    return _u_Fragment(float4(p, 0.0, 1.0), pos);\n")
	case "ColorEffect":
		b.WriteString("    float2 q = pos - _amBridgeLayerInset / _amBridgeScale;\n")
		b.WriteString("    return _u_ColorEffect(q, _am2d_layerAt(q));\n")
	case "DistortionEffect":
		b.WriteString("    float2 q = pos - _amBridgeLayerInset / _amBridgeScale;\n")
		b.WriteString("    return _am2d_layerSample(_u_DistortionEffect(q));\n")
	case "LayerEffect":
		b.WriteString("    float2 q = pos - _amBridgeLayerInset / _amBridgeScale;\n")
		b.WriteString("    return _u_LayerEffect(q);\n")
	default:
		b.WriteString("    return float4(0.0, 0.0, 0.0, 0.0);\n")
	}
	b.WriteString("}\n")

	return Emitted2D{
		HLSL:  b.String(),
		Lanes: lanes,
		Size:  align4(head) * 4,
	}
}

func newHLSL2DDialect(uniforms, consts, helpers map[string]bool) *codegen.Dialect {
	d := hlslBaseDialect("_am2d_mod")
	d.SafeIdent = types.HLSLSafeIdent
	d.FuncName = func(name string) string { return "_u_" + name }
	d.FormatIdent = func(name string, isLocal bool) string {
		if !isLocal {
			if uniforms[name] {
				return "_uv_" + name
			}
			if consts[name] {
				return "_uc_" + name
			}
		}
		return types.HLSLSafeIdent(name)
	}
	d.DiscardStmt = func(indent string, ret types.Type) string {
		s := indent + "discard;\n"
		if ret.Kind != types.Void && ret.Kind != types.Unknown {
			s += fmt.Sprintf("%sreturn (%s)0;\n", indent, ret.HLSLName())
		}
		return s
	}
	baseBin := d.FormatBinary
	d.FormatBinary = func(x *ir.Binary, left, right string) (string, bool) {
		if x.Op == "%" && x.Left.Type().Kind == types.Int {
			return "_am2d_modInt((" + left + "), (" + right + "))", true
		}
		return baseBin(x, left, right)
	}
	baseCall := d.FormatCall
	d.FormatCall = func(x *ir.Call, args []string) string {
		if codegen.IsBridge2D(x.Callee) {
			return "_am2d_" + x.Callee + "(" + strings.Join(args, ", ") + ")"
		}
		if helpers[x.Callee] {
			return "_u_" + x.Callee + "(" + strings.Join(args, ", ") + ")"
		}
		return baseCall(x, args)
	}
	return &d
}
