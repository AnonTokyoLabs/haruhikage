// Package hlslgen emits Direct3D 11 HLSL (vs_4_0 / ps_4_0) shaders and
// 16-byte aligned cbuffer layouts directly from validated ir.Module trees
// for both 2D shaders/effects and 3D custom materials.
package hlslgen

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/build"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/capture"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/codegen"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

// UniformSlot records the exact 16-byte HLSL cbuffer byte offset of one uniform.
type UniformSlot struct {
	Name       string
	SourcePath string
	Type       types.Type
	IsBoolFlag bool
	ByteOffset int
}

// UniformLayout describes the compiled b3 UserUniforms cbuffer layout.
type UniformLayout struct {
	Slots      []UniformSlot
	TotalBytes int // multiple of 16
}

// EmittedMaterial3D holds the HLSL snippets and static uniform layout for a 3D material shader.
type EmittedMaterial3D struct {
	HLSLUniforms string
	HLSLDisplace string
	HLSLSurface  string
	Layout       UniformLayout
}

func align4(dwords int) int {
	if dwords == 0 {
		return 0
	}
	return ((dwords + 3) / 4) * 4
}

func hlslArrayStrideDwords(elem *types.Type) int {
	if elem != nil {
		switch elem.Kind {
		case types.Mat2:
			return 8
		case types.Mat3:
			return 12
		case types.Mat4:
			return 16
		}
	}
	return 4
}

// placeCbuf advances the HLSL cbuffer dword cursor according to HLSL register-packing rules
// and returns (startDword, nextHead) for t.
func placeCbuf(head int, t types.Type) (startDword, nextHead int) {
	switch t.Kind {
	case types.Float, types.Int, types.Uint, types.Bool:
		return head, head + 1
	case types.Vec2, types.IVec2, types.UVec2:
		if head%4 >= 3 {
			head = align4(head)
		}
		return head, head + 2
	case types.Vec3, types.IVec3, types.UVec3:
		if head%4 >= 2 {
			head = align4(head)
		}
		return head, head + 3
	case types.Vec4, types.IVec4, types.UVec4:
		if head%4 >= 1 {
			head = align4(head)
		}
		return head, head + 4
	case types.Mat2:
		head = align4(head)
		return head, head + 8
	case types.Mat3:
		head = align4(head)
		return head, head + 12
	case types.Mat4:
		head = align4(head)
		return head, head + 16
	case types.Array:
		head = align4(head)
		return head, head + max(t.ArrayLen, 1)*hlslArrayStrideDwords(t.Elem)
	}
	return head, head
}

func emitCbufField(b *strings.Builder, name string, t types.Type, dword int) {
	reg := dword / 4
	comp := ""
	if rem := dword % 4; rem > 0 {
		comp = "." + string("xyzw"[rem])
	}
	fmt.Fprintf(b, "    %s : packoffset(c%d%s);\n", t.HLSLUniformDecl(name), reg, comp)
}

// LayoutUniforms computes exact HLSL cbuffer packing (matching packoffset(cN.xyzw)).
func LayoutUniforms(bindings []build.UniformBinding) UniformLayout {
	slots := make([]UniformSlot, 0, len(bindings))
	head := 0
	for _, ub := range bindings {
		start, next := placeCbuf(head, ub.Type)
		if next > start {
			slots = append(slots, UniformSlot{
				Name:       ub.Name,
				SourcePath: ub.SourcePath,
				Type:       ub.Type,
				IsBoolFlag: ub.IsBoolFlag,
				ByteOffset: start * 4,
			})
			head = next
		}
	}
	return UniformLayout{
		Slots:      slots,
		TotalBytes: align4(head) * 4,
	}
}

// EmitMaterial3D prints a validated Material3D *ir.Module into D3D11 HLSL snippets.
func EmitMaterial3D(mod *ir.Module, bindings []build.UniformBinding) EmittedMaterial3D {
	layout := LayoutUniforms(bindings)

	var uBuf strings.Builder
	if len(layout.Slots) > 0 {
		uBuf.WriteString("cbuffer UserUniforms : register(b3) {\n")
		for _, sl := range layout.Slots {
			emitCbufField(&uBuf, sl.Name, sl.Type, sl.ByteOffset/4)
		}
		uBuf.WriteString("};\n")
	}

	var dispBuf strings.Builder
	if mod.Displace != nil {
		d := newHLSL3DDialect(true)
		for _, h := range mod.DisplaceHelpers {
			codegen.EmitFunc(&dispBuf, d, h)
			dispBuf.WriteString("\n\n")
		}
		codegen.EmitFunc(&dispBuf, d, mod.Displace)
		dispBuf.WriteByte('\n')
	}

	var surfBuf strings.Builder
	if mod.Surface != nil {
		d := newHLSL3DDialect(false)
		for _, h := range mod.SurfaceHelpers {
			codegen.EmitFunc(&surfBuf, d, h)
			surfBuf.WriteString("\n\n")
		}
		codegen.EmitFunc(&surfBuf, d, mod.Surface)
		surfBuf.WriteByte('\n')
	}

	return EmittedMaterial3D{
		HLSLUniforms: uBuf.String(),
		HLSLDisplace: dispBuf.String(),
		HLSLSurface:  surfBuf.String(),
		Layout:       layout,
	}
}

func hlslBaseDialect(modFn string) codegen.Dialect {
	return codegen.Dialect{
		TypeName: func(t types.Type) string { return t.HLSLName() },
		ZeroInit: func(t types.Type) string {
			tn := t.HLSLName()
			return "(" + tn + ")0"
		},
		FormatBinary: func(x *ir.Binary, left, right string) (string, bool) {
			lt, rt := x.Left.Type(), x.Right.Type()
			if (lt.IsVec() || rt.IsVec()) && (x.Op == "==" || x.Op == "!=") {
				if x.Op == "==" {
					return "all((" + left + ") == (" + right + "))", true
				}
				return "!all((" + left + ") == (" + right + "))", true
			}
			if x.Op == "*" && ((lt.IsMat() && (rt.IsMat() || rt.IsFloatVec())) || (lt.IsFloatVec() && rt.IsMat())) {
				return "mul(" + left + ", " + right + ")", true
			}
			return "", false
		},
		FormatIndex: func(x *ir.Index, base, idx string) string {
			if x.X.Type().IsMat() {
				return "transpose(" + base + ")[" + idx + "]"
			}
			return base + "[" + idx + "]"
		},
		FormatCast: func(target types.Type, expr string) string {
			return "((" + target.HLSLName() + ")(" + expr + "))"
		},
		FormatCall: func(x *ir.Call, args []string) string {
			return formatHLSLCommonCall(x, args, modFn)
		},
	}
}

var hlslCallRenames = map[string]string{
	"mix":         "lerp",
	"fract":       "frac",
	"inversesqrt": "rsqrt",
	"dfdx":        "ddx",
	"dfdy":        "ddy",
}

func formatHLSLCommonCall(x *ir.Call, args []string, modFn string) string {
	joined := strings.Join(args, ", ")
	if renamed, ok := hlslCallRenames[x.Callee]; ok {
		return renamed + "(" + joined + ")"
	}
	switch x.Callee {
	case "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4":
		if t, ok := types.Parse(x.Callee); ok {
			return t.HLSLName() + "(" + joined + ")"
		}
	case "mat2":
		if len(args) == 1 && x.Args[0].Type().IsScalar() {
			if modFn == "_am2d_mod" {
				return "_am2d_mat2Scalar(" + args[0] + ")"
			}
			return fmt.Sprintf("float2x2(%s, 0.0, 0.0, %s)", args[0], args[0])
		}
		return "transpose(float2x2(" + joined + "))"
	case "mat3":
		if len(args) == 1 && x.Args[0].Type().IsScalar() {
			if modFn == "_am2d_mod" {
				return "_am2d_mat3Scalar(" + args[0] + ")"
			}
			s := args[0]
			return fmt.Sprintf("float3x3(%s, 0.0, 0.0, 0.0, %s, 0.0, 0.0, 0.0, %s)", s, s, s)
		}
		return "transpose(float3x3(" + joined + "))"
	case "mat4":
		if len(args) == 1 && x.Args[0].Type().IsScalar() {
			if modFn == "_am2d_mod" {
				return "_am2d_mat4Scalar(" + args[0] + ")"
			}
			s := args[0]
			return fmt.Sprintf("float4x4(%s, 0.0, 0.0, 0.0, 0.0, %s, 0.0, 0.0, 0.0, 0.0, %s, 0.0, 0.0, 0.0, 0.0, %s)", s, s, s, s)
		}
		return "transpose(float4x4(" + joined + "))"
	case "mod":
		return modFn + "(" + joined + ")"
	case "atan":
		if len(args) == 2 {
			return "atan2(" + joined + ")"
		}
		return "atan(" + joined + ")"
	case "discard":
		return "discard"
	}
	return x.Callee + "(" + joined + ")"
}

func newHLSL3DDialect(isVert bool) *codegen.Dialect {
	d := hlslBaseDialect("_amMod")
	if isVert {
		d.ContextTypeName = "VertCtx3D"
	} else {
		d.ContextTypeName = "SurfCtx3D"
	}
	d.DiscardStmt = func(indent string, _ types.Type) string { return indent + "discard;\n" }
	baseCall := d.FormatCall
	d.FormatCall = func(x *ir.Call, args []string) string {
		if mapped, ok := codegen.MapSamplerCall3D(x.Callee, isVert); ok {
			return mapped + "(" + strings.Join(args, ", ") + ")"
		}
		return baseCall(x, args)
	}
	return &d
}

// PackUniforms packs live captured ExtVals directly into a 16-byte aligned HLSL
// cbuffer byte slice with zero reflection and zero map allocations.
func PackUniforms(layout UniformLayout, resolve func(sourcePath string) (capture.ExtVal, bool)) []byte {
	if layout.TotalBytes <= 0 {
		return nil
	}
	buf := make([]byte, layout.TotalBytes)
	for _, sl := range layout.Slots {
		if val, ok := resolve(sl.SourcePath); ok {
			writeExtVal(buf, sl.ByteOffset, sl.Type, val)
		}
	}
	return buf
}

// WritePackedSlot encodes one non-array scalar, vector, or matrix uniform value
// into a 16-byte aligned HLSL/MSL cbuffer byte slice at byte offset off.
func WritePackedSlot(buf []byte, off int, k types.Kind, num float64, b, isBool bool, floats []float64) {
	putU32 := func(at int, u uint32) {
		if at >= 0 && at+4 <= len(buf) {
			binary.LittleEndian.PutUint32(buf[at:], u)
		}
	}
	putF32 := func(at int, f float32) { putU32(at, math.Float32bits(f)) }

	switch k {
	case types.Float:
		if isBool {
			if b {
				putF32(off, 1)
			} else {
				putF32(off, 0)
			}
		} else {
			putF32(off, float32(num))
		}
	case types.Int:
		putU32(off, uint32(int32(num)))
	case types.Uint:
		putU32(off, uint32(num))
	case types.Bool:
		if b || num != 0 {
			putU32(off, 1)
		}
	case types.Vec2, types.Vec3, types.Vec4:
		lanes := int(k-types.Vec2) + 2
		for i := 0; i < lanes && i < len(floats); i++ {
			putF32(off+i*4, float32(floats[i]))
		}
	case types.IVec2, types.IVec3, types.IVec4:
		lanes := int(k-types.IVec2) + 2
		for i := 0; i < lanes && i < len(floats); i++ {
			putU32(off+i*4, uint32(int32(floats[i])))
		}
	case types.UVec2, types.UVec3, types.UVec4:
		lanes := int(k-types.UVec2) + 2
		for i := 0; i < lanes && i < len(floats); i++ {
			putU32(off+i*4, uint32(floats[i]))
		}
	case types.Mat2, types.Mat3, types.Mat4:
		dim := int(k-types.Mat2) + 2
		for col := range dim {
			for row := range dim {
				if srcIdx := col*dim + row; srcIdx < len(floats) {
					putF32(off+col*16+row*4, float32(floats[srcIdx]))
				}
			}
		}
	}
}

func writeExtVal(buf []byte, off int, typ types.Type, v capture.ExtVal) {
	v = capture.Unwrap(v)
	if typ.Kind == types.Array {
		if typ.Elem == nil {
			return
		}
		elemStride := hlslArrayStrideDwords(typ.Elem) * 4
		for i := 0; i < typ.ArrayLen && i < len(v.Items); i++ {
			writeExtVal(buf, off+i*elemStride, *typ.Elem, v.Items[i])
		}
		return
	}
	WritePackedSlot(buf, off, typ.Kind, v.Num, v.Bool, v.Kind == capture.ExtBool, v.Floats)
}
