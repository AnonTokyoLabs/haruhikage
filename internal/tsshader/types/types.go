// Package types defines the static GPU shader type system, sampler slots,
// source spans, swizzle resolution, and target-language identifier escaping.
package types

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/adt"
)

// Span records a source location for compiler diagnostics.
type Span struct {
	File string
	Line int
	Col  int
}

// Errorf formats a diagnostic error prefixed with file:line when available.
func (s Span) Errorf(format string, args ...any) error {
	msg := fmt.Sprintf(format, args...)
	if s.File != "" && s.Line > 0 {
		return fmt.Errorf("%s:%d: %s", s.File, s.Line, msg)
	}
	if s.Line > 0 {
		return fmt.Errorf("line %d: %s", s.Line, msg)
	}
	return fmt.Errorf("%s", msg)
}

// Kind identifies the category of a shader Type.
type Kind uint8

const (
	Unknown Kind = iota
	Void
	Bool
	Int
	Uint
	Float
	Vec2
	Vec3
	Vec4
	IVec2
	IVec3
	IVec4
	UVec2
	UVec3
	UVec4
	Mat2
	Mat3
	Mat4
	Array
	Sampler
	Context
)

type kindInfo struct {
	name   string
	hlsl   string
	glsl   string
	lanes  int
	words  int
	scalar Kind
}

var kindTable = [...]kindInfo{
	Unknown: {name: "unknown", hlsl: "float", glsl: "float"},
	Void:    {name: "", hlsl: "void", glsl: "void"},
	Bool:    {name: "bool", hlsl: "bool", glsl: "bool", lanes: 1, words: 1, scalar: Bool},
	Int:     {name: "int", hlsl: "int", glsl: "int", lanes: 1, words: 1, scalar: Int},
	Uint:    {name: "uint", hlsl: "uint", glsl: "uint", lanes: 1, words: 1, scalar: Uint},
	Float:   {name: "float", hlsl: "float", glsl: "float", lanes: 1, words: 1, scalar: Float},
	Vec2:    {name: "vec2", hlsl: "float2", glsl: "vec2", lanes: 2, words: 2, scalar: Float},
	Vec3:    {name: "vec3", hlsl: "float3", glsl: "vec3", lanes: 3, words: 3, scalar: Float},
	Vec4:    {name: "vec4", hlsl: "float4", glsl: "vec4", lanes: 4, words: 4, scalar: Float},
	IVec2:   {name: "ivec2", hlsl: "int2", glsl: "ivec2", lanes: 2, words: 2, scalar: Int},
	IVec3:   {name: "ivec3", hlsl: "int3", glsl: "ivec3", lanes: 3, words: 3, scalar: Int},
	IVec4:   {name: "ivec4", hlsl: "int4", glsl: "ivec4", lanes: 4, words: 4, scalar: Int},
	UVec2:   {name: "uvec2", hlsl: "uint2", glsl: "uvec2", lanes: 2, words: 2, scalar: Uint},
	UVec3:   {name: "uvec3", hlsl: "uint3", glsl: "uvec3", lanes: 3, words: 3, scalar: Uint},
	UVec4:   {name: "uvec4", hlsl: "uint4", glsl: "uvec4", lanes: 4, words: 4, scalar: Uint},
	Mat2:    {name: "mat2", hlsl: "float2x2", glsl: "mat2", lanes: 2, words: 4, scalar: Float},
	Mat3:    {name: "mat3", hlsl: "float3x3", glsl: "mat3", lanes: 3, words: 9, scalar: Float},
	Mat4:    {name: "mat4", hlsl: "float4x4", glsl: "mat4", lanes: 4, words: 16, scalar: Float},
	Array:   {name: "array", hlsl: "float", glsl: "float"},
	Sampler: {name: "sampler", hlsl: "float", glsl: "float"},
	Context: {name: "context", hlsl: "float", glsl: "float"},
}

var nameToKind = func() map[string]Kind {
	m := map[string]Kind{
		"":        Void,
		"void":    Void,
		"number":  Float,
		"f32":     Float,
		"i32":     Int,
		"u32":     Uint,
		"boolean": Bool,
	}
	for k, info := range kindTable {
		if Kind(k) != Unknown && Kind(k) != Array && info.name != "" {
			m[info.name] = Kind(k)
		}
	}
	return m
}()

// Type represents a static GPU shader type.
type Type struct {
	Kind     Kind
	Elem     *Type // for Array
	ArrayLen int   // for Array
}

var (
	TypeVoid    = Type{Kind: Void}
	TypeBool    = Type{Kind: Bool}
	TypeInt     = Type{Kind: Int}
	TypeUint    = Type{Kind: Uint}
	TypeFloat   = Type{Kind: Float}
	TypeVec2    = Type{Kind: Vec2}
	TypeVec3    = Type{Kind: Vec3}
	TypeVec4    = Type{Kind: Vec4}
	TypeIVec2   = Type{Kind: IVec2}
	TypeIVec3   = Type{Kind: IVec3}
	TypeIVec4   = Type{Kind: IVec4}
	TypeUVec2   = Type{Kind: UVec2}
	TypeUVec3   = Type{Kind: UVec3}
	TypeUVec4   = Type{Kind: UVec4}
	TypeMat2    = Type{Kind: Mat2}
	TypeMat3    = Type{Kind: Mat3}
	TypeMat4    = Type{Kind: Mat4}
	TypeSampler = Type{Kind: Sampler}
	TypeContext = Type{Kind: Context}
)

// ArrayOf constructs a fixed-length array shader type.
func ArrayOf(elem Type, n int) Type {
	e := elem
	return Type{Kind: Array, Elem: &e, ArrayLen: n}
}

// Parse parses a shader type name such as "vec3" or "[4]vec4".
func Parse(typeName string) (Type, bool) {
	s := strings.TrimSpace(typeName)
	if strings.HasPrefix(s, "[") {
		if closeIdx := strings.IndexByte(s, ']'); closeIdx > 1 {
			if n, err := strconv.Atoi(s[1:closeIdx]); err == nil && n > 0 {
				if elem, ok := Parse(s[closeIdx+1:]); ok {
					return ArrayOf(elem, n), true
				}
			}
		}
		return Type{}, false
	}
	if k, ok := nameToKind[s]; ok {
		return Type{Kind: k}, true
	}
	return Type{}, false
}

func (t Type) info() kindInfo {
	if int(t.Kind) < len(kindTable) {
		return kindTable[t.Kind]
	}
	return kindTable[Unknown]
}

func (t Type) Equals(o Type) bool {
	if t.Kind != o.Kind {
		return false
	}
	if t.Kind == Array {
		return t.ArrayLen == o.ArrayLen && t.Elem != nil && o.Elem != nil && t.Elem.Equals(*o.Elem)
	}
	return true
}

func (t Type) IsInt() bool      { return t.Kind == Int || t.Kind == Uint }
func (t Type) IsScalar() bool   { return t.Kind == Float || t.Kind == Int || t.Kind == Uint }
func (t Type) IsFloatVec() bool { return t.Kind >= Vec2 && t.Kind <= Vec4 }
func (t Type) IsIntVec() bool   { return t.Kind >= IVec2 && t.Kind <= UVec4 }
func (t Type) IsVec() bool      { return t.IsFloatVec() || t.IsIntVec() }
func (t Type) IsMat() bool      { return t.Kind >= Mat2 && t.Kind <= Mat4 }
func (t Type) Lanes() int       { return t.info().lanes }

func (t Type) ScalarType() Type {
	if sc := t.info().scalar; sc != Unknown {
		return Type{Kind: sc}
	}
	return t
}

// FloatVec returns float / vec2 / vec3 / vec4 for lanes 1..4.
func FloatVec(lanes int) Type {
	if lanes == 1 {
		return TypeFloat
	}
	if lanes >= 2 && lanes <= 4 {
		return Type{Kind: Vec2 + Kind(lanes-2)}
	}
	return Type{}
}

// MatOf constructs a square float matrix type (mat2..mat4) for dim 2..4.
func MatOf(dim int) Type {
	if dim >= 2 && dim <= 4 {
		return Type{Kind: Mat2 + Kind(dim-2)}
	}
	return Type{}
}

// VecOf constructs a vector type with the given scalar element type and lane count.
func VecOf(scalar Type, lanes int) Type {
	if lanes == 1 {
		return scalar
	}
	if lanes < 2 || lanes > 4 {
		return Type{}
	}
	switch scalar.Kind {
	case Float:
		return Type{Kind: Vec2 + Kind(lanes-2)}
	case Int:
		return Type{Kind: IVec2 + Kind(lanes-2)}
	case Uint:
		return Type{Kind: UVec2 + Kind(lanes-2)}
	}
	return Type{}
}

// Name returns the canonical shader type name ("float", "vec3", "[4]vec2", etc.).
func (t Type) Name() string {
	if t.Kind == Array && t.Elem != nil {
		return fmt.Sprintf("[%d]%s", t.ArrayLen, t.Elem.Name())
	}
	return t.info().name
}

func (t Type) String() string { return t.Name() }

// HLSLName returns the HLSL type name for local variables, parameters, and casts.
func (t Type) HLSLName() string {
	if t.Kind == Array && t.Elem != nil {
		return t.Elem.HLSLName()
	}
	return t.info().hlsl
}

// MSLName returns the Metal Shading Language type name.
func (t Type) MSLName() string { return t.HLSLName() }

// GLSLName returns the GLSL 4.50 type name.
func (t Type) GLSLName() string {
	if t.Kind == Array && t.Elem != nil {
		return t.Elem.GLSLName()
	}
	return t.info().glsl
}

// WordCount returns the number of 32-bit uniform words occupied by t in the
// flat packed uniform stream (matching CPU interp and Shader.Options).
func (t Type) WordCount() int {
	if t.Kind == Array && t.Elem != nil {
		return max(t.ArrayLen, 0) * t.Elem.WordCount()
	}
	return t.info().words
}

// HLSLUniformDecl returns the HLSL cbuffer member declaration (using column_major for matrices).
func (t Type) HLSLUniformDecl(name string) string {
	switch t.Kind {
	case Mat2, Mat3, Mat4:
		return "column_major " + t.HLSLName() + " " + name
	case Array:
		if t.Elem != nil {
			if t.Elem.IsMat() {
				return fmt.Sprintf("column_major %s %s[%d]", t.Elem.HLSLName(), name, t.ArrayLen)
			}
			return fmt.Sprintf("%s %s[%d]", t.Elem.HLSLName(), name, t.ArrayLen)
		}
	}
	return t.HLSLName() + " " + name
}

// CheckSwizzle validates a vector swizzle (e.g. ".xy", ".rgba") and returns its result Type.
func CheckSwizzle(vecTyp Type, fields string, span Span) (Type, error) {
	if len(fields) < 1 || len(fields) > 4 {
		return Type{}, span.Errorf("invalid vector swizzle .%s (length must be 1..4)", fields)
	}
	maxLane := vecTyp.Lanes()
	for i := range len(fields) {
		var lane int
		switch fields[i] {
		case 'x', 'r', 's':
			lane = 0
		case 'y', 'g', 't':
			lane = 1
		case 'z', 'b', 'p':
			lane = 2
		case 'w', 'a', 'q':
			lane = 3
		default:
			return Type{}, span.Errorf("invalid swizzle component %q in .%s", fields[i], fields)
		}
		if lane >= maxLane {
			return Type{}, span.Errorf("swizzle %q out of bounds for %s", fields, vecTyp)
		}
	}
	return VecOf(vecTyp.ScalarType(), len(fields)), nil
}

// UnifyBranch computes the common type of two ternary/return branches.
func UnifyBranch(a, b Type) Type {
	if a.Equals(b) {
		return a
	}
	if (a.Kind == Float && b.IsInt()) || (a.IsInt() && b.Kind == Float) {
		return TypeFloat
	}
	if a.IsVec() && b.IsScalar() {
		return a
	}
	if b.IsVec() && a.IsScalar() {
		return b
	}
	return a
}

// SamplerSlot identifies a concrete texture/layer/backdrop source bound to a Sampler.
type SamplerSlot uint8

const (
	SamplerNone SamplerSlot = iota
	SamplerLayer
	SamplerBackdrop
	SamplerImage0
	SamplerImage1
	SamplerImage2
	SamplerImage3
	SamplerImage4
	SamplerImage5
	SamplerImage6
)

var samplerKeys = [...]string{
	SamplerNone:     "none",
	SamplerLayer:    "layer",
	SamplerBackdrop: "backdrop",
	SamplerImage0:   "image0",
	SamplerImage1:   "image1",
	SamplerImage2:   "image2",
	SamplerImage3:   "image3",
	SamplerImage4:   "image4",
	SamplerImage5:   "image5",
	SamplerImage6:   "image6",
}

func (s SamplerSlot) Key() string {
	if int(s) < len(samplerKeys) {
		return samplerKeys[s]
	}
	return "none"
}

func (s SamplerSlot) ImageIndex() int {
	if s >= SamplerImage0 && s <= SamplerImage6 {
		return int(s - SamplerImage0)
	}
	return -1
}

func (s SamplerSlot) SampleFn() string    { return s.Key() + "Sample" }
func (s SamplerSlot) SampleRawFn() string { return s.Key() + "SampleRaw" }
func (s SamplerSlot) AtFn() string        { return s.Key() + "At" }
func (s SamplerSlot) SizeFn() string {
	if s == SamplerLayer || s == SamplerBackdrop {
		return "rectSize"
	}
	return s.Key() + "Size"
}

var hlslReservedKeywords = adt.NewSet(
	"auto", "bool", "break", "case", "cbuffer", "centroid", "char", "class",
	"clip", "column_major", "compile", "const", "continue", "default", "discard",
	"do", "double", "else", "enum", "extern", "false", "fixed", "float", "for",
	"frac", "half", "if", "in", "inline", "inout", "input", "int", "interface",
	"lerp", "line", "linear", "long", "matrix", "max", "min", "namespace",
	"nointerpolation", "noperspective", "out", "output", "packoffset", "pass",
	"point", "precise", "register", "return", "row_major", "sample", "sampler",
	"saturate", "shared", "short", "signed", "sizeof", "snorm", "static", "string",
	"struct", "switch", "tbuffer", "technique", "texture", "true", "typedef",
	"uint", "uniform", "union", "unorm", "unsigned", "vector", "void", "volatile", "while",
	// Avoid collisions with haruhikage's shader.hlsl / effect.hlsl runtime globals & types:
	"samp", "maskTex", "colorTex", "backdropTex", "clipTex", "effect", "effectps",
	"Effect", "Frame", "VSOut", "PSOut",
)

var mslReservedKeywords = adt.NewSet(
	"device", "constant", "thread", "threadgroup",
	"kernel", "vertex", "fragment", "metal",
	"using", "template", "typename", "operator",
	"this", "new", "delete", "nullptr",
	"constexpr", "private", "public", "protected",
	"virtual", "decltype", "alignas", "alignof",
	"auto", "bool", "break", "case", "char", "class",
	"const", "continue", "default", "do", "double", "else", "enum", "extern",
	"false", "float", "for", "half", "if", "inline", "int", "long", "namespace",
	"register", "return", "short", "signed", "sizeof", "static", "struct",
	"switch", "true", "typedef", "uint", "union", "unsigned", "void", "volatile", "while",
	// Avoid collisions with haruhikage's shader.metal / effect.metal:
	"uniforms", "shaderInstance", "shaderMain", "shaderFragment",
)

var glslReservedKeywords = adt.NewSet(
	// GLSL 4.50 keywords
	"attribute", "const", "uniform", "varying", "buffer", "shared", "coherent",
	"volatile", "restrict", "readonly", "writeonly", "layout", "centroid", "flat",
	"smooth", "noperspective", "patch", "sample", "break", "continue", "do", "for",
	"while", "switch", "case", "default", "if", "else", "subroutine", "in", "out",
	"inout", "float", "double", "int", "void", "bool", "true", "false", "invariant",
	"precise", "discard", "return", "mat2", "mat3", "mat4", "dmat2", "dmat3", "dmat4",
	"mat2x2", "mat2x3", "mat2x4", "mat3x2", "mat3x3", "mat3x4", "mat4x2", "mat4x3", "mat4x4",
	"dmat2x2", "dmat2x3", "dmat2x4", "dmat3x2", "dmat3x3", "dmat3x4", "dmat4x2", "dmat4x3", "dmat4x4",
	"vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4",
	"bvec2", "bvec3", "bvec4", "dvec2", "dvec3", "dvec4",
	"uint", "atomic_uint", "struct", "sampler1D", "sampler2D", "sampler3D", "samplerCube",
	// GLSL 4.50 reserved for future use
	"common", "partition", "active", "asm", "class", "union", "enum", "typedef",
	"template", "this", "resource", "goto", "inline", "noinline", "public", "static",
	"extern", "external", "interface", "long", "short", "half", "fixed", "unsigned",
	"superp", "input", "output", "hvec2", "hvec3", "hvec4", "fvec2", "fvec3", "fvec4",
	"sampler3DRect", "filter", "sizeof", "cast", "namespace", "using",
	// Host shader globals & types in haruhikage/internal/gpu/vulkan/shader.frag / effect.frag
	"effect", "main", "Effect", "Frame", "Inst", "T0", "T1", "T2", "T3",
	"uMask", "uColor", "uBackdrop", "uClip", "uStops", "insts",
)

// HLSLSafeIdent escapes HLSL reserved keywords used as JS/IR variable names.
func HLSLSafeIdent(name string) string {
	if hlslReservedKeywords.Has(name) {
		return "_h_" + name
	}
	return name
}

// MSLSafeIdent escapes MSL reserved keywords used as JS/IR variable names.
func MSLSafeIdent(name string) string {
	if mslReservedKeywords.Has(name) {
		return "_m_" + name
	}
	return name
}

// GLSLSafeIdent escapes GLSL reserved keywords used as JS/IR variable names.
func GLSLSafeIdent(name string) string {
	if glslReservedKeywords.Has(name) {
		return "_g_" + name
	}
	return name
}
