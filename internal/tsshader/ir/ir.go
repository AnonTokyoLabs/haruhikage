// Package ir defines the typed intermediate representation (IR) for GPU shaders,
// along with generic traversal/cloning and IR-level passes (validation, fusion).
package ir

import "github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"

// EffectKind identifies the 2D effect entry kind of a shader module.
type EffectKind uint8

const (
	EffectUnknown EffectKind = iota
	EffectColor
	EffectLayer
	EffectDistortion
)

type Uniform struct {
	Name   string // Exported uniform name (e.g. U_w)
	Type   types.Type
	Source string // Capture source path (e.g. "w" or "u.Time")
}

type Const struct {
	Name    string
	Type    types.Type
	Literal string
}

type Param struct {
	Name string
	Type types.Type
}

type Func struct {
	Name     string
	Params   []Param
	Return   types.Type
	Body     []Stmt
	SourceID string // Func ID + specialization key for fusion deduplication
}

type Module struct {
	EntryKind       string // "Fragment" | "ColorEffect" | "DistortionEffect" | "LayerEffect" | "Material3D"
	Uniforms        []Uniform
	Consts          []Const
	Helpers         []*Func
	Entry           *Func
	Displace        *Func   // Material3D vertex displacement entry
	Surface         *Func   // Material3D fragment surface entry
	DisplaceHelpers []*Func // Material3D vertex-stage reachable helpers
	SurfaceHelpers  []*Func // Material3D fragment-stage reachable helpers
	UsesBackdrop    bool
	UsesDiscard     bool
	UsesImages      bool
	UsesVSTex       bool
	UsesShadow      bool
	UsesPBR         bool
	TexCount        int
}

type Stmt interface{ irStmt() }

type Expr interface {
	irExpr()
	Type() types.Type
}

type (
	BlockStmt struct{ Body []Stmt }
	VarStmt   struct {
		Name string
		Type types.Type
		Init Expr // nil => zero-initialized var
	}
	AssignStmt struct {
		Op    string // "=", "+=", "-=", "*=", "/="
		Left  Expr
		Right Expr
	}
	IfStmt struct {
		Cond Expr
		Then []Stmt
		Else []Stmt
	}
	ForStmt struct {
		Init   Stmt // VarStmt or AssignStmt
		Cond   Expr
		Update Stmt // AssignStmt or IncDecStmt
		Body   []Stmt
	}
	WhileStmt struct {
		Cond Expr
		Body []Stmt
	}
	IncDecStmt struct {
		Op string // "++" or "--"
		X  Expr
	}
	ReturnStmt struct{ Value Expr }
	BreakStmt  struct{}
	ContStmt   struct{}
	ExprStmt   struct{ Expr Expr }
)

func (*BlockStmt) irStmt()  {}
func (*VarStmt) irStmt()    {}
func (*AssignStmt) irStmt() {}
func (*IfStmt) irStmt()     {}
func (*ForStmt) irStmt()    {}
func (*WhileStmt) irStmt()  {}
func (*IncDecStmt) irStmt() {}
func (*ReturnStmt) irStmt() {}
func (*BreakStmt) irStmt()  {}
func (*ContStmt) irStmt()   {}
func (*ExprStmt) irStmt()   {}

type (
	LitFloat struct{ Val float64 }
	LitInt   struct{ Val int64 }
	LitBool  struct{ Val bool }
	Ident    struct {
		Name string
		Typ  types.Type
	}
	Unary struct {
		Op  string
		X   Expr
		Typ types.Type
	}
	Binary struct {
		Op    string
		Left  Expr
		Right Expr
		Typ   types.Type
	}
	Swizzle struct {
		X      Expr
		Fields string
		Typ    types.Type
	}
	Index struct {
		X     Expr
		Index Expr
		Typ   types.Type
	}
	Call struct {
		Callee string
		Args   []Expr
		Typ    types.Type
	}
	Cast struct {
		Target types.Type
		X      Expr
	}
	ArrayLit struct {
		Elem  types.Type
		Items []Expr
	}
)

func (*LitFloat) irExpr() {}
func (*LitInt) irExpr()   {}
func (*LitBool) irExpr()  {}
func (*Ident) irExpr()    {}
func (*Unary) irExpr()    {}
func (*Binary) irExpr()   {}
func (*Swizzle) irExpr()  {}
func (*Index) irExpr()    {}
func (*Call) irExpr()     {}
func (*Cast) irExpr()     {}
func (*ArrayLit) irExpr() {}

func (*LitFloat) Type() types.Type   { return types.TypeFloat }
func (*LitInt) Type() types.Type     { return types.TypeInt }
func (*LitBool) Type() types.Type    { return types.TypeBool }
func (e *Ident) Type() types.Type    { return e.Typ }
func (e *Unary) Type() types.Type    { return e.Typ }
func (e *Binary) Type() types.Type   { return e.Typ }
func (e *Swizzle) Type() types.Type  { return e.Typ }
func (e *Index) Type() types.Type    { return e.Typ }
func (e *Call) Type() types.Type     { return e.Typ }
func (e *Cast) Type() types.Type     { return e.Target }
func (e *ArrayLit) Type() types.Type { return types.ArrayOf(e.Elem, len(e.Items)) }
