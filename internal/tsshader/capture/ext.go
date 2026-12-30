package capture

import (
	"fmt"
	"sort"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
)

type ExtKind uint8

const (
	ExtNull ExtKind = iota
	ExtNumber
	ExtBool
	ExtVec
	ExtMat
	ExtArray
	ExtFunc
	ExtImage
	ExtObject
	ExtObjRef
	ExtComptime
)

// ExtTexMeta carries optional 3D Texture sampling metadata captured on an ExtImage.
type ExtTexMeta struct {
	WrapS   int
	WrapT   int
	FlipY   bool
	SRGB    bool
	Nearest bool
}

// ExtVal represents a captured JS external value passed from a JS runtime into Go.
type ExtVal struct {
	Kind      ExtKind
	Num       float64
	Bool      bool
	Lanes     int               // for ExtVec (2..4) or ExtMat (2..4)
	Floats    []float64         // for ExtVec / ExtMat
	Items     []ExtVal          // for ExtArray
	AstID     string            // for ExtFunc
	Externals map[string]ExtVal // for ExtFunc
	AssetKind string            // "image" | "gif" | "video" (empty defaults to "image")
	AssetID   int64             // for ExtImage
	TexMeta   *ExtTexMeta       // optional 3D Texture wrapper sampling parameters
	ObjID     int               // for ExtObject / ExtObjRef (shared JS object identity deduplication)
	Fields    map[string]ExtVal // for ExtObject
	Inner     *ExtVal           // for ExtComptime
}

// Unwrap strips a single ExtComptime wrapper if present.
func Unwrap(v ExtVal) ExtVal {
	if v.Kind == ExtComptime && v.Inner != nil {
		return *v.Inner
	}
	return v
}

// TypeOf infers the shader Type of an ExtVal.
func TypeOf(v ExtVal) types.Type {
	switch v.Kind {
	case ExtComptime:
		if v.Inner != nil {
			return TypeOf(*v.Inner)
		}
	case ExtNumber:
		return types.TypeFloat
	case ExtBool:
		return types.TypeBool
	case ExtVec:
		return types.FloatVec(v.Lanes)
	case ExtMat:
		return types.MatOf(v.Lanes)
	case ExtArray:
		if len(v.Items) > 0 {
			return types.ArrayOf(TypeOf(v.Items[0]), len(v.Items))
		}
	case ExtImage:
		return types.TypeSampler
	}
	return types.Type{}
}

// ToUniformGo converts a live captured ExtVal into a Go uniform value accepted by haruhikage/shader.Options.
func ToUniformGo(v ExtVal) any {
	switch v.Kind {
	case ExtNumber:
		return float32(v.Num)
	case ExtBool:
		if v.Bool {
			return float32(1)
		}
		return float32(0)
	case ExtVec:
		switch len(v.Floats) {
		case 2:
			return [2]float32{float32(v.Floats[0]), float32(v.Floats[1])}
		case 3:
			return [3]float32{float32(v.Floats[0]), float32(v.Floats[1]), float32(v.Floats[2])}
		case 4:
			return [4]float32{float32(v.Floats[0]), float32(v.Floats[1]), float32(v.Floats[2]), float32(v.Floats[3])}
		}
	case ExtMat:
		out := make([]float32, len(v.Floats))
		for i, f := range v.Floats {
			out[i] = float32(f)
		}
		return out
	case ExtArray:
		var out []float32
		for _, it := range v.Items {
			switch it.Kind {
			case ExtNumber:
				out = append(out, float32(it.Num))
			case ExtVec:
				for _, f := range it.Floats {
					out = append(out, float32(f))
				}
			}
		}
		return out
	}
	return float32(0)
}

// CacheKey computes a deterministic template cache key for (fn, entryKind, captured shapes/comptime values).
func CacheKey(fn *Func, entryKind string, exts map[string]ExtVal) string {
	var b strings.Builder
	b.WriteString(fn.ID)
	b.WriteByte('|')
	b.WriteString(entryKind)
	if sig := ExternalsSignature(fn, exts); sig != "" {
		b.WriteByte('|')
		b.WriteString(sig)
	}
	return b.String()
}

// Material3DCacheKey computes a deterministic template cache key for a paired 3D (displace, surface) material shader.
func Material3DCacheKey(displaceFn *Func, displaceExt map[string]ExtVal, surfaceFn *Func, surfaceExt map[string]ExtVal) string {
	var b strings.Builder
	b.WriteString("M3D|")
	if displaceFn != nil {
		b.WriteString("D:")
		b.WriteString(displaceFn.ID)
		if sig := ExternalsSignature(displaceFn, displaceExt); sig != "" {
			b.WriteByte('(')
			b.WriteString(sig)
			b.WriteByte(')')
		}
	}
	b.WriteByte('|')
	if surfaceFn != nil {
		b.WriteString("S:")
		b.WriteString(surfaceFn.ID)
		if sig := ExternalsSignature(surfaceFn, surfaceExt); sig != "" {
			b.WriteByte('(')
			b.WriteString(sig)
			b.WriteByte(')')
		}
	}
	return b.String()
}

// ExternalsSignature computes a deterministic signature of captured external shapes and comptime/const values.
func ExternalsSignature(fn *Func, exts map[string]ExtVal) string {
	if len(exts) == 0 {
		return ""
	}
	keys := make([]string, 0, len(exts))
	for k := range exts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for i, k := range keys {
		if i > 0 {
			b.WriteByte('|')
		}
		b.WriteString(k)
		b.WriteByte('=')
		isConst := fn != nil && fn.TopConsts.Has(k)
		writeExtSig(&b, exts[k], isConst)
	}
	return b.String()
}

func writeExtSig(b *strings.Builder, v ExtVal, isConst bool) {
	switch v.Kind {
	case ExtComptime:
		b.WriteString("ct(")
		if v.Inner != nil {
			writeExtSig(b, *v.Inner, true)
		}
		b.WriteByte(')')
	case ExtNumber:
		if isConst {
			fmt.Fprintf(b, "cf:%g", v.Num)
		} else {
			b.WriteString("uf")
		}
	case ExtBool:
		if isConst {
			fmt.Fprintf(b, "cb:%v", v.Bool)
		} else {
			b.WriteString("ub")
		}
	case ExtVec:
		if isConst {
			fmt.Fprintf(b, "cv%d:%v", v.Lanes, v.Floats)
		} else {
			fmt.Fprintf(b, "uv%d", v.Lanes)
		}
	case ExtMat:
		if isConst {
			fmt.Fprintf(b, "cm%d:%v", v.Lanes, v.Floats)
		} else {
			fmt.Fprintf(b, "um%d", v.Lanes)
		}
	case ExtArray:
		if isConst {
			fmt.Fprintf(b, "ca%d[", len(v.Items))
			for i, it := range v.Items {
				if i > 0 {
					b.WriteByte(',')
				}
				writeExtSig(b, it, true)
			}
			b.WriteByte(']')
		} else {
			fmt.Fprintf(b, "ua%d:", len(v.Items))
			if len(v.Items) > 0 {
				writeExtSig(b, v.Items[0], false)
			}
		}
	case ExtFunc:
		b.WriteString("fn:")
		b.WriteString(v.AstID)
		if len(v.Externals) > 0 {
			hFn, _ := Lookup(v.AstID)
			fkeys := make([]string, 0, len(v.Externals))
			for fk := range v.Externals {
				fkeys = append(fkeys, fk)
			}
			sort.Strings(fkeys)
			b.WriteByte('{')
			for _, fk := range fkeys {
				b.WriteString(fk)
				b.WriteByte('=')
				tc := hFn != nil && hFn.TopConsts.Has(fk)
				writeExtSig(b, v.Externals[fk], tc)
				b.WriteByte(';')
			}
			b.WriteByte('}')
		}
	case ExtImage:
		b.WriteString("img")
	case ExtObject:
		if v.ObjID > 0 {
			fmt.Fprintf(b, "obj#%d", v.ObjID)
		}
		keys := make([]string, 0, len(v.Fields))
		for k := range v.Fields {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		b.WriteByte('{')
		for _, k := range keys {
			b.WriteString(k)
			b.WriteByte(':')
			writeExtSig(b, v.Fields[k], isConst)
			b.WriteByte(',')
		}
		b.WriteByte('}')
	case ExtObjRef:
		fmt.Fprintf(b, "ref#%d", v.ObjID)
	default:
		b.WriteString("null")
	}
}

// IndexObjects walks exts and indexes every shared ExtObject by ObjID -> (ExtVal, canonical path).
func IndexObjects(exts map[string]ExtVal) (map[int]ExtVal, map[int]string) {
	var objByID map[int]ExtVal
	var objPathByID map[int]string
	var walk func(m map[string]ExtVal, prefix string)
	walk = func(m map[string]ExtVal, prefix string) {
		if len(m) == 0 {
			return
		}
		keys := make([]string, 0, len(m))
		for k := range m {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			v := Unwrap(m[k])
			p := prefix + k
			switch v.Kind {
			case ExtObject:
				if v.ObjID > 0 {
					if objByID == nil {
						objByID = make(map[int]ExtVal)
						objPathByID = make(map[int]string)
					}
					if _, exists := objByID[v.ObjID]; !exists {
						objByID[v.ObjID] = v
						objPathByID[v.ObjID] = p
					}
				}
				walk(v.Fields, p+".")
			case ExtFunc:
				walk(v.Externals, p+".")
			}
		}
	}
	walk(exts, "")
	return objByID, objPathByID
}

// ResolvePath resolves a dotted capture path (e.g. "u.Time") against exts, dereferencing ExtObjRef via objByID.
func ResolvePath(exts map[string]ExtVal, path string, objByID map[int]ExtVal) (ExtVal, bool) {
	parts := strings.Split(path, ".")
	cur, ok := exts[parts[0]]
	if !ok {
		return ExtVal{}, false
	}
	deref := func() {
		cur = Unwrap(cur)
		if cur.Kind == ExtObjRef && objByID != nil {
			if target, ok := objByID[cur.ObjID]; ok {
				cur = target
			}
		}
	}
	for _, field := range parts[1:] {
		deref()
		switch cur.Kind {
		case ExtObject:
			next, exists := cur.Fields[field]
			if !exists {
				return ExtVal{}, false
			}
			cur = next
		case ExtFunc:
			next, exists := cur.Externals[field]
			if !exists {
				return ExtVal{}, false
			}
			cur = next
		default:
			return ExtVal{}, false
		}
	}
	deref()
	return cur, true
}
