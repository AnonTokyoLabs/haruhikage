package shader

import (
	"fmt"
	"math"

	"github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir"
)

// Uniform is a pre-resolved uniform variable handle for fast per-frame updates.
type Uniform struct {
	s    *Shader
	name string
	u    uniform
}

// Uniform looks up the named uniform variable on s (panics if absent).
func (s *Shader) Uniform(name string) Uniform {
	u, ok := s.uniforms[name]
	if !ok || name == "" || name[0] == '_' {
		panic(fmt.Sprintf("shader: no uniform variable %s", name))
	}
	return Uniform{s: s, name: name, u: u}
}

// Values holds pre-packed uniform values updated without reflection or map allocation.
type Values struct {
	s      *Shader
	words  []uint32
	colors []colorValue
}

type colorValue struct {
	u uniform
	c haruhikage.Color
}

// NewValues creates a zero-initialized Values block for s.
func (s *Shader) NewValues() *Values {
	return &Values{s: s, words: make([]uint32, s.words)}
}

func (v *Values) check(u Uniform, what string, ok func(t shaderir.Type) bool) {
	if u.s != v.s {
		panic(fmt.Sprintf("shader: %s is not a uniform variable of the values' shader", u.name))
	}
	if !ok(u.u.t) {
		panic(fmt.Sprintf("shader: %s is a %s, not %s", u.name, u.u.t.String(), what))
	}
}

func is(m shaderir.BasicType) func(shaderir.Type) bool {
	return func(t shaderir.Type) bool { return t.Main == m }
}

func lanesOf(k shaderir.BasicType) func(shaderir.Type) bool {
	return func(t shaderir.Type) bool {
		if t.Main == shaderir.Array {
			t = t.Sub[0]
		}
		return t.Scalar() == k
	}
}

func (v *Values) Float(u Uniform, x float32) *Values {
	v.check(u, "a float", is(shaderir.Float))
	v.words[u.u.word] = math.Float32bits(x)
	return v
}

func (v *Values) Vec2(u Uniform, x, y float32) *Values {
	v.check(u, "a vec2", is(shaderir.Vec2))
	v.floats(u, x, y)
	return v
}

func (v *Values) Vec3(u Uniform, x, y, z float32) *Values {
	v.check(u, "a vec3", is(shaderir.Vec3))
	v.floats(u, x, y, z)
	return v
}

func (v *Values) Vec4(u Uniform, x, y, z, w float32) *Values {
	v.check(u, "a vec4", is(shaderir.Vec4))
	v.floats(u, x, y, z, w)
	return v
}

func (v *Values) Floats(u Uniform, xs ...float32) *Values {
	v.check(u, "of floats", lanesOf(shaderir.Float))
	v.floats(u, xs...)
	return v
}

func (v *Values) floats(u Uniform, xs ...float32) {
	v.fits(u, len(xs))
	for i, x := range xs {
		v.words[u.u.word+i] = math.Float32bits(x)
	}
}

func (v *Values) Int(u Uniform, x int32) *Values {
	v.check(u, "an int", is(shaderir.Int))
	v.words[u.u.word] = uint32(x)
	return v
}

func (v *Values) Ints(u Uniform, xs ...int32) *Values {
	v.check(u, "of ints", lanesOf(shaderir.Int))
	v.fits(u, len(xs))
	for i, x := range xs {
		v.words[u.u.word+i] = uint32(x)
	}
	return v
}

func (v *Values) Uint(u Uniform, x uint32) *Values {
	v.check(u, "a uint", is(shaderir.Uint))
	v.words[u.u.word] = x
	return v
}

func (v *Values) Uints(u Uniform, xs ...uint32) *Values {
	v.check(u, "of uints", lanesOf(shaderir.Uint))
	v.fits(u, len(xs))
	copy(v.words[u.u.word:], xs)
	return v
}

func (v *Values) Bool(u Uniform, b bool) *Values {
	v.check(u, "a bool", is(shaderir.Bool))
	v.words[u.u.word] = 0
	if b {
		v.words[u.u.word] = 1
	}
	return v
}

func (v *Values) Color(u Uniform, c haruhikage.Color) *Values {
	v.check(u, "a vec3 or vec4", func(t shaderir.Type) bool { return t.Main == shaderir.Vec3 || t.Main == shaderir.Vec4 })
	writeColor(v.words[u.u.word:u.u.word+u.u.n], straightSRGB(c))
	for i := range v.colors {
		if v.colors[i].u.word == u.u.word {
			v.colors[i].c = c
			return v
		}
	}
	v.colors = append(v.colors, colorValue{u.u, c})
	return v
}

func (v *Values) fits(u Uniform, n int) {
	if n > u.u.n {
		panic(fmt.Sprintf("shader: %d numbers for %s, a %s of %d", n, u.name, u.u.t.String(), u.u.n))
	}
}

func straightSRGB(c haruhikage.Color) [4]float32 {
	return [4]float32{float32(c.R) / 255, float32(c.G) / 255, float32(c.B) / 255, float32(c.A) / 255}
}

func writeColor(lanes []uint32, c [4]float32) {
	for i := range lanes {
		lanes[i] = math.Float32bits(c[i])
	}
}
