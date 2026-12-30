// Package shader compiles and draws custom TypeScript/JavaScript fragment and
// layer effect shaders directly on the GPU (Direct3D 11 HLSL on Windows, Metal
// MSL on macOS, Vulkan GLSL/SPIR-V on Linux) and identically on the CPU.
package shader

import (
	"fmt"
	"math"
	"reflect"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/build"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/interp"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/ir"
	"github.com/AnonTokyoLabs/haruhikage/internal/tsshader/types"
	"github.com/AnonTokyoLabs/haruhikage/math/geom"
)

// Shader is a compiled fragment or layer effect shader safe to share across
// render workers.
type Shader struct {
	mod      *ir.Module
	prog     *interp.Program
	progOnce sync.Once
	fx       *scene.Effect
	uniforms map[string]uniform
	words    int
	kind     kind
	backdrop bool
}

type kind uint8

const (
	fragment kind = iota
	colorEffect
	distortionEffect
	layerEffect
)

var kindNames = [...]string{
	fragment:         "Fragment",
	colorEffect:      "ColorEffect",
	distortionEffect: "DistortionEffect",
	layerEffect:      "LayerEffect",
}

type uniform struct {
	t       types.Type
	word, n int
}

const (
	scaleWord    = 2*interp.MaxImages + 2
	insetWord    = scaleWord + 1
	row0Word     = insetWord + 2
	row1Word     = row0Word + 3
	areaWord     = row1Word + 3
	instanceWord = areaWord + 4
	bridgeWords  = interp.BridgeWords
)

func (s *Shader) ensureProg() *interp.Program {
	if s.prog != nil {
		return s.prog
	}
	if s.mod == nil {
		return nil
	}
	s.progOnce.Do(func() {
		if p, err := interp.New(s.mod); err == nil {
			s.prog = p
		}
	})
	return s.prog
}

func kindFromEntry(name string) (kind, error) {
	switch name {
	case "Fragment":
		return fragment, nil
	case "ColorEffect":
		return colorEffect, nil
	case "DistortionEffect":
		return distortionEffect, nil
	case "LayerEffect":
		return layerEffect, nil
	}
	return 0, fmt.Errorf("shader: unknown entry kind %q", name)
}

// Compile compiles a standalone TypeScript/JavaScript 2D shader from source.
func Compile(src string) (*Shader, error) {
	built, err := build.BuildSource("shader.ts", src)
	if err != nil {
		return nil, err
	}
	return compileModule(built.Module)
}

// MustCompile compiles src and panics on error.
func MustCompile(src string) *Shader {
	s, err := Compile(src)
	if err != nil {
		panic(err)
	}
	return s
}

func compileModule(mod *ir.Module) (*Shader, error) {
	if mod == nil || mod.Entry == nil {
		return nil, fmt.Errorf("shader: nil IR module")
	}
	k, err := kindFromEntry(mod.EntryKind)
	if err != nil {
		return nil, err
	}
	s := &Shader{
		mod:      mod,
		uniforms: make(map[string]uniform, len(mod.Uniforms)),
		words:    bridgeWords,
		kind:     k,
		backdrop: mod.UsesBackdrop,
	}
	for _, u := range mod.Uniforms {
		n := u.Type.WordCount()
		s.uniforms[u.Name] = uniform{t: u.Type, word: s.words, n: n}
		s.words += n
	}
	s.fx = &scene.Effect{
		Name:     "shader",
		Backdrop: mod.UsesBackdrop,
		Pixels:   func() scene.EffectPixels { return &pixels{s: s, backdrop: mod.UsesBackdrop} },
	}
	code(mod, s.fx)
	return s, nil
}

// Options configures uniforms, bound textures, corner radius, and layer effect parameters.
type Options struct {
	Uniforms        map[string]any
	Images          [4]*haruhikage.Bitmap
	Radius          float32
	MaxSampleOffset geom.Point
	BackdropBlur    float32
	// ExactLayerSize requests exact pixel dimensions for offscreen layer textures
	// without rounding up to block multiples (for Effects).
	ExactLayerSize bool
}

// Draw fills rectangle r with the shader.
func (s *Shader) Draw(p *haruhikage.Painter, r geom.Rect, o Options) {
	s.must(fragment)
	p.ShaderEffect(s.fx, r, o.Radius, s.input(p, r, r, o, geom.Point{}))
}

const (
	MaxInstanceStride = 16
	MaxInstances      = 1 << 16
)

// Instances specifies quads and per-instance float payloads for DrawInstances.
type Instances struct {
	Rects  []geom.Rect
	Data   []float32
	Stride int
}

// DrawInstances renders many quads in a single instanced GPU draw call.
func (s *Shader) DrawInstances(p *haruhikage.Painter, in Instances, o Options) {
	s.must(fragment)
	switch {
	case s.backdrop:
		panic("shader: a shader reading its backdrop draws one rectangle (Draw), not instances")
	case in.Stride < 0 || in.Stride > MaxInstanceStride:
		panic(fmt.Sprintf("shader: an instance's stride is %d floats, not from 0 to %d", in.Stride, MaxInstanceStride))
	case len(in.Rects) > MaxInstances:
		panic(fmt.Sprintf("shader: %d instances in one draw, beyond %d", len(in.Rects), MaxInstances))
	case len(in.Data) != len(in.Rects)*in.Stride:
		panic(fmt.Sprintf("shader: %d floats of data for %d instances of %d", len(in.Data), len(in.Rects), in.Stride))
	case len(in.Rects) == 0:
		return
	}
	p.ShaderInstances(s.fx, in.Rects, in.Data, in.Stride, o.Radius, s.input(p, geom.Rect{}, geom.Rect{}, o, geom.Point{}))
}

// Effect wraps a ColorEffect, DistortionEffect, or LayerEffect shader as a
// haruhikage.LayerEffect for Painter.Layer.
func (s *Shader) Effect(o Options) Effect {
	if s.kind == fragment {
		panic("shader: Effect of a shader of Fragment: an effect's has ColorEffect, DistortionEffect or LayerEffect")
	}
	return Effect{s: s, o: o}
}

// Effect implements haruhikage.LayerEffect and haruhikage.ExactLayerSizeEffect.
type Effect struct {
	s *Shader
	o Options
}

func (fx Effect) EffectMargin() geom.Point { return fx.o.MaxSampleOffset }
func (fx Effect) ExactLayerSize() bool     { return fx.o.ExactLayerSize }

func (fx Effect) PaintEffect(p *haruhikage.Painter, box geom.Rect, content *haruhikage.Bitmap, inset geom.Point) {
	if fx.s == nil || content == nil {
		return
	}
	o := fx.o
	o.Images[interp.LayerImage] = content
	s := p.Scale()
	w, h := content.Size()
	area := geom.Rect{X: box.X - inset.X/s, Y: box.Y - inset.Y/s, W: float32(w) / s, H: float32(h) / s}
	p.ShaderEffect(fx.s.fx, area, 0, fx.s.input(p, box, area, o, inset))
}

func (s *Shader) must(k kind) {
	if s.kind != k {
		panic(fmt.Sprintf("shader: a shader of %s draws through Effect, not Draw or Fill", kindNames[s.kind]))
	}
}

type colorValue struct {
	u uniform
	c haruhikage.Color
}

type wideColor struct {
	u uniform
	c [4]float32
}

func writeColor(lanes []uint32, c [4]float32) {
	for i := range lanes {
		lanes[i] = math.Float32bits(c[i])
	}
}

func (s *Shader) input(p *haruhikage.Painter, r, area geom.Rect, o Options, inset geom.Point) haruhikage.ShaderInput {
	words := p.EffectWords(s.words)
	for i, b := range o.Images {
		if b != nil {
			w, h := b.Size()
			words[2*i], words[2*i+1] = math.Float32bits(float32(w)), math.Float32bits(float32(h))
		}
	}
	words[scaleWord-2], words[scaleWord-1] = math.Float32bits(r.W), math.Float32bits(r.H)
	words[scaleWord] = math.Float32bits(p.Scale())
	words[insetWord], words[insetWord+1] = math.Float32bits(inset.X), math.Float32bits(inset.Y)
	var blur float32
	if s.backdrop {
		blur = max(o.BackdropBlur, 0) * p.Scale()
		bk := p.EffectBackdrop(area, blur, inset)
		i := interp.BackdropImage
		words[2*i], words[2*i+1] = math.Float32bits(float32(bk.W)), math.Float32bits(float32(bk.H))
		for k, x := range bk.ToFrame[0] {
			words[row0Word+k] = math.Float32bits(x)
		}
		for k, x := range bk.ToFrame[1] {
			words[row1Word+k] = math.Float32bits(x)
		}
		words[areaWord], words[areaWord+1], words[areaWord+2] = math.Float32bits(bk.Origin[0]), math.Float32bits(bk.Origin[1]), math.Float32bits(bk.Down)
	}
	var mapColors []colorValue
	for name, v := range o.Uniforms {
		u, ok := s.uniforms[name]
		if !ok || name == "" || name[0] == '_' {
			continue
		}
		if c, ok := v.(haruhikage.Color); ok && (u.t.Kind == types.Vec3 || u.t.Kind == types.Vec4) {
			mapColors = append(mapColors, colorValue{u, c})
			continue
		}
		scKind := u.t.ScalarType().Kind
		if u.t.Kind == types.Array && u.t.Elem != nil {
			scKind = u.t.Elem.ScalarType().Kind
		}
		set(words[u.word:u.word+u.n], scKind, name, v)
	}
	in := haruhikage.ShaderInput{Uniforms: words, Images: o.Images, Blur: blur}
	var buf [8]wideColor
	wide := buf[:0]
	for _, cv := range mapColors {
		srgb, w := p.EffectColor(cv.c)
		writeColor(words[cv.u.word:cv.u.word+cv.u.n], srgb)
		if w != srgb {
			wide = append(wide, wideColor{cv.u, w})
		}
	}
	if len(wide) > 0 {
		in.WideUniforms = p.EffectWords(s.words)
		copy(in.WideUniforms, words)
		for _, x := range wide {
			writeColor(in.WideUniforms[x.u.word:x.u.word+x.u.n], x.c)
		}
	}
	return in
}

func set(lanes []uint32, kind types.Kind, name string, v any) {
	if c, ok := v.(haruhikage.Color); ok {
		for i, x := range [4]uint8{c.R, c.G, c.B, c.A} {
			if i < len(lanes) {
				lanes[i] = lane(kind, reflect.ValueOf(float64(x)/255))
			}
		}
		return
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Slice, reflect.Array:
		for i := 0; i < rv.Len() && i < len(lanes); i++ {
			if !number(rv.Index(i)) {
				panic(fmt.Sprintf("shader: the uniform %s is set to a %T, not numbers", name, v))
			}
			lanes[i] = lane(kind, rv.Index(i))
		}
	default:
		if !rv.IsValid() || !number(rv) {
			panic(fmt.Sprintf("shader: the uniform %s is set to a %T, not a number, numbers or a Color", name, v))
		}
		if len(lanes) > 0 {
			lanes[0] = lane(kind, rv)
		}
	}
}

func number(x reflect.Value) bool {
	switch x.Kind() {
	case reflect.Bool, reflect.Float32, reflect.Float64,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return true
	}
	return false
}

func lane(kind types.Kind, x reflect.Value) uint32 {
	var i int64
	var f float64
	switch x.Kind() {
	case reflect.Bool:
		if x.Bool() {
			i, f = 1, 1
		}
	case reflect.Float32, reflect.Float64:
		f = x.Float()
		i = int64(f)
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		i, f = int64(x.Uint()), float64(x.Uint())
	default:
		i, f = x.Int(), float64(x.Int())
	}
	switch kind {
	case types.Float:
		return math.Float32bits(float32(f))
	case types.Bool:
		if f != 0 {
			return 1
		}
		return 0
	}
	return uint32(i)
}

type pixels struct {
	s        *Shader
	prog     *interp.Program
	in       interp.Inputs
	rect     scene.Rect
	scale    float32
	words    []uint32
	backdrop bool
	bd       sync.Once
}

func (x *pixels) Begin(op *scene.EffectOp, rect scene.Rect, radii [4]float32) {
	if x.prog == nil && x.s != nil {
		x.prog = x.s.ensureProg()
	}
	x.rect = rect
	x.in.Uniforms = op.Uniforms
	x.in.Images = x.in.Images[:0]
	for _, img := range op.Images {
		if img == nil || len(img.Pixels()) < 4*img.W*img.H {
			x.in.Images = append(x.in.Images, nil)
		} else {
			x.in.Images = append(x.in.Images, sceneImage{img})
		}
	}
	x.bd = sync.Once{}
	x.scale = 1
	if len(op.Uniforms) > scaleWord {
		x.scale = math.Float32frombits(op.Uniforms[scaleWord])
	}
	if op.InstanceCount() > 0 && len(op.Uniforms) >= bridgeWords {
		x.words = append(x.words[:0], op.Uniforms...)
		inst := x.words[instanceWord:bridgeWords]
		clear(inst)
		copy(inst[:interp.MaxInstanceData], op.InstanceData(0))
		_, size := op.InstanceRect(0)
		for k, v := range [4]float32{float32(op.Instance), size[0], size[1], 1} {
			inst[interp.MaxInstanceData+k] = math.Float32bits(v)
		}
		x.in.Uniforms = x.words
	}
}

func (x *pixels) Color(px, py float32, b *scene.BackdropImage) [4]float32 {
	if x.prog == nil {
		return [4]float32{}
	}
	if x.backdrop && b != nil {
		x.bd.Do(func() { x.in.Images[interp.BackdropImage] = backdropTexels{b} })
	}
	c, ok := x.prog.Color(&x.in, [4]float32{px, py, 0, 1}, (px-x.rect.X)/x.scale, (py-x.rect.Y)/x.scale)
	if !ok {
		return [4]float32{}
	}
	return c
}

type backdropTexels struct{ b *scene.BackdropImage }

func (t backdropTexels) Size() (int, int)       { return t.b.W, t.b.H }
func (t backdropTexels) At(x, y int) [4]float32 { return [4]float32(t.b.Pix[4*(y*t.b.W+x):][:4]) }

type sceneImage struct{ img *scene.Image }

func (s sceneImage) Size() (int, int) { return s.img.W, s.img.H }
func (s sceneImage) At(x, y int) [4]float32 {
	p := s.img.Pix[4*(y*s.img.W+x):][:4]
	return [4]float32{float32(p[0]) / 255, float32(p[1]) / 255, float32(p[2]) / 255, float32(p[3]) / 255}
}
