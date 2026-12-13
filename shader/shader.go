// Package shader compiles and draws custom Go-syntax (Kage) fragment shaders
// on the GPU (Direct3D 11 on Windows, Metal on macOS, Vulkan on Linux) and
// identically on the CPU interpreter.
package shader

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"reflect"
	"regexp"
	"sync"

	"github.com/AnonTokyoLabs/haruhikage"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/internal/shader"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir"
	"github.com/AnonTokyoLabs/haruhikage/internal/shaderir/interp"
)

// Shader is a compiled fragment or layer effect shader safe to share across
// render workers.
type Shader struct {
	prog     *interp.Program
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

var entries = [...]struct{ name, wrap string }{
	fragment:         {"Fragment", ""},
	colorEffect:      {"ColorEffect", "return ColorEffect(q, layerAt(q))"},
	distortionEffect: {"DistortionEffect", "return layerSample(DistortionEffect(q))"},
	layerEffect:      {"LayerEffect", "return LayerEffect(q)"},
}

type uniform struct {
	t       shaderir.Type
	word, n int
}

var bridge = []string{
	shader.ImageSizesUniform, shader.RectSizeUniform, shader.ScaleUniform, shader.LayerInsetUniform,
	shader.BackdropRow0Uniform, shader.BackdropRow1Uniform, shader.BackdropAreaUniform, shader.InstanceUniform,
}

const (
	scaleWord    = 2*shader.MaxImages + 2
	insetWord    = scaleWord + 1
	row0Word     = insetWord + 2
	row1Word     = row0Word + 3
	areaWord     = row1Word + 3
	instanceWord = areaWord + 4
	bridgeWords  = instanceWord + 4*(shader.MaxInstanceData/4+1)
)

var bridgeWordsAt = []int{0, scaleWord - 2, scaleWord, insetWord, row0Word, row1Word, areaWord, instanceWord}

var (
	readsBackdrop = regexp.MustCompile(`\bbackdrop(At|Sample)\b`)
	backdropImage = regexp.MustCompile(`\bimage` + fmt.Sprint(shader.BackdropImage) + `(At|Sample|Size)\b`)
	layerImage    = regexp.MustCompile(`\bimage` + fmt.Sprint(shader.LayerImage) + `(At|Sample|Size)\b`)
)

func kindOf(src string) (kind, error) {
	f, err := parser.ParseFile(token.NewFileSet(), "", src, parser.SkipObjectResolution)
	if err != nil {
		return 0, nil
	}
	var found []kind
	for _, d := range f.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Recv == nil {
			for k, e := range entries {
				if fn.Name.Name == e.name {
					found = append(found, kind(k))
				}
			}
		}
	}
	switch {
	case len(found) == 0:
		return 0, nil
	case len(found) > 1:
		return 0, fmt.Errorf("shader: %s and %s: a shader has one entry point", entries[found[0]].name, entries[found[1]].name)
	}
	k := found[0]
	if k != fragment && layerImage.MatchString(src) {
		return 0, fmt.Errorf("shader: an effect's shader reads image0 to image%d: image%d is its content (layerAt, layerSample)", shader.LayerImage-1, shader.LayerImage)
	}
	return k, nil
}

// Compile compiles a Kage/Go fragment shader from source.
func Compile(src string) (*Shader, error) {
	k, err := kindOf(src)
	if err != nil {
		return nil, err
	}
	full := src
	if k != fragment {
		full += "\nfunc Fragment(dst vec4, pos vec2) vec4 {\n\tq := pos - " + shader.LayerInsetUniform + "/pixelScale()\n\t" + entries[k].wrap + "\n}\n"
	}
	p, err := shader.CompileFragment([]byte(full))
	if err != nil {
		return nil, err
	}
	for i, name := range bridge {
		if i >= len(p.UniformNames) || p.UniformNames[i] != name {
			return nil, fmt.Errorf("shader: the uniforms start with %v, not %v", p.UniformNames, bridge)
		}
	}
	backdrop := readsBackdrop.MatchString(src)
	if backdrop && backdropImage.MatchString(src) {
		return nil, fmt.Errorf("shader: a shader reading its backdrop reads image%d no more: it holds the backdrop (backdropAt, backdropSample)", shader.BackdropImage)
	}
	prog, err := interp.New(p)
	if err != nil {
		return nil, err
	}
	s := &Shader{prog: prog, uniforms: map[string]uniform{}, kind: k, backdrop: backdrop}
	for i, n := range interp.UniformWords(p) {
		if i < len(bridgeWordsAt) && s.words != bridgeWordsAt[i] {
			return nil, fmt.Errorf("shader: the bridge's %s at word %d, not %d", p.UniformNames[i], s.words, bridgeWordsAt[i])
		}
		s.uniforms[p.UniformNames[i]] = uniform{t: p.Uniforms[i], word: s.words, n: n}
		s.words += n
	}
	s.fx = &scene.Effect{
		Name:     "shader",
		Backdrop: backdrop,
		Pixels:   func() scene.EffectPixels { return &pixels{prog: prog, backdrop: backdrop} },
	}
	lanes, size := code(p, s.fx)
	l := &scene.ShaderLayout{Size: size}
	for _, at := range lanes {
		l.Lanes = append(l.Lanes, int32(at))
	}
	s.fx.Shader = l
	return s, nil
}

// MustCompile compiles src and panics on error.
func MustCompile(src string) *Shader {
	s, err := Compile(src)
	if err != nil {
		panic(err)
	}
	return s
}

// Options configures uniforms, bound textures, corner radius, and layer effect parameters.
type Options struct {
	Uniforms        map[string]any
	Values          *Values
	Images          [4]*haruhikage.Bitmap
	Radius          float32
	MaxSampleOffset haruhikage.Point
	BackdropBlur    float32
	// ExactLayerSize requests exact pixel dimensions for offscreen layer textures
	// without rounding up to block multiples (for Effects).
	ExactLayerSize bool
}

// Draw fills rectangle r with the shader.
func (s *Shader) Draw(p *haruhikage.Painter, r haruhikage.Rect, o Options) {
	s.must(fragment)
	p.ShaderEffect(s.fx, r, o.Radius, s.input(p, r, r, o, haruhikage.Point{}))
}

const (
	MaxInstanceStride = shader.MaxInstanceData
	MaxInstances      = 1 << 16
)

// Instances specifies quads and per-instance float payloads for DrawInstances.
type Instances struct {
	Rects  []haruhikage.Rect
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
	p.ShaderInstances(s.fx, in.Rects, in.Data, in.Stride, o.Radius, s.input(p, haruhikage.Rect{}, haruhikage.Rect{}, o, haruhikage.Point{}))
}

// Fill fills the text, paths, and icons painted by fn with the shader over box.
func (s *Shader) Fill(p *haruhikage.Painter, box haruhikage.Rect, o Options, fn func()) {
	s.must(fragment)
	if s.backdrop {
		panic("shader: a shader reading its backdrop fills rectangles (Draw), not shapes (Fill)")
	}
	p.ShaderFill(s.fx, box, s.input(p, box, box, o, haruhikage.Point{}), fn)
}

// FillPath fills path with the shader across path.Bounds().
func (s *Shader) FillPath(p *haruhikage.Painter, path *haruhikage.Path, o Options) {
	s.Fill(p, path.Bounds(), o, func() { p.FillPath(path, haruhikage.White) })
}

// StrokePath strokes path with the shader across its expanded bounds.
func (s *Shader) StrokePath(p *haruhikage.Painter, path *haruhikage.Path, width float32, o Options) {
	b := path.Bounds()
	h := width / 2
	s.Fill(p, haruhikage.Rect{X: b.X - h, Y: b.Y - h, W: b.W + width, H: b.H + width}, o, func() {
		p.StrokePath(path, width, haruhikage.White)
	})
}

// Text draws a line of text at (x, y) filled with the shader.
func (s *Shader) Text(p *haruhikage.Painter, x, y float32, text string, size float32, o Options) {
	l := p.ShapeText(text, haruhikage.TextStyle{Size: size}, 0)
	s.Fill(p, haruhikage.Rect{X: x, Y: y, W: l.Width(), H: l.Height()}, o, func() {
		p.Text(l, x, y, haruhikage.White)
	})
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

func (fx Effect) EffectMargin() haruhikage.Point { return fx.o.MaxSampleOffset }
func (fx Effect) ExactLayerSize() bool           { return fx.o.ExactLayerSize }

func (fx Effect) PaintEffect(p *haruhikage.Painter, box haruhikage.Rect, content *haruhikage.Bitmap, inset haruhikage.Point) {
	if fx.s == nil || content == nil {
		return
	}
	o := fx.o
	o.Images[shader.LayerImage] = content
	s := p.Scale()
	w, h := content.Size()
	area := haruhikage.Rect{X: box.X - inset.X/s, Y: box.Y - inset.Y/s, W: float32(w) / s, H: float32(h) / s}
	p.ShaderEffect(fx.s.fx, area, 0, fx.s.input(p, box, area, o, inset))
}

func (s *Shader) must(k kind) {
	if s.kind != k {
		panic(fmt.Sprintf("shader: a shader of %s draws through Effect, not Draw or Fill", entries[s.kind].name))
	}
}

type wideColor struct {
	u uniform
	c [4]float32
}

func (s *Shader) input(p *haruhikage.Painter, r, area haruhikage.Rect, o Options, inset haruhikage.Point) haruhikage.ShaderInput {
	words := p.EffectWords(s.words)
	if v := o.Values; v != nil {
		if v.s != s {
			panic("shader: Options.Values of another shader")
		}
		copy(words[bridgeWords:], v.words[bridgeWords:])
	}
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
		i := shader.BackdropImage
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
		if !ok || name[0] == '_' {
			continue
		}
		if c, ok := v.(haruhikage.Color); ok && (u.t.Main == shaderir.Vec3 || u.t.Main == shaderir.Vec4) {
			mapColors = append(mapColors, colorValue{u, c})
			continue
		}
		kind := u.t.Scalar()
		if u.t.Main == shaderir.Array {
			kind = u.t.Sub[0].Scalar()
		}
		set(words[u.word:u.word+u.n], kind, name, v)
	}
	in := haruhikage.ShaderInput{Uniforms: words, Images: o.Images, Blur: blur}
	var buf [8]wideColor
	wide := buf[:0]
	var vals []colorValue
	if o.Values != nil {
		vals = o.Values.colors
	}
	for _, list := range [2][]colorValue{vals, mapColors} {
		for _, cv := range list {
			srgb, w := p.EffectColor(cv.c)
			writeColor(words[cv.u.word:cv.u.word+cv.u.n], srgb)
			if w != srgb {
				wide = append(wide, wideColor{cv.u, w})
			}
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

func set(lanes []uint32, kind shaderir.BasicType, name string, v any) {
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

func lane(kind shaderir.BasicType, x reflect.Value) uint32 {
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
	case shaderir.Float:
		return math.Float32bits(float32(f))
	case shaderir.Bool:
		if f != 0 {
			return 1
		}
		return 0
	}
	return uint32(i)
}

type pixels struct {
	prog     *interp.Program
	in       interp.Inputs
	rect     scene.Rect
	scale    float32
	words    []uint32
	backdrop bool
	bd       sync.Once
}

func (x *pixels) Begin(op *scene.EffectOp, rect scene.Rect, radii [4]float32) {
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
		copy(inst[:shader.MaxInstanceData], op.InstanceData(0))
		_, size := op.InstanceRect(0)
		for k, v := range [4]float32{float32(op.Instance), size[0], size[1], 1} {
			inst[shader.MaxInstanceData+k] = math.Float32bits(v)
		}
		x.in.Uniforms = x.words
	}
}

func (x *pixels) Color(px, py float32, b *scene.BackdropImage) [4]float32 {
	if x.backdrop && b != nil {
		x.bd.Do(func() { x.in.Images[shader.BackdropImage] = backdropTexels{b} })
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
