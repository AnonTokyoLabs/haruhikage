package scene

import (
	"image"
	"math"
	"testing"
)

func TestAffineInvertibleMatchesInverse(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	cases := []Affine{
		{},
		Translation(10, -20),
		Matrix(2, 0, 0, 3, 0, 0),
		Matrix(0, 0, 0, 1, 0, 0),
		Matrix(1e-20, 0, 0, 1e-20, 0, 0),
		Matrix(1e20, 0, 0, 1e20, 0, 0),
		Matrix(1e30, 0, 0, 1e30, 0, 0),
		Matrix(0.8, 0.6, -0.6, 0.8, 123, 456),
		Matrix(1, 2, 2, 4, 0, 0), // singular
		Matrix(nan, 0, 0, 1, 0, 0),
		Matrix(1, 0, 0, 1, inf, 0),
		{Set: true, A: 1, D: 1, G: 0.001, H: 0.002},
		{Set: true, A: 0, D: 0, G: 0.001, H: 0.002},
	}
	for i, m := range cases {
		_, want := m.Inverse()
		if got := m.Invertible(); got != want {
			t.Errorf("case %d (%+v): Invertible()=%v, want %v", i, m, got, want)
		}
	}
}

func TestSameTracker(t *testing.T) {
	mask := NewAtlas(1, 64, 64)
	img := NewImage(image.NewRGBA(image.Rect(0, 0, 4, 4)))
	fx := &Effect{Name: "test"}
	build := func(s *Scene, x float32, u uint32) {
		s.Reset(100, 100, Color{A: 255})
		s.MaskAtlas = mask
		s.Ops = append(s.Ops, Op{Kind: OpFill, Rect: Rect{X: x, Y: 0, W: 20, H: 20}, Color: Color{R: 255, A: 255}})
		var io Op
		io.Kind = OpImage
		s.SetOpImage(&io, img)
		s.Ops = append(s.Ops, io)
		s.Words = append(s.Words, u)
		s.Effects = append(s.Effects, EffectOp{Effect: fx, Uniforms: s.Words[:1], Images: [4]*Image{img}})
		s.Ops = append(s.Ops, Op{Kind: OpEffect, Start: 0})
	}

	var buf [2]Scene
	var tr SameTracker
	build(&buf[0], 10, 1)
	if tr.Same(&buf[1], &buf[0]) {
		t.Fatal("first frame reported Same")
	}
	tr.Record(&buf[0])

	// Identical frame reports Same.
	build(&buf[1], 10, 1)
	if !tr.Same(&buf[0], &buf[1]) {
		t.Fatal("identical frame reported not Same")
	}
	tr.Record(&buf[1])

	// Moving an op reports not Same.
	build(&buf[0], 11, 1)
	if tr.Same(&buf[1], &buf[0]) {
		t.Fatal("moved op reported Same")
	}
	tr.Record(&buf[0])

	// Uniform change reports not Same.
	build(&buf[1], 11, 2)
	if tr.Same(&buf[0], &buf[1]) {
		t.Fatal("uniform change reported Same")
	}
	tr.Record(&buf[1])

	// In-place image version change reports not Same.
	img.Changed()
	build(&buf[0], 11, 2)
	if tr.Same(&buf[1], &buf[0]) {
		t.Fatal("image version bump reported Same")
	}
	tr.Record(&buf[0])

	// Atlas mutation reports not Same.
	mask.Put(0, 0, 1, 1, []byte{255}, 1)
	build(&buf[1], 11, 2)
	if tr.Same(&buf[0], &buf[1]) {
		t.Fatal("atlas version bump reported Same")
	}
	tr.Record(&buf[1])

	// Following frame with unchanged atlas/image is Same again.
	build(&buf[0], 11, 2)
	if !tr.Same(&buf[1], &buf[0]) {
		t.Fatal("unchanged frame after atlas update reported not Same")
	}
}
