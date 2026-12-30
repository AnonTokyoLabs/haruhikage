//go:build windows

package d3d11

import (
	"bytes"
	"fmt"
	"runtime"
	"syscall"
	"testing"
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
	"github.com/AnonTokyoLabs/haruhikage/internal/gpu/gputest"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// changingScenes calls frame with the steps of random scenes changing a
// little at a time, over an opaque color and a translucent one, each with
// a renderer drawing in part and one drawing whole, both new: each scene
// has an atlas of its own.
func changingScenes(t *testing.T, seeds uint64, frame func(r, whole *Renderer, s *scene.Scene, step int, what string)) {
	for seed := range seeds {
		m := gputest.NewChanging(seed)
		if seed%3 == 2 {
			m.Clear = scene.Color{R: 20, G: 40, B: 200, A: 77}
		}
		s := m.Scene()
		r, err := New(hiddenWindow(t, s.Width, s.Height))
		if err != nil {
			t.Skip("no Direct3D 11:", err)
		}
		if r.ctx1 == 0 {
			r.Release()
			t.Skip("no Direct3D 11.1")
		}
		whole, err := New(hiddenWindow(t, s.Width, s.Height))
		if err != nil {
			t.Fatal(err)
		}
		whole.ctx1 = 0 // never in part
		// No subtests: the windows take their messages on this thread.
		for step := range 30 {
			what := fmt.Sprintf("seed %d", seed)
			if step > 0 {
				what += ", " + m.Change(s)
			}
			frame(r, whole, s, step, what)
		}
		r.Release()
		whole.Release()
	}
}

// TestPartialFramesMatchWhole draws random scenes changing a little at a
// time into a back buffer that keeps what was drawn, as DXGI completes
// one presented in part with the last frame, each frame only where it
// changed, and requires the bytes of each frame drawn whole.
func TestPartialFramesMatchWhole(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	seeds := uint64(20)
	if testing.Short() {
		seeds = 5
	}
	frames, partial := 0, 0
	changingScenes(t, seeds, func(r, whole *Renderer, s *scene.Scene, step int, what string) {
		drawn, err := r.drawFrame(s)
		if err != nil {
			t.Fatal(err)
		}
		r.held = drawn || r.held // as presenting it does
		frames++
		part := "whole"
		switch r.redrew {
		case redrewPart:
			partial++
			part = r.part.String()
		case redrewNothing:
			part = "nothing"
		}
		got, _ := r.readBack(t)
		if err := whole.draw(s); err != nil {
			t.Fatal(err)
		}
		want, _ := whole.readBack(t)
		if !bytes.Equal(got, want) {
			t.Fatalf("step %d (%s), redrew %s: %d bytes differ from the frame drawn whole", step, what, part, differing(got, want))
		}
	})
	if partial < frames/3 {
		t.Errorf("%d frames of %d drawn in part", partial, frames)
	}
}

// TestPresentsInPart presents random scenes changing a little at a time,
// each drawn only where it changed, with that as the dirty rectangle, in a
// window that shows: DXGI copies the rest from the last frame into the
// buffer presented. Once the swap chain flipped again, that buffer, back,
// must hold the frame drawn whole.
func TestPresentsInPart(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	seeds := uint64(6)
	if testing.Short() {
		seeds = 2
	}
	// presented holds the frames presented, drawn whole.
	var presented [][]byte
	partial := 0
	changingScenes(t, seeds, func(r, whole *Renderer, s *scene.Scene, step int, what string) {
		if step == 0 {
			const swShowNoActivate = 4
			user32.NewProc("ShowWindow").Call(r.hwnd, swShowNoActivate)
			presented = presented[:0]
		}
		if err := r.Render(s); err != nil {
			t.Fatal(err)
		}
		switch r.redrew {
		case redrewNothing:
			return // nothing presented: the swap chain did not flip
		case redrewPart:
			partial++
		}
		if err := whole.draw(s); err != nil {
			t.Fatal(err)
		}
		want, _ := whole.readBack(t)
		presented = append(presented, want)
		// The back buffer now holds the frame presented before, as DXGI
		// completed it.
		if n := len(presented); n >= 2 {
			if got, _ := r.readBack(t); !bytes.Equal(got, presented[n-2]) {
				t.Fatalf("step %d (%s): the frame before, presented, differs in %d bytes from it drawn whole", step, what, differing(got, presented[n-2]))
			}
		}
	})
	if partial == 0 {
		t.Error("no frame was presented in part")
	}
}

func differing(a, b []byte) (n int) {
	for i := range a {
		if a[i] != b[i] {
			n++
		}
	}
	return n
}

// TestPresentCallAlwaysUsesPresent1 verifies that presentCall always invokes
// IDXGISwapChain1::Present1 (vtable slot 22), passing a non-nil empty
// DXGI_PRESENT_PARAMETERS for whole frames instead of alternating with
// IDXGISwapChain::Present (slot 8). Alternating Present and Present1 on the
// same IDXGISwapChain1 triggers mode-switching flicker in DXGI overlay hooks
// such as GamePP and RTSS (#4879).
func TestPresentCallAlwaysUsesPresent1(t *testing.T) {
	const scPresent = 8 // legacy IDXGISwapChain::Present, must not be called

	type p1Call struct {
		sync, flags uintptr
		paramsPtr   uintptr
		params      presentParameters
	}
	var legacyCalls int
	var p1Calls []p1Call

	var vtbl [scPresent1 + 1]uintptr
	vtbl[scPresent] = syscall.NewCallback(func(this, sync, flags uintptr) uintptr {
		legacyCalls++
		return 0
	})
	vtbl[scPresent1] = syscall.NewCallback(func(this, sync, flags, paramsPtr uintptr) uintptr {
		c := p1Call{sync: sync, flags: flags, paramsPtr: paramsPtr}
		if paramsPtr != 0 {
			c.params = *(*presentParameters)(ptr(paramsPtr))
		}
		p1Calls = append(p1Calls, c)
		return 0
	})
	vtblPtr := &vtbl[0]
	var pinner runtime.Pinner
	pinner.Pin(&vtbl[0])
	pinner.Pin(&vtblPtr)
	defer pinner.Unpin()
	fakeSC := uintptr(unsafe.Pointer(&vtblPtr))

	rect := gpu.Scissor{Left: 10, Top: 20, Right: 30, Bottom: 40}
	partial := presentParameters{DirtyRectsCount: 1, DirtyRects: &rect}

	if hr := presentCall(fakeSC, 1, 0, nil); hr != 0 {
		t.Fatalf("whole-frame presentCall returned %#x", hr)
	}
	if hr := presentCall(fakeSC, 0, presentTearing, nil); hr != 0 {
		t.Fatalf("tearing whole-frame presentCall returned %#x", hr)
	}
	if hr := presentCall(fakeSC, 1, 0, &partial); hr != 0 {
		t.Fatalf("partial-frame presentCall returned %#x", hr)
	}

	if legacyCalls != 0 {
		t.Fatalf("IDXGISwapChain::Present called %d times, want 0", legacyCalls)
	}
	if len(p1Calls) != 3 {
		t.Fatalf("IDXGISwapChain1::Present1 called %d times, want 3", len(p1Calls))
	}
	for i, want := range []struct {
		sync, flags uintptr
		params      presentParameters
	}{
		{1, 0, presentParameters{}},
		{0, presentTearing, presentParameters{}},
		{1, 0, partial},
	} {
		got := p1Calls[i]
		if got.paramsPtr == 0 {
			t.Fatalf("call %d: Present1 received nil pPresentParameters", i)
		}
		if got.sync != want.sync || got.flags != want.flags || got.params != want.params {
			t.Fatalf("call %d: got (sync=%d, flags=%#x, params=%+v), want (sync=%d, flags=%#x, params=%+v)",
				i, got.sync, got.flags, got.params, want.sync, want.flags, want.params)
		}
	}
}

// TestPartialDisabledAtRuntime checks that setting MYGO_PARTIAL=0 after
// package init (for example via os.Setenv in main before App.Run) disables
// partial redraws on new renderers without poisoning renderers created after
// it is unset.
func TestPartialDisabledAtRuntime(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	m := gputest.NewChanging(1)
	s := m.Scene()

	t.Setenv("MYGO_PARTIAL", "0")
	r, err := New(hiddenWindow(t, s.Width, s.Height))
	if err != nil {
		t.Skip("no Direct3D 11:", err)
	}
	if r.ctx1 != 0 {
		r.Release()
		t.Fatal("MYGO_PARTIAL=0 at runtime left r.ctx1 non-zero")
	}
	for step := range 5 {
		if step > 0 {
			m.Change(s)
		}
		drawn, err := r.drawFrame(s)
		if err != nil {
			r.Release()
			t.Fatal(err)
		}
		if !drawn || r.redrew != redrewWhole {
			r.Release()
			t.Fatalf("step %d: drawn=%v redrew=%v, want drawn=true redrewWhole", step, drawn, r.redrew)
		}
		r.held = true // simulate present
	}
	hasCtx1 := r.dev.ctx1 != 0
	r.Release()

	if !noPartial && hasCtx1 {
		t.Setenv("MYGO_PARTIAL", "")
		r2, err := New(hiddenWindow(t, s.Width, s.Height))
		if err != nil {
			t.Fatal(err)
		}
		defer r2.Release()
		if r2.ctx1 == 0 {
			t.Fatal("unsetting MYGO_PARTIAL left r2.ctx1 zero")
		}
	}
}
