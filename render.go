// Package haruhikage is a standalone, zero-GUI 2D+3D offscreen rendering and
// video export engine for Windows (Direct3D 11 + NVENC / Media Foundation),
// macOS (Metal + AVFoundation / VideoToolbox), and Linux (Vulkan + VA-API /
// GStreamer), with a matching CPU software fallback and FFmpeg output.
//
// Compositions are pure functions of time (Draw func(p *Painter, f Frame)):
// no desktop window or retained UI widget tree is created, seeking is O(1),
// and multi-worker parallel rendering executes with zero wasted preroll.
package haruhikage

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"math"
	"runtime"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/encode"
	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

const defaultFPS = 30

// Composition describes a video or image sequence: its resolution, frame rate,
// frame count, optional audio tracks, and stateless frame drawing function.
type Composition struct {
	// Width and Height are the output dimensions in pixels.
	Width, Height int
	// FPS is the frame rate (30 when zero). NTSC rates such as 29.97 map to 30000/1001.
	FPS float64
	// Frames is the total length of the composition in frames.
	Frames int
	// Scale is pixels per DIP (1 when zero).
	Scale float32
	// Draw paints frame f using p. It must be deterministic for any frame f
	// (including sub-frame motion blur samples) and safe to invoke concurrently
	// across workers when Options.Workers > 1.
	Draw func(p *Painter, f Frame)

	// Background fills frames behind Draw (black when unset). Transparent leaves
	// unpainted pixels transparent (for PNG, ProRes4444, VP9 with alpha).
	Background  Color
	Transparent bool
	// Dark sets the preferred color scheme for adaptive SVGs.
	Dark bool
	// Locale sets the BCP-47 language tag for text shaping (system default when "").
	Locale string

	// MotionBlur enables temporal shutter motion blur when Samples > 1.
	MotionBlur MotionBlur

	// Audio holds declarative soundtrack clips mixed into Video outputs.
	Audio []AudioClip
	// AudioTrack is an optional imperative per-frame callback invoking f.Audio(...).
	AudioTrack func(f Frame)
	// AudioPCM is an optional pre-mixed 48 kHz interleaved stereo int16 PCM
	// provider for frames [from, to). When non-nil, Video uses it directly
	// without re-mixing Audio / AudioTrack.
	AudioPCM func(ctx context.Context, from, to int) ([]int16, error)
}

// MotionBlur averages Samples sub-frame renders across Shutter degrees
// (default 180°, up to 360°) prior to each frame.
type MotionBlur struct {
	Samples int
	Shutter float64
}

func (m MotionBlur) shutter() (int, float64) {
	if m.Samples <= 1 {
		return 1, 0
	}
	angle := m.Shutter
	if angle == 0 {
		angle = 180
	}
	return m.Samples, angle / 360
}

func (c *Composition) rate() (num, den int64) {
	fps := c.FPS
	if fps <= 0 {
		fps = defaultFPS
	}
	if fps == math.Trunc(fps) {
		return int64(fps), 1
	}
	if n := math.Round(fps * 1001); math.Abs(n/1001-fps) < 1e-3 && math.Mod(n, 1000) == 0 {
		return int64(n), 1001
	}
	return int64(math.Round(fps * 1000)), 1000
}

func (c *Composition) validate() error {
	switch {
	case c.Width <= 0 || c.Height <= 0:
		return errors.New("haruhikage: a composition needs a Width and a Height")
	case c.Width > 16384 || c.Height > 16384:
		return errors.New("haruhikage: a composition is at most 16384 pixels wide and high")
	case c.Frames <= 0:
		return errors.New("haruhikage: a composition needs Frames")
	case c.FPS != 0 && !(c.FPS >= 0.01 && c.FPS <= 1000):
		return errors.New("haruhikage: FPS must be between 0.01 and 1000")
	case c.Scale < 0:
		return errors.New("haruhikage: Scale must not be negative")
	case c.Draw == nil:
		return errors.New("haruhikage: a composition needs a Draw function")
	case c.MotionBlur.Samples < 0 || c.MotionBlur.Samples > 64:
		return errors.New("haruhikage: MotionBlur takes 0 to 64 Samples")
	case c.MotionBlur.Shutter < 0 || c.MotionBlur.Shutter > 360 || math.IsNaN(c.MotionBlur.Shutter):
		return errors.New("haruhikage: MotionBlur's Shutter is 0 to 360 degrees")
	}
	return nil
}

// Renderer selects the rendering backend.
type Renderer uint8

const (
	// Auto uses hardware GPU when available, otherwise falls back to CPU.
	Auto Renderer = iota
	// GPU requires a GPU renderer and fails if none starts.
	GPU
	// CPU uses the software rasterizer.
	CPU
)

// Options configures Video, Images, Frames, and Still.
type Options struct {
	// From and To select the half-open frame range [From, To) (all frames when To == 0).
	From, To int
	// Renderer chooses GPU, CPU, or Auto.
	Renderer Renderer
	// Workers sets parallel rendering workers (0 = auto).
	Workers int
	// Progress is invoked after each output frame completes.
	Progress func(Progress)

	Codec        Codec
	Bitrate      int
	AudioBitrate int
	Encoder         Encoder
	FFmpeg          string
	FFmpegPreArgs   []string
	FFmpegVideoArgs []string
	NoFaststart     bool
	Quality         int
	// ConstantFrameRate disables duplicate-frame hold elision in Video.
	ConstantFrameRate bool
}

// Progress reports rendering status.
type Progress struct {
	Frame, Done, Frames int
	Elapsed             time.Duration
	Renderer            string
}

// Still renders a single frame of comp and returns its premultiplied RGBA pixels.
func Still(comp Composition, frame int, o Options) (*image.RGBA, error) {
	var img *image.RGBA
	o.From, o.To = frame, frame+1
	err := Frames(context.Background(), comp, o, func(_ int, m *image.RGBA) error {
		img = m
		return nil
	})
	return img, err
}

// Frames renders comp's frames in order and passes each premultiplied RGBA
// image to fn. Returning a non-nil error stops rendering.
func Frames(ctx context.Context, comp Composition, o Options, fn func(frame int, img *image.RGBA) error) error {
	return run(ctx, comp, o, func(*session, drawer) (encode.Sink, error) {
		return &funcSink{w: comp.Width, h: comp.Height, fn: fn}, nil
	})
}

type funcSink struct {
	w, h int
	fn   func(int, *image.RGBA) error
}

func (f *funcSink) Frame(i int, pix []byte) error {
	img := image.NewRGBA(image.Rect(0, 0, f.w, f.h))
	bgraToRGBA(img.Pix, pix)
	return f.fn(i, img)
}
func (f *funcSink) Close() error { return nil }
func (f *funcSink) Abort()       {}

// bgraToRGBA converts BGRA bytes to RGBA using 64-bit SWAR (2 pixels/iter),
// parallelized across stripes for large frames via motionblur's parts helper.
func bgraToRGBA(dst, src []byte) {
	n := min(len(src), len(dst)) &^ 3
	if n >= 4<<20 {
		parts(n, func(from, to int) { bgraToRGBARange(dst[from:to], src[from:to]) })
		return
	}
	bgraToRGBARange(dst[:n], src[:n])
}

func bgraToRGBARange(dst, src []byte) {
	n := len(src)
	i := 0
	for ; i+8 <= n; i += 8 {
		v := binary.LittleEndian.Uint64(src[i:])
		swapped := (v & 0xFF00FF00FF00FF00) |
			((v & 0x00FF000000FF0000) >> 16) |
			((v & 0x000000FF000000FF) << 16)
		binary.LittleEndian.PutUint64(dst[i:], swapped)
	}
	for ; i+4 <= n; i += 4 {
		dst[i], dst[i+1], dst[i+2], dst[i+3] = src[i+2], src[i+1], src[i], src[i+3]
	}
}

func (o Options) holder(out encode.Sink) encode.Holder {
	h, ok := out.(encode.Holder)
	if !ok || o.ConstantFrameRate {
		return nil
	}
	return h
}

type accumDrawer interface {
	accumSample(s *scene.Scene, first, same bool) error
	resolveAccum(n int) error
}

type gpuFramesProvider interface {
	gpuFrames() any
}

const (
	offscreenSweepEvery = 1
	offscreenSweepKeep  = 2
)

type drawer interface {
	submit(s *scene.Scene) error
	pixels() ([]byte, error)
	name() string
	release()
}

type pipelinedDrawer interface {
	pixelsPrev() ([]byte, error)
}

type directCopyDrawer interface {
	pixelsInto(dst []byte) error
}

type directCopyPipelinedDrawer interface {
	pixelsPrevInto(dst []byte) error
}

type nv12Drawer interface {
	enableNV12() bool
}

func newDrawer(r Renderer, w, h int) (drawer, error) {
	if r != CPU {
		d, err := newGPUDrawer(w, h, r == GPU)
		if err == nil && d != nil {
			return d, nil
		}
		if r == GPU {
			if err == nil {
				err = errors.New("haruhikage: no GPU renderer on this system")
			}
			return nil, err
		}
	}
	return &cpuDrawer{}, nil
}

type session struct {
	comp     Composition
	num, den int64
	fps      float64
	rt       *paintRuntime
	sc       scene.Scene
	acc      accumulator

	track                       bool
	diff                        scene.Differ
	cur                         int
	firstStill, moved, wasMoved bool
	current                     bool
}

func newSession(comp Composition, accelerated bool) *session {
	s := &session{
		comp: comp,
		cur:  -1,
		rt:   newPaintRuntime(comp.Locale, comp.Dark, accelerated),
	}
	s.diff.Wide = true
	s.num, s.den = comp.rate()
	s.fps = float64(s.num) / float64(s.den)
	return s
}

func (s *session) close() {
	if s.rt != nil {
		s.rt.close()
		s.rt = nil
	}
}

func (s *session) at(i int) time.Duration {
	return time.Duration(math.Round(float64(i) * float64(s.den) * float64(time.Second) / float64(s.num)))
}

func (s *session) build(i int) *scene.Scene { return s.buildAt(i, 0) }

func (s *session) buildAt(i int, sub float64) *scene.Scene {
	f := Frame{Count: s.comp.Frames, FPS: s.fps, index: i, sub: sub}
	s.rt.buildScene(&s.sc, s.comp.Width, s.comp.Height, s.comp.Scale, s.comp.Background, s.comp.Transparent, func(p *Painter) {
		s.comp.Draw(p, f)
	})
	if s.track {
		s.follow(i, &s.sc)
	}
	return &s.sc
}

func (s *session) follow(i int, sc *scene.Scene) {
	still := false
	if damage, known := s.diff.Diff(sc); known {
		still = true
		frame := image.Rect(0, 0, sc.Width, sc.Height)
		for _, r := range damage {
			if r.Overlaps(frame) {
				still = false
				break
			}
		}
	}
	s.diff.Remember(sc)
	if i != s.cur {
		s.cur, s.firstStill, s.wasMoved, s.moved = i, still, s.moved, false
	} else if !still {
		s.moved = true
	}
	s.current = s.current && still
}

func (s *session) held(i int) bool {
	return s.track && s.cur == i && s.firstStill && !s.moved && !s.wasMoved
}

func (s *session) drawn(d drawer, sc *scene.Scene) error {
	if s.current {
		return nil
	}
	if err := d.submit(sc); err != nil {
		return err
	}
	s.current = s.track
	return nil
}

func (s *session) accumSamples(i, n int, shutter float64, add func(sc *scene.Scene, first, same bool) error) error {
	for k := n - 1; k >= 0; k-- {
		sc := s.buildAt(i, -shutter*float64(k)/float64(n))
		same := s.current
		if err := add(sc, k == n-1, same); err != nil {
			return err
		}
		s.current = s.track
	}
	return nil
}

func (s *session) blurred(i int, d drawer) ([]byte, error) {
	n, shutter := s.comp.MotionBlur.shutter()
	var ad accumDrawer
	if k, ok := d.(*kept); ok {
		ad, _ = k.drawer.(accumDrawer)
	} else {
		ad, _ = d.(accumDrawer)
	}
	if ad != nil {
		if err := s.accumSamples(i, n, shutter, ad.accumSample); err != nil {
			return nil, err
		}
		if err := ad.resolveAccum(n); err != nil {
			return nil, err
		}
		if k, ok := d.(*kept); ok {
			k.read = false
		}
		return d.pixels()
	}
	var pix []byte
	for k := n - 1; k >= 0; k-- {
		if err := s.drawn(d, s.buildAt(i, -shutter*float64(k)/float64(n))); err != nil {
			return nil, err
		}
		var err error
		if pix, err = d.pixels(); err != nil {
			return nil, err
		}
		s.acc.add(pix, k == n-1)
	}
	if s.held(i) {
		return pix, nil
	}
	return s.acc.mean(n), nil
}

type kept struct {
	drawer
	pix  []byte
	read bool
}

func (k *kept) submit(s *scene.Scene) error {
	k.read = false
	return k.drawer.submit(s)
}

func (k *kept) pixels() ([]byte, error) {
	if k.read {
		return k.pix, nil
	}
	pix, err := k.drawer.pixels()
	if err == nil {
		k.pix, k.read = pix, true
	}
	return pix, err
}

func isAcceleratedDrawer(d drawer) bool {
	_, isCPU := d.(*cpuDrawer)
	return !isCPU
}

func run(ctx context.Context, comp Composition, o Options, open func(*session, drawer) (encode.Sink, error)) (err error) {
	if err := comp.validate(); err != nil {
		return err
	}
	from, to, err := comp.span(o)
	if err != nil {
		return err
	}
	if n := o.workers(comp, to-from); n > 1 {
		return runWorkers(ctx, comp, o, from, to, n, open)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	raw, err := newDrawer(o.Renderer, comp.Width, comp.Height)
	if err != nil {
		return err
	}
	defer raw.release()

	s := newSession(comp, isAcceleratedDrawer(raw))
	s.track = true
	defer s.close()

	d := &kept{drawer: raw}
	out, err := open(s, raw)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			out.Abort()
		}
	}()
	hold := o.holder(out)
	scenes, _ := out.(encode.SceneSink)
	accumScenes, _ := out.(encode.AccumSceneSink)
	accumDraw, _ := raw.(accumDrawer)
	samples, shutter := comp.MotionBlur.shutter()
	if samples > 1 && accumScenes == nil {
		scenes = nil
	}
	start := time.Now()
	report := func(i int) {
		if o.Progress != nil {
			o.Progress(Progress{Frame: i, Done: i - from + 1, Frames: to - from, Elapsed: time.Since(start), Renderer: d.name()})
		}
	}
	prev := -1
	pipe, _ := raw.(pipelinedDrawer)
	directDraw, _ := raw.(directCopyDrawer)
	directPipe, _ := raw.(directCopyPipelinedDrawer)
	directOut, _ := out.(encode.DirectCopySink)
	if directOut != nil && !directOut.DirectCopyOK() {
		directOut = nil
	}
	frameBytes := comp.Width * comp.Height * 4
	flushPrev := func(submitted bool) error {
		if prev < 0 {
			return nil
		}
		if submitted && directOut != nil && directPipe != nil {
			if err := directOut.FrameFrom(prev, frameBytes, directPipe.pixelsPrevInto); err != nil {
				return err
			}
		} else {
			var pix []byte
			if submitted {
				pix, err = pipe.pixelsPrev()
			} else {
				pix, err = d.pixels()
			}
			if err != nil {
				return err
			}
			if err := out.Frame(prev, pix); err != nil {
				return err
			}
		}
		report(prev)
		prev = -1
		return nil
	}

	for i := from; i < to; i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if samples > 1 {
			if accumScenes != nil {
				if err := s.accumSamples(i, samples, shutter, accumScenes.AccumSample); err != nil {
					return err
				}
				if hold != nil && i > from && s.held(i) {
					if err := hold.Hold(i); err != nil {
						return err
					}
					if prev >= 0 {
						report(prev)
						prev = -1
					}
					report(i)
					continue
				}
				if err := accumScenes.FinishAccum(i, samples); err != nil {
					return err
				}
				if prev >= 0 {
					report(prev)
				}
				prev = i
				continue
			}
			if accumDraw != nil {
				if err := s.accumSamples(i, samples, shutter, accumDraw.accumSample); err != nil {
					return err
				}
				held := hold != nil && i > from && s.held(i)
				submitted := false
				if pipe != nil && !held {
					if err := accumDraw.resolveAccum(samples); err != nil {
						return err
					}
					d.read = false
					submitted = true
				}
				if err := flushPrev(submitted); err != nil {
					return err
				}
				if held {
					if err := hold.Hold(i); err != nil {
						return err
					}
					report(i)
					continue
				}
				if !submitted {
					if err := accumDraw.resolveAccum(samples); err != nil {
						return err
					}
					d.read = false
				}
				prev = i
				continue
			}
			pix, err := s.blurred(i, d)
			if err != nil {
				return err
			}
			if hold != nil && i > from && s.held(i) {
				err = hold.Hold(i)
			} else {
				err = out.Frame(i, pix)
			}
			if err != nil {
				return err
			}
			report(i)
			continue
		}
		sc := s.build(i)
		held := hold != nil && i > from && s.held(i)
		if scenes != nil {
			if held {
				if err := hold.Hold(i); err != nil {
					return err
				}
				if prev >= 0 {
					report(prev)
					prev = -1
				}
				report(i)
				continue
			}
			if err := scenes.Scene(i, sc); err != nil {
				return err
			}
			if prev >= 0 {
				report(prev)
			}
			prev = i
			continue
		}
		submitted := false
		if pipe != nil && !held && !s.current {
			if err := s.drawn(d, sc); err != nil {
				return err
			}
			submitted = true
		}
		if err := flushPrev(submitted); err != nil {
			return err
		}
		if held {
			if err := hold.Hold(i); err != nil {
				return err
			}
			report(i)
			continue
		}
		if !submitted {
			if err := s.drawn(d, sc); err != nil {
				return err
			}
		}
		prev = i
	}
	switch {
	case scenes != nil:
		err = scenes.Flush()
	case prev >= 0:
		if !d.read && directOut != nil && directDraw != nil {
			err = directOut.FrameFrom(prev, frameBytes, directDraw.pixelsInto)
		} else {
			err = writePixels(d, out, prev)
		}
	case samples > 1:
		return out.Close()
	}
	if err != nil {
		return err
	}
	if prev >= 0 {
		report(prev)
	}
	return out.Close()
}

func (c *Composition) span(o Options) (from, to int, err error) {
	from, to = o.From, o.To
	if to == 0 {
		to = c.Frames
	}
	if from < 0 || to > c.Frames || from >= to {
		return 0, 0, fmt.Errorf("haruhikage: frames %d to %d are not in the composition's %d", from, to, c.Frames)
	}
	return from, to, nil
}

func writePixels(d drawer, out encode.Sink, i int) error {
	pix, err := d.pixels()
	if err != nil {
		return err
	}
	return out.Frame(i, pix)
}
