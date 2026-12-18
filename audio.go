package haruhikage

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"os"
	"sync"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/audio"
)

// sampleRate is the output audio sample rate of rendered videos: 48 kHz stereo.
const sampleRate = 48000

// Sound holds decoded PCM audio ready to mix into a video soundtrack.
// WAV decodes out of the box; blank-import haruhikage/audio/mp3, vorbis,
// flac, or aac to decode those formats.
type Sound struct {
	samples  []float32
	channels int
	rate     int
	frames   int
}

// OpenSound decodes the audio file at path.
func OpenSound(path string) (*Sound, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	d, _, err := audio.NewDecoder(f)
	if err != nil {
		return nil, err
	}
	if c, ok := d.(io.Closer); ok {
		defer c.Close()
	}
	return NewSound(d)
}

// DecodeSound decodes audio bytes from memory.
func DecodeSound(data []byte) (*Sound, error) {
	d, _, err := audio.NewDecoder(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if c, ok := d.(io.Closer); ok {
		defer c.Close()
	}
	return NewSound(d)
}

// NewSound decodes all samples from d into memory.
func NewSound(d audio.Decoder) (*Sound, error) {
	ch, rate := d.Channels(), d.SampleRate()
	if ch < 1 || rate <= 0 {
		return nil, errors.New("haruhikage: a sound of no channels or sample rate")
	}
	keep := min(ch, 2)
	var samples []float32
	if n := d.Len(); n > 0 && n < 1<<26 {
		samples = make([]float32, 0, n*int64(keep))
	}
	buf := make([]float32, 4096/ch*ch)
	for {
		n, err := d.Read(buf)
		n -= n % ch
		for i := 0; i < n; i += ch {
			samples = append(samples, buf[i:i+keep]...)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if n == 0 {
			return nil, io.ErrNoProgress
		}
	}
	return &Sound{samples: samples, channels: keep, rate: rate, frames: len(samples) / keep}, nil
}

// SoundOf creates a Sound from interleaved 1- or 2-channel float32 samples in [-1, 1].
func SoundOf(rate, channels int, samples []float32) *Sound {
	if channels != 1 && channels != 2 {
		panic("haruhikage: SoundOf takes 1 or 2 channels")
	}
	if rate <= 0 {
		panic("haruhikage: SoundOf takes a positive rate")
	}
	samples = samples[:len(samples)/channels*channels]
	return &Sound{samples: samples, channels: channels, rate: rate, frames: len(samples) / channels}
}

// Duration returns the length of the sound.
func (s *Sound) Duration() time.Duration {
	if s == nil || s.rate <= 0 {
		return 0
	}
	return time.Duration(float64(s.frames) * float64(time.Second) / float64(s.rate))
}

// AudioOptions configures how Frame.Audio plays a Sound.
type AudioOptions struct {
	// Volume scales the sound (1 when zero and VolumeFunc is nil).
	Volume float64
	// VolumeFunc overrides Volume per frame when non-nil.
	VolumeFunc func() float64
	// Start trims the sound to begin at this offset.
	Start time.Duration
	// Loop repeats the sound from Start whenever it reaches the end.
	Loop bool
}

// AudioClip declaratively schedules a Sound on Composition.Audio without
// needing to run Composition.Draw during audio mixing.
type AudioClip struct {
	Sound *Sound
	// From is the composition frame index where the clip starts (default 0).
	From int
	// Count is how many frames the clip lasts (0 = until end of composition).
	Count int
	// Start trims the sound to begin at this offset.
	Start time.Duration
	// Volume scales the clip (1 when zero and VolumeFunc is nil).
	Volume float64
	// VolumeFunc overrides Volume per frame given the clip's local Frame.
	VolumeFunc func(f Frame) float64
	// Loop repeats the sound from Start whenever it ends.
	Loop bool
}

// Audio registers s to play during the current frame when invoked inside
// Composition.AudioTrack (and is a safe no-op during graphics-only Draw passes).
func (f Frame) Audio(s *Sound, o ...AudioOptions) {
	if f.audioSink == nil || s == nil {
		return
	}
	i := f.Index()
	if i < 0 {
		return
	}
	var opt AudioOptions
	if len(o) > 0 {
		opt = o[0]
	}
	checkVolume(opt.Volume)
	vol := opt.Volume
	if opt.VolumeFunc != nil {
		vol = opt.VolumeFunc()
		checkVolume(vol)
	} else if vol == 0 {
		vol = 1
	}
	origin := f.audioSink.at - i
	f.audioSink.plays = append(f.audioSink.plays, play{
		sound:  s,
		zero:   float64(int64(origin)*f.audioSink.den)/float64(f.audioSink.num) - opt.Start.Seconds(),
		origin: origin,
		start:  opt.Start,
		volume: vol,
		loop:   opt.Loop,
	})
}

func checkVolume(v float64) {
	if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
		panic("haruhikage: Volume must be a finite number, 0 or more")
	}
}

type audioCollector struct {
	num, den int64
	at       int
	plays    []play
}

// soundtrack mixes Composition.Audio and Composition.AudioTrack into 48 kHz
// interleaved stereo int16 samples for frames [from, to), or returns nil if silent.
func soundtrack(ctx context.Context, comp Composition, from, to int) ([]int16, error) {
	if len(comp.Audio) == 0 && comp.AudioTrack == nil {
		return nil, nil
	}
	num, den := comp.rate()
	fps := float64(num) / float64(den)
	mix := newMixer(num, den)
	mix.start = from
	col := &audioCollector{num: num, den: den}

	var track []int16
	heard := false
	for i := from; i < to; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		col.at = i
		col.plays = col.plays[:0]

		for idx := range comp.Audio {
			clip := &comp.Audio[idx]
			if clip.Sound == nil {
				continue
			}
			local := i - clip.From
			if local < 0 {
				continue
			}
			if clip.Count > 0 && local >= clip.Count {
				continue
			}
			vol := clip.Volume
			if clip.VolumeFunc != nil {
				cnt := clip.Count
				if cnt <= 0 {
					cnt = comp.Frames - clip.From
				}
				vol = clip.VolumeFunc(FrameAt(local, cnt, fps))
				checkVolume(vol)
			} else if vol == 0 {
				vol = 1
			} else {
				checkVolume(vol)
			}
			col.plays = append(col.plays, play{
				sound:  clip.Sound,
				zero:   float64(int64(clip.From)*den)/float64(num) - clip.Start.Seconds(),
				origin: clip.From,
				start:  clip.Start,
				volume: vol,
				loop:   clip.Loop,
			})
		}

		if comp.AudioTrack != nil {
			f := Frame{Count: comp.Frames, FPS: fps, index: i, audioSink: col}
			comp.AudioTrack(f)
		}

		if !heard {
			if len(col.plays) == 0 {
				continue
			}
			heard = true
			total := 2 * int(mix.sampleAt(to)-mix.sampleAt(from))
			lead := 2 * int(mix.sampleAt(i)-mix.sampleAt(from))
			track = make([]int16, lead, total)
		}
		for _, x := range mix.frame(i, col.plays) {
			track = append(track, int16(math.Round(float64(x)*32767)))
		}
	}
	if !heard {
		return nil, nil
	}
	return track, nil
}

type play struct {
	sound  *Sound
	zero   float64
	origin int
	start  time.Duration
	volume float64
	loop   bool
}

type voice struct {
	sound  *Sound
	origin int
	start  time.Duration
}

type mixer struct {
	num, den      int64
	start         int
	volumes, next map[voice]float64
	out           []float32
}

func newMixer(num, den int64) *mixer {
	return &mixer{num: num, den: den, volumes: map[voice]float64{}, next: map[voice]float64{}}
}

func (m *mixer) sampleAt(i int) int64 { return int64(i) * sampleRate * m.den / m.num }

func (m *mixer) frame(i int, plays []play) []float32 {
	n := int(m.sampleAt(i+1) - m.sampleAt(i))
	if cap(m.out) < 2*n {
		m.out = make([]float32, 2*n)
	} else {
		m.out = m.out[:2*n]
		clear(m.out)
	}
	out := m.out
	clear(m.next)
	for _, p := range plays {
		v := voice{p.sound, p.origin, p.start}
		from, ok := m.volumes[v]
		if !ok {
			from = p.volume
		}
		if _, dup := m.next[v]; dup {
			continue
		}
		m.next[v] = p.volume
		at := float64(m.sampleAt(i))/sampleRate - p.zero
		p.sound.mix(out, at, n, from, p.volume, p.loop, p.start.Seconds())
	}
	m.volumes, m.next = m.next, m.volumes
	for j, x := range out {
		out[j] = max(-1, min(x, 1))
	}
	return out
}

func (s *Sound) mix(out []float32, at float64, n int, v0, v1 float64, loop bool, loopAt float64) {
	if s.frames == 0 {
		return
	}
	length := float64(s.frames) / float64(s.rate)
	step := float64(s.rate) / sampleRate
	pos := at * float64(s.rate)
	whole := s.rate == sampleRate && math.Abs(pos-math.Round(pos)) < 1e-6
	for k := range n {
		t := at + float64(k)/sampleRate
		if t >= length {
			if !loop || length <= loopAt {
				break
			}
			t = loopAt + math.Mod(t-loopAt, length-loopAt)
		}
		if t < 0 {
			continue
		}
		vol := float32(v0 + (v1-v0)*float64(k+1)/float64(n))
		var l, r float32
		if whole && !loop {
			i := int(math.Round(pos)) + k
			l, r = s.frame(i)
		} else {
			l, r = s.resample(t*float64(s.rate), step)
		}
		out[2*k] += l * vol
		out[2*k+1] += r * vol
	}
}

func (s *Sound) frame(i int) (l, r float32) {
	if i < 0 || i >= s.frames {
		return 0, 0
	}
	if s.channels == 1 {
		v := s.samples[i]
		return v, v
	}
	return s.samples[2*i], s.samples[2*i+1]
}

const (
	reach     = 16
	kaiserB   = 8.0
	kernelRes = 512
)

var (
	kernelOnce sync.Once
	kernel     []float32
)

func windowAt(d float64) float32 {
	kernelOnce.Do(func() {
		kernel = make([]float32, reach*kernelRes+2)
		for i := range kernel {
			x := float64(i) / kernelRes / reach
			if x > 1 {
				continue
			}
			kernel[i] = float32(bessel0(kaiserB*math.Sqrt(1-x*x)) / bessel0(kaiserB))
		}
	})
	d = math.Abs(d) * kernelRes
	i := int(d)
	if i+1 >= len(kernel) {
		return 0
	}
	f := float32(d - float64(i))
	return kernel[i]*(1-f) + kernel[i+1]*f
}

func bessel0(x float64) float64 {
	sum, term := 1.0, 1.0
	for k := 1; k < 50; k++ {
		term *= (x / (2 * float64(k))) * (x / (2 * float64(k)))
		sum += term
		if term < 1e-12*sum {
			break
		}
	}
	return sum
}

func (s *Sound) resample(p, step float64) (l, r float32) {
	scale := max(step, 1)
	cutoff := 0.95 / scale
	width := reach * scale
	c := int(math.Floor(p))
	var sl, sr float64
	for i := c - int(width) + 1; i <= c+int(width); i++ {
		d := p - float64(i)
		w := float64(windowAt(d/width*reach)) * sincf(d*cutoff) * cutoff
		if w == 0 {
			continue
		}
		a, b := s.frame(i)
		sl += float64(a) * w
		sr += float64(b) * w
	}
	return float32(sl), float32(sr)
}

func sincf(x float64) float64 {
	if x == 0 {
		return 1
	}
	x *= math.Pi
	return math.Sin(x) / x
}
