// Package encode implements platform-native hardware and FFmpeg video encoding
// sinks (Direct3D 11 -> NVENC, Media Foundation, AVFoundation/VideoToolbox +
// Metal IOSurface, Vulkan DMA-BUF -> VA-API, GStreamer, and async FFmpeg).
package encode

import (
	"context"
	"strconv"
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// SampleRate is the audio PCM sample rate (Hz) expected in Spec.Sound (stereo S16LE).
const SampleRate = 48000

// Codec selects the video compression codec.
type Codec uint8

const (
	// DefaultCodec selects H264 for MP4/MOV or VP9 for WebM.
	DefaultCodec Codec = iota
	H264
	HEVC
	ProRes
	ProRes4444
	VP9
)

func (c Codec) String() string {
	switch c {
	case H264:
		return "H.264"
	case HEVC:
		return "HEVC"
	case ProRes:
		return "ProRes 422 HQ"
	case ProRes4444:
		return "ProRes 4444"
	case VP9:
		return "VP9"
	}
	return "Codec(" + strconv.Itoa(int(c)) + ")"
}

// Alpha reports whether c supports an alpha channel.
func (c Codec) Alpha() bool { return c == ProRes4444 || c == VP9 }

// Container selects the output media container format.
type Container uint8

const (
	MP4 Container = iota
	MOV
	WebM
)

// Spec describes an output video encoding job.
type Spec struct {
	Path            string
	Container       Container
	Codec           Codec
	W, H            int
	Num, Den        int64
	Bitrate         int
	AudioBitrate    int
	Alpha           bool
	NV12            bool
	Sound           []int16
	FFmpeg          string
	FFmpegPreArgs   []string
	FFmpegVideoArgs []string
	NoFaststart     bool
	Ctx             context.Context
	ExplicitBitrate bool
}

// Sink consumes rendered BGRA (or NV12) frames and writes an output stream.
type Sink interface {
	Frame(i int, pix []byte) error
	Close() error
	Abort()
}

// Holder is a Sink that can extend the previous frame's duration without
// re-encoding when consecutive frames are identical.
type Holder interface {
	Sink
	Hold(i int) error
}

// SceneSink is a zero-copy GPU Sink that draws scenes directly into encoder
// surfaces (NVENC VRAM textures, VA-API DMA-BUFs, or Metal IOSurfaces).
type SceneSink interface {
	Sink
	Scene(i int, s *scene.Scene) error
	Flush() error
}

// AccumSceneSink is a SceneSink that also performs GPU motion-blur
// accumulation directly before encoding (e.g. D3D11 -> NVENC).
type AccumSceneSink interface {
	SceneSink
	AccumSample(s *scene.Scene, first, same bool) error
	FinishAccum(i, n int) error
}

// DirectCopySink is a Sink that allows a drawer to copy pixels directly into
// the sink's own staging buffer, avoiding an intermediate copy.
type DirectCopySink interface {
	DirectCopyOK() bool
	FrameFrom(i, n int, fill func(dst []byte) error) error
}

func cptr(a uintptr) unsafe.Pointer { return *(*unsafe.Pointer)(unsafe.Pointer(&a)) }
