package haruhikage

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/AnonTokyoLabs/haruhikage/internal/encode"
)

// Codec selects the video compression codec for Video.
type Codec = encode.Codec

const (
	// DefaultCodec selects H264 for MP4/MOV or VP9 for WebM.
	DefaultCodec = encode.DefaultCodec
	H264         = encode.H264
	HEVC         = encode.HEVC
	ProRes       = encode.ProRes
	ProRes4444   = encode.ProRes4444
	VP9          = encode.VP9
)

// Encoder selects the video encoding backend.
type Encoder uint8

const (
	// System uses hardware/system frameworks (NVENC / Media Foundation on Windows,
	// VideoToolbox/AVFoundation on macOS, VA-API/GStreamer on Linux).
	System Encoder = iota
	// FFmpeg pipes frames directly to ffmpeg (Options.FFmpeg).
	FFmpeg
)

// HardwareEncoderEngines returns the number of physical hardware video encoder
// engines detected on the active GPU (for example 2 on dual-NVENC GPUs, 1 on
// single-NVENC GPUs, or 0 when unavailable).
func HardwareEncoderEngines() int { return encode.HardwareEncoderEngines() }

// Video renders comp into an MP4 (.mp4, .m4v), QuickTime (.mov), or WebM (.webm)
// file at path, muxing any soundtrack from Composition.Audio / AudioTrack.
func Video(ctx context.Context, comp Composition, path string, o Options) error {
	if err := comp.validate(); err != nil {
		return err
	}
	spec := encode.Spec{
		W: comp.Width, H: comp.Height,
		Codec: o.Codec, Bitrate: o.Bitrate, AudioBitrate: o.AudioBitrate,
		FFmpeg: o.FFmpeg, FFmpegPreArgs: o.FFmpegPreArgs, FFmpegVideoArgs: o.FFmpegVideoArgs,
		NoFaststart: o.NoFaststart, Ctx: ctx, ExplicitBitrate: o.Bitrate > 0,
	}
	spec.Num, spec.Den = comp.rate()
	switch ext := strings.ToLower(filepath.Ext(path)); ext {
	case ".mp4", ".m4v":
		spec.Container = encode.MP4
	case ".mov":
		spec.Container = encode.MOV
	case ".webm":
		spec.Container = encode.WebM
	default:
		return fmt.Errorf("haruhikage: no video format for %q: name an .mp4, .mov or .webm", ext)
	}
	if spec.Codec == DefaultCodec {
		spec.Codec = H264
		if spec.Container == encode.WebM {
			spec.Codec = VP9
		}
	}
	switch {
	case spec.Container == encode.WebM && spec.Codec != VP9,
		spec.Container != encode.WebM && spec.Codec == VP9:
		return fmt.Errorf("haruhikage: %v goes into WebM alone", VP9)
	case spec.Container == encode.MP4 && (spec.Codec == ProRes || spec.Codec == ProRes4444):
		return fmt.Errorf("haruhikage: %v goes into QuickTime (.mov)", spec.Codec)
	case spec.Codec > VP9:
		return fmt.Errorf("haruhikage: unknown codec %v", spec.Codec)
	}
	if spec.Codec != ProRes && spec.Codec != ProRes4444 && (spec.W%2 != 0 || spec.H%2 != 0) {
		return fmt.Errorf("haruhikage: %v takes an even Width and Height, not %d×%d", spec.Codec, spec.W, spec.H)
	}
	spec.Alpha = comp.Transparent && spec.Codec.Alpha()
	if spec.Bitrate <= 0 {
		bpp := 0.2
		if spec.Codec == HEVC || spec.Codec == VP9 {
			bpp = 0.12
		}
		spec.Bitrate = max(int(float64(spec.W*spec.H)*float64(spec.Num)/float64(spec.Den)*bpp), 500_000)
	}
	if spec.AudioBitrate <= 0 {
		spec.AudioBitrate = 192_000
	}
	from, to, err := comp.span(o)
	if err != nil {
		return err
	}
	if spec.Sound, err = soundtrack(ctx, comp, from, to); err != nil {
		return err
	}
	o = videoWorkers(comp, o)
	dir, base := filepath.Split(path)
	ext := filepath.Ext(base)
	tmp := filepath.Join(dir, "."+strings.TrimSuffix(base, ext)+".haruhikage-"+strconv.Itoa(os.Getpid())+ext)
	os.Remove(tmp)
	spec.Path = tmp
	err = run(ctx, comp, o, func(_ *session, d drawer) (encode.Sink, error) {
		if o.Encoder == FFmpeg {
			samples, _ := comp.MotionBlur.shutter()
			if !spec.Alpha && spec.Codec != ProRes && spec.Codec != ProRes4444 && samples <= 1 && d != nil {
				if nd, ok := d.(nv12Drawer); ok && nd.enableNV12() {
					spec.NV12 = true
				}
			}
			return encode.NewFFmpegSink(ctx, spec)
		}
		if samples, _ := comp.MotionBlur.shutter(); samples > 1 {
			// Keep d only if it supports GPU accumulation (e.g. D3D11 -> NVENC AccumSceneSink);
			// otherwise average samples in memory and feed Frame() instead of Scene().
			if _, ok := d.(accumDrawer); !ok {
				d = nil
			}
		}
		var gpuFrames any
		if gp, ok := d.(gpuFramesProvider); ok {
			gpuFrames = gp.gpuFrames()
		}
		return encode.NewSystemSink(spec, gpuFrames)
	})
	if err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

func videoWorkers(comp Composition, o Options) Options {
	if o.Workers == 0 {
		if n, _ := comp.MotionBlur.shutter(); n <= 1 || o.Renderer != CPU {
			// Single worker unlocks zero-copy SceneSink / GPU AccumSceneSink paths.
			o.Workers = 1
		}
	}
	return o
}
