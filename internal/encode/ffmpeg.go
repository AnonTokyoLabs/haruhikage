package encode

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// ffmpegSink pipes the frames to ffmpeg, as raw BGRA or NV12, and the sound
// track from a file it reads as a second input. A background writer goroutine
// with a small ring of reusable frame buffers decouples GPU rendering from
// blocking pipe writes.
type ffmpegSink struct {
	spec       Spec
	cmd        *exec.Cmd
	in         io.WriteCloser
	w          *bufio.Writer
	errs       bytes.Buffer
	sound      string // the file of the sound track, "" for none
	freeCh     chan []byte
	writeCh    chan []byte
	stopCh     chan struct{}
	writerDone chan struct{}
	writeErr   error
	closed     bool
	aborted    bool
}

const ffmpegRingSlots = 4

func NewFFmpegSink(ctx context.Context, spec Spec) (_ Sink, err error) {
	bin := spec.FFmpeg
	if bin == "" {
		bin = "ffmpeg"
	}
	path, err := exec.LookPath(bin)
	if err != nil {
		return nil, fmt.Errorf("haruhikage: no ffmpeg: %w", err)
	}
	s := &ffmpegSink{spec: spec}
	defer func() {
		if err != nil {
			s.Abort()
		}
	}()
	inFmt := "bgra"
	args := []string{"-hide_banner", "-loglevel", "error", "-nostdin", "-y"}
	if len(spec.FFmpegPreArgs) > 0 {
		args = append(args, spec.FFmpegPreArgs...)
	}
	args = append(args, "-f", "rawvideo")
	if spec.NV12 {
		inFmt = "nv12"
		args = append(args, "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709")
	}
	args = append(args, "-pix_fmt", inFmt, "-s", fmt.Sprintf("%dx%d", spec.W, spec.H),
		"-framerate", fmt.Sprintf("%d/%d", spec.Num, spec.Den), "-i", "pipe:0")
	if spec.Sound != nil {
		if s.sound, err = writeRaw(filepath.Dir(spec.Path), spec.Sound); err != nil {
			return nil, err
		}
		args = append(args, "-f", "s16le", "-ar", strconv.Itoa(SampleRate), "-ac", "2", "-i", s.sound,
			"-map", "0:v", "-map", "1:a")
		if spec.Container == WebM {
			args = append(args, "-c:a", "libopus")
		} else {
			args = append(args, "-c:a", "aac")
		}
		args = append(args, "-b:a", strconv.Itoa(spec.AudioBitrate))
	}
	args = append(args, s.videoArgs()...)
	args = append(args, "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", spec.Path)
	// -nostdin keeps ffmpeg from reading keys; the frames come on its
	// standard input all the same, as pipe:0.
	s.cmd = exec.CommandContext(ctx, path, args...)
	s.cmd.Stderr = &s.errs
	if s.in, err = s.cmd.StdinPipe(); err != nil {
		return nil, err
	}
	enlargePipe(s.in)
	if err := s.cmd.Start(); err != nil {
		return nil, fmt.Errorf("haruhikage: ffmpeg: %w", err)
	}
	s.w = bufio.NewWriterSize(s.in, 1<<20)
	s.freeCh = make(chan []byte, ffmpegRingSlots)
	for range ffmpegRingSlots {
		s.freeCh <- nil
	}
	s.writeCh = make(chan []byte, ffmpegRingSlots)
	s.stopCh = make(chan struct{})
	s.writerDone = make(chan struct{})
	go s.runWriter()
	return s, nil
}

func (s *ffmpegSink) runWriter() {
	defer close(s.writerDone)
	var writeErr error
loop:
	for {
		select {
		case <-s.stopCh:
			break loop
		case buf, ok := <-s.writeCh:
			if !ok {
				break loop
			}
			if writeErr == nil {
				if _, err := s.w.Write(buf); err != nil {
					writeErr = err
				}
			}
			s.freeCh <- buf
			if writeErr != nil {
				break loop
			}
		}
	}
	if writeErr == nil {
		select {
		case <-s.stopCh:
		default:
			writeErr = s.w.Flush()
		}
	}
	_ = s.in.Close()
	waitErr := s.cmd.Wait()
	if writeErr != nil {
		s.writeErr = writeErr
	} else if waitErr != nil {
		s.writeErr = waitErr
	}
}

// writeRaw writes the sound track into a file of its own in dir.
func writeRaw(dir string, track []int16) (string, error) {
	f, err := os.CreateTemp(dir, ".render-sound-*.raw")
	if err != nil {
		return "", err
	}
	w := bufio.NewWriterSize(f, 1<<16)
	err = binary.Write(w, binary.LittleEndian, track)
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// videoArgs returns ffmpeg's arguments for the codec: a bitrate if one
// was asked for, else a constant quality, as x264's CRF 18.
func (s *ffmpegSink) videoArgs() []string {
	sp := s.spec
	if len(sp.FFmpegVideoArgs) > 0 {
		a := make([]string, len(sp.FFmpegVideoArgs))
		copy(a, sp.FFmpegVideoArgs)
		if sp.NV12 {
			for j := 0; j+1 < len(a); j++ {
				if a[j] == "-vf" && strings.Contains(a[j+1], "scale_vaapi=format=nv12") {
					a[j+1] = "format=nv12,hwupload"
				}
			}
		}
		if sp.Container == MP4 && !sp.NoFaststart {
			a = append(a, "-movflags", "+faststart")
		}
		return a
	}
	rate := func(crf string) []string {
		if sp.ExplicitBitrate && sp.Bitrate > 0 {
			return []string{"-b:v", strconv.Itoa(sp.Bitrate)}
		}
		return []string{"-crf", crf}
	}
	var a []string
	switch sp.Codec {
	case H264:
		a = append([]string{"-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p"}, rate("18")...)
	case HEVC:
		a = append([]string{"-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"}, rate("22")...)
	case ProRes:
		a = []string{"-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"}
	case ProRes4444:
		pf := "yuv444p10le"
		if sp.Alpha {
			pf = "yuva444p10le"
		}
		a = []string{"-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", pf}
	case VP9:
		pf := "yuv420p"
		if sp.Alpha {
			pf = "yuva420p"
		}
		a = []string{"-c:v", "libvpx-vp9", "-pix_fmt", pf, "-row-mt", "1"}
		if sp.ExplicitBitrate && sp.Bitrate > 0 {
			a = append(a, "-b:v", strconv.Itoa(sp.Bitrate))
		} else {
			a = append(a, "-crf", "31", "-b:v", "0")
		}
	}
	if sp.Container == MP4 && !sp.NoFaststart {
		a = append(a, "-movflags", "+faststart")
	}
	return a
}

// startBitstreamMuxer launches a lightweight `ffmpeg -c:v copy` muxer receiving
// a raw Annex-B H.264/HEVC bitstream over stdin (shared by NVENC and VA-API sinks).
func startBitstreamMuxer(spec Spec, ffmpegPath string, errs *bytes.Buffer, extraVideoArgs ...string) (cmd *exec.Cmd, in io.WriteCloser, w *bufio.Writer, sound string, err error) {
	inFmt := "h264"
	if spec.Codec == HEVC {
		inFmt = "hevc"
	}
	args := []string{
		"-hide_banner", "-loglevel", "error", "-nostdin", "-y",
		"-f", inFmt, "-framerate", fmt.Sprintf("%d/%d", spec.Num, spec.Den),
		"-i", "pipe:0",
	}
	if spec.Sound != nil {
		if sound, err = writeRaw(filepath.Dir(spec.Path), spec.Sound); err != nil {
			return nil, nil, nil, "", err
		}
		args = append(args,
			"-f", "s16le", "-ar", strconv.Itoa(SampleRate), "-ac", "2", "-i", sound,
			"-map", "0:v", "-map", "1:a",
			"-c:a", "aac", "-b:a", strconv.Itoa(spec.AudioBitrate),
		)
	}
	args = append(args, "-c:v", "copy")
	args = append(args, extraVideoArgs...)
	if spec.Codec == HEVC {
		args = append(args, "-tag:v", "hvc1")
	}
	if spec.Container == MP4 {
		args = append(args, "-video_track_timescale", "15360", "-movflags", "+faststart")
	}
	args = append(args, spec.Path)

	ctx := spec.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	cmd = exec.CommandContext(ctx, ffmpegPath, args...)
	cmd.Stderr = errs
	if in, err = cmd.StdinPipe(); err != nil {
		if sound != "" {
			os.Remove(sound)
		}
		return nil, nil, nil, "", err
	}
	if err = cmd.Start(); err != nil {
		in.Close()
		if sound != "" {
			os.Remove(sound)
		}
		return nil, nil, nil, "", fmt.Errorf("haruhikage: bitstream muxer start: %w", err)
	}
	return cmd, in, bufio.NewWriterSize(in, 256<<10), sound, nil
}

func (s *ffmpegSink) DirectCopyOK() bool { return !s.spec.Alpha && !s.spec.NV12 }

func (s *ffmpegSink) FrameFrom(_ int, n int, fill func(dst []byte) error) error {
	var dst []byte
	select {
	case dst = <-s.freeCh:
	case <-s.writerDone:
		return s.formatErr(s.writeErr)
	}
	if cap(dst) < n {
		dst = make([]byte, n)
	} else {
		dst = dst[:n]
	}
	if err := fill(dst); err != nil {
		select {
		case s.freeCh <- dst:
		default:
		}
		return err
	}
	select {
	case s.writeCh <- dst:
		return nil
	case <-s.writerDone:
		return s.formatErr(s.writeErr)
	}
}

func (s *ffmpegSink) Frame(i int, pix []byte) error {
	return s.FrameFrom(i, len(pix), func(dst []byte) error {
		if s.spec.Alpha {
			// ffmpeg's BGRA is straight.
			unpremultiplyBGRA(dst, pix)
		} else {
			copy(dst, pix)
		}
		return nil
	})
}

// unpremultiplyBGRA copies premultiplied BGRA pixels into straight BGRA ones.
func unpremultiplyBGRA(dst, src []byte) {
	for i := 0; i+3 < len(src); i += 4 {
		a := src[i+3]
		switch a {
		case 0:
			dst[i], dst[i+1], dst[i+2], dst[i+3] = 0, 0, 0, 0
		case 255:
			dst[i], dst[i+1], dst[i+2], dst[i+3] = src[i], src[i+1], src[i+2], 255
		default:
			un := func(c byte) byte { return byte(min((int(c)*255+int(a)/2)/int(a), 255)) }
			dst[i], dst[i+1], dst[i+2], dst[i+3] = un(src[i]), un(src[i+1]), un(src[i+2]), a
		}
	}
}

// formatErr returns what ffmpeg said once it stopped, after err.
func (s *ffmpegSink) formatErr(err error) error {
	if msg := strings.TrimSpace(s.errs.String()); msg != "" {
		return errors.New("haruhikage: ffmpeg: " + msg)
	}
	if err == nil {
		return errors.New("haruhikage: ffmpeg: writer stopped unexpectedly")
	}
	return fmt.Errorf("haruhikage: ffmpeg: %w", err)
}

func (s *ffmpegSink) Close() error {
	defer s.removeSound()
	if !s.closed {
		s.closed = true
		close(s.writeCh)
	}
	<-s.writerDone
	if s.writeErr != nil {
		return s.formatErr(s.writeErr)
	}
	return nil
}

func (s *ffmpegSink) removeSound() {
	if s.sound != "" {
		os.Remove(s.sound)
		s.sound = ""
	}
}

func (s *ffmpegSink) Abort() {
	if s.writerDone != nil {
		if !s.aborted {
			s.aborted = true
			close(s.stopCh)
			if s.cmd != nil && s.cmd.Process != nil {
				_ = s.cmd.Process.Kill()
			}
		}
		<-s.writerDone
	} else {
		if s.in != nil {
			_ = s.in.Close()
		}
		if s.cmd != nil && s.cmd.Process != nil {
			_ = s.cmd.Process.Kill()
			_ = s.cmd.Wait()
		}
	}
	s.removeSound()
}
