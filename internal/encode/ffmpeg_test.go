package encode

import (
	"slices"
	"testing"
)

func TestFFmpegVideoArgsCustomAndNoFaststart(t *testing.T) {
	nvenc := []string{"-c:v", "h264_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p", "-rc", "vbr", "-cq", "19", "-b:v", "0"}
	s := &ffmpegSink{spec: Spec{
		Container:       MP4,
		Codec:           H264,
		FFmpegVideoArgs: nvenc,
	}}
	got := s.videoArgs()
	want := append(slices.Clone(nvenc), "-movflags", "+faststart")
	if !slices.Equal(got, want) {
		t.Fatalf("nvenc with faststart:\ngot:  %v\nwant: %v", got, want)
	}

	vaapi := []string{"-vf", "hwupload,scale_vaapi=format=nv12:out_color_matrix=bt709:out_range=tv", "-c:v", "h264_vaapi", "-qp", "21"}
	s2 := &ffmpegSink{spec: Spec{
		Container:       MP4,
		Codec:           H264,
		NV12:            true,
		FFmpegVideoArgs: vaapi,
		NoFaststart:     true,
	}}
	got2 := s2.videoArgs()
	want2 := []string{"-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", "21"}
	if !slices.Equal(got2, want2) {
		t.Fatalf("vaapi nv12 without faststart:\ngot:  %v\nwant: %v", got2, want2)
	}
}

func TestFFmpegVideoArgsExplicitBitrateVsCRF(t *testing.T) {
	// Default Bitrate > 0 without ExplicitBitrate must use CRF.
	sDefault := &ffmpegSink{spec: Spec{Container: MP4, Codec: H264, Bitrate: 8_000_000}}
	gotDefault := sDefault.videoArgs()
	if !slices.Contains(gotDefault, "-crf") {
		t.Fatalf("expected CRF when ExplicitBitrate is false, got %v", gotDefault)
	}

	sExplicit := &ffmpegSink{spec: Spec{Container: MP4, Codec: H264, Bitrate: 8_000_000, ExplicitBitrate: true}}
	gotExplicit := sExplicit.videoArgs()
	if !slices.Contains(gotExplicit, "-b:v") || slices.Contains(gotExplicit, "-crf") {
		t.Fatalf("expected -b:v when ExplicitBitrate is true, got %v", gotExplicit)
	}
}
