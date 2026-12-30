package haruhikage

import (
	"bytes"
	"compress/zlib"
	"encoding/base64"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"runtime"
	"testing"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"golang.org/x/image/bmp"
)

func testStripedImage(w, h, band int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			if ((x / band) & 1) == 1 {
				img.SetRGBA(x, y, color.RGBA{255, 255, 255, 255})
			} else {
				img.SetRGBA(x, y, color.RGBA{0, 0, 0, 255})
			}
		}
	}
	return img
}

func writeTestPNGChunk(b *bytes.Buffer, typ string, data []byte) {
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], uint32(len(data)))
	b.Write(hdr[:])
	b.WriteString(typ)
	b.Write(data)
	c := crc32.NewIEEE()
	c.Write([]byte(typ))
	c.Write(data)
	binary.BigEndian.PutUint32(hdr[:], c.Sum32())
	b.Write(hdr[:])
}

func shortTestPNGDims(w, h uint32, interlace byte) []byte {
	var idat bytes.Buffer
	zw := zlib.NewWriter(&idat)
	_, _ = zw.Write([]byte{0, 0, 0, 0, 255})
	_ = zw.Close()

	ihdr := make([]byte, 13)
	binary.BigEndian.PutUint32(ihdr, w)
	binary.BigEndian.PutUint32(ihdr[4:], h)
	ihdr[8], ihdr[9], ihdr[12] = 8, 6, interlace

	var b bytes.Buffer
	b.WriteString("\x89PNG\r\n\x1a\n")
	writeTestPNGChunk(&b, "IHDR", ihdr)
	writeTestPNGChunk(&b, "IDAT", idat.Bytes())
	writeTestPNGChunk(&b, "IEND", nil)
	return b.Bytes()
}

func TestShrinkDecodedMatchesShrinkImage(t *testing.T) {
	photo := image.NewYCbCr(image.Rect(0, 0, 701, 403), image.YCbCrSubsampleRatio420)
	for i := range photo.Y {
		photo.Y[i] = byte(i * 7)
	}
	for i := range photo.Cb {
		photo.Cb[i], photo.Cr[i] = byte(i*3), byte(i*5)
	}
	nrgba := image.NewNRGBA(image.Rect(0, 0, 300, 512))
	for i := range nrgba.Pix {
		nrgba.Pix[i] = byte(i * 11)
	}
	images := map[string]image.Image{
		"photo":       photo,
		"subimage":    photo.SubImage(image.Rect(32, 16, 640, 390)),
		"see-through": nrgba,
		"RGBA":        testStripedImage(640, 480, 3),
	}
	for name, img := range images {
		for _, side := range []int{0, 1, 97, 256, 511, 4000} {
			want, got := shrinkImage(scene.NewImage(img), side), shrinkDecoded(img, side)
			if want.W != got.W || want.H != got.H || !bytes.Equal(want.Pix, got.Pix) {
				t.Errorf("%s to %d: %dx%d, want %dx%d, or other pixels", name, side, got.W, got.H, want.W, want.H)
			}
		}
	}
}

func TestHalveIntoPackedMatchesReference(t *testing.T) {
	for _, size := range [][2]int{{1, 1}, {2, 2}, {3, 3}, {7, 5}, {16, 12}, {17, 13}} {
		w, h := size[0], size[1]
		pix := make([]byte, 4*w*h)
		for i := range pix {
			pix[i] = byte((i*37 + 13) & 0xff)
		}
		src := scene.NewImageRGBA(w, h, pix)
		got := halve(src)
		dw, dh := (w+1)/2, (h+1)/2
		want := make([]byte, 4*dw*dh)
		for y := range dh {
			y0, y1 := 2*y, min(2*y+1, h-1)
			for x := range dw {
				x0, x1 := 2*x, min(2*x+1, w-1)
				for c := range 4 {
					s00 := uint32(pix[(y0*w+x0)*4+c])
					s01 := uint32(pix[(y0*w+x1)*4+c])
					s10 := uint32(pix[(y1*w+x0)*4+c])
					s11 := uint32(pix[(y1*w+x1)*4+c])
					want[(y*dw+x)*4+c] = byte((s00 + s01 + s10 + s11 + 2) / 4)
				}
			}
		}
		if !bytes.Equal(got.Pix, want) {
			t.Errorf("%dx%d: halve mismatch", w, h)
		}
	}
}

func TestDecodeBitmapOfWebPColorsAndBMP(t *testing.T) {
	const opaque = "UklGRnYAAABXRUJQVlA4IGoAAACQBQCdASpgABAAPi0Sh0KhoQ1SAAwBYliBigAqN8QvgH4AfsB/VecM0C7AfsBnfYsl8bLaAAD+/3yc35DveT+f//2dxIuY1//+TYAX9vM3DMmZTAsyQvVF+pyLDWdua18Koryldi1zLAAA"
	const half = "UklGRpYAAABXRUJQVlA4WAoAAAAQAAAAXwAADwAAQUxQSAUAAAABKGBEBABWUDggagAAAJAFAJ0BKmAAEAA+LRKHQqGhDVIADAFiWIGKACo3xC+AfgB+wH9V5wzQLsB+wGd9iyXxstoAAP7/fJzfkO95P5///Z3Ei5jX//5NgBf28zcMyZlMCzJC9UX6nIsNZ25rXwqivKV2LXMsAAA="
	want := [][3]int{{255, 255, 255}, {0, 0, 0}, {255, 0, 0}, {0, 0, 255}, {128, 128, 128}, {0, 161, 0}}
	for _, tc := range []struct {
		file  string
		alpha int
	}{{opaque, 255}, {half, 128}} {
		data, err := base64.StdEncoding.DecodeString(tc.file)
		if err != nil {
			t.Fatal(err)
		}
		check := func(b *Bitmap, err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
			for i, rgb := range want {
				x, y := (2*i+1)*b.w/12, b.h/2
				px := b.img.Pix[(y*b.w+x)*4:][:4]
				for k, v := range rgb {
					v = v * tc.alpha / 255
					if d := int(px[k]) - v; d < -3 || d > 3 {
						t.Errorf("%dx%d alpha %d color %d: %v, want ~%v", b.w, b.h, tc.alpha, i, px, rgb)
						break
					}
				}
				if int(px[3]) != tc.alpha {
					t.Errorf("color %d: alpha %d, want %d", i, px[3], tc.alpha)
				}
			}
		}
		check(DecodeBitmap(data))
		check(DecodeBitmapScaled(data, 48))
	}

	var buf bytes.Buffer
	if err := bmp.Encode(&buf, testStripedImage(6, 4, 1)); err != nil {
		t.Fatal(err)
	}
	if b, err := DecodeBitmap(buf.Bytes()); err != nil || b.w != 6 || b.h != 4 || b.img.Pix[4] != 255 {
		t.Errorf("BMP: %v", err)
	}
}

func TestDecodeBitmapRejectsHugeOrShortHeaders(t *testing.T) {
	patchedJPEG := func(w, h uint16) []byte {
		var buf bytes.Buffer
		if err := jpeg.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 1, 1)), nil); err != nil {
			t.Fatal(err)
		}
		data := buf.Bytes()
		for i := 2; i+9 <= len(data); i++ {
			if data[i] == 0xff && data[i+1] == 0xc0 {
				binary.BigEndian.PutUint16(data[i+5:], h)
				binary.BigEndian.PutUint16(data[i+7:], w)
				return data
			}
		}
		t.Fatal("SOF0 marker not found")
		return nil
	}
	patchedGIF := func(w, h uint16) []byte {
		var buf bytes.Buffer
		if err := gif.Encode(&buf, image.NewPaletted(image.Rect(0, 0, 1, 1), color.Palette{color.Black, color.White}), nil); err != nil {
			t.Fatal(err)
		}
		data := buf.Bytes()
		binary.LittleEndian.PutUint16(data[6:], w)
		binary.LittleEndian.PutUint16(data[8:], h)
		i := 13
		if data[10]&0x80 != 0 {
			i += 3 << (data[10]&7 + 1)
		}
		binary.LittleEndian.PutUint16(data[i+5:], w)
		binary.LittleEndian.PutUint16(data[i+7:], h)
		return data
	}
	makeWebP := func(w, h uint32) []byte {
		d := make([]byte, 40)
		copy(d[0:4], "RIFF")
		binary.LittleEndian.PutUint32(d[4:8], uint32(len(d)-8))
		copy(d[8:12], "WEBP")
		copy(d[12:16], "VP8X")
		binary.LittleEndian.PutUint32(d[16:20], 10)
		d[20] = 1 << 4
		wm1, hm1 := w-1, h-1
		d[24], d[25], d[26] = byte(wm1), byte(wm1>>8), byte(wm1>>16)
		d[27], d[28], d[29] = byte(hm1), byte(hm1>>8), byte(hm1>>16)
		copy(d[30:34], "ALPH")
		binary.LittleEndian.PutUint32(d[34:38], 2)
		d[38] = 0
		return d
	}
	patchBMP := func(w, h uint32) []byte {
		var buf bytes.Buffer
		if err := bmp.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 1, 1))); err != nil {
			t.Fatal(err)
		}
		d := buf.Bytes()
		binary.LittleEndian.PutUint32(d[18:22], w)
		binary.LittleEndian.PutUint32(d[22:26], h)
		return d
	}

	cases := []struct {
		name string
		data []byte
	}{
		{"png-short", shortTestPNGDims(16384, 16384, 0)},
		{"jpeg-8000x8000-short", patchedJPEG(8000, 8000)},
		{"jpeg-16384x16384", patchedJPEG(16384, 16384)},
		{"gif-8000x8000-short", patchedGIF(8000, 8000)},
		{"gif-16384x16384", patchedGIF(16384, 16384)},
		{"webp-16384x16384", makeWebP(16384, 16384)},
		{"webp-8000x8000-short", makeWebP(8000, 8000)},
		{"bmp-16384x16384", patchBMP(16384, 16384)},
		{"bmp-8000x8000-short", patchBMP(8000, 8000)},
	}
	decoders := map[string]func([]byte) error{
		"DecodeBitmap":       func(d []byte) error { _, err := DecodeBitmap(d); return err },
		"DecodeBitmapScaled": func(d []byte) error { _, err := DecodeBitmapScaled(d, 64); return err },
		"DecodeImage":        func(d []byte) error { _, err := DecodeImage(d); return err },
	}
	for _, tc := range cases {
		for name, decode := range decoders {
			t.Run(tc.name+"/"+name, func(t *testing.T) {
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				err := decode(tc.data)
				runtime.ReadMemStats(&after)
				if err == nil {
					t.Fatalf("%s(%s): expected error, got nil", name, tc.name)
				}
				if alloc := after.TotalAlloc - before.TotalAlloc; alloc > 1<<20 {
					t.Errorf("%s(%s) allocated %d KB, want under 1024 KB (err: %v)", name, tc.name, alloc>>10, err)
				}
			})
		}
	}
}
