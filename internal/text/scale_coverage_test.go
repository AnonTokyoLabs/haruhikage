//go:build windows && (amd64 || arm64)

package text

import (
	"bytes"
	"math"
	"testing"
)

func refScaleCoverage(b bitmap, ratio float64) bitmap {
	if ratio == 1 || b.w == 0 || b.h == 0 {
		return b
	}
	left := int(math.Floor(float64(b.left) * ratio))
	top := int(math.Floor(float64(b.top) * ratio))
	right := int(math.Ceil(float64(b.left+b.w) * ratio))
	bottom := int(math.Ceil(float64(b.top+b.h) * ratio))
	w, h := right-left, bottom-top
	channels := 1
	if b.subpixel {
		channels = 4
	}
	pix := make([]byte, w*h*channels)
	xmin, ymin, xmax, ymax := w, h, 0, 0
	for y := range h {
		y0 := float64(top+y)/ratio - float64(b.top)
		y1 := float64(top+y+1)/ratio - float64(b.top)
		for x := range w {
			x0 := float64(left+x)/ratio - float64(b.left)
			x1 := float64(left+x+1)/ratio - float64(b.left)
			var sum [4]float64
			for sy := max(0, int(math.Floor(y0))); sy < min(b.h, int(math.Ceil(y1))); sy++ {
				wy := min(y1, float64(sy+1)) - max(y0, float64(sy))
				for sx := max(0, int(math.Floor(x0))); sx < min(b.w, int(math.Ceil(x1))); sx++ {
					wx := min(x1, float64(sx+1)) - max(x0, float64(sx))
					i := (sy*b.w + sx) * channels
					for c := range channels {
						sum[c] += float64(b.pix[i+c]) * wx * wy
					}
				}
			}
			i := (y*w + x) * channels
			ink := byte(0)
			for c := range channels {
				a := byte(min(255, sum[c]*ratio*ratio+0.5))
				pix[i+c] = a
				ink |= a
			}
			if ink != 0 {
				xmin, ymin = min(xmin, x), min(ymin, y)
				xmax, ymax = max(xmax, x+1), max(ymax, y+1)
			}
		}
	}
	return trimCoverageInk(pix, left, top, w, h, xmin, ymin, xmax, ymax, channels, b.subpixel)
}

func makeTestMask(w, h, left, top int, subpixel bool) bitmap {
	ch := 1
	if subpixel {
		ch = 4
	}
	pix := make([]byte, w*h*ch)
	for y := range h {
		for x := range w {
			if x > 0 && x < w-1 && y > 0 && y < h-1 {
				v := byte((x*17 + y*31) & 0xFF)
				if ch == 1 {
					pix[y*w+x] = v
				} else {
					i := (y*w + x) * 4
					pix[i], pix[i+1], pix[i+2], pix[i+3] = v, v^0x33, v^0x66, v
				}
			}
		}
	}
	return bitmap{left: left, top: top, w: w, h: h, pix: pix, subpixel: subpixel}
}

func TestScaleCoverageMatchesReference(t *testing.T) {
	cases := []struct {
		name  string
		bm    bitmap
		ratio float64
	}{
		{"gray_half_even", makeTestMask(24, 28, -2, -20, false), 0.5},
		{"gray_half_odd", makeTestMask(25, 29, -3, -21, false), 0.5},
		{"gray_half_1x1", makeTestMask(1, 1, 1, 1, false), 0.5},
		{"gray_frac_even", makeTestMask(24, 28, -2, -20, false), 15.7 / 31.0},
		{"gray_frac_odd", makeTestMask(25, 29, -3, -21, false), 15.3 / 31.0},
		{"gray_frac_large", makeTestMask(140, 130, -5, -100, false), 69.3 / 139.0},
		{"subpx_half_even", makeTestMask(24, 28, -2, -20, true), 0.5},
		{"subpx_half_odd", makeTestMask(25, 29, -3, -21, true), 0.5},
		{"subpx_frac_odd", makeTestMask(25, 29, -3, -21, true), 15.7 / 31.0},
		{"empty_ink", bitmap{left: -1, top: -1, w: 6, h: 6, pix: make([]byte, 36)}, 0.5},
		{"noop_ratio1", makeTestMask(4, 4, 0, 0, false), 1},
	}
	for _, tc := range cases {
		want := refScaleCoverage(tc.bm, tc.ratio)
		got := tc.bm.scaleCoverage(tc.ratio)
		if got.left != want.left || got.top != want.top || got.w != want.w || got.h != want.h ||
			got.subpixel != want.subpixel || !bytes.Equal(got.pix, want.pix) {
			t.Fatalf("%s mismatch: want(%d,%d %dx%d) got(%d,%d %dx%d)",
				tc.name, want.left, want.top, want.w, want.h, got.left, got.top, got.w, got.h)
		}
	}
}
