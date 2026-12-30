package color

import (
	"math"
	"testing"
)

func TestParseCSS(t *testing.T) {
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-3 }

	cases := []struct {
		in         string
		r, g, b, a float64
		wide       bool
	}{
		{"#f00", 1, 0, 0, 1, false},
		{"#0f08", 0, 1, 0, 0x88 / 255.0, false},
		{"#336699", 0x33 / 255.0, 0x66 / 255.0, 0x99 / 255.0, 1, false},
		{"#336699cc", 0x33 / 255.0, 0x66 / 255.0, 0x99 / 255.0, 0xcc / 255.0, false},
		{"transparent", 0, 0, 0, 0, false},
		{"RebeccaPurple", 102 / 255.0, 51 / 255.0, 153 / 255.0, 1, false},
		{"rgb(255, 128, 0)", 1, 128 / 255.0, 0, 1, false},
		{"rgba(100%, 50%, 0%, 50%)", 1, 0.5, 0, 0.5, false},
		{"rgb(255 0 128 / 0.25)", 1, 0, 128 / 255.0, 0.25, false},
		{"hsl(120deg, 100%, 50%)", 0, 1, 0, 1, false},
		{"hsla(0.5turn 100% 50% / 40%)", 0, 1, 1, 0.4, false},
	}
	for _, tc := range cases {
		r, g, b, a, wide, ok := ParseCSS(tc.in)
		if !ok {
			t.Fatalf("ParseCSS(%q) failed", tc.in)
		}
		if wide != tc.wide || !near(r, tc.r) || !near(g, tc.g) || !near(b, tc.b) || !near(a, tc.a) {
			t.Fatalf("ParseCSS(%q) = (%v,%v,%v,%v,wide=%v), want (%v,%v,%v,%v,wide=%v)",
				tc.in, r, g, b, a, wide, tc.r, tc.g, tc.b, tc.a, tc.wide)
		}
	}

	r, g, b, a, wide, ok := ParseCSS("oklch(70% 0.25 145deg / 0.8)")
	if !ok || !wide || !near(a, 0.8) || g <= r || g <= b {
		t.Fatalf("ParseCSS(oklch) = (%v,%v,%v,%v,wide=%v,ok=%v)", r, g, b, a, wide, ok)
	}

	for _, bad := range []string{"", "#12", "#gggggg", "notacolor", "rgb(1, 2)", "hsl(0, 50, 50)", "oklch(1 2)"} {
		if _, _, _, _, _, ok := ParseCSS(bad); ok {
			t.Fatalf("ParseCSS(%q) succeeded, want failure", bad)
		}
	}
}
