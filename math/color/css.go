package color

import (
	"math"
	"slices"
	"strconv"
	"strings"
)

// namedColors are the 148 standard CSS named colors, encoded as 0xRRGGBB.
var namedColors = map[string]uint32{
	"aliceblue": 0xf0f8ff, "antiquewhite": 0xfaebd7, "aqua": 0x00ffff, "aquamarine": 0x7fffd4,
	"azure": 0xf0ffff, "beige": 0xf5f5dc, "bisque": 0xffe4c4, "black": 0x000000,
	"blanchedalmond": 0xffebcd, "blue": 0x0000ff, "blueviolet": 0x8a2be2, "brown": 0xa52a2a,
	"burlywood": 0xdeb887, "cadetblue": 0x5f9ea0, "chartreuse": 0x7fff00, "chocolate": 0xd2691e,
	"coral": 0xff7f50, "cornflowerblue": 0x6495ed, "cornsilk": 0xfff8dc, "crimson": 0xdc143c,
	"cyan": 0x00ffff, "darkblue": 0x00008b, "darkcyan": 0x008b8b, "darkgoldenrod": 0xb8860b,
	"darkgray": 0xa9a9a9, "darkgreen": 0x006400, "darkgrey": 0xa9a9a9, "darkkhaki": 0xbdb76b,
	"darkmagenta": 0x8b008b, "darkolivegreen": 0x556b2f, "darkorange": 0xff8c00, "darkorchid": 0x9932cc,
	"darkred": 0x8b0000, "darksalmon": 0xe9967a, "darkseagreen": 0x8fbc8f, "darkslateblue": 0x483d8b,
	"darkslategray": 0x2f4f4f, "darkslategrey": 0x2f4f4f, "darkturquoise": 0x00ced1, "darkviolet": 0x9400d3,
	"deeppink": 0xff1493, "deepskyblue": 0x00bfff, "dimgray": 0x696969, "dimgrey": 0x696969,
	"dodgerblue": 0x1e90ff, "firebrick": 0xb22222, "floralwhite": 0xfffaf0, "forestgreen": 0x228b22,
	"fuchsia": 0xff00ff, "gainsboro": 0xdcdcdc, "ghostwhite": 0xf8f8ff, "gold": 0xffd700,
	"goldenrod": 0xdaa520, "gray": 0x808080, "grey": 0x808080, "green": 0x008000,
	"greenyellow": 0xadff2f, "honeydew": 0xf0fff0, "hotpink": 0xff69b4, "indianred": 0xcd5c5c,
	"indigo": 0x4b0082, "ivory": 0xfffff0, "khaki": 0xf0e68c, "lavender": 0xe6e6fa,
	"lavenderblush": 0xfff0f5, "lawngreen": 0x7cfc00, "lemonchiffon": 0xfffacd, "lightblue": 0xadd8e6,
	"lightcoral": 0xf08080, "lightcyan": 0xe0ffff, "lightgoldenrodyellow": 0xfafad2, "lightgray": 0xd3d3d3,
	"lightgreen": 0x90ee90, "lightgrey": 0xd3d3d3, "lightpink": 0xffb6c1, "lightsalmon": 0xffa07a,
	"lightseagreen": 0x20b2aa, "lightskyblue": 0x87cefa, "lightslategray": 0x778899, "lightslategrey": 0x778899,
	"lightsteelblue": 0xb0c4de, "lightyellow": 0xffffe0, "lime": 0x00ff00, "limegreen": 0x32cd32,
	"linen": 0xfaf0e6, "magenta": 0xff00ff, "maroon": 0x800000, "mediumaquamarine": 0x66cdaa,
	"mediumblue": 0x0000cd, "mediumorchid": 0xba55d3, "mediumpurple": 0x9370db, "mediumseagreen": 0x3cb371,
	"mediumslateblue": 0x7b68ee, "mediumspringgreen": 0x00fa9a, "mediumturquoise": 0x48d1cc, "mediumvioletred": 0xc71585,
	"midnightblue": 0x191970, "mintcream": 0xf5fffa, "mistyrose": 0xffe4e1, "moccasin": 0xffe4b5,
	"navajowhite": 0xffdead, "navy": 0x000080, "oldlace": 0xfdf5e6, "olive": 0x808000,
	"olivedrab": 0x6b8e23, "orange": 0xffa500, "orangered": 0xff4500, "orchid": 0xda70d6,
	"palegoldenrod": 0xeee8aa, "palegreen": 0x98fb98, "paleturquoise": 0xafeeee, "palevioletred": 0xdb7093,
	"papayawhip": 0xffefd5, "peachpuff": 0xffdab9, "peru": 0xcd853f, "pink": 0xffc0cb,
	"plum": 0xdda0dd, "powderblue": 0xb0e0e6, "purple": 0x800080, "rebeccapurple": 0x663399,
	"red": 0xff0000, "rosybrown": 0xbc8f8f, "royalblue": 0x4169e1, "saddlebrown": 0x8b4513,
	"salmon": 0xfa8072, "sandybrown": 0xf4a460, "seagreen": 0x2e8b57, "seashell": 0xfff5ee,
	"sienna": 0xa0522d, "silver": 0xc0c0c0, "skyblue": 0x87ceeb, "slateblue": 0x6a5acd,
	"slategray": 0x708090, "slategrey": 0x708090, "snow": 0xfffafa, "springgreen": 0x00ff7f,
	"steelblue": 0x4682b4, "tan": 0xd2b48c, "teal": 0x008080, "thistle": 0xd8bfd8,
	"tomato": 0xff6347, "turquoise": 0x40e0d0, "violet": 0xee82ee, "wheat": 0xf5deb3,
	"white": 0xffffff, "whitesmoke": 0xf5f5f5, "yellow": 0xffff00, "yellowgreen": 0x9acd32,
}

// ParseHex parses a 3, 4, 6, or 8 hex digit color string (with optional leading '#')
// into straight sRGB bytes.
func ParseHex(s string) (r, g, b, a uint8, ok bool) {
	h := strings.TrimPrefix(strings.TrimSpace(s), "#")
	var v [8]uint8
	for i := 0; i < len(h) && i < len(v); i++ {
		d, valid := hexDigit(h[i])
		if !valid {
			return 0, 0, 0, 0, false
		}
		v[i] = d
	}
	switch len(h) {
	case 3, 4:
		a = 15
		if len(h) == 4 {
			a = v[3]
		}
		return v[0] * 17, v[1] * 17, v[2] * 17, a * 17, true
	case 6, 8:
		a = 255
		if len(h) == 8 {
			a = v[6]<<4 | v[7]
		}
		return v[0]<<4 | v[1], v[2]<<4 | v[3], v[4]<<4 | v[5], a, true
	}
	return 0, 0, 0, 0, false
}

func hexDigit(c byte) (uint8, bool) {
	switch {
	case '0' <= c && c <= '9':
		return c - '0', true
	case 'a' <= c && c <= 'f':
		return c - 'a' + 10, true
	case 'A' <= c && c <= 'F':
		return c - 'A' + 10, true
	}
	return 0, false
}

// ParseCSS parses a CSS color string: #rgb/#rgba/#rrggbb/#rrggbbaa, transparent,
// any of the 148 CSS named colors, rgb()/rgba(), hsl()/hsla() (comma or CSS4
// space+slash syntax), or oklch(l c h [/ a]).
//
// For sRGB colors, r, g, b lie in [0, 1] and wide is false. For wide-gamut
// oklch() colors, r, g, b are extended-sRGB values gamut-mapped to Display P3
// and wide is true. Alpha a is always clamped to [0, 1].
func ParseCSS(s string) (r, g, b, a float64, wide bool, ok bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, 0, 0, 0, false, false
	}
	if s[0] == '#' {
		rb, gb, bb, ab, valid := ParseHex(s)
		if !valid {
			return 0, 0, 0, 0, false, false
		}
		return float64(rb) / 255, float64(gb) / 255, float64(bb) / 255, float64(ab) / 255, false, true
	}
	lower := strings.ToLower(s)
	if open := strings.IndexByte(lower, '('); open > 0 && strings.HasSuffix(lower, ")") {
		name, args := lower[:open], lower[open+1:len(lower)-1]
		switch name {
		case "rgb", "rgba":
			r, g, b, a, ok = parseCSSRGB(args)
			return r, g, b, a, false, ok
		case "hsl", "hsla":
			r, g, b, a, ok = parseCSSHSL(args)
			return r, g, b, a, false, ok
		case "oklch":
			r, g, b, a, ok = parseCSSOklch(args)
			return r, g, b, a, true, ok
		}
		return 0, 0, 0, 0, false, false
	}
	if lower == "transparent" {
		return 0, 0, 0, 0, false, true
	}
	if c, found := namedColors[lower]; found {
		return float64(c>>16) / 255, float64(c>>8&0xff) / 255, float64(c&0xff) / 255, 1, false, true
	}
	return 0, 0, 0, 0, false, false
}

// cssColorArgs splits the arguments of rgb(), hsl(), or oklch(), separated by
// commas or whitespace with an optional "/ alpha" in space-separated syntax.
func cssColorArgs(s string) []string {
	s = strings.ReplaceAll(s, "/", " / ")
	f := strings.FieldsFunc(s, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' || r == '\n' || r == '\r' })
	if len(f) == 5 && f[3] == "/" {
		return []string{f[0], f[1], f[2], f[4]}
	}
	if slices.Contains(f, "/") {
		return nil
	}
	return f
}

func parseCSSFloat(s string) (float64, bool) {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

func parseCSSAngleDeg(s string) (float64, bool) {
	scale := 1.0
	switch {
	case strings.HasSuffix(s, "deg"):
		s = s[:len(s)-3]
	case strings.HasSuffix(s, "grad"):
		s, scale = s[:len(s)-4], 0.9
	case strings.HasSuffix(s, "rad"):
		s, scale = s[:len(s)-3], 180/math.Pi
	case strings.HasSuffix(s, "turn"):
		s, scale = s[:len(s)-4], 360
	}
	v, ok := parseCSSFloat(s)
	if !ok {
		return 0, false
	}
	return v * scale, true
}

func parseCSSAlpha(s string) (float64, bool) {
	pct := strings.HasSuffix(s, "%")
	v, ok := parseCSSFloat(strings.TrimSuffix(s, "%"))
	if !ok {
		return 0, false
	}
	if pct {
		v /= 100
	}
	return clip(v), true
}

func parseCSSRGB(s string) (r, g, b, a float64, ok bool) {
	args := cssColorArgs(s)
	if len(args) != 3 && len(args) != 4 {
		return 0, 0, 0, 0, false
	}
	var c [4]float64
	c[3] = 1
	for i, arg := range args {
		if i == 3 {
			v, valid := parseCSSAlpha(arg)
			if !valid {
				return 0, 0, 0, 0, false
			}
			c[3] = v
			continue
		}
		pct := strings.HasSuffix(arg, "%")
		n, valid := parseCSSFloat(strings.TrimSuffix(arg, "%"))
		if !valid {
			return 0, 0, 0, 0, false
		}
		if pct {
			c[i] = clip(n / 100)
		} else {
			c[i] = clip(n / 255)
		}
	}
	return c[0], c[1], c[2], c[3], true
}

func parseCSSHSL(s string) (r, g, b, a float64, ok bool) {
	args := cssColorArgs(s)
	if len(args) != 3 && len(args) != 4 {
		return 0, 0, 0, 0, false
	}
	hue, ok := parseCSSAngleDeg(args[0])
	if !ok {
		return 0, 0, 0, 0, false
	}
	var v [3]float64
	v[2] = 1
	for i, arg := range args[1:] {
		if i == 2 {
			al, valid := parseCSSAlpha(arg)
			if !valid {
				return 0, 0, 0, 0, false
			}
			v[2] = al
			continue
		}
		if !strings.HasSuffix(arg, "%") {
			return 0, 0, 0, 0, false
		}
		n, valid := parseCSSFloat(strings.TrimSuffix(arg, "%"))
		if !valid {
			return 0, 0, 0, 0, false
		}
		v[i] = clip(n / 100)
	}
	hue = math.Mod(hue, 360)
	if hue < 0 {
		hue += 360
	}
	sat, light := v[0], v[1]
	f := func(n float64) float64 {
		k := math.Mod(n+hue/30, 12)
		amp := sat * math.Min(light, 1-light)
		return light - amp*math.Max(-1, math.Min(math.Min(k-3, 9-k), 1))
	}
	return f(0), f(8), f(4), v[2], true
}

func parseCSSOklch(s string) (r, g, b, a float64, ok bool) {
	args := cssColorArgs(s)
	if len(args) != 3 && len(args) != 4 {
		return 0, 0, 0, 0, false
	}
	lPct := strings.HasSuffix(args[0], "%")
	l, ok := parseCSSFloat(strings.TrimSuffix(args[0], "%"))
	if !ok {
		return 0, 0, 0, 0, false
	}
	if lPct {
		l /= 100
	}
	c, ok := parseCSSFloat(args[1])
	if !ok {
		return 0, 0, 0, 0, false
	}
	h, ok := parseCSSAngleDeg(args[2])
	if !ok {
		return 0, 0, 0, 0, false
	}
	a = 1
	if len(args) == 4 {
		a, ok = parseCSSAlpha(args[3])
		if !ok {
			return 0, 0, 0, 0, false
		}
	}
	lr, lg, lb := MapGamut(DisplayP3, l, c, h)
	lr, lg, lb = LinearP3ToSRGB(lr, lg, lb)
	return LinearToSRGB(lr), LinearToSRGB(lg), LinearToSRGB(lb), a, true
}
