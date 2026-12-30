package scene

import "slices"

// SameTracker detects whether two consecutive frames built into alternating
// Scene buffers are identical, without computing per-op bounding boxes or deep-
// copying ops/glyphs (unlike Differ, which tracks partial-frame damage rects).
type SameTracker struct {
	valid            bool
	mask, color      *Atlas
	maskGen, maskVer uint64
	colGen, colVer   uint64
	imgVer           []uint64
	effImgVer        []uint64
}

// Same reports whether cur renders identically to prev (recorded by the prior
// Record call). It fails fast on length, atlas version, or first differing op.
func (t *SameTracker) Same(prev, cur *Scene) bool {
	if !t.valid || prev == nil || cur == nil {
		return false
	}
	if prev.Width != cur.Width || prev.Height != cur.Height ||
		prev.Scale != cur.Scale || prev.Zoom != cur.Zoom ||
		prev.Clear != cur.Clear || prev.Background != cur.Background ||
		prev.Text != cur.Text || prev.Drawn != cur.Drawn {
		return false
	}
	if cur.MaskAtlas != t.mask || cur.ColorAtlas != t.color {
		return false
	}
	if t.mask != nil && (t.mask.Generation() != t.maskGen || t.mask.Version() != t.maskVer) {
		return false
	}
	if t.color != nil && (t.color.Generation() != t.colGen || t.color.Version() != t.colVer) {
		return false
	}
	if len(cur.Canvases) != 0 {
		return false
	}
	if len(prev.Ops) != len(cur.Ops) ||
		len(prev.Glyphs) != len(cur.Glyphs) ||
		len(prev.GlyphTransforms) != len(cur.GlyphTransforms) ||
		len(prev.Images) != len(cur.Images) ||
		len(prev.Stops) != len(cur.Stops) ||
		len(prev.Effects) != len(cur.Effects) ||
		len(prev.Wide) != len(cur.Wide) ||
		len(prev.Words) != len(cur.Words) {
		return false
	}
	if !slices.Equal(prev.Ops, cur.Ops) ||
		!slices.Equal(prev.Glyphs, cur.Glyphs) ||
		!slices.Equal(prev.GlyphTransforms, cur.GlyphTransforms) ||
		!slices.Equal(prev.Stops, cur.Stops) ||
		!slices.Equal(prev.Wide, cur.Wide) ||
		!slices.Equal(prev.Words, cur.Words) {
		return false
	}
	for i, img := range cur.Images {
		if prev.Images[i] != img {
			return false
		}
		if img != nil && (i >= len(t.imgVer) || img.Version() != t.imgVer[i]) {
			return false
		}
	}
	for i := range cur.Effects {
		a, b := &prev.Effects[i], &cur.Effects[i]
		if a.Effect != b.Effect || a.Blur != b.Blur || a.Params != b.Params ||
			a.Glyphs != b.Glyphs || a.Origin != b.Origin ||
			a.InstanceWords != b.InstanceWords || a.Instance != b.Instance ||
			!slices.Equal(a.Uniforms, b.Uniforms) ||
			!slices.Equal(a.WideUniforms, b.WideUniforms) ||
			!slices.Equal(a.Instances, b.Instances) {
			return false
		}
		for k, img := range b.Images {
			if a.Images[k] != img {
				return false
			}
			idx := i*4 + k
			if img != nil && (idx >= len(t.effImgVer) || img.Version() != t.effImgVer[idx]) {
				return false
			}
		}
	}
	return true
}

// Record saves the atlas and image versions of cur so the next frame can be
// compared against cur via Same without copying cur's ops or glyphs.
func (t *SameTracker) Record(cur *Scene) {
	if cur == nil {
		t.valid = false
		return
	}
	t.valid = true
	t.mask, t.color = cur.MaskAtlas, cur.ColorAtlas
	if t.mask != nil {
		t.maskGen, t.maskVer = t.mask.Generation(), t.mask.Version()
	} else {
		t.maskGen, t.maskVer = 0, 0
	}
	if t.color != nil {
		t.colGen, t.colVer = t.color.Generation(), t.color.Version()
	} else {
		t.colGen, t.colVer = 0, 0
	}
	t.imgVer = t.imgVer[:0]
	for _, img := range cur.Images {
		var v uint64
		if img != nil {
			v = img.Version()
		}
		t.imgVer = append(t.imgVer, v)
	}
	t.effImgVer = t.effImgVer[:0]
	for i := range cur.Effects {
		for _, img := range cur.Effects[i].Images {
			var v uint64
			if img != nil {
				v = img.Version()
			}
			t.effImgVer = append(t.effImgVer, v)
		}
	}
}
