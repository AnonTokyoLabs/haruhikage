package geom

import (
	"math"
	"sort"
	"sync"
)

// Cross2D returns the 2D cross product (b - a) × (c - a).
func Cross2D(a, b, c [2]float32) float32 {
	return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
}

// PointInTriCCW reports whether p lies inside or on the boundary of CCW triangle (a, b, c).
func PointInTriCCW(p, a, b, c [2]float32) bool {
	return Cross2D(a, b, p) >= -1e-5 && Cross2D(b, c, p) >= -1e-5 && Cross2D(c, a, p) >= -1e-5
}

// RingSignedArea2 returns twice the signed area of a closed 2D polygon ring.
func RingSignedArea2(ring [][2]float32) float64 {
	var area2 float64
	for i, a := range ring {
		b := ring[(i+1)%len(ring)]
		area2 += float64(a[0])*float64(b[1]) - float64(b[0])*float64(a[1])
	}
	return area2
}

// ReverseRing returns a copy of ring with vertices in reversed order.
func ReverseRing(ring [][2]float32) [][2]float32 {
	n := len(ring)
	out := make([][2]float32, n)
	for i := range n {
		out[i] = ring[n-1-i]
	}
	return out
}

// PointInRing tests whether pt lies inside closed polygon ring via ray casting.
func PointInRing(pt [2]float32, ring [][2]float32) bool {
	inside := false
	for i, j := 0, len(ring)-1; i < len(ring); j, i = i, i+1 {
		yi, yj := ring[i][1], ring[j][1]
		if (yi > pt[1]) != (yj > pt[1]) && pt[0] < ring[i][0]+(pt[1]-yi)*(ring[j][0]-ring[i][0])/(yj-yi) {
			inside = !inside
		}
	}
	return inside
}

type bbox struct{ minX, minY, maxX, maxY float32 }

func (b bbox) overlaps(o bbox) bool {
	return b.minX < o.maxX && b.maxX > o.minX && b.minY < o.maxY && b.maxY > o.minY
}

func (b bbox) contains(p [2]float32) bool {
	return p[0] >= b.minX && p[0] <= b.maxX && p[1] >= b.minY && p[1] <= b.maxY
}

func ringBBox(ring [][2]float32) bbox {
	if len(ring) == 0 {
		return bbox{}
	}
	b := bbox{ring[0][0], ring[0][1], ring[0][0], ring[0][1]}
	for _, p := range ring[1:] {
		b.minX, b.maxX = min(b.minX, p[0]), max(b.maxX, p[0])
		b.minY, b.maxY = min(b.minY, p[1]), max(b.maxY, p[1])
	}
	return b
}

// RingBounds returns the axis-aligned bounding box of a 2D ring.
func RingBounds(ring [][2]float32) Rect {
	if len(ring) == 0 {
		return Rect{}
	}
	b := ringBBox(ring)
	return Rect{X: b.minX, Y: b.minY, W: b.maxX - b.minX, H: b.maxY - b.minY}
}

// RingsBounds returns the combined axis-aligned bounding box of multiple 2D rings.
func RingsBounds(rings [][][2]float32) Rect {
	b := bbox{math.MaxFloat32, math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32}
	for _, r := range rings {
		if len(r) == 0 {
			continue
		}
		rb := ringBBox(r)
		b.minX, b.maxX = min(b.minX, rb.minX), max(b.maxX, rb.maxX)
		b.minY, b.maxY = min(b.minY, rb.minY), max(b.maxY, rb.maxY)
	}
	if b.maxX <= b.minX || b.maxY <= b.minY {
		return Rect{}
	}
	return Rect{X: b.minX, Y: b.minY, W: b.maxX - b.minX, H: b.maxY - b.minY}
}

func makeAllTrue(n int) []bool {
	out := make([]bool, n)
	for i := range out {
		out[i] = true
	}
	return out
}

// BridgeHole merges a clockwise hole ring into a CCW outer contour via a
// visible horizontal bridge, updating per-edge exterior flags.
func BridgeHole(outer [][2]float32, outerExt []bool, hole [][2]float32) ([][2]float32, []bool, bool) {
	if len(outer) < 3 || len(hole) < 3 {
		return outer, outerExt, false
	}
	if RingSignedArea2(hole) > 0 {
		hole = ReverseRing(hole)
	}
	on := len(outer)
	if len(outerExt) != on {
		outerExt = makeAllTrue(on)
	}
	mIdx := 0
	for i := 1; i < len(hole); i++ {
		if hole[i][0] > hole[mIdx][0] {
			mIdx = i
		}
	}
	M := hole[mIdx]

	bestX, bestEdge, bestExactVert := float32(math.MaxFloat32), -1, -1
	for i := range on {
		a, b := outer[i], outer[(i+1)%on]
		if math.Abs(float64(a[1]-M[1])) < 1e-4 && a[0] >= M[0]-1e-4 {
			if a[0] < bestX {
				bestX, bestEdge, bestExactVert = a[0], i, i
			}
			continue
		}
		if (a[1] <= M[1] && b[1] >= M[1]) || (b[1] <= M[1] && a[1] >= M[1]) {
			if dy := b[1] - a[1]; math.Abs(float64(dy)) >= 1e-6 {
				if ix := a[0] + (M[1]-a[1])/dy*(b[0]-a[0]); ix >= M[0]-1e-4 && ix < bestX {
					bestX, bestEdge, bestExactVert = ix, i, -1
				}
			}
		}
	}
	if bestEdge < 0 {
		return outer, outerExt, false
	}
	pIdx := bestExactVert
	if pIdx < 0 {
		pIdx = bestEdge
		if e1 := (bestEdge + 1) % on; outer[e1][0] > outer[bestEdge][0] {
			pIdx = e1
		}
	}
	P, I := outer[pIdx], [2]float32{bestX, M[1]}
	if bestCos := float32(-2); math.Abs(float64(Cross2D(M, I, P))) > 1e-4 {
		tA, tB, tC := M, I, P
		if Cross2D(tA, tB, tC) < 0 {
			tB, tC = tC, tB
		}
		for i, v := range outer {
			if i == pIdx || !PointInTriCCW(v, tA, tB, tC) {
				continue
			}
			dx, dy := v[0]-M[0], v[1]-M[1]
			if l := float32(math.Hypot(float64(dx), float64(dy))); l > 1e-5 && dx/l > bestCos {
				bestCos, pIdx = dx/l, i
			}
		}
	}

	hn := len(hole)
	combined := make([][2]float32, 0, on+hn+2)
	edgeExt := make([]bool, 0, on+hn+2)
	for i := 0; i <= pIdx; i++ {
		combined = append(combined, outer[i])
		edgeExt = append(edgeExt, i < pIdx && outerExt[i])
	}
	for k := 0; k <= hn; k++ {
		combined = append(combined, hole[(mIdx+k)%hn])
		edgeExt = append(edgeExt, k < hn)
	}
	for i := pIdx; i < on; i++ {
		combined = append(combined, outer[i])
		edgeExt = append(edgeExt, outerExt[i])
	}
	return combined, edgeExt, true
}

type earScratch struct {
	pts      [][2]float32
	edgeExt  []bool
	prev     []int
	next     []int
	cr       []float32
	earArea  []float32
	blocked  []bool
	reflex   []int
	inReflex []bool
	alive    []bool
}

var earScratchPool = sync.Pool{New: func() any { return &earScratch{} }}

func growSlice[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	return s[:n]
}

func stepMonotone(delta float32, dir, first, rev *int) {
	if delta == 0 {
		return
	}
	d := 1
	if delta < 0 {
		d = -1
	}
	if *dir != 0 && *dir != d {
		*rev++
	}
	if *first == 0 {
		*first = d
	}
	*dir = d
}

// EarClip triangulates a simple (possibly hole-bridged) 2D polygon ring via
// lazy minimum-area ear clipping, invoking emit for each CCW triangle along
// with exterior-edge flags (e0: a→b, e1: b→c, e2: c→a).
func EarClip(ring [][2]float32, initEdgeExt []bool, emit func(a, b, c [2]float32, e0, e1, e2 bool)) bool {
	n := len(ring)
	if n < 3 {
		return true
	}
	if n == 3 {
		e0, e1, e2 := true, true, true
		if len(initEdgeExt) == 3 {
			e0, e1, e2 = initEdgeExt[0], initEdgeExt[1], initEdgeExt[2]
		}
		emit(ring[0], ring[1], ring[2], e0, e1, e2)
		return true
	}
	area2 := RingSignedArea2(ring)
	if math.Abs(area2) < 1e-4 {
		return true
	}
	if n == 4 && initEdgeExt == nil {
		p0, p1, p2, p3 := ring[0], ring[1], ring[2], ring[3]
		if area2 < 0 {
			p1, p3 = p3, p1
		}
		if Cross2D(p0, p1, p2) >= 0 && Cross2D(p1, p2, p3) >= 0 && Cross2D(p2, p3, p0) >= 0 && Cross2D(p3, p0, p1) >= 0 {
			emit(p0, p1, p2, true, true, false)
			emit(p0, p2, p3, false, true, true)
			return true
		}
	}

	sc := earScratchPool.Get().(*earScratch)
	sc.pts = growSlice(sc.pts, n)
	sc.edgeExt = growSlice(sc.edgeExt, n)
	sc.prev = growSlice(sc.prev, n)
	sc.next = growSlice(sc.next, n)
	sc.cr = growSlice(sc.cr, n)
	sc.earArea = growSlice(sc.earArea, n)
	sc.blocked = growSlice(sc.blocked, n)
	sc.inReflex = growSlice(sc.inReflex, n)
	sc.alive = growSlice(sc.alive, n)
	defer func() {
		if cap(sc.pts) <= 4096 {
			earScratchPool.Put(sc)
		}
	}()

	pts, edgeExt := sc.pts, sc.edgeExt
	prev, next := sc.prev, sc.next
	crArr, earArea := sc.cr, sc.earArea
	blocked, inReflex, alive := sc.blocked, sc.inReflex, sc.alive

	if area2 > 0 {
		copy(pts, ring)
		if len(initEdgeExt) == n {
			copy(edgeExt, initEdgeExt)
		} else {
			for i := range n {
				edgeExt[i] = true
			}
		}
	} else {
		for i := range n {
			pts[i] = ring[n-1-i]
			if len(initEdgeExt) == n {
				edgeExt[i] = initEdgeExt[(n-2-i+n)%n]
			} else {
				edgeExt[i] = true
			}
		}
	}

	for i := range n {
		prev[i], next[i] = i-1, i+1
		alive[i], inReflex[i], blocked[i] = true, false, false
	}
	prev[0], next[n-1] = n-1, 0

	m, head := n, 0
	reflex := sc.reflex[:0]
	reflexDirty := false

	unlink := func(v int, newPrevExt bool) {
		p, q := prev[v], next[v]
		next[p], prev[q], edgeExt[p] = q, p, newPrevExt
		alive[v] = false
		if head == v {
			head = q
		}
		m--
	}

	isCollinearExt := func(v int, cr float32) bool {
		p, q := prev[v], next[v]
		if cr > 1e-5 || cr < -1e-5 || !edgeExt[p] || !edgeExt[v] {
			return false
		}
		pa, pb, pc := pts[p], pts[v], pts[q]
		return (pb[0]-pa[0])*(pc[0]-pb[0])+(pb[1]-pa[1])*(pc[1]-pb[1]) > 0
	}

	updateVert := func(v int) {
		pa, pb, pc := pts[prev[v]], pts[v], pts[next[v]]
		cr := Cross2D(pa, pb, pc)
		crArr[v], blocked[v] = cr, false
		if cr <= 1e-5 {
			earArea[v] = float32(math.MaxFloat32)
			if !inReflex[v] {
				inReflex[v] = true
				reflex = append(reflex, v)
			}
			return
		}
		if inReflex[v] {
			inReflex[v] = false
			reflexDirty = true
		}
		minX, maxX := min(pa[0], pb[0], pc[0]), max(pa[0], pb[0], pc[0])
		minY, maxY := min(pa[1], pb[1], pc[1]), max(pa[1], pb[1], pc[1])
		earArea[v] = (maxX - minX + 3) * (maxY - minY + 3)
	}

	clipVert := func(v int) {
		p, q := prev[v], next[v]
		emit(pts[p], pts[v], pts[q], edgeExt[p], edgeExt[v], false)
		unlink(v, false)
		updateVert(p)
		updateVert(q)
		for _, nb := range [2]int{p, q} {
			if m > 3 && alive[nb] && isCollinearExt(nb, crArr[nb]) {
				np, nq := prev[nb], next[nb]
				unlink(nb, true)
				updateVert(np)
				updateVert(nq)
			}
		}
	}

	for v, steps := head, 0; m > 3 && steps < m; {
		p, q := prev[v], next[v]
		if isCollinearExt(v, Cross2D(pts[p], pts[v], pts[q])) {
			unlink(v, true)
			v, steps = p, 0
			continue
		}
		v, steps = q, steps+1
	}

	xDir, yDir, firstX, firstY, xRev, yRev := 0, 0, 0, 0, 0, 0
	allConvex := m > 3
	for v, i := head, 0; i < m; v, i = next[v], i+1 {
		updateVert(v)
		if inReflex[v] {
			allConvex = false
		} else if allConvex {
			pb, pc := pts[v], pts[next[v]]
			stepMonotone(pc[0]-pb[0], &xDir, &firstX, &xRev)
			stepMonotone(pc[1]-pb[1], &yDir, &firstY, &yRev)
		}
	}
	if allConvex {
		if xDir != 0 && firstX != 0 && xDir != firstX {
			xRev++
		}
		if yDir != 0 && firstY != 0 && yDir != firstY {
			yRev++
		}
	}
	skipInsideCheck := allConvex && xRev <= 2 && yRev <= 2

	for guard := m * 3; m > 3 && guard > 0; guard-- {
		if reflexDirty {
			w := 0
			for _, rv := range reflex {
				if alive[rv] && inReflex[rv] {
					reflex[w] = rv
					w++
				}
			}
			reflex, reflexDirty = reflex[:w], false
		}
		clipped := false
		for retry := range 2 {
			for {
				best, bestArea := -1, float32(math.MaxFloat32)
				for v, i := head, 0; i < m; v, i = next[v], i+1 {
					if !blocked[v] && earArea[v] < bestArea {
						best, bestArea = v, earArea[v]
					}
				}
				if best < 0 {
					break
				}
				if !skipInsideCheck {
					p, q := prev[best], next[best]
					pa, pb, pc := pts[p], pts[best], pts[q]
					tb := bbox{min(pa[0], pb[0], pc[0]), min(pa[1], pb[1], pc[1]), max(pa[0], pb[0], pc[0]), max(pa[1], pb[1], pc[1])}
					hasInside := false
					if len(reflex) > 0 {
						for _, rv := range reflex {
							if !alive[rv] || !inReflex[rv] || rv == p || rv == best || rv == q {
								continue
							}
							if pt := pts[rv]; pt != pa && pt != pb && pt != pc && tb.contains(pt) && PointInTriCCW(pt, pa, pb, pc) {
								hasInside = true
								break
							}
						}
					} else {
						for u := next[q]; u != p; u = next[u] {
							if pt := pts[u]; pt != pa && pt != pb && pt != pc && tb.contains(pt) && PointInTriCCW(pt, pa, pb, pc) {
								hasInside = true
								break
							}
						}
					}
					if hasInside {
						blocked[best] = true
						continue
					}
				}
				clipVert(best)
				clipped = true
				break
			}
			if clipped || retry == 1 {
				break
			}
			anyReset := false
			for v, i := head, 0; i < m; v, i = next[v], i+1 {
				if blocked[v] {
					blocked[v], anyReset = false, true
				}
			}
			if !anyReset {
				break
			}
		}
		if !clipped {
			bestRelax, bestCr := head, float32(-math.MaxFloat32)
			for v, i := head, 0; i < m; v, i = next[v], i+1 {
				if crArr[v] > bestCr {
					bestRelax, bestCr = v, crArr[v]
				}
			}
			clipVert(bestRelax)
		}
	}
	sc.reflex = reflex[:0]
	if m == 3 {
		a := head
		b := next[a]
		c := next[b]
		emit(pts[a], pts[b], pts[c], edgeExt[a], edgeExt[b], edgeExt[c])
	}
	return true
}

// TriangulateRings triangulates a set of possibly nested 2D polygon rings
// (handling even-odd and non-zero winding hole classification, hole bridging,
// and ear clipping), invoking emit for each CCW triangle and its exterior-edge flags.
func TriangulateRings(rawRings [][][2]float32, evenOdd bool, emit func(a, b, c [2]float32, e0, e1, e2 bool)) bool {
	if len(rawRings) <= 1 {
		if len(rawRings) == 1 {
			return EarClip(rawRings[0], nil, emit)
		}
		return true
	}
	type ringMeta struct {
		pts           [][2]float32
		area, absArea float64
		box           bbox
	}
	metas := make([]ringMeta, 0, len(rawRings))
	for _, r := range rawRings {
		if len(r) < 3 {
			continue
		}
		if a := RingSignedArea2(r); math.Abs(a) >= 1e-4 {
			metas = append(metas, ringMeta{pts: r, area: a, absArea: math.Abs(a), box: ringBBox(r)})
		}
	}
	if len(metas) <= 1 {
		if len(metas) == 1 {
			return EarClip(metas[0].pts, nil, emit)
		}
		return true
	}

	triAll := func() bool {
		for _, m := range metas {
			EarClip(m.pts, nil, emit)
		}
		return true
	}
	disjoint := true
	for i := 0; i < len(metas) && disjoint; i++ {
		for j := i + 1; j < len(metas); j++ {
			if metas[i].box.overlaps(metas[j].box) {
				disjoint = false
				break
			}
		}
	}
	if disjoint {
		return triAll()
	}
	if !evenOdd {
		posCount, negCount := 0, 0
		for _, m := range metas {
			if m.area > 0 {
				posCount++
			} else {
				negCount++
			}
		}
		if posCount == 0 || negCount == 0 {
			return triAll()
		}
	}

	sort.Slice(metas, func(i, j int) bool { return metas[i].absArea > metas[j].absArea })
	parent, depth, isHole := make([]int, len(metas)), make([]int, len(metas)), make([]bool, len(metas))
	holesByParent := make(map[int][]int)
	for i := range metas {
		parent[i] = -1
		pt := metas[i].pts[0]
		for j := i - 1; j >= 0; j-- {
			if metas[j].box.contains(pt) && PointInRing(pt, metas[j].pts) {
				parent[i], depth[i] = j, depth[j]+1
				break
			}
		}
		if p := parent[i]; p >= 0 {
			if evenOdd {
				isHole[i] = depth[i]%2 == 1
			} else if !isHole[p] && (metas[i].area > 0) != (metas[p].area > 0) {
				isHole[i] = true
			}
			if isHole[i] {
				holesByParent[p] = append(holesByParent[p], i)
			}
		}
	}

	for i := range metas {
		if isHole[i] {
			continue
		}
		holes := holesByParent[i]
		if len(holes) == 0 {
			EarClip(metas[i].pts, nil, emit)
			continue
		}
		outer := metas[i].pts
		if metas[i].area < 0 {
			outer = ReverseRing(outer)
		}
		outerExt := makeAllTrue(len(outer))
		sort.Slice(holes, func(a, b int) bool { return metas[holes[a]].box.maxX > metas[holes[b]].box.maxX })
		for _, hi := range holes {
			outer, outerExt, _ = BridgeHole(outer, outerExt, metas[hi].pts)
		}
		EarClip(outer, outerExt, emit)
	}
	return true
}
