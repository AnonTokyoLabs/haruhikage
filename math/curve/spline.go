package curve

import (
	"encoding/binary"
	"hash/fnv"
	"math"
	"sync"
	"unsafe"
)

// --- Deterministic SplitMix64 PRNG ---

// SplitMix64 applies one step of the SplitMix64 mixing bijector.
func SplitMix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// RandFloat64 maps a 64-bit seed to a deterministic uniform float64 in [0, 1).
func RandFloat64(seed uint64) float64 {
	return float64(SplitMix64(seed)>>11) / (1 << 53)
}

// HashFloat64 hashes seed with FNV-1a and SplitMix64 to produce a deterministic
// uniform float64 in [0, 1).
func HashFloat64(seed string) float64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(seed))
	return RandFloat64(h.Sum64())
}

// --- Cached 3D Arc-Length-Parameterized Catmull-Rom Spline ---

const catmullArcDivisions = 200

type catmullArcEntry struct {
	key     uint64
	lengths [catmullArcDivisions + 1]float64
}

var (
	catmullCacheMu   sync.RWMutex
	catmullCacheMap  = make(map[uint64]*catmullArcEntry, 64)
	catmullCacheRing []uint64
)

func catmullPoint(pts []float32, n int, closed bool, tension, t float64) [3]float64 {
	if n <= 0 {
		return [3]float64{}
	}
	if n == 1 {
		return [3]float64{float64(pts[0]), float64(pts[1]), float64(pts[2])}
	}
	t = Clamp64(t, 0, 1)
	span := float64(n - 1)
	if closed {
		span = float64(n)
	}
	p := span * t
	intPt := int(math.Floor(p))
	w := p - float64(intPt)
	if closed {
		if intPt <= 0 {
			intPt += (int(math.Abs(float64(intPt)))/n + 1) * n
		}
	} else if w == 0 && intPt == n-1 {
		intPt = n - 2
		w = 1
	}

	at := func(i int) [3]float64 {
		idx := ((i % n) + n) % n
		o := idx * 3
		return [3]float64{float64(pts[o]), float64(pts[o+1]), float64(pts[o+2])}
	}
	p0 := at(intPt - 1)
	p1 := at(intPt)
	p2 := at(intPt + 1)
	p3 := at(intPt + 2)
	if !closed && intPt == 0 {
		p0 = [3]float64{2*p1[0] - p2[0], 2*p1[1] - p2[1], 2*p1[2] - p2[2]}
	}
	if !closed && intPt+2 >= n {
		p3 = [3]float64{2*p2[0] - p1[0], 2*p2[1] - p1[1], 2*p2[2] - p1[2]}
	}
	w2 := w * w
	w3 := w2 * w
	eval := func(v0, v1, v2, v3 float64) float64 {
		m0 := (v2 - v0) * tension
		m1 := (v3 - v1) * tension
		return (2*v1-2*v2+m0+m1)*w3 + (-3*v1+3*v2-2*m0-m1)*w2 + m0*w + v1
	}
	return [3]float64{
		eval(p0[0], p1[0], p2[0], p3[0]),
		eval(p0[1], p1[1], p2[1], p3[1]),
		eval(p0[2], p1[2], p2[2], p3[2]),
	}
}

func getCatmullArcLengths(pts []float32, closed bool, tension float32) *catmullArcEntry {
	h := fnv.New64a()
	var hdr [8]byte
	if closed {
		hdr[0] = 1
	}
	binary.LittleEndian.PutUint32(hdr[4:], math.Float32bits(tension))
	_, _ = h.Write(hdr[:])
	if len(pts) > 0 {
		_, _ = h.Write(unsafe.Slice((*byte)(unsafe.Pointer(&pts[0])), len(pts)*4))
	}
	key := h.Sum64()

	catmullCacheMu.RLock()
	if e, ok := catmullCacheMap[key]; ok {
		catmullCacheMu.RUnlock()
		return e
	}
	catmullCacheMu.RUnlock()

	n := len(pts) / 3
	entry := &catmullArcEntry{key: key}
	last := catmullPoint(pts, n, closed, float64(tension), 0)
	sum := 0.0
	entry.lengths[0] = 0
	for p := 1; p <= catmullArcDivisions; p++ {
		cur := catmullPoint(pts, n, closed, float64(tension), float64(p)/float64(catmullArcDivisions))
		dx, dy, dz := cur[0]-last[0], cur[1]-last[1], cur[2]-last[2]
		sum += math.Sqrt(dx*dx + dy*dy + dz*dz)
		entry.lengths[p] = sum
		last = cur
	}

	catmullCacheMu.Lock()
	if len(catmullCacheRing) >= 128 {
		evict := catmullCacheRing[0]
		catmullCacheRing = catmullCacheRing[1:]
		delete(catmullCacheMap, evict)
	}
	catmullCacheMap[key] = entry
	catmullCacheRing = append(catmullCacheRing, key)
	catmullCacheMu.Unlock()
	return entry
}

// EvalCatmullRom3D evaluates an arc-length-parameterized position, normalized
// tangent, and total length on a 3D Catmull-Rom spline with a cached 200-step LUT.
func EvalCatmullRom3D(pts []float32, closed bool, tension, u float32) (pos, tangent [3]float32, totalLen float32) {
	n := len(pts) / 3
	if n <= 0 {
		return [3]float32{}, [3]float32{0, 0, -1}, 0
	}
	if n == 1 {
		return [3]float32{pts[0], pts[1], pts[2]}, [3]float32{0, 0, -1}, 0
	}
	entry := getCatmullArcLengths(pts, closed, tension)
	lens := &entry.lengths
	total := lens[catmullArcDivisions]
	target := Clamp64(float64(u), 0, 1) * total

	lo, hi := 0, catmullArcDivisions
	for lo <= hi {
		mid := (lo + hi) >> 1
		if lens[mid] < target {
			lo = mid + 1
		} else if lens[mid] > target {
			hi = mid - 1
		} else {
			hi = mid
			break
		}
	}
	idx := max(0, min(catmullArcDivisions-1, hi))
	segLen := lens[idx+1] - lens[idx]
	frac := 0.0
	if segLen > 1e-9 {
		frac = (target - lens[idx]) / segLen
	}
	t := (float64(idx) + frac) / float64(catmullArcDivisions)

	p := catmullPoint(pts, n, closed, float64(tension), t)
	const d = 1e-4
	p1 := catmullPoint(pts, n, closed, float64(tension), math.Max(0, t-d))
	p2 := catmullPoint(pts, n, closed, float64(tension), math.Min(1, t+d))
	tx, ty, tz := p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]
	tl := math.Sqrt(tx*tx + ty*ty + tz*tz)
	if tl < 1e-9 {
		tangent = [3]float32{0, 1, 0}
	} else {
		tangent = [3]float32{float32(tx / tl), float32(ty / tl), float32(tz / tl)}
	}
	return [3]float32{float32(p[0]), float32(p[1]), float32(p[2])}, tangent, float32(total)
}
