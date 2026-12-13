package haruhikage

import (
	"runtime"
	"sync"
)

// accumulator sums the pixels of a frame's motion blur samples, on all
// cores, and returns their mean.
type accumulator struct {
	sum []uint16
	out []byte
}

// parts runs fn on n bytes in a band per core, of whole pixels.
func parts(n int, fn func(from, to int)) {
	workers := max(1, min(runtime.GOMAXPROCS(0), n/(1<<16)))
	var wg sync.WaitGroup
	pixels := n / 4
	for k := range workers {
		from, to := 4*(pixels*k/workers), 4*(pixels*(k+1)/workers)
		wg.Add(1)
		go func() {
			defer wg.Done()
			fn(from, to)
		}()
	}
	wg.Wait()
}

// add adds a sample's pixels; first starts a new sum.
func (a *accumulator) add(pix []byte, first bool) {
	if len(a.sum) != len(pix) {
		a.sum = make([]uint16, len(pix))
		first = true
	}
	parts(len(pix), func(from, to int) {
		sum, src := a.sum[from:to], pix[from:to]
		n := len(src)
		if first {
			i := 0
			for ; i+8 <= n; i += 8 {
				s := src[i : i+8 : i+8]
				d := sum[i : i+8 : i+8]
				d[0] = uint16(s[0])
				d[1] = uint16(s[1])
				d[2] = uint16(s[2])
				d[3] = uint16(s[3])
				d[4] = uint16(s[4])
				d[5] = uint16(s[5])
				d[6] = uint16(s[6])
				d[7] = uint16(s[7])
			}
			for ; i < n; i++ {
				sum[i] = uint16(src[i])
			}
			return
		}
		i := 0
		for ; i+8 <= n; i += 8 {
			s := src[i : i+8 : i+8]
			d := sum[i : i+8 : i+8]
			d[0] += uint16(s[0])
			d[1] += uint16(s[1])
			d[2] += uint16(s[2])
			d[3] += uint16(s[3])
			d[4] += uint16(s[4])
			d[5] += uint16(s[5])
			d[6] += uint16(s[6])
			d[7] += uint16(s[7])
		}
		for ; i < n; i++ {
			sum[i] += uint16(src[i])
		}
	})
}

// mean returns the mean of the n samples added, rounded: premultiplied
// pixels average as the light of the shutter's time does.
func (a *accumulator) mean(n int) []byte {
	if len(a.out) != len(a.sum) {
		a.out = make([]byte, len(a.sum))
	}
	half := uint32(n / 2)
	// Exact reciprocal multiplication for all 1 <= n <= 64 and sum <= 255*n:
	// (q * ceil(2^20 / n)) >> 20 == q / n (error < (16352*63)/(64*2^20) < 1/64).
	mul := uint32(((1 << 20) + n - 1) / n)
	parts(len(a.sum), func(from, to int) {
		sum := a.sum[from:to]
		out := a.out[from:to]
		m := len(sum)
		i := 0
		for ; i+8 <= m; i += 8 {
			s := sum[i : i+8 : i+8]
			o := out[i : i+8 : i+8]
			o[0] = byte(((uint32(s[0]) + half) * mul) >> 20)
			o[1] = byte(((uint32(s[1]) + half) * mul) >> 20)
			o[2] = byte(((uint32(s[2]) + half) * mul) >> 20)
			o[3] = byte(((uint32(s[3]) + half) * mul) >> 20)
			o[4] = byte(((uint32(s[4]) + half) * mul) >> 20)
			o[5] = byte(((uint32(s[5]) + half) * mul) >> 20)
			o[6] = byte(((uint32(s[6]) + half) * mul) >> 20)
			o[7] = byte(((uint32(s[7]) + half) * mul) >> 20)
		}
		for ; i < m; i++ {
			out[i] = byte(((uint32(sum[i]) + half) * mul) >> 20)
		}
	})
	return a.out
}
