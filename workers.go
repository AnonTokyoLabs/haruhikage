package haruhikage

import (
	"context"
	"runtime"
	"sync"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/encode"
)

const maxAutoWorkers = 4

func (o Options) workers(_ Composition, frames int) int {
	n := o.Workers
	if n <= 0 {
		n = min(runtime.GOMAXPROCS(0)/2, maxAutoWorkers)
	}
	return max(min(n, frames), 1)
}

type worker struct {
	done chan drawn
	free chan struct{}
}

type drawn struct {
	pix  []byte
	name string
	err  error
}

// runWorkers renders frames [from, to) across n parallel workers.
// Because Composition.Draw is stateless, worker k builds and renders ONLY its
// assigned frames (from+k, from+k+n, ...) with zero wasted preroll.
func runWorkers(ctx context.Context, comp Composition, o Options, from, to, n int, open func(*session, drawer) (encode.Sink, error)) (err error) {
	out, err := open(nil, nil)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			out.Abort()
		}
	}()
	stop := make(chan struct{})
	var wg sync.WaitGroup
	ws := make([]*worker, n)
	for k := range ws {
		w := &worker{done: make(chan drawn, 1), free: make(chan struct{}, 1)}
		w.free <- struct{}{}
		ws[k] = w
		wg.Go(func() { w.run(comp, o.Renderer, from+k, to, n, stop) })
	}
	defer func() {
		close(stop)
		wg.Wait()
	}()
	start := time.Now()
	for i := from; i < to; i++ {
		w := ws[(i-from)%n]
		var f drawn
		select {
		case f = <-w.done:
		case <-ctx.Done():
			return ctx.Err()
		}
		if f.err != nil {
			return f.err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := out.Frame(i, f.pix); err != nil {
			return err
		}
		w.free <- struct{}{}
		if o.Progress != nil {
			o.Progress(Progress{Frame: i, Done: i - from + 1, Frames: to - from, Elapsed: time.Since(start), Renderer: f.name})
		}
	}
	return out.Close()
}

func (w *worker) run(comp Composition, r Renderer, first, to, step int, stop <-chan struct{}) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	send := func(f drawn) bool {
		select {
		case w.done <- f:
			return true
		case <-stop:
			return false
		}
	}
	raw, err := newDrawer(r, comp.Width, comp.Height)
	if err != nil {
		send(drawn{err: err})
		return
	}
	defer raw.release()
	s := newSession(comp, isAcceleratedDrawer(raw))
	s.track = true
	defer s.close()
	d := &kept{drawer: raw}
	samples, _ := comp.MotionBlur.shutter()

	for i := first; i < to; i += step {
		select {
		case <-w.free:
		case <-stop:
			return
		}
		var pix []byte
		if samples > 1 {
			pix, err = s.blurred(i, d)
		} else {
			sc := s.build(i)
			if err = s.drawn(d, sc); err == nil {
				pix, err = d.pixels()
			}
		}
		if !send(drawn{pix: pix, name: d.name(), err: err}) || err != nil {
			return
		}
	}
	select {
	case <-w.free:
	case <-stop:
	}
}
