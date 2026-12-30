//go:build linux

package encode

import (
	"io"
	"os"
	"syscall"
)

const linuxFSetPipeSz = 1031

// enlargePipe increases the Linux stdin pipe buffer to 1 MiB (best-effort) so
// buffered rawvideo writes do not split across 16x 64 KiB pipe fills.
func enlargePipe(w io.WriteCloser) {
	if f, ok := w.(*os.File); ok {
		_, _, _ = syscall.Syscall(syscall.SYS_FCNTL, f.Fd(), linuxFSetPipeSz, 1<<20)
	}
}
