//go:build !linux

package encode

import "io"

func enlargePipe(io.WriteCloser) {}
