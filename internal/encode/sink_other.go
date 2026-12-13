//go:build !(darwin && !ios) && !windows && !(linux && !android && (amd64 || arm64))

package encode

import (
	"errors"
	"fmt"
)

// NewSystemSink returns an unsupported error on platforms without a native
// media encoding backend.
func NewSystemSink(spec Spec, gpuFrames any) (Sink, error) {
	return nil, fmt.Errorf("haruhikage: %w: no video encoder on this system: encode with Options{Encoder: haruhikage.FFmpeg}", errors.ErrUnsupported)
}
