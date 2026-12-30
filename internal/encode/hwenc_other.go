//go:build !windows

package encode

// HardwareEncoderEngines returns 0 on platforms where hardware encoder engine
// count probing is not implemented.
func HardwareEncoderEngines() int { return 0 }
