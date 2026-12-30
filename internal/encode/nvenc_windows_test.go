//go:build windows

package encode

import "testing"

func TestHardwareEncoderEngines(t *testing.T) {
	n := HardwareEncoderEngines()
	t.Logf("HardwareEncoderEngines() = %d", n)
	if n < 0 || n > 16 {
		t.Fatalf("unexpected HardwareEncoderEngines() = %d", n)
	}
}
