//go:build windows

package d3d11

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
)

const testEffect = "float4 effect(float2 p, Effect e) { return float4(e.p0.rgb, 1); }\n"

// TestEffectCache checks that an effect's code compiles once for all its
// users, as CompileEffect compiles it, and that a later launch reads it
// from the disk.
func TestEffectCache(t *testing.T) {
	want, err := CompileEffect(testEffect)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	compileFn := func(c *gpu.BytecodeCache) ([]byte, error) {
		full := EffectSource(testEffect)
		return c.GetOrCompile(effectFlags+full, func() ([]byte, error) {
			return compile(full, "effectps", "ps_4_0")
		})
	}
	c := gpu.NewBytecodeCacheAt(dir, ".dxbc", 0, effectCacheSize, validDXBC)
	got, err := compileFn(c)
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("code: %d bytes, %v; want %d bytes", len(got), err, len(want))
	}
	if again, _ := compileFn(c); &again[0] != &got[0] {
		t.Error("the code compiled again")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.dxbc"))
	if len(files) != 1 {
		t.Fatalf("files kept: %v", files)
	}
	// A file that is not whole compiles again.
	os.WriteFile(files[0], want[:len(want)/2], 0o644)
	c2 := gpu.NewBytecodeCacheAt(dir, ".dxbc", 0, effectCacheSize, validDXBC)
	if got, _ := compileFn(c2); !bytes.Equal(got, want) {
		t.Error("a broken file was read")
	}
	// The next launch reads the file.
	marked := append([]byte(nil), want...)
	marked[len(marked)-1] ^= 1
	os.WriteFile(files[0], marked, 0o644)
	c3 := gpu.NewBytecodeCacheAt(dir, ".dxbc", 0, effectCacheSize, validDXBC)
	if got, _ := compileFn(c3); !bytes.Equal(got, marked) {
		t.Error("the file was not read")
	}
}

// TestTrimEffectCache checks that the cache removes the files least
// recently used beyond its size.
func TestTrimEffectCache(t *testing.T) {
	dir := t.TempDir()
	big := make([]byte, effectCacheSize/2)
	for i, name := range []string{"a.dxbc", "b.dxbc", "c.dxbc"} {
		path := filepath.Join(dir, name)
		os.WriteFile(path, big, 0o644)
		at := time.Unix(int64(1000*(3-i)), 0) // a is the newest
		os.Chtimes(path, at, at)
	}
	gpu.NewBytecodeCacheAt(dir, ".dxbc", 0, effectCacheSize, validDXBC).Prune()
	for name, kept := range map[string]bool{"a.dxbc": true, "b.dxbc": true, "c.dxbc": false} {
		if _, err := os.Stat(filepath.Join(dir, name)); (err == nil) != kept {
			t.Errorf("%s: kept %v, want %v", name, err == nil, kept)
		}
	}
}
