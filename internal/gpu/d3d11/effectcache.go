//go:build windows

package d3d11

import (
	"encoding/binary"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
)

const (
	effectFlags     = "ps_4_0 effectps O3 IEEE\n"
	effectCacheSize = 32 << 20
)

var (
	sharedEffectCode atomic.Pointer[func(src string) ([]byte, error)]
	effectBytecode   = gpu.NewBytecodeCache("ShaderCache", ".dxbc", 0, effectCacheSize, validDXBC)
	effectPrecompile struct {
		once    sync.Once
		sem     chan struct{}
		running sync.WaitGroup
	}
)

// PrecompileEffect starts compiling the pixel shader of an effect whose shader
// is src on a background goroutine, caching bytecode in memory and on disk so
// renderers share it without compiling on first draw.
func PrecompileEffect(src string) {
	effectPrecompile.once.Do(func() {
		effectPrecompile.sem = make(chan struct{}, max(1, runtime.NumCPU()-1))
		fn := compileCachedEffect
		sharedEffectCode.Store(&fn)
	})
	effectPrecompile.running.Go(func() {
		effectPrecompile.sem <- struct{}{}
		defer func() { <-effectPrecompile.sem }()
		_, _ = compileCachedEffect(src)
	})
}

// WaitPrecompiles waits for background PrecompileEffect goroutines to finish.
func WaitPrecompiles() { effectPrecompile.running.Wait() }

func compileCachedEffect(src string) ([]byte, error) {
	full := EffectSource(src)
	return effectBytecode.GetOrCompile(effectFlags+full, func() ([]byte, error) {
		return compile(full, "effectps", "ps_4_0")
	})
}

func compileEffectCode(src string) ([]byte, error) {
	if f := sharedEffectCode.Load(); f != nil {
		return (*f)(src)
	}
	return CompileEffect(src)
}

// validDXBC reports whether b looks like whole DXBC bytecode: its magic,
// and the size its header gives. Direct3D checks its checksum.
func validDXBC(b []byte) bool {
	return len(b) >= 32 && string(b[:4]) == "DXBC" && int(binary.LittleEndian.Uint32(b[24:])) == len(b)
}
