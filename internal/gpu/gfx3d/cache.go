package gfx3d

import (
	"cmp"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/AnonTokyoLabs/haruhikage/internal/gpu"
)

const maxDiskCacheFiles = 512

type bcEntry struct {
	once sync.Once
	code []byte
	err  error
}

// BytecodeCache caches compiled shader bytecode (DXBC or SPIR-V) in memory
// (single-flight per key) and atomically on disk with LRU eviction.
type BytecodeCache struct {
	dirOnce  sync.Once
	dir      string
	subdir   string
	ext      string
	validate func([]byte) bool

	mu      sync.Mutex
	entries map[string]*bcEntry
}

// NewBytecodeCache creates a process-wide bytecode cache stored under
// UserCacheDir()/haruhikage/<subdir> with filename extension ext (e.g. ".dxbc").
func NewBytecodeCache(subdir, ext string, validate func([]byte) bool) *BytecodeCache {
	return &BytecodeCache{
		subdir:   subdir,
		ext:      ext,
		validate: validate,
		entries:  map[string]*bcEntry{},
	}
}

func (c *BytecodeCache) cacheDir() string {
	c.dirOnce.Do(func() {
		if base, err := os.UserCacheDir(); err == nil && base != "" {
			c.dir = filepath.Join(base, "haruhikage", c.subdir)
		}
	})
	return c.dir
}

// GetOrCompile returns cached bytecode for key or invokes compile once.
func (c *BytecodeCache) GetOrCompile(key string, compile func() ([]byte, error)) ([]byte, error) {
	c.mu.Lock()
	e := c.entries[key]
	if e == nil {
		e = &bcEntry{}
		c.entries[key] = e
	}
	c.mu.Unlock()

	e.once.Do(func() {
		dir := c.cacheDir()
		var path string
		if dir != "" {
			path = filepath.Join(dir, gpu.SourceSum(key)+c.ext)
			if b, err := os.ReadFile(path); err == nil && (c.validate == nil || c.validate(b)) {
				now := time.Now()
				_ = os.Chtimes(path, now, now)
				e.code = b
				return
			}
		}
		code, err := compile()
		if err != nil {
			e.err = err
			return
		}
		e.code = code
		if path != "" {
			c.saveAtomic(dir, path, code)
		}
	})
	return e.code, e.err
}

func (c *BytecodeCache) saveAtomic(dir, path string, code []byte) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	f, err := os.CreateTemp(dir, "tmp-*")
	if err != nil {
		return
	}
	tmp := f.Name()
	_, werr := f.Write(code)
	cerr := f.Close()
	if werr != nil || cerr != nil {
		_ = os.Remove(tmp)
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return
	}
	c.pruneDir(dir)
}

func (c *BytecodeCache) pruneDir(dir string) {
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) <= maxDiskCacheFiles {
		return
	}
	type item struct {
		name string
		mod  time.Time
	}
	files := make([]item, 0, len(entries))
	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), c.ext) {
			continue
		}
		if fi, err := de.Info(); err == nil {
			files = append(files, item{name: de.Name(), mod: fi.ModTime()})
		}
	}
	if len(files) <= maxDiskCacheFiles {
		return
	}
	slices.SortFunc(files, func(a, b item) int {
		return cmp.Compare(a.mod.UnixNano(), b.mod.UnixNano())
	})
	for _, f := range files[:len(files)-maxDiskCacheFiles] {
		_ = os.Remove(filepath.Join(dir, f.name))
	}
}

// Sweep removes every map entry for which drop returns true, calling free first.
func Sweep[K comparable, V any](m map[K]V, drop func(V) bool, free func(V)) {
	for k, v := range m {
		if drop(v) {
			free(v)
			delete(m, k)
		}
	}
}
