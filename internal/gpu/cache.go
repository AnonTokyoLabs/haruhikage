package gpu

import (
	"cmp"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

type bcEntry struct {
	once sync.Once
	code []byte
	err  error
}

// BytecodeCache caches compiled shader bytecode (DXBC or SPIR-V) in memory
// (single-flight per key) and atomically on disk with LRU eviction by file count
// and/or total byte budget.
type BytecodeCache struct {
	dirOnce  sync.Once
	dir      string
	subdir   string
	ext      string
	maxFiles int
	maxBytes int64
	validate func([]byte) bool

	mu      sync.Mutex
	entries map[string]*bcEntry
}

// NewBytecodeCache creates a process-wide bytecode cache stored under
// UserCacheDir()/haruhikage/<subdir> with filename extension ext (e.g. ".dxbc").
// When maxFiles <= 0 and maxBytes <= 0, defaults to 512 files.
func NewBytecodeCache(subdir, ext string, maxFiles int, maxBytes int64, validate func([]byte) bool) *BytecodeCache {
	if maxFiles <= 0 && maxBytes <= 0 {
		maxFiles = 512
	}
	return &BytecodeCache{
		subdir:   subdir,
		ext:      ext,
		maxFiles: maxFiles,
		maxBytes: maxBytes,
		validate: validate,
		entries:  map[string]*bcEntry{},
	}
}

// NewBytecodeCacheAt creates a bytecode cache rooted at an explicit directory
// (useful in tests).
func NewBytecodeCacheAt(dir, ext string, maxFiles int, maxBytes int64, validate func([]byte) bool) *BytecodeCache {
	c := NewBytecodeCache("", ext, maxFiles, maxBytes, validate)
	c.dir = dir
	c.dirOnce.Do(func() {})
	return c
}

// Prune enforces the cache's maxFiles and maxBytes limits on its cache directory.
func (c *BytecodeCache) Prune() {
	if dir := c.cacheDir(); dir != "" {
		c.pruneDir(dir)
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
			path = filepath.Join(dir, SourceSum(key)+c.ext)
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
	if err != nil {
		return
	}
	type item struct {
		name string
		size int64
		mod  time.Time
	}
	files := make([]item, 0, len(entries))
	var totalBytes int64
	for _, de := range entries {
		if de.IsDir() || (c.ext != "" && !strings.HasSuffix(de.Name(), c.ext)) {
			continue
		}
		if fi, err := de.Info(); err == nil && fi.Mode().IsRegular() {
			files = append(files, item{name: de.Name(), size: fi.Size(), mod: fi.ModTime()})
			totalBytes += fi.Size()
		}
	}
	needFiles := c.maxFiles > 0 && len(files) > c.maxFiles
	needBytes := c.maxBytes > 0 && totalBytes > c.maxBytes
	if !needFiles && !needBytes {
		return
	}
	slices.SortFunc(files, func(a, b item) int {
		return cmp.Compare(a.mod.UnixNano(), b.mod.UnixNano())
	})
	remaining := len(files)
	for _, f := range files {
		if (c.maxFiles <= 0 || remaining <= c.maxFiles) && (c.maxBytes <= 0 || totalBytes <= c.maxBytes) {
			break
		}
		if os.Remove(filepath.Join(dir, f.name)) == nil {
			remaining--
			totalBytes -= f.size
		}
	}
}
