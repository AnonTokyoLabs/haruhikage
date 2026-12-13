//go:build linux && !android && (amd64 || arm64)

package vulkan

import (
	"unsafe"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
)

// output is where a window's renderer shows its frames: DMA-BUFs or memory.
type output interface {
	// frame draws s and shows it.
	frame(s *scene.Scene) error
	// wide reports whether it takes frames of RGBA16Float.
	wide() bool
	// trim frees what it holds but what shows.
	trim()
	release()
	// name says what it is, for FrameInfo.
	name() string
}

const (
	queueFamilyExternal = ^uint32(0) - 1
	queueFamilyForeign  = ^uint32(0) - 2
)

// share records the queue-ownership barrier giving a shared DMA-BUF image to
// an external consumer after a frame drew it, or taking it back before the next.
func (r *Renderer) share(im *vkImage, give bool) {
	other := queueFamilyExternal
	if r.d.foreign {
		other = queueFamilyForeign
	}
	b := &r.scratch.barrier
	*b = imageMemoryBarrier{sType: stImageMemoryBarrier, image: im.img, subresourceRange: subresourceRange{aspect: aspectColor, levels: 1, layers: 1}}
	src, dst := uintptr(stageAll), uintptr(stageAll)
	if give {
		b.src = accessMemoryWrite
		b.oldLayout, b.newLayout = im.layout, layoutGeneral
		b.srcFamily, b.dstFamily = r.d.family, other
		dst = stageBottom
		im.layout = layoutGeneral
	} else {
		b.dst = accessMemoryRead | accessMemoryWrite
		b.oldLayout, b.newLayout = layoutGeneral, layoutColor
		b.srcFamily, b.dstFamily = other, r.d.family
		src = stageTop
		im.layout = layoutColor
	}
	call(r.d.vk.cmdPipelineBarrier, r.cb, src, dst, 0, 0, 0, 0, 0, 1, uintptr(unsafe.Pointer(b)))
}
