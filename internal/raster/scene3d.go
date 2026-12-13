package raster

import (
	"math"

	"github.com/AnonTokyoLabs/haruhikage/internal/scene"
	"github.com/AnonTokyoLabs/haruhikage/math/lin"
)

// renderScene3DCPU provides a lightweight deterministic CPU software z-buffer
// fallback for Scene3D canvases when running without a GPU.
func renderScene3DCPU(c *scene.Image) {
	s3 := c.Scene3D
	w, h := c.W, c.H
	if w <= 0 || h <= 0 {
		return
	}
	if len(c.Pix) != 4*w*h {
		c.Pix = make([]byte, 4*w*h)
	}

	ca := clamp01(s3.ClearColor[3])
	cr, cg, cb, cba := to8(clamp01(s3.ClearColor[0])*ca), to8(clamp01(s3.ClearColor[1])*ca), to8(clamp01(s3.ClearColor[2])*ca), to8(ca)
	for i := 0; i < len(c.Pix); i += 4 {
		c.Pix[i], c.Pix[i+1], c.Pix[i+2], c.Pix[i+3] = cr, cg, cb, cba
	}
	if len(s3.Draws) == 0 {
		c.PixVersion = c.Version()
		return
	}

	zbuf := make([]float32, w*h)
	for i := range zbuf {
		zbuf[i] = 1.0
	}

	proj := s3.Camera.Proj
	if s3.Camera.GLDepth {
		proj = scene.RemapGLToZO(proj)
	}
	vp := scene.MulMat4Col(proj, s3.Camera.View)

	lightDir := [3]float32{0.4, 0.7, 0.55}
	if s3.Lights.DirCount > 0 {
		lightDir = norm3(s3.Lights.DirLights[0].Dir)
	}

	for di := range s3.Draws {
		d := &s3.Draws[di]
		if d.Mesh == nil || len(d.Mesh.Vertices) == 0 || d.Material.Kind == scene.MaterialEdge {
			continue
		}
		start, count := scene.DrawIndexRange(d)
		if count < 3 {
			continue
		}
		verts := d.Mesh.Vertices
		idxs := d.Mesh.Indices[start : start+count]
		for ii := range d.Instances {
			inst := &d.Instances[ii]
			mvp := scene.MulMat4Col(vp, inst.World)

			r0 := d.Material.Color[0] * inst.Color[0]
			g0 := d.Material.Color[1] * inst.Color[1]
			b0 := d.Material.Color[2] * inst.Color[2]
			a0 := clamp01(d.Material.Color[3] * inst.Color[3])

			for t := 0; t+2 < len(idxs); t += 3 {
				i0, i1, i2 := idxs[t], idxs[t+1], idxs[t+2]
				if int(i0) >= len(verts) || int(i1) >= len(verts) || int(i2) >= len(verts) {
					continue
				}
				c0 := mulMat4Vec4(mvp, [4]float32{verts[i0].Pos[0], verts[i0].Pos[1], verts[i0].Pos[2], 1})
				c1 := mulMat4Vec4(mvp, [4]float32{verts[i1].Pos[0], verts[i1].Pos[1], verts[i1].Pos[2], 1})
				c2 := mulMat4Vec4(mvp, [4]float32{verts[i2].Pos[0], verts[i2].Pos[1], verts[i2].Pos[2], 1})
				if c0[3] <= 1e-4 || c1[3] <= 1e-4 || c2[3] <= 1e-4 {
					continue
				}
				p0 := [3]float32{(c0[0]/c0[3]*0.5 + 0.5) * float32(w), (0.5 - c0[1]/c0[3]*0.5) * float32(h), c0[2] / c0[3]}
				p1 := [3]float32{(c1[0]/c1[3]*0.5 + 0.5) * float32(w), (0.5 - c1[1]/c1[3]*0.5) * float32(h), c1[2] / c1[3]}
				p2 := [3]float32{(c2[0]/c2[3]*0.5 + 0.5) * float32(w), (0.5 - c2[1]/c2[3]*0.5) * float32(h), c2[2] / c2[3]}

				area := (p1[0]-p0[0])*(p2[1]-p0[1]) - (p1[1]-p0[1])*(p2[0]-p0[0])
				if d.Material.Side == scene.SideFront && area > 0 || d.Material.Side == scene.SideBack && area < 0 || math.Abs(float64(area)) < 1e-5 {
					continue
				}

				shade := float32(1.0)
				if d.Material.Kind != scene.MaterialBasic {
					n := norm3([3]float32{
						verts[i0].Normal[0] + verts[i1].Normal[0] + verts[i2].Normal[0],
						verts[i0].Normal[1] + verts[i1].Normal[1] + verts[i2].Normal[1],
						verts[i0].Normal[2] + verts[i1].Normal[2] + verts[i2].Normal[2],
					})
					shade = 0.25 + 0.75*max(n[0]*lightDir[0]+n[1]*lightDir[1]+n[2]*lightDir[2], 0)
				}
				sr := to8(toSRGB(clamp01(r0*shade+d.Material.Emissive[0]*d.Material.Emissive[3])) * a0)
				sg := to8(toSRGB(clamp01(g0*shade+d.Material.Emissive[1]*d.Material.Emissive[3])) * a0)
				sb := to8(toSRGB(clamp01(b0*shade+d.Material.Emissive[2]*d.Material.Emissive[3])) * a0)
				sa := to8(a0)
				invA := uint32(255 - sa)

				minX := max(int(math.Floor(float64(min(p0[0], min(p1[0], p2[0]))))), 0)
				maxX := min(int(math.Ceil(float64(max(p0[0], max(p1[0], p2[0]))))), w-1)
				minY := max(int(math.Floor(float64(min(p0[1], min(p1[1], p2[1]))))), 0)
				maxY := min(int(math.Ceil(float64(max(p0[1], max(p1[1], p2[1]))))), h-1)
				invArea := 1.0 / area

				for py := minY; py <= maxY; py++ {
					fy := float32(py) + 0.5
					for px := minX; px <= maxX; px++ {
						fx := float32(px) + 0.5
						w0 := ((p1[0]-fx)*(p2[1]-fy) - (p1[1]-fy)*(p2[0]-fx)) * invArea
						w1 := ((p2[0]-fx)*(p0[1]-fy) - (p2[1]-fy)*(p0[0]-fx)) * invArea
						w2 := 1.0 - w0 - w1
						if w0 < 0 || w1 < 0 || w2 < 0 {
							continue
						}
						z := w0*p0[2] + w1*p1[2] + w2*p2[2]
						if z < 0 || z > 1 {
							continue
						}
						idx := py*w + px
						if d.Material.DepthTest && z > zbuf[idx] {
							continue
						}
						if d.Material.DepthWrite {
							zbuf[idx] = z
						}
						off := idx * 4
						if sa == 255 {
							c.Pix[off], c.Pix[off+1], c.Pix[off+2], c.Pix[off+3] = sr, sg, sb, sa
						} else {
							c.Pix[off] = over(sr, c.Pix[off], invA)
							c.Pix[off+1] = over(sg, c.Pix[off+1], invA)
							c.Pix[off+2] = over(sb, c.Pix[off+2], invA)
							c.Pix[off+3] = over(sa, c.Pix[off+3], invA)
						}
					}
				}
			}
		}
	}
	c.PixVersion = c.Version()
}

func mulMat4Vec4(m [16]float32, v [4]float32) [4]float32 { return lin.Mat4(m).MulVec4(v) }
func norm3(v [3]float32) [3]float32                      { return lin.Vec3(v).Norm() }
