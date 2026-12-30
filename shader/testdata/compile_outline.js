const TAPS = 4;
const DIRS = [vec2(1, 0), vec2(0, 1), vec2(-1, 0), vec2(0, -1)];

export function ringTap(src, pos, r) {
  "use gpu";
  let acc = vec4(0.0);
  for (let i = 0; i < TAPS; i++) {
    acc = acc.add(src.sample(pos.add(DIRS[i].mul(r))));
  }
  return acc.div(4.0);
}

export function outline(w, color) {
  return shader.layer((pos, layer) => {
    const src = layer.sample(pos);
    const blur = ringTap(layer, pos, w);
    const ring = clamp(blur.a - src.a, 0.0, 1.0) * color.a;
    return src.add(vec4(color.rgb.mul(ring), ring).mul(1.0 - src.a));
  }).padding(w + 2);
}
