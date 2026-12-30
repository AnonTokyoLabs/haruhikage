export function unpremul(c) {
  "use gpu";
  if (c.a <= 0.0001) return vec3(0.0);
  return c.rgb.div(c.a);
}

export function premul(rgb, a) {
  "use gpu";
  return vec4(clamp(rgb, 0.0, 1.0).mul(a), clamp(a, 0.0, 1.0));
}

export function layerStage(intensity) {
  return shader.layer((pos, layer) => {
    const c = layer.sample(pos);
    return premul(unpremul(c).mul(intensity), c.a);
  });
}

export function colorBright(amt) {
  return shader.color((_p, c) => premul(unpremul(c).mul(amt), c.a));
}

export function colorContrast(amt) {
  return shader.color((_p, c) => premul(unpremul(c).sub(0.5).mul(amt).add(0.5), c.a));
}

export function distortStage(amp) {
  return shader.distort((pos) => pos.add(vec2(amp, 0.0)));
}
