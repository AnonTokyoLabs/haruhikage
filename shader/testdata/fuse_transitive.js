export function inner(c) {
  "use gpu";
  return c.mul(gain);
}
export function outer(c) {
  "use gpu";
  return inner(c);
}
export function comptimeScale(c) {
  "use gpu";
  return c.mul(factor);
}
export const s0 = shader.color((_p, c) => vec4(outer(comptimeScale(c.rgb)), c.a));
export const s1 = shader.color((_p, c) => vec4(outer(comptimeScale(c.rgb)), c.a));
