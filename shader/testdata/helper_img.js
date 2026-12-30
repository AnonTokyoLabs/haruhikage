export function sampleTex(p) {
  "use gpu";
  return tex.sample(p);
}
export const s = shader((pos) => sampleTex(pos));
