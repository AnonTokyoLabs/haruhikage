export const frag = shader((pos, { size, dst }, customDst) => {
  const safe = pos.x == 0.0 ? 0.0 : 1.0 / pos.x;
  const fast = pos.x > 0.5 ? 1.0 : 0.0;
  return vec4(pos.div(size), safe + fast, customDst.a + dst.a);
});
