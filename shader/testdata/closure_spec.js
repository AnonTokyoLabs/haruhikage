function makeTint(c) {
  return (x) => {
    "use gpu";
    return c.mul(x);
  };
}
const s = shader((pos, ctx) => {
  return vec4(tintA(0.5).add(tintB(0.5)), 1.0);
});
