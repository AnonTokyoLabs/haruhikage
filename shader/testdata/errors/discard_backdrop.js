// want-err: cannot combine discard() with backdrop sampling
const s = shader((pos, ctx) => {
  const bg = ctx.backdrop.sample(pos);
  if (bg.a < 0.1) discard();
  return bg;
});
