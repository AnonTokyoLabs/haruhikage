// want-err: inconsistent return types
function badRet(x) {
  "use gpu";
  if (x > 0.0) return 1.0;
  return vec2(x, 0.0);
}
const s = shader((pos) => vec4(badRet(pos.x), 0.0, 0.0, 1.0));
