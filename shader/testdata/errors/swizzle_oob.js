// want-err: swizzle "z" out of bounds for vec2
const s = shader((pos) => {
  const a = vec2(1.0, 2.0);
  return vec4(a.z, 0.0, 0.0, 1.0);
});
