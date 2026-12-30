// want-err: cannot apply "+" to vec2 and vec3
const s = shader((pos) => {
  const a = vec2(1.0, 2.0);
  const b = vec3(1.0, 2.0, 3.0);
  return vec4(a.add(b), 0.0, 1.0);
});
