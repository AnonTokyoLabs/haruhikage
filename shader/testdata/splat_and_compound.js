export function expensive(x) {
  "use gpu";
  return sin(x) * cos(x);
}
export const s = shader((pos) => {
  let k = int(0);
  k += 0.5;
  const v = vec4(expensive(pos.x));
  return v.add(float(k));
});
