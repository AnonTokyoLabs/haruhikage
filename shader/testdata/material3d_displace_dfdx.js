export function badDisplaceDfdx() {
  return shader.material({
    displace: (v) => {
      const d = dfdx(v.worldPos);
      return v.worldPos.add(d);
    },
  });
}
