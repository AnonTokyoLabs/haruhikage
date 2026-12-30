export function badDisplace() {
  return shader.material({
    displace: (v) => {
      if (v.localPos.y < 0.0) discard();
      return v.worldPos;
    },
  });
}
