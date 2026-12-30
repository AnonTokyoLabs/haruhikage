function hash12(p) {
  "use gpu";
  let q = fract(vec3(p.x, p.y, p.x).mul(0.1031));
  q = q.add(dot(q, q.yzx.add(33.33)));
  return fract((q.x + q.y) * q.z);
}

export function makeDemo(f, speed, tint, albedo, xform) {
  const mat1 = shader.material({
    transparent: true,
    displace: (v) => {
      const wave = sin(v.worldPos.y * 8.0 - f.seconds * speed) * 0.05;
      return v.worldPos.add(v.worldNormal.mul(wave));
    },
    surface: (ctx) => {
      const base = albedo.sample(ctx.uv);
      const n = hash12(floor(ctx.uv.mul(16.0)));
      const fresnel = pow(1.0 - saturate(dot(ctx.worldNormal, ctx.viewDir)), 3.0);
      const lit = ctx.pbr(base.rgb.mul(tint), 0.25, 0.7);
      const p = xform.mul(vec4(ctx.worldPos, 1.0));
      return vec4(lit.add(tint.mul(fresnel + n * 0.1 + p.x * 0.01)), saturate(0.4 + fresnel));
    },
  });

  const mat2 = new ShaderMaterial({
    surface(ctx) {
      return vec4(ctx.map.sample(ctx.uv).rgb, 1.0);
    },
  });

  const mat3 = jsx(ShaderMaterial, {
    displace: ({ worldPos, worldNormal }) => worldPos.add(worldNormal.mul(0.1)),
    surface: ({ worldNormal, keyLightDir, keyLightColor, ambientColor }) => {
      const ndl = saturate(dot(worldNormal, keyLightDir));
      return vec4(keyLightColor.mul(ndl).add(ambientColor), 1.0);
    },
  });

  const mat4 = shader.material((ctx) => vec4(ctx.uv, 0.5, 1.0));
  return [mat1, mat2, mat3, mat4];
}
