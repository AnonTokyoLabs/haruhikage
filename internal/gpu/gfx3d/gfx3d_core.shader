// Single-source 3D PBR, Toon, Edge, Shadow (PCF/VSM), IBL, ToneMap,
// Mitchell-Netravali, and RCAS core shared across HLSL (D3D11/Vulkan) and MSL (Metal).

S_CONST float PI = 3.14159265359;
S_CONST float INV_PI = 0.31830988618;

S_FN float2 transformUV(float2 uv P_MAT) {
    float2 u = float2(dot(U_MAT(gUVRow0).xyz, float3(uv, 1.0)), dot(U_MAT(gUVRow1).xyz, float3(uv, 1.0)));
    if (U_MAT(gUVRow0).w > 0.5) {
        u.y = 1.0 - u.y;
    }
    return u;
}

S_FN float3 srgbToLinear(float3 c) {
    float3 lo = c / 12.92;
    float3 hi = pow(max(c + 0.055, V3(0.0)) / 1.055, V3(2.4));
    return S_MIX(lo, hi, step(V3(0.04045), c));
}

S_FN float3 linearToSRGB(float3 c) {
    c = max(c, V3(0.0));
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, V3(1.0 / 2.4)) - 0.055;
    return S_MIX(lo, hi, step(V3(0.0031308), c));
}

// scene.Image stores premultiplied RGBA; unpremultiply before sRGB->Linear.
S_FN float4 decodeMyGoSample(float4 s, bool decodeSRGB) {
    float3 rgb = s.a > 1e-5 ? (s.rgb / s.a) : V3(0.0);
    if (decodeSRGB) {
        rgb = srgbToLinear(saturate(rgb));
    }
    return float4(rgb, s.a);
}

S_FN float4 sampleMyGoTextureVS(S_TEX2D tex, S_SAMP samp, float2 uv, bool decodeSRGB) {
    return decodeMyGoSample(S_SAMPLE_LOD(tex, samp, uv, 0.0), decodeSRGB);
}

// ---------- Common Vertex Transform Helper ----------

S_FN VSOut buildVSOutCore(
    float3 pos, float3 nrm, float2 uv,
    float4 w0, float4 w1, float4 w2, float4 w3,
    float4 instCol, float4 instEmis, float4 tangent, uint instanceID,
    S_OUT(float4, wpOut) P_MAT
) {
    VSOut o;
    float4 wp = w0 * pos.x + w1 * pos.y + w2 * pos.z + w3;
    wpOut = wp;
    o.worldPos = wp.xyz;
    o.clipPos = float4(0.0, 0.0, 0.0, 1.0);

    // Exact cofactor normal matrix (handles non-uniform & negative scale).
    float3 c0 = w0.xyz, c1 = w1.xyz, c2 = w2.xyz;
    float3 n0 = cross(c1, c2);
    float3 n1 = cross(c2, c0);
    float3 n2 = cross(c0, c1);
    float det = dot(c0, n0);
    float sgn = det < 0.0 ? -1.0 : 1.0;
    float3 nw = (n0 * nrm.x + n1 * nrm.y + n2 * nrm.z) * sgn;
    float nLen = length(nw);
    o.normalW = nLen > 1e-6 ? (nw / nLen) : float3(0.0, 1.0, 0.0);

    float3 tw = c0 * tangent.x + c1 * tangent.y + c2 * tangent.z;
    float tLen = length(tw);
    o.tangentW = float4(tLen > 1e-6 ? (tw / tLen) : float3(1.0, 0.0, 0.0), tangent.w * sgn);

    o.uv = transformUV(uv A_MAT);
    o.instCol = instCol;
    o.instEmis = instEmis;
    o.localPos = pos;
    o.localNrm = nrm;
    o.instIdx = instanceID;
    return o;
}

#ifndef AM_STAGE_VS

S_FN float4 sampleMyGoTexture(S_TEX2D tex, S_SAMP samp, float2 uv, bool decodeSRGB) {
    return decodeMyGoSample(S_SAMPLE(tex, samp, uv), decodeSRGB);
}

// ---------- Shadow Evaluation ----------

S_CONST float2 POISSON_16[16] = S_VEC2_ARRAY_BEGIN
    float2(-0.94201624, -0.39906216), float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845), float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554), float2( 0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2( 0.79197514,  0.19090188),
    float2(-0.24188840,  0.99706507), float2(-0.81409955,  0.91437590),
    float2( 0.19984126,  0.78641367), float2( 0.14383161, -0.14100790)
S_VEC2_ARRAY_END;

S_FN float evalShadow(float3 worldPos, float3 N, float2 screenPos P_SHADOW) {
#ifdef AM_SHADOW_PASS
    return 1.0;
#else
    if (U_FRAME(gShadowBias).z < 0.5 || U_MAT(gFlags0).y < 0.5) return 1.0;

    float3 biasedPos = worldPos + N * U_FRAME(gShadowParams).w;
    float4 lp = S_MUL(U_FRAME(gLightViewProj), float4(biasedPos, 1.0));
    float3 proj = lp.xyz / max(lp.w, 1e-6);
    float2 uv = float2(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    float depth = proj.z - U_FRAME(gShadowBias).x;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }

    if (U_FRAME(gShadowParams).x < 1.5) {
        // PCF Soft Shadow Map (16-tap deterministic screen-space IGN rotated Poisson disk).
        float2 px = floor(screenPos);
        float angle = S_FRAC(52.9829189 * S_FRAC(dot(px, float2(0.06711056, 0.00583715)))) * 6.2831853;
        float s = sin(angle), c = cos(angle);
        float spread = max(U_FRAME(gShadowParams).z, 1.0) * U_FRAME(gShadowParams).y;
        float sum = 0.0;
        S_UNROLL for (int k = 0; k < 16; k++) {
            float2 p = POISSON_16[k];
            float2 rot = float2(p.x * c - p.y * s, p.x * s + p.y * c);
            sum += S_SAMPLE_CMP(gShadowDepth, gShadowCmpSamp, uv + rot * spread, depth);
        }
        return sum * (1.0 / 16.0);
    }

    // VSM (Variance Shadow Map via Chebyshev inequality + light-bleed reduction).
    float2 moments = S_SAMPLE(gShadowVSM, gClampSamp, uv).rg;
    float p = step(depth, moments.x);
    float variance = max(moments.y - moments.x * moments.x, 0.00002);
    float d = depth - moments.x;
    float pMax = variance / (variance + d * d);
    pMax = smoothstep(0.2, 1.0, pMax);
    return max(p, pMax);
#endif
}

// ---------- Environment / IBL ----------

S_FN float2 dirToEquirectUVNoRot(float3 r) {
    float phi = atan2(r.z, r.x);
    float theta = asin(clamp(r.y, -1.0, 1.0));
    return float2(phi * (0.5 * INV_PI) + 0.5, 0.5 - theta * INV_PI);
}

S_FN float2 dirToEquirectUV(float3 d P_FRAME) {
    float c = cos(U_FRAME(gCameraPos).w), s = sin(U_FRAME(gCameraPos).w);
    return dirToEquirectUVNoRot(float3(d.x * c - d.z * s, d.y, d.x * s + d.z * c));
}

S_FN float3 equirectUVToDir(float2 uv) {
    float phi = (uv.x - 0.5) * 2.0 * PI;
    float theta = (0.5 - uv.y) * PI;
    float ct = cos(theta);
    return normalize(float3(ct * cos(phi), sin(theta), ct * sin(phi)));
}

S_FN float3 evalAnalyticEnv(float3 dir, float rough, float preset) {
    float3 d = normalize(dir);
    float y = d.y;
    float sharp = S_MIX(24.0, 1.8, rough * rough);
    float soft  = S_MIX(6.0, 1.0, rough);

    if (preset > 1.5 && preset < 2.5) {
        float3 base = S_MIX(float3(0.08, 0.09, 0.12), float3(0.28, 0.30, 0.36), smoothstep(-0.6, 0.8, y));
        float topBox = pow(saturate(dot(d, normalize(float3(0.0, 1.0, 0.15)))), sharp) * 2.6;
        float keyBox = pow(saturate(dot(d, normalize(float3(0.75, 0.45, 0.45)))), soft) * 1.4;
        float rimBox = pow(saturate(dot(d, normalize(float3(-0.7, 0.35, -0.6)))), soft) * 1.1;
        return base + float3(1.0, 0.99, 0.97) * topBox + float3(1.0, 0.94, 0.88) * keyBox + float3(0.72, 0.86, 1.0) * rimBox;
    }

    float3 floorCol = float3(0.14, 0.13, 0.14);
    float3 wallCol  = S_MIX(float3(0.26, 0.28, 0.32), float3(0.36, 0.33, 0.30), d.x * 0.5 + 0.5);
    float3 ceilCol  = float3(0.45, 0.47, 0.52);
    float3 env = y < 0.0 ? S_MIX(wallCol, floorCol, saturate(-y * 1.6)) : S_MIX(wallCol, ceilCol, saturate(y * 1.4));

    float topPanel  = pow(saturate(dot(d, normalize(float3(0.05, 0.98, 0.18)))), sharp) * 2.4;
    float warmPanel = pow(saturate(dot(d, normalize(float3(0.82, 0.36, 0.44)))), soft * 1.3) * 1.25;
    float coolPanel = pow(saturate(dot(d, normalize(float3(-0.80, 0.40, 0.44)))), soft * 1.3) * 1.15;
    float backStrip = pow(saturate(dot(d, normalize(float3(0.0, 0.25, -0.96)))), soft) * 0.85;
    return env + float3(1.0, 0.99, 0.98) * topPanel + float3(1.0, 0.92, 0.84) * warmPanel
               + float3(0.82, 0.91, 1.0) * coolPanel + float3(0.95, 0.95, 1.0) * backStrip;
}

S_FN float3 evalEnvDiffuse(float3 N P_ENV_DIFF) {
    float preset = U_FRAME(gEnvParams).x;
    if (preset < 0.5) return V3(0.0);
    if (preset > 2.5) {
        return S_SAMPLE_LOD(gIBLIrradiance, gIBLSamp, dirToEquirectUV(N A_FRAME), 0.0).rgb * U_FRAME(gEnvParams).y;
    }
    return evalAnalyticEnv(N, 0.95, preset) * U_FRAME(gEnvParams).y;
}

S_FN float3 evalEnvSpecular(float3 R, float rough P_ENV_SPEC) {
    float preset = U_FRAME(gEnvParams).x;
    if (preset < 0.5) return V3(0.0);
    if (preset > 2.5) {
        return S_SAMPLE_LOD(gIBLPrefilter, gIBLSamp, dirToEquirectUV(R A_FRAME), rough * U_FRAME(gEnvParams).w).rgb * U_FRAME(gEnvParams).y;
    }
    return evalAnalyticEnv(R, rough, preset) * U_FRAME(gEnvParams).y;
}

// ---------- PBR BRDF ----------

S_FN float D_GGX(float ndoth, float a) {
    float a2 = a * a;
    float d = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

S_FN float G_SchlickGGX(float ndotv, float k) {
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

S_FN float G_Smith(float ndotv, float ndotl, float rough) {
    float r = rough + 1.0;
    float k = (r * r) / 8.0;
    return G_SchlickGGX(ndotv, k) * G_SchlickGGX(ndotl, k);
}

S_FN float3 F_Schlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

S_FN float3 F_SchlickRoughness(float cosTheta, float3 F0, float rough) {
    return F0 + (max(V3(1.0 - rough), F0) - F0) * pow(saturate(1.0 - cosTheta), 5.0);
}

S_FN float3 evalPBRLight(
    float3 N, float3 V, float3 L, float3 radiance,
    float3 albedo, float rough, float metal, float3 F0,
    float clearcoat, float ccRough
) {
    float ndotl = saturate(dot(N, L));
    if (ndotl <= 0.0) return V3(0.0);
    float ndotv = max(dot(N, V), 1e-4);
    float3 H = normalize(V + L);
    float ndoth = saturate(dot(N, H));
    float vdoth = saturate(dot(V, H));

    float a = max(rough * rough, 0.002);
    float D = D_GGX(ndoth, a);
    float G = G_Smith(ndotv, ndotl, rough);
    float3 F = F_Schlick(vdoth, F0);
    float3 spec = (D * G * F) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 kD = (1.0 - F) * (1.0 - metal);
    float3 base = (kD * albedo * INV_PI + spec) * radiance * ndotl;

    if (clearcoat > 0.001) {
        float ccA = max(ccRough * ccRough, 0.002);
        float Dcc = D_GGX(ndoth, ccA);
        float Gcc = G_Smith(ndotv, ndotl, ccRough);
        float Fcc = 0.04 + 0.96 * pow(saturate(1.0 - vdoth), 5.0);
        float ccSpec = (Dcc * Gcc * Fcc) / max(4.0 * ndotv * ndotl, 1e-4);
        base = base * (1.0 - clearcoat * Fcc) + clearcoat * ccSpec * radiance * ndotl;
    }
    return base;
}

S_FN float pointAttenuation(float dist, float range, float decay) {
    float att = 1.0 / max(pow(max(dist, 0.01), max(decay, 0.0)), 1e-4);
    if (range > 0.0) {
        float r = dist / range;
        float w = saturate(1.0 - r * r * r * r);
        att *= w * w;
    }
    return att;
}

S_FN float3 evalScenePBR(
    float3 worldPos, float3 N, float3 V, float2 screenPos,
    float3 albedo, float rough, float metal, float ao,
    float clearcoat, float ccRough, float envScale P_PBR
) {
    float shadowFactor = evalShadow(worldPos, N, screenPos A_SHADOW);
    rough = clamp(rough, 0.04, 1.0);
    metal = saturate(metal);
    ccRough = clamp(ccRough, 0.04, 1.0);
    int shadowIdx = int(U_FRAME(gShadowBias).y);

    float3 F0 = S_MIX(V3(0.04), albedo, metal);
    float3 Lo = V3(0.0);

    for (uint d = 0u; d < U_LIGHT(gLightCounts).x; d++) {
        float3 L = normalize(U_LIGHT(gDirDir)[d].xyz);
        float sh = (int(d) == shadowIdx) ? shadowFactor : 1.0;
        Lo += evalPBRLight(N, V, L, U_LIGHT(gDirColor)[d].rgb * sh, albedo, rough, metal, F0, clearcoat, ccRough);
    }
    for (uint p = 0u; p < U_LIGHT(gLightCounts).y; p++) {
        float3 toL = U_LIGHT(gPointPos)[p].xyz - worldPos;
        float dist = length(toL);
        float3 L = toL / max(dist, 1e-5);
        float att = pointAttenuation(dist, U_LIGHT(gPointPos)[p].w, U_LIGHT(gPointColor)[p].w);
        Lo += evalPBRLight(N, V, L, U_LIGHT(gPointColor)[p].rgb * att, albedo, rough, metal, F0, clearcoat, ccRough);
    }
    for (uint s = 0u; s < U_LIGHT(gLightCounts).z; s++) {
        float3 toL = U_LIGHT(gSpotPos)[s].xyz - worldPos;
        float dist = length(toL);
        float3 L = toL / max(dist, 1e-5);
        float att = pointAttenuation(dist, U_LIGHT(gSpotPos)[s].w, U_LIGHT(gSpotDir)[s].w);
        float cosA = dot(-L, normalize(U_LIGHT(gSpotDir)[s].xyz));
        float cone = smoothstep(U_LIGHT(gSpotExtra)[s].x, U_LIGHT(gSpotColor)[s].w, cosA);
        Lo += evalPBRLight(N, V, L, U_LIGHT(gSpotColor)[s].rgb * (att * cone), albedo, rough, metal, F0, clearcoat, ccRough);
    }

    float ndotv = saturate(dot(N, V));
    float hemiW = dot(N, normalize(U_LIGHT(gHemiDir).xyz)) * 0.5 + 0.5;
    float3 directAmb = (U_LIGHT(gAmbient).rgb + S_MIX(U_LIGHT(gHemiGround).rgb, U_LIGHT(gHemiSky).rgb, hemiW)) * albedo * (1.0 - metal) * INV_PI;

    float3 R = reflect(-V, N);
    float3 F_ibl = F_SchlickRoughness(ndotv, F0, rough);
    float3 kD_ibl = (1.0 - F_ibl) * (1.0 - metal);
    float3 irr = evalEnvDiffuse(N A_ENV_DIFF);
    float3 pref = evalEnvSpecular(R, rough A_ENV_SPEC);
    float3 specIBL;
    if (U_FRAME(gEnvParams).x > 2.5) {
        float2 brdf = S_SAMPLE_LOD(gBRDFLUT, gClampSamp, float2(ndotv, rough), 0.0).rg;
        specIBL = pref * (F_ibl * brdf.x + brdf.y);
    } else {
        specIBL = pref * F_ibl;
    }
    float3 envCol = (kD_ibl * albedo * irr + specIBL) * envScale;

    if (clearcoat > 0.001) {
        float Fcc = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
        float3 ccPref = evalEnvSpecular(R, ccRough A_ENV_SPEC) * envScale;
        envCol = envCol * (1.0 - clearcoat * Fcc) + clearcoat * Fcc * ccPref;
    }

    return Lo + (directAmb + envCol) * ao;
}

S_FN float3 applySceneFog(float3 color, float3 worldPos P_FRAME_MAT) {
    if (U_FRAME(gFogColor).w > 0.5 && U_MAT(gEmissive).w < 0.5) {
        float dist = length(U_FRAME(gCameraPos).xyz - worldPos);
        float fogF = 0.0;
        if (U_FRAME(gFogColor).w < 1.5) {
            fogF = saturate((dist - U_FRAME(gFogParams).x) / max(U_FRAME(gFogParams).y - U_FRAME(gFogParams).x, 1e-5));
        } else {
            float fd = dist * U_FRAME(gFogParams).z;
            fogF = 1.0 - exp(-fd * fd);
        }
        color = S_MIX(color, U_FRAME(gFogColor).rgb, saturate(fogF));
    }
    return color;
}

S_FN float4 evalVSMMoments(float d, float dx, float dy) {
    return float4(d, d * d + 0.25 * (dx * dx + dy * dy), 0.0, 1.0);
}

#endif // !AM_STAGE_VS

// === BUILTIN_ONLY_START ===

#ifndef AM_STAGE_VS

// ---------- Built-In Shadow, Forward, Sky, ToneMap, Post, and IBL Helpers ----------

S_FN void evalShadowAlphaTest(float2 uv, float instAlpha P_SHAD_ALPHA) {
    if (U_MAT(gPBR1).z > 0.0) {
        float a = U_MAT(gBaseColor).a * instAlpha;
        if (U_MAT(gTexMask0).x > 0.5) a *= S_SAMPLE(gAlbedoMap, gMatSamp, uv).a;
        if (U_MAT(gTexMask1).z > 0.5) a *= S_SAMPLE(gAlphaMap, gMatSamp, uv).g;
        S_DISCARD_IF_NEG(a - U_MAT(gPBR1).z);
    }
}

S_FN float4 evalForwardPS(VSOut i, bool isFrontFace P_FORWARD) {
    // Compute derivatives BEFORE discard to satisfy D3D11/SPIR-V gradient rules.
    float3 dPosX = S_DDX(i.worldPos);
    float3 dPosY = S_DDY(i.worldPos);
    float2 dUVX  = S_DDX(i.uv);
    float2 dUVY  = S_DDY(i.uv);

    float4 base = float4(U_MAT(gBaseColor).rgb * i.instCol.rgb, U_MAT(gBaseColor).a * i.instCol.a);
    if (U_MAT(gTexMask0).x > 0.5) {
        float4 tex = sampleMyGoTexture(gAlbedoMap, gMatSamp, i.uv, U_MAT(gTexMask1).w > 0.5);
        base.rgb *= tex.rgb;
        base.a *= tex.a;
    }
    if (U_MAT(gTexMask1).z > 0.5) {
        base.a *= S_SAMPLE(gAlphaMap, gMatSamp, i.uv).g;
    }
    if (U_MAT(gPBR1).z > 0.0) {
        S_DISCARD_IF_NEG(base.a - U_MAT(gPBR1).z);
    }

    float3 emissive = U_MAT(gEmissive).rgb + i.instEmis.rgb * i.instEmis.a;
    if (U_MAT(gTexMask1).x > 0.5) {
        emissive *= sampleMyGoTexture(gEmissiveMap, gMatSamp, i.uv, U_MAT(gUVRow1).w > 0.5).rgb;
    }

    float kind = U_MAT(gFlags0).x;
    float3 finalColor = base.rgb + emissive;

    if (kind >= 2.5) {
        finalColor = base.rgb;
    } else if (kind >= 0.5) {
        float3 N = normalize(i.normalW);
        if (U_MAT(gFlags0).z > 0.5) {
            float3 fn = cross(dPosX, dPosY);
            if (length(fn) > 1e-6) N = normalize(fn);
        }
        if (!isFrontFace) N = -N;
        float3 V = normalize(U_FRAME(gCameraPos).xyz - i.worldPos);
        float ao = 1.0;
        if (U_MAT(gTexMask1).y > 0.5) {
            ao = S_MIX(1.0, S_SAMPLE(gAOMap, gMatSamp, i.uv).r, U_MAT(gPBR1).y);
        }

        if (kind >= 1.5) {
            // MaterialToon: Toon Ramp + MatCap (.sph/.spa) + Blinn-Phong + HDR emissive.
            float sh = evalShadow(i.worldPos, N, i.clipPos.xy A_SHADOW);
            float3 L0 = U_LIGHT(gLightCounts).x > 0u ? normalize(U_LIGHT(gDirDir)[0].xyz) : normalize(float3(0.4, 0.8, 0.5));
            float3 keyLight = U_LIGHT(gLightCounts).x > 0u ? U_LIGHT(gDirColor)[0].rgb : V3(1.0);
            float ndotl = dot(N, L0);
            float toonCoord = saturate(ndotl * 0.5 + 0.5);
            if (U_FRAME(gShadowBias).z > 0.5 && U_MAT(gFlags0).y > 0.5) {
                toonCoord = min(toonCoord, sh);
            }

            float3 toonColor;
            if (U_MAT(gTexMask0).y > 0.5) {
                toonColor = sampleMyGoTextureVS(gNormalMap, gClampSamp, float2(0.5, 1.0 - toonCoord), U_MAT(gTexMask0).w > 0.5).rgb;
            } else {
                toonColor = S_MIX(float3(0.58, 0.56, 0.62), V3(1.0), smoothstep(0.42, 0.54, toonCoord));
            }

            float hemiW = dot(N, normalize(U_LIGHT(gHemiDir).xyz)) * 0.5 + 0.5;
            float3 amb = U_LIGHT(gAmbient).rgb + S_MIX(U_LIGHT(gHemiGround).rgb, U_LIGHT(gHemiSky).rgb, hemiW);
            float3 litColor = base.rgb * (amb * 0.55 + keyLight * 0.65) * toonColor;

            for (uint d = 1u; d < U_LIGHT(gLightCounts).x; d++) {
                float nd = saturate(dot(N, normalize(U_LIGHT(gDirDir)[d].xyz)) * 0.5 + 0.5);
                litColor += base.rgb * U_LIGHT(gDirColor)[d].rgb * (smoothstep(0.35, 0.65, nd) * 0.45);
            }
            for (uint p = 0u; p < U_LIGHT(gLightCounts).y; p++) {
                float3 toL = U_LIGHT(gPointPos)[p].xyz - i.worldPos;
                float dist = length(toL);
                float3 L = toL / max(dist, 1e-5);
                float att = pointAttenuation(dist, U_LIGHT(gPointPos)[p].w, U_LIGHT(gPointColor)[p].w);
                float nd = saturate(dot(N, L) * 0.5 + 0.5);
                litColor += base.rgb * U_LIGHT(gPointColor)[p].rgb * (att * smoothstep(0.3, 0.7, nd) * 0.5);
            }
            for (uint s = 0u; s < U_LIGHT(gLightCounts).z; s++) {
                float3 toL = U_LIGHT(gSpotPos)[s].xyz - i.worldPos;
                float dist = length(toL);
                float3 L = toL / max(dist, 1e-5);
                float att = pointAttenuation(dist, U_LIGHT(gSpotPos)[s].w, U_LIGHT(gSpotDir)[s].w);
                float cosA = dot(-L, normalize(U_LIGHT(gSpotDir)[s].xyz));
                float cone = smoothstep(U_LIGHT(gSpotExtra)[s].x, U_LIGHT(gSpotColor)[s].w, cosA);
                float nd = saturate(dot(N, L) * 0.5 + 0.5);
                litColor += base.rgb * U_LIGHT(gSpotColor)[s].rgb * (att * cone * smoothstep(0.3, 0.7, nd) * 0.55);
            }

            if (U_MAT(gTexMask0).z > 0.5 && U_MAT(gPBR1).x > 0.5) {
                float3 viewN = normalize(S_MUL(U_FRAME(gView), float4(N, 0.0)).xyz);
                float2 spUV = float2(viewN.x * 0.5 + 0.5, 0.5 - viewN.y * 0.5);
                float3 spCol = sampleMyGoTextureVS(gRoughnessMap, gClampSamp, spUV, U_MAT(gFlags1).x > 0.5).rgb;
                if (U_MAT(gPBR1).x < 1.5) {
                    litColor *= spCol;
                } else {
                    litColor += spCol * S_MIX(0.45, 1.0, sh);
                }
            }

            float3 H = normalize(V + L0);
            float spec = pow(saturate(dot(N, H)), max(U_MAT(gPBR0).w, 1.0)) * sh * step(0.0, ndotl);
            litColor += U_MAT(gPBR0).rgb * keyLight * (spec * 0.6);
            finalColor = litColor * ao + emissive;
        } else {
            // MaterialPBR: tangent-space normal map + GGX PBR + Clearcoat + IBL.
            if (U_MAT(gTexMask0).y > 0.5) {
                float3 nTS = S_SAMPLE(gNormalMap, gMatSamp, i.uv).xyz * 2.0 - 1.0;
                nTS.xy *= U_MAT(gFlags1).xy;
                nTS = normalize(nTS);
                float3 T, B;
                if (U_MAT(gFlags0).w > 0.5) {
                    T = normalize(i.tangentW.xyz - N * dot(i.tangentW.xyz, N));
                    B = cross(N, T) * (i.tangentW.w < 0.0 ? -1.0 : 1.0);
                } else {
                    float3 dp2perp = cross(dPosY, N);
                    float3 dp1perp = cross(N, dPosX);
                    T = dp2perp * dUVX.x + dp1perp * dUVY.x;
                    B = dp2perp * dUVX.y + dp1perp * dUVY.y;
                    float invMax = rsqrt(max(dot(T, T), dot(B, B)) + 1e-10);
                    T *= invMax;
                    B *= invMax;
                }
                N = normalize(T * nTS.x + B * nTS.y + N * nTS.z);
            }

            float rough = saturate(U_MAT(gPBR0).x);
            float metal = saturate(U_MAT(gPBR0).y);
            if (U_MAT(gTexMask0).z > 0.5) rough *= S_SAMPLE(gRoughnessMap, gMatSamp, i.uv).g;
            if (U_MAT(gTexMask0).w > 0.5) metal *= S_SAMPLE(gMetalnessMap, gMatSamp, i.uv).b;
            finalColor = evalScenePBR(
                i.worldPos, N, V, i.clipPos.xy,
                base.rgb, rough, metal, ao, saturate(U_MAT(gPBR0).z), U_MAT(gPBR0).w, U_MAT(gPBR1).x A_PBR
            ) + emissive;
        }
    }

    finalColor = applySceneFog(finalColor, i.worldPos A_FRAME_MAT);
    float outA = U_MAT(gFlags1).z > 0.5 ? saturate(base.a) : 1.0;
    return float4(finalColor, outA);
}

S_FN float4 evalSkyPS(FSVSOut i P_ENV_SPEC) {
    float2 ndc = float2(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
    float4 worldFar = S_MUL(U_FRAME(gInvViewProj), float4(ndc, 1.0, 1.0));
    float3 dir = normalize(worldFar.xyz / max(abs(worldFar.w), 1e-6) - U_FRAME(gCameraPos).xyz);
    return float4(evalEnvSpecular(dir, saturate(U_FRAME(gEnvParams).z) A_ENV_SPEC), 1.0);
}

// ---------- ToneMap, Mitchell-Netravali Downsampler, and Spatial RCAS ----------

S_FN float3 toneMapNeutral(float3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;
    float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return S_MIX(color, V3(newPeak), g);
}

S_FN float3 toneMapACES(float3 x) {
    x *= 0.6;
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

S_FN float3 toneMapAgX(float3 val) {
    const float3x3 agxMat = S_MAT3_ROWS(
        0.842479062253094, 0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772, 0.0791661274605434,
        0.0423756549057051, 0.0784336, 0.879142973793104
    );
    const float3x3 agxInv = S_MAT3_ROWS(
        1.19687900512017, -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241, 1.15107367264116
    );
    val = S_MUL(agxMat, max(val, V3(1e-6)));
    val = clamp(log2(val), V3(-12.47393), V3(4.026069));
    val = (val - (-12.47393)) / (4.026069 - (-12.47393));
    float3 x2 = val * val;
    float3 x4 = x2 * x2;
    val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4 - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
    return saturate(S_MUL(agxInv, val));
}

S_FN float4 applyToneMapOutput(float4 hdr P_EXTRA) {
    float a = saturate(hdr.a);
    if (a <= 1e-5) return float4(0.0, 0.0, 0.0, 0.0);
    float3 col = max(hdr.rgb / a, V3(0.0)) * U_EXTRA(gExtra0).y;
    float mode = U_EXTRA(gExtra0).x;
    if (mode > 0.5 && mode < 1.5) {
        col = toneMapNeutral(col);
    } else if (mode >= 1.5 && mode < 2.5) {
        col = toneMapACES(col);
    } else if (mode >= 2.5) {
        col = toneMapAgX(col);
    } else {
        col = saturate(col);
    }
    return float4(saturate(linearToSRGB(col)) * a, a);
}

S_FN float mitchellNetravaliWeight(float x) {
    float ax = abs(x);
    if (ax >= 2.0) return 0.0;
    float ax2 = ax * ax;
    float ax3 = ax2 * ax;
    if (ax < 1.0) return (7.0 / 6.0) * ax3 - 2.0 * ax2 + (8.0 / 9.0);
    return (-7.0 / 18.0) * ax3 + 2.0 * ax2 - (10.0 / 3.0) * ax + (16.0 / 9.0);
}

S_FN float4 evalMitchellPS(FSVSOut i P_POST) {
    int2 dstPx = int2(i.pos.xy);
    int2 srcMax = max(int2(U_EXTRA(gExtra0).xy) - int2(1, 1), int2(0, 0));
    float scale = max(U_EXTRA(gExtra1).z, 1.0);
    float invScale = 1.0 / scale;
    bool horiz = U_EXTRA(gExtra1).x > 0.5;

    float dstCoord = horiz ? float(dstPx.x) : float(dstPx.y);
    float srcCenter = (dstCoord + 0.5) * scale - 0.5;
    int base = int(floor(srcCenter));

    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float wSum = 0.0;
    S_UNROLL for (int k = -3; k <= 4; k++) {
        int sIdx = base + k;
        float w = mitchellNetravaliWeight((float(sIdx) - srcCenter) * invScale);
        int2 sp = horiz ? int2(clamp(sIdx, 0, srcMax.x), dstPx.y) : int2(dstPx.x, clamp(sIdx, 0, srcMax.y));
        acc += S_LOAD(gAlbedoMap, sp) * w;
        wSum += w;
    }
    float4 outC = saturate(acc / max(wSum, 1e-5));
    outC.rgb = min(outC.rgb, outC.aaa);
    return outC;
}

S_FN float4 evalRCASPS(FSVSOut i P_POST) {
    int2 px = int2(i.pos.xy);
    int2 maxP = max(int2(U_EXTRA(gExtra0).xy) - int2(1, 1), int2(0, 0));
    float4 e4 = S_LOAD(gAlbedoMap, px);
    float a = e4.a;
    if (a <= 1e-5) return float4(0.0, 0.0, 0.0, 0.0);
    float3 b = S_LOAD(gAlbedoMap, clamp(px + int2(0, -1), int2(0, 0), maxP)).rgb;
    float3 d = S_LOAD(gAlbedoMap, clamp(px + int2(-1, 0), int2(0, 0), maxP)).rgb;
    float3 e = e4.rgb;
    float3 f = S_LOAD(gAlbedoMap, clamp(px + int2(1, 0), int2(0, 0), maxP)).rgb;
    float3 h = S_LOAD(gAlbedoMap, clamp(px + int2(0, 1), int2(0, 0), maxP)).rgb;

    float3 mnE = min(e, min(min(b, d), min(f, h)));
    float3 mxE = max(e, max(max(b, d), max(f, h)));
    float3 boundLo = -mnE / max(4.0 * mxE, V3(1e-5));
    float3 boundHi = -(1.0 - mxE) / max(4.0 * (1.0 - mnE), V3(1e-5));
    float3 lobeRGB = max(boundLo, boundHi);
    float lobe = clamp(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), -0.1875, 0.0) * saturate(U_EXTRA(gExtra1).z);
    float3 outRGB = saturate((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0));
    return float4(min(outRGB, V3(a)), a);
}

// ---------- GPU IBL Prefilter Helpers ----------

S_FN float radicalInverseVdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

S_FN float2 hammersley(uint i, uint N) {
    return float2(float(i) / float(N), radicalInverseVdC(i));
}

S_FN void buildONB(float3 N, S_OUT(float3, T), S_OUT(float3, B)) {
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

S_FN float3 importanceSampleGGX(float2 Xi, float3 N, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * Xi.x;
    float cosTheta = sqrt((1.0 - Xi.y) / max(1.0 + (a * a - 1.0) * Xi.y, 1e-6));
    float sinTheta = sqrt(saturate(1.0 - cosTheta * cosTheta));
    float3 H = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    float3 T, B;
    buildONB(N, T, B);
    return normalize(T * H.x + B * H.y + N * H.z);
}

S_FN float G_SmithIBL(float ndotv, float ndotl, float rough) {
    float k = (rough * rough) * 0.5;
    return G_SchlickGGX(ndotv, k) * G_SchlickGGX(ndotl, k);
}

S_FN float4 evalBRDFLUT(FSVSOut i) {
    float ndotv = max(i.uv.x, 1e-4);
    float rough = max(i.uv.y, 0.01);
    float3 V = float3(sqrt(saturate(1.0 - ndotv * ndotv)), 0.0, ndotv);
    float A = 0.0, B = 0.0;
    const uint N = 128u;
    float3 normal = float3(0.0, 0.0, 1.0);
    for (uint k = 0u; k < N; k++) {
        float2 Xi = hammersley(k, N);
        float3 H = importanceSampleGGX(Xi, normal, rough);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float ndotl = saturate(L.z);
        float ndoth = saturate(H.z);
        float vdoth = saturate(dot(V, H));
        if (ndotl > 0.0) {
            float G = G_SmithIBL(ndotv, ndotl, rough);
            float G_Vis = (G * vdoth) / max(ndoth * ndotv, 1e-5);
            float Fc = pow(1.0 - vdoth, 5.0);
            A += (1.0 - Fc) * G_Vis;
            B += Fc * G_Vis;
        }
    }
    return float4(A / float(N), B / float(N), 0.0, 1.0);
}

S_FN float4 evalIBLIrradiance(FSVSOut i P_IBL_SRC) {
    float3 N = equirectUVToDir(i.uv);
    float3 right, up;
    buildONB(N, right, up);
    float3 acc = V3(0.0);
    const uint N_SAMPLES = 128u;
    for (uint k = 0u; k < N_SAMPLES; k++) {
        float2 Xi = hammersley(k, N_SAMPLES);
        float phi = 2.0 * PI * Xi.x;
        float cosTheta = sqrt(1.0 - Xi.y);
        float sinTheta = sqrt(Xi.y);
        float3 sampleDir = normalize(right * (cos(phi) * sinTheta) + up * (sin(phi) * sinTheta) + N * cosTheta);
        acc += min(S_SAMPLE_LOD(gAlbedoMap, gIBLSamp, dirToEquirectUVNoRot(sampleDir), 0.0).rgb, V3(32.0));
    }
    return float4(acc / float(N_SAMPLES), 1.0);
}

S_FN float4 evalIBLPrefilter(FSVSOut i P_IBL_PREF) {
    float3 N = equirectUVToDir(i.uv);
    float rough = U_EXTRA(gExtra0).x;
    if (rough <= 0.001) {
        return float4(min(S_SAMPLE_LOD(gAlbedoMap, gIBLSamp, i.uv, 0.0).rgb, V3(64.0)), 1.0);
    }
    float3 V = N;
    float3 acc = V3(0.0);
    float wSum = 0.0;
    const uint N_SAMPLES = 64u;
    for (uint k = 0u; k < N_SAMPLES; k++) {
        float2 Xi = hammersley(k, N_SAMPLES);
        float3 H = importanceSampleGGX(Xi, N, rough);
        float3 L = normalize(2.0 * dot(V, H) * H - V);
        float ndotl = saturate(dot(N, L));
        if (ndotl > 0.0) {
            acc += min(S_SAMPLE_LOD(gAlbedoMap, gIBLSamp, dirToEquirectUVNoRot(L), 0.0).rgb, V3(64.0)) * ndotl;
            wSum += ndotl;
        }
    }
    return float4(acc / max(wSum, 1e-4), 1.0);
}

#endif // !AM_STAGE_VS
