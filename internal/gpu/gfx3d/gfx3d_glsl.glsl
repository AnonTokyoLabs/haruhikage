// Hardware 3D PBR, Toon, Edge, Shadow, IBL & Post-Process GLSL 450 (Vulkan 1.1).

#define float2 vec2
#define float3 vec3
#define float4 vec4
#define int2 ivec2
#define int3 ivec3
#define uint2 uvec2
#define uint4 uvec4
#define float3x3 mat3
#define float4x4 mat4
#define saturate(x) clamp((x), 0.0, 1.0)
#define atan2(y, x) atan((y), (x))
#define rsqrt(x) inversesqrt(x)

#define S_CONST const
#define S_FN
#define S_OUT(T, name) out T name
#define V3(x) vec3(x)
#define S_MIX(a, b, t) mix((a), (b), (t))
#define S_FRAC(x) fract(x)
#define S_DDX(x) dFdx(x)
#define S_DDY(x) dFdy(x)
#define S_DISCARD_IF_NEG(x) do { if ((x) < 0.0) discard; } while (false)
#define S_UNROLL
#define S_MUL(m, v) ((m) * (v))
#define S_MAT3_ROWS(a,b,c, d,e,f, g,h,i) mat3(vec3(a,d,g), vec3(b,e,h), vec3(c,f,i))
#define S_VEC2_ARRAY_BEGIN vec2[16](
#define S_VEC2_ARRAY_END )
#define S_TEX2D texture2D
#define S_SAMP sampler
#define S_SAMPLE(t, s, uv) texture(sampler2D((t), (s)), (uv))
#define S_SAMPLE_LOD(t, s, uv, lod) textureLod(sampler2D((t), (s)), (uv), (lod))
#define S_SAMPLE_CMP(t, s, uv, d) texture(sampler2DShadow((t), (s)), vec3((uv), (d)))
#define S_LOAD(t, ip) texelFetch((t), (ip), 0)
#define S_LOAD_MS(t, ip, s) texelFetch((t), (ip), int(s))
#define U_FRAME(x) x
#define U_LIGHT(x) x
#define U_MAT(x) x
#define U_EXTRA(x) x
#define P_MAT
#define A_MAT
#define P_FRAME
#define A_FRAME
#define P_FRAME_MAT
#define A_FRAME_MAT
#define P_EXTRA
#define A_EXTRA
#define P_SHADOW
#define A_SHADOW
#define P_ENV_DIFF
#define A_ENV_DIFF
#define P_ENV_SPEC
#define A_ENV_SPEC
#define P_PBR
#define A_PBR
#define P_SHAD_ALPHA
#define P_FORWARD
#define P_POST
#define P_IBL_SRC
#define P_IBL_PREF

layout(set = 0, binding = 0, std140) uniform Frame3D {
    mat4 gViewProj;
    mat4 gInvViewProj;
    mat4 gLightViewProj;
    mat4 gView;
    vec4 gCameraPos;
    vec4 gEnvParams;
    vec4 gFogColor;
    vec4 gFogParams;
    vec4 gShadowParams;
    vec4 gShadowBias;
};

layout(set = 0, binding = 1, std140) uniform Lights3D {
    vec4  gAmbient;
    vec4  gHemiSky;
    vec4  gHemiGround;
    vec4  gHemiDir;
    uvec4 gLightCounts;
    vec4  gDirDir[4];
    vec4  gDirColor[4];
    vec4  gPointPos[8];
    vec4  gPointColor[8];
    vec4  gSpotPos[4];
    vec4  gSpotDir[4];
    vec4  gSpotColor[4];
    vec4  gSpotExtra[4];
};

layout(set = 0, binding = 2, std140) uniform Material3D {
    vec4 gBaseColor;
    vec4 gEmissive;
    vec4 gPBR0;
    vec4 gPBR1;
    vec4 gFlags0;
    vec4 gFlags1;
    vec4 gTexMask0;
    vec4 gTexMask1;
    vec4 gUVRow0;
    vec4 gUVRow1;
};

layout(set = 0, binding = 10) uniform texture2D gAlbedoMap;
layout(set = 0, binding = 11) uniform texture2D gNormalMap;
layout(set = 0, binding = 12) uniform texture2D gRoughnessMap;
layout(set = 0, binding = 13) uniform texture2D gMetalnessMap;
layout(set = 0, binding = 14) uniform texture2D gEmissiveMap;
layout(set = 0, binding = 15) uniform texture2D gAOMap;
layout(set = 0, binding = 16) uniform texture2D gAlphaMap;
layout(set = 0, binding = 17) uniform texture2D gShadowDepth;
layout(set = 0, binding = 18) uniform texture2D gShadowVSM;
layout(set = 0, binding = 19) uniform texture2D gIBLIrradiance;
layout(set = 0, binding = 20) uniform texture2D gIBLPrefilter;
layout(set = 0, binding = 21) uniform texture2D gBRDFLUT;

layout(set = 0, binding = 24) uniform sampler       gMatSamp;
layout(set = 0, binding = 25) uniform samplerShadow gShadowCmpSamp;
layout(set = 0, binding = 26) uniform sampler       gClampSamp;
layout(set = 0, binding = 27) uniform sampler       gIBLSamp;

struct ShadowVSOut {
    vec4 clipPos;
    vec2 uv;
    vec4 instCol;
};

struct VSOut {
    vec4 clipPos;
    vec2 uv;
    vec4 instCol;
    vec3 worldPos;
    vec3 normalW;
    vec4 instEmis;
    vec4 tangentW;
    vec3 localPos;
    vec3 localNrm;
    uint instIdx;
};

struct FSVSOut {
    vec4 pos;
    vec2 uv;
};

// === BUILTIN_HEADER ===

layout(set = 0, binding = 3, std140) uniform Extra3D {
    vec4 gExtra0;
    vec4 gExtra1;
};

layout(set = 0, binding = 22) uniform texture2DMS gMSAAHDR;

// === BUILTIN_ENTRIES ===

#if defined(ENTRY_VS3D) || defined(ENTRY_VS3D_SHADOW_FULL)
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inW0;
layout(location = 4) in vec4 inW1;
layout(location = 5) in vec4 inW2;
layout(location = 6) in vec4 inW3;
layout(location = 7) in vec4 inInstCol;
layout(location = 8) in vec4 inInstEmis;
layout(location = 9) in vec4 inTangent;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_instCol;
layout(location = 2) out vec3 v_worldPos;
layout(location = 3) out vec3 v_normalW;
layout(location = 4) out vec4 v_instEmis;
layout(location = 5) out vec4 v_tangentW;
layout(location = 6) out vec3 v_localPos;
layout(location = 7) out vec3 v_localNrm;
layout(location = 8) flat out uint v_instIdx;

void emitVSOut(VSOut o) {
    gl_Position = o.clipPos;
    v_uv        = o.uv;
    v_instCol   = o.instCol;
    v_worldPos  = o.worldPos;
    v_normalW   = o.normalW;
    v_instEmis  = o.instEmis;
    v_tangentW  = o.tangentW;
    v_localPos  = o.localPos;
    v_localNrm  = o.localNrm;
    v_instIdx   = o.instIdx;
}
#endif

#ifdef ENTRY_VS3D
void main() {
    vec4 wp;
    VSOut o = buildVSOutCore(inPos, inNormal, inUV, inW0, inW1, inW2, inW3, inInstCol, inInstEmis, inTangent, uint(gl_InstanceIndex), wp);
    if (gFlags0.x > 2.5) {
        float edgeScale = gFlags0.w > 0.5 ? abs(inTangent.w) : 1.0;
        if (edgeScale > 1e-4 && gPBR1.w > 0.0) {
            float dist = length(gCameraPos.xyz - wp.xyz);
            wp.xyz += o.normalW * (gPBR1.w * edgeScale * max(dist, 0.25) * 0.0022);
            o.worldPos = wp.xyz;
        }
    }
    o.clipPos = gViewProj * wp;
    emitVSOut(o);
}
#endif

#ifdef ENTRY_VS3D_SHADOW_FULL
void main() {
    vec4 wp;
    VSOut o = buildVSOutCore(inPos, inNormal, inUV, inW0, inW1, inW2, inW3, inInstCol, inInstEmis, inTangent, uint(gl_InstanceIndex), wp);
    o.clipPos = gLightViewProj * wp;
    emitVSOut(o);
}
#endif

#ifdef ENTRY_VS3D_SHADOW
layout(location = 0) in vec3 inPos;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inW0;
layout(location = 4) in vec4 inW1;
layout(location = 5) in vec4 inW2;
layout(location = 6) in vec4 inW3;
layout(location = 7) in vec4 inInstCol;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_instCol;

void main() {
    vec4 wp = inW0 * inPos.x + inW1 * inPos.y + inW2 * inPos.z + inW3;
    gl_Position = gLightViewProj * wp;
    v_uv = transformUV(inUV);
    v_instCol = inInstCol;
}
#endif

#ifdef ENTRY_PS3D_SHADOW_PCF
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_instCol;

void main() {
    evalShadowAlphaTest(v_uv, v_instCol.a);
}
#endif

#ifdef ENTRY_PS3D_SHADOW_VSM
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_instCol;
layout(location = 0) out vec4 outColor;

void main() {
    float d = gl_FragCoord.z;
    float dx = dFdx(d), dy = dFdy(d);
    evalShadowAlphaTest(v_uv, v_instCol.a);
    outColor = evalVSMMoments(d, dx, dy);
}
#endif

#ifdef ENTRY_PS3D
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_instCol;
layout(location = 2) in vec3 v_worldPos;
layout(location = 3) in vec3 v_normalW;
layout(location = 4) in vec4 v_instEmis;
layout(location = 5) in vec4 v_tangentW;
layout(location = 6) in vec3 v_localPos;
layout(location = 7) in vec3 v_localNrm;
layout(location = 8) flat in uint v_instIdx;
layout(location = 0) out vec4 outColor;

void main() {
    VSOut i;
    i.clipPos  = gl_FragCoord;
    i.uv       = v_uv;
    i.instCol  = v_instCol;
    i.worldPos = v_worldPos;
    i.normalW  = v_normalW;
    i.instEmis = v_instEmis;
    i.tangentW = v_tangentW;
    i.localPos = v_localPos;
    i.localNrm = v_localNrm;
    i.instIdx  = v_instIdx;
    outColor = evalForwardPS(i, gl_FrontFacing);
}
#endif

#ifdef ENTRY_VS3D_FS
layout(location = 0) out vec2 v_uv;

void main() {
    uint vid = uint(gl_VertexIndex);
    vec2 corner = vec2(float(vid & 1u), float(vid >> 1u));
    gl_Position = vec4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 1.0, 1.0);
    v_uv = corner;
}
#endif

#if defined(ENTRY_PS3D_SKY) || defined(ENTRY_PS3D_TONEMAP) || defined(ENTRY_PS3D_TONEMAP_MSAA) || defined(ENTRY_PS3D_MITCHELL) || defined(ENTRY_PS3D_RCAS) || defined(ENTRY_PS3D_BRDF_LUT) || defined(ENTRY_PS3D_IBL_IRRADIANCE) || defined(ENTRY_PS3D_IBL_PREFILTER)
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 outColor;

FSVSOut readFSVSOut() {
    FSVSOut i;
    i.pos = gl_FragCoord;
    i.uv  = v_uv;
    return i;
}
#endif

#ifdef ENTRY_PS3D_SKY
void main() { outColor = evalSkyPS(readFSVSOut()); }
#endif

#ifdef ENTRY_PS3D_TONEMAP
void main() { outColor = applyToneMapOutput(texture(sampler2D(gAlbedoMap, gClampSamp), v_uv)); }
#endif

#ifdef ENTRY_PS3D_TONEMAP_MSAA
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    uint n = max(uint(gExtra0.z), 1u);
    vec4 acc = vec4(0.0);
    for (uint s = 0u; s < n; s++) acc += texelFetch(gMSAAHDR, px, int(s));
    outColor = applyToneMapOutput(acc / float(n));
}
#endif

#ifdef ENTRY_PS3D_MITCHELL
void main() { outColor = evalMitchellPS(readFSVSOut()); }
#endif

#ifdef ENTRY_PS3D_RCAS
void main() { outColor = evalRCASPS(readFSVSOut()); }
#endif

#ifdef ENTRY_PS3D_BRDF_LUT
void main() { outColor = evalBRDFLUT(readFSVSOut()); }
#endif

#ifdef ENTRY_PS3D_IBL_IRRADIANCE
void main() { outColor = evalIBLIrradiance(readFSVSOut()); }
#endif

#ifdef ENTRY_PS3D_IBL_PREFILTER
void main() { outColor = evalIBLPrefilter(readFSVSOut()); }
#endif
