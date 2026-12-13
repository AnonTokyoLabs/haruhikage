// Custom 3D shader GLSL 450 shell template (Vulkan 1.1).

layout(set = 0, binding = 4, std140) uniform UserTexMeta {
    vec4 gUserTexInfo[7];
};

layout(set = 0, binding = 28) uniform sampler gUserSamp1;
layout(set = 0, binding = 29) uniform sampler gUserSamp2;
layout(set = 0, binding = 30) uniform sampler gUserSamp3;
layout(set = 0, binding = 31) uniform sampler gUserSamp4;
layout(set = 0, binding = 32) uniform sampler gUserSamp5;
layout(set = 0, binding = 33) uniform sampler gUserSamp6;

struct VertCtx3D {
    vec3 localPos;
    vec3 worldPos;
    vec3 localNormal;
    vec3 worldNormal;
    vec2 uv;
    int  instanceIndex;
    vec4 instanceColor;
    vec4 instanceEmissive;
};

struct SurfCtx3D {
    vec3 localPos;
    vec3 worldPos;
    vec3 localNormal;
    vec3 worldNormal;
    vec3 worldTangent;
    vec2 uv;
    vec3 viewDir;
    vec3 cameraPos;
    vec2 fragCoord;
    bool frontFacing;
    int  instanceIndex;
    vec4 instanceColor;
    vec4 instanceEmissive;
    vec3 keyLightDir;
    vec3 keyLightColor;
    vec3 ambientColor;
};

#define _amMod(x, y) ((x) - (y) * floor((x) / (y)))

vec2 _amAdjUV(vec2 uv, vec4 info) {
    if (info.w > 0.5) uv.y = 1.0 - uv.y;
    return uv;
}

vec4 _amTexLoad(texture2D tex, vec2 px, vec4 info) {
    ivec2 dim = max(ivec2(info.xy), ivec2(1, 1));
    ivec2 ip = clamp(ivec2(px), ivec2(0, 0), dim - ivec2(1, 1));
    return decodeMyGoSample(texelFetch(tex, ip, 0), info.z > 0.5);
}

#define _AM_DECL_TEX_COMMON(IDX, TEX) \
    vec4 _amTexAt_##IDX(vec2 px) { return _amTexLoad(TEX, px, gUserTexInfo[IDX]); } \
    vec2 _amTexSize_##IDX() { return gUserTexInfo[IDX].xy; }

_AM_DECL_TEX_COMMON(0, gAlbedoMap)
_AM_DECL_TEX_COMMON(1, gNormalMap)
_AM_DECL_TEX_COMMON(2, gRoughnessMap)
_AM_DECL_TEX_COMMON(3, gMetalnessMap)
_AM_DECL_TEX_COMMON(4, gEmissiveMap)
_AM_DECL_TEX_COMMON(5, gAOMap)
_AM_DECL_TEX_COMMON(6, gAlphaMap)

#ifdef AM_STAGE_VS
#define _AM_DECL_TEX_VS(IDX, TEX, SAMP) \
    vec4 _amSampleTexVS_##IDX(vec2 uv) { return sampleMyGoTextureVS(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), gUserTexInfo[IDX].z > 0.5); } \
    vec4 _amSampleTexRawVS_##IDX(vec2 uv) { return sampleMyGoTextureVS(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), false); }

_AM_DECL_TEX_VS(0, gAlbedoMap,    gMatSamp)
_AM_DECL_TEX_VS(1, gNormalMap,    gUserSamp1)
_AM_DECL_TEX_VS(2, gRoughnessMap, gUserSamp2)
_AM_DECL_TEX_VS(3, gMetalnessMap, gUserSamp3)
_AM_DECL_TEX_VS(4, gEmissiveMap,  gUserSamp4)
_AM_DECL_TEX_VS(5, gAOMap,        gUserSamp5)
_AM_DECL_TEX_VS(6, gAlphaMap,     gUserSamp6)
#endif

#ifdef AM_STAGE_PS
#define _AM_DECL_TEX_PS(IDX, TEX, SAMP) \
    vec4 _amSampleTexPS_##IDX(vec2 uv) { return sampleMyGoTexture(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), gUserTexInfo[IDX].z > 0.5); } \
    vec4 _amSampleTexRawPS_##IDX(vec2 uv) { return sampleMyGoTexture(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), false); }

_AM_DECL_TEX_PS(0, gAlbedoMap,    gMatSamp)
_AM_DECL_TEX_PS(1, gNormalMap,    gUserSamp1)
_AM_DECL_TEX_PS(2, gRoughnessMap, gUserSamp2)
_AM_DECL_TEX_PS(3, gMetalnessMap, gUserSamp3)
_AM_DECL_TEX_PS(4, gEmissiveMap,  gUserSamp4)
_AM_DECL_TEX_PS(5, gAOMap,        gUserSamp5)
_AM_DECL_TEX_PS(6, gAlphaMap,     gUserSamp6)

float _amEvalShadow(SurfCtx3D ctx) { return evalShadow(ctx.worldPos, ctx.worldNormal, ctx.fragCoord); }
vec3 _amEvalPBR(SurfCtx3D ctx, vec3 albedo, float rough, float metal, vec3 normalW) {
    vec3 N = length(normalW) > 1e-6 ? normalize(normalW) : ctx.worldNormal;
    return evalScenePBR(ctx.worldPos, N, ctx.viewDir, ctx.fragCoord, albedo, rough, metal, 1.0, 0.0, 0.1, gPBR1.x);
}
vec3 _amEnvDiffuse(vec3 dir) { return evalEnvDiffuse(dir); }
vec3 _amEnvSpecular(vec3 dir, float rough) { return evalEnvSpecular(dir, rough); }
#endif

// === CUSTOM_VS_ENTRIES ===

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

void main() {
    vec4 wp;
    VSOut o = buildVSOutCore(inPos, inNormal, inUV, inW0, inW1, inW2, inW3, inInstCol, inInstEmis, inTangent, uint(gl_InstanceIndex), wp);
    VertCtx3D vc;
    vc.localPos = inPos;
    vc.worldPos = wp.xyz;
    vc.localNormal = inNormal;
    vc.worldNormal = o.normalW;
    vc.uv = inUV;
    vc.instanceIndex = int(gl_InstanceIndex);
    vc.instanceColor = inInstCol;
    vc.instanceEmissive = inInstEmis;
    vec3 dispPos = _user_displace(vc);
    o.worldPos = dispPos;
#ifdef AM_SHADOW_PASS
    gl_Position = gLightViewProj * vec4(dispPos, 1.0);
#else
    gl_Position = gViewProj * vec4(dispPos, 1.0);
#endif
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

// === CUSTOM_PS_ENTRIES ===

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_instCol;
layout(location = 2) in vec3 v_worldPos;
layout(location = 3) in vec3 v_normalW;
layout(location = 4) in vec4 v_instEmis;
layout(location = 5) in vec4 v_tangentW;
layout(location = 6) in vec3 v_localPos;
layout(location = 7) in vec3 v_localNrm;
layout(location = 8) flat in uint v_instIdx;
#if !defined(AM_SHADOW_PASS) || defined(AM_SHADOW_VSM)
layout(location = 0) out vec4 outColor;
#endif

SurfCtx3D _amBuildSurfCtx() {
    vec3 N = length(v_normalW) > 1e-6 ? normalize(v_normalW) : vec3(0.0, 1.0, 0.0);
    if (gFlags0.z > 0.5) {
        vec3 fn = cross(dFdx(v_worldPos), dFdy(v_worldPos));
        if (length(fn) > 1e-6) N = normalize(fn);
    }
    if (!gl_FrontFacing) N = -N;
    SurfCtx3D ctx;
    ctx.localPos = v_localPos;
    ctx.worldPos = v_worldPos;
    ctx.localNormal = length(v_localNrm) > 1e-6 ? normalize(v_localNrm) : vec3(0.0, 1.0, 0.0);
    ctx.worldNormal = N;
    ctx.worldTangent = length(v_tangentW.xyz) > 1e-6 ? normalize(v_tangentW.xyz) : vec3(1.0, 0.0, 0.0);
    ctx.uv = v_uv;
    ctx.viewDir = normalize(gCameraPos.xyz - v_worldPos);
    ctx.cameraPos = gCameraPos.xyz;
    ctx.fragCoord = gl_FragCoord.xy;
    ctx.frontFacing = gl_FrontFacing;
    ctx.instanceIndex = int(v_instIdx);
    ctx.instanceColor = v_instCol;
    ctx.instanceEmissive = v_instEmis;
    ctx.keyLightDir = gLightCounts.x > 0u ? normalize(gDirDir[0].xyz) : normalize(vec3(0.4, 0.8, 0.5));
    ctx.keyLightColor = gLightCounts.x > 0u ? gDirColor[0].rgb : vec3(1.0, 1.0, 1.0);
    float hemiW = dot(N, normalize(gHemiDir.xyz)) * 0.5 + 0.5;
    ctx.ambientColor = gAmbient.rgb + mix(gHemiGround.rgb, gHemiSky.rgb, hemiW);
    return ctx;
}

vec4 _amRunCustomSurface() {
    vec4 res = _user_surface(_amBuildSurfCtx());
    if (gPBR1.z > 0.0 && res.a < gPBR1.z) discard;
    return res;
}

void main() {
#ifndef AM_SHADOW_PASS
    vec4 res = _amRunCustomSurface();
    vec3 col = applySceneFog(res.rgb, v_worldPos);
    outColor = vec4(col, gFlags1.z > 0.5 ? saturate(res.a) : 1.0);
#elif defined(AM_SHADOW_VSM)
    float d = gl_FragCoord.z;
    float dx = dFdx(d), dy = dFdy(d);
    _amRunCustomSurface();
    outColor = evalVSMMoments(d, dx, dy);
#else
    _amRunCustomSurface();
#endif
}
