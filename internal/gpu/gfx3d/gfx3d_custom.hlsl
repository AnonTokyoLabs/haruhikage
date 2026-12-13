// Custom 3D shader HLSL shell template (D3D11 / Vulkan).

VSOut buildVSOutBase(VSIn v, out float4 wpOut) {
    return buildVSOutCore(v.pos, v.normal, v.uv, v.w0, v.w1, v.w2, v.w3, v.instCol, v.instEmis, v.tangent, v.instanceID, wpOut);
}

cbuffer UserTexMeta : register(b4) {
    float4 gUserTexInfo[7];
};

SamplerState gUserSamp1 : register(s4);
SamplerState gUserSamp2 : register(s5);
SamplerState gUserSamp3 : register(s6);
SamplerState gUserSamp4 : register(s7);
SamplerState gUserSamp5 : register(s8);
SamplerState gUserSamp6 : register(s9);

struct VertCtx3D {
    float3 localPos;
    float3 worldPos;
    float3 localNormal;
    float3 worldNormal;
    float2 uv;
    int    instanceIndex;
    float4 instanceColor;
    float4 instanceEmissive;
};

struct SurfCtx3D {
    float3 localPos;
    float3 worldPos;
    float3 localNormal;
    float3 worldNormal;
    float3 worldTangent;
    float2 uv;
    float3 viewDir;
    float3 cameraPos;
    float2 fragCoord;
    bool   frontFacing;
    int    instanceIndex;
    float4 instanceColor;
    float4 instanceEmissive;
    float3 keyLightDir;
    float3 keyLightColor;
    float3 ambientColor;
};

#define _amMod(x, y) ((x) - (y) * floor((x) / (y)))

float2 _amAdjUV(float2 uv, float4 info) {
    if (info.w > 0.5) uv.y = 1.0 - uv.y;
    return uv;
}

float4 _amTexLoad(Texture2D tex, float2 px, float4 info) {
    int2 dim = max(int2(info.xy), int2(1, 1));
    int2 ip = clamp(int2(px), int2(0, 0), dim - int2(1, 1));
    return decodeMyGoSample(tex.Load(int3(ip, 0)), info.z > 0.5);
}

#define _AM_DECL_TEX_COMMON(IDX, TEX) \
    float4 _amTexAt_##IDX(float2 px) { return _amTexLoad(TEX, px, gUserTexInfo[IDX]); } \
    float2 _amTexSize_##IDX() { return gUserTexInfo[IDX].xy; }

_AM_DECL_TEX_COMMON(0, gAlbedoMap)
_AM_DECL_TEX_COMMON(1, gNormalMap)
_AM_DECL_TEX_COMMON(2, gRoughnessMap)
_AM_DECL_TEX_COMMON(3, gMetalnessMap)
_AM_DECL_TEX_COMMON(4, gEmissiveMap)
_AM_DECL_TEX_COMMON(5, gAOMap)
_AM_DECL_TEX_COMMON(6, gAlphaMap)

#ifdef AM_STAGE_VS
#define _AM_DECL_TEX_VS(IDX, TEX, SAMP) \
    float4 _amSampleTexVS_##IDX(float2 uv) { return sampleMyGoTextureVS(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), gUserTexInfo[IDX].z > 0.5); } \
    float4 _amSampleTexRawVS_##IDX(float2 uv) { return sampleMyGoTextureVS(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), false); }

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
    float4 _amSampleTexPS_##IDX(float2 uv) { return sampleMyGoTexture(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), gUserTexInfo[IDX].z > 0.5); } \
    float4 _amSampleTexRawPS_##IDX(float2 uv) { return sampleMyGoTexture(TEX, SAMP, _amAdjUV(uv, gUserTexInfo[IDX]), false); }

_AM_DECL_TEX_PS(0, gAlbedoMap,    gMatSamp)
_AM_DECL_TEX_PS(1, gNormalMap,    gUserSamp1)
_AM_DECL_TEX_PS(2, gRoughnessMap, gUserSamp2)
_AM_DECL_TEX_PS(3, gMetalnessMap, gUserSamp3)
_AM_DECL_TEX_PS(4, gEmissiveMap,  gUserSamp4)
_AM_DECL_TEX_PS(5, gAOMap,        gUserSamp5)
_AM_DECL_TEX_PS(6, gAlphaMap,     gUserSamp6)

float _amEvalShadow(SurfCtx3D ctx) { return evalShadow(ctx.worldPos, ctx.worldNormal, ctx.fragCoord); }
float3 _amEvalPBR(SurfCtx3D ctx, float3 albedo, float rough, float metal, float3 normalW) {
    float3 N = length(normalW) > 1e-6 ? normalize(normalW) : ctx.worldNormal;
    return evalScenePBR(ctx.worldPos, N, ctx.viewDir, ctx.fragCoord, albedo, rough, metal, 1.0, 0.0, 0.1, gPBR1.x);
}
float3 _amEnvDiffuse(float3 dir) { return evalEnvDiffuse(dir); }
float3 _amEnvSpecular(float3 dir, float rough) { return evalEnvSpecular(dir, rough); }
#endif

// === CUSTOM_VS_ENTRIES ===

VSOut _amEvalCustomVS(VSIn v, column_major float4x4 vp) {
    float4 wp;
    VSOut o = buildVSOutBase(v, wp);
    VertCtx3D vc;
    vc.localPos = v.pos;
    vc.worldPos = wp.xyz;
    vc.localNormal = v.normal;
    vc.worldNormal = o.normalW;
    vc.uv = v.uv;
    vc.instanceIndex = (int)v.instanceID;
    vc.instanceColor = v.instCol;
    vc.instanceEmissive = v.instEmis;
    float3 dispPos = _user_displace(vc);
    o.worldPos = dispPos;
    o.clipPos = mul(vp, float4(dispPos, 1.0));
    return o;
}

VSOut vs3d_custom(VSIn v)        { return _amEvalCustomVS(v, gViewProj); }
VSOut vs3d_custom_shadow(VSIn v) { return _amEvalCustomVS(v, gLightViewProj); }

// === CUSTOM_PS_ENTRIES ===

SurfCtx3D _amBuildSurfCtx(VSOut i, bool isFrontFace) {
    float3 N = length(i.normalW) > 1e-6 ? normalize(i.normalW) : float3(0.0, 1.0, 0.0);
    if (gFlags0.z > 0.5) {
        float3 fn = cross(ddx(i.worldPos), ddy(i.worldPos));
        if (length(fn) > 1e-6) N = normalize(fn);
    }
    if (!isFrontFace) N = -N;
    SurfCtx3D ctx;
    ctx.localPos = i.localPos;
    ctx.worldPos = i.worldPos;
    ctx.localNormal = length(i.localNrm) > 1e-6 ? normalize(i.localNrm) : float3(0.0, 1.0, 0.0);
    ctx.worldNormal = N;
    ctx.worldTangent = length(i.tangentW.xyz) > 1e-6 ? normalize(i.tangentW.xyz) : float3(1.0, 0.0, 0.0);
    ctx.uv = i.uv;
    ctx.viewDir = normalize(gCameraPos.xyz - i.worldPos);
    ctx.cameraPos = gCameraPos.xyz;
    ctx.fragCoord = i.clipPos.xy;
    ctx.frontFacing = isFrontFace;
    ctx.instanceIndex = (int)i.instIdx;
    ctx.instanceColor = i.instCol;
    ctx.instanceEmissive = i.instEmis;
    ctx.keyLightDir = gLightCounts.x > 0u ? normalize(gDirDir[0].xyz) : normalize(float3(0.4, 0.8, 0.5));
    ctx.keyLightColor = gLightCounts.x > 0u ? gDirColor[0].rgb : float3(1.0, 1.0, 1.0);
    float hemiW = dot(N, normalize(gHemiDir.xyz)) * 0.5 + 0.5;
    ctx.ambientColor = gAmbient.rgb + lerp(gHemiGround.rgb, gHemiSky.rgb, hemiW);
    return ctx;
}

float4 _amRunCustomSurface(VSOut i, bool isFrontFace) {
    float4 res = _user_surface(_amBuildSurfCtx(i, isFrontFace));
    if (gPBR1.z > 0.0) clip(res.a - gPBR1.z);
    return res;
}

#ifndef AM_SHADOW_PASS
float4 ps3d_custom(VSOut i, bool isFrontFace : SV_IsFrontFace) : SV_Target {
    float4 res = _amRunCustomSurface(i, isFrontFace);
    float3 col = applySceneFog(res.rgb, i.worldPos);
    return float4(col, gFlags1.z > 0.5 ? saturate(res.a) : 1.0);
}
#else
void ps3d_custom_shadow_pcf(VSOut i, bool isFrontFace : SV_IsFrontFace) {
    _amRunCustomSurface(i, isFrontFace);
}

float4 ps3d_custom_shadow_vsm(VSOut i, bool isFrontFace : SV_IsFrontFace) : SV_Target {
    float d = i.clipPos.z;
    float dx = ddx(d), dy = ddy(d);
    _amRunCustomSurface(i, isFrontFace);
    return evalVSMMoments(d, dx, dy);
}
#endif
