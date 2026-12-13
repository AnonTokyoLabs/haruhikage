// Custom 3D shader MSL shell template (Metal 2.0+).

inline VSOut buildVSOutBase(Vertex3D v, Instance3D inst, float4 tangent, uint instanceID, constant Material3D& mat, thread float4& wpOut) {
    return buildVSOutCore(float3(v.pos), float3(v.normal), float2(v.uv), inst.w0, inst.w1, inst.w2, inst.w3, inst.instCol, inst.instEmis, tangent, instanceID, wpOut, mat);
}

struct UserTexMeta { float4 gUserTexInfo[7]; };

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

template<typename T> inline T _amMod(T x, T y) { return x - y * floor(x / y); }
template<typename T> inline T _amPow(T x, T y) { return pow(x, y); }
template<typename T> inline T _amMin(T a, T b) { return min(a, b); }
template<typename T> inline T _amMax(T a, T b) { return max(a, b); }
template<typename T> inline T _amStep(T e, T x) { return step(e, x); }
template<typename T> inline T _amSmoothstep(T a, T b, T x) { return smoothstep(a, b, x); }
template<typename T> inline T _amClamp(T x, T a, T b) { return clamp(x, a, b); }
template<typename T> inline T _amMix(T a, T b, T t) { return mix(a, b, t); }
#define _AM_VEC_OPS(V) \
    inline V _amMod(V x, float y) { return x - V(y) * floor(x / V(y)); } \
    inline V _amPow(V x, float y) { return pow(x, V(y)); } \
    inline V _amMin(V a, float b) { return min(a, V(b)); } \
    inline V _amMin(float a, V b) { return min(V(a), b); } \
    inline V _amMax(V a, float b) { return max(a, V(b)); } \
    inline V _amMax(float a, V b) { return max(V(a), b); } \
    inline V _amStep(float e, V x) { return step(V(e), x); } \
    inline V _amSmoothstep(float a, float b, V x) { return smoothstep(V(a), V(b), x); } \
    inline V _amClamp(V x, float a, float b) { return clamp(x, V(a), V(b)); } \
    inline V _amMix(V a, V b, float t) { return mix(a, b, V(t)); }
_AM_VEC_OPS(float2)
_AM_VEC_OPS(float3)
_AM_VEC_OPS(float4)

inline float2 _amAdjUV(float2 uv, float4 info) {
    if (info.w > 0.5f) uv.y = 1.0f - uv.y;
    return uv;
}

inline float4 _amTexLoad(texture2d<float> tex, float2 px, float4 info) {
    int2 dim = max(int2(info.xy), int2(1, 1));
    int2 ip = clamp(int2(px), int2(0, 0), dim - int2(1, 1));
    return decodeMyGoSample(tex.read(uint2(ip), 0), info.z > 0.5f);
}

#define _AM_VS_PARAMS \
    thread const _AmUserU& _u, constant UserTexMeta& _texMeta, \
    texture2d<float> _gTex0, texture2d<float> _gTex1, texture2d<float> _gTex2, \
    texture2d<float> _gTex3, texture2d<float> _gTex4, texture2d<float> _gTex5, texture2d<float> _gTex6, \
    sampler _gSamp0, sampler _gSamp1, sampler _gSamp2, sampler _gSamp3, sampler _gSamp4, sampler _gSamp5, sampler _gSamp6

#define _AM_VS_ARGS \
    _u, _texMeta, _gTex0, _gTex1, _gTex2, _gTex3, _gTex4, _gTex5, _gTex6, \
    _gSamp0, _gSamp1, _gSamp2, _gSamp3, _gSamp4, _gSamp5, _gSamp6

#define _AM_PS_PARAMS \
    thread const _AmUserU& _u, \
    constant Frame3D& frame, constant Lights3D& lights, constant Material3D& mat, constant UserTexMeta& _texMeta, \
    texture2d<float> _gTex0, texture2d<float> _gTex1, texture2d<float> _gTex2, \
    texture2d<float> _gTex3, texture2d<float> _gTex4, texture2d<float> _gTex5, texture2d<float> _gTex6, \
    depth2d<float> gShadowDepth, texture2d<float> gShadowVSM, \
    texture2d<float> gIBLIrradiance, texture2d<float> gIBLPrefilter, texture2d<float> gBRDFLUT, \
    sampler _gSamp0, sampler _gSamp1, sampler _gSamp2, sampler _gSamp3, sampler _gSamp4, sampler _gSamp5, sampler _gSamp6, \
    sampler gShadowCmpSamp, sampler gClampSamp, sampler gIBLSamp

#define _AM_PS_ARGS \
    _u, frame, lights, mat, _texMeta, \
    _gTex0, _gTex1, _gTex2, _gTex3, _gTex4, _gTex5, _gTex6, \
    gShadowDepth, gShadowVSM, gIBLIrradiance, gIBLPrefilter, gBRDFLUT, \
    _gSamp0, _gSamp1, _gSamp2, _gSamp3, _gSamp4, _gSamp5, _gSamp6, \
    gShadowCmpSamp, gClampSamp, gIBLSamp

#define _AM_T(I, px) _amTexLoad(_gTex##I, (px), _texMeta.gUserTexInfo[I])
#define _amTexAt_0(px) _AM_T(0, px)
#define _amTexAt_1(px) _AM_T(1, px)
#define _amTexAt_2(px) _AM_T(2, px)
#define _amTexAt_3(px) _AM_T(3, px)
#define _amTexAt_4(px) _AM_T(4, px)
#define _amTexAt_5(px) _AM_T(5, px)
#define _amTexAt_6(px) _AM_T(6, px)
#define _amTexSize_0() (_texMeta.gUserTexInfo[0].xy)
#define _amTexSize_1() (_texMeta.gUserTexInfo[1].xy)
#define _amTexSize_2() (_texMeta.gUserTexInfo[2].xy)
#define _amTexSize_3() (_texMeta.gUserTexInfo[3].xy)
#define _amTexSize_4() (_texMeta.gUserTexInfo[4].xy)
#define _amTexSize_5() (_texMeta.gUserTexInfo[5].xy)
#define _amTexSize_6() (_texMeta.gUserTexInfo[6].xy)

#ifdef AM_STAGE_VS
#define _AM_SV(I, uv, srgb) sampleMyGoTextureVS(_gTex##I, _gSamp##I, _amAdjUV((uv), _texMeta.gUserTexInfo[I]), srgb)
#define _amSampleTexVS_0(uv) _AM_SV(0, uv, _texMeta.gUserTexInfo[0].z > 0.5f)
#define _amSampleTexVS_1(uv) _AM_SV(1, uv, _texMeta.gUserTexInfo[1].z > 0.5f)
#define _amSampleTexVS_2(uv) _AM_SV(2, uv, _texMeta.gUserTexInfo[2].z > 0.5f)
#define _amSampleTexVS_3(uv) _AM_SV(3, uv, _texMeta.gUserTexInfo[3].z > 0.5f)
#define _amSampleTexVS_4(uv) _AM_SV(4, uv, _texMeta.gUserTexInfo[4].z > 0.5f)
#define _amSampleTexVS_5(uv) _AM_SV(5, uv, _texMeta.gUserTexInfo[5].z > 0.5f)
#define _amSampleTexVS_6(uv) _AM_SV(6, uv, _texMeta.gUserTexInfo[6].z > 0.5f)
#define _amSampleTexRawVS_0(uv) _AM_SV(0, uv, false)
#define _amSampleTexRawVS_1(uv) _AM_SV(1, uv, false)
#define _amSampleTexRawVS_2(uv) _AM_SV(2, uv, false)
#define _amSampleTexRawVS_3(uv) _AM_SV(3, uv, false)
#define _amSampleTexRawVS_4(uv) _AM_SV(4, uv, false)
#define _amSampleTexRawVS_5(uv) _AM_SV(5, uv, false)
#define _amSampleTexRawVS_6(uv) _AM_SV(6, uv, false)
#endif

#ifdef AM_STAGE_PS
#define _AM_SP(I, uv, srgb) sampleMyGoTexture(_gTex##I, _gSamp##I, _amAdjUV((uv), _texMeta.gUserTexInfo[I]), srgb)
#define _amSampleTexPS_0(uv) _AM_SP(0, uv, _texMeta.gUserTexInfo[0].z > 0.5f)
#define _amSampleTexPS_1(uv) _AM_SP(1, uv, _texMeta.gUserTexInfo[1].z > 0.5f)
#define _amSampleTexPS_2(uv) _AM_SP(2, uv, _texMeta.gUserTexInfo[2].z > 0.5f)
#define _amSampleTexPS_3(uv) _AM_SP(3, uv, _texMeta.gUserTexInfo[3].z > 0.5f)
#define _amSampleTexPS_4(uv) _AM_SP(4, uv, _texMeta.gUserTexInfo[4].z > 0.5f)
#define _amSampleTexPS_5(uv) _AM_SP(5, uv, _texMeta.gUserTexInfo[5].z > 0.5f)
#define _amSampleTexPS_6(uv) _AM_SP(6, uv, _texMeta.gUserTexInfo[6].z > 0.5f)
#define _amSampleTexRawPS_0(uv) _AM_SP(0, uv, false)
#define _amSampleTexRawPS_1(uv) _AM_SP(1, uv, false)
#define _amSampleTexRawPS_2(uv) _AM_SP(2, uv, false)
#define _amSampleTexRawPS_3(uv) _AM_SP(3, uv, false)
#define _amSampleTexRawPS_4(uv) _AM_SP(4, uv, false)
#define _amSampleTexRawPS_5(uv) _AM_SP(5, uv, false)
#define _amSampleTexRawPS_6(uv) _AM_SP(6, uv, false)
#define _amEvalShadow(ctx) evalShadow((ctx).worldPos, (ctx).worldNormal, (ctx).fragCoord, frame, mat, gShadowDepth, gShadowVSM, gShadowCmpSamp, gClampSamp)
#define _amEvalPBR(ctx, albedo, rough, metal, normalW) evalScenePBR((ctx).worldPos, (length(normalW) > 1e-6f ? normalize(normalW) : (ctx).worldNormal), (ctx).viewDir, (ctx).fragCoord, (albedo), (rough), (metal), 1.0f, 0.0f, 0.1f, mat.gPBR1.x, frame, lights, mat, gShadowDepth, gShadowVSM, gIBLIrradiance, gIBLPrefilter, gBRDFLUT, gShadowCmpSamp, gClampSamp, gIBLSamp)
#define _amEnvDiffuse(dir) evalEnvDiffuse((dir), frame, gIBLIrradiance, gIBLSamp)
#define _amEnvSpecular(dir, rough) evalEnvSpecular((dir), (rough), frame, gIBLPrefilter, gIBLSamp)
#endif

// === EMPTY_UNIFORMS ===

struct _AmUserU { int _dummy; };
inline _AmUserU _amLoadUserU(constant float4* _amURegs) { (void)_amURegs; _AmUserU u; u._dummy = 0; return u; }

// === CUSTOM_VS_ENTRIES ===

#define _AM_VS_ENTRY_PARAMS \
    uint vid [[vertex_id]], uint iid [[instance_id]], \
    constant Frame3D& frame [[buffer(0)]], constant Material3D& mat [[buffer(2)]], \
    constant float4* _amURegs [[buffer(3)]], constant UserTexMeta& _texMeta [[buffer(4)]], \
    device const Vertex3D* verts [[buffer(5)]], device const Instance3D* insts [[buffer(6)]], device const float4* tangents [[buffer(7)]], \
    texture2d<float> _gTex0 [[texture(0)]], texture2d<float> _gTex1 [[texture(1)]], texture2d<float> _gTex2 [[texture(2)]], \
    texture2d<float> _gTex3 [[texture(3)]], texture2d<float> _gTex4 [[texture(4)]], texture2d<float> _gTex5 [[texture(5)]], texture2d<float> _gTex6 [[texture(6)]], \
    sampler _gSamp0 [[sampler(0)]], sampler _gSamp1 [[sampler(4)]], sampler _gSamp2 [[sampler(5)]], \
    sampler _gSamp3 [[sampler(6)]], sampler _gSamp4 [[sampler(7)]], sampler _gSamp5 [[sampler(8)]], sampler _gSamp6 [[sampler(9)]]

inline VSOut _amEvalCustomVS(float4x4 vp, uint vid, uint iid, constant Material3D& mat, constant float4* _amURegs,
    device const Vertex3D* verts, device const Instance3D* insts, device const float4* tangents, _AM_VS_PARAMS) {
    float4 tan = mat.gFlags0.w > 0.5f ? tangents[vid] : tangents[0];
    float4 wp;
    Vertex3D v = verts[vid];
    Instance3D inst = insts[iid];
    VSOut o = buildVSOutBase(v, inst, tan, iid, mat, wp);
    VertCtx3D vc;
    vc.localPos = float3(v.pos); vc.worldPos = wp.xyz; vc.localNormal = float3(v.normal);
    vc.worldNormal = o.normalW; vc.uv = float2(v.uv); vc.instanceIndex = int(iid);
    vc.instanceColor = inst.instCol; vc.instanceEmissive = inst.instEmis;
    float3 dispPos = _user_displace(_AM_VS_ARGS, vc);
    o.worldPos = dispPos;
    o.clipPos = vp * float4(dispPos, 1.0f);
    return o;
}

vertex VSOut vs3d_custom(_AM_VS_ENTRY_PARAMS) {
    _AmUserU _u = _amLoadUserU(_amURegs);
    return _amEvalCustomVS(frame.gViewProj, vid, iid, mat, _amURegs, verts, insts, tangents, _AM_VS_ARGS);
}

vertex VSOut vs3d_custom_shadow(_AM_VS_ENTRY_PARAMS) {
    _AmUserU _u = _amLoadUserU(_amURegs);
    return _amEvalCustomVS(frame.gLightViewProj, vid, iid, mat, _amURegs, verts, insts, tangents, _AM_VS_ARGS);
}

// === CUSTOM_PS_ENTRIES ===

#define _AM_PS_ENTRY_PARAMS \
    VSOut i [[stage_in]], bool isFrontFace [[front_facing]], \
    constant Frame3D& frame [[buffer(0)]], constant Lights3D& lights [[buffer(1)]], constant Material3D& mat [[buffer(2)]], \
    constant float4* _amURegs [[buffer(3)]], constant UserTexMeta& _texMeta [[buffer(4)]], \
    texture2d<float> _gTex0 [[texture(0)]], texture2d<float> _gTex1 [[texture(1)]], texture2d<float> _gTex2 [[texture(2)]], \
    texture2d<float> _gTex3 [[texture(3)]], texture2d<float> _gTex4 [[texture(4)]], texture2d<float> _gTex5 [[texture(5)]], texture2d<float> _gTex6 [[texture(6)]], \
    depth2d<float> gShadowDepth [[texture(7)]], texture2d<float> gShadowVSM [[texture(8)]], \
    texture2d<float> gIBLIrradiance [[texture(9)]], texture2d<float> gIBLPrefilter [[texture(10)]], texture2d<float> gBRDFLUT [[texture(11)]], \
    sampler _gSamp0 [[sampler(0)]], sampler gShadowCmpSamp [[sampler(1)]], sampler gClampSamp [[sampler(2)]], sampler gIBLSamp [[sampler(3)]], \
    sampler _gSamp1 [[sampler(4)]], sampler _gSamp2 [[sampler(5)]], sampler _gSamp3 [[sampler(6)]], \
    sampler _gSamp4 [[sampler(7)]], sampler _gSamp5 [[sampler(8)]], sampler _gSamp6 [[sampler(9)]]

inline SurfCtx3D _amBuildSurfCtx(VSOut i, bool isFrontFace, constant Frame3D& frame, constant Lights3D& lights, constant Material3D& mat) {
    float3 N = length(i.normalW) > 1e-6f ? normalize(i.normalW) : float3(0.0f, 1.0f, 0.0f);
    if (mat.gFlags0.z > 0.5f) {
        float3 fn = cross(dfdx(i.worldPos), dfdy(i.worldPos));
        if (length(fn) > 1e-6f) N = normalize(fn);
    }
    if (!isFrontFace) N = -N;
    SurfCtx3D ctx;
    ctx.localPos = i.localPos; ctx.worldPos = i.worldPos;
    ctx.localNormal = length(i.localNrm) > 1e-6f ? normalize(i.localNrm) : float3(0.0f, 1.0f, 0.0f);
    ctx.worldNormal = N;
    ctx.worldTangent = length(i.tangentW.xyz) > 1e-6f ? normalize(i.tangentW.xyz) : float3(1.0f, 0.0f, 0.0f);
    ctx.uv = i.uv; ctx.viewDir = normalize(frame.gCameraPos.xyz - i.worldPos);
    ctx.cameraPos = frame.gCameraPos.xyz; ctx.fragCoord = i.clipPos.xy; ctx.frontFacing = isFrontFace;
    ctx.instanceIndex = int(i.instIdx); ctx.instanceColor = i.instCol; ctx.instanceEmissive = i.instEmis;
    ctx.keyLightDir = lights.gLightCounts.x > 0u ? normalize(lights.gDirDir[0].xyz) : normalize(float3(0.4f, 0.8f, 0.5f));
    ctx.keyLightColor = lights.gLightCounts.x > 0u ? lights.gDirColor[0].rgb : float3(1.0f);
    float hemiW = dot(N, normalize(lights.gHemiDir.xyz)) * 0.5f + 0.5f;
    ctx.ambientColor = lights.gAmbient.rgb + mix(lights.gHemiGround.rgb, lights.gHemiSky.rgb, hemiW);
    return ctx;
}

inline float4 _amRunCustomSurface(VSOut i, bool isFrontFace, _AM_PS_PARAMS) {
    float4 res = _user_surface(_AM_PS_ARGS, _amBuildSurfCtx(i, isFrontFace, frame, lights, mat));
    if (mat.gPBR1.z > 0.0f && res.a < mat.gPBR1.z) discard_fragment();
    return res;
}

#ifndef AM_SHADOW_PASS
fragment float4 ps3d_custom(_AM_PS_ENTRY_PARAMS) {
    _AmUserU _u = _amLoadUserU(_amURegs);
    float4 res = _amRunCustomSurface(i, isFrontFace, _AM_PS_ARGS);
    float3 col = applySceneFog(res.rgb, i.worldPos, frame, mat);
    return float4(col, mat.gFlags1.z > 0.5f ? saturate(res.a) : 1.0f);
}
#else
fragment void ps3d_custom_shadow_pcf(_AM_PS_ENTRY_PARAMS) {
    _AmUserU _u = _amLoadUserU(_amURegs);
    _amRunCustomSurface(i, isFrontFace, _AM_PS_ARGS);
}

fragment float4 ps3d_custom_shadow_vsm(_AM_PS_ENTRY_PARAMS) {
    float d = i.clipPos.z;
    float dx = dfdx(d), dy = dfdy(d);
    _AmUserU _u = _amLoadUserU(_amURegs);
    _amRunCustomSurface(i, isFrontFace, _AM_PS_ARGS);
    return evalVSMMoments(d, dx, dy);
}
#endif
