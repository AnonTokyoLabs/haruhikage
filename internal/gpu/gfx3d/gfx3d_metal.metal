// Hardware 3D PBR, Toon, Edge, Shadow, IBL & Post-Process MSL (Metal 2.0+).
#include <metal_stdlib>
using namespace metal;

#define S_CONST constant
#define S_FN inline
#define S_OUT(T, name) thread T& name
#define V3(x) float3(x)
#define S_MIX(a, b, t) mix((a), (b), (t))
#define S_FRAC(x) fract(x)
#define S_DDX(x) dfdx(x)
#define S_DDY(x) dfdy(x)
#define S_DISCARD_IF_NEG(x) do { if ((x) < 0.0f) discard_fragment(); } while (0)
#define S_UNROLL
#define S_MUL(m, v) ((m) * (v))
#define S_MAT3_ROWS(a,b,c, d,e,f, g,h,i) float3x3(float3(a,d,g), float3(b,e,h), float3(c,f,i))
#define S_VEC2_ARRAY_BEGIN {
#define S_VEC2_ARRAY_END }
#define S_TEX2D texture2d<float>
#define S_SAMP sampler
#define S_SAMPLE(t, s, uv) (t).sample((s), (uv))
#define S_SAMPLE_LOD(t, s, uv, lod) (t).sample((s), (uv), level(lod))
#define S_SAMPLE_CMP(t, s, uv, d) (t).sample_compare((s), (uv), (d))
#define S_LOAD(t, ip) (t).read(uint2(ip), 0)
#define S_LOAD_MS(t, ip, s) (t).read(uint2(ip), (s))
#define U_FRAME(x) frame.x
#define U_LIGHT(x) lights.x
#define U_MAT(x) mat.x
#define U_EXTRA(x) extra.x
#define P_MAT , constant Material3D& mat
#define A_MAT , mat
#define P_FRAME , constant Frame3D& frame
#define A_FRAME , frame
#define P_FRAME_MAT , constant Frame3D& frame, constant Material3D& mat
#define A_FRAME_MAT , frame, mat
#define P_EXTRA , constant Extra3D& extra
#define A_EXTRA , extra
#define P_SHADOW , constant Frame3D& frame, constant Material3D& mat, depth2d<float> gShadowDepth, texture2d<float> gShadowVSM, sampler gShadowCmpSamp, sampler gClampSamp
#define A_SHADOW , frame, mat, gShadowDepth, gShadowVSM, gShadowCmpSamp, gClampSamp
#define P_ENV_DIFF , constant Frame3D& frame, texture2d<float> gIBLIrradiance, sampler gIBLSamp
#define A_ENV_DIFF , frame, gIBLIrradiance, gIBLSamp
#define P_ENV_SPEC , constant Frame3D& frame, texture2d<float> gIBLPrefilter, sampler gIBLSamp
#define A_ENV_SPEC , frame, gIBLPrefilter, gIBLSamp
#define P_PBR , constant Frame3D& frame, constant Lights3D& lights, constant Material3D& mat, depth2d<float> gShadowDepth, texture2d<float> gShadowVSM, texture2d<float> gIBLIrradiance, texture2d<float> gIBLPrefilter, texture2d<float> gBRDFLUT, sampler gShadowCmpSamp, sampler gClampSamp, sampler gIBLSamp
#define A_PBR , frame, lights, mat, gShadowDepth, gShadowVSM, gIBLIrradiance, gIBLPrefilter, gBRDFLUT, gShadowCmpSamp, gClampSamp, gIBLSamp
#define P_SHAD_ALPHA , constant Material3D& mat, texture2d<float> gAlbedoMap, texture2d<float> gAlphaMap, sampler gMatSamp
#define P_FORWARD , constant Frame3D& frame, constant Lights3D& lights, constant Material3D& mat, texture2d<float> gAlbedoMap, texture2d<float> gNormalMap, texture2d<float> gRoughnessMap, texture2d<float> gMetalnessMap, texture2d<float> gEmissiveMap, texture2d<float> gAOMap, texture2d<float> gAlphaMap, depth2d<float> gShadowDepth, texture2d<float> gShadowVSM, texture2d<float> gIBLIrradiance, texture2d<float> gIBLPrefilter, texture2d<float> gBRDFLUT, sampler gMatSamp, sampler gShadowCmpSamp, sampler gClampSamp, sampler gIBLSamp
#define P_POST , constant Extra3D& extra, texture2d<float> gAlbedoMap
#define P_IBL_SRC , texture2d<float> gAlbedoMap, sampler gIBLSamp
#define P_IBL_PREF , constant Extra3D& extra, texture2d<float> gAlbedoMap, sampler gIBLSamp

struct Frame3D {
    float4x4 gViewProj;
    float4x4 gInvViewProj;
    float4x4 gLightViewProj;
    float4x4 gView;
    float4   gCameraPos;
    float4   gEnvParams;
    float4   gFogColor;
    float4   gFogParams;
    float4   gShadowParams;
    float4   gShadowBias;
};

struct Lights3D {
    float4 gAmbient;
    float4 gHemiSky;
    float4 gHemiGround;
    float4 gHemiDir;
    uint4  gLightCounts;
    float4 gDirDir[4];
    float4 gDirColor[4];
    float4 gPointPos[8];
    float4 gPointColor[8];
    float4 gSpotPos[4];
    float4 gSpotDir[4];
    float4 gSpotColor[4];
    float4 gSpotExtra[4];
};

struct Material3D {
    float4 gBaseColor;
    float4 gEmissive;
    float4 gPBR0;
    float4 gPBR1;
    float4 gFlags0;
    float4 gFlags1;
    float4 gTexMask0;
    float4 gTexMask1;
    float4 gUVRow0;
    float4 gUVRow1;
};

struct Extra3D {
    float4 gExtra0;
    float4 gExtra1;
};

struct Vertex3D {
    packed_float3 pos;
    packed_float3 normal;
    packed_float2 uv;
};

struct Instance3D {
    float4 w0;
    float4 w1;
    float4 w2;
    float4 w3;
    float4 instCol;
    float4 instEmis;
};

struct ShadowVSOut {
    float4 clipPos [[position]];
    float2 uv;
    float4 instCol;
};

struct VSOut {
    float4 clipPos [[position]];
    float2 uv;
    float4 instCol;
    float3 worldPos;
    float3 normalW;
    float4 instEmis;
    float4 tangentW;
    float3 localPos;
    float3 localNrm;
    uint   instIdx [[flat]];
};

struct FSVSOut {
    float4 pos [[position]];
    float2 uv;
};

// === BUILTIN_ENTRIES ===

inline VSOut buildVSOutBase(Vertex3D v, Instance3D inst, float4 tangent, uint instanceID, constant Material3D& mat, thread float4& wpOut) {
    return buildVSOutCore(float3(v.pos), float3(v.normal), float2(v.uv), inst.w0, inst.w1, inst.w2, inst.w3, inst.instCol, inst.instEmis, tangent, instanceID, wpOut, mat);
}

vertex VSOut vs3d(
    uint vid [[vertex_id]], uint iid [[instance_id]],
    constant Frame3D& frame [[buffer(0)]], constant Material3D& mat [[buffer(2)]],
    device const Vertex3D* verts [[buffer(5)]], device const Instance3D* insts [[buffer(6)]], device const float4* tangents [[buffer(7)]]
) {
    float4 tan = mat.gFlags0.w > 0.5f ? tangents[vid] : tangents[0];
    float4 wp;
    VSOut o = buildVSOutBase(verts[vid], insts[iid], tan, iid, mat, wp);
    if (mat.gFlags0.x > 2.5f) {
        float edgeScale = mat.gFlags0.w > 0.5f ? abs(tan.w) : 1.0f;
        if (edgeScale > 1e-4f && mat.gPBR1.w > 0.0f) {
            float dist = length(frame.gCameraPos.xyz - wp.xyz);
            wp.xyz += o.normalW * (mat.gPBR1.w * edgeScale * max(dist, 0.25f) * 0.0022f);
            o.worldPos = wp.xyz;
        }
    }
    o.clipPos = frame.gViewProj * wp;
    return o;
}

vertex VSOut vs3d_shadow_full(
    uint vid [[vertex_id]], uint iid [[instance_id]],
    constant Frame3D& frame [[buffer(0)]], constant Material3D& mat [[buffer(2)]],
    device const Vertex3D* verts [[buffer(5)]], device const Instance3D* insts [[buffer(6)]], device const float4* tangents [[buffer(7)]]
) {
    float4 tan = mat.gFlags0.w > 0.5f ? tangents[vid] : tangents[0];
    float4 wp;
    VSOut o = buildVSOutBase(verts[vid], insts[iid], tan, iid, mat, wp);
    o.clipPos = frame.gLightViewProj * wp;
    return o;
}

vertex ShadowVSOut vs3d_shadow(
    uint vid [[vertex_id]], uint iid [[instance_id]],
    constant Frame3D& frame [[buffer(0)]], constant Material3D& mat [[buffer(2)]],
    device const Vertex3D* verts [[buffer(5)]], device const Instance3D* insts [[buffer(6)]]
) {
    Vertex3D v = verts[vid];
    Instance3D inst = insts[iid];
    float3 pos = float3(v.pos);
    float4 wp = inst.w0 * pos.x + inst.w1 * pos.y + inst.w2 * pos.z + inst.w3;
    ShadowVSOut o;
    o.clipPos = frame.gLightViewProj * wp;
    o.uv = transformUV(float2(v.uv), mat);
    o.instCol = inst.instCol;
    return o;
}

fragment void ps3d_shadow_pcf(
    ShadowVSOut i [[stage_in]], constant Material3D& mat [[buffer(2)]],
    texture2d<float> gAlbedoMap [[texture(0)]], texture2d<float> gAlphaMap [[texture(6)]], sampler gMatSamp [[sampler(0)]]
) {
    evalShadowAlphaTest(i.uv, i.instCol.a, mat, gAlbedoMap, gAlphaMap, gMatSamp);
}

fragment float4 ps3d_shadow_vsm(
    ShadowVSOut i [[stage_in]], constant Material3D& mat [[buffer(2)]],
    texture2d<float> gAlbedoMap [[texture(0)]], texture2d<float> gAlphaMap [[texture(6)]], sampler gMatSamp [[sampler(0)]]
) {
    float d = i.clipPos.z;
    float dx = dfdx(d), dy = dfdy(d);
    evalShadowAlphaTest(i.uv, i.instCol.a, mat, gAlbedoMap, gAlphaMap, gMatSamp);
    return evalVSMMoments(d, dx, dy);
}

fragment float4 ps3d(
    VSOut i [[stage_in]], bool isFrontFace [[front_facing]],
    constant Frame3D& frame [[buffer(0)]], constant Lights3D& lights [[buffer(1)]], constant Material3D& mat [[buffer(2)]],
    texture2d<float> gAlbedoMap [[texture(0)]], texture2d<float> gNormalMap [[texture(1)]],
    texture2d<float> gRoughnessMap [[texture(2)]], texture2d<float> gMetalnessMap [[texture(3)]],
    texture2d<float> gEmissiveMap [[texture(4)]], texture2d<float> gAOMap [[texture(5)]], texture2d<float> gAlphaMap [[texture(6)]],
    depth2d<float> gShadowDepth [[texture(7)]], texture2d<float> gShadowVSM [[texture(8)]],
    texture2d<float> gIBLIrradiance [[texture(9)]], texture2d<float> gIBLPrefilter [[texture(10)]], texture2d<float> gBRDFLUT [[texture(11)]],
    sampler gMatSamp [[sampler(0)]], sampler gShadowCmpSamp [[sampler(1)]], sampler gClampSamp [[sampler(2)]], sampler gIBLSamp [[sampler(3)]]
) {
    return evalForwardPS(i, isFrontFace, frame, lights, mat, gAlbedoMap, gNormalMap, gRoughnessMap, gMetalnessMap, gEmissiveMap, gAOMap, gAlphaMap, gShadowDepth, gShadowVSM, gIBLIrradiance, gIBLPrefilter, gBRDFLUT, gMatSamp, gShadowCmpSamp, gClampSamp, gIBLSamp);
}

vertex FSVSOut vs3d_fs(uint vid [[vertex_id]]) {
    FSVSOut o;
    float2 corner = float2(float(vid & 1u), float(vid >> 1u));
    o.pos = float4(corner.x * 2.0f - 1.0f, 1.0f - corner.y * 2.0f, 1.0f, 1.0f);
    o.uv = corner;
    return o;
}

fragment float4 ps3d_sky(FSVSOut i [[stage_in]], constant Frame3D& frame [[buffer(0)]], texture2d<float> gIBLPrefilter [[texture(10)]], sampler gIBLSamp [[sampler(3)]]) {
    return evalSkyPS(i, frame, gIBLPrefilter, gIBLSamp);
}

fragment float4 ps3d_tonemap(FSVSOut i [[stage_in]], constant Extra3D& extra [[buffer(3)]], texture2d<float> gAlbedoMap [[texture(0)]], sampler gClampSamp [[sampler(2)]]) {
    return applyToneMapOutput(gAlbedoMap.sample(gClampSamp, i.uv), extra);
}

fragment float4 ps3d_tonemap_msaa(FSVSOut i [[stage_in]], constant Extra3D& extra [[buffer(3)]], texture2d_ms<float> gMSAAHDR [[texture(12)]]) {
    uint2 px = uint2(i.pos.xy);
    uint n = max(uint(extra.gExtra0.z), 1u);
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < n; s++) acc += gMSAAHDR.read(px, s);
    return applyToneMapOutput(acc / float(n), extra);
}

fragment float4 ps3d_mitchell(FSVSOut i [[stage_in]], constant Extra3D& extra [[buffer(3)]], texture2d<float> gAlbedoMap [[texture(0)]]) {
    return evalMitchellPS(i, extra, gAlbedoMap);
}

fragment float4 ps3d_rcas(FSVSOut i [[stage_in]], constant Extra3D& extra [[buffer(3)]], texture2d<float> gAlbedoMap [[texture(0)]]) {
    return evalRCASPS(i, extra, gAlbedoMap);
}

fragment float4 ps3d_brdf_lut(FSVSOut i [[stage_in]]) { return evalBRDFLUT(i); }

fragment float4 ps3d_ibl_irradiance(FSVSOut i [[stage_in]], texture2d<float> gAlbedoMap [[texture(0)]], sampler gIBLSamp [[sampler(3)]]) {
    return evalIBLIrradiance(i, gAlbedoMap, gIBLSamp);
}

fragment float4 ps3d_ibl_prefilter(FSVSOut i [[stage_in]], constant Extra3D& extra [[buffer(3)]], texture2d<float> gAlbedoMap [[texture(0)]], sampler gIBLSamp [[sampler(3)]]) {
    return evalIBLPrefilter(i, extra, gAlbedoMap, gIBLSamp);
}
