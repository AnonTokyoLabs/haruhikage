// Hardware 3D PBR, Toon, Edge, Shadow, IBL & Post-Process HLSL (D3D11 / Vulkan).
#ifdef AM_VULKAN
#define VK_LOC(n) [[vk::location(n)]]
#else
#define VK_LOC(n)
#endif

#define S_CONST static const
#define S_FN
#define S_OUT(T, name) out T name
#define V3(x) float3((x), (x), (x))
#define S_MIX(a, b, t) lerp((a), (b), (t))
#define S_FRAC(x) frac(x)
#define S_DDX(x) ddx(x)
#define S_DDY(x) ddy(x)
#define S_DISCARD_IF_NEG(x) clip(x)
#define S_UNROLL [unroll]
#define S_MUL(m, v) mul((m), (v))
#define S_MAT3_ROWS(a,b,c, d,e,f, g,h,i) float3x3(a,b,c, d,e,f, g,h,i)
#define S_VEC2_ARRAY_BEGIN {
#define S_VEC2_ARRAY_END }
#define S_TEX2D Texture2D
#define S_SAMP SamplerState
#define S_SAMPLE(t, s, uv) (t).Sample((s), (uv))
#define S_SAMPLE_LOD(t, s, uv, lod) (t).SampleLevel((s), (uv), (lod))
#define S_SAMPLE_CMP(t, s, uv, d) (t).SampleCmpLevelZero((s), (uv), (d))
#define S_LOAD(t, ip) (t).Load(int3((ip), 0))
#define S_LOAD_MS(t, ip, s) (t).Load((ip), (s))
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

cbuffer Frame3D : register(b0) {
    column_major float4x4 gViewProj;
    column_major float4x4 gInvViewProj;
    column_major float4x4 gLightViewProj;
    column_major float4x4 gView;
    float4 gCameraPos;
    float4 gEnvParams;
    float4 gFogColor;
    float4 gFogParams;
    float4 gShadowParams;
    float4 gShadowBias;
};

cbuffer Lights3D : register(b1) {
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

cbuffer Material3D : register(b2) {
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

Texture2D gAlbedoMap     : register(t0);
Texture2D gNormalMap     : register(t1);
Texture2D gRoughnessMap  : register(t2);
Texture2D gMetalnessMap  : register(t3);
Texture2D gEmissiveMap   : register(t4);
Texture2D gAOMap         : register(t5);
Texture2D gAlphaMap      : register(t6);
Texture2D gShadowDepth   : register(t7);
Texture2D gShadowVSM     : register(t8);
Texture2D gIBLIrradiance : register(t9);
Texture2D gIBLPrefilter  : register(t10);
Texture2D gBRDFLUT       : register(t11);

SamplerState           gMatSamp       : register(s0);
SamplerComparisonState gShadowCmpSamp : register(s1);
SamplerState           gClampSamp     : register(s2);
SamplerState           gIBLSamp       : register(s3);

struct VSIn {
    VK_LOC(0) float3 pos      : POSITION;
    VK_LOC(1) float3 normal   : NORMAL;
    VK_LOC(2) float2 uv       : TEXCOORD0;
    VK_LOC(3) float4 w0       : WORLD0;
    VK_LOC(4) float4 w1       : WORLD1;
    VK_LOC(5) float4 w2       : WORLD2;
    VK_LOC(6) float4 w3       : WORLD3;
    VK_LOC(7) float4 instCol  : INSTCOLOR;
    VK_LOC(8) float4 instEmis : INSTEMISSIVE;
    VK_LOC(9) float4 tangent  : TANGENT;
    uint instanceID : SV_InstanceID;
};

struct ShadowVSOut {
    float4 clipPos : SV_Position;
    VK_LOC(0) float2 uv      : TEXCOORD0;
    VK_LOC(1) float4 instCol : COLOR0;
};

struct VSOut {
    float4 clipPos  : SV_Position;
    VK_LOC(0) float2 uv       : TEXCOORD0;
    VK_LOC(1) float4 instCol  : COLOR0;
    VK_LOC(2) float3 worldPos : TEXCOORD1;
    VK_LOC(3) float3 normalW  : TEXCOORD2;
    VK_LOC(4) float4 instEmis : COLOR1;
    VK_LOC(5) float4 tangentW : TEXCOORD3;
    VK_LOC(6) float3 localPos : TEXCOORD4;
    VK_LOC(7) float3 localNrm : TEXCOORD5;
    VK_LOC(8) nointerpolation uint instIdx : TEXCOORD6;
};

struct FSVSOut {
    float4 pos : SV_Position;
    VK_LOC(0) float2 uv : TEXCOORD0;
};

// === BUILTIN_HEADER ===

cbuffer Extra3D : register(b3) {
    float4 gExtra0;
    float4 gExtra1;
};

Texture2DMS<float4> gMSAAHDR : register(t12);

// === BUILTIN_ENTRIES ===

VSOut buildVSOutBase(VSIn v, out float4 wpOut) {
    return buildVSOutCore(v.pos, v.normal, v.uv, v.w0, v.w1, v.w2, v.w3, v.instCol, v.instEmis, v.tangent, v.instanceID, wpOut);
}

VSOut vs3d(VSIn v) {
    float4 wp;
    VSOut o = buildVSOutBase(v, wp);
    if (gFlags0.x > 2.5) {
        float edgeScale = gFlags0.w > 0.5 ? abs(v.tangent.w) : 1.0;
        if (edgeScale > 1e-4 && gPBR1.w > 0.0) {
            float dist = length(gCameraPos.xyz - wp.xyz);
            wp.xyz += o.normalW * (gPBR1.w * edgeScale * max(dist, 0.25) * 0.0022);
            o.worldPos = wp.xyz;
        }
    }
    o.clipPos = mul(gViewProj, wp);
    return o;
}

VSOut vs3d_shadow_full(VSIn v) {
    float4 wp;
    VSOut o = buildVSOutBase(v, wp);
    o.clipPos = mul(gLightViewProj, wp);
    return o;
}

ShadowVSOut vs3d_shadow(VSIn v) {
    ShadowVSOut o;
    float4 wp = v.w0 * v.pos.x + v.w1 * v.pos.y + v.w2 * v.pos.z + v.w3;
    o.clipPos = mul(gLightViewProj, wp);
    o.uv = transformUV(v.uv);
    o.instCol = v.instCol;
    return o;
}

void ps3d_shadow_pcf(ShadowVSOut i) {
    evalShadowAlphaTest(i.uv, i.instCol.a);
}

float4 ps3d_shadow_vsm(ShadowVSOut i) : SV_Target {
    float d = i.clipPos.z;
    float dx = ddx(d), dy = ddy(d);
    evalShadowAlphaTest(i.uv, i.instCol.a);
    return evalVSMMoments(d, dx, dy);
}

float4 ps3d(VSOut i, bool isFrontFace : SV_IsFrontFace) : SV_Target {
    return evalForwardPS(i, isFrontFace);
}

FSVSOut vs3d_fs(uint vid : SV_VertexID) {
    FSVSOut o;
    float2 corner = float2(vid & 1, vid >> 1);
    o.pos = float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 1.0, 1.0);
    o.uv = corner;
    return o;
}

float4 ps3d_sky(FSVSOut i) : SV_Target { return evalSkyPS(i); }
float4 ps3d_tonemap(FSVSOut i) : SV_Target { return applyToneMapOutput(gAlbedoMap.Sample(gClampSamp, i.uv)); }

float4 ps3d_tonemap_msaa(FSVSOut i) : SV_Target {
    int2 px = int2(i.pos.xy);
    uint n = max((uint)gExtra0.z, 1u);
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint s = 0u; s < n; s++) acc += gMSAAHDR.Load(px, s);
    return applyToneMapOutput(acc / float(n));
}

float4 ps3d_mitchell(FSVSOut i) : SV_Target { return evalMitchellPS(i); }
float4 ps3d_rcas(FSVSOut i) : SV_Target { return evalRCASPS(i); }
float4 ps3d_brdf_lut(FSVSOut i) : SV_Target { return evalBRDFLUT(i); }
float4 ps3d_ibl_irradiance(FSVSOut i) : SV_Target { return evalIBLIrradiance(i); }
float4 ps3d_ibl_prefilter(FSVSOut i) : SV_Target { return evalIBLPrefilter(i); }
