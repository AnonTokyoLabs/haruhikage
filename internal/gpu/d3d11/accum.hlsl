Texture2D<float4> accumSrc : register(t4);

float4 accumAddPS(float4 pos : SV_Position) : SV_Target {
	return floor(accumSrc.Load(int3(pos.xy, 0)) * 255.0 + 0.5);
}

cbuffer AccumCB : register(b1) {
	uint sampleCount;
	uint halfCount;
	uint2 pad;
};

float4 accumResolvePS(float4 pos : SV_Position) : SV_Target {
	uint4 s = uint4(accumSrc.Load(int3(pos.xy, 0)) + 0.5);
	uint4 avg = (s + halfCount) / sampleCount;
	return float4(avg) * (1.0 / 255.0);
}
