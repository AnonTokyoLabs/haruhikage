float4 shaderMain(constant Uniforms& uniforms, texture2d<float> T0, texture2d<float> T1, texture2d<float> T2, texture2d<float> T3, float2 p, float4 rect, thread const Inst& i) {
	bool many = i.grad.z > 1.5f;
	float4 none = float4(0.0f);
	array<float4, 5> instance;
	instance[0] = many ? i.inner : none;
	instance[1] = many ? i.color : none;
	instance[2] = many ? i.color2 : none;
	instance[3] = many ? i.border : none;
	instance[4] = many ? float4(i.grad.w, i.grad.xy, 1.0f) : none;
	return shaderFragment(uniforms, T0, T1, T2, T3, instance, float4(p, 0.0f, 1.0f), (p - rect.xy) / uniforms.U2);
}
