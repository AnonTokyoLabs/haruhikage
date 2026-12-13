float4 effect(float2 p, Effect e) {
	bool many = e.p4.z > 1.5;
	float4 none = float4(0, 0, 0, 0);
	shaderInstance[0] = many ? e.p0 : none;
	shaderInstance[1] = many ? e.p1 : none;
	shaderInstance[2] = many ? e.p2 : none;
	shaderInstance[3] = many ? e.p3 : none;
	shaderInstance[4] = many ? float4(e.p4.w, e.p4.xy, 1) : none;
	return shaderFragment(float4(p, 0, 1), (p - (e.p4.z > 0.5 && !many ? e.p4.xy : e.rect.xy)) / U2);
}
