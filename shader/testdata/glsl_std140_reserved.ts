const T0 = uniform.float();
const Color = uniform.vec3();
const Alpha = uniform.float();

function Fragment(pos) {
	const active = T0 + Alpha;
	return vec4(Color * active, Alpha);
}
