// want-err: unknown shader function "helper"
function helper(x) { return x * 2; }
const s = shader((pos) => vec4(helper(pos.x), 0.0, 0.0, 1.0));
