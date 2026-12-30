// want-err: dynamic closure property
function make(params) {
  return shader((pos) => {
    let s = 0.0;
    for (let i = 0; i < params.steps; i++) s += 1.0;
    return vec4(s, 0.0, 0.0, 1.0);
  });
}
