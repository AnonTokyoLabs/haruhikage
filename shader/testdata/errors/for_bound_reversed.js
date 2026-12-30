// want-err: dynamic closure variable
function make(n) {
  return shader((pos) => {
    let s = 0.0;
    for (let i = 0; n > i; i++) s += 1.0;
    return vec4(s, 0.0, 0.0, 1.0);
  });
}
