// want-err: for loop bound
function make(n) {
  return shader((pos) => {
    const lim = n;
    let s = 0.0;
    for (let i = 0; i < lim; i++) s += 1.0;
    return vec4(s, 0.0, 0.0, 1.0);
  });
}
