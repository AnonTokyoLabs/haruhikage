// want-err: use a top-level const or wrap with comptime(n)
function make(n) {
  return shader((pos) => {
    let sum = 0.0;
    for (let i = 0; i < n; i++) sum += 1.0;
    return vec4(sum, 0.0, 0.0, 1.0);
  });
}
