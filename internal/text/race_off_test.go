//go:build !race

package text

// raceEnabled says the race detector is on, which allocates as code runs.
const raceEnabled = false
