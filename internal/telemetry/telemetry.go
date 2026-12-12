package telemetry

import (
	"fmt"
	"runtime"
	"time"
)

func Memory() string {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return fmt.Sprintf("heap %.1f MiB", float64(m.Alloc)/1048576)
}
func Rate(n int, d time.Duration) float64 {
	if d <= 0 {
		return 0
	}
	return float64(n) / d.Seconds()
}
