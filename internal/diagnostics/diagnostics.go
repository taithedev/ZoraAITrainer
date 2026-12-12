package diagnostics

import (
	"fmt"
	"runtime"
	"zora/internal/telemetry"
)

func Text() string {
	return fmt.Sprintf("Platform: %s/%s | Go: %s | Logical CPUs: %d | %s | Engine: CPU", runtime.GOOS, runtime.GOARCH, runtime.Version(), runtime.NumCPU(), telemetry.Memory())
}
