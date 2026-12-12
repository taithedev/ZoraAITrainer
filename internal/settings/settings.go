package settings

import (
	"fmt"
	"runtime"
)

const Hidden = 32
const Rate = 0.04

func System() string {
	return fmt.Sprintf("OS: %s | Architecture: %s | CPU threads: %d | Training: CPU", runtime.GOOS, runtime.GOARCH, runtime.NumCPU())
}
