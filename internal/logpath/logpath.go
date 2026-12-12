package logpath

import (
	"path/filepath"
	"time"
	"zora/internal/workspace"
)

func New() (string, error) {
	p, e := workspace.Root()
	if e != nil {
		return "", e
	}
	return filepath.Join(p, "training-"+time.Now().Format("20060102-150405.000000000")+".csv"), nil
}
