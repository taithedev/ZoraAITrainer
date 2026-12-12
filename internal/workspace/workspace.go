package workspace

import (
	"os"
	"path/filepath"
)

func Root() (string, error) {
	p, e := os.UserConfigDir()
	if e != nil {
		return "", e
	}
	p = filepath.Join(p, "ZoraAITrainer")
	e = os.MkdirAll(p, 0700)
	return p, e
}
