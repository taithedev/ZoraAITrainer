package llm

import (
	_ "embed"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
)

//go:embed engine.py
var engine []byte

func Run(args ...string) error {
	dir, err := os.MkdirTemp("", "zora-llm-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "engine.py")
	if err := os.WriteFile(path, engine, 0600); err != nil {
		return err
	}
	py := os.Getenv("ZORA_PYTHON")
	if py == "" {
		py = "python3"
		if runtime.GOOS == "windows" {
			py = "python"
		}
	}
	cmd := exec.Command(py, append([]string{"-u", path}, args...)...)
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1")
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("transformer backend: %w (requires Python 3.10+ and PyTorch)", err)
	}
	return nil
}
