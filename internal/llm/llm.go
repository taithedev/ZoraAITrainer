package llm

import (
	_ "embed"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

//go:embed engine.py
var engine []byte

type interpreter struct {
	name string
	args []string
}

func candidates(goos, override string) []interpreter {
	if override != "" {
		return []interpreter{{name: override}}
	}
	if goos == "windows" {
		return []interpreter{{"py", []string{"-3.12"}}, {"py", []string{"-3.11"}}, {"py", []string{"-3.10"}}, {"py", []string{"-3"}}, {"python", nil}, {"python3", nil}}
	}
	return []interpreter{{"python3", nil}, {"python", nil}}
}

func resolve() (interpreter, error) {
	var failures []string
	for _, p := range runtimeCandidates() {
		path, err := exec.LookPath(p.name)
		if err != nil {
			failures = append(failures, p.name+": not found")
			continue
		}
		p.name = path
		args := append(append([]string{}, p.args...), "-c", "import sys, struct; assert sys.version_info >= (3,10) and struct.calcsize('P') == 8; import torch; assert hasattr(torch.nn.functional, 'scaled_dot_product_attention'); print(sys.executable)")
		ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
		out, err := exec.CommandContext(ctx, p.name, args...).CombinedOutput()
		cancel()
		if err == nil {
			return p, nil
		}
		failures = append(failures, strings.Join(append([]string{p.name}, p.args...), " ")+": "+strings.TrimSpace(string(out)))
	}
	return interpreter{}, fmt.Errorf("no working Python 3.10+ with PyTorch found. Run Zora Runtime Setup (or zora llm setup), or set ZORA_PYTHON to an existing compatible Python executable. Details: %s", strings.Join(failures, "; "))
}

func Run(args ...string) error {
	if len(args)>0 && args[0]=="setup" { return setup(args[1:]...) }
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		info, err := os.Stderr.Stat()
		if err != nil || info.Mode() & os.ModeCharDevice == 0 {
			fmt.Fprintln(os.Stderr, "ZORA | Checking PyTorch runtime")
			return
		}
		frames := []string{"✿", "❀", "❁", "❀"}
		tick := time.NewTicker(120*time.Millisecond)
		defer tick.Stop()
		i := 0
		for {
			fmt.Fprintf(os.Stderr, "\r%s ZORA | Loading Python / PyTorch ...", frames[i%len(frames)])
			i++
			select {
			case <-stop:
				fmt.Fprint(os.Stderr, "\r                                              \r")
				return
			case <-tick.C:
			}
		}
	}()
	p, err := resolve()
	close(stop)
	<-done
	if err != nil && len(args) > 0 && args[0] == "autotrain" && os.Getenv("ZORA_PYTHON") == "" {
		fmt.Fprintln(os.Stderr, "ZORA | No compatible PyTorch runtime. Installing a private CPU runtime (internet and Python required).")
		if setupErr := setup(); setupErr != nil {
			return fmt.Errorf("automatic runtime setup failed: %w", setupErr)
		}
		p, err = resolve()
	}
	if err != nil {
		return err
	}
	// Repair missing NumPy without replacing an existing CUDA PyTorch installation.
	if len(args) > 0 && (args[0] == "train" || args[0] == "autotrain" || args[0] == "project-new" || args[0] == "project-resume" || args[0] == "doctor") {
		ensureNumPy(p)
	}
	dir, err := os.MkdirTemp("", "zora-llm-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "engine.py")
	if err := os.WriteFile(path, engine, 0600); err != nil {
		return err
	}
	cmd := exec.Command(p.name, append(append(append([]string{}, p.args...), "-u", path), args...)...)
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1")
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("transformer backend: %w", err)
	}
	return nil
}

func ensureNumPy(p interpreter) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	check := exec.CommandContext(ctx, p.name, append(append([]string{}, p.args...), "-c", "import numpy")...)
	err := check.Run()
	cancel()
	if err == nil {
		return
	}
	fmt.Fprintln(os.Stderr, "ZORA | NumPy unavailable; attempting dependency repair.")
	ctx, cancel = context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	pkg := "numpy"
	// Older Intel Mac Torch builds require NumPy 1.x.
	if runtime.GOOS == "darwin" && runtime.GOARCH == "amd64" {
		pkg = "numpy<2"
	}
	cmd := exec.CommandContext(ctx, p.name, append(append([]string{}, p.args...), "-m", "pip", "install", pkg)...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		fmt.Fprintln(os.Stderr, "ZORA WARNING | NumPy repair failed; continuing with existing PyTorch:", err)
	}
}
