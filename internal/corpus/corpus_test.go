package corpus

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFolder(t *testing.T) {
	p := t.TempDir()
	os.WriteFile(filepath.Join(p, "main.py"), []byte("print('hello')"), 0600)
	os.WriteFile(filepath.Join(p, "main.go"), []byte("package main"), 0600)
	os.WriteFile(filepath.Join(p, ".env"), []byte("secret value"), 0600)
	r, e := Read(p)
	if e != nil || r.Files != 2 || r.Types["Go"] != 1 || r.Types["Python"] != 1 {
		t.Fatal(r, e)
	}
}
