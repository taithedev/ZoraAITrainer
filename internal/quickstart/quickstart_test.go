package quickstart

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"zora/internal/input"
)

func TestTwoPastedPaths(t *testing.T) {
	root := t.TempDir()
	folder := filepath.Join(root, "my model")
	data := filepath.Join(root, "friendly data.txt")
	if err := os.WriteFile(data, []byte("hello Zora"), 0600); err != nil {
		t.Fatal(err)
	}
	var screen bytes.Buffer
	in := input.New(strings.NewReader("\""+folder+"\"\n\""+data+"\"\n"), &screen)
	args, err := Preflight(Ask(in))
	if err != nil || !reflect.DeepEqual(args, []string{"autotrain", folder, data}) {
		t.Fatalf("%v %v", args, err)
	}
	if !strings.Contains(screen.String(), "1. Model folder") || !strings.Contains(screen.String(), "2. Dataset") {
		t.Fatal(screen.String())
	}
}

func TestResumeWithoutOriginal(t *testing.T) {
	folder := t.TempDir()
	if err := os.WriteFile(filepath.Join(folder, "project.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	s := Ask(input.New(strings.NewReader(folder+"\n\n"), &bytes.Buffer{}))
	args, err := Preflight(s)
	if err != nil || s.Cancel || !reflect.DeepEqual(args, []string{"autotrain", folder}) {
		t.Fatalf("%v %v", args, err)
	}
}

func TestCancelAndRejectArchives(t *testing.T) {
	if s := Ask(input.New(strings.NewReader("\n"), &bytes.Buffer{})); !s.Cancel {
		t.Fatal("blank first entry did not cancel")
	}
	folder := t.TempDir()
	zipped := filepath.Join(folder, "data.zip")
	if err := os.WriteFile(zipped, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Preflight(Selection{Folder: filepath.Join(folder, "model"), Source: zipped}); err == nil || !strings.Contains(err.Error(), "extract") {
		t.Fatalf("expected an archive explanation, got %v", err)
	}
}
