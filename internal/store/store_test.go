package store

import (
	"path/filepath"
	"os"
	"testing"
	"zora/internal/model"
)

func TestRoundTrip(t *testing.T) {
	m, _ := model.New("hello world hello", 8)
	p := filepath.Join(t.TempDir(), "test.zora")
	if e := Save(p, m); e != nil {
		t.Fatal(e)
	}
	n, e := Load(p)
	if e != nil || !n.Valid() {
		t.Fatal("load failed", e)
	}
}

func TestDirectoryAndReplacement(t *testing.T) {
    dir := filepath.Join(t.TempDir(), "folder with spaces")
    if err := os.Mkdir(dir, 0755); err != nil { t.Fatal(err) }
    m, _ := model.New("hello world hello", 8)
    if err := Save("\""+dir+"\"", m); err != nil { t.Fatal(err) }
    p := filepath.Join(dir, "model.zora")
    m.Steps = 123
    if err := Save(p, m); err != nil { t.Fatal(err) }
    got, err := Load(dir)
    if err != nil || got.Steps != 123 { t.Fatal("replacement failed", err) }
    m.Hidden = 0
    if err := Save(p, m); err == nil { t.Fatal("invalid checkpoint saved") }
    got, err = Load(p)
    if err != nil || got.Steps != 123 { t.Fatal("previous checkpoint lost", err) }
    m.Hidden = 8
    if err := Save(filepath.Join(dir,"new","model.zora"), m); err != nil { t.Fatal(err) }
}
