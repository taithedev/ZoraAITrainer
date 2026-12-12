package store

import (
	"path/filepath"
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
