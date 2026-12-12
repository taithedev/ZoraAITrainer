package runlog

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestLog(t *testing.T) {
	p := filepath.Join(t.TempDir(), "log.csv")
	l, e := Open(p)
	if e != nil {
		t.Fatal(e)
	}
	l.Add(1, 2, .5, 40, time.Second)
	if e = l.Close(); e != nil {
		t.Fatal(e)
	}
	b, e := os.ReadFile(p)
	if e != nil || !strings.Contains(string(b), "1,2,0.500000") {
		t.Fatal(string(b), e)
	}
}
