package input

import (
	"bytes"
	"strings"
	"testing"
)

func TestInt(t *testing.T) {
	r := New(strings.NewReader("bad\n5\n"), &bytes.Buffer{})
	if r.Int("n", 2, 1, 9) != 5 {
		t.Fatal("input")
	}
}
