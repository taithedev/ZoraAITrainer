package model

import (
	"math"
	"strings"
	"testing"
)

func TestTraining(t *testing.T) {
	m, ids := New(strings.Repeat("red blue red blue ", 200), 16)
	var first, last float64
	m.Train(ids, 8, 300, 0.04, func(e, s, n int, l float64) {
		if first == 0 {
			first = l
		}
		last = l
	})
	if math.IsNaN(last) || last >= first {
		t.Fatalf("loss not improved: %f -> %f", first, last)
	}
	if !m.Valid() || m.Steps != 2400 {
		t.Fatal("invalid model")
	}
	if m.Generate("red", 5, .8) == "" {
		t.Fatal("empty output")
	}
}
