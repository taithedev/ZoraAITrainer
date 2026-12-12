package sample

import (
	"math"
	"math/rand"
)

func Pick(p []float64, t float64) int {
	s := 0.
	for _, x := range p {
		s += math.Pow(x, 1/t)
	}
	r := rand.Float64() * s
	for i, x := range p {
		r -= math.Pow(x, 1/t)
		if r <= 0 {
			return i
		}
	}
	return len(p) - 1
}
