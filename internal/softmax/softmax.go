package softmax

import "math"

func Apply(p []float64) {
	m := p[0]
	for _, x := range p {
		if x > m {
			m = x
		}
	}
	s := 0.
	for i, x := range p {
		p[i] = math.Exp(x - m)
		s += p[i]
	}
	for i := range p {
		p[i] /= s
	}
}
