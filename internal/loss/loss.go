package loss

import "math"

func CrossEntropy(p float64) float64 { return -math.Log(math.Max(p, 1e-12)) }
