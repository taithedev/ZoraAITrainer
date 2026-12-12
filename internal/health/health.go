package health

import "math"

func Finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
