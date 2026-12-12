package metrics

import "math"

func PPL(loss float64) float64 { return math.Exp(loss) }
