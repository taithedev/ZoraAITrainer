package format

import "fmt"

func Decimal(n float64) string { return fmt.Sprintf("%.4f", n) }
