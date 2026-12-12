package coverage

func Unknown(ids []int) float64 {
	if len(ids) == 0 {
		return 0
	}
	n := 0
	for _, i := range ids {
		if i == 0 {
			n++
		}
	}
	return float64(n) * 100 / float64(len(ids))
}
