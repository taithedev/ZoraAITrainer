package context

func Start(index, window int) int {
	if index < window {
		return 0
	}
	return index - window
}
