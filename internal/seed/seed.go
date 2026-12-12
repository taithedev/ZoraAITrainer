package seed

import "math/rand"

func New(seed int64) *rand.Rand { return rand.New(rand.NewSource(seed)) }
