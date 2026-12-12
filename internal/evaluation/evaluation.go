package evaluation

import (
	"errors"
	"math"
	"zora/internal/coverage"
	"zora/internal/model"
)

type Result struct {
	Tokens             int
	Loss, PPL, Unknown float64
}

func Run(m *model.Model, text string) (Result, error) {
	ids := m.Encode(text)
	if len(ids) < 2 {
		return Result{}, errors.New("need at least two tokens")
	}
	if len(ids) > 10001 {
		ids = ids[:10001]
	}
	l := m.Evaluate(ids)
	return Result{len(ids) - 1, l, math.Exp(l), coverage.Unknown(ids)}, nil
}
