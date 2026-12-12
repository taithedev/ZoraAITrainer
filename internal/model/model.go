package model

import (
	"strings"
	"zora/internal/activation"
	"zora/internal/context"
	"zora/internal/lex"
	"zora/internal/limits"
	"zora/internal/loss"
	"zora/internal/sample"
	"zora/internal/seed"
	"zora/internal/softmax"
	"zora/internal/token"
	"zora/internal/validation"
	"zora/internal/vocab"
)

type Model struct {
	Vocab     []string
	Hidden    int
	E, W, B   []float64
	Steps     int
	Tokenizer int
}

func New(text string, h int) (*Model, []int) {
	words := lex.Split(text)
	v := vocab.Build(words, limits.MaxVocabulary)
	ids := vocab.Encode(words, v)
	m := &Model{Tokenizer: 1, Vocab: v, Hidden: h, E: make([]float64, len(v)*h), W: make([]float64, h*len(v)), B: make([]float64, len(v))}
	r := seed.New(42)
	for i := range m.E {
		m.E[i] = r.NormFloat64() * 0.1
	}
	for i := range m.W {
		m.W[i] = r.NormFloat64() * 0.1
	}
	return m, ids
}
func (m *Model) forward(ctx []int, h, p []float64) {
	n := len(m.Vocab)
	for j := range h {
		a := 0.
		for _, id := range ctx {
			a += m.E[id*m.Hidden+j]
		}
		h[j] = activation.Tanh(a / float64(len(ctx)))
	}
	for k := range p {
		p[k] = m.B[k]
		for j, x := range h {
			p[k] += x * m.W[j*n+k]
		}
	}
	softmax.Apply(p)
}
func (m *Model) Train(ids []int, epochs, limit int, lr float64, log func(int, int, int, float64)) {
	m.TrainUntil(ids, epochs, limit, lr, log, func() bool { return false })
}
func (m *Model) TrainUntil(ids []int, epochs, limit int, lr float64, log func(int, int, int, float64), stop func() bool) {
	n := len(m.Vocab)
	h := make([]float64, m.Hidden)
	p := make([]float64, n)
	g := make([]float64, m.Hidden)
	r := seed.New(int64(m.Steps) + 42)
	total := len(ids) - 1
	if total > limit {
		total = limit
	}
	if total < 1 {
		return
	}
	interval := total / 100
	if interval < 1 {
		interval = 1
	}
	for ep := 1; ep <= epochs; ep++ {
		running := 0.
		for s := 1; s <= total; s++ {
			if stop() {
				return
			}
			i := 1 + r.Intn(len(ids)-1)
			a := context.Start(i, 4)
			ctx := ids[a:i]
			target := ids[i]
			m.forward(ctx, h, p)
			running += loss.CrossEntropy(p[target])
			p[target]--
			for j := range g {
				g[j] = 0
				for k, d := range p {
					idx := j*n + k
					g[j] += d * m.W[idx]
					m.W[idx] -= lr * d * h[j]
				}
				g[j] *= 1 - h[j]*h[j]
			}
			for k, d := range p {
				m.B[k] -= lr * d
			}
			for _, id := range ctx {
				for j, d := range g {
					m.E[id*m.Hidden+j] -= lr * d / float64(len(ctx))
				}
			}
			m.Steps++
			if s%interval == 0 || s == total {
				log(ep, s, total, running/float64(s))
			}
		}
	}
}
func (m *Model) Generate(prompt string, count int, temp float64) string {
	ids := m.Encode(prompt)
	if len(ids) == 0 {
		ids = []int{0}
	}
	h := make([]float64, m.Hidden)
	p := make([]float64, len(m.Vocab))
	var out []string
	for i := 0; i < count; i++ {
		a := context.Start(len(ids), 4)
		m.forward(ids[a:], h, p)
		id := sample.Pick(p, temp)
		ids = append(ids, id)
		if m.Vocab[id] != "<unk>" {
			out = append(out, m.Vocab[id])
		}
	}
	if m.Tokenizer == 1 {
		return lex.Join(out)
	}
	return strings.Join(out, " ")
}
func (m *Model) Valid() bool {
	n := len(m.Vocab)
	return n >= 2 && n <= 256 && m.Hidden >= 1 && m.Hidden <= 256 && len(m.E) == n*m.Hidden && len(m.W) == n*m.Hidden && len(m.B) == n && (m.Tokenizer == 0 || m.Tokenizer == 1) && validation.Finite(m.E) && validation.Finite(m.W) && validation.Finite(m.B)
}

func (m *Model) Encode(text string) []int {
	if m.Tokenizer == 0 {
		return vocab.Encode(token.Split(text), m.Vocab)
	}
	return vocab.Encode(lex.Split(text), m.Vocab)
}
func (m *Model) Evaluate(ids []int) float64 {
	if len(ids) < 2 {
		return 0
	}
	h := make([]float64, m.Hidden)
	p := make([]float64, len(m.Vocab))
	sum := 0.
	for i := 1; i < len(ids); i++ {
		m.forward(ids[context.Start(i, 4):i], h, p)
		sum += loss.CrossEntropy(p[ids[i]])
	}
	return sum / float64(len(ids)-1)
}
