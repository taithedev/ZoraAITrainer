package lex

import (
	"strings"
	"unicode"
)

func Split(s string) []string {
	var out []string
	var word strings.Builder
	flush := func() {
		if word.Len() > 0 {
			out = append(out, word.String())
			word.Reset()
		}
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || r == '_' {
			word.WriteRune(r)
			continue
		}
		flush()
		if r == '\n' {
			out = append(out, "\n")
		} else if !unicode.IsSpace(r) {
			out = append(out, string(r))
		}
	}
	flush()
	return out
}
func Join(s []string) string { return strings.ReplaceAll(strings.Join(s, " "), " \n ", "\n") }
