package token

import (
	"strings"
	"unicode"
	"zora/internal/normalize"
)

func Split(s string) []string {
	return strings.FieldsFunc(normalize.Text(s), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) && r != '\'' })
}
