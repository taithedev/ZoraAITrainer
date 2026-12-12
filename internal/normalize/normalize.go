package normalize

import "strings"

func Text(s string) string { return strings.ToLower(strings.TrimSpace(s)) }
