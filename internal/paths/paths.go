package paths

import "strings"

func Clean(s string) string { return strings.Trim(strings.TrimSpace(s), "\"") }
