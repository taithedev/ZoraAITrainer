package extensions

import (
	"path/filepath"
	"strings"
)

func Of(p string) string { return strings.ToLower(filepath.Ext(p)) }
