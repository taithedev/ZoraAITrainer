package ignore

import "strings"

func Directory(n string) bool {
	switch strings.ToLower(n) {
	case "node_modules", "vendor", "target", "dist", "build", "bin", "obj", "__pycache__", "library", "packages":
		return true
	}
	return strings.HasPrefix(n, ".")
}
func File(n string) bool {
	n = strings.ToLower(n)
	return strings.HasPrefix(n, ".") || strings.Contains(n, "secret") || strings.Contains(n, "credential") || strings.HasSuffix(n, ".lock") || n == "package-lock.json"
}
