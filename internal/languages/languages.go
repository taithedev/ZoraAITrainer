package languages

import (
	"path/filepath"
	"sort"
	"strings"
)

var names = map[string]string{".go": "Go", ".py": "Python", ".cs": "C#", ".c": "C", ".h": "C/C++ header", ".cpp": "C++", ".cc": "C++", ".hpp": "C++", ".rs": "Rust", ".java": "Java", ".js": "JavaScript", ".jsx": "JavaScript JSX", ".ts": "TypeScript", ".tsx": "TypeScript TSX", ".kt": "Kotlin", ".swift": "Swift", ".rb": "Ruby", ".php": "PHP", ".lua": "Lua", ".sh": "Shell", ".ps1": "PowerShell", ".sql": "SQL", ".html": "HTML", ".css": "CSS", ".dart": "Dart", ".zig": "Zig", ".r": "R", ".scala": "Scala", ".txt": "Text", ".md": "Markdown", ".json": "JSON", ".jsonl": "JSONL", ".csv": "CSV", ".tsv": "TSV", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML", ".xml": "XML"}

func Detect(path string) string { return names[strings.ToLower(filepath.Ext(path))] }
func All() []string {
	seen := map[string]bool{}
	for _, n := range names {
		seen[n] = true
	}
	out := []string{}
	for n := range seen {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}
