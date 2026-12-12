package data

import (
	"bufio"
	"encoding/csv"
	"encoding/json"
	"errors"
	"io"
	"os"
	"sort"
	"strings"
	"zora/internal/extensions"
	"zora/internal/lex"
	"zora/internal/limits"
)

func Read(path string) (string, error) {
	f, e := os.Open(path)
	if e != nil {
		return "", e
	}
	defer f.Close()
	b, e := io.ReadAll(io.LimitReader(f, limits.DatasetBytes+1))
	if e != nil {
		return "", e
	}
	if len(b) > limits.DatasetBytes {
		return "", errors.New("dataset exceeds 32 MiB limit")
	}
	var out []string
	switch extensions.Of(path) {
	case ".json":
		var v any
		if e = json.Unmarshal(b, &v); e != nil {
			return "", e
		}
		flatten(v, &out)
	case ".jsonl":
		s := bufio.NewScanner(strings.NewReader(string(b)))
		s.Buffer(make([]byte, 65536), limits.DatasetBytes)
		for s.Scan() {
			if strings.TrimSpace(s.Text()) == "" {
				continue
			}
			var v any
			if e = json.Unmarshal(s.Bytes(), &v); e != nil {
				return "", e
			}
			flatten(v, &out)
		}
		if e = s.Err(); e != nil {
			return "", e
		}
	case ".csv", ".tsv":
		r := csv.NewReader(strings.NewReader(string(b)))
		if extensions.Of(path) == ".tsv" {
			r.Comma = '\t'
		}
		r.FieldsPerRecord = -1
		rows, e := r.ReadAll()
		if e != nil {
			return "", e
		}
		for _, row := range rows {
			out = append(out, strings.Join(row, " "))
		}
	default:
		out = append(out, string(b))
	}
	t := strings.Join(out, "\n")
	if len(lex.Split(t)) < 2 {
		return "", errors.New("dataset needs at least two tokens")
	}
	return t, nil
}
func flatten(v any, out *[]string) {
	switch x := v.(type) {
	case string:
		*out = append(*out, x)
	case []any:
		for _, a := range x {
			flatten(a, out)
		}
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			flatten(x[k], out)
		}
	}
}
