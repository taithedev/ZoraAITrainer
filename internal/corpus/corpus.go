package corpus

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"
	"zora/internal/data"
	"zora/internal/ignore"
	"zora/internal/languages"
	"zora/internal/limits"
)

type Report struct {
	Text                  string
	Files, Skipped, Bytes int
	Types                 map[string]int
}

func Read(path string) (Report, error) {
	r := Report{Types: map[string]int{}}
	info, e := os.Lstat(path)
	if e != nil {
		return r, e
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return r, errors.New("symlinks are not imported")
	}
	var b strings.Builder
	add := func(p string, i fs.FileInfo) error {
		kind := languages.Detect(p)
		if kind == "" || !i.Mode().IsRegular() || ignore.File(i.Name()) || i.Size() > int64(limits.DatasetBytes-r.Bytes) {
			r.Skipped++
			return nil
		}
		t, e := data.Read(p)
		if e != nil || !utf8.ValidString(t) || strings.ContainsRune(t, 0) || len(t) > limits.DatasetBytes-b.Len()-1 {
			r.Skipped++
			return nil
		}
		b.WriteString(t)
		b.WriteByte('\n')
		r.Files++
		r.Bytes += int(i.Size())
		r.Types[kind]++
		return nil
	}
	if info.IsDir() {
		e = filepath.WalkDir(path, func(p string, d fs.DirEntry, e error) error {
			if e != nil {
				return e
			}
			if p == path {
				return nil
			}
			if d.IsDir() {
				if ignore.Directory(d.Name()) {
					return filepath.SkipDir
				}
				return nil
			}
			if d.Type()&os.ModeSymlink != 0 {
				r.Skipped++
				return nil
			}
			i, e := d.Info()
			if e != nil {
				return e
			}
			return add(p, i)
		})
	} else {
		e = add(path, info)
	}
	if e != nil {
		return r, e
	}
	if r.Files == 0 {
		return r, errors.New("no supported readable datasets (32 MiB aggregate limit)")
	}
	r.Text = b.String()
	return r, nil
}
func (r Report) Summary() string {
	keys := []string{}
	for k := range r.Types {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var s []string
	for _, k := range keys {
		s = append(s, fmt.Sprintf("%s=%d", k, r.Types[k]))
	}
	return fmt.Sprintf("%d files | %d skipped | %d bytes | %s", r.Files, r.Skipped, r.Bytes, strings.Join(s, ", "))
}
