package store

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"zora/internal/model"
)

func Save(p string, m *model.Model) error {
	f, e := os.CreateTemp(filepath.Dir(p), ".zora-*")
	if e != nil {
		return e
	}
	defer os.Remove(f.Name())
	e = json.NewEncoder(f).Encode(m)
	ce := f.Close()
	if e != nil {
		return e
	}
	if ce != nil {
		return ce
	}
	return os.Rename(f.Name(), p)
}
func Load(p string) (*model.Model, error) {
	f, e := os.Open(p)
	if e != nil {
		return nil, e
	}
	defer f.Close()
	var m model.Model
	e = json.NewDecoder(io.LimitReader(f, 16*1024*1024)).Decode(&m)
	if e != nil {
		return nil, e
	}
	if !m.Valid() {
		return nil, errors.New("invalid model")
	}
	return &m, nil
}
