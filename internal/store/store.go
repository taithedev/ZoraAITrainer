package store

import (
    "encoding/json"
    "errors"
    "fmt"
    "io"
    "os"
    "path/filepath"
    "zora/internal/model"
    "zora/internal/paths"
)

func Destination(p string) (string, error) {
    p = paths.Clean(p)
    if p == "" { p = "model.zora" }
    info, err := os.Stat(p)
    if err == nil && info.IsDir() { p = filepath.Join(p, "model.zora") }
    if err != nil && !os.IsNotExist(err) { return "", fmt.Errorf("checkpoint %q: %w", p, err) }
    return filepath.Abs(p)
}

func Save(p string, m *model.Model) error {
    p, err := Destination(p)
    if err != nil { return err }
    if m == nil || !m.Valid() { return errors.New("invalid model; checkpoint not changed") }
    if err = os.MkdirAll(filepath.Dir(p), 0755); err != nil { return fmt.Errorf("create checkpoint folder: %w", err) }
    f, err := os.CreateTemp(filepath.Dir(p), ".zora-*")
    if err != nil { return fmt.Errorf("create temporary checkpoint: %w", err) }
    defer os.Remove(f.Name())
    if err = json.NewEncoder(f).Encode(m); err == nil { err = f.Sync() }
    closeErr := f.Close()
    if err != nil { return fmt.Errorf("write checkpoint: %w", err) }
    if closeErr != nil { return closeErr }
    if err = replaceFile(f.Name(), p); err != nil {
        return fmt.Errorf("replace checkpoint %q (check permissions and file locks): %w", p, err)
    }
    return nil
}

func Load(p string) (*model.Model, error) {
    p, e := Destination(p)
    if e != nil { return nil, e }
    f, e := os.Open(p)
    if e != nil { return nil, e }
    defer f.Close()
    var m model.Model
    e = json.NewDecoder(io.LimitReader(f, 16*1024*1024)).Decode(&m)
    if e != nil { return nil, e }
    if !m.Valid() { return nil, errors.New("invalid model") }
    return &m, nil
}
