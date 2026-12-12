package store

import (
    "os"
    "path/filepath"
    "syscall"
    "testing"
    "zora/internal/model"
)

func TestWindowsDirectoryAndLockedCheckpoint(t *testing.T) {
    dir := t.TempDir()
    old, err := os.CreateTemp(dir, "old-")
    if err != nil { t.Fatal(err) }
    old.Close()
    if err = os.Rename(old.Name(), dir); err == nil { t.Fatal("original rename-to-directory failure did not reproduce") }
    m, _ := model.New("hello world hello", 8)
    if err = Save(dir, m); err != nil { t.Fatal(err) }
    p := filepath.Join(dir, "model.zora")
    name, err := syscall.UTF16PtrFromString(p)
    if err != nil { t.Fatal(err) }
    handle, err := syscall.CreateFile(name, syscall.GENERIC_READ, 0, nil, syscall.OPEN_EXISTING, syscall.FILE_ATTRIBUTE_NORMAL, 0)
    if err != nil { t.Fatal(err) }
    m.Steps = 42
    saveErr := Save(p,m)
    syscall.CloseHandle(handle)
    if saveErr == nil { t.Fatal("replacement unexpectedly succeeded with exclusive lock") }
    got, err := Load(p)
    if err != nil || got.Steps != 0 { t.Fatal("previous checkpoint not retained",err) }
    if err = Save(p,m); err != nil { t.Fatal(err) }
}
