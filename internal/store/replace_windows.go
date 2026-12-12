package store

import (
    "syscall"
    "unsafe"
)

func replaceFile(from, to string) error {
    src, err := syscall.UTF16PtrFromString(from)
    if err != nil { return err }
    dst, err := syscall.UTF16PtrFromString(to)
    if err != nil { return err }
    proc := syscall.NewLazyDLL("kernel32.dll").NewProc("MoveFileExW")
    result, _, callErr := proc.Call(uintptr(unsafe.Pointer(src)), uintptr(unsafe.Pointer(dst)), 1|8)
    if result == 0 { return callErr }
    return nil
}
