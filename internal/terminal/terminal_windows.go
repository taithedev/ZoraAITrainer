package terminal

import (
	"os"
	"syscall"
	"unsafe"
)

func Enable() bool {
	k := syscall.NewLazyDLL("kernel32.dll")
	get := k.NewProc("GetConsoleMode")
	set := k.NewProc("SetConsoleMode")
	h := os.Stdout.Fd()
	var mode uint32
	r, _, _ := get.Call(h, uintptr(unsafe.Pointer(&mode)))
	if r == 0 {
		return false
	}
	r, _, _ = set.Call(h, uintptr(mode|4))
	return r != 0
}
