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

type coord struct { X,Y int16 }
type rect struct { Left,Top,Right,Bottom int16 }
type screenInfo struct {
	Size, Cursor coord
	Attributes uint16
	Window rect
	Maximum coord
}

func Size() (int,int) {
	var s screenInfo
	p:=syscall.NewLazyDLL("kernel32.dll").NewProc("GetConsoleScreenBufferInfo")
	r,_,_:=p.Call(os.Stdout.Fd(),uintptr(unsafe.Pointer(&s)))
	if r==0 { return 0,0 }
	return int(s.Window.Right-s.Window.Left+1),int(s.Window.Bottom-s.Window.Top+1)
}

func RawInput() (func(),bool) {
	k:=syscall.NewLazyDLL("kernel32.dll")
	get,set:=k.NewProc("GetConsoleMode"),k.NewProc("SetConsoleMode")
	h:=os.Stdin.Fd()
	var mode uint32
	r,_,_:=get.Call(h,uintptr(unsafe.Pointer(&mode)))
	if r==0 { return nil,false }
	r,_,_ = set.Call(h,uintptr((mode &^ (2|4)) | 0x0200))
	if r==0 { return nil,false }
	return func(){ set.Call(h,uintptr(mode)) },true
}
