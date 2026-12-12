//go:build !windows

package terminal

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
)

func Enable() bool {
	s,e:=os.Stdout.Stat()
	return e==nil&&s.Mode()&os.ModeCharDevice!=0&&os.Getenv("TERM")!="dumb"
}

func stty(args ...string) ([]byte,error) {
	cmd:=exec.Command("stty",args...)
	cmd.Stdin=os.Stdin
	return cmd.Output()
}

func Size() (int,int) {
	b,e:=stty("size")
	if e!=nil { return 0,0 }
	var rows,cols int
	if _,e=fmt.Sscanf(string(b),"%d %d",&rows,&cols);e!=nil { return 0,0 }
	return cols,rows
}

func RawInput() (func(),bool) {
	b,e:=stty("-g")
	if e!=nil { return nil,false }
	state:=strings.TrimSpace(string(b))
	if _,e=stty("-icanon","-echo","min","1","time","0");e!=nil { return nil,false }
	return func(){ _,_=stty(state) },true
}
