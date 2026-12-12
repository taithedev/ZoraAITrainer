package mascot

import (
 "fmt"
 "io"
 "math"
 "strings"
 "time"
)

const Width = 39
const Height = 13

var robot = []string{
 "     ┌─┐     ",
 "  ╭──┴─┴──╮  ",
 "  │ ●   ● │  ",
 "  │  ▔▔▔  │  ",
 "  ╰─┬───┬─╯  ",
 " ╭──┴───┴──╮ ",
 " │  Z O R A │ ",
 " ╰──┬───┬──╯ ",
 "    └───┘    ",
}
var colors = []string{"\x1b[96m","\x1b[94m","\x1b[95m","\x1b[91m","\x1b[93m","\x1b[92m"}

func Frame(frame int, color bool) string {
 cells := make([][]string, Height)
 for y := range cells {
  cells[y] = make([]string, Width)
  for x := range cells[y] { cells[y][x] = " " }
 }
 for y, line := range robot {
  for x, ch := range []rune(line) {
   if ch != ' ' {
    v := string(ch)
    if color { v = "\x1b[97m"+v+"\x1b[0m" }
    cells[y+2][x+13] = v
   }
  }
 }
 for i:=0; i<3; i++ {
  theta := float64(frame)*0.25+float64(i)*2*math.Pi/3
  x:=19+int(math.Round(17*math.Cos(theta)))
  y:=6+int(math.Round(6*math.Sin(theta)))
  v:="◯"
  if color { v=colors[(frame/3+i*2)%len(colors)]+v+"\x1b[0m" }
  cells[y][x]=v
 }
 lines:=make([]string, Height)
 for y:=range cells { lines[y]=strings.Join(cells[y],"") }
 return strings.Join(lines,"\n")
}

func Play(w io.Writer, duration time.Duration, label string) {
 tick:=time.NewTicker(75*time.Millisecond)
 defer tick.Stop()
 end:=time.NewTimer(duration)
 defer end.Stop()
 for frame:=0;;frame++ {
  if frame>0 { fmt.Fprintf(w,"\x1b[%dA\r",Height+1) }
  fmt.Fprintln(w,Frame(frame,true))
  fmt.Fprintf(w,"\x1b[2K  %s\n",label)
  select {
  case <-end.C: return
  case <-tick.C:
  }
 }
}
