package mascot

import (
 "strings"
 "testing"
 "unicode/utf8"
)

func TestFrames(t *testing.T) {
 for i:=0;i<100;i++ {
  frame:=Frame(i,false)
  if strings.Count(frame,"◯")!=3 { t.Fatalf("frame %d missing orbit circles",i) }
  lines:=strings.Split(frame,"\n")
  if len(lines)!=Height { t.Fatal("incorrect height") }
  for _,line:=range lines { if utf8.RuneCountInString(line)!=Width { t.Fatal("incorrect width") } }
 }
 if Frame(0,false)==Frame(1,false) { t.Fatal("orbit is static") }
 if Frame(0,true)==Frame(3,true) { t.Fatal("color animation is static") }
}
