package console

import "testing"

func TestLayout(t *testing.T) {
	for _,s:=range [][2]int{{104,20},{120,30},{180,42},{300,80}} {
		x,y,w,h:=layout(s[0],s[1])
		if x<70||y<1||w<32||h<1||x+w>s[0]||y+h>s[1] { t.Fatalf("invalid panel %v: %d %d %d %d",s,x,y,w,h) }
	}
	if _,_,w,_:=layout(80,25);w!=0 { t.Fatal("narrow terminal must use fallback") }
}
