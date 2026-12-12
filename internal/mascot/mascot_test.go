package mascot

import (
	"regexp"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestFrames(t *testing.T) {
	for _,size:=range [][2]int{{32,16},{70,30},{1,1}} {
		rows:=Frame(size[0],size[1],0)
		if len(rows)!=size[1] { t.Fatal("height") }
		for _,row:=range rows {
			s:=regexp.MustCompile("\x1b\\[[0-9;]+m").ReplaceAllString(row,"")
			if utf8.RuneCountInString(s)!=size[0] { t.Fatal("width") }
		}
		if size[0]>1 && strings.Join(rows,"")==strings.Join(Frame(size[0],size[1],0.7),"") { t.Fatal("static animation") }
	}
	if Frame(0,1,0)!=nil { t.Fatal("invalid dimensions") }
}

func TestSceneColor(t *testing.T) {
	p:=scene(64,64,0.2)
	red,green,blue:=false,false,false
	for _,c:=range p {
		red=red||(c.r>120&&c.r>c.g*1.5&&c.r>c.b*1.5)
		green=green||(c.g>120&&c.g>c.r*1.5&&c.g>c.b*1.5)
		blue=blue||(c.b>120&&c.b>c.r*1.5&&c.b>c.g*1.5)
	}
	if !red||!green||!blue { t.Fatal("missing rainbow channels") }
}
