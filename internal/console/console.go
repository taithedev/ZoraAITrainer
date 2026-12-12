package console

import (
	"fmt"
	"os"
	"os/signal"
	"strings"
	"time"
	"zora/internal/edition"
	"zora/internal/input"
	"zora/internal/mascot"
	"zora/internal/terminal"
	"zora/internal/ui"
)

var entries = [][2]string{
	{"01  Import file or folder","02  Train / continue"},
	{"03  Generate text","04  Save checkpoint"},
	{"05  Load checkpoint","06  System diagnostics"},
	{"07  Demo dataset","08  Model details"},
	{"09  Attach dataset to model","10  Supported formats"},
	{"11  Evaluate legacy dataset","12  Prepare LLM dataset"},
	{"13  Train transformer","14  Generate with transformer"},
	{"15  Create AI project","16  Resume AI project"},
	{"17  Test AI project","18  GPU / PyTorch diagnostics"},
	{"19  Model Studio / inspect","00  Exit"},
}

func Header() {
	ui.Init()
	fmt.Printf("%sZORA / AI TRAINER%s  %s  |  ZUZIFY\n%s\nLocal training console  /  CPU / CUDA / Metal\nSTART HERE: 15 Create AI project | 19 Model Studio\n",ui.Cyan,ui.Reset,edition.Version,strings.Repeat("-",68))
}

func Menu() {
	fmt.Println()
	for _,row:=range entries { fmt.Printf("  %-31s %s\n",row[0],row[1]) }
}

func layout(cols,rows int)(x,y,w,h int) {
	if cols<104||rows<20 { return 0,0,0,0 }
	w=min(cols-70,rows*2-8)
	h=min(rows-4,w/2)
	x=cols-w
	y=(rows-h)/2+1
	return
}

func Choose(in *input.Reader) string {
	cols,rows:=terminal.Size()
	x,y,w,h:=layout(cols,rows)
	if w==0||ui.Cyan==""||os.Getenv("ZORA_NO_ORB")!="" {
		Menu()
		return in.Ask("zora > ")
	}
	restore,ok:=terminal.RawInput()
	if !ok {
		Menu()
		return in.Ask("zora > ")
	}
	fmt.Print("\x1b[?1049h\x1b[?25l")
	clean:=func(){ fmt.Print("\x1b[0m\x1b[?25h\x1b[?1049l"); restore() }
	defer clean()
	sig:=make(chan os.Signal,1)
	signal.Notify(sig,os.Interrupt)
	defer signal.Stop(sig)
	type key struct { b byte; err error }
	keys:=make(chan key,8)
	go func(){
		for {
			b,e:=in.Key()
			keys<-key{b,e}
			if e!=nil||b=='\r'||b=='\n'||b==3 { return }
		}
	}()
	ticker:=time.NewTicker(100*time.Millisecond)
	defer ticker.Stop()
	resize:=time.NewTicker(500*time.Millisecond)
	defer resize.Stop()
	start:=time.Now()
	choice:=""
	drawMenu:=func(){
		var b strings.Builder
		b.WriteString("\x1b[2J\x1b[H\x1b[96mZORA / AI TRAINER\x1b[0m  "+edition.Version+"  |  ZUZIFY")
		b.WriteString("\x1b[2;1H"+strings.Repeat("─",min(65,max(1,cols-1))))
		b.WriteString("\x1b[3;1HLOCAL MODEL STUDIO   /   CPU · CUDA · METAL")
		b.WriteString("\x1b[4;1H\x1b[90m15 Create AI project  /  19 Inspect project\x1b[0m")
		for i,row:=range entries { fmt.Fprintf(&b,"\x1b[%d;1H  %-31s %s",i+6,row[0],row[1]) }
		b.WriteString("\x1b[18;1H\x1b[96mzora > \x1b[0m"+choice)
		b.WriteString("\x1b[19;1H\x1b[90mEnter a menu number · Esc clears input\x1b[0m")
		fmt.Print(b.String())
	}
	drawOrb:=func(){
		if w==0 { return }
		var b strings.Builder
		for i,line:=range mascot.Frame(w,h,time.Since(start).Seconds()) { fmt.Fprintf(&b,"\x1b[%d;%dH%s",y+i,x,line) }
		if y+h<=rows { fmt.Fprintf(&b,"\x1b[%d;%dH\x1b[90mORBITAL CORE / LIVE\x1b[0m",y+h,x+max(0,(w-19)/2)) }
		fmt.Print(b.String())
	}
	drawMenu()
	drawOrb()
	for {
		select {
		case <-ticker.C: drawOrb()
		case <-resize.C:
			c,r:=terminal.Size()
			if c>0&&r>0&&(c!=cols||r!=rows) {
				cols,rows=c,r
				x,y,w,h=layout(cols,rows)
				drawMenu()
				drawOrb()
			}
		case <-sig:
			clean()
			os.Exit(130)
		case k:=<-keys:
			if k.err!=nil { in.Done=true; return "" }
			if k.b==3 { clean(); os.Exit(130) }
			if k.b=='\n'||k.b=='\r' { return choice }
			switch {
			case k.b==8||k.b==127: if len(choice)>0 { choice=choice[:len(choice)-1] }
			case k.b==27: choice=""
			case k.b>='0'&&k.b<='9': if len(choice)<2 { choice+=string(k.b) }
			default: continue
			}
			fmt.Printf("\x1b[18;1H\x1b[2K\x1b[96mzora > \x1b[0m%s",choice)
		}
	}
}
