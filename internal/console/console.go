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

const black="\x1b[48;2;0;0;0m"
const normal="\x1b[0m"+black
const cyan="\x1b[96m"
const purple="\x1b[95m"
const gray="\x1b[38;2;155;155;165m"

func Header() {
	ui.Init()
	fmt.Printf("%sZORA / AI TRAINER%s  %s  |  ZUZIFY\nLocal AI training  /  Create · Train · Use · Manage\n",ui.Cyan,ui.Reset,edition.Version)
}

func Menu(active string) {
	fmt.Println("\nACTIVE MODEL:",active)
	for _,c:=range commands {
		if c.Number!="" { fmt.Printf("  %s  %-21s %s\n",c.Number,c.Name,c.Description) }
	}
	fmt.Println("Type a number or command name.")
}

func Advanced() {
	fmt.Println("\nADVANCED COMMANDS")
	for _,c:=range commands { if c.Number=="" { fmt.Printf("  %-24s %s\n",c.Name,c.Description) } }
	fmt.Println("Type any command name at the menu.")
}

func layout(cols,rows int)(x,y,w,h int) {
	if cols<104||rows<20 { return 0,0,0,0 }
	w=min(cols-70,rows*2-8)
	h=min(rows-4,w/2)
	x=cols-w
	y=(rows-h)/2+1
	return
}

func clip(s string,n int) string {
	var out []rune
	for _,r:=range s {
		if r<32||r==127 { continue }
		if len(out)>=n { break }
		out=append(out,r)
	}
	return string(out)
}

func Interactive() bool {
	c,r:=terminal.Size()
	i,e:=os.Stdin.Stat()
	return e==nil&&i.Mode()&os.ModeCharDevice!=0&&c>=46&&r>=24&&ui.Cyan!=""
}

func Choose(in *input.Reader,active string) string {
	if !Interactive() { Menu(active); return in.Ask("zora > ") }
	cols,rows:=terminal.Size()
	restore,ok:=terminal.RawInput()
	if !ok { Menu(active); return in.Ask("zora > ") }
	x,y,w,h:=layout(cols,rows)
	if os.Getenv("ZORA_NO_ORB")!="" { w=0 }
	fmt.Print("\x1b[?1049h\x1b[?25l"+normal)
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
	resize:=time.NewTicker(750*time.Millisecond)
	defer resize.Stop()
	start:=time.Now()
	choice:=""
	var cycle []Command
	cycleIndex:=0
	left:=func()int{ if w>0 { return x-2 }; return max(1,cols-1) }
	put:=func(b *strings.Builder,row int,text string){
		if row<=rows { fmt.Fprintf(b,"\x1b[%d;1H%s%s",row,normal,strings.Repeat(" ",left())); fmt.Fprintf(b,"\x1b[%d;1H%s%s",row,normal,text) }
	}
	drawMenu:=func(){
		var b strings.Builder
		b.WriteString(normal+"\x1b[2J\x1b[H")
		put(&b,1,cyan+clip("ZORA / AI TRAINER  "+edition.Version+"  |  ZUZIFY",left())+normal)
		put(&b,2,purple+strings.Repeat("─",min(65,left()))+normal)
		put(&b,3,gray+clip("Local AI Studio  /  CPU · CUDA · Metal",left())+normal)
		put(&b,4,cyan+"ACTIVE: "+normal+clip(active,max(0,left()-8)))
		put(&b,6,cyan+"QUICK ACTIONS"+normal)
		for i,c:=range commands[:6] {
			line:=fmt.Sprintf("  %s  %-18s",c.Number,c.Name)
			desc:=""; if left()>28 { desc=gray+clip(c.Description,left()-len(line)-2)+normal }
			put(&b,i+7,normal+line+"  "+desc)
		}
		put(&b,14,purple+"MODEL CONTROLS"+normal)
		for i,c:=range commands[6:12] {
			line:=fmt.Sprintf("  %s  %-18s",c.Number,c.Name)
			desc:=""; if left()>28 { desc=gray+clip(c.Description,left()-len(line)-2)+normal }
			put(&b,i+15,normal+line+"  "+desc)
		}
		fmt.Print(b.String())
	}
	drawPrompt:=func(){
		var b strings.Builder
		put(&b,22,cyan+"zora > "+normal+clip(choice,max(0,left()-10))+cyan+"▏"+normal)
		put(&b,23,gray+clip("Type a command · Tab cycles matches · Enter runs",left())+normal)
		matches:=Match(choice)
		if len(cycle)>0 { matches=cycle }
		available:=max(0,min(5,rows-24))
		for i:=0;i<available;i++ {
			line:=""
			if i<len(matches) {
				c:=matches[i]
				selected:=i==0
				if len(cycle)>0 { selected=i==cycleIndex }
				prefix:="  "; if selected { prefix="› " }
				line=prefix+c.Name
				if left()>len(line)+4 { line+="  "+clip(c.Description,left()-len(line)-2) }
				if selected { line=cyan+line+normal } else { line=gray+line+normal }
			}
			put(&b,24+i,line)
		}
		if len(matches)==0&&choice!="" { put(&b,24,gray+clip("No matching command. Type help for more.",left())+normal) }
		fmt.Print(b.String())
	}
	drawOrb:=func(){
		if w==0 { return }
		var b strings.Builder
		for i,line:=range mascot.Frame(w,h,time.Since(start).Seconds()) { fmt.Fprintf(&b,"\x1b[%d;%dH%s",y+i,x,line) }
		if y+h<=rows { fmt.Fprintf(&b,"\x1b[%d;%dH%s%sORBITAL CORE / LIVE%s",y+h,x+max(0,(w-19)/2),black,gray,normal) }
		fmt.Print(b.String())
	}
	drawMenu(); drawPrompt(); drawOrb()
	for {
		select {
		case <-ticker.C: drawOrb()
		case <-resize.C:
			c,r:=terminal.Size()
			if c>0&&r>0&&(c!=cols||r!=rows) {
				cols,rows=c,r
				x,y,w,h=layout(cols,rows)
				if os.Getenv("ZORA_NO_ORB")!="" { w=0 }
				drawMenu(); drawPrompt(); drawOrb()
			}
		case <-sig: clean(); os.Exit(130)
		case k:=<-keys:
			if k.err!=nil { in.Done=true; return "" }
			if k.b==3 { clean(); os.Exit(130) }
			if k.b=='\n'||k.b=='\r' {
				if _,ok:=Resolve(choice);!ok { m:=Match(choice);if len(m)==1 { return m[0].Name } }
				return choice
			}
			switch {
			case k.b==9:
				if len(cycle)==0 { cycle=Match(choice);cycleIndex=0 } else { cycleIndex=(cycleIndex+1)%len(cycle) }
				if len(cycle)>0 { choice=cycle[cycleIndex].Name }
			case k.b==8||k.b==127:
				if len(choice)>0 { choice=choice[:len(choice)-1] }
				cycle=nil
			case k.b==27: choice="";cycle=nil
			case k.b>=' '&&k.b<='~':
				if len(choice)<64 { choice+=string(k.b) };cycle=nil
			default: continue
			}
			drawPrompt()
		}
	}
}
