package console

import (
	"sort"
	"strings"
)

type Command struct {
	Number, Name, Description, ID string
	Aliases []string
}

var commands = []Command{
	{"01","Start Training","Choose a model folder and dataset","create",[]string{"new","create","create model","start"}},
	{"12","AutoTrain","Same two-input automatic training","autotrain",[]string{"auto","auto train"}},
	{"02","Train Model","Train the selected model","train",[]string{"train","fit"}},
	{"03","Load Model","Select an existing project or checkpoint","load",[]string{"load","open"}},
	{"04","Use Model","Generate text with your model","use",[]string{"use","chat","generate","inference"}},
	{"05","Clear Model","Unload selection; keep saved files","clear",[]string{"clear","unload"}},
	{"06","Prepare Dataset","Prepare text and code files","12",[]string{"dataset","prepare"}},
	{"07","Resume Training","Continue a project or checkpoint","resume",[]string{"resume","continue"}},
	{"08","GPU Diagnostics","Check CPU, CUDA or Metal","18",[]string{"gpu","doctor","diagnostics"}},
	{"09","Model Studio","Inspect the selected model","inspect",[]string{"studio","inspect","details"}},
	{"10","Exit","Close Zora","exit",[]string{"exit","quit","00"}},
	{"11","Advanced Commands","List optional and legacy commands","advanced",[]string{"advanced","help"}},
	{"","Runtime Setup","Install a private Python/PyTorch runtime","runtime-setup",[]string{"setup","install runtime"}},
	{"","Legacy Import","Create a small CPU model","1",[]string{"legacy create"}},
	{"","Legacy Train","Train the small CPU model","2",nil},
	{"","Legacy Generate","Generate with a small CPU model","3",nil},
	{"","Save Legacy Model","Save a .zora checkpoint","4",[]string{"save"}},
	{"","Load Legacy Model","Load a .zora checkpoint","5",nil},
	{"","System Information","Show system information","6",nil},
	{"","Legacy Demo","Load demo data","7",[]string{"demo"}},
	{"","Legacy Details","Show legacy model details","8",nil},
	{"","Attach Legacy Dataset","Attach data to a legacy model","9",[]string{"attach"}},
	{"","Supported Formats","List supported source languages","10",[]string{"formats","languages"}},
	{"","Evaluate Legacy Model","Evaluate on supplied data","11",nil},
	{"","Transformer Train","Advanced checkpoint training","13",nil},
	{"","Transformer Generate","Generate from a checkpoint","14",nil},
}

func normalized(s string) string { return strings.Join(strings.Fields(strings.ToLower(strings.TrimPrefix(strings.TrimSpace(s),"/")))," ") }

func Resolve(s string) (string,bool) {
	q:=normalized(s)
	for _,c:=range commands {
		if q==normalized(c.Name)||c.Number!=""&&(q==c.Number||strings.TrimLeft(q,"0")==strings.TrimLeft(c.Number,"0")&&q!="") { return c.ID,true }
		for _,a:=range c.Aliases { if q==a { return c.ID,true } }
	}
	return "",false
}

func Match(s string) []Command {
	q:=normalized(s)
	if q=="" { return nil }
	type item struct { c Command; score int }
	var results []item
	for _,c:=range commands {
		name:=normalized(c.Name)
		score:=0
		if q==name||q==c.Number { score=100 }
		if strings.HasPrefix(name,q)&&score<80 { score=80 }
		for _,word:=range strings.Fields(name) { if strings.HasPrefix(word,q)&&score<60 { score=60 } }
		for _,a:=range c.Aliases {
			if q==a&&score<90 { score=90 }
			if strings.HasPrefix(a,q)&&score<70 { score=70 }
		}
		if strings.Contains(name,q)&&score<40 { score=40 }
		if score>0 { results=append(results,item{c,score}) }
	}
	sort.SliceStable(results,func(i,j int)bool{return results[i].score>results[j].score})
	out:=make([]Command,0,len(results))
	for _,r:=range results { out=append(out,r.c) }
	return out
}
