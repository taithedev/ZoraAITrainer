package console

import "testing"

func TestResolve(t *testing.T) {
	for input,want:=range map[string]string{"01":"create","1":"create","new":"create","12":"autotrain","auto":"autotrain","auto train":"autotrain","02":"train","03":"load","04":"use","05":"clear","06":"12","07":"resume","08":"18","09":"inspect","10":"exit","00":"exit","/train":"train","LOAD MODEL":"load","legacy train":"2","supported formats":"10","help":"advanced"} {
		got,ok:=Resolve(input)
		if !ok||got!=want { t.Fatalf("%q: %q, %v; want %q",input,got,ok,want) }
	}
	if _,ok:=Resolve("not a command");ok { t.Fatal("invalid command accepted") }
}
func TestMatch(t *testing.T) {
	if m:=Match("tr");len(m)<2||m[0].ID!="train" { t.Fatalf("bad train matches: %v",m) }
	if m:=Match("mo");len(m)<5 { t.Fatalf("missing model commands: %v",m) }
	if m:=Match("gpu");len(m)==0||m[0].ID!="18" { t.Fatalf("bad GPU match: %v",m) }
	if len(Match("zzzzzz"))!=0 { t.Fatal("unexpected match") }
}
