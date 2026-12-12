package llm

import "testing"

func TestCandidates(t *testing.T) {
	w := candidates("windows", "")
	if len(w) < 3 || w[0].name != "py" || w[0].args[0] != "-3.12" {
		t.Fatalf("missing Windows Python launcher: %v", w)
	}
	if len(w)<4 || w[1].args[0]!="-3.11" || w[2].args[0]!="-3.10" { t.Fatalf("missing older compatible Windows Python launchers: %v",w) }
	if p := candidates("linux", "custom-python"); len(p) != 1 || p[0].name != "custom-python" {
		t.Fatalf("override not respected: %v", p)
	}
	if p := candidates("darwin", ""); p[0].name != "python3" {
		t.Fatalf("missing Python 3: %v", p)
	}
}
