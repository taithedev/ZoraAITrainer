package lex

import (
	"reflect"
	"testing"
)

func TestCode(t *testing.T) {
	got := Split("Foo(x);\n")
	want := []string{"Foo", "(", "x", ")", ";", "\n"}
	if !reflect.DeepEqual(got, want) {
		t.Fatal(got)
	}
}
