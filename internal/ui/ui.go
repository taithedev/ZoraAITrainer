package ui

import (
	"fmt"
	"os"
	"strings"
	"zora/internal/terminal"
)

var Cyan = "\x1b[96m"
var Green = "\x1b[92m"
var Reset = "\x1b[0m"

func Init() {
	if os.Getenv("NO_COLOR") != "" || !terminal.Enable() {
		Cyan = ""
		Green = ""
		Reset = ""
	}
}
func Banner() {
	fmt.Print(Cyan + `   ______  ____  ____  ___      ___    ____
  /_  / / / / / / / / /   |    /   |  /  _/
   / / / /_/ / /_/ / / /| |   / /| |  / /
  / /_/ __  / _, _/ / ___ |  / ___ |_/ /
 /___/_/ /_/_/ |_| /_/  |_| /_/  |_/___/
` + Reset)
	fmt.Println("  ZORA AI TRAINER  //  V2.0  //  BY ZUZIFY\n  LOCAL NEURAL LAB / NO ACCOUNT REQUIRED")
}
func Bar(step, total int) string {
	n := step * 20 / total
	return "[" + strings.Repeat("=", n) + strings.Repeat(".", 20-n) + "]"
}
func Error(e error) { fmt.Println("ERROR:", e) }
