package console

import (
	"fmt"
	"strings"
	"zora/internal/edition"
	"zora/internal/ui"
)

func Header() {
	ui.Init()
	fmt.Printf("%sZORA / AI TRAINER%s  %s  |  ZUZIFY\n%s\nLocal training console  /  CPU  /  Offline\n", ui.Cyan, ui.Reset, edition.Version, strings.Repeat("-", 68))
}
func Menu() {
	fmt.Println("\n  01  Import file or folder     02  Train / continue\n  03  Generate text             04  Save checkpoint\n  05  Load checkpoint           06  System diagnostics\n  07  Demo dataset              08  Model details\n  09  Attach dataset to model   10  Supported formats\n  11  Evaluate dataset          00  Exit")
}
