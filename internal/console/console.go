package console

import (
	"fmt"
	"strings"
	"os"
	"time"
	"zora/internal/mascot"
	"zora/internal/edition"
	"zora/internal/ui"
)

func Header() {
	ui.Init()
	if info, err := os.Stdout.Stat(); err == nil && info.Mode()&os.ModeCharDevice != 0 && ui.Cyan != "" {
		mascot.Play(os.Stdout, 1800*time.Millisecond, "ZORA  /  MODEL STUDIO")
	}
	fmt.Printf("%sZORA / AI TRAINER%s  %s  |  ZUZIFY\n%s\nLocal training console  /  CPU / CUDA / Metal\nSTART HERE: 15 Create AI project | 19 Model Studio\n", ui.Cyan, ui.Reset, edition.Version, strings.Repeat("-", 68))
}
func Menu() {
	fmt.Println("\n  01  Import file or folder     02  Train / continue\n  03  Generate text             04  Save checkpoint\n  05  Load checkpoint           06  System diagnostics\n  07  Demo dataset              08  Model details\n  09  Attach dataset to model   10  Supported formats\n  11  Evaluate legacy dataset   12  Prepare LLM dataset\n  13  Train transformer         14  Generate with transformer\n  15  Create AI project          16  Resume AI project\n  17  Test AI project            18  GPU / PyTorch diagnostics\n  19  Model Studio / inspect    00  Exit")
}
