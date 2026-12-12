package app

import (
	"bufio"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
	"zora/internal/data"
	"zora/internal/demo"
	"zora/internal/eta"
	"zora/internal/metrics"
	"zora/internal/model"
	"zora/internal/parameters"
	"zora/internal/paths"
	"zora/internal/settings"
	"zora/internal/speed"
	"zora/internal/store"
	"zora/internal/ui"
	"zora/internal/validation"
)

var in = bufio.NewReader(os.Stdin)

func ask(p string) string {
	fmt.Print(ui.Cyan + p + ui.Reset)
	s, _ := in.ReadString('\n')
	return strings.TrimSpace(s)
}
func number(p string, d, min, max int) int {
	s := ask(fmt.Sprintf("%s [%d]: ", p, d))
	n, e := strconv.Atoi(s)
	if e != nil || !validation.Range(n, min, max) {
		return d
	}
	return n
}
func Run() {
	ui.Init()
	ui.Banner()
	var m *model.Model
	var tokens []int
	var path string
	for {
		fmt.Println("\n  01  Import dataset     02  Train AI       03  Chat / generate\n  04  Save model         05  Load model    06  System info\n  07  Demo dataset       08  Model info    00  Exit")
		switch ask("zora > ") {
		case "1", "01":
			p := paths.Clean(ask("Dataset path (TXT / CSV / JSON / JSONL): "))
			t, e := data.Read(p)
			if e != nil {
				ui.Error(e)
				break
			}
			m, tokens = model.New(t, settings.Hidden)
			path = p
			fmt.Printf("Loaded %s | %d tokens | %d vocabulary\n", path, len(tokens), len(m.Vocab))
		case "2", "02":
			if m == nil || len(tokens) < 2 {
				fmt.Println("Import a dataset first (or choose demo).")
				break
			}
			epochs := number("Epochs", 5, 1, 1000)
			steps := number("Max steps per epoch", 20000, 1, 1000000)
			start := time.Now()
			fmt.Print("\nTRAINING / CPU / neural next-token prediction\n\n")
			m.Train(tokens, epochs, steps, settings.Rate, func(ep, step, total int, loss float64) {
				fmt.Printf("%sTRAIN%s epoch %03d | %s %5d/%-5d | loss %.4f | ppl %.2f | %.0f tok/s | %s | ETA %s\n", ui.Green, ui.Reset, ep, ui.Bar(step, total), step, total, loss, metrics.PPL(loss), speed.Tokens((ep-1)*total+step, time.Since(start)), time.Since(start).Round(time.Millisecond), eta.Remaining((ep-1)*total+step, epochs*total, time.Since(start)).Round(time.Second))
			})
			fmt.Println("Training finished. Save your model with option 04.")
		case "3", "03":
			if m == nil {
				fmt.Println("Load or train a model first.")
				break
			}
			for {
				p := ask("you (blank to exit) > ")
				if p == "" {
					break
				}
				fmt.Println("zora > " + m.Generate(p, 60, 0.85))
			}
		case "4", "04":
			if m == nil {
				fmt.Println("No model.")
				break
			}
			p := ask("Save path [model.zora]: ")
			if p == "" {
				p = "model.zora"
			}
			if e := store.Save(p, m); e != nil {
				ui.Error(e)
			} else {
				fmt.Println("Saved:", p)
			}
		case "5", "05":
			p := strings.Trim(ask("Model path: "), "\"")
			loaded, e := store.Load(p)
			if e != nil {
				ui.Error(e)
				break
			}
			m = loaded
			tokens = nil
			fmt.Println("Loaded model. Generation available. Importing a dataset starts a new model.")
		case "6", "06":
			fmt.Println(settings.System())
		case "7", "07":
			m, tokens = model.New(demo.Text, settings.Hidden)
			fmt.Println("Demo loaded. Choose 02 to train.")
		case "8", "08":
			if m == nil {
				fmt.Println("No model.")
			} else {
				fmt.Printf("Vocabulary: %d | Hidden: %d | Parameters: %d | Trained steps: %d\n", len(m.Vocab), m.Hidden, parameters.Count(len(m.Vocab), m.Hidden), m.Steps)
			}
		case "0", "00", "exit":
			return
		case "":
			if _, e := in.Peek(1); e != nil {
				return
			}
		default:
			fmt.Println("Choose a menu number.")
		}
	}
}
