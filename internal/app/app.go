package app

import (
	"fmt"
	"os"
	"strings"
	"time"
	"zora/internal/cliargs"
	"zora/internal/console"
	"zora/internal/corpus"
	"zora/internal/coverage"
	"zora/internal/demo"
	"zora/internal/diagnostics"
	"zora/internal/evaluation"
	"zora/internal/input"
	"zora/internal/interrupt"
	"zora/internal/languages"
	"zora/internal/llm"
	"zora/internal/logpath"
	"zora/internal/model"
	"zora/internal/paths"
	"zora/internal/presets"
	"zora/internal/reports"
	"zora/internal/runlog"
	"zora/internal/status"
	"zora/internal/store"
	"zora/internal/telemetry"
	"zora/internal/ui"
)

func Run() {
	if len(os.Args) > 1 && os.Args[1] == "llm" {
		if err := llm.Run(os.Args[2:]...); err != nil {
			ui.Error(err)
			os.Exit(1)
		}
		return
	}
	if cliargs.Handle() {
		return
	}
	console.Header()
	in := input.New(os.Stdin, os.Stdout)
	var m *model.Model
	var ids []int
	preset := presets.All[0]
	askPath := func() string { return paths.Clean(in.Ask("Dataset file or folder: ")) }
	for !in.Done {
		choice := console.Choose(in)
		if in.Done { return }
		switch strings.TrimLeft(choice, "0") {
		case "15", "16":
			folder := paths.Clean(in.Ask("AI project folder (paste or drag folder path): "))
			if folder == "" || in.Done { break }
			args := []string{"project-resume", folder}
			if strings.TrimLeft(choice, "0") == "15" {
				source := askPath()
				if source == "" || in.Done { break }
				fmt.Println("1 Quick test | 2 Balanced | 3 Large (more VRAM)")
				preset := []string{"quick", "balanced", "large"}[in.Int("Model size", 2, 1, 3)-1]
				args = []string{"project-new", folder, source, "--preset", preset}
			}
			minutes := in.Ask("Training duration in minutes [0 = step-based]: ")
			if minutes != "" { args = append(args, "--minutes", minutes) }
			steps := in.Ask("Step limit [1000 if no duration; otherwise time only]: ")
			if steps != "" { args = append(args, "--steps", steps) }
			device := in.Ask("Device [auto] (cuda / cpu / mps): ")
			if device != "" { args = append(args, "--device", device) }
			batch := in.Ask("Batch size [auto] (0 = auto): ")
			if batch != "" { args = append(args, "--batch", batch) }
			if in.Done { return }
			if e := llm.Run(args...); e != nil { ui.Error(e) }
		case "17":
			folder := paths.Clean(in.Ask("AI project folder: "))
			if folder == "" || in.Done { break }
			prompt := in.Ask("Prompt: ")
			args := []string{"project-generate", folder, "--prompt", prompt}
			tokens := in.Ask("Output bytes [100]: ")
			if tokens != "" { args = append(args, "--tokens", tokens) }
			temp := in.Ask("Temperature [0.8; 0 = greedy]: ")
			if temp != "" { args = append(args, "--temperature", temp) }
			if strings.EqualFold(in.Ask("Use best checkpoint? [y/N]: "), "y") { args = append(args, "--best") }
			if !in.Done { if e := llm.Run(args...); e != nil { ui.Error(e) } }
		case "19":
			folder := paths.Clean(in.Ask("AI project folder: "))
			if folder != "" && !in.Done { if e := llm.Run("project-inspect", folder); e != nil { ui.Error(e) } }
		case "18":
			if e := llm.Run("doctor"); e != nil { ui.Error(e) }
		case "1":
			p := askPath()
			r, e := corpus.Read(p)
			if e != nil {
				ui.Error(e)
				break
			}
			for i, p := range presets.All {
				fmt.Printf("  %d  %s (%d hidden units)\n", i+1, p.Name, p.Hidden)
			}
			preset = presets.All[in.Int("Preset", 1, 1, len(presets.All))-1]
			m, ids = model.New(r.Text, preset.Hidden)
			fmt.Println(r.Summary())
			fmt.Printf("Tokens: %d | Unknown tokens: %.2f%%\n", len(ids), coverage.Unknown(ids))
		case "2":
			if m == nil || len(ids) < 2 {
				fmt.Println("Import or attach a dataset first.")
				break
			}
			epochs := in.Int("Epochs", preset.Epochs, 1, 1000)
			steps := in.Int("Max steps per epoch", preset.Steps, 1, 1000000)
			if in.Done {
				return
			}
			ctx, cancel := interrupt.Watch()
			start := time.Now()
			var log *runlog.Log
			p, e := logpath.New()
			if e == nil {
				log, e = runlog.Open(p)
			}
			if e != nil {
				ui.Error(e)
			}
			fmt.Println("Training started. Ctrl+C stops and retains current weights.")
			m.TrainUntil(ids, epochs, steps, preset.Rate, func(ep, step, total int, loss float64) {
				d := time.Since(start)
				fmt.Println(status.Line(ep, epochs, step, total, loss, d))
				if log != nil {
					log.Add(ep, step, loss, telemetry.Rate((ep-1)*total+step, d), d)
				}
			}, func() bool { return ctx.Err() != nil })
			stopped := ctx.Err() != nil
			cancel()
			if log != nil {
				if e := log.Close(); e != nil {
					ui.Error(e)
				} else {
					fmt.Println("CSV log:", p)
				}
			}
			if stopped {
				fmt.Println("Training interrupted; weights retained.")
			} else {
				fmt.Println("Training finished.")
			}
			fmt.Println("Select 04 to save checkpoint.")
		case "3":
			if m == nil || m.Steps == 0 {
				fmt.Println("Train or load a trained model first.")
				break
			}
			for !in.Done {
				p := in.Ask("Prompt (blank to exit): ")
				if p == "" {
					break
				}
				n := in.Int("Output tokens", 60, 1, 500)
				fmt.Println(m.Generate(p, n, .85))
			}
		case "4":
			if m == nil {
				fmt.Println("No model.")
				break
			}
			p := paths.Clean(in.Ask("Save path [model.zora]: "))
			if p == "" {
				p = "model.zora"
			}
			if e := store.Save(p, m); e != nil {
				ui.Error(e)
			} else {
				fmt.Println("Saved:", p)
			}
		case "5":
			p := paths.Clean(in.Ask("Checkpoint path: "))
			n, e := store.Load(p)
			if e != nil {
				ui.Error(e)
				break
			}
			m = n
			ids = nil
			fmt.Println(reports.Model(m))
			fmt.Println("Choose 09 to attach a dataset and continue training.")
		case "6":
			fmt.Println(diagnostics.Text())
		case "7":
			m, ids = model.New(demo.Text, presets.All[0].Hidden)
			preset = presets.All[0]
			fmt.Println("Demo ready. Choose 02.")
		case "8":
			if m != nil {
				fmt.Println(reports.Model(m))
			} else {
				fmt.Println("No model.")
			}
		case "9":
			if m == nil {
				fmt.Println("Load or create a model first.")
				break
			}
			r, e := corpus.Read(askPath())
			if e != nil {
				ui.Error(e)
				break
			}
			ids = m.Encode(r.Text)
			fmt.Printf("%s | Unknown tokens %.2f%% (fixed vocabulary)\n", r.Summary(), coverage.Unknown(ids))
		case "10":
			fmt.Println(strings.Join(languages.All(), ", "))
		case "12":
			source := askPath()
			if source == "" {
				break
			}
			out := paths.Clean(in.Ask("Prepared dataset path [dataset.bin]: "))
			if out == "" {
				out = "dataset.bin"
			}
			if e := llm.Run("prepare", source, out); e != nil {
				ui.Error(e)
			}
		case "13":
			data := paths.Clean(in.Ask("Prepared dataset path: "))
			if data == "" {
				break
			}
			output := paths.Clean(in.Ask("Checkpoint path [model.pt]: "))
			if output == "" {
				output = "model.pt"
			}
			args := []string{"train", "--data", data, "--output", output}
			resume := paths.Clean(in.Ask("Resume checkpoint (blank for new model): "))
			if resume != "" {
				args = append(args, "--resume", resume)
			}
			for _, f := range []struct{ k, d string }{{"context", "128"}, {"width", "128"}, {"heads", "4"}, {"layers", "4"}, {"batch", "4"}, {"steps", "1000"}, {"accumulate", "1"}, {"lr", "0.0003"}, {"device", "auto"}} {
				v := in.Ask(f.k + " [" + f.d + "]: ")
				if v != "" {
					args = append(args, "--"+f.k, v)
				}
			}
			if in.Done {
				return
			}
			if e := llm.Run(args...); e != nil {
				ui.Error(e)
			}
		case "14":
			path := paths.Clean(in.Ask("Transformer checkpoint: "))
			if path == "" {
				break
			}
			prompt := in.Ask("Prompt: ")
			if e := llm.Run("generate", "--model", path, "--prompt", prompt); e != nil {
				ui.Error(e)
			}
		case "11":
			if m == nil {
				fmt.Println("No model.")
				break
			}
			r, e := corpus.Read(askPath())
			if e != nil {
				ui.Error(e)
				break
			}
			v, e := evaluation.Run(m, r.Text)
			if e != nil {
				ui.Error(e)
				break
			}
			fmt.Printf("Evaluated %d tokens | loss %.4f | ppl %.2f | unknown %.2f%%\n", v.Tokens, v.Loss, v.PPL, v.Unknown)
		case "", "exit":
			if choice != "" || in.Done {
				return
			}
		default:
			fmt.Println("Invalid selection.")
		}
	}
}
