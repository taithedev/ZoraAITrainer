package app

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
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
	"zora/internal/quickstart"
	"zora/internal/reports"
	"zora/internal/runlog"
	"zora/internal/status"
	"zora/internal/store"
	"zora/internal/telemetry"
	"zora/internal/ui"
)

func guidedTrain(in *input.Reader, allowPicker bool) (string, error) {
	var selected quickstart.Selection
	if runtime.GOOS == "windows" && allowPicker {
		picked, err := quickstart.Pick()
		if err == nil {
			selected = picked
		} else {
			fmt.Println("The Windows picker didn't open. You can paste paths below instead.")
			selected = quickstart.Ask(in)
		}
	} else {
		selected = quickstart.Ask(in)
	}
	if selected.Cancel {
		fmt.Println("Training cancelled. No files were changed.")
		return "", nil
	}
	args, err := quickstart.Preflight(selected)
	if err != nil {
		return "", err
	}
	fmt.Println("Zora will save progress in your model folder. Keep this window open.")
	if err := llm.Run(args...); err != nil {
		return "", err
	}
	if _, err := os.Stat(filepath.Join(args[1], "model.pt")); err != nil {
		return "", fmt.Errorf("Zora did not find a saved model; check the messages above and try again")
	}
	fmt.Printf("Latest model saved in: %s\n", args[1])
	return args[1], nil
}

func Run() {
	if len(os.Args) >= 2 && (os.Args[1] == "quickstart" || os.Args[1] == "--quickstart") {
		console.Header()
		in := input.New(os.Stdin, os.Stdout)
		if _, err := guidedTrain(in, len(os.Args) != 3 || os.Args[2] != "--console"); err != nil {
			ui.Error(err)
			os.Exit(1)
		}
		if !in.Done {
			in.Ask("Press Enter to close.")
		}
		return
	}
	if len(os.Args) > 1 && strings.EqualFold(os.Args[1], "autotrain") {
		if err := llm.Run(append([]string{"autotrain"}, os.Args[2:]...)...); err != nil {
			ui.Error(err)
			os.Exit(1)
		}
		return
	}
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
	activeProject, activeCheckpoint := "", ""
	activeName := func() string {
		if activeProject!="" { return filepath.Base(activeProject)+" (project)" }
		if activeCheckpoint!="" { return filepath.Base(activeCheckpoint)+" (checkpoint)" }
		if m!=nil { return "Legacy CPU model" }
		return "No model selected"
	}
	addTraining := func(args []string) []string {
		for _,f:=range []struct{ key,prompt string }{
			{"minutes","Training duration in minutes [0 = step-based]: "},
			{"steps","Step limit [1000 if no duration]: "},
			{"device","Device [auto]: "},
			{"batch","Batch size [auto]: "},
		} {
			if v:=in.Ask(f.prompt);v!="" { args=append(args,"--"+f.key,v) }
			if in.Done { return args }
		}
		return args
	}
	pause:=false
	for !in.Done {
		if pause && console.Interactive() { in.Ask("\nPress Enter to return to Model Studio...") }
		if in.Done { return }
		choice := console.Choose(in,activeName())
		if in.Done { return }
		id,ok:=console.Resolve(choice)
		if !ok {
			if choice!="" { fmt.Println("Unknown command. Type help to see available commands.");pause=true }
			continue
		}
		pause=true
		switch id {
		case "autotrain", "create":
			if folder, e := guidedTrain(in, console.Interactive()); e != nil {
				ui.Error(e)
			} else if folder != "" {
				activeProject, activeCheckpoint = folder, ""
				m = nil; ids = nil
				fmt.Println("Choose Use Model to try the model or Train Model to continue.")
			}
		case "load":
			path:=paths.Clean(in.Ask("Project folder or .pt / .zora checkpoint: "))
			if path==""||in.Done { break }
			info,e:=os.Stat(path)
			if e!=nil { ui.Error(e);break }
			if info.IsDir() {
				if e=llm.Run("project-inspect",path);e!=nil { ui.Error(e);break }
				activeProject,activeCheckpoint=path,"";m=nil;ids=nil
			} else if strings.EqualFold(filepath.Ext(path),".pt") {
				if e=llm.Run("inspect-checkpoint","--model",path);e!=nil { ui.Error(e);break }
				activeProject,activeCheckpoint="",path;m=nil;ids=nil
			} else if strings.EqualFold(filepath.Ext(path),".zora") {
				n,e:=store.Load(path);if e!=nil { ui.Error(e);break }
				m=n;ids=nil;activeProject,activeCheckpoint="",""
			} else { fmt.Println("Choose a project folder or .pt / .zora file.");break }
			fmt.Println("Selected:",activeName())
		case "train","resume":
			if activeProject==""&&activeCheckpoint=="" {
				if m!=nil { fmt.Println("For a legacy CPU model, use Legacy Train and Attach Legacy Dataset if needed.");break }
				if id=="resume" {
					folder:=paths.Clean(in.Ask("Existing model project folder: "))
					if folder==""||in.Done { break }
					if e:=llm.Run("project-inspect",folder);e!=nil { ui.Error(e);break }
					activeProject=folder
				} else { fmt.Println("Create Model or Load Model first.");break }
			}
			var args []string
			if activeProject!="" { args=[]string{"project-resume",activeProject} } else {
				data:=paths.Clean(in.Ask("Prepared dataset path (use Prepare Dataset first): "))
				if data==""||in.Done { break }
				out:=paths.Clean(in.Ask("Output checkpoint path (blank = update selected checkpoint): "))
				if out=="" { out=activeCheckpoint }
				args=[]string{"train","--data",data,"--resume",activeCheckpoint,"--output",out,"--validate"}
				args=addTraining(args)
				if !in.Done { if e:=llm.Run(args...);e!=nil { ui.Error(e) } else { activeCheckpoint=out } }
				break
			}
			if !in.Done { if e:=llm.Run(args...);e!=nil { ui.Error(e) } }
		case "use":
			if activeProject==""&&activeCheckpoint==""&&m==nil { fmt.Println("Create, train or load a model first.");break }
			if activeProject==""&&activeCheckpoint==""&&m.Steps==0 { fmt.Println("Train your model first.");break }
			for !in.Done {
				prompt:=in.Ask("Prompt (blank to return): ")
				if prompt==""||in.Done { break }
				if m!=nil&&activeProject==""&&activeCheckpoint=="" {
					n:=in.Int("Output tokens",60,1,500)
					if !in.Done { fmt.Println(m.Generate(prompt,n,.85)) }
					continue
				}
				var args []string
				if activeProject!="" { args=[]string{"project-generate",activeProject,"--prompt",prompt} } else { args=[]string{"generate","--model",activeCheckpoint,"--prompt",prompt} }
				if v:=in.Ask("Output bytes [100]: ");v!="" { args=append(args,"--tokens",v) }
				if !in.Done { if e:=llm.Run(args...);e!=nil { ui.Error(e);break } }
			}
		case "clear":
			if m!=nil&&activeProject==""&&activeCheckpoint=="" {
				if !strings.EqualFold(in.Ask("Unload legacy model? Unsaved weights will be lost. [y/N]: "),"y") { break }
			}
			m=nil;ids=nil;activeProject,activeCheckpoint="",""
			fmt.Println("Model selection cleared. Saved files were not deleted.")
		case "inspect":
			if activeProject!="" { if e:=llm.Run("project-inspect",activeProject);e!=nil { ui.Error(e) } } else if activeCheckpoint!="" {
				if e:=llm.Run("inspect-checkpoint","--model",activeCheckpoint);e!=nil { ui.Error(e) }
			} else if m!=nil { fmt.Println(reports.Model(m)) } else { fmt.Println("No model selected. Choose Create Model or Load Model.") }
		case "advanced":
			console.Advanced()
		case "exit":
			return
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
		case "runtime-setup":
			fmt.Println("Installs PyTorch and NumPy into a private environment. Requires internet and disk space.")
			if strings.EqualFold(in.Ask("Install CPU runtime? [y/N]: "), "y") { if e:=llm.Run("setup"); e!=nil { ui.Error(e) } }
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
			activeProject,activeCheckpoint="",""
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
			fmt.Println("Type Save Legacy Model to save a checkpoint.")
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
			activeProject,activeCheckpoint="",""
			fmt.Println(reports.Model(m))
			fmt.Println("Type Attach Legacy Dataset to attach data and continue training.")
		case "6":
			fmt.Println(diagnostics.Text())
		case "7":
			m, ids = model.New(demo.Text, presets.All[0].Hidden)
			activeProject,activeCheckpoint="",""
			preset = presets.All[0]
			fmt.Println("Demo ready. Type Legacy Train.")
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
		default:
			fmt.Println("Invalid selection.")
		}
	}
}
