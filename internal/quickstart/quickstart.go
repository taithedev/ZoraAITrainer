package quickstart

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"zora/internal/input"
	"zora/internal/paths"
)

type Selection struct {
	Folder string `json:"folder"`
	Source string `json:"source"`
	Cancel bool   `json:"cancel"`
}

func HasProject(folder string) bool {
	stat, err := os.Stat(filepath.Join(folder, "project.json"))
	return err == nil && stat.Mode().IsRegular()
}

func Preflight(s Selection) ([]string, error) {
	s.Folder, s.Source = localPath(s.Folder), localPath(s.Source)
	if s.Folder == "" {
		return nil, fmt.Errorf("choose a folder where Zora should save the model")
	}
	if info, err := os.Stat(s.Folder); err == nil && !info.IsDir() {
		return nil, fmt.Errorf("the model location is a file; choose a folder")
	} else if err != nil && !os.IsNotExist(err) {
		return nil, fmt.Errorf("cannot read the model folder: %w", err)
	}
	args := []string{"autotrain", s.Folder}
	existing := HasProject(s.Folder)
	if s.Source == "" {
		if existing {
			return args, nil
		}
		return nil, fmt.Errorf("choose a dataset file or folder")
	}
	info, err := os.Stat(s.Source)
	if err != nil && (!existing || !os.IsNotExist(err)) {
		return nil, fmt.Errorf("cannot open this dataset; choose a local file or extract the download first: %w", err)
	}
	if err == nil && !info.Mode().IsRegular() && !info.IsDir() {
		return nil, fmt.Errorf("choose a regular dataset file or folder")
	}
	if err == nil && !info.IsDir() {
		switch strings.ToLower(filepath.Ext(s.Source)) {
		case ".zip", ".gz", ".tar", ".rar", ".7z":
			return nil, fmt.Errorf("extract the dataset archive first, then choose the file or folder inside")
		case ".exe", ".pt", ".zora", ".gguf":
			return nil, fmt.Errorf("this is not a dataset; choose text, JSONL, CSV, source code, or a folder containing them")
		}
	}
	return append(args, s.Source), nil
}

func localPath(value string) string {
	value = paths.Clean(value)
	if value == "~" || strings.HasPrefix(value, "~/") || strings.HasPrefix(value, `~\`) {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, strings.TrimLeft(value[1:], `/\`))
		}
	}
	return value
}

func Ask(in *input.Reader) Selection {
	fmt.Println("\nSTART TRAINING  |  2 things to choose")
	fmt.Println("Paste or drag a path into each box. Zora chooses the training settings.")
	folder := localPath(in.Ask("1. Model folder (where Zora should save): "))
	if folder == "" || in.Done {
		return Selection{Cancel: true}
	}
	label := "2. Dataset file or folder (what Zora should learn from): "
	if HasProject(folder) {
		label = "2. Dataset file or folder (Enter = keep the saved dataset): "
	}
	source := localPath(in.Ask(label))
	if in.Done || (source == "" && !HasProject(folder)) {
		return Selection{Cancel: true}
	}
	return Selection{Folder: folder, Source: source}
}
