package cliargs

import (
	"fmt"
	"os"
	"strings"
	"zora/internal/edition"
	"zora/internal/languages"
)

func Handle() bool {
	if len(os.Args) < 2 {
		return false
	}
	switch os.Args[1] {
	case "--version", "-v":
		fmt.Println(edition.Name, edition.Version)
	case "--languages":
		fmt.Println(strings.Join(languages.All(), "\n"))
	case "--help", "-h":
		fmt.Println("ZoraAITrainer [--version | --languages | --help]\nUse llm --help for transformer commands.\nRun without arguments for the training console.")
	default:
		fmt.Fprintln(os.Stderr, "Unknown option. Use --help")
		os.Exit(2)
	}
	return true
}
