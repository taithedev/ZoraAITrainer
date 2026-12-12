# ZoraAITrainer 3.0 — Zuzify

A serious, offline console trainer for Windows, macOS and Linux (x64 and ARM64). MIT licensed. No account, network access or Python required.

Download a binary from [Releases](https://github.com/taithedev/ZoraAITrainer/releases). On Linux/macOS, run `chmod +x ZoraAITrainer-*` on the appropriate downloaded binary, then execute it from a terminal. macOS binaries are unsigned. Windows binaries are unsigned too.

## Usage

1. Select 01 to import an individual dataset or source folder, or 07 for a demo.
2. Select a preset, then 02 to train. Live loss, perplexity, token throughput, ETA and Go heap usage are reported; a CSV log is saved in the user configuration directory. Ctrl+C stops training and retains the current weights.
3. Select 03 to generate text, 04 to save, or 05 and 09 to resume training from saved weights. Select 11 to evaluate a separate dataset.

Supported source languages include Go, Python, C#, C, C++, Rust, Java, JavaScript, TypeScript, Kotlin, Swift, Ruby, PHP, Lua, Shell, PowerShell, SQL, HTML, CSS, Dart, Zig, R and Scala. TXT, CSV, TSV, JSON, JSONL, Markdown, XML, YAML and TOML can also be imported. Folder imports skip hidden paths, common build/dependency directories and obvious credential filenames; review your data yourself for secrets. Aggregate dataset limit: 32 MiB.

The engine is a small CPU neural next-token model (256-token vocabulary, four-token context), not an LLM or reliable coding assistant. Code input support means the tokenizer retains punctuation, capitalization and newlines, not that generated programs will compile. No CUDA or GGUF. V2 checkpoints remain readable; v3 checkpoints support resuming with an attached dataset using the saved vocabulary.

## Build and releases

Go 1.23+: `go test ./...` and `go build -o ZoraAITrainer ./cmd/zora` (add `.exe` on Windows). Every push to main triggers tests, six cross-builds and a GitHub Release with checksums via GitHub Actions. The application is implemented in Go; the listed languages are supported training inputs.

Use only data you have permission to train on. Models may reproduce training data. Never include private or sensitive data you don't intend to share.
