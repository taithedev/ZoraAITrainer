# ZoraAITrainer 2.0 — Zuzify

Offline Windows console trainer. Run ZoraAITrainer.exe, choose 07 for the included demo or 01 to import TXT, CSV, JSON, or JSONL, then 02 to train and 03 to generate. Save and load .zora files. Model is a small CPU neural next-token predictor, not a large language model or a reliable question-answering assistant. 256 vocabulary entries, four-token context, 32 hidden units. 32 MiB dataset limit. Loading checkpoints supports inference; importing a dataset starts a new model. No account, network or GPU required. Training time depends on hardware and dataset size.

Build: Go 1.23+, `go test ./...` then `go build -o ZoraAITrainer.exe ./cmd/zora` on Windows. Cross-build: `GOOS=windows GOARCH=amd64 go build -o ZoraAITrainer.exe ./cmd/zora`.

MIT license. Use datasets you have permission to use. Do not import private data into models you share.
