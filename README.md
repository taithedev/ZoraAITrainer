# ZoraAITrainer 4.1 — Zuzify

Offline console training for Windows, Linux and macOS. MIT licensed. No account, credits, subscription or service-imposed training quota. Hardware, available disk space and time determine what can be trained.

## Download

Choose x64 for normal Intel/AMD PCs, arm64 for ARM devices. On macOS, choose x64 for Intel Macs or arm64 for Apple Silicon. Windows has standalone EXE and ZIP downloads; macOS/Linux have tar.gz packages and standalone executables. Extract packages before running. Releases include SHA-256 checksums. On Windows the trainer detects the Python launcher (including Python 3.12) automatically.

## Transformer mode

Install Python 3.10+ and PyTorch 2.2+ using the appropriate installation command at https://pytorch.org/get-started/locally/ (choose CUDA for a supported NVIDIA GPU). The Go executable embeds the Python engine; set `ZORA_PYTHON` to your Python executable if necessary. The legacy Go trainer requires neither Python nor PyTorch.

Run the binary and choose 12 to prepare a text/code dataset, 13 to train a transformer, and 14 to generate text. Or use the CLI (replace `zora` with your executable path):

```sh
zora llm prepare ./examples/training.txt dataset.bin
zora llm train --data dataset.bin --output model.pt --context 32 --width 64 --heads 4 --layers 2 --batch 2 --steps 100
zora llm generate --model model.pt --prompt "Hello" --tokens 100
zora llm train --data dataset.bin --output model.pt --resume model.pt --steps 100
```

Use `zora llm train --help` for options. The number of steps is additional steps per run; resume restores weights, optimizer and step counter. Use an appropriate dataset and preserve backups of checkpoints. Dataset preparation streams recognized text/source files to disk; JSON/CSV files are treated as raw text, not parsed conversations. Only include data you have permission to use; remove secrets and private data before importing.

The engine is a decoder-only transformer with causal attention, learned positions, residual connections, layer normalization, tied byte embeddings, AdamW, gradient accumulation, optional CUDA BF16, checkpointing, and autoregressive generation. CPU, CUDA and Apple MPS are selected automatically when supported. No fixed dataset size, layer count, width, context, or training-step cap in transformer mode. The byte vocabulary has 256 entries by design. Disk-backed random sampling does not load the entire corpus into RAM. A rotating flower marks live progress along with actual loss, perplexity, throughput and CUDA memory usage.

This is a foundational pretraining engine, not a production-scale distributed training framework. No multi-GPU distributed training, pretrained model import, BPE tokenization, LoRA, chat instruction tuning, or GGUF export yet. Large configurations may exhaust memory; train small models first. Checkpoints are PyTorch files, not compatible with Ollama. Use only trusted checkpoints. Per-step loss is training loss, not held-out evaluation. A model trained on a tiny corpus will not be a competent assistant. CPU/MPS/CUDA speed depends on the hardware.

## Legacy mode

Menus 01–11 retain the v3 lightweight offline CPU trainer with its 32 MiB dataset limit and fixed small vocabulary. Existing `.zora` checkpoints remain usable; transformer models use `.pt` checkpoints instead.

## Build & releases

Go 1.23+: `go test ./...` then `go build -o ZoraAITrainer ./cmd/zora`. The release workflow runs on each main-branch push and publishes six cross-platform binaries with checksums after successful tests. Binaries are unsigned.
