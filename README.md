# ZoraAITrainer 4.2 — Zuzify

Offline console training for Windows, Linux and macOS. MIT licensed. No account, credits, subscription or service-imposed training quota. Hardware, available disk space and time determine what can be trained.

## Download

Choose x64 for normal Intel/AMD PCs, arm64 for ARM devices. On macOS, choose x64 for Intel Macs or arm64 for Apple Silicon. Windows has standalone EXE and ZIP downloads; macOS/Linux have tar.gz packages and standalone executables. Extract packages before running. Releases include SHA-256 checksums. On Windows the trainer detects the Python launcher (including Python 3.12) automatically.

## Guided projects (recommended)

Open Zora and choose 15. Paste or drag a destination folder path, then a dataset file or folder path. Choose Quick, Balanced or Large, training steps, device and batch size (blank uses automatic settings). The destination must be outside the dataset folder. Zora writes project.json, dataset.bin, model.pt and metrics.csv. Choose 16 to continue an existing project or 17 to generate text. Option 18 shows actual PyTorch device and GPU memory. Equivalent commands:

```sh
zora llm project-new ./my-ai ./data --preset balanced --steps 1000
zora llm project-resume ./my-ai --steps 1000
zora llm project-generate ./my-ai --prompt "Hello"
zora llm doctor
```

Auto batch sizing estimates a CUDA batch and probes forward/backward memory; it is not a guarantee against later optimizer memory exhaustion. Lower batch or model size if memory runs out. CPU training uses available logical threads minus one by default; use --threads to override. CUDA uses BF16 when supported, TF32 and fused AdamW; disk-backed byte batches use contiguous buffer conversion and pinned transfers. Project metrics include real throughput, loss, ETA, VRAM allocation and held-out loss at checkpoint intervals when the dataset is large enough. These are not fabricated utilization figures. GPU utilization depends on model dimensions, data and hardware, and is not guaranteed to reach 100%. The project remains a byte-level decoder-only model trained from scratch, not pretrained fine-tuning.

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

This is a foundational pretraining engine, not a production-scale distributed training framework. No multi-GPU distributed training or GGUF export. The raw-byte engine remains separate from the optional pretrained instruction workflow below. Large configurations may exhaust memory; train small models first. Checkpoints are PyTorch files, not compatible with Ollama. Use only trusted checkpoints. Per-step loss is training loss, not held-out evaluation. A model trained on a tiny corpus will not be a competent assistant. CPU/MPS/CUDA speed depends on the hardware.

## Legacy mode

Menus 01–11 retain the v3 lightweight offline CPU trainer with its 32 MiB dataset limit and fixed small vocabulary. Existing `.zora` checkpoints remain usable; transformer models use `.pt` checkpoints instead.

## Build & releases

Go 1.23+: `go test ./...` then `go build -o ZoraAITrainer ./cmd/zora`. The release workflow runs on each main-branch push and publishes six cross-platform binaries with checksums after successful tests. Binaries are unsigned.


## Optional pretrained instruction tuning (experimental)

Use the separate instruction commands rather than legacy menu 03 or raw byte menu 14. The legacy trainer has a four-token averaged context and cannot reliably follow coding instructions. Low raw-text loss does not imply good answers.

Install Python 3.10+ and the appropriate PyTorch build from https://pytorch.org/get-started/locally/ first. Then install optional packages:

    python -m pip install "transformers>=4.48,<5" "accelerate>=1.2,<2" "peft>=0.14,<1"
    python -m pip install tree-sitter-language-pack

The second line is optional for C# and Lua syntax checks. QLoRA also needs a compatible bitsandbytes build and CUDA GPU (not guaranteed on Windows, CPU or MPS). Start with batch 1, gradient accumulation 8, context 512, LoRA rank 8, and a small model. Full tuning and larger models require substantially more memory. CUDA/MPS/QLoRA require hardware-specific verification. LoRA does not make a large base model fit automatically. Model weights are downloaded from Hugging Face or loaded from a local pretrained directory; review the model card, license and redistribution terms separately from Zora's MIT license. For repeatable training use a pinned model revision.

JSONL uses language, question, answer and optional explanation fields. TXT uses ### Language, ### Question, ### Answer, optional ### Explanation and ### End on separate lines; colons and inline values are accepted. Indentation and Unicode are preserved. Answers alone are supervised, not explanations. Malformed records fail with their locations; exact duplicates are removed and normalized/near-duplicate groups remain on one side of the split. The heuristic does not detect all semantic paraphrases: audit holdout leakage for important benchmarks.

    zora llm instruction-prepare coding.jsonl instructions.json
    zora llm instruction-train --data instructions.json --model Qwen/Qwen2.5-Coder-0.5B-Instruct --output coding-model --mode lora --steps 100 --batch 1 --accumulate 8 --max-length 512
    zora llm instruction-generate --model coding-model/final --language python --prompt "Write python code that prints hello"
    zora llm instruction-evaluate --model coding-model/final --output evaluation.json

Qwen2.5-Coder-0.5B-Instruct is an example, not a bundled model; verify its current model card and license. To resume, repeat the original train command with --resume coding-model/checkpoint-25 (use an existing checkpoint). The Trainer restores model/adapter, optimizer, scheduler and step state. --steps is the total target, not additional steps. Raw .pt and legacy .zora files cannot be imported as Hugging Face models. Examples longer than max length are rejected, not silently truncated. Padding and prompt labels are masked; generation uses the same native chat template and EOS. Greedy generation is the default; set --temperature and --top-p for sampling.

The fixed Python/C#/Lua evaluation reports reference/AST matching and syntax where a parser is available. It does not run arbitrary model outputs or establish semantic correctness. It is an unseen evaluation only if those prompts and related examples were excluded from training. Use --data instructions.json for the held-out split. These experimental commands require independent model-quality and hardware tests before production use.

