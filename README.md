# ZoraAITrainer — Zuzify

Offline console training for Windows, Linux and macOS. MIT licensed. No account, credits, subscription or service-imposed training quota. Hardware, available disk space and time determine what can be trained.

## Download

**Windows 10/11 Intel or AMD (recommended):** [ZoraAITrainer.exe](https://github.com/taithedev/ZoraAITrainer/releases/latest/download/ZoraAITrainer.exe) or [Windows ZIP with setup and launcher](https://github.com/taithedev/ZoraAITrainer/releases/latest/download/ZoraAITrainer-Windows-Recommended.zip). Extract the ZIP and run Setup-Windows.cmd if needed, then Launch-Zora.cmd. The setup requires an existing 64-bit Python installation and asks before installing dependencies. PowerShell execution policy may prevent the script from running; use the Runtime Setup menu or `llm setup` directly instead. The CPU runtime is the default, not a CUDA installer. Existing GPU-enabled Python environments are preserved and detected first. No administrator access is required for Zora's own private runtime.

Choose x64 for normal Intel/AMD PCs, arm64 for ARM devices. On macOS, choose x64 for Intel Macs or arm64 for Apple Silicon. Windows has standalone EXE and ZIP downloads; macOS/Linux have tar.gz packages and standalone executables. Extract packages before running. Releases include SHA-256 checksums. On Windows the trainer detects the Python launcher (including Python 3.12) automatically.

## Start training in two steps

On Windows, open **Launch-Zora.cmd** from the extracted ZIP, or open the EXE and choose **01 Start Training**. In the Windows picker:

1. **Model folder:** choose or create a folder where Zora should save your model.
2. **Dataset:** choose a training file (for example a text file) or a folder with training files. Extract ZIPs first.

Click **Start training**. Zora picks a model size and device, prepares the data, trains and saves its latest checkpoint. Keep the console window open. First-time setup needs Python 3.10+, internet access, and disk space if a compatible PyTorch runtime is not installed. It doesn't need a login or an API key.

To continue later, pick the same model folder and leave **Dataset** blank. Zora reuses the saved copy even if you moved the original. To use different data without overwriting the previous run, choose a new model folder. On Linux/macOS or when the Windows picker is unavailable, paste the same two paths at the console prompts. Use `zora quickstart --console` to choose the console explicitly.

Zora is training a small language model from scratch, not tuning ChatGPT or downloading a pretrained model. Train Model (02) continues the selected project with defaults; Load Model (03) selects an existing project or checkpoint, Use Model (04) generates text, Clear Model (05) unloads without deleting files, and Model Studio (09) inspects the selection. Manual settings remain available via CLI and advanced checkpoint training. Equivalent commands:

```sh
zora llm project-new ./my-ai ./data --preset balanced --steps 1000
zora llm project-resume ./my-ai --steps 1000
zora llm project-generate ./my-ai --prompt "Hello"
zora llm doctor
```

Auto batch sizing estimates a CUDA batch and probes forward/backward memory; it is not a guarantee against later optimizer memory exhaustion. Lower batch or model size if memory runs out. CPU training uses available logical threads minus one by default; use --threads to override. CUDA uses BF16 when supported, TF32 and fused AdamW; disk-backed byte batches use contiguous buffer conversion and pinned transfers. Project metrics include real throughput, loss, ETA, VRAM allocation and held-out loss at checkpoint intervals when the dataset is large enough. These are not fabricated utilization figures. GPU utilization depends on model dimensions, data and hardware, and is not guaranteed to reach 100%. The project remains a byte-level decoder-only model trained from scratch, not pretrained fine-tuning.

## Check instruction-following before sharing a model

Held-out loss and perplexity measure next-byte prediction, not whether a model follows requests or produces correct code. For a trusted **transformer** checkpoint, run this from the repository with the same Python 3.10+ and PyTorch environment you use to train:

```sh
python scripts/evaluate_instructions.py --model ./my-ai/model.pt
python -m unittest discover -s scripts -p test_evaluate_instructions.py
```

The first command generates real responses through the checked-out engine (CPU by default, greedy decoding, six cases, up to 60 seconds per case). It checks exact instructions, strict JSON and narrow Python AST fixtures without running generated code. It prints scores and the checkpoint SHA-256, not prompts, replies, or runtime logs. A missing response terminator prevents a full pass; a generation error leaves the case unscored; a nonzero exit means the smoke check did not pass. Run the same engine revision and device to compare results. If generation fails, confirm the existing model can generate with `zora llm project-generate` and that this Python environment can import PyTorch.

The evaluator reads the checkpoint’s UTF-8 byte context first and skips cases that cannot fit the wrapped prompt and expected response. It reports content correctness separately from the end marker; `not_scored` and `incomplete` are not failed model scores. For a small checkpoint, add `--suite zora-instructions-compact-v1` to try three shorter cases (use the same suite for comparisons). Use only trusted checkpoints.

Keep these prompts out of training data. Even 6/6 is not beta or release approval: validate on a larger private held-out suite, inspect real generations for correctness and safety, and run your platform checks. The second command tests the evaluator itself using fixtures and does not prove any trained model works. Legacy Go checkpoints are unaffected and are not accepted by this transformer evaluator.

## Transformer mode

Run `zora llm setup` (or select Runtime Setup in Advanced Commands) to create an isolated CPU PyTorch and NumPy runtime with an existing Python 3.10+ installation. Python 3.12 is recommended. For GPU support, use an existing compatible environment via `ZORA_PYTHON`, or supply an official wheel index with `zora llm setup --index-url URL` on supported platforms. Intel macOS uses PyTorch 2.2.2. Existing compatible system runtimes take priority. Alternatively, install Python 3.10+ and PyTorch 2.2+ using the appropriate installation command at https://pytorch.org/get-started/locally/ (choose CUDA for a supported NVIDIA GPU). The Go executable embeds the Python engine; set `ZORA_PYTHON` to your Python executable if necessary. The legacy Go trainer requires neither Python nor PyTorch.

Run the binary and choose Prepare Dataset to prepare a text/code dataset, or type Transformer Train and Transformer Generate for advanced checkpoint operations. Or use the CLI (replace `zora` with your executable path):

```sh
zora llm prepare ./examples/training.txt dataset.bin
zora llm train --data dataset.bin --output model.pt --context 32 --width 64 --heads 4 --layers 2 --batch 2 --steps 100
zora llm generate --model model.pt --prompt "Hello" --tokens 100
zora llm train --data dataset.bin --output model.pt --resume model.pt --steps 100
```

Use `zora llm train --help` for options. The number of steps is additional steps per run; resume restores weights, optimizer and step counter. Use an appropriate dataset and preserve backups of checkpoints. Dataset preparation streams recognized text/source files to disk; JSON/CSV files are treated as raw text, not parsed conversations. Only include data you have permission to use; remove secrets and private data before importing.

The engine is a decoder-only transformer with causal attention, learned positions, residual connections, layer normalization, tied byte embeddings, AdamW, gradient accumulation, optional CUDA BF16, checkpointing, and autoregressive generation. CUDA (including compatible ROCm builds), Apple MPS, Intel XPU and CPU are selected automatically when available; accelerator attention probes fall back to CPU if they fail. GPU support requires compatible PyTorch builds and drivers. A successful probe does not guarantee sufficient memory or support for every training operation. No fixed dataset size, layer count, width, context, or training-step cap in transformer mode. The byte vocabulary has 256 entries by design. Disk-backed random sampling does not load the entire corpus into RAM. A rotating flower marks live progress along with actual loss, perplexity, throughput and CUDA memory usage.

This is a foundational pretraining engine, not a production-scale distributed training framework. No multi-GPU distributed training, pretrained model import, BPE tokenization, LoRA, chat instruction tuning, or GGUF export yet. Large configurations may exhaust memory; train small models first. Checkpoints are PyTorch files, not compatible with Ollama. Use only trusted checkpoints. Per-step loss is training loss, not held-out evaluation. A model trained on a tiny corpus will not be a competent assistant. CPU/MPS/CUDA speed depends on the hardware.

## Legacy mode

Named legacy commands under Advanced Commands retain the v3 lightweight offline CPU trainer with its 32 MiB dataset limit and fixed small vocabulary. Existing `.zora` checkpoints remain usable; transformer models use `.pt` checkpoints instead.

## Build & releases

Go 1.23+: `go test ./...` then `go build -o ZoraAITrainer ./cmd/zora`. The release workflow runs on each main-branch push and publishes six cross-platform binaries with checksums after successful tests, including native CPU regression jobs on Windows x64, macOS Intel/Apple Silicon, Linux x64 and Linux ARM64. Windows ARM64 is cross-built; native PyTorch availability varies. Binaries are unsigned.


## Model Studio 4.5

The interactive menu shows a live procedural energy core with three large rotating rainbow orbital rings in a separate right-side panel. It uses true-color Unicode half-block rendering rather than a static image or a robot. Terminals narrower than 104 columns or shorter than 20 rows use the traditional text menu. Set ZORA_NO_ORB=1 or NO_COLOR=1 to disable the animation. Model Studio inspects a project, its checkpoints and the latest recorded metrics. Train Model and Resume Training accept a duration in minutes or a step limit; time limits are checked between optimizer updates and may be exceeded by evaluation or saving.

```sh
zora llm project-resume ./my-ai --minutes 60
zora llm project-inspect ./my-ai
zora llm project-generate ./my-ai --prompt "Hello" --best --temperature 0
```

Validation uses deterministic sampled batches from a separate held-out byte range when the corpus is sufficiently large. The best validation checkpoint is saved alongside the latest model. Existing checkpoint formats remain readable. New training logs report gradient norm, true loss-derived perplexity and peak allocated CUDA memory. A lower validation loss does not establish instruction-following ability.

Dataset folder imports now walk in deterministic order, prune ignored directories and reject output inside the source folder. Checkpoints clean up incomplete temporary files.

The fullscreen menu paints an explicit RGB #000000 background, uses a live rainbow orb on wide terminals, and displays command suggestions as you type. Tab cycles matching commands, Enter runs the selected command and Esc clears input. Narrow or noninteractive terminals use a text fallback. Window chrome and terminal opacity are controlled by the terminal host. The active model is a selected project/checkpoint; transformer weights are loaded by the backend when needed. Clear Model never deletes checkpoints.

## Credits

Developed by Zuzify, with AI-assisted contributions from OpenAI ChatGPT, including the orbital console, command autocomplete, and model workflow improvements.

### Windows checkpoint recovery

The trainer writes each checkpoint to a unique temporary file in the project folder, flushes and closes it before replacing the destination, and retries temporary sharing violations. A failed optional best-checkpoint save warns without aborting training. If a completed latest checkpoint cannot replace a locked destination, Zora reports the path of a preserved `.recovery-*.pt` file, which can be loaded explicitly. Do not run multiple trainers against the same project. For the NumPy warning, install it into the same Python interpreter as PyTorch (`py -3.12 -m pip install numpy` on Windows).

## Code signing policy

Windows releases are currently unsigned. See [the release signing policy and application preparation](docs/CODE-SIGNING.md) for build provenance, verification, and the proposed signing process. No trusted signing service has been approved or configured yet.

## AutoTrain (4.6)

Choose **12 AutoTrain** in Model Studio, enter a model folder and a dataset file or folder, and training starts without other questions. CLI: `ZoraAITrainer.exe autotrain "C:\\Models\\MyAI" "C:\\Datasets\\coding.txt"` (or `zora llm autotrain <folder> <dataset>`). If no compatible PyTorch runtime is detected, AutoTrain attempts to install a private CPU PyTorch and NumPy environment automatically. This requires existing 64-bit Python 3.10+, internet access and disk space; existing compatible runtimes and explicit ZORA_PYTHON overrides are preserved. AutoTrain selects a conservative architecture based on dataset size and detected accelerator, automatically calibrates CUDA batches, trains for up to 1,000 optimizer steps by default, validates on held-out bytes when possible, saves best/latest checkpoints and stops early after five validation evaluations without improvement. Use `--steps` or `--minutes` for a different budget. Reusing the same project resumes the prepared snapshot if the dataset is blank or the same source path; source edits are not imported automatically. Only one training process may write to a project at a time. Choose a new project for a different dataset. A dataset directory must not contain the project directory. A small dataset trains a small byte-level language model, not a general-purpose coding assistant; real capability requires enough high-quality data, compute and evaluation. AutoTrain does not download pretrained weights.
