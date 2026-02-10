# Burn Model Import from PyTorch

> Import pre-trained PyTorch model weights into Burn's Rust-native deep learning framework and run inference.

## Overview

### What is this?

This project demonstrates how to take a model trained in PyTorch and load its weights into a [Burn](https://burn.dev) model written in Rust. It supports multiple weight formats (PyTorch `.pt`, SafeTensors `.safetensors`, and Burn's native Burnpack `.bpk`) and includes a format conversion tool for optimized production loading.

### Why use this?

Moving from PyTorch training to Rust-based inference gives you memory safety, predictable performance, and deployment flexibility (native binaries, WebAssembly, embedded systems). Without this workflow, you'd need to manually serialize tensors, handle naming convention differences between frameworks, and write custom deserialization code. Burn's store abstraction and naming adapters handle all of this automatically.

### When to use this?

Use this workflow when you:
- Have a model trained in PyTorch that you want to deploy using Rust
- Need to run inference without a Python runtime (edge devices, WASM, serverless)
- Want to convert PyTorch weights to Burn's optimized Burnpack format for faster loading
- Are evaluating Burn as an inference backend for existing PyTorch models

**Example use cases:**
- Deploy an MNIST classifier trained in PyTorch as a standalone Rust binary
- Convert PyTorch SafeTensors weights to Burnpack for a production serving pipeline
- Validate that a Burn model architecture correctly mirrors a PyTorch model by loading weights and comparing predictions

---

## Quick Start

### Prerequisites

- **Rust** 1.75+ (with `cargo`)
- **Python** 3.10+ (only for training/exporting weights)
- PyTorch, torchvision, safetensors (Python packages, only for weight export)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tracel-ai-burn-model-import-from-pytorch.git
cd workflow-tracel-ai-burn-model-import-from-pytorch
```

### Step 1: Train and export weights (Python)

```bash
pip install -r scripts/requirements-pytorch.txt
python scripts/train_and_export_pytorch.py --output-dir weights/
```

This produces `weights/mnist.pt` and `weights/mnist.safetensors`.

### Step 2: Import and run inference (Rust)

```bash
# From PyTorch .pt format
cargo run --bin import-pytorch -- --weights weights/mnist.pt

# From SafeTensors format
cargo run --bin import-safetensors -- --weights weights/mnist.safetensors

# Test on a specific image (index 0-9999)
cargo run --bin import-pytorch -- --weights weights/mnist.pt --image-index 100
```

### Step 3 (Optional): Convert to Burnpack

```bash
# Convert from PyTorch to Burnpack
cargo run --bin convert-to-burnpack -- --format pytorch --output-dir weights/

# Load from Burnpack
cargo run --bin import-burnpack -- --model weights/mnist
```

---

## Project Structure

```
workflow-tracel-ai-burn-model-import-from-pytorch/
├── README.md
├── Cargo.toml                          # Rust project manifest
├── .gitignore
├── src/
│   ├── lib.rs                          # Library root (re-exports)
│   ├── model/
│   │   └── mod.rs                      # Burn model matching PyTorch architecture
│   ├── importers/
│   │   ├── mod.rs                      # Importer module index
│   │   ├── pytorch.rs                  # Load from .pt files
│   │   ├── safetensors.rs              # Load from .safetensors files
│   │   └── burnpack.rs                 # Load/save Burnpack .bpk files
│   ├── inference/
│   │   └── mod.rs                      # MNIST inference logic
│   └── bin/
│       ├── import_pytorch.rs           # CLI: import from PyTorch
│       ├── import_safetensors.rs       # CLI: import from SafeTensors
│       ├── convert_to_burnpack.rs      # CLI: convert to Burnpack format
│       └── import_burnpack.rs          # CLI: import from Burnpack
├── scripts/
│   ├── train_and_export_pytorch.py     # PyTorch training + weight export
│   └── requirements-pytorch.txt        # Python dependencies
└── weights/
    └── .gitkeep                        # Weights directory (files excluded from git)
```

**Why this structure?** The code is organized by responsibility: `model/` defines the architecture, `importers/` handles format-specific weight loading, `inference/` runs predictions, and `bin/` provides CLI entry points. This mirrors common Rust project conventions and scales naturally if you add more model architectures or import formats.

---

## Configuration

### CLI Parameters

All binaries support `--help` for full usage information.

#### `import-pytorch`

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--weights` | Path to the `.pt` weights file | `weights/mnist.pt` |
| `--image-index` | MNIST test image index (0-9999) | `42` |

#### `import-safetensors`

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--weights` | Path to the `.safetensors` weights file | `weights/mnist.safetensors` |
| `--image-index` | MNIST test image index (0-9999) | `42` |

#### `convert-to-burnpack`

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--format` | Source format: `pytorch` or `safetensors` | *required* |
| `--weights` | Path to source weights file | auto-detected |
| `--output-dir` | Output directory for `.bpk` file | `.` |
| `--name` | Output filename (without `.bpk`) | `mnist` |

#### `import-burnpack`

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Path to `.bpk` file (without extension) | *required* |
| `--image-index` | MNIST test image index (0-9999) | `42` |

### Logging

Set `RUST_LOG` for detailed output:

```bash
RUST_LOG=info cargo run --bin import-pytorch -- --weights weights/mnist.pt
```

---

## Detailed Usage

### Workflow Steps

1. **Define the matching Burn model** (`src/model/mod.rs`): The Burn model struct must mirror the PyTorch architecture exactly — same layer types, dimensions, and field names matching the state dict keys.

2. **Load from PyTorch format** (`src/importers/pytorch.rs`): Uses `PytorchStore::from_file()` to read a `.pt` state dict and map weights to the Burn model fields by name.

3. **Load from SafeTensors format** (`src/importers/safetensors.rs`): Uses `SafetensorsStore` with `PyTorchToBurnAdapter` to handle naming convention differences between PyTorch and Burn (e.g., batch norm parameter names).

4. **Convert to Burnpack** (`src/importers/burnpack.rs`): Saves the loaded model in Burn's native `.bpk` format. This avoids format translation overhead at runtime and is recommended for production.

5. **Run inference** (`src/inference/mod.rs`): Loads an MNIST test image, normalizes it (mean=0.1307, std=0.3081), runs the forward pass, and prints the predicted digit.

### Model Architecture

The model is a small CNN for MNIST digit classification:

| Layer | Type | Parameters |
|-------|------|-----------|
| conv1 | Conv2d | 1 → 8 channels, 3×3 kernel |
| conv2 | Conv2d | 8 → 16 channels, 3×3 kernel |
| conv3 | Conv2d | 16 → 24 channels, 3×3 kernel |
| norm1 | BatchNorm2d | 24 features |
| fc1 | Linear | 11616 → 32 |
| fc2 | Linear | 32 → 10 |
| norm2 | BatchNorm1d | 10 features |

### Adding Your Own Model

To import a different PyTorch model:

1. Define a matching Burn model struct in `src/model/` with the same layer names and dimensions
2. Update the `init()` method to match the architecture
3. Update the `forward()` method to match the computation graph
4. Use the same importer functions — they work with any model implementing Burn's `Module` trait

---

## References

- [Burn Framework](https://burn.dev) — The Rust deep learning framework
- [Burn Book — Importing Models](https://burn.dev/book) — Official documentation on model import
- [Burn GitHub Repository](https://github.com/tracel-ai/burn) — Source implementation this workflow is based on
- [SafeTensors](https://huggingface.co/docs/safetensors/) — Safe, fast tensor serialization format

---

## License

This project is licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
