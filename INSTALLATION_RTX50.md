# Kineo Installation Guide (RTX 50-series / Blackwell GPU)

This guide documents the installation process for Kineo on systems with NVIDIA RTX 50-series GPUs (Blackwell architecture, sm_120), which require PyTorch nightly builds.

## Prerequisites

- Linux system (tested on Ubuntu with kernel 6.14.0)
- NVIDIA RTX 50-series GPU (e.g., RTX 5070, 5080, 5090)
- Python 3.10 (required - Python 3.12 is not supported)
- ~50GB disk space
- CUDA 12.8+ drivers

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/liris-xr/kineo.git
cd kineo
```

### 2. Install Python 3.10 via uv

Standard venv may fail on NTFS filesystems (no symlink support). Using `uv` is recommended:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv python install 3.10
```

The Python binary will be located at:
```
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/python
```

### 3. Set Up Environment Variables

```bash
# Installation directory for packages
export INSTALL_DIR=/path/to/packages
mkdir -p $INSTALL_DIR

# Temporary directory (needed if /tmp is too small)
export TMPDIR=/path/to/tmp
mkdir -p $TMPDIR

# Cache directory for pip
export PIP_CACHE=/path/to/pip_cache
mkdir -p $PIP_CACHE
```

### 4. Install PyTorch Nightly (Required for RTX 50-series GPUs)

RTX 50-series uses Blackwell architecture (sm_120) which is **only supported in PyTorch nightly** with CUDA 12.8:

```bash
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/pip install \
    --pre torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu128 \
    --target $INSTALL_DIR \
    --cache-dir $PIP_CACHE
```

### 5. Install Kineo and Dependencies

```bash
cd /path/to/kineo

TMPDIR=$TMPDIR \
SAM2_BUILD_ALLOW_ERRORS=1 \
SAM2_BUILD_CUDA=0 \
PYTHONPATH=$INSTALL_DIR \
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/pip install \
    --no-build-isolation \
    --target $INSTALL_DIR \
    --cache-dir $PIP_CACHE \
    .
```

### 6. Fix NumPy Version (Required)

Kineo requires numpy<2 due to deprecated `np.float_` usage in some dependencies:

```bash
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/pip install \
    "numpy<2" \
    --target $INSTALL_DIR \
    --upgrade
```

### 7. Install rerun-sdk

```bash
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/pip install \
    rerun-sdk \
    --target $INSTALL_DIR \
    --cache-dir $PIP_CACHE

# IMPORTANT: Reinstall numpy<2 after rerun-sdk (it installs numpy>=2)
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/pip install \
    "numpy<2" \
    --target $INSTALL_DIR \
    --upgrade
```

### 8. Install ffmpeg (Required for video processing)

```bash
export FFMPEG_DIR=/path/to/ffmpeg
mkdir -p $FFMPEG_DIR
cd $FFMPEG_DIR

curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o ffmpeg.tar.xz
tar xf ffmpeg.tar.xz
mv ffmpeg-*-amd64-static/* .
rm -rf ffmpeg-*-amd64-static ffmpeg.tar.xz
cd -
```

### 9. Download Model Checkpoints

```bash
cd /path/to/kineo
mkdir -p checkpoints

# NLF model (~471MB)
wget -O checkpoints/nlf_l_multi_0.3.2.torchscript \
    https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi.torchscript

# EfficientTAM model (~131MB)
wget -O checkpoints/efficienttam_s.pt \
    https://huggingface.co/yunyangx/efficient-track-anything/resolve/main/efficienttam_s.pt
```

### 10. Download SMPL-X Body Models

1. Register and download from https://smpl-x.is.tue.mpg.de/
2. Copy the required files:

```bash
mkdir -p body_models/smplx
cp /path/to/downloaded/models/smplx/SMPLX_NEUTRAL.pkl body_models/smplx/
cp /path/to/downloaded/models/smplx/SMPLX_NEUTRAL.npz body_models/smplx/
```

## Running the Demo

### Create a run script (recommended)

Create `run_demo.sh`:

```bash
#!/bin/bash

export INSTALL_DIR=/path/to/packages
export FFMPEG_DIR=/path/to/ffmpeg

PYTHONPATH="$INSTALL_DIR:$INSTALL_DIR/rerun_sdk" \
PATH="$FFMPEG_DIR:$INSTALL_DIR/bin:$PATH" \
~/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/bin/python \
    -m kineo.demo.offline.demo \
    --sequence-name "$1" \
    --batch-size 8 \
    --target-fps 50 \
    --shared-intrinsics \
    "${@:2}"
```

### Run the stone_quarry demo

```bash
chmod +x run_demo.sh
./run_demo.sh stone_quarry \
    ./assets/stone_quarry_1.mp4 \
    ./assets/stone_quarry_2.mp4 \
    ./assets/stone_quarry_3.mp4 \
    ./assets/stone_quarry_4.mp4 \
    ./assets/stone_quarry_5.mp4 \
    ./assets/stone_quarry_6.mp4
```

A GUI window will open for person selection - click on the person you want to track in each video view.

## Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| `AttributeError: module 'numpy' has no attribute 'float_'` | NumPy 2.x installed | Install `numpy<2` |
| `ModuleNotFoundError: No module named 'rerun'` | rerun_sdk path not included | Add `$INSTALL_DIR/rerun_sdk` to PYTHONPATH |
| `FileNotFoundError: [Errno 2] No such file or directory: 'ffprobe'` | ffmpeg not in PATH | Install static ffmpeg and add to PATH |
| `FileNotFoundError: SMPLX_NEUTRAL.pkl` | Missing body models | Download from smpl-x.is.tue.mpg.de |
| `RuntimeError: CUDA error: no kernel image is available for execution on the device` | PyTorch doesn't support sm_120 | Use PyTorch nightly with CUDA 12.8 |
| `OSError: [Errno 95] Operation not supported` (symlink error) | NTFS filesystem | Use `pip --target` instead of venv |
| Disk quota exceeded | Home directory full | Use `--target` and `--cache-dir` on external drive |

## Hardware Requirements

- **GPU**: NVIDIA RTX 50-series (tested on RTX 5070 with 12GB VRAM)
- **RAM**: 16GB+ recommended
- **Storage**: ~50GB for packages, models, and cache

## Verified Configuration

This guide was tested with:
- Ubuntu Linux (kernel 6.14.0)
- NVIDIA GeForce RTX 5070 (12GB VRAM)
- PyTorch 2.10.0.dev20251206+cu128
- Python 3.10.19
- CUDA 12.8
