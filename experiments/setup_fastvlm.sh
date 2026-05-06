#!/usr/bin/env bash
# =============================================================================
# setup_fastvlm.sh  —  One-shot setup for ogl_fastvlm.py
# =============================================================================
# Paste this entire block into your terminal, or run:  bash setup_fastvlm.sh
#
# What it does:
#   1. Installs system packages  (poppler, Python venv)
#   2. Creates a virtual environment at  ~/ogl_env
#   3. Installs all Python dependencies
#   4. Downloads FastVLM-1.5B-Instruct weights to  ~/fastvlm_weights
#   5. Prints a ready-to-run example command
#
# Supports:  Ubuntu 22.04 / 24.04  ·  Debian 12  ·  macOS 13+ (Homebrew)
#
# For CUDA GPU (default):  bash setup_fastvlm.sh
# For Apple MPS:           DEVICE=mps  bash setup_fastvlm.sh
# CPU only:                DEVICE=cpu  bash setup_fastvlm.sh
# =============================================================================

set -euo pipefail

DEVICE="${DEVICE:-cuda}"
MODEL_REPO="apple/FastVLM-7B"
MODEL_DIR="$HOME/fastvlm_weights"
VENV_DIR="$HOME/ogl_env"
TORCH_CPU_URL="https://download.pytorch.org/whl/cpu"
TORCH_CUDA121_URL="https://download.pytorch.org/whl/cu121"

CYAN='\033[0;36m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
step() { echo -e "\n${CYAN}▶ $*${NC}"; }
ok()   { echo -e "${GREEN}✓ $*${NC}"; }
warn() { echo -e "${YELLOW}⚠ $*${NC}"; }

# ── 0. Detect OS ──────────────────────────────────────────────────────────────
step "Detecting OS"
OS="$(uname -s)"
case "$OS" in
  Linux*)  PLATFORM=linux  ;;
  Darwin*) PLATFORM=macos  ;;
  *)       echo "Unsupported OS: $OS"; exit 1 ;;
esac
ok "Platform: $PLATFORM   Device: $DEVICE"

# ── 1. System packages ────────────────────────────────────────────────────────
step "Installing system packages"
if [[ "$PLATFORM" == "linux" ]]; then
    sudo apt-get update -qq
    # libgl1-mesa-glx was renamed to libgl1 in Ubuntu 22.04
    LIBGL="libgl1"
    apt-cache show libgl1 &>/dev/null || LIBGL="libgl1-mesa-glx"
    sudo apt-get install -y -qq \
        python3 python3-pip python3-venv \
        poppler-utils \
        "$LIBGL" libglib2.0-0 \
        curl
    ok "apt packages installed"

elif [[ "$PLATFORM" == "macos" ]]; then
    if ! command -v brew &>/dev/null; then
        warn "Homebrew not found — installing now"
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    fi
    brew install poppler python3
    ok "Homebrew packages installed"
fi

# ── 2. Virtual environment ────────────────────────────────────────────────────
step "Creating virtual environment at $VENV_DIR"
python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --quiet --upgrade pip wheel
ok "Virtual environment ready"

# ── 3. Python dependencies ────────────────────────────────────────────────────
step "Installing Python packages  (this may take a few minutes)"

# Core packages independent of device
pip install --quiet \
    pdf2image \
    Pillow \
    transformers \
    accelerate \
    sentencepiece \
    protobuf \
    huggingface_hub \
    pandas \
    openpyxl

# PyTorch — choose index by device
if [[ "$DEVICE" == "cuda" ]]; then
    warn "Installing CUDA 12.1 build of PyTorch (change TORCH_CUDA121_URL if needed)"
    pip install --quiet torch torchvision \
        --index-url "$TORCH_CUDA121_URL"
    # bitsandbytes enables 4-bit / 8-bit quantization
    pip install --quiet bitsandbytes
elif [[ "$DEVICE" == "mps" ]]; then
    # MPS = Apple Silicon; standard torch build includes MPS support
    pip install --quiet torch torchvision
else
    pip install --quiet torch torchvision \
        --index-url "$TORCH_CPU_URL"
fi

ok "Python packages installed"

# ── 4. Download FastVLM weights ───────────────────────────────────────────────
step "Downloading $MODEL_REPO  →  $MODEL_DIR"
if [[ -d "$MODEL_DIR" ]] && [[ -n "$(ls -A "$MODEL_DIR" 2>/dev/null)" ]]; then
    warn "Model directory already exists and is non-empty — skipping download"
    warn "Delete $MODEL_DIR and re-run to force a fresh download"
else
    mkdir -p "$MODEL_DIR"
    python3 - <<PYEOF
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="$MODEL_REPO",
    local_dir="$MODEL_DIR",
    ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
)
PYEOF
    ok "Model weights saved to $MODEL_DIR"
fi

# ── 5. Smoke test ─────────────────────────────────────────────────────────────
step "Smoke-testing installation"
python3 - <<'PYEOF'
import sys
errors = []
for pkg in ["pdf2image", "PIL", "torch", "transformers", "pandas", "openpyxl"]:
    try:
        __import__(pkg)
    except ImportError as e:
        errors.append(str(e))
if errors:
    print("FAIL:", "\n".join(errors)); sys.exit(1)

import torch
print(f"  torch       {torch.__version__}")
import transformers
print(f"  transformers {transformers.__version__}")

cuda_ok = torch.cuda.is_available()
mps_ok  = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
print(f"  CUDA        {'available' if cuda_ok else 'not available'}")
print(f"  MPS         {'available' if mps_ok  else 'not available'}")
PYEOF
ok "All packages import successfully"

# ── 6. Done — print run command ───────────────────────────────────────────────
echo ""
echo -e "${GREEN}══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Setup complete!${NC}"
echo -e "${GREEN}══════════════════════════════════════════════════════${NC}"
echo ""
echo "Activate the environment:       source $VENV_DIR/bin/activate"
echo ""
echo "Run the extractor:"
echo ""

if [[ "$DEVICE" == "cuda" ]]; then
    echo "  python3 ogl_fastvlm.py assignment.pdf \\"
    echo "      --model $MODEL_DIR \\"
    echo "      --device cuda --quantize 4bit --start 11"
elif [[ "$DEVICE" == "mps" ]]; then
    echo "  python3 ogl_fastvlm.py assignment.pdf \\"
    echo "      --model $MODEL_DIR \\"
    echo "      --device mps --start 11"
else
    echo "  python3 ogl_fastvlm.py assignment.pdf \\"
    echo "      --model $MODEL_DIR \\"
    echo "      --device cpu --start 11"
fi

echo ""
echo "Output:  <pdf_basename>_catalog.xlsx"
echo ""

# ── offline re-install note ───────────────────────────────────────────────────
echo "To install on an air-gapped machine, first run on this machine:"
echo ""
echo "  mkdir -p ~/fastvlm_offline/wheels"
echo "  pip download -d ~/fastvlm_offline/wheels \\"
echo "      pdf2image Pillow torch torchvision transformers accelerate \\"
echo "      sentencepiece protobuf huggingface_hub pandas openpyxl bitsandbytes"
echo ""
echo "  # Copy ~/fastvlm_offline/ and ~/fastvlm_weights/ to the offline machine, then:"
echo "  pip install --no-index --find-links ~/fastvlm_offline/wheels \\"
echo "      pdf2image Pillow torch torchvision transformers accelerate \\"
echo "      sentencepiece protobuf huggingface_hub pandas openpyxl bitsandbytes"
echo ""
