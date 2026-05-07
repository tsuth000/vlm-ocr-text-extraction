#!/usr/bin/env bash
# =============================================================================
# setup_qwen.sh  —  One-shot setup for ogl_qwen.py (Qwen2-VL-7B-Instruct)
# =============================================================================
# Paste this entire block into your terminal, or run:  bash setup_qwen.sh
#
# For CUDA GPU (default):  bash setup_qwen.sh
# For Apple MPS:           DEVICE=mps  bash setup_qwen.sh
# CPU only:                DEVICE=cpu  bash setup_qwen.sh
# =============================================================================

set -euo pipefail

DEVICE="${DEVICE:-cuda}"
MODEL_REPO="Qwen/Qwen2-VL-7B-Instruct"
MODEL_DIR="$HOME/qwen_weights"
VENV_DIR="$HOME/ogl_env"
TORCH_CUDA_URL="https://download.pytorch.org/whl/cu121"
TORCH_CPU_URL="https://download.pytorch.org/whl/cpu"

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
        warn "Homebrew not found — installing"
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
step "Installing Python packages"

pip install --quiet \
    pdf2image \
    Pillow \
    transformers \
    accelerate \
    qwen-vl-utils \
    pandas \
    openpyxl \
    bitsandbytes \
    huggingface_hub

if [[ "$DEVICE" == "cuda" ]]; then
    pip install --quiet torch torchvision \
        --index-url "$TORCH_CUDA_URL"
elif [[ "$DEVICE" == "mps" ]]; then
    pip install --quiet torch torchvision
else
    pip install --quiet torch torchvision \
        --index-url "$TORCH_CPU_URL"
fi

ok "Python packages installed"

# ── 4. Download model weights ─────────────────────────────────────────────────
step "Downloading $MODEL_REPO  →  $MODEL_DIR  (~15 GB)"
if [[ -d "$MODEL_DIR" ]] && [[ -n "$(ls -A "$MODEL_DIR" 2>/dev/null)" ]]; then
    warn "Model directory already exists — skipping download"
    warn "Delete $MODEL_DIR and re-run to force a fresh download"
else
    mkdir -p "$MODEL_DIR"
    hf download "$MODEL_REPO" \
        --local-dir "$MODEL_DIR"
    ok "Model weights saved to $MODEL_DIR"
fi

# ── 5. Smoke test ─────────────────────────────────────────────────────────────
step "Smoke-testing installation"
python3 - <<'PYEOF'
import sys
for pkg in ["pdf2image", "PIL", "torch", "transformers",
            "qwen_vl_utils", "pandas", "openpyxl"]:
    try:
        __import__(pkg)
    except ImportError as e:
        print(f"FAIL: {e}"); sys.exit(1)

import torch, transformers
print(f"  torch        {torch.__version__}")
print(f"  transformers {transformers.__version__}")
print(f"  CUDA         {'available' if torch.cuda.is_available() else 'not available'}")
print(f"  MPS          {'available' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'not available'}")
PYEOF
ok "All packages import successfully"

# ── 6. Done ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}══════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Setup complete!${NC}"
echo -e "${GREEN}══════════════════════════════════════════════════${NC}"
echo ""
echo "Activate environment:  source $VENV_DIR/bin/activate"
echo ""
echo "Run the extractor:"
echo ""
echo "  python3 ogl_qwen.py --model $MODEL_DIR --start 11"
echo ""
echo "With 28 GB VRAM, no quantization needed."
echo "For smaller GPUs:  add --quantize 4bit"
echo ""
