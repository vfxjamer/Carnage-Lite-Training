#!/usr/bin/env bash
set -euo pipefail

# Bootstrap headless RLBot v5 evaluation dependencies + BotPack on Kaggle/Colab Linux.
BOTPACK_DIR="${1:-/tmp/botpack}"

# Preserve the preinstalled CUDA-matched PyTorch so C++ builds (GigaLearnCPP)
# never desynchronize from runtime libtorch_cpu.so symbols.
BOTPACK_PKGS=(onnxruntime rlgym-compat numpy scipy numba rocketsim uv)
if ! python3 -c "import torch" >/dev/null 2>&1; then
    BOTPACK_PKGS+=(torch)
fi
python3 -m pip install -q --upgrade --upgrade-strategy only-if-needed "${BOTPACK_PKGS[@]}"
# RLBot v5 currently publishes pre-release 2.x wheels on PyPI (`2.0.0b*`); plain `pip install rlbot` installs v4 (1.68.0).
python3 -m pip install -q --upgrade --upgrade-strategy only-if-needed --pre "rlbot>=2.0.0b0" "rlbot_flatbuffers~=0.19.0"
python3 -c "from rlbot.config import load_player_config; from rlbot.managers import Bot; import rlbot_flatbuffers"

if ! command -v dotnet >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq dotnet-sdk-8.0 || true
fi

if [ ! -d "$BOTPACK_DIR/.git" ]; then
    git clone --depth 1 https://github.com/RLBot/botpack "$BOTPACK_DIR"
fi

# Initialize Python / RLGym / C++ opponent submodules listed in rlbot_v5/roster.toml.
git -C "$BOTPACK_DIR" submodule update --init --depth 1 \
    Botpack/RLBot-Beast \
    Botpack/TensorBot-v5 \
    Botpack/RLBotPhoenixCS \
    Botpack/PartyCannon \
    Botpack/NoobBlack \
    Botpack/RLBot-Willo-24k \
    Botpack/NectoFamily \
    Botpack/Elementv5 \
    Botpack/RainStream \
    Botpack/Ripple-RLBot \
    Botpack/RLBot-Ducky \
    Botpack/RLBot-Wisp-v2-py \
    Botpack/Chronos \
    Botpack/GalactusV2 \
    Botpack/ByteBotpack \
    Botpack/Kira \
    Botpack/Dice-BotPackV5 \
    Botpack/FuryBotpack

echo "RLBot v5 BotPack staged at: $BOTPACK_DIR"
echo "Note: C++ GGLBot opponents (Chronos, GalactusV2, Megabyte, Kira, Dice, Fury, Rain, Ducky) require building their Linux binaries (see each repo's CMakeLists.txt / cpp.Dockerfile) before evaluation."
