#!/usr/bin/env bash
# Tạo .venv (Python 3.12 do uv quản lý) và cài cupflip + phụ thuộc. Chạy lại an toàn.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install -e .
