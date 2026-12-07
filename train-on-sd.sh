#!/bin/bash
# Usage: ./train-on-sd.sh [--smoke | --autocorrect] [--run-key KEY]
#   --smoke        cheap zero-shot + rewriter check, run first
#   (no flag)      trains Ultimate-OCR-4 and downloads it to runs/<key>/Ultimate-OCR-4
#   --autocorrect  rewrites targets, trains Ultimate-OCR-4-Autocorrect on top of Ultimate-OCR-4, scores it
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
modal_bin=${MODAL_BIN:-modal}
if ! command -v "$modal_bin" >/dev/null && [[ -x "$HOME/.venvs/k2-modal/bin/modal" ]]; then
    modal_bin="$HOME/.venvs/k2-modal/bin/modal"
fi
cd "$here"
exec "$modal_bin" run --detach modal_train.py --output-dir "$here" "$@"
