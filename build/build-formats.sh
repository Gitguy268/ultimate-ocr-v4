#!/bin/sh
# GGUF (BF16 model + mmproj, dyn Q3/Q4/Q5), MLX BF16 and OpenVINO int4/int8 for one model folder, as for v3.
# usage: build-formats.sh NAME MODEL_DIR      (resumable: every step skips finished output)
set -eu
export PATH=/opt/homebrew/bin:$PATH
name=$1 src=$2
R=${R:-$HOME/hf-calibrate-round}  # holds llama.cpp/ and lvw-calibrate/ checkouts, and work/Ultimate-OCR-v3/calib
P=${P:-$HOME/.venvs/hf-calibrate/bin/python}  # torch, transformers, gguf, mlx-vlm
OV=${OV:-$HOME/.venvs/hf-ov/bin/python}  # optimum-intel, openvino, nncf
B=$(cd "$(dirname "$0")" && pwd)/$name
mkdir -p "$B/gguf"
log() { echo "$(date '+%F %T') $*"; }

[ -f "$B/gguf/model.gguf" ] || $P "$R/llama.cpp/convert_hf_to_gguf.py" "$src" --outtype bf16 --outfile "$B/gguf/model.gguf" > "$B/gguf-model.log" 2>&1
[ -f "$B/gguf/mmproj.gguf" ] || $P "$R/llama.cpp/convert_hf_to_gguf.py" "$src" --mmproj --outtype bf16 --outfile "$B/gguf/mmproj.gguf" > "$B/gguf-mmproj.log" 2>&1
log "gguf done"
# Same text calibration set as v3, so the dyn quants of the two versions are comparable.
[ -d "$B/calib" ] || cp -R "$R/work/Ultimate-OCR-v3/calib" "$B/calib"
ln -sf "$B/gguf/model.gguf" "$B/$name-BF16.gguf"  # dyn_quant.sh names its outputs after this file
[ -f "$B/dyn/results.json" ] || PYTHON=$P sh "$R/lvw-calibrate/dyn_quant.sh" "$B/$name-BF16.gguf" "$B/calib" "$B/dyn" > "$B/dyn.log" 2>&1
log "dyn done"
[ -f "$B/mlx/config.json" ] || $P -m mlx_vlm.convert --hf-path "$src" --mlx-path "$B/mlx" --dtype bfloat16 > "$B/mlx.log" 2>&1
log "mlx done"
# The config lists one multi-token-prediction layer that has no trained weights; optimum-intel would export it
# with random weights, so OpenVINO gets a config copy with mtp_num_hidden_layers 0 (weights linked, unchanged).
if [ ! -d "$B/ovsrc" ]; then
    mkdir -p "$B/ovsrc"
    for f in "$src"/*; do ln -s "$f" "$B/ovsrc/"; done
    rm "$B/ovsrc/config.json"
    $P -c "import json,sys; c=json.load(open(sys.argv[1])); c['text_config']['mtp_num_hidden_layers']=0; json.dump(c,open(sys.argv[2],'w'),indent=2)" "$src/config.json" "$B/ovsrc/config.json"
fi
for bits in int4 int8; do
    [ -f "$B/ov/$bits/openvino_language_model.xml" ] || $OV -m optimum.commands.optimum_cli export openvino -m "$B/ovsrc" \
        --task image-text-to-text --trust-remote-code --weight-format $bits "$B/ov/$bits" > "$B/ov-$bits.log" 2>&1
done
log "openvino done"
