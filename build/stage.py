"""Stage the upload folders for one model: <NAME>, -GGUF, -MLX and -OpenVINO under build/stage/.

usage: python stage.py NAME MODEL_DIR

Big files are hard-linked when the filesystem allows it, otherwise copied. IAM rows are left out of
predictions.json and references.json: the IAM terms allow non-commercial research use and no redistribution.
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
name, model = sys.argv[1], Path(sys.argv[2])
build = HERE / name
stage = HERE / "stage"
COMMON = ("LICENSE", "NOTICE", "mirage_ocr.py")
MODEL_FILES = ("config.json", "generation_config.json", "chat_template.jinja", "model.safetensors", "processor_config.json",
               "tokenizer.json", "tokenizer_config.json", "evaluation.json")


def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:  # exFAT has no hard links
        shutil.copyfile(src, dst)


def without_iam(rows):
    return [row for row in rows if not str(row.get("id", "")).startswith(("iam/", "iampar/"))]


def filtered(src, dst):
    data = json.loads(src.read_text())
    if isinstance(data, list):
        data = without_iam(data)
    else:
        data = {k: v for k, v in data.items() if not k.startswith(("iam/", "iampar/"))}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2))


repos = {name: stage / name, f"{name}-GGUF": stage / f"{name}-GGUF", f"{name}-MLX": stage / f"{name}-MLX",
         f"{name}-OpenVINO": stage / f"{name}-OpenVINO"}
for folder in repos.values():
    shutil.rmtree(folder, ignore_errors=True)
    for f in COMMON:
        put(HERE.parent / f, folder / f)  # the current NOTICE, not the copy baked into the run
main = repos[name]
for f in MODEL_FILES:
    put(model / f, main / f)
for f in ("predictions.json", "references.json"):
    if (model / f).exists():
        filtered(model / f, main / f)
gguf = repos[f"{name}-GGUF"]
for f in ("model.gguf", "mmproj.gguf"):
    put(build / "gguf" / f, gguf / f)
results = json.loads((build / "dyn/results.json").read_text())
for quant, row in results.items():
    if row["keep"]:
        put(Path(row["dyn"]["file"]), gguf / Path(row["dyn"]["file"]).name)
put(build / "dyn/imatrix.gguf", gguf / "imatrix.gguf")
mlx = repos[f"{name}-MLX"]
for src in sorted((build / "mlx").iterdir()):
    if src.is_file() and src.name not in ("README.md", "predictions.json", "references.json"):
        put(src, mlx / src.name)
ov = repos[f"{name}-OpenVINO"]
for bits in ("int4", "int8"):
    for src in sorted((build / "ov" / bits).iterdir()):
        put(src, ov / bits / src.name)
(ov / "meta.yaml").write_text(
    "# Root metadata. The Hugging Face Hub counts downloads through a root config.json,\n"
    "# config.yaml, hyperparams.yaml, params.json or meta.yaml; this repo had none.\n"
    f"name: {name}-OpenVINO\nlibrary: openvino\nlicense: apache-2.0\nfolders: [int4, int8]\n")
for repo, folder in repos.items():
    files = [p for p in folder.rglob("*") if p.is_file()]
    print(repo, len(files), "files", round(sum(p.stat().st_size for p in files) / 2**20), "MiB")
