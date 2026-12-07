import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SOURCES = ("training.py", "mirage_ocr.py", "LICENSE", "NOTICE", "v3-teacher.json")
app = modal.App("ultimate-ocr-v4")
volume = modal.Volume.from_name("ultimate-ocr-v4", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("libgomp1")
         .pip_install("torch==2.14.0", "torchvision==0.29.0", "transformers==5.25.0", "peft==0.21.3",
                      "accelerate", "einops", "pillow", "pyarrow", "rapidfuzz", "sacrebleu==2.6.0")
         .env({"HF_HOME": "/storage/hf", "TOKENIZERS_PARALLELISM": "false"}))
for name in SOURCES:
    image = image.add_local_file(HERE / name, f"/root/{name}")
a10g = dict(image=image, gpu="A10G", memory=32768, max_containers=1, volumes={"/storage": volume})
l40s = dict(image=image, gpu="L40S", memory=49152, max_containers=1, volumes={"/storage": volume})


def stage(name, run_key):
    import training
    volume.reload()
    return getattr(training, name)(Path("/storage/runs") / run_key, volume.commit)


@app.function(timeout=3600, **a10g)
def run_smoke(run_key: str):
    return stage("smoke", run_key)


@app.function(timeout=3600, **l40s)
def run_rewrite_smoke(run_key: str):
    return stage("rewrite_smoke", run_key)


@app.function(timeout=10 * 3600, **a10g)
def run_training(run_key: str):
    return stage("train", run_key)


@app.function(timeout=4 * 3600, **l40s)
def run_rewrite(run_key: str):
    return stage("rewrite_gold", run_key)


@app.function(timeout=8 * 3600, **a10g)
def run_autocorrect(run_key: str):
    return stage("train_autocorrect", run_key)


@app.function(timeout=2 * 3600, **l40s)
def run_score_autocorrect(run_key: str):
    return stage("score_autocorrect", run_key)


def download(run_key, folder, checksums, output_dir):
    destination = Path(output_dir) / "runs" / run_key / folder
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in checksums.items():
        path = destination / name
        if path.exists():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                    continue
        pending = path.with_suffix(path.suffix + ".partial")
        actual = hashlib.sha256()
        with pending.open("wb") as stream:
            for chunk in volume.read_file(f"/runs/{run_key}/{folder}/{name}"):
                stream.write(chunk)
                actual.update(chunk)
        if actual.hexdigest() != expected:
            raise OSError(f"Checksum mismatch for {name}")
        pending.replace(path)
    print(destination.resolve())
    report = json.loads((destination / "evaluation.json").read_text())
    print(json.dumps({k: report[k] for k in ("scores", "gate_parts", "gate_passed")}, indent=2))


@app.local_entrypoint()
def main(output_dir: str = ".", smoke: bool = False, autocorrect: bool = False, run_key: str = ""):
    # --run-key reuses an earlier run's volume folder, e.g. Autocorrect after a later edit to these files.
    if not run_key:
        digest = hashlib.sha256()
        for name in (*SOURCES, "modal_train.py"):
            digest.update((HERE / name).read_bytes())
        run_key = digest.hexdigest()[:20]
    print(f"run {run_key}")
    if smoke:
        rewrites = run_rewrite_smoke.spawn(run_key)
        print(json.dumps(run_smoke.remote(run_key), indent=2, ensure_ascii=False))
        print(json.dumps(rewrites.get(), indent=2, ensure_ascii=False))
        return
    if not autocorrect:
        download(run_key, "Ultimate-OCR-4", run_training.remote(run_key), output_dir)
        return
    print(json.dumps(run_rewrite.remote(run_key)))
    print(run_autocorrect.remote(run_key), "test units read")
    download(run_key, "Ultimate-OCR-4-Autocorrect", run_score_autocorrect.remote(run_key), output_dir)
