#!/usr/bin/env python3
"""Xiaomi-OCR-0 + Mirage: OCR with text boxes, on transformers, MLX or llama.cpp.

Mirage (Cactus-Compute/mirage, run by the cactus-compute engine) finds text lines and their boxes.
Xiaomi-OCR-0 reads the image. Each output line gets the Mirage box it best matches.

  python mirage_ocr.py IMAGE [--task doc|text|kie|ask] [--question Q] [--schema JSON]
         [--backend mlx|transformers|llama] [--model PATH_OR_REPO] [--mmproj PATH]
         [--zoom] [--no-mirage] [--json]

--zoom   crop + upscale the region Mirage found text in before reading (photos with small text only;
         never for --task doc/kie). Off by default; see the model card for when it helped.
Mirage reads Latin script only, so it is never used to decide that an image has no text.
cactus-compute sends anonymous usage counts unless CACTUS_TELEMETRY=0; this script sets it to 0.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys

os.environ.setdefault("CACTUS_TELEMETRY", "0")

from PIL import Image, ImageOps  # noqa: E402

PROMPTS = {
    "doc": ("Extract all information from the main body of the document image and represent it in markdown "
            "format, ignoring headers and footers. Tables should be expressed in OTSL format, formulas in the "
            "document should be represented using LATEX format, and the parsing should be organized according "
            "to the reading order."),
    "text": "Extract the text in the image.",
    "kie": "Extract key information in the image",
}
MIRAGE_REPO, MIRAGE_REV = "Cactus-Compute/mirage", "3d03cee88c0acbe4e71b94b567ab14e6e55f40c9"


# ---------- image preparation (Xiaomi-OCR-0's own: 2048 long edge, 32 px grid) ----------
def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    if max(w, h) > 2048:
        s = 2048 / max(w, h)
        w, h = max(1, round(w * s)), max(1, round(h * s))
        image = image.resize((w, h), Image.Resampling.BICUBIC)
    f, lo, hi = 32, 65536, 16777216
    rh, rw = round(h / f) * f, round(w / f) * f
    if rh * rw > hi:
        b = math.sqrt(h * w / hi)
        rh, rw = max(f, math.floor(h / b / f) * f), max(f, math.floor(w / b / f) * f)
    elif rh * rw < lo:
        b = math.sqrt(lo / (h * w))
        rh, rw = math.ceil(h * b / f) * f, math.ceil(w * b / f) * f
    rh, rw = max(rh, f), max(rw, f)
    return image if image.size == (rw, rh) else image.resize((rw, rh), Image.Resampling.BICUBIC)


def raw_prompt(prompt):
    return ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + prompt
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


# ---------- Mirage ----------
def mirage_lines(image_path):
    import cactus
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download(MIRAGE_REPO, "mirage.cact", revision=MIRAGE_REV)
    r = cactus.Mirage(weights=weights).describe(image_path)
    return [{"text": t.get("string", ""), "box": t["bbox"], "score": t.get("score", 0.0)} for t in r.get("text", [])]


def zoom_crop(image, lines, task):
    """Same rule as the evaluated sidecar (eval/mirage_sidecar.py)."""
    if task in ("doc", "kie"):
        return None
    boxes = [t["box"] for t in lines if t["score"] >= 0.3]
    if not boxes:
        return None
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if (x1 - x0) * (y1 - y0) / 1e6 >= 0.4 or max(image.size) >= 2048:
        return None
    w, h = image.size
    mx, my = 0.05 * (x1 - x0) + 10, 0.05 * (y1 - y0) + 10
    crop = image.crop((round(max(0, (x0 - mx) / 1000 * w)), round(max(0, (y0 - my) / 1000 * h)),
                       round(min(w, (x1 + mx) / 1000 * w)), round(min(h, (y1 + my) / 1000 * h))))
    s = min(3.0, 2048 / max(crop.size))
    if s > 1:
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.Resampling.BICUBIC)
    return prepare_image(crop)


def attach_boxes(text, lines):
    """Give every output line the Mirage box whose text matches it best (rapidfuzz ratio >= 70)."""
    from rapidfuzz import fuzz
    out = []
    for ln in [l for l in text.splitlines() if l.strip()]:
        best, score = None, 0.0
        for m in lines:
            s = fuzz.partial_ratio(m["text"].lower(), ln.lower()) if len(m["text"]) >= 3 else 0
            if s > score:
                best, score = m, s
        out.append({"text": ln, "box": best["box"] if best and score >= 70 else None,
                    "match": round(score, 1) if best and score >= 70 else None})
    return out


# ---------- backends ----------
def run_transformers(model, image, prompt, max_tokens):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if dev == "cpu" else torch.bfloat16
    proc = AutoProcessor.from_pretrained(model)
    m = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).to(dev).eval()
    inputs = proc(text=[raw_prompt(prompt)], images=[image], return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = m.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, repetition_penalty=1.0)
    return proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def run_mlx(model, image_path, prompt, max_tokens):
    from mlx_vlm import generate, load
    m, proc = load(model)
    return generate(m, proc, raw_prompt(prompt), image=[image_path], max_tokens=max_tokens,
                    temperature=0.0, verbose=False).text


def run_llama(url, image_path, prompt, max_tokens):
    import urllib.request
    b64 = base64.b64encode(open(image_path, "rb").read()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": prompt}]}], "temperature": 0, "top_k": 1, "repeat_penalty": 1.0,
        "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--task", choices=["doc", "text", "kie", "ask"], default="doc")
    ap.add_argument("--question", help="for --task ask")
    ap.add_argument("--schema", help="JSON schema (text or .json file) for --task kie")
    ap.add_argument("--backend", choices=["mlx", "transformers", "llama"], default="mlx")
    ap.add_argument("--model", help="model folder or HF repo (mlx/transformers)")
    ap.add_argument("--llama-url", default="http://127.0.0.1:8080", help="running llama-server (--backend llama)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--zoom", action="store_true")
    ap.add_argument("--no-mirage", action="store_true")
    ap.add_argument("--json", action="store_true", help="print JSON with boxes instead of plain text")
    a = ap.parse_args()

    if a.task == "ask":
        if not a.question:
            sys.exit("--task ask needs --question")
        prompt = a.question
    elif a.task == "kie":
        prompt = PROMPTS["kie"]
        if a.schema:  # JSON text or a path to a .json file; re-serialized exactly as in the evaluation
            src = open(a.schema, encoding="utf-8").read() if os.path.isfile(a.schema) else a.schema
            prompt += ("\n\nPlease output the key information in JSON format according to the following schema:\n"
                       + json.dumps(json.loads(src), indent=4))
    else:
        prompt = PROMPTS[a.task]

    import tempfile
    image = prepare_image(Image.open(a.image))
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    image.save(tmp.name)
    lines = [] if a.no_mirage else mirage_lines(tmp.name)
    used = image
    if a.zoom and lines:
        crop = zoom_crop(image, lines, a.task)
        if crop is not None:
            used = crop
            used.save(tmp.name)
    if a.backend == "mlx":
        text = run_mlx(a.model or "Lucasgitguy-co/Xiaomi-OCR-0-Mirage-MLX", tmp.name, prompt, a.max_tokens)
    elif a.backend == "transformers":
        text = run_transformers(a.model or "Lucasgitguy-co/Xiaomi-OCR-0-Mirage", used, prompt, a.max_tokens)
    else:
        text = run_llama(a.llama_url, tmp.name, prompt, a.max_tokens)
    os.unlink(tmp.name)
    if not a.json:
        print(text)
        return
    print(json.dumps({"text": text, "zoomed": used is not image,
                      "lines": attach_boxes(text, lines) if lines and used is image else None,
                      "mirage_lines": lines}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
