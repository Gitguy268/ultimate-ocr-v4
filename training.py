"""Ultimate-OCR-4 (handwriting) and Ultimate-OCR-4-Autocorrect, both continued from Ultimate-OCR-v3."""
import hashlib
import io
import json
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForImageTextToText, AutoProcessor

from mirage_ocr import PROMPTS, prepare_image, raw_prompt

STUDENT = ("Lucasgitguy-co/Ultimate-OCR-v3", "bd07af3cc9c566a257c1f74dc24fb1279e85693f")
V2 = ("Lucasgitguy-co/Ultimate-OCR-v2", "9b9540249a8fbf5fcb2adb25ef6286106f76ba8f")
TROCR = ("microsoft/trocr-large-handwritten", "e68501f437cd2587ae5d68ee457964cac824ddee")
GLM = ("zai-org/GLM-OCR", "2e85a62840ccac27daa451df36c736c4636b8628")
REWRITER = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
FUNSD = ("nielsr/funsd", "7e7eeeedd84ce86540eb83cbbf7c75a3fcc7c7a5")
IAM = ("Teklia/IAM-line", "fbdad97500ce54635c0d1ba306bf535cb40656cf")
GNHK = ("radhakrishnadeshpande/gnhk-pagelevel", "0189a76ad06a7df77f21b1fb6fb1fd12414b00f3")
IAM_PARAGRAPHS = ("vklinhhh/iam_paragraph", "ac6898616b8c19fa9249797e43a1a561f8caa85c")
SEED = 7231
FUNSD_PER_PAGE = 24  # v3's FUNSD training subset, replayed so printed forms do not regress
IAM_TEST, GNHK_TEST = 1000, 600  # seeded line subsets of the official test splits
BLOCK_TEST, PARAGRAPH_TEST = 200, 150
FUNSD_TOLERANCE = 0.003  # gate: FUNSD test_200 CER may rise at most 0.30 points over v3
OCR4, AUTOCORRECT = "Ultimate-OCR-4", "Ultimate-OCR-4-Autocorrect"
REWRITE_PROMPT = ("Fix spelling, grammar and punctuation in the handwritten note below, and rephrase clumsy or "
                  "broken sentences so they read naturally. Keep the meaning, sentence order, names, numbers, "
                  "dates and codes exactly; do not add or drop information. Keep list items and headings on "
                  "their own lines. Return only the corrected text.\n\nText:\n")
SPELLING_PROMPT = "Fix only the spelling mistakes in the text below. Change nothing else. Return only the text.\n\nText:\n"


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    pending.replace(path)


def png(image):
    # Crops are kept encoded: ~13k full-resolution handwriting crops would not fit in RAM as pixels.
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def as_image(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def parquet_rows(dataset, split, columns=None):
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(dataset[0], repo_type="dataset", revision=dataset[1],
                                    allow_patterns=[f"data/{split}*.parquet"]))
    files = sorted(folder.glob(f"data/{split}*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {split} parquet in {dataset[0]}")
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=1, columns=columns):
            yield batch.to_pylist()[0]


# ---------- FUNSD (v3's loader, crops now PNG bytes) ----------
def fields(row):
    # The source encodes entities as B/I pairs 1/2, 3/4, 5/6. O tokens stand alone.
    groups = []
    previous = None
    for word, box, tag in zip(row["words"], row["bboxes"], row["ner_tags"], strict=True):
        if tag not in (2, 4, 6) or previous not in (tag - 1, tag):
            groups.append([])
        groups[-1].append((word, box))
        previous = tag
    page = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    for pos, group in enumerate(groups):
        words, boxes = zip(*group)
        label = " ".join(" ".join(words).split())
        left, top, right, bottom = zip(*boxes)
        x0 = max(0, int(min(left) * page.width / 1000) - 2)
        y0 = max(0, int(min(top) * page.height / 1000) - 2)
        x1 = min(page.width, round(max(right) * page.width / 1000) + 2)
        y1 = min(page.height, round(max(bottom) * page.height / 1000) + 2)
        if 2 <= len(label) <= 120 and x1 > x0 and y1 > y0:
            yield pos, label, page.crop((x0, y0, x1, y1))


def examples(split, per_page):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    source = hf_hub_download(FUNSD[0], f"data/{split}-00000-of-00001.parquet", repo_type="dataset", revision=FUNSD[1])
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        page_id = f"{split}/{row['id']}"
        candidates = list(fields(row))
        random.Random(f"{SEED}/{page_id}").shuffle(candidates)
        for pos, label, image in candidates[:per_page]:
            rows.append((f"{page_id}/{pos}", label, png(image)))
    if not rows:
        raise ValueError(f"No usable crops in {split}")
    return rows


# ---------- IAM lines ----------
def detokenize(text):
    """IAM transcripts split punctuation and clitics off with spaces; handwriting does not."""
    out, counts, attach_next = [], Counter(), False
    tokens = text.split()
    for index, token in enumerate(tokens):
        if token in ('"', "'"):
            # shortcut: a quote opened on an earlier line counts as opening; rare, and equal for every model.
            opening = counts[token] % 2 == 0 and index < len(tokens) - 1
            counts[token] += 1
            if opening:
                out.append(token)
                attach_next = True
            elif out:
                out[-1] += token
            else:
                out.append(token)
            continue
        if attach_next:
            out[-1] += token
            attach_next = False
        else:
            out.append(token)
    text = " ".join(out)
    text = re.sub(r" ([,.;:!?)\]}]|\.\.\.)", r"\1", text)
    text = re.sub(r"([(\[{]) ", r"\1", text)
    return re.sub(r" '(s|t|d|m|ll|re|ve|em)\b", r"'\1", text)


def iam_lines(split):
    rows = []
    for index, row in enumerate(parquet_rows(IAM, split)):
        if "#" in row["text"]:  # IAM marks crossed-out words with '#'
            continue
        rows.append((f"iam/{split}/{index}", detokenize(row["text"]), row["image"]["bytes"]))
    return rows


# ---------- GNHK ----------
SPECIAL = ("%NA%", "%SC%", "%math%")


def gnhk_page_lines(annotations):
    """Clean handwritten lines of one page as (line_idx, text, (x0, y0, x1, y1)), top to bottom."""
    lines = {}
    for word in json.loads(annotations):
        lines.setdefault(word["line_idx"], []).append(word)
    clean = []
    for index in sorted(lines):
        words = lines[index]
        if any(w["type"] != "H" or any(s in w["text"] for s in SPECIAL) for w in words):
            continue  # unreadable, crossed-out, maths or printed words: the label cannot match the pixels
        xs = [[w["polygon"][f"x{i}"] for i in range(4)] for w in words]
        ys = [[w["polygon"][f"y{i}"] for i in range(4)] for w in words]
        order = sorted(range(len(words)), key=lambda i: min(xs[i]))
        text = " ".join(" ".join(words[i]["text"] for i in order).split())
        if text:
            box = (min(map(min, xs)), min(map(min, ys)), max(map(max, xs)), max(map(max, ys)))
            clean.append((index, text, box, [list(zip(x, y)) for x, y in zip(xs, ys)]))
    return clean


def usable(page, box):
    x0, y0, x1, y1 = box
    return min(x1, page.width) - max(0, x0) >= 8 and min(y1, page.height) - max(0, y0) >= 8


def crop(page, box, polygons, margin=8):
    """The box around `polygons`, with everything outside the (slightly grown) word polygons painted over
    in the paper's median colour: slanted lines' boxes otherwise take in parts of their neighbours."""
    x0, y0 = max(0, box[0] - margin), max(0, box[1] - margin)
    region = page.crop((x0, y0, min(page.width, box[2] + margin), min(page.height, box[3] + margin)))
    mask = Image.new("L", region.size, 0)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        draw.polygon([(x - x0, y - y0) for x, y in polygon], fill=255)
    mask = mask.filter(ImageFilter.MaxFilter(7))
    paper = Image.new("RGB", region.size, tuple(int(v) for v in ImageStat.Stat(region).median))
    return Image.composite(region, paper, mask)


def gnhk_blocks(lines, size=4):
    """Runs of consecutive clean lines, cut into blocks of 2..size lines (sentences span lines in notes)."""
    runs, blocks = [], []
    for line in lines:
        if runs and line[0] == runs[-1][-1][0] + 1:
            runs[-1].append(line)
        else:
            runs.append([line])
    for run in runs:
        for start in range(0, len(run), size):
            block = run[start:start + size]
            if len(block) >= 2:
                blocks.append(block)
    return blocks


def gnhk(split):
    """Line crops and multi-line block crops of every GNHK page in `split`."""
    lines, blocks = [], []
    for row in parquet_rows(GNHK, split, ["image", "filename", "annotations"]):
        # GNHK polygons are drawn on the EXIF-rotated photo.
        page = ImageOps.exif_transpose(Image.open(io.BytesIO(row["image"]["bytes"]))).convert("RGB")
        clean = [line for line in gnhk_page_lines(row["annotations"]) if usable(page, line[2])]
        base = f"gnhk/{split}/{row['filename']}"
        for index, text, box, polygons in clean:
            lines.append((f"{base}/{index}", text, png(crop(page, box, polygons))))
        for block in gnhk_blocks(clean):
            box = (min(b[2][0] for b in block), min(b[2][1] for b in block),
                   max(b[2][2] for b in block), max(b[2][3] for b in block))
            text = "\n".join(b[1] for b in block)
            if len(re.findall(r"[A-Za-z]", text)) < 20:
                continue  # too little prose to correct
            polygons = [polygon for b in block for polygon in b[3]]
            blocks.append((f"{base}/b{block[0][0]}-{block[-1][0]}", text, png(crop(page, box, polygons))))
    return lines, blocks


# ---------- IAM paragraphs ----------
def squash(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def iam_paragraphs():
    """(train, test): paragraphs containing an IAM-line test line are test, validation lines are dropped."""
    held = {}
    for split in ("validation", "test"):
        for row in parquet_rows(IAM, split, ["text"]):
            line = squash(row["text"])
            if len(line) >= 20:
                held[line] = split
    train, test = [], []
    for index, row in enumerate(parquet_rows(IAM_PARAGRAPHS, "train")):
        text = " ".join(row["label"].split())
        flat = squash(text)
        hits = {split for line, split in held.items() if line in flat}
        item = (f"iampar/{index}", text, row["image"]["bytes"])
        if hits == {"test"}:
            test.append(item)
        elif not hits:
            train.append(item)
    return train, test


def sample(rows, count, salt):
    rows = sorted(rows, key=lambda r: r[0])
    random.Random(f"{SEED}/{salt}").shuffle(rows)
    return sorted(rows[:count], key=lambda r: r[0])


# ---------- models ----------
def student_inputs(processor, image, target=None):
    prompt = raw_prompt(PROMPTS["text"])
    image = prepare_image(as_image(image))
    batch = processor(text=[prompt], images=[image], return_tensors="pt")
    if target is None:
        return batch
    # Append tokens directly so a BPE boundary cannot change the final prompt token.
    suffix = processor.tokenizer.encode(target, add_special_tokens=False)
    suffix.append(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    answer = torch.tensor([suffix])
    prefix = batch["input_ids"]
    batch["labels"] = torch.cat([torch.full_like(prefix, -100), answer], dim=1)
    batch["input_ids"] = torch.cat([prefix, answer], dim=1)
    batch["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(answer)], dim=1)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], torch.zeros_like(answer)], dim=1)
    return batch


@torch.inference_mode()
def recognize(model, processor, batch, max_new_tokens=160):
    batch = batch.to(model.device)
    generated = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                               repetition_penalty=1.0, use_cache=True)
    return processor.decode(generated[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load_model(repo, rev=None, device="cuda"):
    model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.bfloat16)
    return model.to(device).eval(), AutoProcessor.from_pretrained(repo, revision=rev)


def load_trocr():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    model = VisionEncoderDecoderModel.from_pretrained(TROCR[0], revision=TROCR[1], dtype=torch.bfloat16)
    return model.to("cuda").eval(), TrOCRProcessor.from_pretrained(TROCR[0], revision=TROCR[1])


def tokens_for(key):
    return 512 if "/b" in key or key.startswith("iampar/") else 160


def read_student(model, proc, key, image):
    return recognize(model, proc, student_inputs(proc, image), tokens_for(key))


@torch.inference_mode()
def read_trocr(model, proc, key, image):
    pixels = proc(images=as_image(image), return_tensors="pt").pixel_values.to("cuda", torch.bfloat16)
    return proc.batch_decode(model.generate(pixels, max_new_tokens=128), skip_special_tokens=True)[0].strip()


def read_glm(model, proc, key, image):
    message = [{"role": "user", "content": [{"type": "image", "image": as_image(image)},
                                            {"type": "text", "text": "Text Recognition:"}]}]
    batch = proc.apply_chat_template(message, tokenize=True, add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt")
    batch.pop("token_type_ids", None)
    return recognize(model, proc, batch, tokens_for(key))


def safe(read):
    def wrapped(model, proc, key, image):
        try:
            return read(model, proc, key, image)
        except Exception as error:  # one odd crop must not sink a baseline's whole evaluation
            print(f"{read.__name__} failed on {key}: {error!r}", flush=True)
            return ""
    return wrapped


MODELS = {
    "ultimate-ocr-v2": (lambda: load_model(*V2), read_student),
    "ultimate-ocr-v3": (lambda: load_model(*STUDENT), read_student),
    "trocr-large-handwritten": (load_trocr, safe(read_trocr)),
    "glm-ocr": (lambda: load_model(*GLM), safe(read_glm)),
}


def add_adapter(model):
    from peft import LoraConfig, get_peft_model

    projections = ["q_proj", "v_proj", "o_proj", "down_proj"]
    targets = [name for name, _ in model.named_modules()
               if ".language_model.layers." in name and name.split(".")[-1] in projections]
    if not targets:
        raise RuntimeError("Could not locate Xiaomi language-model projections")
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets, lora_dropout=0.0))


def train_step(model, processor, group):
    for key, target, image in group:
        inputs = student_inputs(processor, image, target).to(model.device)
        loss = model(**inputs, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss for {key}")
        (loss / len(group)).backward()


def fit(model, processor, order, root, commit, name):
    """One pass of rank-16 LoRA over `order` (already shuffled), resumable from progress-<name>.pt."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    model = add_adapter(model).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    start = 0
    checkpoint = root / f"progress-{name}.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["next"]
    for first in range(start, len(order), 8):
        group = order[first:first + 8]
        optimizer.zero_grad(set_to_none=True)
        train_step(model, processor, group)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        done = first + len(group)
        if done % 512 == 0 or done == len(order):
            pending = root / f"progress-{name}.tmp"
            torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                        "next": done}, pending)
            pending.replace(checkpoint)
            commit()
            print(f"{name}: trained on {done}/{len(order)} examples", flush=True)
    return model.eval().merge_and_unload()


def predict(name, rows, root, commit, load, read):
    """Read `rows` with one model, caching per model so reruns and the smoke test share work."""
    path = root / f"predictions-{name}.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    missing = [row for row in rows if row[0] not in cached]
    if missing:
        model, proc = load()
        for count, (key, _, image) in enumerate(missing, 1):
            cached[key] = read(model, proc, key, image)
            if count % 200 == 0:
                write_json(path, cached)
                commit()
        write_json(path, cached)
        commit()
        del model
        torch.cuda.empty_cache()
    return {key: cached[key] for key, _, _ in rows}


def metrics(rows, predictions):
    edits = chars = exact = 0
    for key, reference, _ in rows:
        reference = " ".join(reference.split())
        prediction = " ".join(predictions[key].split())
        edits += Levenshtein.distance(reference, prediction)
        chars += len(reference)
        exact += reference == prediction
    return {"fields": len(rows), "characters": chars, "edits": edits,
            "cer": edits / chars, "exact_match": exact / len(rows)}


def score(root, commit, sets, models):
    """{set: {model: metrics}} plus the raw predictions, for every (rows, model names) pair in `sets`."""
    scores, predictions = {}, {}
    for label, (rows, names) in sets.items():
        scores[label] = {}
        for name in names:
            load, read = models[name]
            got = predict(name, rows, root, commit, load, read)
            predictions.setdefault(name, {}).update(got)
            scores[label][name] = metrics(rows, got)
    return scores, predictions


def punctuation_only(a, b):
    return re.sub(r"[\W_]", "", a) == re.sub(r"[\W_]", "", b)


def ocr_training_order(teacher):
    """IAM + GNHK lines, FUNSD replay; FUNSD fields the teacher misread beyond punctuation are seen twice."""
    funsd = examples("train", FUNSD_PER_PAGE)
    revisit = [row for row in funsd
               if not teacher[row[0]]["agrees"]
               and not punctuation_only(teacher[row[0]]["teacher"] or "", row[1])]
    order = iam_lines("train") + gnhk("train")[0] + funsd + revisit
    random.Random(SEED).shuffle(order)
    counts = Counter({"train": "funsd"}.get(key.split("/")[0], key.split("/")[0]) for key, _, _ in order)
    return order, {"total": len(order), "revisited_funsd": len(revisit), **counts}


# ---------- stages ----------
def smoke(root, commit):
    """Cheap gate before the full run: data counts, zero-shot on 100+100 lines, one LoRA step."""
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    lines, blocks = gnhk("test")
    iam = iam_lines("test")
    paragraphs = iam_paragraphs()
    timings = {"load_test_data_s": round(time.time() - started)}
    handwriting = ["ultimate-ocr-v3", "trocr-large-handwritten", "glm-ocr"]
    sets = {"iam_100": (sample(iam, 100, "iam"), handwriting),
            "gnhk_100": (sample(lines, 100, "gnhk"), handwriting)}
    started = time.time()
    scores, predictions = score(root, commit, sets, MODELS)
    timings["zero_shot_s"] = round(time.time() - started)
    longest = sorted(iam_lines("train")[:200], key=lambda r: len(r[2]))[-8:]
    model, proc = load_model(*STUDENT)
    model = add_adapter(model).train()
    for step in ("first", "second"):  # the first step includes CUDA warm-up
        started = time.time()
        train_step(model, proc, longest)
        torch.cuda.synchronize()
        timings[f"lora_{step}_step_8_largest_iam_s"] = round(time.time() - started, 1)
    v3 = predictions["ultimate-ocr-v3"]
    report = {"counts": {"iam_test": len(iam), "gnhk_test_lines": len(lines), "gnhk_test_blocks": len(blocks),
                         "iam_paragraphs_train": len(paragraphs[0]), "iam_paragraphs_test": len(paragraphs[1])},
              "scores": scores, "timings": timings,
              "gnhk_lines": [r[1] for r in sample(lines, 20, "look")],
              "worst_v3_gnhk": sorted(([k, ref, v3[k]] for k, ref, _ in sets["gnhk_100"][0]),
                                      key=lambda x: -Levenshtein.distance(x[1], x[2]))[:10]}
    write_json(root / "smoke.json", report)
    commit()
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def checksums(folder):
    files = {}
    for file in sorted(folder.iterdir()):
        if file.is_file():
            with file.open("rb") as stream:
                files[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def finish(output, report, predictions, rows, root, commit):
    for name in ("mirage_ocr.py", "LICENSE", "NOTICE"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    write_json(output / "evaluation.json", report)
    write_json(output / "predictions.json",
               [{"id": k, "reference": ref, **{n: p[k] for n, p in predictions.items() if k in p}}
                for k, ref, _ in rows])
    files = checksums(output)
    write_json(root / f"files-{output.name}.json", files)
    commit()
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return files


def train(root, commit):
    torch.manual_seed(SEED)
    root.mkdir(parents=True, exist_ok=True)
    output = root / OCR4
    receipt = root / f"files-{OCR4}.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    teacher = json.loads(Path(__file__).with_name("v3-teacher.json").read_text())
    order, counts = ocr_training_order(teacher)
    if not output.joinpath("model.safetensors").exists():
        model, proc = load_model(*STUDENT)
        merged = fit(model, proc, order, root, commit, "ocr4")
        output.mkdir(exist_ok=True)
        merged.save_pretrained(output)
        proc.save_pretrained(output)
        del model, merged
        torch.cuda.empty_cache()
        commit()
    del order
    lines, _ = gnhk("test")
    sets = {"iam_test": sample(iam_lines("test"), IAM_TEST, "iam"),
            "gnhk_test": sample(lines, GNHK_TEST, "gnhk"),
            "funsd_test_200": examples("test", 4)}
    # The candidate is scored after reloading the exported folder, as users will load it.
    models = {**MODELS, "ultimate-ocr-4": (lambda: load_model(str(output)), read_student)}
    handwriting = ["ultimate-ocr-v3", "trocr-large-handwritten", "glm-ocr", "ultimate-ocr-4"]
    printed = ["ultimate-ocr-v2", "ultimate-ocr-v3", "glm-ocr", "ultimate-ocr-4"]
    scores, predictions = score(root, commit, {"iam_test": (sets["iam_test"], handwriting),
                                               "gnhk_test": (sets["gnhk_test"], handwriting),
                                               "funsd_test_200": (sets["funsd_test_200"], printed)}, models)
    cer = {s: {m: v["cer"] for m, v in scores[s].items()} for s in scores}
    gate = {"iam": cer["iam_test"]["ultimate-ocr-4"] < cer["iam_test"]["ultimate-ocr-v3"],
            "gnhk": cer["gnhk_test"]["ultimate-ocr-4"] < cer["gnhk_test"]["ultimate-ocr-v3"],
            "funsd": cer["funsd_test_200"]["ultimate-ocr-4"]
            <= cer["funsd_test_200"]["ultimate-ocr-v3"] + FUNSD_TOLERANCE}
    report = {"student": list(STUDENT), "datasets": {"funsd": list(FUNSD), "iam": list(IAM), "gnhk": list(GNHK)},
              "baselines": {"trocr": list(TROCR), "glm_ocr": list(GLM)}, "seed": SEED, "training": counts,
              "scores": scores, "gate": "CER below v3 on iam_test and gnhk_test; funsd_test_200 CER at most "
                                         "0.30 points above v3", "gate_parts": gate, "gate_passed": all(gate.values())}
    rows = [r for s in sets.values() for r in s]
    return finish(output, report, predictions, rows, root, commit)


# ---------- Autocorrect ----------
def autocorrect_units():
    _, train_blocks = gnhk("train")
    _, test_blocks = gnhk("test")
    par_train, par_test = iam_paragraphs()
    return {"train_blocks": train_blocks, "train_paragraphs": par_train,
            "test_blocks": sample(test_blocks, BLOCK_TEST, "blocks"),
            "test_paragraphs": sample(par_test, PARAGRAPH_TEST, "paragraphs")}


def keeps_facts(source, rewrite):
    """A rewrite must keep every number, keep its length, and keep capitalised words found mid-line."""
    if sorted(re.findall(r"\d+", source)) != sorted(re.findall(r"\d+", rewrite)):
        return False
    if not 0.6 <= len(rewrite) / max(1, len(source)) <= 1.5:
        return False
    # Words after a space (not a line start) and not after a sentence end are likely names.
    names = re.findall(r"(?<![.!?:] )(?<=[ \t])([A-Z][a-z]+)", source)
    lower = rewrite.lower()
    return all(name.lower() in lower for name in names)


@torch.inference_mode()
def rewrite_all(texts, path, commit):
    """Qwen3.5 rewrites of `texts` (key -> text), cached in `path` as key -> {rewrite, mode}."""
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [k for k in texts if k not in done]
    if not todo:
        return done
    model = AutoModelForImageTextToText.from_pretrained(REWRITER[0], revision=REWRITER[1], dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    tokenizer = AutoProcessor.from_pretrained(REWRITER[0], revision=REWRITER[1]).tokenizer
    tokenizer.padding_side = "left"

    def generate(prompts):
        chats = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False) for p in prompts]
        batch = tokenizer(chats, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**batch, do_sample=False, max_new_tokens=768, repetition_penalty=1.0)
        return [tokenizer.decode(o[batch["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

    for first in range(0, len(todo), 16):
        keys = todo[first:first + 16]
        for key, text in zip(keys, generate([REWRITE_PROMPT + texts[k] for k in keys])):
            if text and keeps_facts(texts[key], text):
                done[key] = {"rewrite": text, "mode": "full"}
        retry = [k for k in keys if k not in done]
        if retry:
            for key, text in zip(retry, generate([SPELLING_PROMPT + texts[k] for k in retry])):
                ok = bool(text) and keeps_facts(texts[key], text)
                done[key] = {"rewrite": text if ok else texts[key], "mode": "spelling" if ok else "unchanged"}
        write_json(path, done)
        commit()
        print(f"Rewrote {len(done)}/{len(texts)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return done


def rewrite_smoke(root, commit):
    root.mkdir(parents=True, exist_ok=True)
    units = autocorrect_units()
    picks = units["train_blocks"][:10] + units["train_paragraphs"][:5]
    started = time.time()
    done = rewrite_all({k: t for k, t, _ in picks}, root / "rewrites-smoke.json", commit)
    report = {"seconds": round(time.time() - started), "counts": {k: len(v) for k, v in units.items()},
              "samples": [{"gold": t, **done[k]} for k, t, _ in picks]}
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def rewrite_gold(root, commit):
    units = autocorrect_units()
    texts = {k: t for group in units.values() for k, t, _ in group}
    done = rewrite_all(texts, root / "rewrites.json", commit)
    return dict(Counter(v["mode"] for v in done.values()))


def train_autocorrect(root, commit):
    """Train from Ultimate-OCR-4 on rewritten blocks/paragraphs plus untouched FUNSD fields, then predict tests."""
    torch.manual_seed(SEED)
    output = root / AUTOCORRECT
    rewrites = json.loads((root / "rewrites.json").read_text())
    units = autocorrect_units()
    if not output.joinpath("model.safetensors").exists():
        # GNHK blocks are seen twice: they carry the real spelling mistakes.
        corrected = [(k, rewrites[k]["rewrite"], img)
                     for k, _, img in units["train_blocks"] * 2 + units["train_paragraphs"]]
        funsd = examples("train", FUNSD_PER_PAGE)
        # About a quarter of the mix: form fields, dates and codes that must come back unchanged.
        keep = random.Random(SEED).sample(funsd, min(len(funsd), len(corrected) // 3))
        order = corrected + keep
        random.Random(SEED).shuffle(order)
        model, proc = load_model(str(root / OCR4))
        merged = fit(model, proc, order, root, commit, "autocorrect")
        output.mkdir(exist_ok=True)
        merged.save_pretrained(output)
        proc.save_pretrained(output)
        del model, merged
        torch.cuda.empty_cache()
        commit()
    tests = units["test_blocks"] + units["test_paragraphs"]
    for name, folder in (("ultimate-ocr-4", OCR4), ("ultimate-ocr-4-autocorrect", AUTOCORRECT)):
        predict(name, tests, root, commit, lambda f=folder: load_model(str(root / f)), read_student)
    predict("ultimate-ocr-4-autocorrect", examples("test", 4), root, commit,
            lambda: load_model(str(output)), read_student)
    return len(tests)


def fixed_words(gold, reference, output):
    """Words the rewriter removed from the gold text, and how many of them are also gone from `output`."""
    def words(s):
        return set(re.findall(r"[a-z0-9']+", s.lower()))
    changed = words(gold) - words(reference)
    return len(changed), len(changed - words(output))


def score_autocorrect(root, commit):
    from sacrebleu.metrics import CHRF

    units = autocorrect_units()
    tests = units["test_blocks"] + units["test_paragraphs"]
    gold = {k: t for k, t, _ in tests}
    rewrites = json.loads((root / "rewrites.json").read_text())
    reference = {k: rewrites[k]["rewrite"] for k in gold}
    raw = json.loads((root / "predictions-ultimate-ocr-4.json").read_text())
    ours = json.loads((root / "predictions-ultimate-ocr-4-autocorrect.json").read_text())
    cascade = rewrite_all({k: raw[k] for k in gold}, root / "rewrites-cascade.json", commit)
    cascade_name = "cascade: ultimate-ocr-4 then Qwen3.5-9B"
    systems = {"ultimate-ocr-4 (no correction)": {k: raw[k] for k in gold},
               cascade_name: {k: cascade[k]["rewrite"] for k in gold},
               "ultimate-ocr-4-autocorrect": {k: ours[k] for k in gold}}
    chrf = CHRF()
    scores = {}
    for subset, keys in (("all", list(gold)), ("gnhk_blocks", [k for k, _, _ in units["test_blocks"]]),
                         ("iam_paragraphs", [k for k, _, _ in units["test_paragraphs"]])):
        scores[subset] = {}
        for name, out in systems.items():
            hyp = [" ".join(out[k].split()) for k in keys]
            digits = sum(sorted(re.findall(r"\d+", gold[k])) != sorted(re.findall(r"\d+", out[k])) for k in keys)
            changed = [fixed_words(gold[k], reference[k], out[k]) for k in keys]
            scores[subset][name] = {
                "units": len(keys),
                "chrf_vs_corrected_reference": chrf.corpus_score(hyp, [[" ".join(reference[k].split()) for k in keys]]).score,
                "chrf_vs_gold_transcript": chrf.corpus_score(hyp, [[" ".join(gold[k].split()) for k in keys]]).score,
                "number_mismatch_rate": digits / len(keys),
                "rewriter_fixed_words_also_fixed": sum(b for _, b in changed) / max(1, sum(a for a, _ in changed))}
    funsd = examples("test", 4)
    leave_alone = metrics(funsd, {k: ours[k] for k, _, _ in funsd})
    a, c = scores["all"]["ultimate-ocr-4-autocorrect"], scores["all"][cascade_name]
    gate = {"chrf": a["chrf_vs_corrected_reference"] >= c["chrf_vs_corrected_reference"],
            "numbers": a["number_mismatch_rate"] <= c["number_mismatch_rate"]}
    report = {"base": OCR4, "rewriter": list(REWRITER), "prompt": REWRITE_PROMPT, "seed": SEED,
              "datasets": {"gnhk": list(GNHK), "iam_paragraphs": list(IAM_PARAGRAPHS), "funsd": list(FUNSD)},
              "reference_modes": dict(Counter(rewrites[k]["mode"] for k in gold)),
              "scores": scores, "funsd_test_200_leave_alone": leave_alone,
              "gate": "chrF against the corrected references >= the cascade's, and number mismatch rate <= the cascade's",
              "gate_parts": gate, "gate_passed": all(gate.values())}
    output = root / AUTOCORRECT
    write_json(output / "references.json", reference)
    rows = [(k, t, None) for k, t in gold.items()]
    return finish(output, report, systems, rows, root, commit)


def selftest():
    assert detokenize('assuredness " Bella Bella Marie " ( Parlophone ) , a lively song .') == \
        'assuredness "Bella Bella Marie" (Parlophone), a lively song.'
    assert detokenize("I don't think he will , but it 's a good start ...") == \
        "I don't think he will, but it's a good start..."
    assert punctuation_only("DATE:", "DATE") and not punctuation_only("12/", "127")
    lines = [(i, c, (0, 0, 1, 1), []) for i, c in zip((1, 2, 4, 5, 6, 7, 8, 9, 11), "abcdefghi")]
    assert [[l[1] for l in b] for b in gnhk_blocks(lines)] == [["a", "b"], ["c", "d", "e", "f"], ["g", "h"]]
    assert keeps_facts("met Anna on 12 May", "I met Anna on 12 May.")
    assert not keeps_facts("met Anna on 12 May", "I met her on 12 May.")
    assert not keeps_facts("pay 30 dollars", "pay 13 dollars")
    assert keeps_facts("Apply th free courses\nHave a writing time", "Apply for free courses.\nSet a writing time.")
    print("selftest ok")


if __name__ == "__main__":
    selftest()
