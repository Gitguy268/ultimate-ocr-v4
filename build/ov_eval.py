"""CER of OpenVINO int4/int8 builds against the BF16 predictions on the same rows (CPU, greedy).

usage: python ov_eval.py MODEL_BUILD_DIR BF16_MODEL_DIR [autocorrect]   (hf-ov venv; writes ov-eval.json)

Ultimate-OCR-4: CER on 200 IAM test lines and the 200 FUNSD fields.
Autocorrect: chrF against the corrected references on 100 GNHK test blocks, and CER on the 200 FUNSD fields.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import training as t  # noqa: E402

build, bf16 = Path(sys.argv[1]), Path(sys.argv[2])
autocorrect = sys.argv[3:] == ["autocorrect"]
if autocorrect:
    from sacrebleu.metrics import CHRF
    corrected = json.loads((bf16 / "references.json").read_text())
    _, blocks = t.gnhk("test")
    blocks = t.sample(t.sample(blocks, t.BLOCK_TEST, "blocks"), 100, "quant")
    sets = {"gnhk_blocks_100": [(k, corrected[k], img) for k, _, img in blocks], "funsd_test_200": t.examples("test", 4)}
    saved = json.loads((bf16 / "predictions.json").read_text())
    reference = {row["id"]: row["ultimate-ocr-4-autocorrect"] for row in saved}
    bf16_funsd = json.loads((bf16 / "evaluation.json").read_text())["funsd_test_200_leave_alone"]

    def score(rows, out):
        if rows[0][0].startswith("gnhk/"):
            hyp = [" ".join(out[k].split()) for k, _, _ in rows]
            return {"units": len(rows), "chrf": CHRF().corpus_score(hyp, [[" ".join(r.split()) for _, r, _ in rows]]).score}
        return t.metrics(rows, out)
    report = {"bf16": {"gnhk_blocks_100": score(sets["gnhk_blocks_100"], reference), "funsd_test_200": bf16_funsd}}
else:
    iam = t.sample(t.sample(t.iam_lines("test"), t.IAM_TEST, "iam"), 200, "quant")
    sets = {"iam_200": iam, "funsd_test_200": t.examples("test", 4)}
    reference = {row["id"]: row["ultimate-ocr-4"] for row in json.loads((bf16 / "predictions.json").read_text())}
    score = t.metrics
    report = {"bf16": {name: score(rows, reference) for name, rows in sets.items()}}

from optimum.intel import OVModelForVisualCausalLM  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

for bits in ("int4", "int8"):
    folder = build / "ov" / bits
    model = OVModelForVisualCausalLM.from_pretrained(folder, device="CPU")
    processor = AutoProcessor.from_pretrained(folder)
    report[bits] = {}
    for name, rows in sets.items():
        started, out = time.time(), {}
        for key, _, image in rows:
            inputs = processor(text=[t.raw_prompt(t.PROMPTS["text"])], images=[t.prepare_image(t.as_image(image))],
                               return_tensors="pt")
            generated = model.generate(**inputs, max_new_tokens=t.tokens_for(key), do_sample=False)
            out[key] = processor.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        report[bits][name] = {**score(rows, out), "seconds": round(time.time() - started)}
        print(bits, name, report[bits][name], flush=True)
(build / "ov-eval.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
