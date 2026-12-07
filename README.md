# Ultimate-OCR-4

Training code and evaluation for two OCR models built on [Ultimate-OCR-v3](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-v3):

- [Ultimate-OCR-4](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-4) reads handwriting and printed forms, and returns exactly what is written.
- [Ultimate-OCR-4-Autocorrect](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-4-Autocorrect) reads the same way, but returns the text with spelling, grammar and punctuation fixed and clumsy sentences smoothed. Names, numbers and the order of sentences stay as written.

Both are Apache-2.0, like v3, and both take the same prompt, so `mirage_ocr.py` runs either one.

## Ultimate-OCR-4

v3 trained further on every usable line of the IAM handwriting training set (6,430 lines) and of the GNHK training pages (5,918 lines of notes photographed in the wild), plus v3's 3,782 FUNSD form fields so it keeps reading printed forms. One pass over 16,130 examples, rank-16 LoRA on the language layers, merged afterwards, on one Modal A10G.

Character error rate, lower is better:

| Model | IAM test, 1,000 lines | GNHK test, 600 lines | FUNSD test, 200 fields |
|---|---:|---:|---:|
| TrOCR-large-handwritten | 5.87% | 19.84% | |
| GLM-OCR | 4.24% | 9.02% | 4.37% |
| Ultimate-OCR-v3 | 3.89% | 7.69% | 3.71% |
| **Ultimate-OCR-4** | **2.63%** | **6.07%** | **3.49%** |

The gate, fixed before training, was lower CER than v3 on IAM and GNHK with FUNSD at most 0.30 points worse. All three passed. The [model card](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-4) explains how the test sets were drawn.

Two data problems were found and fixed before training. IAM transcripts put spaces around punctuation ("it 's", "( Parlophone ) ,"), so `detokenize()` turns them back into written form. GNHK word outlines are drawn on EXIF-rotated photos, and a slanted line's bounding box takes in parts of the lines around it, so `crop()` paints everything outside the line's own word outlines in the paper colour. On 100 GNHK test lines, that mask alone took v3 from 11.8% to 7.0% CER, because v3 had been reading the neighbouring lines too.

## Ultimate-OCR-4-Autocorrect

Ultimate-OCR-4 trained further to return corrected text: 1,329 GNHK blocks of 2 to 4 handwritten lines (seen twice, because they carry real misspellings), 980 IAM paragraphs, and 1,212 FUNSD fields with unchanged labels, so form fields, dates and codes come back as written. The targets are [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) rewrites of the human transcripts with one fixed prompt (fix spelling, grammar and punctuation, smooth clumsy sentences, keep meaning, order, names, numbers and codes). `keeps_facts()` rejects a rewrite that changes a number, drops a capitalised word from the middle of a line, or changes length too much. Rejected texts fall back to a spelling-only pass, then to the transcript itself.

Test set: 200 blocks from the GNHK test pages and 150 IAM paragraphs that contain IAM-line test lines; no paragraph with a test or validation line was used for training. Each reference is the corrected transcript, and the baseline is the cascade, Ultimate-OCR-4 followed by the same Qwen3.5-9B:

| System | chrF vs corrected reference | Number mismatch |
|---|---:|---:|
| Ultimate-OCR-4, no correction | 85.6 | 9.1% |
| Cascade: Ultimate-OCR-4, then Qwen3.5-9B | 88.6 | 9.1% |
| **Ultimate-OCR-4-Autocorrect** | **90.5** | **7.4%** |

The gate (chrF at least the cascade's, number mismatches no more often) passed. The cascade still catches more single misspellings (86% of the words Qwen fixed in the transcripts, against 62%), and Autocorrect can turn a misreading into a confident wrong word. The [model card](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-4-Autocorrect) has examples and the per-subset scores.

The whole run, both models with smoke tests, rewrites and evaluation, cost about $7 of Modal credit.

## Train it yourself

You need a [Modal](https://modal.com) account and the `modal` CLI.

```sh
./train-on-sd.sh --smoke         # zero-shot scores, one timed training step, 15 sample rewrites (well under $1)
./train-on-sd.sh                 # Ultimate-OCR-4 -> runs/<key>/Ultimate-OCR-4
./train-on-sd.sh --autocorrect   # rewrites, Ultimate-OCR-4-Autocorrect, scoring -> runs/<key>/Ultimate-OCR-4-Autocorrect
```

`<key>` is a hash of the source files. If you edit them between the second and third command, pass `--run-key <key>` so Autocorrect finds the Ultimate-OCR-4 it builds on. Every stage resumes from the Modal volume `ultimate-ocr-v4` after a disconnect, and downloads are checked against SHA-256.

The FUNSD replay reads `v3-teacher.json`, the PaddleOCR-VL-1.8 transcriptions of the FUNSD training fields from v3's run. It is not in this repo because it contains FUNSD annotations, and `modal_train.py` needs it, so a fresh clone stops before `--smoke` until you make it: run [ultimate-ocr-v3](https://github.com/Gitguy268/ultimate-ocr-v3)'s training, which writes `runs/<key>/teacher.json` to its Modal volume `ultimate-ocr-v3`, then `modal volume get ultimate-ocr-v3 runs/<key>/teacher.json v3-teacher.json`. `python training.py` runs the self-test of the data helpers.

`build/` has the scripts that made the published GGUF, MLX and OpenVINO versions (`build-formats.sh`), scored the OpenVINO builds (`ov_eval.py`), and staged the uploads with IAM rows removed (`stage.py`). `build-formats.sh` expects a [llama.cpp](https://github.com/ggml-org/llama.cpp) and an [lvw-calibrate](https://github.com/Gitguy268/lvw-calibrate) checkout in `$R`, and Python environments in `$P` and `$OV`; the comments at its top say what each needs.

## Licence and data

Apache License 2.0. NOTICE lists every model and dataset with its terms. The IAM Handwriting Database is for non-commercial research use only (the Teklia mirror's MIT tag covers the repackaging, not the data). It was used for training, as FUNSD was for v2 and v3, and no IAM images or transcripts are published anywhere in these repos. GNHK is CC BY 4.0. Qwen3.5-9B (Apache-2.0) wrote the Autocorrect targets. TrOCR and GLM-OCR (MIT) were used only as baselines.
