# GLiNER training

Trains a GLiNER named-entity model from the output of `gliner_make_data`.

This is a working fork of the original [GLiNER repo](https://github.com/urchade/GLiNER) (v2-era training code):

- **ModernBERT training works.** The dependencies are pinned to versions that support a ModernBERT encoder (transformers 4.57, flash-attn).
- **Simplified.** Only the code that training uses is kept: one train script, one config, and the model code.
- **Verified.** A ModernBERT-base model trained with this repo matches the released
  [`urchade/gliner_medium-v2`](https://huggingface.co/urchade/gliner_medium-v2) on CoNLL 2003 and CrossNER.
  F1 scores are the mean of 3 seeds, sentence only:

  | Benchmark | This repo | Released |
  |---|---|---|
  | CoNLL 2003 | 56.6 | 58.1 |
  | CrossNER | 59.7 | 58.0 |

```
gliner_make_data/out/gliner_train.json
        │
        ▼
   train.py  (settings in config.yaml)
        │
        ▼
runs/s0/model_10000 … model_100000
```

## Setup

```
uv sync
```

## Train

```
uv run python train.py --data ../gliner_make_data/out/gliner_train.json --out runs/s0
```

- `--seed N` overrides the seed in `config.yaml`.
- A checkpoint is saved every 10k steps.
- `--out` must not exist yet.
- Load a checkpoint with `GLiNER.from_pretrained("runs/s0/model_100000")`.

## Settings

`config.yaml` is the GLiNER v2 recipe (`urchade/gliner_medium-v2`) with a ModernBERT-base encoder:
100k steps, batch 8, learning rates 1e-5 (encoder) and 5e-5 (rest).
One run takes about 2 hours on a single GPU.

The input is a JSON list of `{"tokenized_text": [...], "ner": [[start, end, type], ...]}`, where `start` and `end` are inclusive word indices.
