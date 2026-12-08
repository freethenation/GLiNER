"""Train GLiNER from scratch on a JSON list of {"tokenized_text", "ner"} examples.

    uv run python train.py --data ../gliner_make_data/out/gliner_train.json --out runs/s0 [--seed 1]
"""
import argparse
import json
import os
import random
import sys

# Label order in the batch builder iterates over sets of strings, so it depends on Python's hash seed.
# Python reads PYTHONHASHSEED only at startup: re-run ourselves with it fixed.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from gliner import GLiNER
from gliner.model import load_config_as_namespace

p = argparse.ArgumentParser()
p.add_argument("--config", default="config.yaml")
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, help="overrides the config's seed")
args = p.parse_args()
if os.path.exists(args.out):
    sys.exit(f"{args.out} already exists")

config = load_config_as_namespace(args.config)
if args.seed is not None:
    config.seed = args.seed
config.log_dir = args.out
random.seed(config.seed)
torch.manual_seed(config.seed)

data = json.load(open(args.data))
device = "cuda" if torch.cuda.is_available() else "cpu"
model = GLiNER(config).to(device)
optimizer = torch.optim.AdamW([
    {"params": model.token_rep_layer.parameters(), "lr": float(config.lr_encoder)},  # encoder
    {"params": model.rnn.parameters(), "lr": float(config.lr_others)},
    {"params": model.span_rep_layer.parameters(), "lr": float(config.lr_others)},
    {"params": model.prompt_rep_layer.parameters(), "lr": float(config.lr_others)},
])
warmup = int(config.warmup_ratio) if config.warmup_ratio >= 1 else int(config.num_steps * config.warmup_ratio)
scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, config.num_steps)

model.train()
loader = model.create_dataloader(data, batch_size=config.train_batch_size, shuffle=True)
batches = iter(loader)
pbar = tqdm(range(config.num_steps))
for step in pbar:
    try:
        x = next(batches)
    except StopIteration:  # next epoch
        batches = iter(loader)
        x = next(batches)
    x = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in x.items()}

    try:
        loss = model(x)
    except Exception as e:  # skip a bad batch
        print(f"step {step}: skipped ({e})", file=sys.stderr)
        continue
    if torch.isnan(loss):
        continue

    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    pbar.set_description(f"step: {step} | epoch: {step // len(loader)} | loss: {loss.item():.2f}")

    if (step + 1) % config.eval_every == 0:
        model.save_pretrained(os.path.join(args.out, f"model_{step + 1}"))
        model.train()
