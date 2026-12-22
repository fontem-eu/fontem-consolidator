"""Fine-tune a multilingual encoder to say whether two company texts are one firm.

Runs alone on a rented GPU: needs only torch and transformers, a file from
ml/export_pairs.py, and the model's name; nothing of this repo, no credential.

usage: python train_encoder.py PAIRS.jsonl.gz OUT_DIR --model xlm-roberta-base
           [--epochs 3] [--batch 64] [--lr 2e-5] [--max-len 192] [--seed 0]
           [--folds 0,1,2,3,4] [--final]

Out-of-fold: for each fold, trains on the others and scores it; the scores of
every row go to OUT_DIR/oof.json with the run's settings. --final trains on
every row and saves the model. A pair is one input of two segments; its sides
are swapped at random in training, and scored both ways round.
"""

# torch and transformers are the GPU machine's, not this repo's.
# pylint: disable=import-error
import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)


def batches(rows: list[dict], size: int, rng: random.Random | None):
    """Rows of like length together, so little of a batch is padding; in
    training the order of rows and of batches is drawn anew each epoch."""
    order = sorted(range(len(rows)), key=lambda i: (
        len(rows[i]["a"]) + len(rows[i]["b"]) + (rng.uniform(0, 60) if rng else 0)))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(chunks)
    return [[rows[i] for i in chunk] for chunk in chunks]


class Encoder:
    """A pretrained encoder with one output, and how it is trained and asked."""

    def __init__(self, opts):
        self.opts = opts
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(opts.model)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            opts.model, num_labels=1, dtype=torch.float32).to(self.device)

    def logits(self, rows: list[dict], swap: list[bool], *, exact: bool = False) -> torch.Tensor:
        """Half precision is enough to learn by. A score is `exact`: bfloat16
        steps by 1/16 between 4 and 8, so the pairs the lines are drawn among
        would tie."""
        first = [r["b"] if s else r["a"] for r, s in zip(rows, swap)]
        second = [r["a"] if s else r["b"] for r, s in zip(rows, swap)]
        x = self.tokenizer(first, second, truncation="longest_first", max_length=self.opts.max_len,
                           padding=True, return_tensors="pt").to(self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=not exact):
            return self.model(**x).logits.squeeze(-1).float()

    def fit(self, rows: list[dict]) -> None:
        o, rng = self.opts, random.Random(self.opts.seed)
        steps = o.epochs * math.ceil(len(rows) / o.batch)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=o.lr, weight_decay=0.01)
        schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
        self.model.train()
        start, done, total = time.time(), 0, 0.0
        for _ in range(o.epochs):
            for batch in batches(rows, o.batch, rng):
                out = self.logits(batch, [rng.random() < 0.5 for _ in batch])
                y = torch.tensor([float(r["y"]) for r in batch], device=self.device)
                w = torch.tensor([r["w"] for r in batch], device=self.device)
                loss = binary_cross_entropy_with_logits(out, y, weight=w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                done, total = done + 1, total + loss.item()
                if done % 100 == 0 or done == steps:
                    print(f"step {done}/{steps} loss {total / done:.4f} "
                          f"{done * o.batch / (time.time() - start):.0f} pairs/s", flush=True)

    @torch.inference_mode()
    def score(self, rows: list[dict]) -> dict[int, float]:
        """Mean logit of the two ways round, by the row's number."""
        self.model.eval()
        out = {}
        for batch in batches(rows, self.opts.batch * 4, None):
            ways = [self.logits(batch, [swap] * len(batch), exact=True) for swap in (False, True)]
            mean = ((ways[0] + ways[1]) / 2).tolist()
            out.update({r["i"]: round(v, 5) for r, v in zip(batch, mean)})
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    p.add_argument("pairs")
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--final", action="store_true")
    opts = p.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(opts.pairs, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    scores: dict[int, float] = {}
    start = time.time()
    for fold in map(int, filter(None, opts.folds.split(","))):
        torch.manual_seed(opts.seed)
        encoder = Encoder(opts)
        encoder.fit([r for r in rows if r["fold"] != fold])
        scores.update(encoder.score([r for r in rows if r["fold"] == fold]))
        print(f"fold {fold} done after {time.time() - start:.0f} s", flush=True)
        (opts.out / "oof.json").write_text(json.dumps(
            {"settings": {**vars(opts), "out": str(opts.out)}, "seconds": time.time() - start,
             "scores": scores}), encoding="utf-8")
        del encoder
        torch.cuda.empty_cache()
    if opts.final:
        torch.manual_seed(opts.seed)
        encoder = Encoder(opts)
        encoder.fit(rows)
        encoder.model.half().save_pretrained(opts.out / "model")
        encoder.tokenizer.save_pretrained(opts.out / "model")


if __name__ == "__main__":
    main()
