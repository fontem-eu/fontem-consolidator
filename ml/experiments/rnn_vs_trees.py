"""Would a recurrent network beat the gradient-boosted trees? (owner, 2026-12-20)

usage: python -m ml.experiments.rnn_vs_trees --base base-pt-v4.jsonl.gz \\
           base-pt-pooled-v4.jsonl.gz --labels hand-labels-v4.jsonl.gz \\
           [--epochs 6] [--threads 8] [--report out.json]

Four models on company-match v4's rows (ml/train_v4.load: same pairs, the
same context masking, the same folds, the same country weights), each scored
out of fold and given the thresholds it would ship with (ml/train_v4.calibrate:
reliable negatives only, FP0 to assert, FPR 0.1% to propose):

- trees:  the shipped recipe (HistGradientBoosting on the v4 features the
          shipped model uses);
- mlp:    a feed-forward network on the same features (is it the model family
          or the input?);
- rnn:    a siamese character-level bidirectional GRU on the two names alone
          (what a recurrent network learns from spellings);
- hybrid: the GRU's name encoding beside the v4 features, one network.

The torch-based models need torch, which is not in ml/requirements.txt: this
is an experiment, not a training path.
"""
# An experiment driver: one linear pipeline, its stages are locals.
# pylint: disable=too-many-locals,too-many-statements,import-error,invalid-name
import json
import random
import sys
import unicodedata

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ml import train_v4
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import FEATURES_V4

MAX_CHARS = 64


def _arg(flag: str, default):
    return type(default)(train_v4.args_after(flag)[0]) if flag in sys.argv else default


def load_rows() -> list[dict]:
    """train_v4's rows, each with the two names it was built from."""
    names: list[tuple[str, str]] = []
    original = train_v4.pair_features_v4

    def spy(a, b):
        names.append((a.name or "", b.name or ""))
        return original(a, b)

    train_v4.pair_features_v4 = spy
    try:
        rows, _ = train_v4.load(80.0, random.Random(83))
    finally:
        train_v4.pair_features_v4 = original
    assert len(names) == len(rows)
    for r, (a, b) in zip(rows, names):
        r["names"] = (a, b)
    return rows


def shipped_columns() -> list[int]:
    shipped = ml_model.load(str(ml_model.DEFAULT_PATH.with_name("company_match_v4.json")))
    return [FEATURES_V4.index(f) for f in shipped.features]


def evaluate(rows: list[dict], s: np.ndarray) -> dict:
    """Found / asserted outside Portugal and in it, false assertions and
    proposals, at the thresholds the scores would ship with."""
    th = train_v4.calibrate(rows, s)
    real = [i for i, r in enumerate(rows) if not r["masked"] and r["basis"] not in train_v4.TRAIN_ONLY]
    out = {"auc": float(roc_auc_score([rows[i]["y"] for i in real], s[real]))}
    for part, keep in (("non_pt", lambda r: r["country"] != "PRT"), ("pt", lambda r: r["country"] == "PRT")):
        pos = [i for i in real if rows[i]["y"] == 1 and keep(rows[i])]
        neg = [i for i in real if rows[i]["y"] == 0 and keep(rows[i])
               and rows[i]["reliable"] and not rows[i]["vetoed"]]
        reg = lambda i: rows[i]["regime"]  # noqa: E731
        out[part] = {
            "positives": len(pos), "negatives": len(neg),
            "found": float(np.mean([s[i] > th[reg(i)]["candidate"] for i in pos])),
            "asserted": float(np.mean([s[i] > th[reg(i)]["auto"] for i in pos])),
            "false_propose": int(sum(s[i] > th[reg(i)]["candidate"] for i in neg)),
        }
    return out


# ── the networks ──────────────────────────────────────────────────────

def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


class Chars:
    """Character vocabulary, fitted on the training names."""

    def __init__(self, texts):
        counts: dict[str, int] = {}
        for t in texts:
            for ch in _fold(t)[:MAX_CHARS]:
                counts[ch] = counts.get(ch, 0) + 1
        self.index = {ch: i + 2 for i, ch in enumerate(sorted(c for c, n in counts.items() if n >= 3))}

    def __len__(self) -> int:
        return len(self.index) + 2

    def encode(self, texts) -> torch.Tensor:
        """Padded to MAX_CHARS; batches are cut to their longest name (_trim)."""
        out = torch.zeros(len(texts), MAX_CHARS, dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [self.index.get(ch, 1) for ch in _fold(t)[:MAX_CHARS]]
            out[i, :len(ids)] = torch.tensor(ids or [1])
        return out


def _trim(ids: torch.Tensor | None) -> torch.Tensor | None:
    """A batch cut to its longest name: the GRU runs no step on padding only."""
    if ids is None:
        return None
    longest = int((ids > 0).sum(1).max())
    return ids[:, :max(longest, 1)]


def _buckets(lengths: np.ndarray, size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Batches of similar name length, in random order."""
    order = np.argsort(lengths + rng.random(len(lengths)))
    batches = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(batches)
    return batches


class NameEncoder(nn.Module):
    """Characters -> BiGRU -> mean and max over the characters."""

    def __init__(self, vocab: int, dim: int = 32, hidden: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=0)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.out_dim = 4 * hidden

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids > 0).unsqueeze(-1).float()
        h, _ = self.gru(self.embed(ids))
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = (h - (1 - mask) * 1e4).max(1).values
        return torch.cat([mean, mx], dim=1)


class PairNet(nn.Module):
    """[|ea - eb|, ea * eb] from the shared name encoder (if any) beside the
    standardised features (if any), then an MLP."""

    def __init__(self, vocab: int | None, n_features: int):
        super().__init__()
        self.names = NameEncoder(vocab) if vocab else None
        width = (2 * self.names.out_dim if self.names else 0) + n_features
        self.head = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, a, b, x):
        parts = []
        if self.names is not None:
            ea, eb = self.names(a), self.names(b)
            parts += [(ea - eb).abs(), ea * eb]
        if x is not None and x.shape[1]:
            parts.append(x)
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


def _features(rows, cols, mean=None, std=None):
    x = np.array([[r["x"][c] for c in cols] for r in rows], dtype=np.float64)
    missing = np.isnan(x).astype(np.float64)
    x = np.nan_to_num(x, nan=0.0)
    if mean is None:
        mean, std = x.mean(0), x.std(0) + 1e-6
    return np.concatenate([(x - mean) / std, missing], axis=1), mean, std


def network_out_of_fold(rows, cols, kind: str, epochs: int) -> np.ndarray:
    s = np.zeros(len(rows))
    for f in range(train_v4.FOLDS):
        torch.manual_seed(f)
        tr = [r for r in rows if r["fold"] != f]
        held = [i for i, r in enumerate(rows) if r["fold"] == f]
        use_names, use_feats = kind in ("rnn", "hybrid"), kind in ("mlp", "hybrid")
        w_np = train_v4.weights(tr)
        if kind == "rnn":
            # Names only: the context-masked copies of a row are the same
            # input, so train on distinct (names, label) with their weights summed.
            merged: dict = {}
            for r, wi in zip(tr, w_np):
                key = (r["names"], r["y"])
                merged[key] = merged.get(key, 0.0) + wi
            tr = [{"names": k[0], "y": k[1]} for k in merged]
            w_np = np.array(list(merged.values()))
        chars = Chars([n for r in tr for n in r["names"]]) if use_names else None
        xt, mean, std = _features(tr, cols) if use_feats else (np.zeros((len(tr), 0)), None, None)
        net = PairNet(len(chars) if chars else None, xt.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        w = torch.tensor(w_np, dtype=torch.float32)
        y = torch.tensor([r["y"] for r in tr], dtype=torch.float32)
        a = chars.encode([r["names"][0] for r in tr]) if chars else None
        b = chars.encode([r["names"][1] for r in tr]) if chars else None
        xt = torch.tensor(xt, dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        lengths = (np.array([max(len(r["names"][0]), len(r["names"][1])) for r in tr])
                   if use_names else np.zeros(len(tr)))
        rng = np.random.default_rng(f)
        for _ in range(epochs):
            net.train()
            for batch in _buckets(lengths, 512, rng):
                idx = torch.as_tensor(batch)
                logits = net(_trim(a[idx]) if a is not None else None,
                             _trim(b[idx]) if b is not None else None,
                             xt[idx] if xt.shape[1] else xt[:len(idx)])
                loss = (loss_fn(logits, y[idx]) * w[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        hr = [rows[i] for i in held]
        xh = torch.tensor(_features(hr, cols, mean, std)[0] if use_feats else np.zeros((len(hr), 0)),
                          dtype=torch.float32)
        with torch.no_grad():
            ah = chars.encode([r["names"][0] for r in hr]) if chars else None
            bh = chars.encode([r["names"][1] for r in hr]) if chars else None
            hl = (np.array([max(len(r["names"][0]), len(r["names"][1])) for r in hr])
                  if use_names else np.zeros(len(hr)))
            probs = np.zeros(len(hr))
            for batch in _buckets(hl, 2048, np.random.default_rng(0)):
                idx = torch.as_tensor(batch)
                probs[batch] = torch.sigmoid(net(_trim(ah[idx]) if ah is not None else None,
                                                 _trim(bh[idx]) if bh is not None else None,
                                                 xh[idx] if xh.shape[1] else xh[:len(idx)])).numpy()
            s[held] = probs
        print(f"  {kind} fold {f} done", flush=True)
    return s


def main() -> None:
    torch.set_num_threads(_arg("--threads", 8))
    epochs = _arg("--epochs", 6)
    rows = load_rows()
    cols = shipped_columns()
    print(f"{len(rows)} rows, {len(cols)} features", flush=True)
    report = {"rows": len(rows), "features": len(cols), "epochs": epochs, "models": {}}
    kinds = train_v4.args_after("--models") or ["trees", "mlp", "rnn", "hybrid"]
    if "trees" in kinds:
        report["models"]["trees"] = evaluate(rows, train_v4.out_of_fold(rows, cols))
        print("trees", json.dumps(report["models"]["trees"]), flush=True)
    for kind in (k for k in ("mlp", "rnn", "hybrid") if k in kinds):
        report["models"][kind] = evaluate(rows, network_out_of_fold(rows, cols, kind, epochs))
        print(kind, json.dumps(report["models"][kind]), flush=True)
    out = _arg("--report", "")
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print(json.dumps({k: {p: (v[p] if isinstance(v[p], float) else {m: v[p][m] for m in ("found", "asserted")})
                          for p in ("auc", "non_pt", "pt")} for k, v in report["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
