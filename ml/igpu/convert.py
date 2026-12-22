"""Convert a trained pair encoder to OpenVINO IR, and score a sample in full
precision with torch the way ml/gpu/train_encoder.py does, for parity checks.

usage: python convert.py MODEL_DIR OUT_DIR SAMPLE.jsonl
"""
# openvino, torch and tokenizers are the conversion or serving machine's, not this repo's.
# pylint: disable=import-error
import json
import shutil
import sys
import time
from pathlib import Path

import openvino as ov
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

src, out, sample = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(
    src, num_labels=1, dtype=torch.float32).eval()


class Logit(torch.nn.Module):
    """One logit a sequence, from ids and mask only (no model here reads token types)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits.squeeze(-1)


x = tok(["ACME Sp. z o.o. | seat Gdynia | 12 contracts 2019-2024", "Beta GmbH"],
        ["Acme Polska | 3 contracts", "BETA Gesellschaft mit beschränkter Haftung | seat Köln"],
        truncation="longest_first", max_length=192, padding=True, return_tensors="pt")
t = time.time()
batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", max=512)
program = torch.export.export(Logit(model), args=(x["input_ids"], x["attention_mask"]),
                              dynamic_shapes={"input_ids": {0: batch, 1: seq},
                                              "attention_mask": {0: batch, 1: seq}})
ir = ov.convert_model(program)
ov.save_model(ir, out / "model.xml", compress_to_fp16=True)
shutil.copy(src / "tokenizer.json", out / "tokenizer.json")
print(f"converted in {time.time() - t:.0f} s", flush=True)

with sample.open(encoding="utf-8") as fh:
    rows = [json.loads(line) for line in fh]
ref, t = {}, time.time()
with torch.inference_mode():
    for k in range(0, len(rows), 16):
        batch = rows[k:k + 16]
        ways = []
        for swap in (False, True):
            first = [r["b"] if swap else r["a"] for r in batch]
            second = [r["a"] if swap else r["b"] for r in batch]
            enc = tok(first, second, truncation="longest_first", max_length=192, padding=True,
                      return_tensors="pt")
            ways.append(model(**enc).logits.squeeze(-1).float())
        ref.update({r["i"]: round(float(v), 5) for r, v in zip(batch, (ways[0] + ways[1]) / 2)})
(out / "reference.json").write_text(json.dumps(ref), encoding="utf-8")
print(f"torch fp32 reference for {len(ref)} pairs in {time.time() - t:.0f} s "
      f"({(time.time() - t) / len(ref) * 1000:.0f} ms a pair, both orders, 4 threads)")
