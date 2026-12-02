"""Write the Colab notebook that fine-tunes an encoder classifier (roberta-base)."""
import json
import sys

TRAIN_CELL = r'''from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

LABELS = ["NORMAL", "DISK_FULL", "MACHINE_DOWN", "NETWORK_DISCONNECTION"]
L2I = {l: i for i, l in enumerate(LABELS)}
MODEL_ID = globals().get("MODEL_ID", "roberta-base")
MAXLEN, BATCH, EPOCHS, LR, SEED = 512, 16, 6, 2e-5, 42
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

rows = [json.loads(l) for l in open("encoder_data.jsonl")]
# Train and validate on observable jobs only (a fault with no trace in the log cannot be learned from it).
train = [r for r in rows if r["split"] == "train" and r["observability"] != "none"]
val = [r for r in rows if r["split"] == "val" and r["observability"] != "none"]
print("train", len(train), "val", len(val), "device", dev)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=len(LABELS)).to(dev)

def batches(rs, bs, shuffle=False):
    idx = list(range(len(rs)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = [rs[j] for j in idx[i:i + bs]]
        enc = tok([r["text"] for r in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(dev)
        y = torch.tensor([L2I[r["label"]] for r in b], device=dev)
        yield enc, y

def evaluate(rs):
    model.eval(); loss_sum, correct = 0.0, 0
    with torch.no_grad():
        for enc, y in batches(rs, 32):
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            loss_sum += torch.nn.functional.cross_entropy(logits.float(), y, reduction="sum").item()
            correct += (logits.argmax(-1) == y).sum().item()
    return loss_sum / len(rs), correct / len(rs)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
scaler = torch.amp.GradScaler(dev, enabled=use_amp)
best_loss, best_state = float("inf"), None
for ep in range(EPOCHS):
    model.train(); t0 = time.time()
    for enc, y in batches(train, BATCH, shuffle=True):
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
        opt.zero_grad(); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
    vl, va = evaluate(val)
    print(f"epoch {ep + 1}: val loss {vl:.4f}, val accuracy {va:.3f}  ({time.time() - t0:.0f}s)")
    if vl < best_loss:   # keep the epoch with the lowest validation loss
        best_loss = vl
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
print("best val loss", round(best_loss, 4))'''

PREDICT_CELL = r'''# Score every job one at a time, to record realistic per-job latency.
model.eval(); out = []
gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
with torch.no_grad():
    for k, r in enumerate([r for r in rows if r["split"] != "train"]):
        enc = tok(r["text"], truncation=True, max_length=MAXLEN, return_tensors="pt").to(dev)
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            logits = model(**enc).logits.float()[0]
        if dev == "cuda": torch.cuda.synchronize()
        out.append({"id": r["id"], "split": r["split"], "logits": [round(x, 5) for x in logits.tolist()],
                    "input_tokens": int(enc["input_ids"].shape[1]), "latency_s": round(time.perf_counter() - t0, 5),
                    "model": MODEL_ID, "gpu": gpu, "best_val_loss": round(best_loss, 5)})
with open("encoder_logits.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
print(len(out), "jobs scored;", Counter(o["split"] for o in out))'''

cells = [
("md", """# CloudTriage v2: fine-tuned encoder classifier (free Colab T4)

Fine-tunes **roberta-base** (125M parameters) to classify each job into one of four labels from its compact
evidence text, then scores every validation and test job. Takes roughly 5-10 minutes on a T4.

1. Runtime -> Change runtime type -> **T4 GPU**. (If your other notebook is still running Phi, wait for it to finish
   or use a separate session; one free T4 runs one job at a time.)
2. Run the cells in order. Upload `encoder_data.jsonl` when asked.
3. Download `encoder_logits.jsonl` at the end and send it back."""),
("code", """!pip -q install -U transformers accelerate
import torch, json, time, random, os
import numpy as np
from collections import Counter
print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")"""),
("code", """if not os.path.exists("encoder_data.jsonl"):
    from google.colab import files
    files.upload()   # choose encoder_data.jsonl
print(sum(1 for _ in open("encoder_data.jsonl")), "rows")"""),
("code", TRAIN_CELL),
("code", PREDICT_CELL),
("code", """from google.colab import files
files.download("encoder_logits.jsonl")"""),
]

if __name__ == "__main__":
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": []}
    for kind, src in cells:
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        nb["cells"].append(c)
    json.dump(nb, open(sys.argv[1], "w"), indent=1)
    print("wrote", sys.argv[1])
