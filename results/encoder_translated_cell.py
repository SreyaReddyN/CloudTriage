# Run in the ENCODER notebook (same session, model still in memory). Upload translated_texts.jsonl first.
import os
if not os.path.exists("translated_texts.jsonl"):
    from google.colab import files
    files.upload()   # choose translated_texts.jsonl
tr = [json.loads(l) for l in open("translated_texts.jsonl")]
model.eval(); out = []
with torch.no_grad():
    for r in tr:
        enc = tok(r["text"], truncation=True, max_length=MAXLEN, return_tensors="pt").to(dev)
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            logits = model(**enc).logits.float()[0]
        out.append({"id": r["id"], "split": r["split"], "logits": [round(x, 5) for x in logits.tolist()]})
with open("translated_logits.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
print(len(out), "translated summaries scored")
from google.colab import files
files.download("translated_logits.jsonl")
