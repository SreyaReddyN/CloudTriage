"""Write the Colab notebook that runs the LLM layer."""
import json
import sys

cells = [
("md", """# CloudTriage v2: LLM layer (Colab or Colab Enterprise, T4 or L4 GPU)

This notebook sends the prepared prompts in `llm_prompts.jsonl` to two small self-hosted models and saves
predictions with **exact token counts** and **GPU latency**.

1. Connect to a GPU runtime (free Colab: T4; Colab Enterprise: an L4 runtime).
2. Run the cells in order. Upload `llm_prompts.jsonl` when asked.
3. Download `llm_results_qwen.jsonl` and `llm_results_phi.jsonl` at the end and send them back.

Results are written after every prompt, so if Colab disconnects, re-run and it continues where it stopped.
Answers are capped at 30 tokens (the label comes first in the JSON reply).\nRun both models on the same GPU type so their latencies are comparable."""),
("code", """!pip -q install -U "transformers>=4.51" accelerate
import torch, json, time, re, os
print(torch.__version__, torch.cuda.get_device_name(0))"""),
("code", """from google.colab import files
if not os.path.exists("llm_prompts.jsonl"):
    files.upload()   # choose llm_prompts.jsonl
prompts = [json.loads(l) for l in open("llm_prompts.jsonl")]
from collections import Counter
print(len(prompts), Counter(p["design"] for p in prompts))"""),
("code", """from transformers import AutoTokenizer, AutoModelForCausalLM

LABELS = ["NORMAL", "DISK_FULL", "MACHINE_DOWN", "NETWORK_DISCONNECTION", "INSUFFICIENT_EVIDENCE"]

def parse_label(text):
    m = re.search(r'"label"\\s*:\\s*"([A-Z_]+)"', text)
    if m and m.group(1) in LABELS:
        return m.group(1)
    for lab in LABELS:                      # fallback: first label mentioned
        if lab in text.upper():
            return lab
    return "UNPARSEABLE"

def run_model(model_id, out_path):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda")
    model.eval()
    done = set()
    if os.path.exists(out_path):
        done = {(json.loads(l)["id"], json.loads(l)["design"]) for l in open(out_path)}
    print(model_id, "already done:", len(done))
    # Short prompts first, so most results are saved early.
    todo = sorted([p for p in prompts if (p["id"], p["design"]) not in done], key=lambda p: len(p["prompt"]))
    gpu = torch.cuda.get_device_name(0)
    try:
      with open(out_path, "a") as f:
        for k, p in enumerate(todo):
            msgs = [{"role": "user", "content": p["prompt"]}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True).to("cuda")
            ids = enc["input_ids"]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            rec = {"id": p["id"], "split": p["split"], "design": p["design"], "label": p["label"],
                   "model": model_id, "pred": parse_label(text), "raw": text[:300],
                   "input_tokens": int(ids.shape[1]), "output_tokens": int(out.shape[1] - ids.shape[1]),
                   "latency_s": round(dt, 4), "gpu": gpu, "max_new_tokens": 30}
            f.write(json.dumps(rec) + "\\n"); f.flush()
            if k % 50 == 0:
                print(k, "/", len(todo), rec["design"], rec["input_tokens"], "tok", rec["pred"], f"{dt:.2f}s")
    finally:
        del model; torch.cuda.empty_cache()   # always free the GPU, even after an error or a stop"""),
("code", """run_model("Qwen/Qwen3-4B-Instruct-2507", "llm_results_qwen.jsonl")"""),
("code", """run_model("microsoft/Phi-4-mini-instruct", "llm_results_phi.jsonl")"""),
("code", """for fn in ["llm_results_qwen.jsonl", "llm_results_phi.jsonl"]:
    rows = [json.loads(l) for l in open(fn)]
    print(fn, len(rows), "rows;", Counter(r["pred"] for r in rows))
    files.download(fn)"""),
]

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
