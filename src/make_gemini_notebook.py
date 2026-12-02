"""Write the Colab notebook that sends gemini_prompts.jsonl to Gemini (no GPU needed)."""
import json
import sys

RUN_CELL = r'''from google import genai
from google.genai import types
import threading, concurrent.futures as cf

MODEL = globals().get("MODEL", "gemini-3.8-flash")   # change here if AI Studio lists a different Flash model
WORKERS = globals().get("WORKERS", 4)                # parallel requests; lower to 1 if you see many rate-limit retries
OUT = globals().get("OUT", "gemini_results.jsonl")
LABELS = ["NORMAL", "DISK_FULL", "MACHINE_DOWN", "NETWORK_DISCONNECTION", "INSUFFICIENT_EVIDENCE"]
client = globals().get("client") or genai.Client(vertexai=True, project=PROJECT, location="global")
LEVELS = globals().get("LEVELS", ["low"])            # thinking levels to try, lowest first
state = {"thinking": True, "level": 0}
lock = threading.Lock()

def parse_label(text):
    m = re.search(r'"label"\s*:\s*"([A-Z_]+)"', text or "")
    if m and m.group(1) in LABELS:
        return m.group(1)
    for lab in LABELS:
        if lab in (text or "").upper():
            return lab
    return "UNPARSEABLE"

def call(prompt):
    for attempt in range(8):
        try:
            cfg = {"temperature": 0, "max_output_tokens": 2048}
            used = (state["thinking"], state["level"])     # remember which setting this attempt uses
            if state["thinking"]:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=LEVELS[state["level"]])
            t0 = time.perf_counter()
            r = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(**cfg))
            return r, time.perf_counter() - t0
        except Exception as e:
            msg = str(e)
            if used[0] and ("thinking" in msg.lower() or "INVALID_ARGUMENT" in msg):
                with lock:
                    if (state["thinking"], state["level"]) != used:
                        continue                   # another request already stepped down; just retry
                if state["level"] + 1 < len(LEVELS):
                    state["level"] += 1            # this level is not accepted; try the next one
                else:
                    state["thinking"] = False      # no level accepted; retry without the setting
                continue
            if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "500", "UNAVAILABLE", "DEADLINE")):
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise
    raise RuntimeError("gave up after repeated rate-limit / server errors")

def work(p):
    r, dt = call(p["prompt"])
    u = getattr(r, "usage_metadata", None)
    text = r.text or ""
    rec = {"id": p["id"], "split": p["split"], "design": p["design"], "label": p["label"], "model": MODEL,
           "pred": None if p["design"] in ("rephrase", "phrasebook_once", "compact", "compact_batch5") else parse_label(text), "raw": text[:2000],
           "input_tokens": getattr(u, "prompt_token_count", None), "output_tokens": getattr(u, "candidates_token_count", None),
           "thinking_tokens": getattr(u, "thoughts_token_count", None), "latency_s": round(dt, 3),
           "thinking_low": state["thinking"], "thinking_level": LEVELS[state["level"]] if state["thinking"] else None}
    with lock:
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec

done = set()
if os.path.exists(OUT):
    done = {(json.loads(l)["id"], json.loads(l)["design"]) for l in open(OUT)}
todo = [p for p in prompts if (p["id"], p["design"]) not in done]
todo.sort(key=lambda p: len(p["prompt"]))   # short prompts first, so most results arrive early
print(MODEL, "| already done", len(done), "| to do", len(todo))
t_start = time.time()
with cf.ThreadPoolExecutor(WORKERS) as ex:
    for k, rec in enumerate(ex.map(work, todo)):
        if k % 100 == 0:
            print(k, "/", len(todo), rec["design"], rec["input_tokens"], "in", rec["pred"], f"{time.time() - t_start:.0f}s")
print("finished", len(todo), "requests in", round(time.time() - t_start), "s; thinking_low =", state["thinking"])'''

cells = [
("md", """# CloudTriage v2: Gemini step (no GPU needed)

Sends `gemini_prompts.jsonl` (1,499 prompts) to Gemini and saves answers with exact token counts.
Results are saved after every answer, so if anything stops, just run the cells again: it continues where it left off.

Uses Gemini through **Vertex AI** in your Google Cloud project (billed to the project's credit), signing in
with your Google account. No API key needed.

1. Make sure the **Vertex AI API** is enabled in your project.
2. Run the cells in order. Sign in when asked, and upload `gemini_prompts.jsonl` when asked.
3. Download `gemini_results.jsonl` at the end and send it back."""),
("code", """!pip -q install -U google-genai
import json, os, re, time
from collections import Counter
from google.colab import auth
auth.authenticate_user()                 # sign in with the Google account that owns the project
PROJECT = "YOUR_GCP_PROJECT_ID"          # your project ID (My Project 40132)
print("signed in; project", PROJECT)"""),
("code", """if not os.path.exists("gemini_prompts.jsonl"):
    from google.colab import files
    files.upload()   # choose gemini_prompts.jsonl
prompts = [json.loads(l) for l in open("gemini_prompts.jsonl")]
print(len(prompts), Counter(p["design"].split("::")[0] for p in prompts))"""),
("code", """# Quick test: one request, to check the key and model name before the full run.
from google import genai
client = genai.Client(vertexai=True, project=PROJECT, location="global")
r = client.models.generate_content(model="gemini-3.8-flash", contents='Reply with JSON only: {"ok": true}')
print(r.text)"""),
("code", RUN_CELL),
("code", """rows = [json.loads(l) for l in open("gemini_results.jsonl")]
print(len(rows), "rows;", Counter(r["design"].split("::")[0] for r in rows))
print("total input tokens", sum(r["input_tokens"] or 0 for r in rows),
      "| output", sum(r["output_tokens"] or 0 for r in rows), "| thinking", sum(r["thinking_tokens"] or 0 for r in rows))
from google.colab import files
files.download("gemini_results.jsonl")"""),
]

def configure(prompts_file, results_file, levels, title):
    global cells
    new = []
    for kind, src in cells:
        src = src.replace("gemini_prompts.jsonl", prompts_file).replace("gemini_results.jsonl", results_file)
        if kind == "code" and "from google import genai\nfrom google.genai import types" in src:
            src = f"OUT = {results_file!r}\nLEVELS = {levels!r}\n" + src
        if kind == "md":
            src = src.replace("# CloudTriage v2: Gemini step (no GPU needed)", f"# {title}").replace("(1,499 prompts)", "")
        new.append((kind, src))
    cells = new


if __name__ == "__main__":
    if len(sys.argv) > 2:
        configure(sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5])
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": []}
    for kind, src in cells:
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        nb["cells"].append(c)
    json.dump(nb, open(sys.argv[1], "w"), indent=1)
    print("wrote", sys.argv[1])
