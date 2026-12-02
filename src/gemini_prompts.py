"""Build Gemini prompts for the still-unsure jobs, plus the shared helpers for Option B.

Option A ("decide"):   Gemini reads the evidence summary and picks a label.
Option B ("rephrase"): Gemini maps each unfamiliar warning/error line to the closest KNOWN message
                       (or none). The rewritten log then goes back through rules + classifier,
                       so the LLM translates but does not decide.
Also includes the original 935 Qwen/Phi prompts, so Gemini is compared on identical inputs.

Usage: python gemini_prompts.py <data_dir> <results_dir> <out_file>
"""
import json
import re
import sys

from pipeline import HOST_RE, NoveltyGate, level, template
from prompts import evidence_prompt
from run_eval import load

ID_RE = re.compile(r"(attempt|container|application|job)_[\d_mr]+")


def canonical_messages(train_rows):
    """One readable example per known WARN/ERROR template, with host/ID slots to refill."""
    seen = {}
    for r in train_rows:
        for ln in r["lines"]:
            if level(ln) in ("WARN", "ERROR"):
                t = template(ln)
                if t not in seen:
                    body = ln.split("] ", 1)[-1]
                    seen[t] = ID_RE.sub("{ID}", HOST_RE.sub("{HOST}", body))
    return [{"template": t, "canonical": c} for t, c in seen.items()]


def unfamiliar_lines(lines, gate, max_lines=12):
    """De-duplicated WARN/ERROR lines whose template was never seen in training."""
    out, seen = [], set()
    for ln in lines:
        if level(ln) in ("WARN", "ERROR") and template(ln) not in gate.known:
            t = template(ln)
            if t not in seen:
                seen.add(t)
                out.append(ln.split("] ", 1)[-1])
    return out[:max_lines]


def rephrase_prompt(known, unfamiliar):
    k = "\n".join(f"K{i + 1}: {m['canonical']}" for i, m in enumerate(known))
    u = "\n".join(f"L{i + 1}: {ln}" for i, ln in enumerate(unfamiliar))
    return ("You normalize Hadoop log messages. Below are KNOWN MESSAGES ({HOST} and {ID} are placeholders) "
            "and UNFAMILIAR LINES from one job.\n"
            "For each unfamiliar line, give the number of the known message that means the same thing, "
            "or null if none means the same thing. Match meaning, not wording. Do not guess the cause of a failure; "
            "if a line only resembles a known message loosely, answer null.\n"
            'Reply with JSON only: {"mappings": [{"line": "L1", "known": "K7"}, {"line": "L2", "known": null}]}\n\n'
            f"KNOWN MESSAGES:\n{k}\n\nUNFAMILIAR LINES:\n{u}\n")


def build(data, res):
    train = [r for r in load(data, "train") if r["observability"] != "none"]
    gate = NoveltyGate([r["lines"] for r in train])
    known = canonical_messages(train)
    rows = {r["id"]: r for s in ("test", "test_wording", "test_noisy") for r in load(data, s)}
    deferred_ids = sorted({json.loads(l)["id"] for l in open(f"{res}/encoder_deferred_prompts.jsonl")})
    out = [dict(p, design=f"v1::{p['design']}") for p in map(json.loads, open(f"{res}/llm_prompts.jsonl"))]
    n_reph = 0
    for i in deferred_ids:
        r = rows[i]
        base = {"id": i, "split": r["split"], "label": r["label"]}
        out.append(dict(base, design="decide_v2", prompt=evidence_prompt(r["lines"])))
        unf = unfamiliar_lines(r["lines"], gate)
        if unf:
            out.append(dict(base, design="rephrase", prompt=rephrase_prompt(known, unf), unfamiliar=unf))
            n_reph += 1
    return out, known, len(deferred_ids), n_reph


if __name__ == "__main__":
    data, res, out_file = sys.argv[1:4]
    out, known, n_def, n_reph = build(data, res)
    with open(out_file, "w") as f:
        for p in out:
            f.write(json.dumps(p) + "\n")
    json.dump(known, open(f"{res}/known_messages.json", "w"), indent=1)
    from collections import Counter
    print(len(out), "prompts:", dict(Counter(p["design"].split("::")[0] if "::" in p["design"] else p["design"] for p in out)))
    print("deferred jobs", n_def, "| with unfamiliar lines (rephrase)", n_reph, "| known messages", len(known))
