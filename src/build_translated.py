"""From Gemini's rephrase answers, rebuild each hard job's log with translated lines and write the
evidence text the encoder reads (same format as encoder_data.jsonl).
Usage: python build_translated.py <data_dir> <results_dir> <gemini_results.jsonl> <out_file>
"""
import json
import sys

from prompts import INSTRUCTION, evidence_prompt
from run_eval import load
from score_gemini import parse_mapping, rewrite_lines

if __name__ == "__main__":
    data, res, gem, out = sys.argv[1:5]
    known = json.load(open(f"{res}/known_messages.json"))
    prompts = {p["id"]: p for p in map(json.loads, open(f"{res}/gemini_prompts.jsonl")) if p["design"] == "rephrase"}
    rows = {r["id"]: r for s in ("test", "test_wording", "test_noisy") for r in load(data, s)}
    n = 0
    with open(out, "w") as f:
        for g in map(json.loads, open(gem)):
            if g["design"] != "rephrase":
                continue
            p, r = prompts[g["id"]], rows[g["id"]]
            new = rewrite_lines(r["lines"], p["unfamiliar"], parse_mapping(g["raw"], len(known)), known)
            text = evidence_prompt(new).replace(INSTRUCTION, "").replace("STRUCTURED EVIDENCE:\n", "").strip()
            f.write(json.dumps({"id": g["id"], "split": g["split"], "label": g["label"], "text": text}) + "\n")
            n += 1
    print("wrote", n, "translated summaries to", out)
