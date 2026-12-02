"""Score the compressed-prompt Gemini run against the original prompts, then plug the cheapest
setup into the final system.
Usage: python score_compact.py <data_dir> <results_dir> <compact_results.jsonl>
"""
import json, sys
from collections import Counter
import numpy as np
from compact import parse_answer
from score_gemini import parse_mapping
from pipeline import template
from run_eval import load
import final_system, phrasebook

def main(data, res, path):
    R = [json.loads(l) for l in open(path)]
    lm = json.load(open(f"{res}/compact_linemaps.json"))
    rows = {r["id"]: r for s in ("test", "test_wording", "test_noisy") for r in load(data, s)}
    old = {g["id"]: g for g in map(json.loads, open(f"{res}/gemini_results.jsonl")) if g["design"] == "decide_v2"}
    single = {r["id"]: r for r in R if r["design"] == "compact"}
    batch = [r for r in R if r["design"] == "compact_batch5"]
    bp = {r["id"].split("-", 1)[1]: r for r in batch}
    batch_ans, batch_tok = {}, {}
    for key, r in bp.items():
        ids = key.split("|"); a = parse_answer(r["raw"], len(ids))
        for k, i in enumerate(ids):
            batch_ans[i] = a.get(k + 1, (None, None)); batch_tok[i] = (r["input_tokens"] or 0) / len(ids), \
                ((r["output_tokens"] or 0) + (r["thinking_tokens"] or 0)) / len(ids)
    def summarize(name, ans, tok_in, tok_out, ids):
        obs = [i for i in ids if rows[i]["observability"] != "none"]
        got = [i for i in obs if ans.get(i, (None,))[0] not in (None, "INSUFFICIENT_EVIDENCE")]
        acc = np.mean([ans[i][0] == rows[i]["label"] for i in got]) if got else float("nan")
        cite = [i for i in obs if ans.get(i, (None, None))[1]]
        valid = sum(ans[i][1] in lm.get(i, {}) for i in cite)
        print(f"{name:34s} answered {len(got)}/{len(obs)}  accuracy {acc:.1%}  in {np.mean([tok_in[i] for i in ids]):6.0f}  "
              f"out {np.mean([tok_out[i] for i in ids]):5.0f} tokens/job  valid line cited {valid}/{len(cite)}")
    common = [i for i in single if i in old and i in batch_ans]
    o_ans = {i: (old[i]["pred"], "L?") for i in common}
    summarize("current prompt (JSON + quote)", o_ans, {i: old[i]["input_tokens"] for i in common},
              {i: (old[i]["output_tokens"] or 0) + (old[i]["thinking_tokens"] or 0) for i in common}, common)
    s_ans = {i: parse_answer(single[i]["raw"]).get(1, (None, None)) for i in common}
    summarize("compressed, label + line", s_ans, {i: single[i]["input_tokens"] for i in common},
              {i: (single[i]["output_tokens"] or 0) + (single[i]["thinking_tokens"] or 0) for i in common}, common)
    summarize("compressed, 5 jobs per request", batch_ans, {i: batch_tok[i][0] for i in common},
              {i: batch_tok[i][1] for i in common}, common)
    # phrasebook built from ONE request vs the majority phrasebook
    pb = [r for r in R if r["design"] == "phrasebook_once"]
    known, book, example, _ = phrasebook.build(res)
    if pb:
        p = json.loads(open(f"{res}/compact_prompts.jsonl").read().splitlines()[-1])
        mp = parse_mapping(pb[0]["raw"], len(known))
        one = {template("x] " + u): mp.get(f"L{k + 1}") for k, u in enumerate(p["unfamiliar"])}
        agree = sum(one[t] == book[t] for t in book)
        print(f"\nphrasebook from ONE request: {agree}/{len(book)} entries match the majority phrasebook; "
              f"{pb[0]['input_tokens']} input + {(pb[0]['output_tokens'] or 0) + (pb[0]['thinking_tokens'] or 0)} output tokens")
        cost = pb[0]["input_tokens"]
    else:
        one, cost = book, None
    print("\n######## Final system: one-request phrasebook + compressed batched decide step")
    dec = {i: (a[0], batch_tok[i][0]) for i, a in batch_ans.items()}
    final_system.main(data, res, mapper=phrasebook.mapper_for(one), translate_tokens_total=cost,
                      label="phrasebook(1 request) + compact batched decide", save=False, decide_override=dec)

if __name__ == "__main__":
    main(*sys.argv[1:4])
