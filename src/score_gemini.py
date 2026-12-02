"""Score Gemini: (1) LLM-only and hybrid on the same prompts Qwen/Phi saw; (2) Options A and B on the
jobs the rules + encoder pipeline still left unsure.

Usage: python score_gemini.py <data_dir> <results_dir> <gemini_results.jsonl>
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np

from gemini_prompts import ID_RE
from pipeline import HOST_RE, LABELS, Classifier, NoveltyGate, decide, level, parse, rule, template, warn_error_text
from run_eval import load, metrics

SPLITS = ["test", "test_wording", "test_noisy"]


def rewrite_lines(lines, unfamiliar, mapping, known):
    """Replace every line whose template matches a mapped unfamiliar line with the known message,
    keeping the original timestamp, level, component, host names and IDs."""
    tmap = {}
    for i, ln in enumerate(unfamiliar):
        k = mapping.get(f"L{i + 1}")
        if k:
            tmap[template("x] " + ln)] = known[k - 1]["canonical"]
    out = []
    for ln in lines:
        head, _, body = ln.partition("] ")
        t = template(ln)
        if t in tmap and level(ln) in ("WARN", "ERROR"):
            new = tmap[t]
            hosts = HOST_RE.findall(body) or ["MININT-X000"]
            for h in hosts:
                new = new.replace("{HOST}", h, 1)
            new = new.replace("{HOST}", hosts[0])
            idm = ID_RE.search(body)
            new = new.replace("{ID}", idm.group(0) if idm else "attempt_0_m_000000_0")
            out.append(head + "] " + new)
        else:
            out.append(ln)
    return out


def parse_mapping(raw, n_known):
    m = {}
    try:
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        for x in j.get("mappings", []):
            k = x.get("known")
            if isinstance(k, str) and re.fullmatch(r"K\d+", k) and 1 <= int(k[1:]) <= n_known:
                m[str(x.get("line"))] = int(k[1:])
    except Exception:
        pass
    return m


def main(data, res, gem_file, translated_logits=None):
    G = [json.loads(l) for l in open(gem_file)]
    model = G[0]["model"]
    print(f"{len(G)} Gemini answers from {model}; designs {dict(Counter(g['design'].split('::')[0] for g in G))}")

    # (1) Same prompts as Qwen/Phi -> reuse the existing scorer.
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for g in G:
            if g["design"].startswith("v1::"):
                f.write(json.dumps(dict(g, design=g["design"][4:])) + "\n")
        v1 = f.name
    print("\n######## (1) Same inputs as Qwen/Phi (original simple-classifier pipeline)")
    print(subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "score_llm.py"), res, v1],
                         capture_output=True, text=True).stdout)
    os.rename(f"{res}/llm_scores.json", f"{res}/gemini_v1_scores.json")

    # (2) Options A and B on top of rules + encoder.
    known = json.load(open(f"{res}/known_messages.json"))
    rep = json.load(open(f"{res}/report.json"))
    tau_simple = rep["threshold"]["tau"]
    train = [r for r in load(data, "train") if r["observability"] != "none"]
    val = [r for r in load(data, "val") if r["observability"] != "none"]
    gate = NoveltyGate([r["lines"] for r in train])
    clf = Classifier().fit([parse(r["lines"]) for r in train], [warn_error_text(r["lines"]) for r in train],
                           [r["label"] for r in train], [parse(r["lines"]) for r in val],
                           [warn_error_text(r["lines"]) for r in val], [r["label"] for r in val])
    enc = {e["id"]: e for e in map(json.loads, open(f"{res}/encoder_predictions.jsonl"))
           if e["design"] == "rules_encoder_abstain_novelty"}
    dec = {g["id"]: g for g in G if g["design"] == "decide_v2"}
    reph = {g["id"]: g for g in G if g["design"] == "rephrase"}
    prompts = {p["id"]: p for p in map(json.loads, open(f"{res}/gemini_prompts.jsonl")) if p["design"] == "rephrase"}
    tlog = {}
    if translated_logits:
        from score_encoder import softmax
        er = json.load(open(f"{res}/encoder_report.json"))
        T_enc, tau_enc = er["temperature"], er["tau"]
        tlog = {o["id"]: softmax(np.array([o["logits"]]), T_enc)[0] for o in map(json.loads, open(translated_logits))}

    print("######## (2) Still-unsure jobs after rules + encoder: Options A and B")
    summary = {}
    for split in SPLITS:
        rows = load(data, split)
        names = ["no_llm", "A_gemini_decides", "A_with_agreement_check", "B_rephrase_then_classifier",
                 "B_then_A_with_agreement"] + (["B_rephrase_then_encoder"] if tlog else [])
        designs = {k: [] for k in names}
        toks = Counter()
        mapped_stats = Counter()
        for r in rows:
            e = enc[r["id"]]
            base = e["pred"]
            top2 = sorted(e["proba"], key=e["proba"].get, reverse=True)[:2]
            if base != "DEFER":
                for k in designs:
                    designs[k].append(base)
                continue
            d = dec.get(r["id"])
            a = d["pred"] if d and d["pred"] in LABELS else "DEFER"
            a_chk = a if a in top2 else "DEFER"
            toks["A"] += (d or {}).get("input_tokens") or 0
            b = be = "DEFER"
            g = reph.get(r["id"])
            if g:
                toks["B"] += g.get("input_tokens") or 0
                p = prompts[r["id"]]
                mp = parse_mapping(g["raw"], len(known))
                mapped_stats["lines_total"] += len(p["unfamiliar"])
                mapped_stats["lines_mapped"] += len(mp)
                new = rewrite_lines(r["lines"], p["unfamiliar"], mp, known)
                s = parse(new)
                pr = clf.predict_proba([s], [warn_error_text(new)])[0]
                b = decide(s, pr, tau_simple, n_novel=gate.novel(new))[0]
                if tlog and r["id"] in tlog:
                    pe = tlog[r["id"]]
                    rr = rule(s)
                    be = rr if rr else ("DEFER" if gate.novel(new) else
                                        (LABELS[int(np.argmax(pe))] if pe.max() >= tau_enc else "DEFER"))
                else:
                    be = "DEFER"
            designs["no_llm"].append("DEFER")
            designs["A_gemini_decides"].append(a)
            designs["A_with_agreement_check"].append(a_chk)
            designs["B_rephrase_then_classifier"].append(b)
            designs["B_then_A_with_agreement"].append(b if b != "DEFER" else a_chk)
            if tlog:
                designs["B_rephrase_then_encoder"].append(be)
        out = {k: metrics(rows, v) for k, v in designs.items()}
        for k, v in out.items():
            extra = toks["A"] if k.startswith("A") else toks["B"] if k.startswith("B_r") else toks["A"] + toks["B"] if k.startswith("B_t") else 0
            v["gemini_input_tokens_per_100_jobs"] = extra / len(rows) * 100
        summary[split] = {"designs": out, "rephrase_lines": dict(mapped_stats)}
        print(f"\n== {split}  (rephrase mapped {mapped_stats['lines_mapped']}/{mapped_stats['lines_total']} unfamiliar lines)")
        print(f"{'design':30s} cover  selAcc  macroRec falseAlarm wrong defer  gemini tok/100")
        for k, m in out.items():
            sa = "  -  " if m["selective_accuracy"] is None else f"{m['selective_accuracy']:.3f}"
            print(f"{k:30s} {m['coverage']:.2f}   {sa}   {m['macro_recall']:.3f}    {m['false_alarm_rate_on_normal']:.3f}"
                  f"     {m['wrong_answers']:4d} {m['deferred']:4d}  {m['gemini_input_tokens_per_100_jobs']:>10,.0f}")
    json.dump({"model": model, "splits": summary}, open(f"{res}/gemini_option_scores.json", "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:5])
