"""Merge Colab LLM results with pipeline predictions and score every design.

Usage: python score_llm.py <results_dir> llm_results_qwen.jsonl [llm_results_phi.jsonl ...]

Designs compared (main metrics on observable cases):
  llm_only_full / llm_only_selected / llm_only_evidence   LLM answers every job (200-job subset)
  pipeline_no_llm     rules + classifier; deferred jobs stay unanswered
  hybrid              rules + classifier; deferred jobs answered by the LLM
                      (INSUFFICIENT_EVIDENCE or unparseable -> still deferred)
"""
import json
import sys
from collections import defaultdict

import numpy as np

LABELS = ["NORMAL", "DISK_FULL", "MACHINE_DOWN", "NETWORK_DISCONNECTION"]


def score(items):
    """items: list of (true_label, pred, observability, tokens). pred may be DEFER."""
    obs = [i for i in items if i[2] != "none"]
    unobs = [i for i in items if i[2] == "none"]
    ans = [i for i in obs if i[1] in LABELS]
    out = {
        "n_observable": len(obs),
        "coverage": len(ans) / len(obs) if obs else None,
        "selective_accuracy": float(np.mean([t == p for t, p, *_ in ans])) if ans else None,
        "overall_accuracy": float(np.mean([t == p for t, p, *_ in obs])) if obs else None,
        "per_class_recall": {l: float(np.mean([p == l for t, p, *_ in obs if t == l])) for l in LABELS
                             if any(t == l for t, *_ in obs)},
        "false_alarm_rate": float(np.mean([p in LABELS[1:] for t, p, *_ in obs if t == "NORMAL"])),
        "wrong_answers": sum(1 for t, p, *_ in ans if t != p),
        "unobservable_said_normal": float(np.mean([p == "NORMAL" for _, p, *_ in unobs])) if unobs else None,
        "llm_tokens_per_100_jobs": float(sum(i[3] for i in items) / len(items) * 100),
    }
    out["macro_recall"] = float(np.mean(list(out["per_class_recall"].values())))
    return out


def main(res, files):
    pipe = {p["id"]: p for p in map(json.loads, open(f"{res}/pipeline_predictions.jsonl"))}
    report = json.load(open(f"{res}/report.json"))
    subset = set(report["llm_subset_ids"])
    summary = {}
    for fn in files:
        llm = [json.loads(l) for l in open(fn)]
        model = llm[0]["model"]
        by = defaultdict(dict)
        for r in llm:
            by[r["design"]][r["id"]] = r
        m = {}
        # LLM-only designs on the subset
        for d in ("llm_only_full", "llm_only_selected", "llm_only_evidence"):
            items = []
            for i in subset:
                r = by[d].get(i)
                pred = r["pred"] if r and r["pred"] in LABELS else "DEFER"
                items.append((pipe[i]["label"], pred, pipe[i]["observability"], r["input_tokens"] if r else 0))
            m[d] = {"subset": score(items),
                    "median_latency_s": float(np.median([by[d][i]["latency_s"] for i in subset if i in by[d]]))}
        # Hybrid on full test splits, and on the same subset for a like-for-like comparison
        for scope in ("test", "test_wording", "test_noisy", "subset"):
            ids = subset if scope == "subset" else [i for i, p in pipe.items() if p["split"] == scope]
            no_llm, hyb = [], []
            for i in ids:
                p = pipe[i]
                no_llm.append((p["label"], p["pipeline_pred"], p["observability"], 0))
                if p["pipeline_pred"] != "DEFER":
                    hyb.append((p["label"], p["pipeline_pred"], p["observability"], 0))
                else:
                    r = by["hybrid_deferred"].get(i)
                    pred = r["pred"] if r and r["pred"] in LABELS else "DEFER"
                    hyb.append((p["label"], pred, p["observability"], r["input_tokens"] if r else 0))
            m[f"pipeline_no_llm::{scope}"] = score(no_llm)
            m[f"hybrid::{scope}"] = score(hyb)
        lat = [r["latency_s"] for r in by["hybrid_deferred"].values()]
        m["hybrid_deferred_median_latency_s"] = float(np.median(lat)) if lat else None
        m["unparseable_rate"] = float(np.mean([r["pred"] == "UNPARSEABLE" for r in llm]))
        summary[model] = m

    json.dump(summary, open(f"{res}/llm_scores.json", "w"), indent=2)
    for model, m in summary.items():
        print(f"\n===== {model}   (unparseable {m['unparseable_rate']:.1%})")
        print(f"{'design':34s} cover selAcc overall macroRec falseAlarm wrong tokens/100")
        for k, v in m.items():
            s = v.get("subset", v) if isinstance(v, dict) else None
            if not s or "coverage" not in s:
                continue
            sa = "  -  " if s["selective_accuracy"] is None else f"{s['selective_accuracy']:.3f}"
            print(f"{k:34s} {s['coverage']:.2f}  {sa}  {s['overall_accuracy']:.3f}   {s['macro_recall']:.3f}    "
                  f"{s['false_alarm_rate']:.3f}     {s['wrong_answers']:4d} {s['llm_tokens_per_100_jobs']:>10,.0f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
