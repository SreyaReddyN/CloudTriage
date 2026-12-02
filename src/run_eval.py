"""Train, calibrate, choose the abstention threshold, evaluate, and export LLM prompts.

Usage: python run_eval.py <data_dir> <results_dir>
"""
import json
import random
import sys
from collections import Counter, defaultdict

import numpy as np

from pipeline import LABELS, Classifier, NoveltyGate, decide, parse, rule, warn_error_text
from prompts import est_tokens, evidence_prompt, full_prompt, selected_prompt

TARGET_SELECTIVE_ACC = 0.95  # reliability target used to pick the threshold on validation data
TEST_SPLITS = ["test", "test_wording", "test_noisy"]


def load(d, name):
    return [json.loads(l) for l in open(f"{d}/{name}.jsonl")]


def prep(rows):
    S = [parse(r["lines"]) for r in rows]
    T = [warn_error_text(r["lines"]) for r in rows]
    y = [r["label"] for r in rows]
    return S, T, y


def ece(P, y, bins=10):
    conf = P.max(1)
    correct = np.array([LABELS[i] == t for i, t in zip(P.argmax(1), y)])
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def metrics(all_rows, all_preds):
    """Main metrics use observable cases; traceless faults are reported separately."""
    unobs = [(r, p) for r, p in zip(all_rows, all_preds) if r["observability"] == "none"]
    keep = [(r, p) for r, p in zip(all_rows, all_preds) if r["observability"] != "none"]
    rows, preds = [k[0] for k in keep], [k[1] for k in keep]
    y = [r["label"] for r in rows]
    covered = [p != "DEFER" for p in preds]
    corr = [p == t for p, t in zip(preds, y)]
    out = {
        "n": len(rows),
        "coverage": float(np.mean(covered)),
        "selective_accuracy": float(np.mean([c for c, k in zip(corr, covered) if k])) if any(covered) else None,
        "overall_accuracy_defer_counts_wrong": float(np.mean(corr)),
        "per_class_recall": {},
        "false_alarm_rate_on_normal": None,
        "observable_fault_recall": None,
        "unobservable_fault_recall": None,
        "wrong_answers": int(sum((not c) and k for c, k in zip(corr, covered))),
        "deferred": int(sum(not k for k in covered)),
    }
    for lab in LABELS:
        idx = [i for i, t in enumerate(y) if t == lab]
        out["per_class_recall"][lab] = float(np.mean([corr[i] for i in idx]))
    normal = [i for i, t in enumerate(y) if t == "NORMAL"]
    out["false_alarm_rate_on_normal"] = float(np.mean([preds[i] not in ("NORMAL", "DEFER") for i in normal]))
    obs = [i for i, r in enumerate(rows) if r["observability"] in ("explicit", "ambiguous")]
    out["observable_fault_recall"] = float(np.mean([corr[i] for i in obs]))
    out["unobservable_fault_recall"] = float(np.mean([p == r["label"] for r, p in unobs])) if unobs else None
    out["unobservable_said_normal"] = float(np.mean([p == "NORMAL" for r, p in unobs])) if unobs else None
    out["unobservable_n"] = len(unobs)
    out["macro_recall"] = float(np.mean(list(out["per_class_recall"].values())))
    return out


def confusion(rows, preds):
    cols = LABELS + ["DEFER"]
    m = {t: Counter() for t in LABELS}
    for r, p in zip(rows, preds):
        m[r["label"]][p] += 1
    return {t: [m[t][c] for c in cols] for t in LABELS}, cols


FINAL = "hybrid_abstain_novelty"


def run_designs(S, P, N, tau):
    designs = {
        "rules_only": [rule(s) or "DEFER" for s in S],
        "classifier_only": [LABELS[int(np.argmax(p))] for p in P],
        "rules_plus_classifier": [decide(s, p, 0.0)[0] for s, p in zip(S, P)],
        "hybrid_abstain": [decide(s, p, tau)[0] for s, p in zip(S, P)],
        FINAL: [decide(s, p, tau, n_novel=n)[0] for s, p, n in zip(S, P, N)],
    }
    sources = [decide(s, p, tau, n_novel=n)[1] for s, p, n in zip(S, P, N)]
    return designs, sources


def wilson_lower(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def choose_tau(S, P, y, N):
    for tau in np.round(np.arange(0.30, 1.0, 0.01), 2):
        preds = [decide(s, p, tau, n_novel=n)[0] for s, p, n in zip(S, P, N)]
        cov = [p == t for p, t in zip(preds, y) if p != "DEFER"]
        if not cov:
            continue
        acc = float(np.mean(cov))
        # Conservative: the Wilson 95% lower bound must clear the target, not just the point estimate.
        if wilson_lower(sum(cov), len(cov)) >= TARGET_SELECTIVE_ACC:
            return float(tau), acc, len(cov) / len(preds)
    return 0.99, None, None


def main(data, res):
    rng = random.Random(7)
    # Fit and calibrate on observable cases only: a fault with no trace in the log
    # cannot be learned from the log, and including it teaches the model that clean logs are uncertain.
    train = [r for r in load(data, "train") if r["observability"] != "none"]
    val = [r for r in load(data, "val") if r["observability"] != "none"]
    gate = NoveltyGate([r["lines"] for r in train])
    Str, Ttr, ytr = prep(train)
    Sv, Tv, yv = prep(val)
    clf = Classifier().fit(Str, Ttr, ytr, Sv, Tv, yv)
    Pv = clf.predict_proba(Sv, Tv)
    tau, val_acc, val_cov = choose_tau(Sv, Pv, yv, [gate.novel(r["lines"]) for r in val])
    report = {"threshold": {"tau": tau, "target_selective_accuracy": TARGET_SELECTIVE_ACC,
                            "val_selective_accuracy": val_acc, "val_coverage": val_cov},
              "splits": {}}
    llm_jobs = []

    for split in TEST_SPLITS:
        rows = load(data, split)
        S, T, y = prep(rows)
        P = clf.predict_proba(S, T)
        N = [gate.novel(r["lines"]) for r in rows]
        designs, sources = run_designs(S, P, N, tau)
        om = [i for i, r in enumerate(rows) if r["observability"] != "none"]
        rep = {"classifier_ece": ece(P[om], [y[i] for i in om]), "designs": {}, "layer_share": dict(Counter(sources))}
        for name, preds in designs.items():
            rep["designs"][name] = metrics(rows, preds)
        cm, cols = confusion(rows, designs[FINAL])
        rep["hybrid_confusion"] = {"columns": cols, "rows": cm}

        # Threshold sweep: reliability vs LLM token cost if deferred cases go to the LLM.
        ev_tok = np.array([est_tokens(evidence_prompt(r["lines"])) for r in rows])
        full_tok = np.array([est_tokens(full_prompt(r["lines"])) for r in rows])
        sel_tok = np.array([est_tokens(selected_prompt(r["lines"])) for r in rows])
        rep["mean_est_tokens"] = {"full": float(full_tok.mean()), "selected": float(sel_tok.mean()),
                                  "evidence": float(ev_tok.mean())}
        sweep = []
        for t in np.round(np.arange(0.30, 1.0, 0.05).tolist() + [0.99], 2):
            preds, srcs = zip(*[decide(s, p, t, n_novel=n) for s, p, n in zip(S, P, N)])
            d = np.array([p == "DEFER" for p in preds])
            obs = np.array([r["observability"] != "none" for r in rows])
            cov_acc = np.mean([p == yy for p, yy, o in zip(preds, y, obs) if p != "DEFER" and o]) if (~d & obs).any() else None
            sweep.append({"tau": float(t), "coverage": float(1 - d.mean()),
                          "selective_accuracy": None if cov_acc is None else float(cov_acc),
                          "est_llm_tokens_per_100": float(ev_tok[d].sum() / len(rows) * 100)})
        rep["sweep"] = sweep
        rep["est_llm_tokens_per_100_all_full"] = float(full_tok.mean() * 100)
        report["splits"][split] = rep

        # Export prompts for Colab.
        for r, pred, s in zip(rows, designs[FINAL], sources):
            if pred == "DEFER":
                llm_jobs.append({"id": r["id"], "split": split, "label": r["label"], "design": "hybrid_deferred",
                                 "prompt": evidence_prompt(r["lines"])})
        if split == "test":
            sub = []
            for lab in LABELS:
                sub += rng.sample([r for r in rows if r["label"] == lab and r["observability"] != "none"], 50)
            for r in sub:
                for design, fn in [("llm_only_full", full_prompt), ("llm_only_selected", selected_prompt),
                                   ("llm_only_evidence", evidence_prompt)]:
                    llm_jobs.append({"id": r["id"], "split": split, "label": r["label"], "design": design,
                                     "prompt": fn(r["lines"])})
            report["llm_subset_ids"] = [r["id"] for r in sub]

    # Pipeline predictions for every test case (needed to merge LLM answers later).
    preds_out = []
    for split in TEST_SPLITS:
        rows = load(data, split)
        S, T, _ = prep(rows)
        P = clf.predict_proba(S, T)
        for r, s, p in zip(rows, S, P):
            n = gate.novel(r["lines"])
            pred, src = decide(s, p, tau, n_novel=n)
            preds_out.append({"id": r["id"], "split": split, "label": r["label"], "observability": r["observability"],
                              "pipeline_pred": pred, "source": src, "novel_alert_lines": n,
                              "proba": {l: round(float(x), 4) for l, x in zip(LABELS, p)}})
    with open(f"{res}/pipeline_predictions.jsonl", "w") as f:
        for p in preds_out:
            f.write(json.dumps(p) + "\n")
    with open(f"{res}/llm_prompts.jsonl", "w") as f:
        for j in llm_jobs:
            f.write(json.dumps(j) + "\n")
    report["llm_prompt_counts"] = dict(Counter(j["design"] for j in llm_jobs))
    json.dump(report, open(f"{res}/report.json", "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("threshold", "llm_prompt_counts")}, indent=2))
    for split, rep in report["splits"].items():
        print(f"\n== {split}  (classifier ECE {rep['classifier_ece']:.3f}; layers {rep['layer_share']})")
        print("(main metrics on observable cases; unobsNormal = share of traceless faults labeled NORMAL)")
        print(f"{'design':26s} cover  selAcc  overall macroRec falseAlarm obsRec unobsNormal wrong defer")
        for name, m in rep["designs"].items():
            sa = m["selective_accuracy"]
            print(f"{name:26s} {m['coverage']:.2f}   {sa if sa is None else round(sa, 3)!s:6s}  "
                  f"{m['overall_accuracy_defer_counts_wrong']:.3f}  {m['macro_recall']:.3f}    "
                  f"{m['false_alarm_rate_on_normal']:.3f}      {m['observable_fault_recall']:.3f}  "
                  f"{m['unobservable_said_normal']:.3f}       {m['wrong_answers']:4d} {m['deferred']:4d}")
        print("mean est tokens:", {k: round(v) for k, v in rep["mean_est_tokens"].items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
