"""Score the rules + fine-tuned encoder pipeline from Colab logits, and export prompts for still-unsure jobs.

Usage: python score_encoder.py <data_dir> <results_dir> <encoder_logits.jsonl>

Steps (all decisions use validation data only):
  1. temperature-scale the encoder's logits on validation so probabilities are calibrated
  2. choose the confidence threshold with the same conservative rule as before
     (Wilson 95% lower bound of validation accuracy >= 95%)
  3. evaluate rules -> encoder -> defer, with and without the novelty gate, on every test set
  4. write the jobs that remain unsure, as evidence prompts, for the LLM step
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from pipeline import LABELS, NoveltyGate, parse, rule
from prompts import evidence_prompt
from run_eval import TARGET_SELECTIVE_ACC, ece, load, metrics, wilson_lower

TEST_SPLITS = ["test", "test_wording", "test_noisy"]


def softmax(z, T=1.0):
    z = np.asarray(z) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    yi = np.array([LABELS.index(t) for t in y])
    nll = lambda T: -np.mean(np.log(softmax(logits, T)[np.arange(len(yi)), yi] + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def decide(summary, p, tau, n_novel, use_novelty):
    r = rule(summary)
    if r:
        return r, "rule"
    if use_novelty and n_novel > 0:
        return "DEFER", "novel"
    i = int(np.argmax(p))
    return (LABELS[i], "encoder") if p[i] >= tau else ("DEFER", "defer")


def main(data, res, logits_file):
    enc = {o["id"]: o for o in map(json.loads, open(logits_file))}
    train = [r for r in load(data, "train") if r["observability"] != "none"]
    gate = NoveltyGate([r["lines"] for r in train])
    report = {"model": next(iter(enc.values()))["model"], "gpu": next(iter(enc.values()))["gpu"]}

    val = [r for r in load(data, "val") if r["observability"] != "none"]
    Lv = np.array([enc[r["id"]]["logits"] for r in val])
    yv = [r["label"] for r in val]
    T = fit_temperature(Lv, yv)
    Pv = softmax(Lv, T)
    Sv = [parse(r["lines"]) for r in val]
    Nv = [gate.novel(r["lines"]) for r in val]
    tau = 0.99
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        preds = [decide(s, p, t, n, True)[0] for s, p, n in zip(Sv, Pv, Nv)]
        ok = [p == y for p, y in zip(preds, yv) if p != "DEFER"]
        if ok and wilson_lower(sum(ok), len(ok)) >= TARGET_SELECTIVE_ACC:
            tau = float(t)
            break
    report.update({"temperature": T, "tau": tau, "val_accuracy_argmax": float(np.mean(
        [LABELS[i] == y for i, y in zip(Pv.argmax(1), yv)]))})

    prompts, preds_out, report["splits"] = [], [], {}
    for split in TEST_SPLITS:
        rows = load(data, split)
        P = softmax(np.array([enc[r["id"]]["logits"] for r in rows]), T)
        S = [parse(r["lines"]) for r in rows]
        N = [gate.novel(r["lines"]) for r in rows]
        y = [r["label"] for r in rows]
        designs = {
            "encoder_only": [LABELS[int(np.argmax(p))] for p in P],
            "rules_encoder_abstain": [decide(s, p, tau, n, False)[0] for s, p, n in zip(S, P, N)],
            "rules_encoder_abstain_novelty": [decide(s, p, tau, n, True)[0] for s, p, n in zip(S, P, N)],
        }
        om = [i for i, r in enumerate(rows) if r["observability"] != "none"]
        rep = {"encoder_ece": ece(P[om], [y[i] for i in om]), "designs": {k: metrics(rows, v) for k, v in designs.items()},
               "median_encoder_latency_s": float(np.median([enc[r["id"]]["latency_s"] for r in rows])),
               "median_encoder_input_tokens": float(np.median([enc[r["id"]]["input_tokens"] for r in rows]))}
        report["splits"][split] = rep
        for name in ("rules_encoder_abstain", "rules_encoder_abstain_novelty"):
            for r, pred, p in zip(rows, designs[name], P):
                preds_out.append({"id": r["id"], "split": split, "design": name, "label": r["label"],
                                  "observability": r["observability"], "pred": pred,
                                  "proba": {l: round(float(x), 4) for l, x in zip(LABELS, p)}})
                if pred == "DEFER":
                    prompts.append({"id": r["id"], "split": split, "label": r["label"],
                                    "design": f"deferred::{name}", "prompt": evidence_prompt(r["lines"])})

    json.dump(report, open(f"{res}/encoder_report.json", "w"), indent=2)
    with open(f"{res}/encoder_predictions.jsonl", "w") as f:
        for p in preds_out:
            f.write(json.dumps(p) + "\n")
    with open(f"{res}/encoder_deferred_prompts.jsonl", "w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")

    print(f"model {report['model']} on {report['gpu']}; temperature {T:.2f}; threshold {tau}; "
          f"val accuracy {report['val_accuracy_argmax']:.3f}")
    for split, rep in report["splits"].items():
        print(f"\n== {split}  (encoder ECE {rep['encoder_ece']:.3f}, median latency {rep['median_encoder_latency_s'] * 1000:.1f} ms)")
        print(f"{'design':32s} cover  selAcc  macroRec falseAlarm wrong defer")
        for k, m in rep["designs"].items():
            sa = "  -  " if m["selective_accuracy"] is None else f"{m['selective_accuracy']:.3f}"
            print(f"{k:32s} {m['coverage']:.2f}   {sa}   {m['macro_recall']:.3f}    {m['false_alarm_rate_on_normal']:.3f}"
                  f"     {m['wrong_answers']:4d} {m['deferred']:4d}")
    print("\nstill-unsure prompts written:", len(prompts))


if __name__ == "__main__":
    main(*sys.argv[1:4])
