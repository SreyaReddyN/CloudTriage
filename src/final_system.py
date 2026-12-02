"""Final recommended system, evaluated end to end.

  1. rules on the original log
  2. fine-tuned encoder, stricter threshold (chosen on validation: Wilson lower bound >= 97%), novelty gate
  3. still unsure + unfamiliar lines -> Gemini translates -> rules + simple classifier on the translated log
  4. still unsure -> Gemini decides, accepted only if it is one of the encoder's top-2 labels
  5. otherwise "Unsure" (shown with the top-2 likely causes)
Jobs that the stricter encoder defers but Gemini never saw (they were not deferred when prompts were built)
stay "Unsure" - a conservative choice.
Usage: python final_system.py <data_dir> <results_dir>
"""
import json, sys
from collections import Counter
import numpy as np
from pipeline import LABELS, Classifier, NoveltyGate, decide, parse, rule, warn_error_text
from run_eval import load, metrics, wilson_lower
from score_encoder import softmax, fit_temperature
from score_gemini import parse_mapping, rewrite_lines

def main(data, res, target=0.97, mapper=None, translate_tokens_total=None, label="per-job Gemini translation", save=True, decide_override=None):
    enc = {o["id"]: o for o in map(json.loads, open(f"{res}/encoder_logits_run2.jsonl"))}
    tr = [r for r in load(data, "train") if r["observability"] != "none"]
    va = [r for r in load(data, "val") if r["observability"] != "none"]
    gate = NoveltyGate([r["lines"] for r in tr])
    T = fit_temperature(np.array([enc[r["id"]]["logits"] for r in va]), [r["label"] for r in va])
    Pv = softmax(np.array([enc[r["id"]]["logits"] for r in va]), T)
    Sv = [parse(r["lines"]) for r in va]
    tau = 0.99
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        ok = []
        for s, p, r in zip(Sv, Pv, va):
            rr = rule(s)
            pred = rr if rr else ("DEFER" if gate.novel(r["lines"]) else (LABELS[int(p.argmax())] if p.max() >= t else "DEFER"))
            if pred != "DEFER": ok.append(pred == r["label"])
        if ok and wilson_lower(sum(ok), len(ok)) >= target:
            tau = float(t); break
    clf = Classifier().fit([parse(r["lines"]) for r in tr], [warn_error_text(r["lines"]) for r in tr], [r["label"] for r in tr],
                           Sv, [warn_error_text(r["lines"]) for r in va], [r["label"] for r in va])
    tau_simple = json.load(open(f"{res}/report.json"))["threshold"]["tau"]
    known = json.load(open(f"{res}/known_messages.json"))
    G = [json.loads(l) for l in open(f"{res}/gemini_results.jsonl")]
    dec = {g["id"]: g for g in G if g["design"] == "decide_v2"}
    reph = {g["id"]: g for g in G if g["design"] == "rephrase"}
    prom = {p["id"]: p for p in map(json.loads, open(f"{res}/gemini_prompts.jsonl")) if p["design"] == "rephrase"}
    print(f"[{label}] encoder temperature {T:.2f}; stricter threshold {tau} (target {target:.0%} lower bound on validation)")
    out = {}
    for split in ("test", "test_wording", "test_noisy"):
        rows = load(data, split); preds = []; stage = Counter(); tok = 0
        for r in rows:
            s = parse(r["lines"]); p = softmax(np.array([enc[r["id"]]["logits"]]), T)[0]
            top2 = [LABELS[i] for i in np.argsort(-p)[:2]]
            rr = rule(s)
            if rr: preds.append(rr); stage["1 rules"] += 1; continue
            if not gate.novel(r["lines"]) and p.max() >= tau:
                preds.append(LABELS[int(p.argmax())]); stage["2 encoder"] += 1; continue
            pred = "DEFER"
            g = reph.get(r["id"])
            if g:
                if mapper is None:
                    tok += g.get("input_tokens") or 0
                    mp = parse_mapping(g["raw"], len(known))
                else:
                    mp = mapper(prom[r["id"]]["unfamiliar"])
                new = rewrite_lines(r["lines"], prom[r["id"]]["unfamiliar"], mp, known)
                sn = parse(new)
                pred = decide(sn, clf.predict_proba([sn], [warn_error_text(new)])[0], tau_simple, n_novel=gate.novel(new))[0]
                if pred != "DEFER": stage["3 Gemini translates + classifier"] += 1
            src_dec = decide_override if decide_override is not None else {k: (v["pred"], v.get("input_tokens") or 0) for k, v in dec.items()}
            if pred == "DEFER" and r["id"] in src_dec:
                a, t_in = src_dec[r["id"]]
                tok += t_in
                if a in top2: pred = a; stage["4 Gemini decides (agreed)"] += 1
            if pred == "DEFER": stage["5 unsure"] += 1
            preds.append(pred)
        if translate_tokens_total is not None and split == "test_wording":
            tok += translate_tokens_total          # one-off phrasebook translation, charged to the set that needed it
        m = metrics(rows, preds); m["gemini_tokens_per_100_jobs"] = tok / len(rows) * 100; m["stages"] = dict(stage)
        out[split] = m
        print(f"\n== {split}: answered {m['coverage']:.1%} | accuracy when answering {m['selective_accuracy']:.1%} | wrong {m['wrong_answers']} "
              f"| false alarms {m['false_alarm_rate_on_normal']:.1%} | Gemini tokens/100 jobs {m['gemini_tokens_per_100_jobs']:,.0f}")
        print("   per-class recall", {k[:7]: round(v, 2) for k, v in m["per_class_recall"].items()}, "| traceless faults said NORMAL", m["unobservable_said_normal"])
        print("   decided at stage:", dict(sorted(stage.items())))
    if save:
        json.dump({"tau_encoder": tau, "temperature": T, "splits": out}, open(f"{res}/final_system.json", "w"), indent=2)
    return out

if __name__ == "__main__":
    main(*sys.argv[1:3])
