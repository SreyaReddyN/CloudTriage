"""CloudTriage v1: one entry point that diagnoses a job and explains itself.

    result = system.triage(job_id, log_lines)

returns a dict with:
    label        NORMAL / DISK_FULL / MACHINE_DOWN / NETWORK_DISCONNECTION, or UNSURE
    stage        which step decided: rules, encoder, phrasebook+classifier, gemini_decides, unsure
    confidence   probability behind the answer (rules = 1.0)
    evidence     [(line number, line text), ...] the log lines the answer rests on
    gemini_input_tokens   LLM input tokens spent on this job
    lead_report  for UNSURE: possible causes, signals, key lines, deciding check, checklist

The two model-backed parts are pluggable:
    encoder(job_id, text) -> probabilities over LABELS      (fine-tuned RoBERTa)
    gemini_decide(job_id, prompt) -> (label, quote, input_tokens)
    gemini_translate(unfamiliar_lines) -> {"L1": known index or None, ...}, input_tokens
For evaluation they REPLAY saved Colab/Gemini outputs, so results are reproducible offline;
GeminiLive shows the same interface calling the real API.

Usage (evaluate v1 on all test sets):  python triage.py <data_dir> <results_dir>
"""
import json
import re
import sys
from collections import Counter

import numpy as np

from pipeline import EVENT_RE, LABELS, Classifier, NoveltyGate, decide, level, parse, rule, template, warn_error_text
from prompts import INSTRUCTION, evidence_prompt
from score_gemini import parse_mapping, rewrite_lines
from leads import BENIGN
import leads

# Which parsed events support which label (used to pick evidence lines for model answers).
SUPPORT = {
    "DISK_FULL": ["disk_explicit", "spill_fail", "disk_warn"],
    "MACHINE_DOWN": ["node_lost_explicit", "timeout", "killed", "reset", "task_failed"],
    "NETWORK_DISCONNECTION": ["net_explicit", "refused", "fetch_fail", "reset", "timeout"],
    "NORMAL": ["retry_ok", "app_error"],
}
EXPLICIT = {"DISK_FULL": "disk_explicit", "MACHINE_DOWN": "node_lost_explicit", "NETWORK_DISCONNECTION": "net_explicit"}


def evidence_for(lines, label, max_lines=2):
    """Lines that support `label`: explicit clue first, then typical symptoms. Line numbers are 1-based."""
    strip = lambda i, ln: (i + 1, ln.split("] ", 1)[-1])
    if label == "NORMAL":
        # proof of health: an application error (not infrastructure) or a recovery, plus how the job ended
        app = [strip(i, ln) for i, ln in enumerate(lines) if EVENT_RE["app_error"].search(ln)][:1]
        rec = [strip(i, ln) for i, ln in enumerate(lines) if "Retry succeeded" in ln][:1]
        end = [strip(i, ln) for i, ln in enumerate(lines) if "completed with state" in ln][-1:]
        return (app or rec)[:1] + end
    keys = SUPPORT.get(label, [])
    hits = []
    for rank, key in enumerate(keys):
        for i, ln in enumerate(lines):
            if EVENT_RE[key].search(ln) and not (label != "NORMAL" and BENIGN.search(ln)):
                hits.append((rank, i, ln))
                break
    hits.sort()
    if hits:
        return [strip(i, ln) for _, i, ln in hits[:max_lines]]
    # fallback: the first warning/error that is not routine noise
    return [strip(i, ln) for i, ln in enumerate(lines) if level(ln) in ("WARN", "ERROR") and not BENIGN.search(ln)][:1]


def locate_quote(lines, quote, label):
    """Find the log line an LLM quoted. If it quoted our summary rather than the log, fall back to the
    lines that support its label, so every answer points at real log lines."""
    if quote:
        q = re.sub(r"\s+", " ", quote.strip()).lower()
        for i, ln in enumerate(lines):
            if len(q) >= 12 and q[:40] in ln.lower():
                return [(i + 1, ln.split("] ", 1)[-1])]
    return evidence_for(lines, label)


class Phrasebook:
    """Translation memory: each unfamiliar message type is translated once, then looked up."""
    def __init__(self, known, translate_fn, entries=None):
        self.known, self.translate_fn = known, translate_fn
        self.entries = dict(entries or {})   # template -> known index (1-based) or None ("no match")
        self.tokens_spent = 0

    def mapping(self, unfamiliar):
        new = [u for u in unfamiliar if template("x] " + u) not in self.entries]
        if new:
            mp, tok = self.translate_fn(new)
            self.tokens_spent += tok
            for k, u in enumerate(new):
                self.entries[template("x] " + u)] = mp.get(f"L{k + 1}")
        return {f"L{k + 1}": self.entries[template("x] " + u)] for k, u in enumerate(unfamiliar)
                if self.entries.get(template("x] " + u))}


class TriageSystem:
    def __init__(self, train_rows, val_rows, encoder, encoder_T, encoder_tau, simple_tau,
                 known, phrasebook, gemini_decide):
        self.gate = NoveltyGate([r["lines"] for r in train_rows])
        self.clf = Classifier().fit([parse(r["lines"]) for r in train_rows], [warn_error_text(r["lines"]) for r in train_rows],
                                    [r["label"] for r in train_rows], [parse(r["lines"]) for r in val_rows],
                                    [warn_error_text(r["lines"]) for r in val_rows], [r["label"] for r in val_rows])
        self.encoder, self.T, self.tau, self.simple_tau = encoder, encoder_T, encoder_tau, simple_tau
        self.known, self.phrasebook, self.gemini_decide = known, phrasebook, gemini_decide

    def triage(self, job_id, lines, job_record=None):
        s = parse(lines)
        out = {"id": job_id, "gemini_input_tokens": 0}
        # 1. rules
        r = rule(s)
        if r:
            ev = [(i + 1, ln.split("] ", 1)[-1]) for i, ln in enumerate(lines) if EVENT_RE[EXPLICIT[r]].search(ln)][:1]
            return {**out, "label": r, "stage": "rules", "confidence": 1.0, "evidence": ev}
        # 2. encoder
        text = evidence_prompt(lines).replace(INSTRUCTION, "").replace("STRUCTURED EVIDENCE:\n", "").strip()
        p = self.encoder(job_id, text, self.T)
        top2 = [LABELS[i] for i in np.argsort(-p)[:2]]
        novel = self.gate.novel(lines)
        if not novel and p.max() >= self.tau:
            lab = LABELS[int(p.argmax())]
            return {**out, "label": lab, "stage": "encoder", "confidence": round(float(p.max()), 3),
                    "evidence": evidence_for(lines, lab)}
        # 3. phrasebook translation -> rules + simple classifier
        if novel:
            unf, seen = [], set()
            for ln in lines:
                if level(ln) in ("WARN", "ERROR") and template(ln) not in self.gate.known and template(ln) not in seen:
                    seen.add(template(ln)); unf.append(ln.split("] ", 1)[-1])
            unf = unf[:12]
            new = rewrite_lines(lines, unf, self.phrasebook.mapping(unf), self.known)
            sn = parse(new)
            pr = self.clf.predict_proba([sn], [warn_error_text(new)])[0]
            lab, src = decide(sn, pr, self.simple_tau, n_novel=self.gate.novel(new))
            if lab != "DEFER":
                conf = 1.0 if src == "rule" else round(float(pr.max()), 3)
                ev = evidence_for(new, lab)
                ev = [(n, lines[n - 1].split("] ", 1)[-1]) for n, _ in ev]   # show the ORIGINAL wording
                return {**out, "label": lab, "stage": "phrasebook+" + ("rules" if src == "rule" else "classifier"),
                        "confidence": conf, "evidence": ev}
        # 4. Gemini decides, accepted only if it is one of the encoder's top-2
        g = self.gemini_decide(job_id, evidence_prompt(lines))
        if g:
            lab, quote, tok = g
            out["gemini_input_tokens"] += tok
            if lab in top2:
                return {**out, "label": lab, "stage": "gemini_decides", "confidence": None,
                        "evidence": locate_quote(lines, quote, lab)}
        # 5. unsure -> lead report
        report, ranked = leads.report(job_record or {"id": job_id, "lines": lines}, p, self.gate)
        return {**out, "label": "UNSURE", "stage": "unsure", "confidence": None, "evidence": [],
                "likely_causes": ranked, "lead_report": report}


# ------------------------------------------------------------------ replay backends (evaluation)
class ReplayEncoder:
    def __init__(self, logits_file):
        self.logits = {o["id"]: np.array(o["logits"]) for o in map(json.loads, open(logits_file))}

    def __call__(self, job_id, text, T):
        z = self.logits[job_id] / T
        e = np.exp(z - z.max())
        return e / e.sum()


class ReplayGemini:
    """Replays the saved Gemini answers (decide_v2 prompts) and the one-request phrasebook."""
    def __init__(self, results_file, compact_results_file, compact_prompts_file, known):
        self.dec = {g["id"]: g for g in map(json.loads, open(results_file)) if g["design"] == "decide_v2"}
        R = [json.loads(l) for l in open(compact_results_file)]
        pb = [r for r in R if r["design"] == "phrasebook_once"][0]
        prompt = json.loads(open(compact_prompts_file).read().splitlines()[-1])
        mp = parse_mapping(pb["raw"], len(known))
        self.translations = {template("x] " + u): mp.get(f"L{k + 1}") for k, u in enumerate(prompt["unfamiliar"])}
        self.pb_tokens = pb["input_tokens"]
        self.pb_charged = False

    def decide(self, job_id, prompt):
        g = self.dec.get(job_id)
        if not g:
            return None
        quote = None
        m = re.search(r'"evidence"\s*:\s*"([^"]*)"', g.get("raw") or "")
        if m:
            quote = m.group(1)
        return g["pred"], quote, g.get("input_tokens") or 0

    def translate(self, unfamiliar):
        tok = 0 if self.pb_charged else self.pb_tokens     # the whole phrasebook was one request
        self.pb_charged = True
        return {f"L{k + 1}": self.translations.get(template("x] " + u)) for k, u in enumerate(unfamiliar)}, tok


class GeminiLive:
    """Same interface, calling Gemini on Vertex AI (requires google-genai and Google Cloud credentials)."""
    def __init__(self, project, model="gemini-3.8-flash", known=None):
        from google import genai
        from google.genai import types
        self.client, self.types, self.model, self.known = genai.Client(vertexai=True, project=project, location="global"), types, model, known

    def _call(self, prompt):
        cfg = self.types.GenerateContentConfig(temperature=0, max_output_tokens=2048,
                                               thinking_config=self.types.ThinkingConfig(thinking_level="low"))
        r = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        return r.text or "", getattr(r.usage_metadata, "prompt_token_count", 0)

    def decide(self, job_id, prompt):
        text, tok = self._call(prompt)
        m = re.search(r'"label"\s*:\s*"([A-Z_]+)"', text)
        q = re.search(r'"evidence"\s*:\s*"([^"]*)"', text)
        return (m.group(1) if m else "UNPARSEABLE"), (q.group(1) if q else None), tok

    def translate(self, unfamiliar):
        from gemini_prompts import rephrase_prompt
        text, tok = self._call(rephrase_prompt(self.known, unfamiliar))
        return parse_mapping(text, len(self.known)), tok


# ------------------------------------------------------------------ evaluation
def build_system(data, res):
    from run_eval import load
    from score_encoder import fit_temperature, softmax
    from run_eval import wilson_lower
    train = [r for r in load(data, "train") if r["observability"] != "none"]
    val = [r for r in load(data, "val") if r["observability"] != "none"]
    known = json.load(open(f"{res}/known_messages.json"))
    enc = ReplayEncoder(f"{res}/encoder_logits_run2.jsonl")
    T = fit_temperature(np.array([enc.logits[r["id"]] for r in val]), [r["label"] for r in val])
    gate = NoveltyGate([r["lines"] for r in train])
    # stricter encoder threshold: Wilson 95% lower bound of validation accuracy >= 97%
    tau = 0.99
    for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
        ok = []
        for r in val:
            p = enc(r["id"], None, T); rr = rule(parse(r["lines"]))
            pred = rr if rr else ("DEFER" if gate.novel(r["lines"]) else (LABELS[int(p.argmax())] if p.max() >= t else "DEFER"))
            if pred != "DEFER":
                ok.append(pred == r["label"])
        if ok and wilson_lower(sum(ok), len(ok)) >= 0.97:
            tau = float(t); break
    gem = ReplayGemini(f"{res}/gemini_results.jsonl", f"{res}/compact_results.jsonl", f"{res}/compact_prompts.jsonl", known)
    pbook = Phrasebook(known, gem.translate)
    simple_tau = json.load(open(f"{res}/report.json"))["threshold"]["tau"]
    return TriageSystem(train, val, enc, T, tau, simple_tau, known, pbook, gem.decide), {"temperature": T, "encoder_tau": tau,
                                                                                         "simple_tau": simple_tau}


def main(data, res):
    from run_eval import load, metrics
    system, cfg = build_system(data, res)
    print(f"encoder temperature {cfg['temperature']:.2f}, encoder threshold {cfg['encoder_tau']}, simple threshold {cfg['simple_tau']}")
    summary, examples = {"config": cfg, "splits": {}}, {}
    for split in ("test", "test_wording", "test_noisy"):
        rows = load(data, split)
        res_rows = [system.triage(r["id"], r["lines"], r) for r in rows]
        preds = [x["label"] if x["label"] != "UNSURE" else "DEFER" for x in res_rows]
        m = metrics(rows, preds)
        m["stages"] = dict(Counter(x["stage"] for x in res_rows))
        m["gemini_input_tokens_per_100_jobs"] = sum(x["gemini_input_tokens"] for x in res_rows) / len(rows) * 100
        answered = [x for x in res_rows if x["label"] != "UNSURE"]
        m["answers_with_evidence_line"] = sum(bool(x["evidence"]) and x["evidence"][0][0] is not None for x in answered) / len(answered)
        uns = [(x, r) for x, r in zip(res_rows, rows) if x["label"] == "UNSURE" and r["observability"] != "none"]
        m["unsure_leads"] = {"n": len(uns),
                             "true_cause_ranked_1st": sum(x["likely_causes"][:1] == [r["label"]] for x, r in uns),
                             "in_top_2": sum(r["label"] in x["likely_causes"][:2] for x, r in uns),
                             "deciding_check_given": sum("Check this first" in x["lead_report"] for x, r in uns)}
        summary["splits"][split] = m
        print(f"\n== {split}: answered {m['coverage']:.1%} | accuracy when answering {m['selective_accuracy']:.1%} | "
              f"wrong {m['wrong_answers']} | false alarms {m['false_alarm_rate_on_normal']:.1%} | "
              f"Gemini input tokens/100 jobs {m['gemini_input_tokens_per_100_jobs']:,.0f} | answers with an evidence line {m['answers_with_evidence_line']:.1%}")
        print("   stages:", m["stages"]); print("   unsure lead reports:", m["unsure_leads"])
        examples[split] = {st: next(x for x in res_rows if x["stage"] == st) for st in m["stages"]}
        with open(f"{res}/final_v1_predictions_{split}.jsonl", "w") as f:
            for x in res_rows:
                f.write(json.dumps({k: v for k, v in x.items() if k != "lead_report"}) + "\n")
    summary["phrasebook_entries"] = len(system.phrasebook.entries)
    json.dump(summary, open(f"{res}/final_v1.json", "w"), indent=1)
    json.dump(examples, open(f"{res}/final_v1_examples.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:3])
