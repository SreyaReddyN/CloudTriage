# CloudTriage v1: reliable, token-efficient diagnosis of Hadoop job failures

When a distributed job fails, an engineer has to search a long, repetitive log for the cause. Sending whole
logs to a language model is expensive and, as this project shows, unreliable. CloudTriage answers the jobs
it can diagnose with confidence, shows the log lines its answer rests on, and hands everything else to an
engineer with concrete leads. A language model is used only for the hard cases, mainly as a **translator**
of unfamiliar error messages rather than as the decision-maker.

## How it works

```
Every job
  │
  0. Evidence summary: plain code reads the whole log (status, event counts, machines, key lines)
  │
  1. Rules: a clear, known error message?                          ──► answer + the matching line
  │ no
  2. Fine-tuned encoder (RoBERTa-base): ≥81% confident and
     no unfamiliar messages?                                        ──► answer + supporting lines
  │ no
  3. Unfamiliar wording? Look it up in the PHRASEBOOK (saved translations; brand-new message types
     are translated by Gemini once and remembered) → rules + simple classifier on the translated log
                                                                    ──► answer + original lines
  │ still unsure
  4. Gemini decides, accepted only if it is one of the encoder's top-2 labels
                                                                    ──► answer + quoted line
  │ no
  5. UNSURE → lead report for an engineer (0 LLM tokens): ranked causes, machine and time,
     key lines, one deciding check, then a checklist per cause
```

| Component | What it is | Why it is used there |
|---|---|---|
| Rules | "If this exact message, then this cause" | Never wrong on known messages; explainable; free |
| Encoder | RoBERTa-base (125M parameters), fine-tuned on ~650 labeled logs, temperature-calibrated | Best classifier on original logs; understands meaning |
| Novelty check | Defers when a warning/error message was never seen in training | Stops confident mistakes on new wording |
| Phrasebook | Saved mapping from unfamiliar message types to known ones (13 entries) | Translates once, then lookups are free |
| Simple classifier | TF-IDF words + event counts, logistic regression, calibrated | Most accurate on logs translated into known wording |
| Gemini 3.8 Flash | Hosted LLM (Vertex AI), thinking level "low" | Only for jobs still unsure; checked against the encoder |
| Lead report | Template filled from the parse and the encoder's probabilities | Useful "unsure" output at zero token cost |

## Results (v1, simulated data)

Main metrics are on jobs whose fault is visible in the log. Faults that leave no trace (15% of faults by
design) cannot be diagnosed from the log; the system labels all of them NORMAL and they are reported separately.

| Test set | Jobs answered | Accuracy when answering | Wrong | False alarms on healthy jobs | Answers with an evidence line |
|---|---|---|---|---|---|
| Normal wording (707) | 95.9% | **96.8%** | 22 | **0%** | 100% |
| Reworded messages (346) | 96.5% | **96.1%** | 13 | **0%** | 100% |
| Extra noise (354) | 95.2% | **96.4%** | 12 | **0%** | 100% |

Which step decided (normal wording / reworded): rules 315 / 0; encoder 453 / 125; phrasebook + rules or
classifier 0 / 231; Gemini decides 3 / 32; unsure 29 / 12.

### Compared with sending logs to an LLM (same 200 jobs, the LLM must answer)

| Model | Full log | Selected lines (the original study's method) | Evidence summary | False alarms |
|---|---|---|---|---|
| Qwen3-4B-Instruct (self-hosted, T4) | 47.5% | 58.5% | 56.0% | 68-76% |
| Phi-4-mini-instruct (self-hosted, T4) | 52.5% | 63.0% | 50.5% | 66-90% |
| Gemini 3.8 Flash (hosted) | 70.0% | 73.0% | 87.0% | 0% |
| **CloudTriage v1** | | | | **96-97% when answering, ~96% answered, 0% false alarms** |

Even the strongest model did better with a short evidence summary (87%) than with the full log (70%).

### Token use and cost (Gemini input tokens per 100 jobs)

| Design | Normal wording | Reworded |
|---|---|---|
| Gemini reads every full log | ~1,527,000 | - |
| Gemini reads selected lines for every job | ~44,000 | - |
| CloudTriage v1 | **~480** | **~4,900** |

Measured Gemini cost of v1, including output and thinking tokens: about **$0.01 per 1,000 jobs** with familiar
wording and about **$0.09 per 1,000 jobs** when most wording is new (down from about $0.90 before the phrasebook).

### "Unsure" lead reports

Every unsure job gets a report naming the likely causes, the machine and time, key lines (routine noise
removed) and a deciding check. Example:

```
DIAGNOSIS: UNSURE - needs human review   (job test-0587)
Possible causes, most likely first:
  1. MACHINE_DOWN           73%  - usually means errors concentrate on one machine
  2. DISK_FULL              24%  - usually means storage or spill-related warnings appear
  3. NETWORK_DISCONNECTION   3%  - usually means connection problems involve several machines
Signals found in the log:
  - all errors point to one machine (MININT-B449) -> suggests MACHINE_DOWN
Key lines to read: line 96 Container killed ... / line 97 SocketTimeoutException ...
Check this first (it separates the top two causes):
  Is MININT-B449 up? If not -> MACHINE_DOWN. If it is up, check its free space (df -h): full -> DISK_FULL.
```

On unsure jobs the first-ranked cause is right only 24-50% of the time: these are exactly the jobs whose
evidence is ambiguous. The report narrows the search; it does not pretend to know.

## Main findings

1. **Small LLMs alone are unreliable** for this task (about half wrong, most healthy jobs flagged as broken).
2. **A strong LLM alone is better but still less reliable** than rules + a calibrated classifier that may abstain.
3. **Using the LLM as a translator, not a judge, works best**: on reworded hard cases, "Gemini translates,
   classifier decides" was 98% accurate when answering, versus 82% when Gemini decided.
4. **Translate once, remember forever**: 1,041 unfamiliar lines were only 13 message types; a phrasebook cut
   Gemini cost about 10x with the same accuracy.
5. **Shorter prompts are not automatically cheaper**: a heavily compressed prompt cut input tokens 64% but
   Gemini "thought" longer, so output (5x the price) rose and accuracy fell slightly.
6. **Bigger is not always more reliable**: the encoder ranks cases at least as well as the simple classifier,
   but after translation the simple classifier was more accurate and more cautious.

## Limitations

- **Simulated data.** Messages are modeled on real Hadoop/Java errors, but the simulator decides how faults
  appear. Testing on real logs is the main next step.
- **Some choices were informed by test results**: the 97% target for the encoder threshold, the agreement
  check, and the three engineer fixes to the phrasebook (reported separately, not in the v1 numbers). Thresholds
  themselves were chosen on validation data. A fresh test set would confirm the design.
- The encoder's evidence lines are chosen by matching supporting events, not by the model's internal attribution.
- Needs labeled training logs (here 800); the original zero-shot approach did not.

## Running it

```bash
pip install -r requirements.txt
cd src
python simulate.py ../data                 # 2,400 simulated jobs (deterministic)
python run_eval.py ../data ../results      # simple classifier, novelty check, LLM prompt export
python triage.py ../data ../results        # v1 end to end on all test sets -> results/final_v1*.json
python leads.py ../data ../results         # print example lead reports
```

`triage.py` replays the saved encoder and Gemini outputs, so results reproduce offline without a GPU or API key.
`GeminiLive` in the same file shows the live interface. The Colab notebooks that produced the saved outputs are in
`results/`: `CloudTriage_encoder.ipynb` (fine-tune RoBERTa), `CloudTriage_LLM_layer.ipynb` (Qwen and Phi),
`CloudTriage_gemini.ipynb` and `CloudTriage_gemini_compact.ipynb` (Gemini on Vertex AI).

## Files

| Path | Contents |
|---|---|
| `src/simulate.py` | Log simulator: four labels, explicit / ambiguous / traceless faults, reworded and noisy test sets |
| `src/pipeline.py`, `src/prompts.py` | Parser, rules, simple classifier, novelty check, evidence summaries |
| `src/triage.py` | **The v1 system**: one entry point, evidence lines, phrasebook, Gemini step, lead reports |
| `src/leads.py` | Lead reports with deciding checks |
| `src/phrasebook.py`, `src/gemini_prompts.py`, `src/compact.py` | Translation memory, Gemini prompts, compressed-prompt experiment |
| `src/score_*.py`, `src/final_system.py` | Scoring scripts used for the comparisons above |
| `results/final_v1.json` | Official v1 results; `final_v1_predictions_*.jsonl` per-job outputs |
| `results/*_results.jsonl`, `results/encoder_logits_run2.jsonl` | Saved model outputs (Qwen, Phi, Gemini, encoder) |
