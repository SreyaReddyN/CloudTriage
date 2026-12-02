"""Prompt builders for the LLM layer and a tokenizer-free token estimate.

Three designs:
  full       every log line (the "send everything" baseline)
  selected   de-duplicated WARN/ERROR lines within a token budget (log selection)
  evidence   structured summary + a few representative lines (used for deferred cases)

Token counts here are ESTIMATES (no tokenizer could be downloaded in this workspace).
The Colab notebook records exact counts with each model's own tokenizer. Ratios between
designs are what matter, and they are stable across BPE tokenizers.
"""
import math
import re

from pipeline import level, template, parse

INSTRUCTION = (
    "You are diagnosing a Hadoop MapReduce job from its application log.\n"
    "Choose exactly one label:\n"
    "- NORMAL: no infrastructure fault (application bugs and transient retries that recover count as NORMAL)\n"
    "- DISK_FULL: a node ran out of local disk space\n"
    "- MACHINE_DOWN: a worker node went offline\n"
    "- NETWORK_DISCONNECTION: hosts could not reach each other over the network\n"
    "- INSUFFICIENT_EVIDENCE: the log does not support a confident choice\n"
    'Reply with JSON only: {"label": "<LABEL>", "evidence": "<short quote from the log>"}\n'
)

_PIECE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")


def est_tokens(text):
    """Rough BPE-like estimate: words ~4 chars/token, digit runs ~3 digits/token, symbols 1."""
    n = 0
    for p in _PIECE.findall(text):
        if p[0].isalpha():
            n += math.ceil(len(p) / 4)
        elif p[0].isdigit():
            n += math.ceil(len(p) / 3)
        else:
            n += 1
    return n


def full_prompt(lines):
    return INSTRUCTION + "\nLOG:\n" + "\n".join(lines)


def _dedup_alerts(lines):
    seen, out = set(), []
    for i, ln in enumerate(lines):
        if level(ln) in ("WARN", "ERROR") or "completed with state" in ln:
            t = template(ln)
            if t not in seen:
                seen.add(t)
                out.append((i, ln))
    return out


def selected_prompt(lines, budget=450):
    cands = _dedup_alerts(lines)
    # Priority: job status, then ERROR, then WARN; keep chronological order in output.
    pri = sorted(cands, key=lambda x: (0 if "completed with state" in x[1] else 1 if level(x[1]) == "ERROR" else 2, x[0]))
    kept, used = [], est_tokens(INSTRUCTION)
    for i, ln in pri:
        t = est_tokens(ln)
        if used + t > budget:
            continue
        kept.append((i, ln))
        used += t
    kept.sort()
    return INSTRUCTION + "\nSELECTED LOG LINES:\n" + "\n".join(ln for _, ln in kept)


def evidence_prompt(lines, max_lines=8):
    """Structured summary. v2 (after the Qwen/Phi runs): adds a recovered-retry count and keeps
    the first 'Retry succeeded' line, so self-healing hiccups are visible."""
    s = parse(lines)
    ev = ", ".join(f"{k}={v}" for k, v in sorted(s["events"].items()) if v and k != "retry_ok") or "none"
    summary = (f"Job final state: {s['status']}\n"
               f"Warning/error lines: {s['n_warn']} WARN, {s['n_error']} ERROR\n"
               f"Detected event types: {ev}\n"
               f"Hosts named in warnings/errors: {s['n_err_hosts']} "
               f"(largest single-host share {s['top_host_share']:.0%})\n"
               f"Retries that recovered: {s['events'].get('retry_ok', 0)}\n")
    cands = [c for c in _dedup_alerts(lines) if "completed with state" not in c[1]]
    cands = sorted(cands, key=lambda x: (0 if level(x[1]) == "ERROR" else 1, x[0]))[:max_lines]
    # Keep the first recovery message, so a warning that fixed itself reads as recovered.
    rec = [(i, ln) for i, ln in enumerate(lines) if "Retry succeeded" in ln][:1]
    cands = sorted(set(cands) | set(rec))
    body = "\n".join(ln.split(" ", 2)[-1] for _, ln in cands)  # drop timestamps
    return INSTRUCTION + "\nSTRUCTURED EVIDENCE:\n" + summary + "\nREPRESENTATIVE LINES:\n" + body
