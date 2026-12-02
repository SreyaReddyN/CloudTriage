"""Compressed prompts for the 'Gemini decides' step, with label + line-number answers.

Compression (plain code, no information the diagnosis needs is dropped):
  machine names -> H1, H2 (same machine keeps the same alias); task/container IDs -> <id>;
  long numbers -> <n>; repeated lines merged with a count; levels -> E/W; compact summary;
  harmless routine messages removed; short instructions with one-letter labels.
Answer format "M,L2": label letter + the line it rests on, so evidence is kept in ~5 tokens.

Usage: python compact.py <data_dir> <results_dir> <out_file>
"""
import json, re, sys
from collections import Counter, OrderedDict

from pipeline import HOST_RE, level, parse
from prompts import est_tokens
from run_eval import load
from leads import BENIGN

CODES = {"N": "NORMAL", "D": "DISK_FULL", "M": "MACHINE_DOWN", "X": "NETWORK_DISCONNECTION", "I": "INSUFFICIENT_EVIDENCE"}
RULES = ('Diagnose a Hadoop job. Labels: N=normal (app bugs and retries that recovered count as normal), '
         'D=disk full, M=machine down, X=network disconnection, I=insufficient evidence.')
SINGLE = RULES + ' Reply only "label,line", e.g. "M,L2".'
BATCH = RULES + ' For each job reply one line "J<k>: label,line", e.g. "J1: M,L2".'


def compact_job(lines, max_lines=8):
    """Return (compact text, {"L1": original line index, ...})."""
    s = parse(lines)
    hosts = OrderedDict()
    alias = lambda m: hosts.setdefault(m.group(0), f"H{len(hosts) + 1}")
    groups, order = OrderedDict(), []
    for i, ln in enumerate(lines):
        if level(ln) not in ("WARN", "ERROR") or BENIGN.search(ln):
            continue
        body = ln.split("] ", 1)[-1]
        body = re.sub(r"(attempt|container|application|job)_[\d_mr]+", "<id>", body)
        body = HOST_RE.sub(alias, body)
        body = re.sub(r"\d{4,}", "<n>", body)
        key = (level(ln)[0], body)
        if key not in groups:
            groups[key] = [i, 0]
        groups[key][1] += 1
    items = sorted(groups.items(), key=lambda kv: (0 if kv[0][0] == "E" else 1, kv[1][0]))[:max_lines]
    items.sort(key=lambda kv: kv[1][0])
    linemap, out = {}, []
    for n, ((lv, body), (first, cnt)) in enumerate(items):
        linemap[f"L{n + 1}"] = first
        out.append(f"L{n + 1} {lv} {body}" + (f" x{cnt}" if cnt > 1 else ""))
    head = (f"state={s['status']} err_hosts={s['n_err_hosts']} top_host={s['top_host_share']:.0%} "
            f"recovered={s['events'].get('retry_ok', 0)}")
    return head + "\n" + "\n".join(out), linemap


def parse_answer(text, n_jobs=1):
    """'M,L2' -> {1: ("MACHINE_DOWN", "L2")}; batch lines 'J1: M,L2'."""
    res = {}
    if n_jobs == 1:
        m = re.search(r"\b([NDMXI])\s*,\s*(L\d+)", text or "")
        if m:
            res[1] = (CODES[m.group(1)], m.group(2))
        else:
            m = re.search(r"\b([NDMXI])\b", text or "")
            if m:
                res[1] = (CODES[m.group(1)], None)
        return res
    for m in re.finditer(r"J(\d+)\s*:\s*([NDMXI])\s*(?:,\s*(L\d+))?", text or ""):
        res[int(m.group(1))] = (CODES[m.group(2)], m.group(3))
    return res


if __name__ == "__main__":
    data, res, out_file = sys.argv[1:4]
    rows = {r["id"]: r for s in ("test", "test_wording", "test_noisy") for r in load(data, s)}
    ids = sorted({json.loads(l)["id"] for l in open(f"{res}/encoder_deferred_prompts.jsonl")} |
                 {g["id"] for g in map(json.loads, open(f"{res}/gemini_results.jsonl")) if g["design"] == "decide_v2"})
    out, linemaps = [], {}
    for i in ids:
        text, lm = compact_job(rows[i]["lines"]); linemaps[i] = lm
        out.append({"id": i, "split": rows[i]["split"], "label": rows[i]["label"], "design": "compact",
                    "prompt": SINGLE + "\n" + text})
    for b in range(0, len(ids), 5):                       # batches of 5 jobs per request
        chunk = ids[b:b + 5]
        body = "\n\n".join(f"J{k + 1}:\n" + compact_job(rows[i]["lines"])[0] for k, i in enumerate(chunk))
        out.append({"id": "batch-" + "|".join(chunk), "split": "batch", "label": None, "design": "compact_batch5",
                    "prompt": BATCH + "\n\n" + body, "batch_ids": chunk})
    # one request translating all unique unfamiliar message types (the phrasebook, built once)
    from phrasebook import build
    from gemini_prompts import rephrase_prompt
    known, book, example, _ = build(res)
    out.append({"id": "phrasebook", "split": "phrasebook", "label": None, "design": "phrasebook_once",
                "prompt": rephrase_prompt(known, list(example.values())), "unfamiliar": list(example.values())})
    with open(out_file, "w") as f:
        for p in out:
            f.write(json.dumps(p) + "\n")
    json.dump(linemaps, open(f"{res}/compact_linemaps.json", "w"))
    old = {g["id"]: g for g in map(json.loads, open(f"{res}/gemini_prompts.jsonl")) if g["design"] == "decide_v2"}
    e_old = sum(est_tokens(old[i]["prompt"]) for i in ids if i in old) / max(1, sum(i in old for i in ids))
    e_new = sum(est_tokens(p["prompt"]) for p in out if p["design"] == "compact") / len(ids)
    e_bat = sum(est_tokens(p["prompt"]) for p in out if p["design"] == "compact_batch5") / len(ids)
    from collections import Counter as C
    print(len(out), "prompts", dict(C(p["design"] for p in out)), "| jobs", len(ids))
    print(f"estimated input tokens per job: current {e_old:.0f} | compact {e_new:.0f} | compact batched {e_bat:.0f}")
