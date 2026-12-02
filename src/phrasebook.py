"""Translation memory ("phrasebook"): translate each unfamiliar MESSAGE TYPE once and reuse it.

Built from the existing Gemini answers: each message type gets its most common translation.
Token cost = one Gemini request containing the known-message list plus the 13 unique message types
(estimated by scaling our token estimate to Gemini's actual counts on the per-job requests).
Also scores a "reviewed" phrasebook where an engineer fixed the entries Gemini left unmatched.
Usage: python phrasebook.py <data_dir> <results_dir>
"""
import json, sys
from collections import Counter, defaultdict
from pipeline import template
from prompts import est_tokens
from gemini_prompts import rephrase_prompt
from score_gemini import parse_mapping
import final_system

def build(res):
    known = json.load(open(f"{res}/known_messages.json"))
    P = {p["id"]: p for p in map(json.loads, open(f"{res}/gemini_prompts.jsonl")) if p["design"] == "rephrase"}
    G = [g for g in map(json.loads, open(f"{res}/gemini_results.jsonl")) if g["design"] == "rephrase"]
    votes, example = defaultdict(Counter), {}
    for g in G:
        mp = parse_mapping(g["raw"], len(known))
        for i, u in enumerate(P[g["id"]]["unfamiliar"]):
            t = template("x] " + u); votes[t][mp.get(f"L{i + 1}")] += 1; example.setdefault(t, u)
    book = {t: c.most_common(1)[0][0] for t, c in votes.items()}
    # token cost of ONE request translating all unique types
    ratio = sum(g["input_tokens"] for g in G) / sum(est_tokens(P[g["id"]]["prompt"]) for g in G)
    one = rephrase_prompt(known, list(example.values()))
    return known, book, example, round(est_tokens(one) * ratio)

def mapper_for(book):
    return lambda unfamiliar: {f"L{i + 1}": book[template("x] " + u)] for i, u in enumerate(unfamiliar) if book.get(template("x] " + u))}

if __name__ == "__main__":
    data, res = sys.argv[1:3]
    known, book, example, cost = build(res)
    K = lambda frag: next(i + 1 for i, m in enumerate(known) if frag in m["canonical"])
    print(f"phrasebook: {len(book)} message types; one translation request ~ {cost} input tokens")
    for t, k in book.items():
        print(f"  {example[t][:60]:60s} -> {known[k - 1]['canonical'][:50] if k else 'NO MATCH'}")
    final_system.main(data, res, mapper=mapper_for(book), translate_tokens_total=cost, label="phrasebook (Gemini, once)", save=False)
    # Engineer review: fill the three entries Gemini left unmatched, using the message meaning only.
    fixes = {"routing failure between": K("NoRouteToHostException"), "stopped responding to the ResourceManager": K("no heartbeat"),
             "ENOSPC": K("No space left on device")}
    reviewed = dict(book)
    for t in reviewed:
        for frag, k in fixes.items():
            if frag in example[t] and not reviewed[t]:
                reviewed[t] = k; print(f"  reviewed: {example[t][:55]} -> {known[k - 1]['canonical'][:45]}")
    final_system.main(data, res, mapper=mapper_for(reviewed), translate_tokens_total=cost, label="phrasebook + engineer review", save=False)
    json.dump({"phrasebook": {example[t]: (known[k - 1]["canonical"] if k else None) for t, k in book.items()},
               "reviewed": {example[t]: (known[k - 1]["canonical"] if k else None) for t, k in reviewed.items()},
               "one_request_tokens": cost}, open(f"{res}/phrasebook.json", "w"), indent=1)
