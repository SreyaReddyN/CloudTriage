"""'Unsure' lead reports for engineers. No LLM, zero tokens: built from the encoder's probabilities,
the parsed log and a small checklist per cause.
Usage: python leads.py <data_dir> <results_dir>
"""
import json, re, sys
from collections import Counter
import numpy as np
from pipeline import LABELS, NoveltyGate, parse, rule, level, template, HOST_RE
from run_eval import load
from score_encoder import softmax

CHECKS = {
    "MACHINE_DOWN": ["Is {host} listed as LOST or UNHEALTHY in the YARN ResourceManager (yarn node -list -all)?",
                     "Can you reach {host} at all (ping / ssh)? Check its NodeManager log around {t0}."],
    "NETWORK_DISCONNECTION": ["Can the machines involved reach each other (ping / traceroute between {hosts})?",
                              "Did other jobs using the same machines fail around {t0}? (a network issue hits many jobs)"],
    "DISK_FULL": ["Check free space on {host} (df -h on the YARN local dirs, e.g. /hadoop/yarn/local).",
                  "Look for 'spill' or 'merge' failures and disk-usage warnings in that machine's container logs."],
    "NORMAL": ["Check whether the job's final state and output are correct; warnings may have recovered on their own.",
               "If it failed, look for an application error (exceptions in the job's own code)."],
}
# Messages that are routine noise in healthy jobs too; never shown as key lines.
BENIGN = re.compile(r"Retrying connect to server|Detected pause in JVM|Slow ReadProcessor|Speculative attempt|"
                    r"usage at \d+%|retrying in \d+ ms")
# One quick check that best separates each pair of likely causes (asked first).
DECIDING = {
    frozenset(["MACHINE_DOWN", "NETWORK_DISCONNECTION"]):
        "Is {host} up? (yarn node -list -all shows it LOST/UNHEALTHY, or ping/ssh fails) -> MACHINE_DOWN. "
        "If {host} is up but machines cannot reach each other -> NETWORK_DISCONNECTION.",
    frozenset(["MACHINE_DOWN", "DISK_FULL"]):
        "Is {host} up? If not -> MACHINE_DOWN. If it is up, check its free space (df -h on the YARN local dirs): "
        "full -> DISK_FULL.",
    frozenset(["DISK_FULL", "NETWORK_DISCONNECTION"]):
        "Check free space on {host} (df -h): full -> DISK_FULL. If space is fine, test connectivity between "
        "{hosts} -> NETWORK_DISCONNECTION.",
}
WHY = {
    "MACHINE_DOWN": "errors concentrate on one machine",
    "NETWORK_DISCONNECTION": "connection problems involve several machines",
    "DISK_FULL": "storage or spill-related warnings appear",
    "NORMAL": "the job recovered or the warnings look harmless",
}

def report(r, p, gate):
    s = parse(r["lines"])
    order = np.argsort(-p)
    alerts = [(i, l) for i, l in enumerate(r["lines"]) if level(l) in ("WARN", "ERROR") and not BENIGN.search(l)]
    seen, key = set(), []
    for i, l in sorted(alerts, key=lambda x: (0 if level(x[1]) == "ERROR" else 1, x[0])):
        t = template(l)
        if t not in seen:
            seen.add(t); key.append((i, l))
    key = sorted(key[:5])
    hosts = [h for h, _ in Counter(s["err_hosts"]).most_common()]
    t0 = alerts[0][1][:19] if alerts else "the failure time"
    novel = gate.novel(r["lines"])
    signals = []
    if s["n_err_hosts"] == 1: signals.append(f"all errors point to one machine ({hosts[0]}) -> suggests MACHINE_DOWN")
    elif s["n_err_hosts"] > 1: signals.append(f"errors involve {s['n_err_hosts']} machines -> suggests NETWORK_DISCONNECTION")
    if s["events"].get("retry_ok"): signals.append(f"{s['events']['retry_ok']} retries recovered -> some problems fixed themselves")
    signals.append(f"job ended {s['status']}")
    if novel: signals.append(f"{novel} warning/error line(s) use wording the system has never seen")
    faults = [k for k in order if LABELS[k] != "NORMAL"][:3]
    out = [f"DIAGNOSIS: UNSURE - needs human review   (job {r['id']})", "Possible causes, most likely first:"]
    for n, k in enumerate(faults):
        out.append(f"  {n + 1}. {LABELS[k]:22s} {p[k]:.0%}  - usually means {WHY[LABELS[k]]}")
    if p[LABELS.index("NORMAL")] >= 0.15:
        out.append(f"  (also possible: NORMAL {p[LABELS.index('NORMAL')]:.0%} - {WHY['NORMAL']})")
    out.append("Signals found in the log:")
    out += [f"  - {x}" for x in signals]
    out.append("Key lines to read (line number in the full log):")
    out += [f"  line {i + 1}: {l.split('] ', 1)[-1][:110]}" for i, l in key]
    fill = dict(host=hosts[0] if hosts else "the affected machine",
                hosts=(", ".join(hosts[:3]) if len(hosts) > 1 else f"{hosts[0]} and the other machines in the job" if hosts else "the machines involved"),
                t0=t0)
    pair = frozenset(LABELS[k] for k in faults[:2])
    if pair in DECIDING:
        out.append("Check this first (it separates the top two causes):")
        out.append("  " + DECIDING[pair].format(**fill))
    out.append("If still unclear, further checks:")
    for k in faults:
        for c in CHECKS[LABELS[k]]:
            out.append(f"  [{LABELS[k]}] " + c.format(host=hosts[0] if hosts else "the affected machine",
                                                     hosts=(", ".join(hosts[:3]) if len(hosts) > 1 else f"{hosts[0]} and the other machines in the job" if hosts else "the machines involved"), t0=t0))
    return "\n".join(out), [LABELS[k] for k in faults]

def main(data, res):
    fs = json.load(open(f"{res}/final_system.json")); er = json.load(open(f"{res}/encoder_report.json"))
    enc = {o["id"]: softmax(np.array([o["logits"]]), er["temperature"])[0] for o in map(json.loads, open(f"{res}/encoder_logits_run2.jsonl"))}
    tr = [r for r in load(data, "train") if r["observability"] != "none"]
    gate = NoveltyGate([r["lines"] for r in tr])
    # Rebuild which jobs the final system left unsure (same logic as final_system.py).
    import final_system, io, contextlib
    shown = 0
    for split in ("test", "test_wording", "test_noisy"):
        rows = load(data, split)
        # jobs the final system left unsure are recorded through its stages; recompute quickly
        unsure = [r for r in rows if r["id"] in UNSURE[split]]
        obs = [r for r in unsure if r["observability"] != "none"]
        ranks = [report(r, enc[r["id"]], gate)[1] for r in obs]
        h1 = sum(rk[:1] == [r["label"]] for rk, r in zip(ranks, obs)); h2 = sum(r["label"] in rk[:2] for rk, r in zip(ranks, obs))
        h3 = sum(r["label"] in rk[:3] for rk, r in zip(ranks, obs))
        print(f"{split}: {len(unsure)} unsure jobs; true cause ranked 1st {h1}/{len(obs)}, in top 2 {h2}/{len(obs)}, in top 3 {h3}/{len(obs)}")
        for r in unsure:
            if shown < 2 and r["observability"] == "ambiguous" and (shown == 0 or split == "test_wording"):
                print("\n" + report(r, enc[r["id"]], gate)[0] + f"\n  [true cause, hidden from the system: {r['label']}]\n"); shown += 1

if __name__ == "__main__":
    data, res = sys.argv[1:3]
    # Collect the final system's unsure jobs by re-running it with a hook.
    import final_system
    UNSURE = {}
    src = open(final_system.__file__).read().replace('if pred == "DEFER": stage["5 unsure"] += 1',
          'if pred == "DEFER": stage["5 unsure"] += 1; UNSURE_SINK.setdefault(split, set()).add(r["id"])')
    ns = {"__name__": "fs_hook", "UNSURE_SINK": UNSURE}
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "final_system_hook", "exec"), ns); ns["main"](data, res)
    globals()["UNSURE"] = UNSURE
    main(data, res)
