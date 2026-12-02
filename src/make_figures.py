"""Figures and a markdown summary from results/report.json + pipeline_predictions.jsonl."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prompts import est_tokens, evidence_prompt  # noqa: E402

BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main(data, res):
    R = json.load(open(f"{res}/report.json"))
    tau = R["threshold"]["tau"]
    preds = [json.loads(l) for l in open(f"{res}/pipeline_predictions.jsonl")]
    rows = {}
    for split in ("test", "test_wording", "test_noisy"):
        for l in open(f"{data}/{split}.jsonl"):
            r = json.loads(l)
            rows[r["id"]] = r

    # Tokens per 100 incidents for each design (estimated).
    tok = {}
    t = R["splits"]["test"]["mean_est_tokens"]
    tok["LLM on every job:\nfull log"] = t["full"] * 100
    tok["LLM on every job:\nselected lines"] = t["selected"] * 100
    tok["LLM on every job:\nstructured evidence"] = t["evidence"] * 100
    for split, name in (("test", "Hybrid, LLM only\nfor deferred jobs"),
                        ("test_wording", "Hybrid, reworded\nmessages")):
        ps = [p for p in preds if p["split"] == split]
        deferred = [p for p in ps if p["pipeline_pred"] == "DEFER"]
        tok[name] = sum(est_tokens(evidence_prompt(rows[p["id"]]["lines"])) for p in deferred) / len(ps) * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # (a) threshold sweep on in-distribution test
    ax = axes[0]
    sw = R["splits"]["test"]["sweep"]
    x = [s["tau"] for s in sw]
    ax.plot(x, [s["selective_accuracy"] for s in sw], color=BLUE, lw=2, marker="o", ms=4, label="Accuracy on answered jobs")
    ax.plot(x, [s["coverage"] for s in sw], color=ORANGE, lw=2, marker="o", ms=4, label="Share of jobs answered")
    ax.axvline(tau, color=TEXT2, lw=1, ls="--")
    ax.text(tau + 0.01, 0.47, f"chosen threshold {tau:.2f}", color=TEXT2, fontsize=8.5)
    ax.axhline(0.95, color=GRID, lw=1)
    ax.set_ylim(0.45, 1.01)
    ax.set_xlabel("Confidence threshold", color=TEXT2, fontsize=9)
    ax.set_title("Reliability vs coverage (in-distribution test)", color=TEXT, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(ax)

    # (b) tokens per 100 incidents
    ax = axes[1]
    names, vals = list(tok), list(tok.values())
    bars = ax.barh(names[::-1], vals[::-1], color=BLUE, height=0.55)
    ax.set_xscale("log")
    for b, v in zip(bars, vals[::-1]):
        ax.text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:,.0f}", va="center", color=TEXT, fontsize=8.5)
    ax.set_xlim(1e3, 1e7)
    ax.set_xlabel("Estimated LLM input tokens per 100 jobs (log scale)", color=TEXT2, fontsize=9)
    ax.set_title("LLM token cost by design", color=TEXT, fontsize=10.5, loc="left")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(f"{res}/figure_reliability_tokens.png", dpi=180)
    json.dump(tok, open(f"{res}/tokens_per_100.json", "w"), indent=2)
    print({k.replace(chr(10), " "): round(v) for k, v in tok.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
