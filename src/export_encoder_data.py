"""Export compact evidence text per job for fine-tuning an encoder (max 512 tokens).

The encoder reads the same structured evidence block the LLM gets for deferred cases,
minus the instructions. Log selection is what makes a 512-token encoder usable on
~15,000-token logs.
Usage: python export_encoder_data.py <data_dir> <out_file>
"""
import json
import sys

from prompts import INSTRUCTION, evidence_prompt

SPLITS = ["train", "val", "test", "test_wording", "test_noisy"]

if __name__ == "__main__":
    data, out = sys.argv[1], sys.argv[2]
    n = 0
    with open(out, "w") as f:
        for split in SPLITS:
            for line in open(f"{data}/{split}.jsonl"):
                r = json.loads(line)
                text = evidence_prompt(r["lines"]).replace(INSTRUCTION, "").replace("STRUCTURED EVIDENCE:\n", "").strip()
                f.write(json.dumps({"id": r["id"], "split": split, "label": r["label"],
                                    "observability": r["observability"], "text": text}) + "\n")
                n += 1
    print("wrote", n, "rows to", out)
