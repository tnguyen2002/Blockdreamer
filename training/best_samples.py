"""data/grpo/<round>/groups.jsonl -> data/sft/<round>_best/train.jsonl: each judged group's best sample, kept
when it scored at least 55 and at least 5 above its group's mean. The set for a best-sample SFT round.

Usage:
    uv run python -m training.best_samples xl2_r1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    rd = sys.argv[1]
    out = Path(f"data/sft/{rd}_best")
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "train.jsonl", "w") as f:
        for line in open(f"data/grpo/{rd}/groups.jsonl"):
            g = json.loads(line)
            r = g["rewards"]
            i = max(range(len(r)), key=r.__getitem__)
            if r[i] >= 55 and r[i] - sum(r) / len(r) >= 5:
                f.write(json.dumps({"id": g["id"], "prompt": g["prompt"] + g["completions"][i], "reward": r[i]}) + "\n")
                n += 1
    print("best rows", n)


if __name__ == "__main__":
    main()
