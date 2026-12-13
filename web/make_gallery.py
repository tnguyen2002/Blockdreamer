"""Turn the final student's eval replies into builds for the web demo's gallery.

Reads data/eval/xlarge_eval/runs/<run>/samples.jsonl (one reply per held-out prompt and seed, written by
training/eval_builds.py) and its prompts, runs each built reply's program in the sandbox, and writes
web/public/builds/<id>.json ({"id", "prompt", "palette", "blocks"}) plus web/public/builds/all.json (the list).
No GPU and no API key: the replies are already written.

    uv run python -m web.make_gallery [--run xl2_r2_pos] [--seed 0] [--jobs 8]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dsl import execute
from mc.server import grid_of, time_limit_of
from programs.generate import extract_program

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "web" / "public" / "builds"


def build(row: dict, reply: str) -> dict | None:
    program, grid = extract_program(reply), grid_of(row["max_edge"])
    if not program:
        return None
    res = execute(program, size=grid, time_limit=time_limit_of(grid))
    b = res.get("build") if res.get("ok") else None
    return b if b and b.get("blocks") else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="xl2_r2_pos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    ev = REPO / "data" / "eval" / "xlarge_eval"
    prompts = {r["id"]: r for r in map(json.loads, open(ev / "prompts.jsonl"))}
    rows = [r for r in map(json.loads, open(ev / "runs" / args.run / "samples.jsonl"))
            if r["seed"] == args.seed and r["built"]]
    OUT.mkdir(parents=True, exist_ok=True)

    def one(r):
        p = prompts[r["id"]]
        b = build(p, r["reply"])
        if b is None:
            return None
        out = {"id": r["id"], "prompt": p["prompt"], "palette": b["palette"], "blocks": b["blocks"]}
        (OUT / f"{r['id']}.json").write_text(json.dumps(out, separators=(",", ":")))
        xs, ys, zs = zip(*[(x, y, z) for x, y, z, _ in b["blocks"]])
        return {"id": r["id"], "prompt": p["prompt"], "kind": p.get("kind"), "blocks": len(b["blocks"]),
                "size": [max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1]}

    with ThreadPoolExecutor(args.jobs) as pool:
        made = [m for m in pool.map(one, rows) if m]
    (OUT / "all.json").write_text(json.dumps(made, indent=1))
    print(f"{len(made)} of {len(rows)} replies built -> {OUT}")


if __name__ == "__main__":
    main()
