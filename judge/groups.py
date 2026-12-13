"""Sample a group of completions per request from the student, as a GRPO step would, for the judge to score.

    uv run python -m judge.groups --n 5 --k 4 --out data/eval/groups_sft_v3_r2
    uv run python -m judge.grade --run data/eval/groups_sft_v3_r2/samples.jsonl --quiet \\
        --out data/judge/grade/groups_sft_v3_r2
    uv run python -m judge.groups --report data/judge/grade/groups_sft_v3_r2 --out data/eval/groups_sft_v3_r2

Each request gets --k completions in one call to the student on Modal (mc.server.ModalBackend; the distilled
student takes the request alone, thinking on), at --temp / --min-p. Every completion becomes a row of
<out>/samples.jsonl with id <request id>_s<k> (the format of programs.generate, so judge.grade reads it); those
whose program ran have a build in <out>/samples_builds/. --report prints each group's scores side by side, with a
completion that produced no build counted as 0.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def sample(args) -> None:
    from dsl import execute
    from mc.server import ModalBackend, grid_of, request_text, time_limit_of
    from programs.generate import extract_program, stratified_sample

    rows = [r for r in map(json.loads, open(args.prompts)) if r.get("category") != "redstone"]
    if args.ids:
        recs = [r for r in rows if r["id"] in set(args.ids)]
    else:
        recs = stratified_sample([r for r in rows if r["phrasing"] in args.phrasing], args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    builds = args.out / "samples_builds"
    builds.mkdir(exist_ok=True)
    path = args.out / "samples.jsonl"
    have = {json.loads(l)["group"] for l in path.open()} if path.exists() else set()
    backend = ModalBackend(args.model, think=True, system=False)
    for rec in recs:
        if rec["id"] in have:
            continue
        grid = grid_of(rec["max_edge"])
        r = backend.generate([{"role": "user", "content": request_text(rec)}], args.k, args.temp, args.min_p, args.max_tokens)
        line = []
        with path.open("a") as f:
            for k, text in enumerate(r["texts"]):
                program = extract_program(text)
                res = execute(program, size=grid, time_limit=time_limit_of(grid)) if program else \
                    {"ok": False, "error": {"type": "NoCode", "message": "no program in the reply"}, "build": None}
                ok = bool(res["ok"] and res["build"]["blocks"])
                sid = f"{rec['id']}_s{k + 1}"
                if ok:
                    (builds / f"{sid}.json").write_text(json.dumps(res["build"]))
                f.write(json.dumps({**rec, "id": sid, "group": rec["id"], "sample": k + 1, "ok": ok, "program": program,
                                    "reply": text, "error": None if ok else (res.get("error") or {"type": "Empty"}),
                                    "tokens": r["tokens"][k], "blocks": len(res["build"]["blocks"]) if ok else 0,
                                    "model": args.model, "temp": args.temp, "min_p": args.min_p}) + "\n")
                line.append(f"{len(res['build']['blocks'])} blocks" if ok else f"failed ({(res.get('error') or {}).get('type', 'Empty')})")
        print(f"{rec['id']} {rec['size']:6s} {r['gen_seconds']:.0f} s  {' | '.join(line)}  {rec['prompt'][:60]}", flush=True)


def report(args) -> None:
    from judge.grade import AXES

    graded = {}
    for r in map(json.loads, (args.report / "scores.jsonl").open()):
        graded[r["id"]] = r
    groups: dict[str, list] = {}
    for s in map(json.loads, (args.out / "samples.jsonl").open()):
        groups.setdefault(s["group"], []).append(s)
    spreads = []
    for gid, samples in groups.items():
        print(f"\n{gid}  {samples[0]['size']}  {samples[0]['prompt'][:110]}")
        totals = []
        for s in sorted(samples, key=lambda s: s["sample"]):
            g = graded.get(s["id"])
            if not s["ok"]:
                totals.append(0.0)
                print(f"  s{s['sample']}    0.0  no build: {(s.get('error') or {}).get('type')}: {str((s.get('error') or {}).get('message'))[:70]}")
            elif g is None or g.get("score") is None:
                print(f"  s{s['sample']}      -  not graded")
            else:
                totals.append(g["score"])
                axes = " ".join(f"{k[:4]}={'n/a' if (v := (g['axes'].get(k) or {}).get('score')) is None else format(v, 'g')}" for k, *_ in AXES)
                print(f"  s{s['sample']}  {g['score']:5.1f}  {axes}  {s['blocks']} blocks  | {g.get('summary', '')[:110]}")
        if len(totals) > 1:
            spreads.append(max(totals) - min(totals))
            print(f"  group: mean {statistics.mean(totals):.1f}, sd {statistics.pstdev(totals):.1f}, best minus worst {max(totals) - min(totals):.1f}")
    if spreads:
        print(f"\n{len(spreads)} groups: mean best-minus-worst {statistics.mean(spreads):.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="data/prompts/v2/eval.jsonl")
    ap.add_argument("--ids", nargs="+", help="request ids (default: a stratified sample of --n)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--k", type=int, default=4, help="completions per request")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phrasing", nargs="+", default=["detailed", "constrained"],
                    help="which request phrasings to sample from (the student was trained on detailed requests)")
    ap.add_argument("--model", default="checkpoints/sft_v3_r2")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, help="a judge.grade output folder for <out>/samples.jsonl: print the groups")
    args = ap.parse_args()
    report(args) if args.report else sample(args)


if __name__ == "__main__":
    main()
