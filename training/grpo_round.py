"""One round of offline GRPO, local half: pick prompts, turn sampled groups into rewards, and compare checkpoints.

Halo's online GRPO needs two GPUs in two containers and takes no custom reward function, so the loop is run in
rounds (PLAN.md): sample k completions per prompt from the current checkpoint, score each group with the group
judge (judge/panel.py), train on the (prompt, completions, rewards) rows with training/modal_grpo.py, repeat
from the new checkpoint.

  prompts   pick --n training prompts (not used for SFT, not redstone, not used by another round) -> <round>/prompts.jsonl
            then:  modal run training/modal_sample.py --model <ckpt> --prompts <round>/prompts.jsonl \\
                       --out <round>/samples.jsonl --n 4 --temp 1.0 --min-p 0.05 --student-system
  groups    run every sample, judge each prompt's builds together, write <round>/groups.jsonl (Halo's offline
            GRPO rows: prompt / completions / rewards), <round>/scores.jsonl and <round>/stats.json.
            A sample whose program fails or builds nothing gets reward 0 without a judge call.
  mix       for a comparison: interleave the samples of two checkpoints for the same eval prompts into one
            samples file, so the judge scores them side by side without knowing which is which
  compare   after `groups` on a mixed file: mean reward and run rate per checkpoint, and the paired difference

Usage:
    uv run python -m training.grpo_round prompts data/grpo/p1_r1 --n 320
    uv run python -m training.grpo_round groups data/grpo/p1_r1
    modal run training/modal_grpo.py --round p1_r1 --base checkpoints/sft_v3_ministral8b --out grpo_p1_r1
    uv run python -m training.grpo_round mix data/grpo/p1_eval --a base.jsonl --b new.jsonl
    uv run python -m training.grpo_round groups data/grpo/p1_eval && uv run python -m training.grpo_round compare data/grpo/p1_eval
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

JUDGE = ("openai/gpt-6.1-terra",)  # the group judge of the pilot: one model (judge/panel.py averages when given two)


def cmd_prompts(args) -> None:
    from programs.generate import stratified_sample

    used: set[str] = set()
    for path in args.exclude:
        used |= {json.loads(l)["id"] for l in open(path)}
    for prev in Path(args.round).parent.glob("*/prompts.jsonl"):
        if prev.parent != Path(args.round):
            used |= {json.loads(l)["id"] for l in prev.open()}
    rows = [r for r in map(json.loads, open(args.source)) if r["id"] not in used and r.get("category") != "redstone"
            and (not args.size or r["size"] in args.size)]
    sample = stratified_sample(rows, args.n, args.seed)
    out = Path(args.round) / "prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in sample))
    print(f"{len(rows)} unused prompts; wrote {len(sample)} to {out}; sizes {dict(Counter(r['size'] for r in sample))}")


def run_samples(rows: list[dict], builds: Path, workers: int) -> dict:
    """Execute every sample -> {(prompt id, k): build or None}; builds are kept on disk so a rerun skips them."""
    from dsl import execute
    from mc.server import grid_of, time_limit_of
    from programs.generate import extract_program

    builds.mkdir(parents=True, exist_ok=True)

    def one(job):
        r, k, text = job
        path = builds / f"{r['id']}_s{k + 1}.json"
        if path.exists():
            return (r["id"], k), json.loads(path.read_text()) or None
        program, grid = extract_program(text), grid_of(r["max_edge"])
        res = execute(program, size=grid, time_limit=time_limit_of(grid)) if program else {"ok": False, "build": None}
        build = res["build"] if res["ok"] and res["build"] and res["build"]["blocks"] else None
        if build and res.get("entities"):  # summon(): the renders do not draw them, the judge reads them as facts
            build = {**build, "entities": res["entities"]}
        path.write_text(json.dumps(build))
        return (r["id"], k), build

    jobs = [(r, k, t) for r in rows for k, t in enumerate(r["samples"])]
    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, jobs))


def cmd_groups(args) -> None:
    from judge import panel
    from mc.server import STUDENT_SYSTEM, request_text

    rd = Path(args.round)
    rows = [json.loads(l) for l in (rd / "samples.jsonl").open()]
    built = run_samples(rows, rd / "builds", args.workers)
    ran = sum(b is not None for b in built.values())
    print(f"{len(rows)} prompts, {len(built)} samples, {ran} ran ({100 * ran / len(built):.1f}%)", flush=True)
    scores_path = rd / "scores.jsonl"
    done = {json.loads(l)["group"]: json.loads(l) for l in scores_path.open()} if scores_path.exists() else {}
    api = panel.client()

    def one(r: dict) -> dict:
        if r["id"] in done:
            return done[r["id"]]
        builds = [built[(r["id"], k)] for k in range(len(r["samples"]))]
        ids = [f"{r['id']}_s{k + 1}" for k in range(len(builds))]
        res = panel.grade_group(r["prompt"], builds, rd / "judge", ids=ids, models=tuple(args.judge), api=api)
        return {"group": r["id"], "rewards": [x["score"] for x in res], "status": [x["status"] for x in res],
                "cost": sum(x.get("cost", 0.0) for x in res), "error": next((x["error"] for x in res if x.get("error")), None)}

    out = []
    with ThreadPoolExecutor(args.jobs) as pool, scores_path.open("a") as f:
        for i, s in enumerate(pool.map(one, rows)):
            if s["group"] not in done:
                f.write(json.dumps(s) + "\n")
                f.flush()
            out.append(s)
            if (i + 1) % 20 == 0:
                print(f"  judged {i + 1}/{len(rows)}", flush=True)
    # a group whose judge call failed (a reward is None) is left out of training
    good = [(r, s) for r, s in zip(rows, out) if all(x is not None for x in s["rewards"])]
    with (rd / "groups.jsonl").open("w") as f:
        for r, s in good:
            prompt = [{"role": "user", "content": request_text(r)}]
            if args.student_system:
                prompt.insert(0, {"role": "system", "content": STUDENT_SYSTEM})
            f.write(json.dumps({"id": r["id"], "prompt": prompt, "rewards": s["rewards"],
                                "completions": [[{"role": "assistant", "content": t}] for t in r["samples"]]}) + "\n")
    flat = [x for _, s in good for x in s["rewards"]]
    valid = [x for x in flat if x > 0]
    spread = [statistics.pstdev(s["rewards"]) for _, s in good]
    stats = {"prompts": len(rows), "groups": len(good), "samples": len(built), "ran": ran,
             "mean_reward": round(statistics.mean(flat), 2), "mean_reward_of_builds": round(statistics.mean(valid), 2),
             "mean_group_sd": round(statistics.mean(spread), 2), "tied_groups": sum(sd == 0 for sd in spread),
             "judge": list(args.judge), "judge_cost": round(sum(s["cost"] for s in out), 4)}
    (rd / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def cmd_mix(args) -> None:
    """Samples of checkpoints a and b for the same prompts -> one samples file with both, shuffled per prompt."""
    rd = Path(args.round)
    rd.mkdir(parents=True, exist_ok=True)
    a = {json.loads(l)["id"]: json.loads(l) for l in open(args.a)}
    b = {json.loads(l)["id"]: json.loads(l) for l in open(args.b)}
    rng = random.Random(args.seed)
    with (rd / "samples.jsonl").open("w") as f:
        for i in a:
            if i not in b:
                continue
            items = [("a", t) for t in a[i]["samples"]] + [("b", t) for t in b[i]["samples"]]
            rng.shuffle(items)
            row = {k: v for k, v in a[i].items() if k not in ("samples", "finish", "model")}
            f.write(json.dumps({**row, "samples": [t for _, t in items], "source": [s for s, _ in items],
                                "models": {"a": a[i]["model"], "b": b[i]["model"]}}) + "\n")
    print(f"wrote {rd / 'samples.jsonl'}")


def cmd_compare(args) -> None:
    rd = Path(args.round)
    rows = {json.loads(l)["id"]: json.loads(l) for l in (rd / "samples.jsonl").open()}
    scores = {json.loads(l)["group"]: json.loads(l) for l in (rd / "scores.jsonl").open()}
    per = {"a": [], "b": []}
    ran = {"a": [0, 0], "b": [0, 0]}
    builds_only = {"a": [], "b": []}
    diffs = []
    names = None
    for i, r in rows.items():
        s = scores.get(i)
        if not s or any(x is None for x in s["rewards"]):
            continue
        names = r["models"]
        mean = {}
        for side in "ab":
            xs = [x for x, src in zip(s["rewards"], r["source"]) if src == side]
            per[side] += xs
            builds_only[side] += [x for x in xs if x > 0]
            ran[side][0] += sum(x > 0 for x in xs)
            ran[side][1] += len(xs)
            mean[side] = statistics.mean(xs)
        diffs.append(mean["b"] - mean["a"])
    n = len(diffs)
    se = statistics.stdev(diffs) / n ** 0.5
    out = {"prompts": n}
    for side in "ab":
        out[side] = {"model": names[side], "mean_reward": round(statistics.mean(per[side]), 2),
                     "run_rate": round(ran[side][0] / ran[side][1], 3),
                     "mean_reward_of_builds": round(statistics.mean(builds_only[side]), 2)}
    out["b_minus_a"] = {"mean": round(statistics.mean(diffs), 2), "se": round(se, 2),
                        "prompts_b_better": sum(d > 0 for d in diffs), "prompts_a_better": sum(d < 0 for d in diffs)}
    (rd / "compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("round")
    p.add_argument("--n", type=int, default=320)
    p.add_argument("--source", default="data/prompts/v2/train_detailed.jsonl")
    p.add_argument("--exclude", nargs="*", default=["data/sft/sft_v3_plain/train.jsonl"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", nargs="*", default=[], help="only prompts of these sizes (e.g. xlarge)")
    p.set_defaults(fn=cmd_prompts)
    p = sub.add_parser("groups")
    p.add_argument("round")
    p.add_argument("--judge", nargs="+", default=list(JUDGE))
    p.add_argument("--jobs", type=int, default=3, help="groups pictured and judged at once")
    p.add_argument("--workers", type=int, default=8, help="programs run at once")
    p.add_argument("--no-student-system", dest="student_system", action="store_false",
                   help="rows without the one-line system message (the Qwen student)")
    p.set_defaults(fn=cmd_groups)
    p = sub.add_parser("mix")
    p.add_argument("round")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_mix)
    p = sub.add_parser("compare")
    p.add_argument("round")
    p.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
