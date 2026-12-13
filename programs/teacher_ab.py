"""Compare teacher system prompts (and efforts) on the same build requests.

Every request is generated once per (prompt variant, effort); each condition's programs go to
<out>/<variant>_<effort>.jsonl with builds in <out>/<variant>_<effort>_builds/, in the format of
programs.generate, so they can be graded with judge.grade and read in judge.viewer:

    uv run python -m programs.teacher_ab --n 24 --out data/programs/teacher_ab
    for c in base_low base_medium v2_low v2_medium; do
        uv run python -m judge.grade --run data/programs/teacher_ab/$c.jsonl --quiet --out data/judge/grade/teacher_ab/$c
    done
    uv run python -m programs.teacher_ab --report data/judge/grade/teacher_ab

Variants: "base" is the prompt the distillation set was made with (programs.generate.SYSTEM); "v2" adds GUIDE_V2,
written from the first human labels of judge gradings (2026-12-06). Requests that name a mechanism are left out:
the judge looks at builds, it does not run them. Reruns skip requests a condition already has.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

from programs.generate import SYSTEM, AnthropicBackend, generate_one, stratified_sample

GUIDE_V2 = """What separates a good build from a passable one. An intact build that is on topic is only passable; these are what the judges mark down:
- The subject must be unmistakable. Decide what makes this thing this thing and not its plainer cousin (a cathedral has a tall nave, towers or a spire, a great window; a hall with a nice roof is not one) and build those features first and large. Honour the adjectives too: "curved" roofs must visibly curve, "towering" must tower.
- Everything the request names must be noticeable from across the build without being told where to look. Size named features to the build: eyes on a 20-block statue are several blocks each and set off by contrast, not two blocks lost in the head.
- Fill the grid. Scale the subject so that it uses most of the size limit; a small subject in a big empty field has no room for shape or detail. Spend what is left on a setting that belongs to the subject, not on flat grass.
- No plain boxes. Give the mass a shape: wings, towers, tiers, setbacks, overhangs, a silhouette that changes with height. A box with a roof is a failed building however well it is textured.
- Detail the whole build, not the centrepiece. The base, the plinth, the ground around it and the secondary parts get the same care: texture mixes, trim, wear, small props. Scatter with variety and in clumps (flowers in drifts of mixed height with bushes and paths, not one flower type sprinkled evenly).
- Blend parts into what they sit on. Where two materials or two parts meet, add a transition: a stepped or ragged edge, a border, overgrowth, rubble, a few blocks of each mixed across the line. Nothing should look set down next to its neighbour.
- Furnish every enclosed space as the place it is. A room needs things on the floor, on the walls and hanging from the ceiling, enough that standing inside you would know what room it is: a nave has rows of pews, an aisle carpet, an altar on a dais, candles, banners, a font; a tavern hall has tables, a bar, barrels, a hearth, lights. A floor, a few benches and one feature is an empty room. Give upper floors a way up.
- Hidden and hollow spaces the request names (a cave, a tunnel, a cellar, a crater) must really be there and be big enough to see into: carve them, do not hint at them.
- Give it character. Add one or two things a player would stop to look at: a story detail, an unusual shape, a strong colour accent, signs of use or age. Avoid anything a viewer cannot explain: no stray or floating blocks, no square platform under a round thing.
You may use up to ~450 lines when the build needs them. In the plan, add a line "Inside:" (what furnishes each enclosed space) when there is one, and make the Details line say how the base and the surroundings are detailed.

"""
MARK = "Reply with a plan, then the complete program"
assert SYSTEM.count(MARK) == 1 and SYSTEM.count("- Keep the program under ~300 lines.\n") == 1
VARIANTS = {"base": SYSTEM,
            "v2": SYSTEM.replace("- Keep the program under ~300 lines.\n", "").replace(MARK, GUIDE_V2 + MARK)}


async def run(args) -> None:
    rows = [r for r in map(json.loads, open(args.prompts)) if r.get("category") != "redstone" and r.get("kind") != "redstone"]
    recs = stratified_sample(rows, args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    for variant in args.variants:
        for effort in args.efforts:
            name = f"{variant}_{effort}"
            path, builds = args.out / f"{name}.jsonl", args.out / f"{name}_builds"
            builds.mkdir(exist_ok=True)
            have = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
            backend = AnthropicBackend(args.model, effort)
            backend.backend.system = VARIANTS[variant]
            opts = SimpleNamespace(model=args.model, repair=1)
            tally = {"n": 0, "ok": 0, "cost": 0.0}

            async def one(rec: dict) -> None:
                async with sem:
                    try:
                        row, cost = await generate_one(backend, rec, opts)
                    except Exception as e:  # noqa: BLE001 - leave it for a rerun
                        print(f"  {name} {rec['id']}: {type(e).__name__}: {e}", flush=True)
                        return
                build = row.pop("build")
                if build:
                    (builds / f"{rec['id']}.json").write_text(json.dumps(build))
                row.update(variant=variant, effort=effort, cost=round(cost, 5), lines=len((row.get("program") or "").splitlines()),
                           blocks=len(build["blocks"]) if build else 0)
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                tally["n"] += 1
                tally["ok"] += row["ok"]
                tally["cost"] += cost

            await asyncio.gather(*(one(r) for r in recs if r["id"] not in have))
            print(f"{name}: {tally['n']} generated ({tally['ok']} ran), ${tally['cost']:.2f}; {len(have)} already there", flush=True)


def report(root: Path) -> None:
    """Mean judge scores per condition, over the requests every condition has a score for."""
    from judge.grade import AXES

    scores = {}
    for f in sorted(root.glob("*/scores.jsonl")):
        rows = {}
        for r in map(json.loads, f.open()):
            if r.get("score") is not None:
                rows[r["id"]] = r  # the last grading of a build counts
        scores[f.parent.name] = rows
    if not scores:
        raise SystemExit(f"no scores.jsonl under {root}")
    common = set.intersection(*(set(v) for v in scores.values()))
    keys = [k for k, *_ in AXES]
    print(f"{len(common)} requests graded in all of: {', '.join(scores)}")
    print(f"{'condition':14s} {'total':>6s} " + " ".join(f"{k:>9s}" for k in keys) + "   n(interior)")
    for name, rows in scores.items():
        use = [rows[i] for i in sorted(common)]
        if not use:
            continue
        cells = []
        for k in keys:
            v = [r["axes"][k]["score"] for r in use if (r["axes"].get(k) or {}).get("score") is not None]
            cells.append(f"{statistics.mean(v):9.2f}" if v else f"{'-':>9s}")
        n_in = sum((r["axes"].get("interior") or {}).get("score") is not None for r in use)
        print(f"{name:14s} {statistics.mean(r['score'] for r in use):6.1f} " + " ".join(cells) + f"   {n_in}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="data/prompts/v2/eval.jsonl")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--efforts", nargs="+", default=["low", "medium"])
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("data/programs/teacher_ab"))
    ap.add_argument("--report", type=Path, help="print mean judge scores per condition from this grading folder")
    args = ap.parse_args()
    if args.report:
        return report(args.report)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
