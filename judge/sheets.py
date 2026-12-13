"""A fixed set of pictures of a build, the same for every build: what a judge without tools is shown.

    uv run python -m judge.sheets --run data/eval/groups_sft_v3_r2/samples.jsonl --out data/judge/ref

For each build that exists this writes <out>/<run folder>/<id>/ with the eight views as separate pictures, one
sheet.png of all eight (four across, two down, in the order of VIEWS) and facts.txt (Scene.facts()).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

VIEWS = ["from the south-east, above", "from the north-west, above", "from straight above (north is up)",
         "from the south, at eye level", "from the east, at eye level", "from the north, at eye level",
         "floor plan: everything above 40% of the height removed, from above",
         "section: the south half removed, seen from the south"]
CLOSE_UP = "close-up of where most of the build's people and animals stand"  # a ninth view, for builds that have any


def make(build: dict, out: Path, size: int = 512) -> dict:
    """Render the views of one build -> {"tiles": [paths], "sheet": path, "facts": text}. Skips work already done."""
    from PIL import Image

    from render.scene import Scene

    done = out / "done.json"
    if done.exists():
        d = json.loads(done.read_text())
        return {"tiles": [Path(p) for p in d["tiles"]], "sheet": Path(d["sheet"]), "facts": d["facts"]}
    from judge.standins import focus, with_standins

    plain, build = build, with_standins(build)  # people and animals drawn as stand-ins; the facts are without them
    with Scene(build, out, renderer="soft", size=size) as s:
        over = [p for _, p in s.overview(("se", "nw"))]  # se, nw, top: only the corners that are shown
        c = [(lo + hi) / 2 for lo, hi in zip(s.lo, s.hi)]
        tiles = over + [s.view(c, side, 8)[0] for side in ("s", "e", "n")]
        for remove, at in (("above", max(1, int(s.hi[1] * 0.4))), ("south", int(c[2]))):
            try:
                tiles.append(s.cutaway(remove, at)[0])
            except Exception:  # nothing left after the cut
                tiles.append(over[0])
        spot = focus(plain)
        if spot:
            tiles.append(s.view(spot[0], spot[1], 30, 22)[0])
        facts = s.facts() if build is plain else Scene(plain, out, renderer="soft", size=size).facts()
    sheet = Image.new("RGB", (4 * size, 2 * size), "white")
    for i, t in enumerate(tiles[:8]):
        sheet.paste(Image.open(t).convert("RGB"), ((i % 4) * size, (i // 4) * size))
    sheet.save(out / "sheet.png")
    (out / "facts.txt").write_text(facts)
    done.write_text(json.dumps({"tiles": [str(t) for t in tiles], "sheet": str(out / "sheet.png"), "facts": facts}))
    return {"tiles": tiles, "sheet": out / "sheet.png", "facts": facts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/judge/ref"))
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    for run in args.run:
        n = 0
        for r in map(json.loads, run.open()):
            p = run.with_name(run.stem + "_builds") / f"{r['id']}.json"
            if p.exists():
                make(json.loads(p.read_text()), args.out / run.parent.name / r["id"], args.size)
                n += 1
        print(f"{run.parent.name}: {n} builds", flush=True)


if __name__ == "__main__":
    main()
