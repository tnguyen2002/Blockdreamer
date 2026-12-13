"""Prompts for xlarge GRPO rounds on a student that can place people and animals (summon()).

Every prompt is asked for as an xlarge build, whatever size it had in the pool (as in the xlarge SFT sets), and none
was used to train the student. Each set is half pool prompts as they are, and half the request the mod would send:
the pool prompt's short form rewritten by the mod's rewriter for an xlarge build, with people and animals allowed
(mc.server.PromptImprover, entities=True). Rewrites that have people or animals in them are taken first, so that a
good share of each set asks for some. Kinds are drawn evenly from what is left of the pool; redstone is left out.

Usage:
    uv run --env-file .env python -m training.xl_prompts --seen <ids file> --out data/grpo/xl2_r1 data/grpo/xl2_r2 \\
        --eval data/grpo/xl2_eval --eval-base data/grpo/xl_eval/prompts.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PEOPLE = re.compile(
    r"\b(villagers?|farmers?|shepherds?|guards?|(black)?smiths?|fisher(man|men)|merchants?|shopkeepers?|figures?|"
    r"armou?r stands?|sheep|cows?|pigs?|chickens?|hens?|horses?|cats?|dogs?|wolf|wolves|goats?|donkeys?|mules?|llamas?|"
    r"fox(es)?|rabbits?|bees?|parrots?|camels?|knights?|soldiers?|monks?|priests?|miners?|sailors?|captains?|"
    r"librarians?|workers?|traders?|keepers?|riders?|axolotls?|turtles?|frogs?|pandas?|ocelots?|dolphins?|"
    r"clerics?|butchers?|masons?|fletchers?|cartographers?|sentr(y|ies)|archers?|herders?|pilgrims?|children)\b", re.I)
PLOT = re.compile(r"\b(16|32|64)[- ]block", re.I)  # a pool prompt that names its old, smaller plot


def spread(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n rows, taken in turn from each kind so that no kind crowds out the others."""
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    out, kinds = [], sorted(by)
    while len(out) < n and any(by.values()):
        for k in kinds:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="data/prompts/v2/train_detailed.jsonl")
    ap.add_argument("--seen", required=True, help="a file of prompt ids the student was trained on, one per line")
    ap.add_argument("--out", nargs="+", required=True, help="one folder per round")
    ap.add_argument("--n", type=int, default=320, help="prompts per round")
    ap.add_argument("--eval", help="folder for the eval set: --eval-base plus --eval-n new rewritten prompts")
    ap.add_argument("--eval-base", default="data/grpo/xl_eval/prompts.jsonl")
    ap.add_argument("--eval-n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from mc.server import PromptImprover

    rng = random.Random(args.seed)
    seen = set(Path(args.seen).read_text().split())
    held = [json.loads(l) for l in open(args.eval_base)]
    seen |= {r["id"] for r in held}
    pool = [r for r in map(json.loads, open(args.pool)) if r["id"] not in seen and r["kind"] != "redstone"]
    half, rounds = args.n // 2, len(args.out)
    plain = spread([r for r in pool if not PLOT.search(r["prompt"])], half * rounds, rng)
    taken = {r["id"] for r in plain}
    want = half * rounds + (args.eval_n if args.eval else 0)
    source = spread([r for r in pool if r["id"] not in taken], int(want * 1.5), rng)
    improve = PromptImprover()
    cost = 0.0

    def rewrite(r: dict) -> dict:
        text, c = improve(r.get("prompt_original") or r["prompt"], "xlarge", 128, entities=True)
        return {**r, "prompt_pool": r["prompt"], "prompt": text, "prompt_source": "mod rewrite", "_cost": c}

    with ThreadPoolExecutor(8) as ex:
        rewritten = list(ex.map(rewrite, source))
    cost = sum(r.pop("_cost") for r in rewritten)
    rewritten = [r for r in rewritten if r["prompt"] != (r.get("prompt_original") or r["prompt_pool"])]
    rewritten.sort(key=lambda r: not PEOPLE.search(r["prompt"]))  # stable: those with people or animals first
    rewritten = rewritten[:want]
    rng.shuffle(rewritten)

    def finish(rows: list[dict]) -> list[dict]:
        return [{**r, "size": "xlarge", "max_edge": 128, "size_pool": r["size"],
                 "prompt_source": r.get("prompt_source", "pool"),
                 "mentions_people": bool(PEOPLE.search(r["prompt"]))} for r in rows]

    def write(folder: str, rows: list[dict]) -> None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        words = sorted(len(r["prompt"].split()) for r in rows)
        print(f"{folder}: {len(rows)} prompts, {sum(r.get('mentions_people', False) for r in rows)} with people or "
              f"animals, kinds {dict(Counter(r['kind'] for r in rows))}, median {words[len(words) // 2]} words")

    for i, folder in enumerate(args.out):
        rows = finish(plain[i * half:(i + 1) * half] + rewritten[i * half:(i + 1) * half])
        rng.shuffle(rows)
        write(folder, rows)
    if args.eval:
        write(args.eval, [{**r, "prompt_source": "held-out set"} for r in held] + finish(rewritten[half * rounds:]))
    print(f"rewriting cost ${cost:.2f}")


if __name__ == "__main__":
    main()
