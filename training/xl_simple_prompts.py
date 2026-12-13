"""A GRPO prompt set the way the mod produces requests: a short thing a player types, rewritten for an xlarge build.

Step 1 writes the short requests with Claude from a fixed mix of tasks (MIX below), each from its own drawn hints, so
the spread over tasks is set here and not left to the writer. Step 2 passes each through the mod's rewriter
(mc.server.PromptImprover, xlarge, people and animals allowed), which is what the default student is sent in the game.
No redstone: the judge cannot see a mechanism work. Hints used by the eval set are not drawn.

Usage:
    uv run --env-file .env python -m training.xl_simple_prompts --out data/grpo/xl3_r1
        # writes seeds.jsonl (short requests) and prompts.jsonl (rewritten); rerunning fills only what is missing
    uv run --env-file .env python -m training.xl_simple_prompts --out data/grpo/xl3_on --seed 1 --batches 4 \\
        --avoid data/grpo/xl3_r1/prompts.jsonl      # a second set, dealt into four batches
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prompts import taxonomy as T
from training.xl_prompts import PEOPLE

# task -> prompts wanted
MIX = {"scene": 200, "structure": 200, "settlement": 130, "terrain": 130, "creature": 100, "player": 100,
       "vehicle": 70, "nature": 70}
PHRASING = {"terse": 0.45, "short": 0.55}  # player requests: 0.7 / 0.3, as in the distillation mix
WITH_LIFE = 0.25  # share of the short requests (creatures aside) that themselves name people or animals

STRUCTURES = ["house", "tower", "castle_fort", "religious", "civic_commercial", "infrastructure", "ruin_landmark",
              "scifi_modern"]
SETTLEMENTS = [
    "fishing village", "walled medieval town", "desert oasis town", "mountain village", "harbour town",
    "farming hamlet", "mining town", "nomad camp", "treehouse village", "stilt village over water", "castle town",
    "monastery complex", "frontier fort and trading post", "market town", "canal city district", "viking settlement",
    "wild west main street", "university campus", "space colony", "underwater city", "floating sky town",
    "pirate cove", "temple complex", "army camp", "logging camp", "caravanserai", "island resort", "favela hillside",
    "terraced rice village", "ice village", "dwarven hall city", "elven forest town", "cliffside town",
    "river port", "fairground", "shipyard and docks", "vineyard estate", "ranch", "research outpost", "ruined city",
    "roman town with a forum", "pueblo", "souk", "city block", "theme park", "zoo", "airport", "railway junction town",
]
VEHICLES = T.CATEGORIES["vehicle"] + [
    "viking longship", "galleon", "paddle steamer", "ocean liner", "battleship", "aircraft carrier", "fishing fleet",
    "zeppelin", "biplane", "jumbo jet", "space shuttle", "starship", "flying saucer", "walking machine", "tank",
    "wagon train", "royal carriage", "steam train on a viaduct", "tram", "cable car", "river barge", "junk",
    "cargo ship", "icebreaker", "lunar rover and lander", "mining drill machine", "giant siege tower",
]
NATURE = T.CATEGORIES["farm_nature"] + [
    "orchard", "vineyard", "botanical garden", "hedge maze", "japanese garden", "zen rock garden", "wheat farm",
    "cattle ranch", "sheep pasture", "horse paddock and stables", "bamboo grove", "autumn forest", "giant redwood grove",
    "lily pond", "koi pond garden", "cherry orchard", "pumpkin patch", "tulip fields", "city park", "royal gardens",
    "mushroom forest", "coral garden", "cactus garden", "tea plantation", "apiary meadow", "fish farm", "petting zoo",
    "safari park", "jungle canopy", "mangrove swamp", "rice paddies", "alpine meadow with a chalet",
]

BRIEFS = {
    **{k: T.KIND_BRIEFS[k] for k in ("scene", "creature", "terrain", "player")},
    "structure": "one building or built thing with its grounds: the subject hint, or a close, more specific variant.",
    "settlement": "a whole place made of many buildings: the settlement hint, in the setting hint when it fits.",
    "vehicle": "a vehicle as the centre of the build, in the place the setting hint gives (at sea, in dock, in the "
               "air, on its track), or a fitting one.",
    "nature": "a garden, a farm or a piece of living landscape: plants, water and paths first, buildings second.",
}

SYSTEM = """You write prompts for a dataset that trains a model to turn text into Minecraft builds.

Each prompt is the short thing a real player types to ask for a build, before anyone has thought about details. Every spec you are given has a task, hints, a style and a phrasing. For every spec, write exactly one prompt that:
- is the spec's task (the tasks are described in the user message) and uses its hints, or close variants of them when the hints do not fit together. Never copy a hint's wording mechanically: the hints are seeds, and the prompt should read as one person's idea,
- reflects the style (if style is "none", don't mention a style),
- suits a very large build (a 128-block plot) without saying so: never mention sizes, block counts, the plot or these rules,
- follows the requested phrasing. Keep it simple: no material lists, no measurements, no lists of features,
- when the hints say "life=yes", names the people or animals that are there (villagers, guards, a shepherd and sheep, horses in a paddock, fish, and so on) in a few words,
- describes what to build, not instructions, lore or questions.

Make the prompts in a batch clearly different from one another: vary subjects, wording and sentence openings. Some are lower case and casual, as typed in chat. Don't start prompts with "Build" or "Create" more than occasionally. Return them as JSON, one item per spec, with the spec's index."""

PHRASINGS = {k: T.PHRASINGS[k] for k in PHRASING}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["prompts"], "properties": {"prompts": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["index", "text"],
                               "properties": {"index": {"type": "integer"}, "text": {"type": "string"}}}}}}
MODEL = "claude-opus-5-5"


def hints(task: str, rng: random.Random) -> str:
    if task in ("scene", "creature", "terrain", "player"):
        return T._hints(task, rng)
    if task == "structure":
        cat = rng.choice(STRUCTURES)
        return f"category={cat}; subject={rng.choice(T.CATEGORIES[cat])}"
    if task == "settlement":
        return f"settlement={rng.choice(SETTLEMENTS)}; setting={rng.choice(T.SCENE_SETTINGS)}"
    if task == "vehicle":
        return f"vehicle={rng.choice(VEHICLES)}; setting={rng.choice(T.SCENE_SETTINGS + ['none'] * 20)}"
    return f"subject={rng.choice(NATURE)}"


def specs(seed: int, avoid: set[str], extra: float) -> list[dict]:
    """One spec per prompt in MIX plus `extra` of each task to cover losses; no hints twice, none from `avoid`."""
    rng, out, used = random.Random(seed), [], set(avoid)
    for task, n in MIX.items():
        for _ in range(round(n * (1 + extra))):
            for _ in range(200):
                h = hints(task, rng)
                if h not in used:
                    break
            used.add(h)
            style = "none" if task == "player" or rng.random() < 0.45 else rng.choice(T.STYLES)
            w = T.PHRASING_BY_KIND["player"] if task == "player" else PHRASING
            life = task != "creature" and rng.random() < WITH_LIFE
            out.append({"kind": task, "hints": h + ("; life=yes" if life else ""), "style": style,
                        "phrasing": T._weighted(rng, w), "life_asked": life})
    rng.shuffle(out)
    return [{**s, "spec_index": i} for i, s in enumerate(out)]


async def write_seeds(todo: list[dict], path: Path, batch: int = 25) -> float:
    import anthropic

    usage = [0, 0]
    sem = asyncio.Semaphore(8)
    async with anthropic.AsyncAnthropic(max_retries=5) as client:
        async def one(group: list[dict]) -> None:
            lines = ["Tasks:"] + [f"- {k}: {BRIEFS[k]}" for k in sorted({s["kind"] for s in group})]
            lines += ["\nPhrasing guide:"] + [f"- {k}: {v}" for k, v in PHRASINGS.items()] + ["\nSpecs:"]
            lines += [f"{i}. task={s['kind']}, hints: {s['hints']}, style={s['style']}, phrasing={s['phrasing']}"
                      for i, s in enumerate(group)]
            async with sem:
                try:
                    r = await client.beta.messages.create(
                        model=MODEL, max_tokens=16000, system=SYSTEM,
                        messages=[{"role": "user", "content": "\n".join(lines)}],
                        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
                        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
                    items = json.loads(next(b.text for b in r.content if b.type == "text"))["prompts"]
                except Exception as e:  # the rerun fills the gap
                    print(f"  batch failed: {e!r}")
                    return
            usage[0] += r.usage.input_tokens
            usage[1] += r.usage.output_tokens
            with path.open("a") as f:
                for it in items:
                    text = it["text"].strip()
                    if 0 <= it["index"] < len(group) and text and len(text) < 300:
                        f.write(json.dumps({"id": "sim" + uuid.uuid4().hex[:9], "prompt": text,
                                            **group[it["index"]]}) + "\n")

        await asyncio.gather(*(one(todo[i:i + batch]) for i in range(0, len(todo), batch)))
    return usage[0] / 1e6 * 4.0 + usage[1] / 1e6 * 20.0


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the round's folder")
    ap.add_argument("--eval", default="data/grpo/xl2_eval/prompts.jsonl", help="its hints are not drawn")
    ap.add_argument("--avoid", nargs="*", default=[], help="earlier sets' prompts.jsonl: their hints are not drawn either")
    ap.add_argument("--batches", type=int, default=0, help="also deal the set into <out>_b1 .. <out>_bN, each with "
                                                           "the same mix of tasks (online rounds)")
    ap.add_argument("--extra", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds_path = out / "seeds.jsonl"

    held = [json.loads(l) for f in [args.eval, *args.avoid] for l in open(f)]
    want = specs(args.seed, {r["hints"] for r in held if r.get("hints")}, args.extra)
    have = {json.loads(l)["spec_index"] for l in seeds_path.open()} if seeds_path.exists() else set()
    todo = [s for s in want if s["spec_index"] not in have]
    if todo:
        print(f"writing {len(todo)} short requests")
        print(f"short requests cost ${asyncio.run(write_seeds(todo, seeds_path)):.2f}")

    # one per spec, no two alike, none the same as an eval prompt; then MIX's count of each task
    taken = {norm(r.get("prompt_seed") or r.get("prompt_pool") or r["prompt"]) for r in held}
    rows, n = [], Counter()
    for r in sorted(map(json.loads, seeds_path.open()), key=lambda r: r["spec_index"]):
        key = norm(r["prompt"])
        if key in taken or n[r["kind"]] >= MIX[r["kind"]]:
            continue
        taken.add(key)
        n[r["kind"]] += 1
        rows.append(r)
    print(f"short requests kept: {len(rows)} {dict(n)}")
    if args.seeds_only:
        return

    from mc.server import PromptImprover

    improve = PromptImprover()
    done_path = out / "rewrites.jsonl"
    done = {r["id"]: r for r in map(json.loads, done_path.open())} if done_path.exists() else {}

    def rewrite(r: dict) -> dict | None:
        if r["id"] in done:
            return done[r["id"]]
        text, cost = improve(r["prompt"], "xlarge", 128, entities=True)
        if text == r["prompt"]:
            return None
        row = {"id": r["id"], "prompt": text, "cost": cost}
        with done_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    with ThreadPoolExecutor(8) as ex:
        new = list(ex.map(rewrite, rows))
    final = [{**r, "prompt_seed": r["prompt"], "prompt": w["prompt"], "size": "xlarge", "max_edge": 128,
              "prompt_source": "mod rewrite", "mentions_people": bool(PEOPLE.search(w["prompt"]))}
             for r, w in zip(rows, new) if w]
    random.Random(args.seed).shuffle(final)
    (out / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in final))
    if args.batches:
        dealt = sorted(final, key=lambda r: r["kind"])  # stable, so each batch is in shuffled order within a task
        for b in range(args.batches):
            folder = Path(f"{out}_b{b + 1}")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dealt[b::args.batches]))
    words = sorted(len(r["prompt"].split()) for r in final)
    print(f"{out}: {len(final)} prompts, {sum(r['mentions_people'] for r in final)} with people or animals, "
          f"kinds {dict(Counter(r['kind'] for r in final))}, median {words[len(words) // 2]} words, "
          f"rewriting cost ${sum(w['cost'] for w in new if w):.2f}")


if __name__ == "__main__":
    main()
