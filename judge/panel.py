"""Grade all the builds of one request together, in one call, from a fixed set of pictures: the GRPO judge.

    uv run python -m judge.panel --run data/eval/groups_sft_v3_r2/samples.jsonl --out data/judge/grade/panel_a

A GRPO step samples several completions for one request and needs their rewards relative to each other. This
judge sees all of them at once: for each build the same eight views (judge/sheets.py) and its exact facts
(render/scene.py), and it scores each build on the axes of judge/grade.py (rubric and bands are shared with it).
The total is the weighted mean of the axes times 10, computed here. Two models (MODELS) each grade the group in
their own call and a build's score is the mean of their totals; if one of them fails, the other's stands. A
completion whose program produced no build is not shown to the judge and scores 0.

Why this and not the agentic judge of judge/grade.py: measured against 151 reference scores (judge/bench.py), one
call per group with fixed views agreed better with the reference and repeated itself far more closely from run to
run; two different models averaged agreed better than either alone. See PLAN.md for the numbers.

    scores = grade_group(prompt, builds, out_dir)   # builds: list of build dicts (None where the program failed)

The output folder gets, per build, <id>/ with the pictures and a trace.json that judge/viewer.py can show, and
scores.jsonl with one row per build.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from judge import grade as G
from judge.sheets import CLOSE_UP, VIEWS, make

MODELS = ("anthropic/claude-sonnet-5.5", "openai/gpt-6.1-terra")  # each grades the group; their totals are averaged

GIVEN = ("What you are given: the request; and for each build, exact facts about it (its extent, block counts and "
         "doors) and eight pictures of it, always the same views: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(VIEWS)) +
         ". Coordinates: +x is east, +z is south, +y is up, and y = 0 is the first layer above the ground.")
RULES = """Rules:
- Score only what is in the build, as the pictures and block counts show it.
- Every picture is framed to fit what it shows, so size on screen says nothing about real size; use the extent in the facts. Bigger or busier is not better by itself.
- Score the axes independently: a build can match the request and be crude, or be beautiful and wrong.
- Use the floor plan and the section for the inside: floors, rooms, furniture. Glass is hard to see in the pictures: use the block counts to tell a glazed wall from an open one.
- Evidence is one or two sentences naming what you saw and in which picture."""


def system(group: bool = True) -> str:
    axes = "\n".join(f"- {key} ({title}): {text}" for key, title, _, text in G.AXES)
    who = ("You are shown several builds made for the same request and grade each of them" if group
           else "You grade one build at a time")
    last = ("- Score every build on its own first, then compare them: the gaps between your scores should match how "
            "far apart the builds really are. Do not rank by the order they are shown in.\n- Answer by calling "
            "submit_all once, with one entry per build." if group else "- Answer by calling submit once.")
    given = GIVEN if group else GIVEN.replace("; and for each build, exact facts about it", "; exact facts about the build").replace(
        "pictures of it, always", "pictures of it, always")
    return (f"You grade Minecraft builds that a program generated from a player's text request. {who}, on these axes, "
            f"each from 0 to 10:\n\n{axes}\n\nThe same bands apply to every axis:\n{G.BANDS.strip()}\n\n{given}\n\n"
            f"{RULES}\n{last}")


SUBMIT = next(t for t in G.TOOLS if t["name"] == "submit")
SUBMIT_ALL = {"name": "submit_all", "description": "Give the final scores of every build. Call it exactly once.",
              "parameters": {"type": "object", "required": ["builds"], "properties": {"builds": {
                  "type": "array", "items": {"type": "object", "required": ["build"] + SUBMIT["parameters"]["required"],
                                             "properties": {"build": {"type": "string", "description": "the build's letter"},
                                                            **SUBMIT["parameters"]["properties"]}}}}}}


def build_part(pics: dict, title: str = "") -> list:
    part = [{"type": "text", "text": f"{title}Facts about the build:\n{pics['facts']}"}]
    for i, t in enumerate(pics["tiles"]):
        part.append({"type": "text", "text": f"Picture {i + 1}: {(VIEWS + [CLOSE_UP])[i]}"})
        part.append({"type": "image_url", "image_url": {"url": G.jpeg_url(t)}})
    return part


def client():
    import openai

    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("OPENROUTER_API_KEY is not set")
    return openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=4, timeout=180)


def ask(api, model: str, prompt_content: list, n: int, effort: str, tries: int, weights: dict | None) -> tuple[dict, dict, str | None]:
    """One model's scores for the n builds shown -> ({position: {"score", "axes", "summary"}}, usage, error)."""
    usage, error, got = {"cost": 0.0, "tokens_in": 0, "tokens_out": 0}, None, {}
    # Anthropic models refuse a forced tool call; left to choose, they call it
    choice = "auto" if model.startswith("anthropic/") else {"type": "function", "function": {"name": "submit_all"}}
    for _ in range(tries):  # an answer that cannot be read, or that leaves a build out, is asked for again
        try:
            resp = api.chat.completions.create(
                model=model, max_tokens=4000 * n, temperature=0.0,
                messages=[{"role": "system", "content": system()}, {"role": "user", "content": prompt_content}],
                tools=[{"type": "function", "function": SUBMIT_ALL}], tool_choice=choice,
                extra_body={"reasoning": {"effort": effort}, "usage": {"include": True}})
            u = resp.usage
            usage["cost"] += float(getattr(u, "cost", 0.0) or 0.0)
            usage["tokens_in"] += getattr(u, "prompt_tokens", 0) or 0
            usage["tokens_out"] += getattr(u, "completion_tokens", 0) or 0
            msg = resp.choices[0].message
            if msg.tool_calls:
                args = json.loads(msg.tool_calls[0].function.arguments)
            else:  # the scores as JSON in the text
                text = msg.content or ""
                args = json.loads(text[text.index("{"):text.rindex("}") + 1])
            got = {}
            for item in args.get("builds", []):
                if not isinstance(item, dict):
                    continue
                i = ord(str(item.get("build", "?")).strip().upper()[-1]) - 65
                axes = G.read_scores(item)
                if 0 <= i < n and G.combine(axes, weights) is not None:
                    got[i] = {"score": G.combine(axes, weights), "axes": axes, "summary": str(item.get("summary") or "")}
            if len(got) == n:
                return got, usage, None
            error = "the judge left a build out"
        except Exception as e:  # network, an empty reply, text that is not JSON
            error = f"{type(e).__name__}: {str(e)[:200]}"
    return got, usage, error


def entity_facts(build: dict, limit: int = 4) -> str:
    """One line on the people and animals a build placed with summon(), which the pictures do not draw."""
    by: dict = {}
    for e in build.get("entities") or []:
        by.setdefault(str(e.get("type", "")).replace("minecraft:", ""), []).append(e.get("pos") or [])
    if not by:
        return "People and animals placed: none."
    parts = []
    for kind, at in sorted(by.items(), key=lambda kv: -len(kv[1])):
        where = ", ".join("(" + ", ".join(str(int(v)) for v in p) + ")" for p in at[:limit])
        parts.append(f"{len(at)} {kind} at {where}{', ...' if len(at) > limit else ''}")
    return "People and animals placed: " + "; ".join(parts) + "."


ENTITY_NOTE = ("\n\nSome of these builds place people and animals (armor stands as posed figures, villagers, animals). "
               "They are not blocks, and the pictures draw each one as a simple stand-in at its exact position: a "
               "person is a thin post in the colour of its clothes or armour (plain wood for a bare armor stand, "
               "brown for a villager) with a pale head on top, a large animal a half-height block in its colour, a "
               "small animal a small box. A build that has any gets a ninth picture, a close-up of where most of "
               "them stand, and its facts list them all. Judge them as the people and animals they stand for: "
               "whether the request's ones are there, in sensible places and the right colours. Do not mark the "
               "stand-ins down for looking crude, and do not count them as blocks of the build.")


def grade_group(prompt: str, builds: list, out_dir: Path, ids: list[str] | None = None, models: tuple = MODELS,
                effort: str = "low", api=None, tries: int = 3, weights: dict | None = None) -> list[dict]:
    """Score the builds made for one request against each other -> one dict per build, in order:
    {"score" (0-100, the mean over the models; 0.0 for a missing build), "by_model": {model: score},
     "axes": {key: {"score" (mean over the models), "evidence"}}, "summary", "status"}."""
    ids = ids or [f"b{i + 1}" for i in range(len(builds))]
    out = [{"id": i, "score": 0.0, "axes": {}, "by_model": {}, "summary": "no build: the program failed",
            "status": "no build", "error": None} for i in ids]
    shown = [(n, b) for n, b in enumerate(builds) if b and b.get("blocks")]
    if not shown:
        return out
    pics = {n: make(b, Path(out_dir) / ids[n]) for n, b in shown}
    people = any(b.get("entities") for _, b in shown)  # only then: other groups are graded as before
    if people:
        pics = {n: {**pics[n], "facts": f"{pics[n]['facts']}\n{entity_facts(b)}"} for n, b in shown}
    content = [{"type": "text", "text": f"Request: {prompt}\n\nThere are {len(shown)} builds, named "
                                        f"{', '.join(chr(65 + i) for i in range(len(shown)))}."
                                        f"{ENTITY_NOTE if people else ''}"}]
    for i, (n, _) in enumerate(shown):
        content += build_part(pics[n], title=f"\n=== Build {chr(65 + i)} ===\n")
    api = api or client()
    t0 = time.time()
    with ThreadPoolExecutor(len(models)) as pool:
        answers = list(pool.map(lambda m: ask(api, m, content, len(shown), effort, tries, weights), models))
    seconds = round(time.time() - t0, 1)
    usage = {k: sum(a[1][k] for a in answers) for k in ("cost", "tokens_in", "tokens_out")}
    errors = "; ".join(f"{m}: {a[2]}" for m, a in zip(models, answers) if a[2]) or None
    for i, (n, b) in enumerate(shown):
        res = {m: a[0][i] for m, a in zip(models, answers) if i in a[0]}
        axes = {}
        for key, *_ in G.AXES:
            vals = [r["axes"][key]["score"] for r in res.values() if key in r["axes"] and r["axes"][key]["score"] is not None]
            if any(key in r["axes"] for r in res.values()):
                axes[key] = {"score": round(sum(vals) / len(vals), 2) if vals else None,
                             "evidence": " | ".join(f"[{m.split('/')[-1]}] {r['axes'][key]['evidence']}" for m, r in res.items() if key in r["axes"])}
        out[n] = {"id": ids[n], "status": "done" if res else "error", "error": errors,
                  "score": round(sum(r["score"] for r in res.values()) / len(res), 1) if res else None,
                  "by_model": {m: r["score"] for m, r in res.items()}, "axes": axes,
                  "summary": " | ".join(f"[{m.split('/')[-1]}] {r['summary']}" for m, r in res.items())}
        trace = {**out[n], "prompt": prompt, "model": " + ".join(m.split("/")[-1] for m in models), "rubric": G.VERSION,
                 "renderer": "soft", "judge": "panel", "group": [ids[m] for m, _ in shown], "looks": 0, "turns": len(models),
                 "seconds": seconds, **{k: (v / len(shown)) for k, v in usage.items()},
                 "steps": [{"type": "given", "text": f"Request: {prompt}\n\nGraded together with {len(shown) - 1} other "
                                                     f"builds of the same request, as build {chr(65 + i)}.\n\nFacts about the build:\n{pics[n]['facts']}",
                            "images": [[(VIEWS + [CLOSE_UP])[j], Path(t).name] for j, t in enumerate(pics[n]["tiles"])]}] +
                          ([{"type": "submit", "axes": axes, "summary": out[n]["summary"]}] if res else [])}
        (Path(out_dir) / ids[n] / "trace.json").write_text(json.dumps(trace, indent=1))
        out[n].update(cost=usage["cost"] / len(shown), seconds=seconds)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="a samples file from judge.groups; builds in <run>_builds/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="each grades every group; totals are averaged")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--jobs", type=int, default=4, help="groups graded at once")
    args = ap.parse_args()
    groups: dict[str, list[dict]] = {}
    for r in map(json.loads, args.run.open()):
        groups.setdefault(r.get("group") or r["id"], []).append(r)
    builds_dir = args.run.with_name(args.run.stem + "_builds")
    api = client()

    def one(rows: list[dict]) -> list[dict]:
        builds = [json.loads(p.read_text()) if (p := builds_dir / f"{r['id']}.json").exists() else None for r in rows]
        for r, b in zip(rows, builds):  # pictures one group at a time would also work; they are cached per build
            if b:
                make(b, args.out / r["id"])
        res = grade_group(rows[0]["prompt"], builds, args.out, ids=[r["id"] for r in rows], models=tuple(args.models),
                          effort=args.effort, api=api)
        return [{**x, "prompt": r["prompt"], "size": r.get("size"), "group": r.get("group"), "model": " + ".join(args.models),
                 "rubric": G.VERSION, "axes": {k: v for k, v in x["axes"].items()}} for r, x in zip(rows, res)]

    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool, (args.out / "scores.jsonl").open("w") as f:
        for rows, res in zip(groups.values(), pool.map(one, groups.values())):
            print(f"{rows[0].get('group')}  {rows[0]['prompt'][:60]}", flush=True)
            for x in res:
                f.write(json.dumps(x) + "\n")
                axes = " ".join(f"{k[:4]}={v['score']:g}" if v.get("score") is not None else f"{k[:4]}=n/a" for k, v in x["axes"].items())
                print(f"  {x['id']}: {x['score'] if x['score'] is not None else 'error'}  {axes}  {x.get('error') or ''}", flush=True)
            f.flush()
    cost = sum(x.get("cost", 0.0) for x in map(json.loads, (args.out / "scores.jsonl").open()))
    print(f"\n${cost:.4f}; rows in {args.out / 'scores.jsonl'}")


if __name__ == "__main__":
    main()
