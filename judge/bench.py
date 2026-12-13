"""Compare judge setups (model, prompt, what the judge is shown) against reference scores.

    uv run python -m judge.bench --setup flash_static --split tune --repeat 2
    uv run python -m judge.bench --report

The reference is one 0-100 score per build in data/judge/ref/labels_<run>.json (see judge/sheets.py for the
pictures they were made from). Runs are split into "tune" (used while changing prompts) and "test" (held out).
Every grading is cached in data/judge/bench/<setup>/<run>__<id>__r<k>.json, so repeating a command costs nothing.

A setup (SETUPS below) has:
  model     an OpenRouter model id
  mode      "static": one call per build with the fixed eight views; "group": one call per request with all of
            its builds; "agentic": judge.grade's loop with tools
  prompt    a key of PROMPTS (the system prompt)
  images    "tiles" (eight pictures) or "sheet" (one picture of all eight)
  effort, program (show the program?), temperature

The report gives, per setup and split, against the reference: r (Pearson over all builds), adv r (Pearson of
scores centred on their group's mean: what GRPO uses), pairs (share of within-group pairs the reference has
5 or more points apart that the setup orders the same way), MAE, bias, the noise of one grading (sd between
repeats, centred) and the cost per build.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from judge import grade as G
from judge.sheets import VIEWS, make

REF = Path("data/judge/ref")
OUT = Path("data/judge/bench")
SPLITS = {"tune": ["groups_sft_v3_r2", "groups_sft_v3_r2_b", "groups_sft_v3_r2_c", "groups_sft_v3_r2_d"],
          "test": ["groups_sft_v3_r2_e", "groups_sft_v3_r2_f"],
          "final": ["groups_sft_v3_r2_g", "groups_sft_v3_r2_h"]}
SPLITS["mine"] = SPLITS["test"] + SPLITS["final"]  # labels made without any ranking from the user
SPLITS["all"] = SPLITS["tune"] + SPLITS["mine"]

GIVEN = ("What you are given: the request; exact facts about the build (its extent, block counts and doors); and "
         "eight pictures of it, always the same views: " + "; ".join(f"({i + 1}) {v}" for i, v in enumerate(VIEWS)) +
         ". Coordinates: +x is east, +z is south, +y is up, and y = 0 is the first layer above the ground.")
RULES = """Rules:
- Score only what is in the build, as the pictures and block counts show it.
- Every picture is framed to fit what it shows, so size on screen says nothing about real size; use the extent in the facts. Bigger or busier is not better by itself.
- Score the axes independently: a build can match the request and be crude, or be beautiful and wrong.
- Use the floor plan and the section for the inside: floors, rooms, furniture. Glass is hard to see in the pictures: use the block counts to tell a glazed wall from an open one.
- Evidence is one or two sentences naming what you saw and in which picture."""


def static_v4() -> str:
    axes = "\n".join(f"- {key} ({title}): {text}" for key, title, _, text in G.AXES)
    return (f"You grade Minecraft builds that a program generated from a player's text request. You grade one build "
            f"at a time, on these axes, each from 0 to 10:\n\n{axes}\n\nThe same bands apply to every axis:\n"
            f"{G.BANDS.strip()}\n\n{GIVEN}\n\n{RULES}\n- Answer by calling submit once.")


PROMPTS = {"v4": static_v4}
SUBMIT = next(t for t in G.TOOLS if t["name"] == "submit")
# the same scores, but written after the reasons: what is there, what is wrong, then per axis the evidence and the score
REASON_FIRST = {"name": "submit", "description": SUBMIT["description"], "parameters": {
    "type": "object", "required": ["seen", "faults"] + [k for k, *_ in G.AXES] + ["summary"], "properties": {
        "seen": {"type": "string", "description": "what the build is, in two or three sentences: its parts and where they are, and which of the request's named elements you can find"},
        "faults": {"type": "string", "description": "what is missing from the request, unfinished, broken, flat or wrong; 'none' if nothing"},
        **{k: {"type": "object", "required": ["evidence", "score"], "properties": {
            "evidence": {"type": "string"},
            "score": {"type": ["number", "null"] if k == "interior" else "number", "minimum": 0, "maximum": 10}}} for k, *_ in G.AXES},
        "summary": {"type": "string", "description": "one sentence on the build as a whole"}}}}

SETUPS = {
    "flash_static": {"model": "z-ai/glm-5.3-flash", "mode": "static", "prompt": "v4", "images": "tiles"},
    "flash_sheet": {"model": "z-ai/glm-5.3-flash", "mode": "static", "prompt": "v4", "images": "sheet"},
    "flash_agentic": {"model": "z-ai/glm-5.3-flash", "mode": "agentic"},
}
DEFAULTS = {"effort": "low", "program": False, "temperature": 0.0, "images": "tiles", "max_tokens": 4000}


def register(path: Path) -> None:
    """More setups and prompts from a Python file: it may define SETUPS and PROMPTS (name -> text or function)."""
    if path.exists():
        scope: dict = {"G": G, "GIVEN": GIVEN, "RULES": RULES, "VIEWS": VIEWS, "static_v4": static_v4}
        exec(compile(path.read_text(), str(path), "exec"), scope)
        SETUPS.update(scope.get("SETUPS", {}))
        PROMPTS.update(scope.get("PROMPTS", {}))


# ---- data -------------------------------------------------------------------------------------------------------

def reference(runs: list[str]) -> dict:
    """{(run, id): {"score", "group", "prompt", "size"}} for the builds that have a reference score."""
    out = {}
    for run in runs:
        labels = REF / f"labels_{run}.json"
        if not labels.exists():
            continue
        scores = json.loads(labels.read_text())
        for r in map(json.loads, (Path("data/eval") / run / "samples.jsonl").open()):
            if r["id"] in scores:
                out[(run, r["id"])] = {"score": float(scores[r["id"]]["score"]), "group": f"{run}/{r.get('group') or r['id']}",
                                       "prompt": r["prompt"], "size": r.get("size", ""), "program": r.get("program", "")}
    return out


def pictures(run: str, bid: str, size: int = 512) -> dict:
    build = json.loads((Path("data/eval") / run / "samples_builds" / f"{bid}.json").read_text())
    return make(build, REF / run / bid if size == 512 else REF / f"tiles{size}" / run / bid, size)


# ---- calls ------------------------------------------------------------------------------------------------------

_clients: dict = {}
NEBIUS = "https://api.tokenfactory.nebius.com/v1"


def client(base: str = "https://openrouter.ai/api/v1"):
    if base not in _clients:
        import openai

        name = "NEBIUS_API_KEY" if "nebius" in base else "OPENROUTER_API_KEY"
        key = os.environ.get(name) or sys.exit(f"{name} is not set")
        _clients[base] = openai.OpenAI(base_url=base, api_key=key, max_retries=4, timeout=180 if "nebius" in base else 120)
    return _clients[base]


def system_of(cfg: dict) -> str:
    p = PROMPTS[cfg["prompt"]]
    return p() if callable(p) else p


def build_part(cfg: dict, run: str, bid: str, info: dict, title: str = "") -> list:
    pics = pictures(run, bid, cfg.get("tile", 512))
    text = f"{title}Facts about the build:\n{pics['facts']}"
    if cfg["program"]:
        text += f"\n\nThe program that produced it (comments removed):\n```python\n{G.strip_comments(info['program'])}\n```"
    part = [{"type": "text", "text": text}]
    if cfg["images"] == "sheet":
        part.append({"type": "text", "text": "The eight views in one picture, four across and two down, in the order listed:"})
        part.append({"type": "image_url", "image_url": {"url": G.jpeg_url(pics["sheet"])}})
    elif cfg["images"] == "halves":  # two pictures of four views each, at full size: for a 16-picture limit
        import base64
        import io

        from PIL import Image

        size = cfg.get("tile", 512)
        for h in range(2):
            im = Image.new("RGB", (2 * size, 2 * size), "white")
            for j, t in enumerate(pics["tiles"][4 * h:4 * h + 4]):
                im.paste(Image.open(t).convert("RGB").resize((size, size)), ((j % 2) * size, (j // 2) * size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=88)
            names = "; ".join(f"{'top left,top right,bottom left,bottom right'.split(',')[j]}: {VIEWS[4 * h + j]}" for j in range(4))
            part.append({"type": "text", "text": f"Views {4 * h + 1}-{4 * h + 4} in one picture ({names}):"})
            part.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
    else:
        for i, t in enumerate(pics["tiles"]):
            part.append({"type": "text", "text": f"Picture {i + 1}: {VIEWS[i]}"})
            part.append({"type": "image_url", "image_url": {"url": G.jpeg_url(t)}})
    return part


def examples(cfg: dict) -> list:
    """Reference groups with the reference scores, as message content: shown before the builds to grade."""
    keys = cfg.get("examples") or []
    if not keys:
        return []
    import base64
    import io

    from PIL import Image

    ref = reference(sorted({k.split("/")[0] for k in keys}))
    labels = {run: json.loads((REF / f"labels_{run}.json").read_text()) for run in {k.split("/")[0] for k in keys}}
    out = [{"type": "text", "text": "REFERENCE GROUPS. These were scored by the head judge after walking around the builds in "
            "the game. Learn the scale and the taste from them: what is rewarded, what is punished, and how far apart "
            "builds are placed. Each build is shown as one picture of the eight views (four across, two down, in the "
            "order listed)." + (" The head judge gives one total per build (0-100); your total is the weighted mean of "
                                "your axis scores times 10 (interior counts half), and it should land where the head "
                                "judge's would." if not cfg.get("tool") else "")}]
    for n, key in enumerate(keys, 1):
        run = key.split("/")[0]
        members = [(bid, info) for (r, bid), info in sorted(ref.items()) if info["group"] == key]
        out.append({"type": "text", "text": f"\n--- Reference group {n} ---\nRequest: {members[0][1]['prompt']}"})
        for i, (bid, info) in enumerate(members):
            im = Image.open(pictures(run, bid)["sheet"]).convert("RGB")
            w = cfg.get("example_width", 1536)
            im = im.resize((w, w // 2), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            out.append({"type": "text", "text": f"Build {chr(65 + i)}:"})
            out.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
        out.append({"type": "text", "text": "Head judge: " + " ".join(
            f"{chr(65 + i)} = {labels[run][bid]['score']} ({labels[run][bid]['reason']})" for i, (bid, _) in enumerate(members))})
    out.append({"type": "text", "text": "\n--- End of the reference groups. Now grade the following. ---\n"})
    return out


def ask(cfg: dict, messages: list, tool: dict) -> tuple[dict, dict]:
    nebius = "nebius" in cfg.get("base", "")
    extra = {} if nebius else {"usage": {"include": True}}
    if cfg["effort"] and not nebius:
        extra["reasoning"] = {"effort": cfg["effort"]}
    elif cfg["effort"] and cfg.get("reasoning_effort", True):
        extra["reasoning_effort"] = cfg["effort"]
    kw = {} if cfg["temperature"] is None else {"temperature": cfg["temperature"]}
    t0 = time.time()
    resp = client(cfg.get("base") or "https://openrouter.ai/api/v1").chat.completions.create(
        model=cfg["model"], max_tokens=cfg["max_tokens"], messages=messages,
        tools=[{"type": "function", "function": tool}],
        tool_choice=cfg.get("tool_choice") or {"type": "function", "function": {"name": tool["name"]}}, extra_body=extra, **kw)
    if not resp.choices:
        raise RuntimeError(f"empty response: {getattr(resp, 'error', None)}")
    msg = resp.choices[0].message
    if msg.tool_calls:
        args = json.loads(msg.tool_calls[0].function.arguments or "{}")
    else:  # some models answer in text even when a tool is forced
        text = msg.content or ""
        args = json.loads(text[text.index("{"):text.rindex("}") + 1])
    u = resp.usage
    cost = float(getattr(u, "cost", 0.0) or 0.0)
    if nebius:  # no cost in the reply: tokens times the listed prices ($ per 1M in, out)
        cost = ((getattr(u, "prompt_tokens", 0) or 0) * cfg["price"][0] + (getattr(u, "completion_tokens", 0) or 0) * cfg["price"][1]) / 1e6
    return args, {"cost": cost, "seconds": round(time.time() - t0, 1),
                  "tokens_in": getattr(u, "prompt_tokens", 0) or 0, "tokens_out": getattr(u, "completion_tokens", 0) or 0}


def result(args: dict, cfg: dict) -> dict:
    if isinstance(args.get("score"), (int, float)) and not any(k in args for k, *_ in G.AXES):  # a single 0-100 score
        return {"score": float(args["score"]), "axes": {}, "summary": str(args.get("reason") or args.get("summary") or "")}
    axes = G.read_scores(args)
    return {"score": G.combine(axes, cfg.get("weights")), "axes": {k: v["score"] for k, v in axes.items()},
            "summary": str(args.get("summary") or "")}


def grade_static(cfg: dict, run: str, bid: str, info: dict) -> dict:
    content = examples(cfg) + [{"type": "text", "text": f"Request: {info['prompt']}\n"}] + build_part(cfg, run, bid, info)
    tool = cfg.get("tool") or SUBMIT
    args, meta = ask(cfg, [{"role": "system", "content": system_of(cfg)}, {"role": "user", "content": content}], tool)
    return {**result(args, cfg), **meta}


def grade_group(cfg: dict, run: str, members: list[tuple[str, dict]], k: int = 1) -> dict:
    """One call for all builds of a request -> {id: result}."""
    if cfg.get("order") == "reverse_even" and k % 2 == 0:  # every second grading shows the builds in reverse order
        members = members[::-1]
    content = examples(cfg) + [{"type": "text", "text": f"Request: {members[0][1]['prompt']}\n\nThere are {len(members)} builds, "
                                        f"named {', '.join(chr(65 + i) for i in range(len(members)))}."}]
    for i, (bid, info) in enumerate(members):
        content += build_part(cfg, run, bid, info, title=f"\n=== Build {chr(65 + i)} ===\n")
    one = cfg.get("tool") or SUBMIT
    tool = {"name": "submit_all", "description": "Give the final scores of every build. Call it exactly once.",
            "parameters": {"type": "object", "required": ["builds"], "properties": {"builds": {
                "type": "array", "items": {"type": "object", "required": ["build"] + one["parameters"]["required"],
                                           "properties": {"build": {"type": "string", "description": "the build's letter"},
                                                          **one["parameters"]["properties"]}}}}}}
    args, meta = ask({**cfg, "max_tokens": cfg["max_tokens"] * max(1, len(members))},
                     [{"role": "system", "content": system_of(cfg)}, {"role": "user", "content": content}], tool)
    out = {}
    for item in args.get("builds", []):
        i = ord(str(item.get("build", "?")).strip().upper()[-1]) - 65
        if 0 <= i < len(members):
            out[members[i][0]] = {**result(item, cfg), **{k: (v / len(members) if k in ("cost", "tokens_in", "tokens_out") else v)
                                                          for k, v in meta.items()}}
    return out


def grade_agentic(cfg: dict, run: str, bid: str, info: dict, folder: Path) -> dict:
    judge = G.Judge(model=cfg["model"], effort=cfg["effort"] or "low")
    build = json.loads((Path("data/eval") / run / "samples_builds" / f"{bid}.json").read_text())
    t = G.grade(judge, info["prompt"], build, info["program"], folder, looks=cfg.get("looks", 4),
                grid=G.GRIDS.get(info["size"]))
    return {"score": t.get("score"), "axes": {k: v.get("score") for k, v in (t.get("axes") or {}).items()},
            "summary": t.get("summary") or "", "cost": t.get("cost", 0.0), "seconds": t.get("seconds", 0.0),
            "tokens_in": t.get("tokens_in", 0), "tokens_out": t.get("tokens_out", 0)}


def run_setup(name: str, runs: list[str], repeat: int, jobs: int) -> None:
    cfg = {**DEFAULTS, **SETUPS[name]}
    if cfg.get("tool") == "reason_first":
        cfg["tool"] = REASON_FIRST
    ref = reference(runs)
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    path = lambda run, bid, k: folder / f"{run}__{bid}__r{k}.json"

    def save(run, bid, k, res):
        if res.get("score") is not None:
            path(run, bid, k).write_text(json.dumps(res))

    def one(job):
        run, bid, k = job
        for attempt in (1, 2, 3):  # an answer that cannot be read is asked for again
            try:
                if cfg["mode"] == "agentic":
                    save(run, bid, k, grade_agentic(cfg, run, bid, ref[(run, bid)], folder / "traces" / f"{run}__{bid}__r{k}"))
                else:
                    save(run, bid, k, grade_static(cfg, run, bid, ref[(run, bid)]))
                return
            except Exception as e:
                if attempt == 3 or "400" in str(e):
                    print(f"  failed {bid} r{k}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                    return

    def group(job):
        run, gid, k = job
        members = [(bid, info) for (r, bid), info in sorted(ref.items()) if info["group"] == gid]
        for attempt in (1, 2, 3):
            try:
                got = grade_group(cfg, run, members, k)
                if len(got) < len(members) and attempt < 3:
                    continue
                for bid, res in got.items():
                    save(run, bid, k, res)
                return
            except Exception as e:
                if attempt == 3 or "400" in str(e):
                    print(f"  failed group {gid} r{k}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                    return

    for (run, bid) in ref:  # pictures first, one at a time (the renderer is already parallel)
        pictures(run, bid, cfg.get("tile", 512))
    if cfg["mode"] == "group":
        todo = sorted({(run, info["group"], k) for (run, bid), info in ref.items() for k in range(1, repeat + 1)
                       if not path(run, bid, k).exists()})
        fn = group
    else:
        todo = [(run, bid, k) for (run, bid) in ref for k in range(1, repeat + 1) if not path(run, bid, k).exists()]
        fn = one
    print(f"{name}: {len(todo)} calls to make", flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(fn, todo))


# ---- report -----------------------------------------------------------------------------------------------------

def corr(x, y) -> float:
    if len(x) < 3:
        return float("nan")
    mx, my = st.mean(x), st.mean(y)
    a = sum((p - mx) * (q - my) for p, q in zip(x, y))
    b = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return a / b if b else float("nan")


SKIP: set = set()  # groups left out of every measurement (those used as examples), so setups stay comparable


def measure(name: str, runs: list[str], repeats: int | None = None) -> dict | None:
    """Agreement of a setup's scores (the mean of its first `repeats` gradings; default all) with the reference."""
    ref = {k: v for k, v in reference(runs).items() if v["group"] not in SKIP}
    got: dict = {}
    costs, secs = [], []
    for key in ref:
        rs = []
        for p in sorted((OUT / name).glob(f"{key[0]}__{key[1]}__r*.json")):
            d = json.loads(p.read_text())
            rs.append(d["score"])
            costs.append(d.get("cost", 0.0))
            secs.append(d.get("seconds", 0.0))
        if rs:
            got[key] = rs[:repeats] if repeats else rs
    if len(got) < 5:
        return None
    keys = sorted(got)
    groups: dict = {}
    for k in keys:
        groups.setdefault(ref[k]["group"], []).append(k)
    mean = {k: st.mean(got[k]) for k in keys}
    cj, cr, ok, tot = [], [], 0, 0
    for ks in groups.values():
        if len(ks) < 2:
            continue
        mj, mr = st.mean(mean[k] for k in ks), st.mean(ref[k]["score"] for k in ks)
        cj += [mean[k] - mj for k in ks]
        cr += [ref[k]["score"] - mr for k in ks]
        for a in ks:
            for b in ks:
                if ref[a]["score"] - ref[b]["score"] >= 5:
                    tot += 1
                    ok += mean[a] > mean[b]
    # noise of one grading: sd of (run 1 - run 2) of centred scores, over sqrt 2
    d = []
    for ks in groups.values():
        ks2 = [k for k in ks if len(got[k]) >= 2]
        if len(ks2) >= 2:
            m1, m2 = st.mean(got[k][0] for k in ks2), st.mean(got[k][1] for k in ks2)
            d += [(got[k][0] - m1) - (got[k][1] - m2) for k in ks2]
    return {"n": len(keys), "of": len(ref), "runs": st.mean(len(got[k]) for k in keys),
            "r": corr([mean[k] for k in keys], [ref[k]["score"] for k in keys]), "adv_r": corr(cj, cr),
            "pairs": ok / tot if tot else float("nan"), "mae": st.mean(abs(mean[k] - ref[k]["score"]) for k in keys),
            "bias": st.mean(mean[k] - ref[k]["score"] for k in keys),
            "slope": (corr(cj, cr) * st.pstdev(cj) / st.pstdev(cr)) if cr and st.pstdev(cr) else float("nan"),
            "noise": (st.mean(x * x for x in d) ** 0.5 / 2 ** 0.5) if d else float("nan"),
            "cost": st.mean(costs), "seconds": st.mean(secs)}


def report(names: list[str], splits: list[str], repeats: int | None) -> None:
    for split in splits:
        print(f"\n{split}: {'setup':34s} {'n':>7s} {'runs':>4s} {'r':>5s} {'adv r':>5s} {'pairs':>5s} {'MAE':>5s} {'bias':>5s} {'gain':>5s} {'noise':>5s} {'$/build':>8s} {'sec':>5s}")
        rows = [(n, measure(n, SPLITS[split], repeats)) for n in names]
        for n, m in sorted([r for r in rows if r[1]], key=lambda r: -r[1]["adv_r"]):
            print(f"      {n:34s} {m['n']:3d}/{m['of']:<3d} {m['runs']:4.1f} {m['r']:5.2f} {m['adv_r']:5.2f} {m['pairs']:5.2f} "
                  f"{m['mae']:5.1f} {m['bias']:+5.1f} {m['slope']:5.2f} {m['noise']:5.1f} {m['cost']:8.4f} {m['seconds']:5.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", nargs="+", help="setups to run")
    ap.add_argument("--split", nargs="+", default=["tune"], choices=list(SPLITS))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--more", type=Path, default=Path("judge/bench_setups.py"), help="a file with more SETUPS and PROMPTS")
    ap.add_argument("--report", action="store_true", help="print the table for every setup that has results")
    ap.add_argument("--skip-examples", action="store_true", help="leave the groups any setup uses as examples out of the report")
    ap.add_argument("--first", type=int, help="in the report, use only each build's first N gradings")
    args = ap.parse_args()
    register(args.more)
    if args.skip_examples:
        SKIP.update(g for c in SETUPS.values() for g in c.get("examples", []))
    for name in args.setup or []:
        run_setup(name, [r for s in args.split for r in SPLITS[s]], args.repeat, args.jobs)
    if args.report or args.setup:
        names = args.setup if (args.setup and not args.report) else sorted(p.name for p in OUT.iterdir() if p.is_dir()) if OUT.exists() else []
        report(names, list(SPLITS) if args.report else args.split, args.first)


if __name__ == "__main__":
    main()
