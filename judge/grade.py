"""Grade one build on several axes, with a judge that can look around it (the reward for GRPO).

The judge (a vision model on OpenRouter) gets the build request, exact facts about the build, the program that
made it with its comments removed, and five pictures of the whole build. It may then ask for more pictures or
block counts through tools (a view from any side, a cutaway, a view from inside, the blocks in a box), up to
--looks times, and finally submits a 0-10 score with evidence for each axis in AXES. The build's score is the
weighted mean of the axes that apply, times 10 (0-100); it is computed here, not by the judge.

    from judge.grade import Judge, grade
    result = grade(Judge(), prompt, build, program, out_dir)   # result["score"], result["axes"], result["steps"]

Everything the judge saw and did is kept in out_dir: the pictures, trace.json (rewritten after every turn) and
trace.html. To browse all gradings, and watch running ones: uv run python -m judge.viewer

Usage:
    uv run python -m judge.grade --run data/programs/opus_low_v2.jsonl --sample 5 --out data/judge/grade/pilot
    uv run python -m judge.grade --run data/programs/opus_low_v2.jsonl --ids ad4c50a1a1c2 --repeat 2 --out ...
    uv run python -m judge.grade --build build.json --prompt "a stone bridge" --program prog.py --out ...
--run reads a programs.generate file (id, prompt, program per row) and the builds in <run>_builds/<id>.json.
Each grading appends a row to <out>/scores.jsonl; with --repeat N every build is graded N times (test-retest).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import random
import sys
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from render.scene import CUTS, SIDES, LookError, Scene

VERSION = 4  # of the rubric below; kept in every trace. 2: stricter, after the first human labels (2026-12-06).
# 3: after in-game review of six sample groups (2026-12-07): what is asked must be there and finished, form over
# size and tidiness, a build must work as a place, and the top of the scale is used.
# 4: level raised to the reviewer's (a good build is 75-90, with described reference builds); open sides, bare
# rooms and a size limit missed by a few blocks are small faults; interior counts half.

# key, title, weight, what it covers. "interior" may be scored null (does not apply) and is then left out.
AXES = [
    ("request", "Matches the request", 1.0,
     "Is the thing that was asked for here? Start with the main subject and the parts that define it (an "
     "octopus's arms and eyes, the balloons of a balloon festival, a house's roof). If the subject or its defining "
     "parts are missing, buried, or cannot be made out, score 0-2: nothing else about the build makes up for it. "
     "If the subject is plainly there, start from 8 and move with the rest: every named element, material and "
     "colour clearly present is 9; each named element that is missing or too small to notice takes a point off. "
     "Be generous about how an element is done: a hut whose walls are posts, panes and railings is still a hut, "
     "a roof stepped rather than smoothly curved is still a curved roof. A width, height or count limit missed "
     "by a few blocks takes at most 1 point. A subject of a different kind (a temple where a cathedral was asked) "
     "is at most 3. Faults of craft belong to the other axes."),
    ("structure", "Structure and form", 1.0,
     "Is it a finished, well-formed version of the thing? In this order: (1) Finished: a build that looks "
     "abandoned part-way (a roof cut off before its ridge, a body without its limbs, a storey left as a stub) is "
     "0-3. Open sides are not unfinished: a pavilion-like hut or a tower of posts and glass is a style. (2) Form: "
     "it should have real three-dimensional shape and the proportions of the thing. Living things and natural "
     "forms should curve, taper and bend; arms that sweep and coil look alive, arms that are straight columns "
     "look like a toy. Flat (a scene that barely leaves the ground), squashed, too short, stiff or cylindrical "
     "form is 3-5, however large and tidy it is. An ambitious shape with flaws beats a safe flat one: stray or "
     "floating pieces cost a point, not the axis. (3) It works as a place: doors open onto free space and a way "
     "on (the facts list every door), rooms have a floor, and parts the request joins (a dock out from a porch) "
     "really meet. A blocked door, a room with no floor or a broken connection each take 2 points off. A whole, "
     "well-proportioned build with none of these faults is 8; one local flaw on a convincing form (a flat top on "
     "a good creature) still leaves it at 8-9. Size and block count earn nothing by themselves."),
    ("detail", "Detail and craft", 1.0,
     "How much is going on across the whole build: mixed, textured surfaces (several related blocks varied across "
     "a wall, a deck or a rock face), depth and trim, functional details that fit the subject (rods and pistons on "
     "an engine, railings and lanterns on a dock), shaped terrain. A build with a considered palette and a handful "
     "of fitting details (lanterns, railings, trim, a textured deck) is 7-8; rich detail over the whole build is "
     "9. Plain secondary parts or bare ground around it take 1 point, not more. Large surfaces of a single block "
     "over most of the build, with no trim, is 3-5."),
    ("interior", "Inside and hidden parts", 0.5,
     "The spaces you cannot see from outside, and the enclosed or hollow spaces the request asks for (rooms, but "
     "also a cave, a tunnel, a cellar). If the request asks for such a space and it is not there, score 3 or lower. "
     "For buildings: a space a player can walk into, with floors on every storey, is 6 even when it is bare; some "
     "furniture or fittings is 7-8; furnished like the place it is, 9. A room with no floor (you look down onto "
     "the ground or the water) is 0-2. Open sides do not lower this. Look before scoring this. Give null when the "
     "build has no space a player could stand in and the request does not call for one: statues, creatures, "
     "vehicles and rockets too small to enter, trees, terrain."),
    ("look", "Overall look", 1.0,
     "Standing in front of it in the game, does it convince and would a player stop to look? Life and character "
     "count most: a creature that seems to move, a scene with depth, a building with presence. Complete and like "
     "the request but nothing special is a 7; attractive with character is 8; alive and striking is 9. Stiff or "
     "cartoonish is 5; flat, or looking unfinished, is 2-4."),
]
BANDS = """0-2  absent, broken, or missing its point
3-4  poor: unfinished, flat or crude
5-6  passable: recognisable and whole, but stiff, squashed, plain, or with a serious fault
7    good: complete and like the request, nothing special
8    very good: convincing and well made; small faults are fine here
9    excellent: alive, rich, would make a player stop; one visible flaw is still a 9
10   flawless; rare

These builds come from a small model, and the scale is set for them: a build that does the main things right belongs at 8, not at 5 or 6. Reference builds, with the score an experienced player gave each after walking around it in the game:
- 90: a giant octopus with eyes, eight arms that curve and coil, suckers and a splash ring; it looks alive. Its one fault: the head is flat on top where it should be round.
- 80: a small elven townhouse of the requested logs and moss, three floors, a stepped dark roof and two balconies with lanterns. Its sides are partly open posts and glass, its rooms are bare, and it is a few blocks wider than asked. All of that is acceptable at 80.
- 70: a beach hut on stilts with a thatched roof, a porch and a nicely textured dock out to a boat. The hut is more open deck than room. Decent, not perfect.
- about 65: a steam locomotive that is complete and looks like the request but has nothing special about it.
- about 50: the same things with a door that cannot be used because blocks stand in front of it; or a locomotive that is too short and looks squashed; or an octopus with stiff straight arms and a cylindrical body.
- 30-40: a house whose roof is cut off, unfinished; a swamp scene that lies flat on the ground; a hut whose room has no floor and whose dock does not reach it.
- 20 or less: the subject's defining parts are missing: an octopus with no arms or eyes, a balloon festival with no balloons.

What matters most, in order: the subject and its defining parts are there; the build is finished; its form is right and alive; it works as a place; then detail and texture. Open walls, bare rooms, plain ground and untextured surfaces are small faults: together they move a build from 9 to 8 or from 8 to 7, never below a build that is unfinished, flat or missing its subject. Builds that differ only in small ways should get nearly the same scores; keep big gaps for big differences."""

SYSTEM = f"""You grade Minecraft builds that a program generated from a player's text request. You grade one build at a time, on these axes, each from 0 to 10:

{chr(10).join(f"- {key} ({title}): {text}" for key, title, _, text in AXES)}

The same bands apply to every axis:
{BANDS}

What you are given: the request; exact facts about the build (its extent and block counts); the program that produced it, with comments removed; and five pictures of the whole build. Coordinates: +x is east, +z is south, +y is up, and y = 0 is the first layer above the ground.

Rules:
- Score only what is in the build, as the pictures and block counts show it. The program is a map for finding things (where a room or a detail should be), not evidence that they exist or look right. Names in the program prove nothing.
- Every picture is framed to fit what it shows, so size on screen says nothing about real size; use the extent in the facts. Bigger or busier is not better by itself.
- Score the axes independently: a build can match the request and be crude, or be beautiful and wrong.
- Before scoring, check what the five pictures cannot show. You have up to {{looks}} looks through the tools: view (any side, any distance), cutaway (remove one side to see a floor plan or a section), inside (stand in a room) and blocks_in (count the blocks in a box). Use them where they could change a score: enclosed spaces, small details the request names, anything that looks wrong from afar. Do not spend looks on what you can already see.
- Score interior from what a cutaway or an inside look showed you. If the build has enclosed spaces and you did not manage to see into them, say so in the evidence and score interior 3 or lower; what the program says it places inside does not count.
- Follow the way a player would take: from the ground to the door, through it, and along any route the request names (onto the porch, out along the dock). Look at the places where two parts are supposed to join, and down at the floor when you are inside.
- The pictures show the game's textures and block shapes. Glass is hard to see in them: use the block counts to tell a glazed wall from an open one.
- Finish by calling submit once. Evidence is one or two sentences naming what you saw, including which picture or look showed it."""

TOOLS = [
    {"name": "view", "description": "A picture looking at a point from a compass side. Use it to get close to a detail or to see a face square-on.",
     "parameters": {"type": "object", "required": ["x", "y", "z", "side"], "properties": {
         "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number", "description": "the point to look at"},
         "side": {"type": "string", "enum": list(SIDES), "description": "where the camera stands relative to the point: n is north of it, looking south"},
         "pitch": {"type": "number", "description": "degrees above the horizon, -10 to 90 (default 20; 90 is straight down)"},
         "distance": {"type": "number", "description": "blocks from the point to the camera (default: far enough to see the whole build)"}}}},
    {"name": "cutaway", "description": "Remove every block beyond a position on one side, and look at what is left from that side. remove=above with y gives a floor plan seen from above; remove=south with z (or north; east/west with x) gives a section through the build.",
     "parameters": {"type": "object", "required": ["remove", "position"], "properties": {
         "remove": {"type": "string", "enum": list(CUTS)},
         "position": {"type": "integer", "description": "the y (above), z (north, south) or x (east, west) of the last layer that is kept"}}}},
    {"name": "inside", "description": "A wide picture from player eye height, standing on an empty position and looking in a compass direction. Use it inside rooms.",
     "parameters": {"type": "object", "required": ["x", "y", "z", "facing"], "properties": {
         "x": {"type": "integer"}, "y": {"type": "integer", "description": "the level the player's feet are on"}, "z": {"type": "integer"},
         "facing": {"type": "string", "enum": list(SIDES), "description": "the direction to look in"},
         "pitch": {"type": "number", "description": "degrees up (negative: down), default 0"}}}},
    {"name": "blocks_in", "description": "Count the blocks in a box, by type. Text only, no picture. Use it to settle what something is made of or whether a space is empty.",
     "parameters": {"type": "object", "required": ["x1", "y1", "z1", "x2", "y2", "z2"], "properties": {
         k: {"type": "integer"} for k in ("x1", "y1", "z1", "x2", "y2", "z2")}}},
    {"name": "submit", "description": "Give the final scores. Call it exactly once, when you have looked at what you need.",
     "parameters": {"type": "object", "required": [key for key, *_ in AXES] + ["summary"], "properties": {
         **{key: {"type": "object", "required": ["score", "evidence"], "properties": {
             "score": {"type": ["number", "null"] if key == "interior" else "number", "minimum": 0, "maximum": 10},
             "evidence": {"type": "string"}}} for key, *_ in AXES},
         "summary": {"type": "string", "description": "one sentence on the build as a whole"}}}},
]
GRIDS = {"small": 16, "medium": 32, "large": 64, "xlarge": 128}  # blocks per side, by size name
PICTURE_TOOLS = ("view", "cutaway", "inside")
PROGRAM_LIMIT = 16000  # characters of program the judge is shown


def strip_comments(source: str) -> str:
    """The program without comments and blank lines: what a comment claims must not reach the judge."""
    try:
        cuts = {}
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                cuts[tok.start[0]] = tok.start[1]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return source
    lines = []
    for n, line in enumerate(source.splitlines(), 1):
        line = (line[:cuts[n]] if n in cuts else line).rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def combine(axes: dict, weights: dict | None = None) -> float | None:
    """0-100: the weighted mean of the axis scores that apply (None when a required axis is missing)."""
    total = weight_sum = 0.0
    for key, _, w, _ in AXES:
        w = (weights or {}).get(key, w)
        score = (axes.get(key) or {}).get("score")
        if score is None:
            if key != "interior":
                return None
            continue
        total += w * max(0.0, min(10.0, float(score)))
        weight_sum += w
    return round(10 * total / weight_sum, 1) if weight_sum else None


def jpeg_url(path: Path) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Judge:
    """The model behind the judge: one chat-completions call per turn, through OpenRouter."""

    def __init__(self, model: str = "z-ai/glm-5.3-flash", effort: str = "low", max_tokens: int = 4000, client=None) -> None:
        if client is None:
            import openai

            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                sys.exit("OPENROUTER_API_KEY is not set")
            client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=5, timeout=600)
        self.client, self.model, self.effort, self.max_tokens = client, model, effort, max_tokens

    def turn(self, messages: list, force_submit: bool = False) -> dict:
        """One model turn -> {"text", "reasoning", "calls": [{"id", "name", "args"}], "message", usage numbers}."""
        resp = self.client.chat.completions.create(
            model=self.model, max_tokens=self.max_tokens, temperature=0.0, messages=messages,
            tools=[{"type": "function", "function": t} for t in TOOLS],
            tool_choice={"type": "function", "function": {"name": "submit"}} if force_submit else "auto",
            extra_body={"reasoning": {"effort": self.effort}, "usage": {"include": True}},
        )
        if not resp.choices:
            raise RuntimeError(f"empty response: {getattr(resp, 'error', None)}")
        msg = resp.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append({"id": c.id, "name": c.function.name, "args": args})
        keep = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            keep["tool_calls"] = [{"id": c.id, "type": "function",
                                   "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                  for c in msg.tool_calls]
        u = resp.usage
        return {"text": msg.content or "", "reasoning": getattr(msg, "reasoning", None) or "", "calls": calls,
                "message": keep, "tokens_in": getattr(u, "prompt_tokens", 0) or 0,
                "tokens_out": getattr(u, "completion_tokens", 0) or 0, "cost": float(getattr(u, "cost", 0.0) or 0.0)}


def run_tool(scene: Scene, name: str, args: dict) -> tuple[str, Path | None]:
    """Carry out one look. Returns the text for the judge and, for a picture, its path. Raises LookError."""
    try:
        if name == "view":
            path, caption = scene.view((args["x"], args["y"], args["z"]), args["side"], args.get("pitch", 20.0),
                                       args.get("distance"))
        elif name == "cutaway":
            path, caption = scene.cutaway(args["remove"], args["position"])
        elif name == "inside":
            path, caption = scene.inside(args["x"], args["y"], args["z"], args["facing"], args.get("pitch", 0.0))
        elif name == "blocks_in":
            return scene.blocks_in(*(args[k] for k in ("x1", "y1", "z1", "x2", "y2", "z2"))), None
        else:
            raise LookError(f"there is no tool called {name}")
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, LookError):
            raise
        raise LookError(f"bad arguments for {name}: {e}") from None
    return caption, path


def read_scores(args: dict) -> dict:
    axes = {}
    for key, *_ in AXES:
        v = args.get(key)
        if isinstance(v, dict):
            score = v.get("score")
            axes[key] = {"score": float(score) if isinstance(score, (int, float)) else None,
                         "evidence": str(v.get("evidence") or "")}
        elif isinstance(v, (int, float)):  # a bare number instead of {score, evidence}
            axes[key] = {"score": float(v), "evidence": ""}
    return axes


def grade(judge: Judge, prompt: str, build: dict, program: str, out_dir: Path, looks: int = 4,
          weights: dict | None = None, renderer: str = "auto", size: int = 768, meta: dict | None = None,
          grid: int | None = None) -> dict:
    """Grade one build. Returns {"score" (0-100 or None), "axes", "summary", "steps", "looks", "cost", ...}."""
    out_dir = Path(out_dir)
    t0 = time.time()
    steps: list[dict] = []
    usage = {"turns": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0}
    result = {"score": None, "axes": {}, "summary": "", "error": None}
    with Scene(build, out_dir, size=size, renderer=renderer) as scene:
        overview = scene.overview()
        code = strip_comments(program or "")
        if len(code) > PROGRAM_LIMIT:
            code = code[:PROGRAM_LIMIT] + "\n... (the rest of the program is cut off)"
        room = f"\nThe program was given a grid of {grid} x {grid} x {grid} blocks to build in." if grid else ""
        intro = (f"Request: {prompt}\n\nFacts about the build:\n{scene.facts()}{room}\n\n"
                 f"The program (comments removed):\n```python\n{code}\n```\n\nFive pictures of the whole build follow.")
        content = [{"type": "text", "text": intro}]
        for label, path in overview:
            content += [{"type": "text", "text": f"The build {label}:"},
                        {"type": "image_url", "image_url": {"url": jpeg_url(path)}}]
        messages = [{"role": "system", "content": SYSTEM.replace("{looks}", str(looks))},
                    {"role": "user", "content": content}]
        steps.append({"type": "given", "text": intro, "images": [[label, path.name] for label, path in overview]})

        def snapshot(status: str) -> dict:
            """The trace so far, also written to trace.json so judge.viewer can follow a grading as it runs."""
            trace = {**(meta or {}), "prompt": prompt, "model": judge.model, "rubric": VERSION, "renderer": scene.renderer,
                     "status": status, **result,
                     "looks": used, **{k: round(v, 6) if isinstance(v, float) else v for k, v in usage.items()},
                     "seconds": round(time.time() - t0, 1), "steps": steps}
            part = out_dir / "trace.json.tmp"
            part.write_text(json.dumps(trace, indent=1))
            part.replace(out_dir / "trace.json")
            return trace

        used = failed = 0
        snapshot("running")
        for turn in range(looks + 4):  # looks, a few failed or text-only turns, and the submit
            last = turn == looks + 3 or used >= looks
            try:
                out = judge.turn(messages, force_submit=last)
            except Exception as e:  # noqa: BLE001 - the grading fails, the caller decides what that is worth
                result["error"] = f"{type(e).__name__}: {e}"
                break
            usage["turns"] += 1
            for k in ("tokens_in", "tokens_out", "cost"):
                usage[k] += out[k]
            messages.append(out["message"])
            if out["text"] or out["reasoning"]:
                steps.append({"type": "thinking", "text": out["text"], "reasoning": out["reasoning"]})
            if not out["calls"]:
                messages.append({"role": "user", "content": "Use a tool to look, or call submit with your scores."})
                snapshot("running")
                continue
            pictures, submitted = [], False
            for call in out["calls"]:
                name, args = call["name"], call["args"]
                step = {"type": "look", "tool": name, "args": args}
                if args is None:
                    reply = "The arguments were not valid JSON."
                elif name == "submit":
                    axes = read_scores(args)
                    score = combine(axes, weights)
                    if score is None:
                        reply = "A score is missing: every axis needs {score, evidence}; only interior may be null."
                    else:
                        result.update(score=score, axes=axes, summary=str(args.get("summary") or ""))
                        step, reply, submitted = {"type": "submit", "axes": axes, "summary": result["summary"]}, "Recorded.", True
                elif used >= looks:
                    reply = f"You have used all {looks} looks. Call submit now."
                else:
                    try:
                        reply, path = run_tool(scene, name, args)
                        used += 1
                        if path is not None:
                            step["image"] = path.name
                            pictures.append((reply, path))
                        reply += f" ({looks - used} look{'s' if looks - used != 1 else ''} left.)"
                    except LookError as e:  # the judge asked for something impossible: tell it; the first two are free
                        failed += 1
                        used += failed > 2
                        reply = f"That did not work: {e}." + (f" ({looks - used} looks left.)" if failed > 2 else "")
                    except RuntimeError as e:
                        reply = f"The renderer failed ({e}); score from what you have."
                step["result"] = reply
                steps.append(step)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
            snapshot("running")
            if submitted:
                break
            if pictures:  # tool results are text only: the pictures follow in a user message
                content = []
                for caption, path in pictures:
                    content += [{"type": "text", "text": caption}, {"type": "image_url", "image_url": {"url": jpeg_url(path)}}]
                messages.append({"role": "user", "content": content})
        else:
            result["error"] = "the judge never submitted scores"
        trace = snapshot("done")
    (out_dir / "trace.html").write_text(trace_html(trace))
    return trace


# ---- showing a trace --------------------------------------------------------------------------------------------

def trace_text(trace: dict) -> str:
    """A trace as plain text, for the terminal."""
    lines = [f"REQUEST  {trace['prompt']}", f"JUDGE    {trace['model']}, pictures from the {trace['renderer']} renderer"]
    n = 0
    for s in trace["steps"]:
        if s["type"] == "given":
            lines.append(f"GIVEN    facts, the program and {len(s['images'])} pictures: " + ", ".join(i[1] for i in s["images"]))
        elif s["type"] == "thinking":
            text = " ".join((s["text"] or s["reasoning"]).split())
            lines.append(f"THINKS   {text[:600]}{'...' if len(text) > 600 else ''}")
        elif s["type"] == "look":
            n += 1
            args = ", ".join(f"{k}={v}" for k, v in (s["args"] or {}).items())
            lines.append(f"LOOK {n}   {s['tool']}({args})")
            lines.append(f"         -> {s['result']}" + (f"  [{s['image']}]" if s.get("image") else ""))
        elif s["type"] == "submit":
            for key, title, *_ in AXES:
                a = s["axes"].get(key) or {}
                score = "n/a" if a.get("score") is None else f"{a['score']:g}"
                lines.append(f"SCORE    {title:24s} {score:>4}   {a.get('evidence', '')}")
            lines.append(f"SUMMARY  {s['summary']}")
    if trace.get("error"):
        lines.append(f"ERROR    {trace['error']}")
    lines.append(f"TOTAL    {trace['score']} / 100   ({trace['looks']} looks, {trace['turns']} turns, "
                 f"{trace['tokens_in']} tokens in, {trace['tokens_out']} out, ${trace['cost']:.4f}, {trace['seconds']} s)")
    return "\n".join(lines)


def trace_html(trace: dict) -> str:
    """A trace as a page, with the pictures (they sit next to it in the same folder)."""
    e = html.escape
    img = lambda name, cap="": f'<figure><img src="{e(name)}" loading="lazy"><figcaption>{e(cap)}</figcaption></figure>'  # noqa: E731
    body = [f"<h1>{e(str(trace['score']))} / 100</h1><p class=req>{e(trace['prompt'])}</p>",
            f"<p class=meta>{e(trace['model'])} · {e(trace['renderer'])} renderer · {trace['looks']} looks · "
            f"{trace['turns']} turns · {trace['tokens_in']} tokens in, {trace['tokens_out']} out · "
            f"${trace['cost']:.4f} · {trace['seconds']} s</p>"]
    if trace.get("error"):
        body.append(f"<p class=err>{e(trace['error'])}</p>")
    for s in trace["steps"]:
        if s["type"] == "given":
            body.append("<section><h2>Given</h2><div class=row>" + "".join(img(n, c) for c, n in s["images"]) +
                        f"</div><details><summary>Facts and program</summary><pre>{e(s['text'])}</pre></details></section>")
        elif s["type"] == "thinking":
            body.append(f"<section><h2>Judge</h2><p>{e(s['text'] or s['reasoning'])}</p></section>")
        elif s["type"] == "look":
            args = ", ".join(f"{k}={v}" for k, v in (s["args"] or {}).items())
            body.append(f"<section><h2>Look: {e(s['tool'])}({e(args)})</h2><p>{e(s['result'])}</p>" +
                        (f"<div class=row>{img(s['image'])}</div>" if s.get("image") else "") + "</section>")
        elif s["type"] == "submit":
            rows = "".join(f"<tr><td>{e(title)}</td><td class=n>{'n/a' if (a := s['axes'].get(key) or {}).get('score') is None else format(a['score'], 'g')}</td>"
                           f"<td>{e(a.get('evidence', ''))}</td></tr>" for key, title, *_ in AXES)
            body.append(f"<section><h2>Scores</h2><table>{rows}</table><p>{e(s['summary'])}</p></section>")
    css = ("body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}"
           "h1{margin:0}h2{font-size:1rem;margin:0 0 .4rem}.req{font-size:1.1rem}.meta{color:#666}.err{color:#b00}"
           "section{border-top:1px solid #ddd;padding:1rem 0}.row{display:flex;flex-wrap:wrap;gap:8px}"
           "figure{margin:0;width:340px}img{width:100%;border:1px solid #ccc}figcaption{font-size:.8rem;color:#666}"
           "pre{white-space:pre-wrap;background:#f6f6f6;padding:1rem;font-size:12px}table{border-collapse:collapse}"
           "td{padding:.3rem .8rem .3rem 0;vertical-align:top;border-bottom:1px solid #eee}.n{font-weight:600;text-align:right}")
    return f"<!doctype html><meta charset=utf-8><title>Judge trace</title><style>{css}</style>{''.join(body)}"


# ---- command line -----------------------------------------------------------------------------------------------

def load_jobs(args) -> list[dict]:
    if args.build:
        if not args.prompt:
            sys.exit("--build needs --prompt")
        return [{"id": args.build.stem, "prompt": args.prompt, "build": args.build, "size": args.grid,
                 "grid": GRIDS.get(args.grid),
                 "program": args.program.read_text() if args.program else ""}]
    builds = args.builds_dir or args.run.with_name(args.run.stem + "_builds")
    rows = [r for r in map(json.loads, args.run.open()) if r.get("program") and (builds / f"{r['id']}.json").exists()]
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids)]
    elif args.sample:
        rows = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    return [{"id": r["id"], "prompt": r["prompt"], "build": builds / f"{r['id']}.json", "program": r["program"],
             "size": r.get("size"), "grid": r.get("max_edge") or GRIDS.get(r.get("size"))}
            for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="a programs.generate file; builds are read from <run>_builds/")
    src.add_argument("--build", type=Path, help="one build JSON file (needs --prompt)")
    ap.add_argument("--builds-dir", type=Path)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt")
    ap.add_argument("--program", type=Path)
    ap.add_argument("--grid", choices=("small", "medium", "large", "xlarge"), help="with --build: the size it was asked at")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="z-ai/glm-5.3-flash")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--looks", type=int, default=4, help="how many times the judge may look around")
    ap.add_argument("--repeat", type=int, default=1, help="grade every build this many times")
    ap.add_argument("--weights", default="", help="axis weights, e.g. request=2,interior=0.5 (default: all 1)")
    ap.add_argument("--renderer", default="auto", choices=("auto", "node", "soft"))
    ap.add_argument("--size", type=int, default=768, help="pixels per side of each picture")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quiet", action="store_true", help="print one line per grading instead of the trace")
    args = ap.parse_args()

    weights = {k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(",") if kv)}
    unknown = set(weights) - {key for key, *_ in AXES}
    if unknown:
        sys.exit(f"unknown axis in --weights: {', '.join(sorted(unknown))}")
    jobs = [(j, n) for j in load_jobs(args) for n in range(args.repeat)]
    if not jobs:
        sys.exit("nothing to grade")
    judge = Judge(args.model, args.effort)
    args.out.mkdir(parents=True, exist_ok=True)

    def one(item) -> dict:
        job, n = item
        name = job["id"] if args.repeat == 1 else f"{job['id']}_r{n + 1}"
        try:
            trace = grade(judge, job["prompt"], json.loads(job["build"].read_text()), job["program"],
                          args.out / name, args.looks, weights, args.renderer, args.size,
                          {"id": job["id"], "size": job.get("size")}, job.get("grid"))
        except Exception as e:  # noqa: BLE001 - one bad build must not stop the rest
            trace = {"score": None, "error": f"{type(e).__name__}: {e}", "axes": {}, "looks": 0, "cost": 0.0}
        return {"id": job["id"], "run": n + 1, "dir": name, **trace}

    total = 0.0
    with ThreadPoolExecutor(max(1, args.jobs)) as ex, (args.out / "scores.jsonl").open("a") as f:
        for row in ex.map(one, jobs):
            total += row.get("cost") or 0.0
            f.write(json.dumps({k: v for k, v in row.items() if k != "steps"}) + "\n")
            f.flush()
            if args.quiet or "steps" not in row:
                axes = " ".join(f"{k}={'n/a' if (v.get('score')) is None else format(v['score'], 'g')}" for k, v in row["axes"].items())
                print(f"{row['dir']}: {row['score']}  {axes}  {row.get('error') or ''}", flush=True)
            else:
                print(f"\n=== {row['dir']} ({args.out / row['dir'] / 'trace.html'})\n{trace_text(row)}", flush=True)
    print(f"\n{len(jobs)} gradings, ${total:.4f}; rows in {args.out / 'scores.jsonl'}")


if __name__ == "__main__":
    main()
