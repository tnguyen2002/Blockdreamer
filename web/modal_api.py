"""The web demo's live builds: a small public API on Modal in front of the deployed student.

POST /build {"prompt": "..."} streams the same events as the build server's /build/stream (mc/server.py), one
JSON object per line: start, blocks (set/remove as the model writes), final. It runs the build server's own
Builder.build_stream on the student that /build uses (checkpoints/xl2_r2_pos on the textcraft-build app), so a
web build is made exactly like an in-game one. The model's program runs in the dsl sandbox in this CPU container,
which holds no secrets.

Spending is capped: each visitor gets PER_HOUR builds an hour and everyone together DAILY builds a day (UTC);
past either, /build answers 429 and the page stays a gallery. Opening the try page calls POST /warm, which starts
the GPU while the visitor types (capped too). Nothing here keeps a GPU warm: the student's container scales to
zero ten minutes after its last build.

    uv run modal deploy web/modal_api.py          # prints the URL; put it in web/public/config.js
    GET <url>/status                               # {"live", "left_today", "left_hour", "per_hour"}
    POST <url>/warm                                # start the GPU ahead of a build
    POST <url>/build/stream, /build {size...}, GET /health, POST /gpu   # the build server's API, for the mod
"""

import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("TEXTCRAFT_WEB_MODEL", "checkpoints/xl2_r2_pos")
# raised while the GPU is kept on for the launch (mc/keep_warm.py): a build then adds almost no GPU cost
DAILY = int(os.environ.get("TEXTCRAFT_WEB_DAILY", "1000"))
PER_HOUR = int(os.environ.get("TEXTCRAFT_WEB_PER_HOUR", "12"))
WARM_PER_HOUR = 8  # page opens and Minecraft joins that may start the GPU, per visitor
WARM_DAILY = 400  # and for everyone: at most ~400 cold starts (~$60) a day, far fewer in practice
MAX_PROMPT = 400

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "fastapi[standard]", "openai")  # openai: the client for the prompt rewriter on OpenRouter
    .env({"TEXTCRAFT_WEB_MODEL": MODEL, "TEXTCRAFT_WEB_DAILY": str(DAILY), "TEXTCRAFT_WEB_PER_HOUR": str(PER_HOUR)})
    .add_local_python_source("dsl", "mc", "programs", "render")
    .add_local_dir(REPO / "dsl", "/root/dsl", ignore=lambda p: p.suffix not in (".json", ".md"))  # tables, specs
)
app = modal.App("textcraft-web", image=image)
# OPENROUTER_API_KEY for the prompt rewriter (mc.server.PromptImprover); without it builds go ahead unrewritten
REWRITER = modal.Secret.from_name("openrouter", required_keys=["OPENROUTER_API_KEY"])
limits = modal.Dict.from_name("textcraft-web-limits", create_if_missing=True)


def _client(request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _take(ip: str) -> str | None:
    """Count one build against the visitor's hour and the day; the reason it is refused, or None."""
    day, hour = time.strftime("%Y%m%d", time.gmtime()), time.strftime("%Y%m%d%H", time.gmtime())
    if limits.get(f"day:{day}", 0) >= DAILY:
        return "Live building is resting for today: everyone used up today's builds. Try the gallery, or come back tomorrow."
    if limits.get(f"ip:{ip}:{hour}", 0) >= PER_HOUR:
        return f"That's {PER_HOUR} builds this hour from you. Give someone else a turn and try again in a bit."
    limits[f"day:{day}"] = limits.get(f"day:{day}", 0) + 1  # not atomic: a burst can pass the cap by a few
    limits[f"ip:{ip}:{hour}"] = limits.get(f"ip:{ip}:{hour}", 0) + 1
    return None


@app.function(timeout=10 * 60, scaledown_window=60, secrets=[REWRITER])
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse

    from mc.server import IMPROVE_MODEL, STUDENT_SYSTEM, Builder, ModalBackend, PromptImprover

    # the build server's defaults for /build, plus its prompt rewriter: the student was trained on detailed
    # requests, so a visitor's short one is first rewritten into a detailed one (as /build improve does in game)
    builder = Builder(ModalBackend(MODEL, system=STUDENT_SYSTEM, summon=True), n=1, tries=2, temp=0.7, min_p=0.05,
                      max_tokens=12288, improver=PromptImprover(IMPROVE_MODEL))
    web = FastAPI()
    web.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    @web.get("/status")
    def status(request: Request):
        """Whether live building is open, and how many builds are left: today for everyone, this hour for the caller."""
        day, hour = time.strftime("%Y%m%d", time.gmtime()), time.strftime("%Y%m%d%H", time.gmtime())
        left = max(0, DAILY - limits.get(f"day:{day}", 0))
        mine = max(0, PER_HOUR - limits.get(f"ip:{_client(request)}:{hour}", 0))
        return {"live": left > 0, "left_today": left, "left_hour": min(mine, left), "per_hour": PER_HOUR}

    @web.post("/warm")
    async def warm(request: Request):
        """Start the GPU now (a no-op if it is up), so a visitor who opens the page, or a player who joins a world
        with the mod, does not wait for a cold start. {"wait": true} (the mod) returns once it is up. Capped per
        visitor and per day, so it cannot be used to keep the GPU running."""
        try:
            wait = bool((await request.json()).get("wait"))
        except Exception:
            wait = False
        day, hour = time.strftime("%Y%m%d", time.gmtime()), time.strftime("%Y%m%d%H", time.gmtime())
        ip_key, day_key = f"warm:{_client(request)}:{hour}", f"warm:{day}"
        if limits.get(day_key, 0) >= WARM_DAILY or limits.get(ip_key, 0) >= WARM_PER_HOUR:
            return {"ok": False, "backend": "modal"}
        limits[ip_key] = limits.get(ip_key, 0) + 1
        limits[day_key] = limits.get(day_key, 0) + 1
        if wait:
            import asyncio
            t0 = time.time()
            await asyncio.to_thread(builder.backend.warm, True)
            return {"ok": True, "backend": "modal", "seconds": round(time.time() - t0, 1)}
        builder.backend.warm()
        return {"ok": True, "backend": "modal"}

    # ---- the Minecraft mod: the build server's API (mc/server.py), so players need no server and no keys ----

    @web.get("/health")
    def health():
        return {"ok": True, "backend": "modal", "gpu_on": False, "models": ["default"], "public": True}

    @web.post("/gpu")
    def gpu():
        return {"ok": False, "error": "the public server keeps its own GPU running; nothing to turn on or off"}

    def mod_request(body: dict) -> tuple[dict | None, str | None]:
        """A /build or /build/stream body from the mod -> the build's arguments, or why it is refused."""
        prompt = str(body.get("prompt", "")).strip()
        if not 3 <= len(prompt) <= MAX_PROMPT:
            return None, f"describe a build in 3 to {MAX_PROMPT} characters"
        if body.get("model") not in (None, "", "default"):
            return None, (f"the {body['model']} model isn't available on the public server; run your own build "
                          "server (see the install guide) to use it")
        if body.get("animate") or body.get("references"):
            return None, "animate and refs need your own build server and keys (see the install guide)"
        refine = body.get("refine")
        if refine is not None and not (isinstance(refine, dict) and refine.get("program") and refine.get("prompt")):
            return None, '"refine" needs the earlier build\'s "program" and "prompt"'
        share = body.get("batch")
        return {"prompt": prompt, "refine": refine, "share": share if isinstance(share, str) else None,
                "asked": bool(body.get("improve"))}, None

    def mod_events(args: dict):
        """The build's events for the mod. Every request is rewritten into a detailed one first (the student
        was trained on those); the rewrite is shown only when the player asked for it (/build improve)."""
        for ev in builder.build_stream(args["prompt"], "xlarge", improve=True, refine=args["refine"],
                                       share=args["share"]):
            if ev["type"] == "prompt":
                print(f"[mod] rewritten {args['prompt'][:60]!r} -> {ev['prompt'][:160]!r}", flush=True)
                if not args["asked"]:
                    continue
            ev = {k: v for k, v in ev.items() if k not in ("_build", "rounds", "animation")}  # program: for /refine
            if ev["type"] == "final":
                print(f"[mod] ok={ev['ok']} {json.dumps(ev.get('info'))} {args['prompt'][:80]!r}", flush=True)
            yield ev

    @web.post("/build/stream")
    async def build_stream(request: Request):
        try:
            body = await request.json()
            args, why = mod_request(body if isinstance(body, dict) else {})
        except ValueError:
            args, why = None, "the request was not JSON"
        why = why or _take(_client(request))

        def events():
            if why:  # in the stream, as the mod reads it: a final event that failed
                yield json.dumps({"type": "final", "ok": False, "error": why}) + "\n"
                return
            try:
                for ev in mod_events(args):
                    yield json.dumps(ev) + "\n"
            except Exception as e:
                yield json.dumps({"type": "final", "ok": False, "error": f"{type(e).__name__}"}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @web.post("/build")
    async def build(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = {}
        body = body if isinstance(body, dict) else {}
        if "size" in body:  # the mod with streaming turned off ("stream": false): the whole build in one reply
            args, why = mod_request(body)
            why = why or _take(_client(request))
            if why:
                return {"ok": False, "error": why}
            import asyncio
            out = await asyncio.to_thread(builder.build, args["prompt"], "xlarge", "default", True, args["refine"],
                                          False, args["share"])
            if not args["asked"]:
                out.pop("improved_prompt", None)
            out.pop("_rewritten_prompt", None)
            out.pop("rounds", None)
            return out
        prompt = str(body.get("prompt", "")).strip()
        if not 3 <= len(prompt) <= MAX_PROMPT:
            return JSONResponse({"error": f"Describe a build in 3 to {MAX_PROMPT} characters."}, status_code=400)
        refused = _take(_client(request))
        if refused:
            return JSONResponse({"error": refused}, status_code=429)

        def events():
            try:
                for ev in builder.build_stream(prompt, "xlarge", improve=True):
                    if ev["type"] == "prompt":  # the rewritten request: the page shows only what the visitor typed
                        print(f"[web] rewritten {prompt[:60]!r} -> {ev['prompt'][:160]!r}", flush=True)
                        continue
                    ev = {k: v for k, v in ev.items() if k not in ("_build", "rounds", "program", "animation")}
                    if ev["type"] == "final":
                        print(f"[web] ok={ev['ok']} {json.dumps(ev.get('info'))} {prompt[:80]!r}", flush=True)
                    yield json.dumps(ev) + "\n"
            except Exception as e:  # the stream has started: report it in band
                yield json.dumps({"type": "final", "ok": False, "error": f"{type(e).__name__}"}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    return web
