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
"""

import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("TEXTCRAFT_WEB_MODEL", "checkpoints/xl2_r2_pos")
DAILY = int(os.environ.get("TEXTCRAFT_WEB_DAILY", "300"))  # about $10-20 of GPU time at most
PER_HOUR = int(os.environ.get("TEXTCRAFT_WEB_PER_HOUR", "6"))
WARM_PER_HOUR = 4  # page opens that may start the GPU, per visitor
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
    def warm(request: Request):
        """Start the GPU now (a no-op if it is up), so a visitor who opens the page does not wait for a cold start
        when they build. Capped per visitor and per day, so it cannot be used to keep the GPU running."""
        day, hour = time.strftime("%Y%m%d", time.gmtime()), time.strftime("%Y%m%d%H", time.gmtime())
        ip_key, day_key = f"warm:{_client(request)}:{hour}", f"warm:{day}"
        if limits.get(day_key, 0) >= WARM_DAILY or limits.get(ip_key, 0) >= WARM_PER_HOUR:
            return {"ok": False}
        limits[ip_key] = limits.get(ip_key, 0) + 1
        limits[day_key] = limits.get(day_key, 0) + 1
        builder.backend.warm()
        return {"ok": True}

    @web.post("/build")
    async def build(request: Request):
        try:
            prompt = str((await request.json()).get("prompt", "")).strip()
        except (ValueError, AttributeError):
            prompt = ""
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
