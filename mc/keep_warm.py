"""Keep one GPU of the student running until a deadline, then let it scale to zero again.

The student (Builder in mc/modal_app.py, model checkpoints/xl2_r2_pos) normally scales to zero when idle, so the
first build after a quiet spell waits for a cold start. For a launch window this app keeps one container up:
every 15 minutes it sets the class's autoscaler to min_containers=1, which also undoes anything that turned it
off in between (the build server resets it when it starts; a redeploy of mc/modal_app.py resets it too). In the
hour after the deadline it sets min_containers=0 instead, and after that it leaves the setting alone, so a later
/build gpu on is not fought.

    KEEP_WARM_UNTIL=2026-12-18T04:15:00Z uv run modal deploy mc/keep_warm.py   # an H100 is ~$4.29/hour
    uv run modal app stop textcraft-keepwarm                                   # stop early (then: /build gpu off)
"""

import os
from datetime import datetime, timedelta, timezone

import modal

UNTIL = os.environ.get("KEEP_WARM_UNTIL", "")
MODEL = os.environ.get("KEEP_WARM_MODEL", "checkpoints/xl2_r2_pos")

app = modal.App("textcraft-keepwarm",
                image=modal.Image.debian_slim(python_version="3.12").env({"KEEP_WARM_UNTIL": UNTIL, "KEEP_WARM_MODEL": MODEL}))


def _builder():
    return modal.Cls.from_name("textcraft-build", "Builder")(model=os.environ["KEEP_WARM_MODEL"], think=False)


@app.function(schedule=modal.Period(minutes=15), timeout=120)
def tick() -> str:
    until = datetime.fromisoformat(os.environ["KEEP_WARM_UNTIL"].replace("Z", "+00:00"))
    now = datetime.now(timezone.utc)
    if now < until:
        b = _builder()
        b.update_autoscaler(min_containers=1)
        b.warm.spawn()  # start it now rather than at the autoscaler's next pass
        return f"kept on until {until.isoformat()}"
    if now < until + timedelta(hours=1):
        _builder().update_autoscaler(min_containers=0)
        return "deadline passed: scaling to zero"
    return "past the deadline: nothing to do"


@app.local_entrypoint()
def main() -> None:
    """Run one tick now (turns the GPU on straight away instead of at the next 15-minute mark)."""
    print(tick.remote())
