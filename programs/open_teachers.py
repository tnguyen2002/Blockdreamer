"""How good are open-weight models at writing build programs, by the GRPO group judge?

Each model (served by Nebius Token Factory, NEBIUS_API_KEY) writes one program per request with the teacher's
system prompt (programs.generate.SYSTEM), with no repair turn. Reasoning is turned off where the model allows it
(NO_THINKING): a teacher that scores the student's tokens cannot reason first. Their builds for a request are then judged
together, blind and in shuffled order, with one sample of the student for the same request as a reference,
by the judge of the GRPO rounds (training.grpo_round groups -> judge/panel.py).

    uv run python -m programs.open_teachers gen                     # <out>/gen/<model>.jsonl, resumable
    uv run python -m programs.open_teachers mix                     # <out>/samples.jsonl
    uv run python -m training.grpo_round groups data/eval/open_teachers --jobs 3
    uv run python -m programs.open_teachers report

A candidate teacher for on-policy distillation has to be open-weight, because the student's own samples are
scored under the teacher's distribution.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import urllib.request
from pathlib import Path

from programs.generate import SYSTEM, extract_program, user_message

API = "https://api.tokenfactory.nebius.com/v1"
MODELS = ("moonshotai/Kimi-K3.1-Pro", "deepseek-ai/DeepSeek-V4-Pro-0813", "zai-org/GLM-5.4", "MiniMaxAI/MiniMax-M3",
          "meta-models/muse-spark-open", "Qwen/Qwen3.8-27B")
# these answer without a reasoning phase when asked to; the other three reason before every answer and it cannot be turned off
NO_THINKING = {"moonshotai/Kimi-K3.1-Pro", "zai-org/GLM-5.4", "Qwen/Qwen3.8-27B"}
STUDENT = "student (sft_v3_ministral8b)"


def slug(model: str) -> str:
    return model.split("/")[-1]


def prices(key: str) -> dict:
    req = urllib.request.Request(f"{API}/models?verbose=true", headers={"Authorization": f"Bearer {key}"})
    data = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return {m["id"]: (float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])) for m in data if m.get("pricing")}


async def gen(args) -> None:
    import openai

    key = os.environ.get("NEBIUS_API_KEY") or sys.exit("NEBIUS_API_KEY is not set")
    api = openai.AsyncOpenAI(base_url=API, api_key=key, max_retries=4, timeout=1200)
    price = prices(key)
    rows = [json.loads(l) for l in open(args.prompts)][:args.n]
    (args.out / "gen").mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(args.concurrency)

    async def one(model: str, r: dict, f) -> None:
        async with gate:
            row = {"id": r["id"], "model": model, "text": "", "error": None}
            try:
                resp = await api.chat.completions.create(
                    model=model, max_tokens=args.max_tokens,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(r)}],
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}} if model in NO_THINKING else None)
                u, c = resp.usage, resp.choices[0]
                row.update(text=c.message.content or "", stop=c.finish_reason, tokens_in=u.prompt_tokens, thinking=model not in NO_THINKING,
                           tokens_out=u.completion_tokens,
                           cost=u.prompt_tokens * price[model][0] + u.completion_tokens * price[model][1])
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            f.write(json.dumps(row) + "\n")
            f.flush()

    async def per_model(model: str) -> None:
        path = args.out / "gen" / f"{slug(model)}.jsonl"
        kept = [json.loads(l) for l in path.open()] if path.exists() else []
        kept = [x for x in kept if not x.get("error")]  # failed calls are tried again
        path.write_text("".join(json.dumps(x) + "\n" for x in kept))
        done = {x["id"] for x in kept}
        with path.open("a") as f:
            await asyncio.gather(*(one(model, r, f) for r in rows if r["id"] not in done))
        got = [json.loads(l) for l in path.open()]
        ok = [x for x in got if not x.get("error")]
        print(f"{slug(model):<28} {len(ok)}/{len(rows)} replies, {sum(bool(extract_program(x['text'])) for x in ok)} with a program, "
              f"${sum(x.get('cost', 0) for x in ok):.2f}, mean output tokens {statistics.mean([x['tokens_out'] for x in ok] or [0]):.0f}"
              + (f"; errors: {[x['error'][:80] for x in got if x.get('error')][:2]}" if len(ok) < len(got) else ""), flush=True)

    await asyncio.gather(*(per_model(m) for m in args.models))


def mix(args) -> None:
    """One sample per model and one of the student per request, shuffled, in the format of grpo_round's samples."""
    student = {r["id"]: r for r in map(json.loads, open(args.student))}
    replies = {}
    for m in args.models:
        path = args.out / "gen" / f"{slug(m)}.jsonl"
        replies[m] = {x["id"]: x["text"] for x in map(json.loads, path.open()) if not x.get("error")}
    rng = random.Random(args.seed)
    n = 0
    with (args.out / "samples.jsonl").open("w") as f:
        for r in map(json.loads, open(args.prompts)):
            if r["id"] not in student or any(r["id"] not in replies[m] for m in args.models):
                continue
            items = [(m, replies[m][r["id"]]) for m in args.models] + [(STUDENT, student[r["id"]]["samples"][0])]
            rng.shuffle(items)
            f.write(json.dumps({**r, "samples": [t for _, t in items], "source": [s for s, _ in items]}) + "\n")
            n += 1
    print(f"{n} requests with a reply from every model -> {args.out / 'samples.jsonl'}")


def report(args) -> None:
    rows = {r["id"]: r for r in map(json.loads, (args.out / "samples.jsonl").open())}
    scores = [s for s in map(json.loads, (args.out / "scores.jsonl").open()) if all(x is not None for x in s["rewards"])]
    per: dict[str, list[float]] = {}
    by_size: dict[str, dict[str, list[float]]] = {}
    for s in scores:
        r = rows[s["group"]]
        for src, x in zip(r["source"], s["rewards"]):
            per.setdefault(src, []).append(x)
            by_size.setdefault(src, {}).setdefault(r["size"], []).append(x)
    cost = {}
    for m in args.models:
        got = [json.loads(l) for l in (args.out / "gen" / f"{slug(m)}.jsonl").open()]
        cost[m] = (statistics.mean(x.get("cost", 0) for x in got), statistics.mean(x.get("tokens_out", 0) for x in got))
    sizes = ("small", "medium", "large", "xlarge")
    print(f"{len(scores)} requests judged; one build per model per request\n")
    print(f"{'model':<30} {'mean':>6} {'±se':>5} {'ran':>5} {'of builds':>9}  " + " ".join(f"{z:>7}" for z in sizes) + "   $/build  out tokens")
    for src, xs in sorted(per.items(), key=lambda kv: -statistics.mean(kv[1])):
        built = [x for x in xs if x > 0]
        se = statistics.stdev(xs) / len(xs) ** 0.5
        c = f"{cost[src][0]:8.3f}  {cost[src][1]:10.0f}" if src in cost else ""
        name = slug(src) + ("" if src in NO_THINKING or src == STUDENT else " (reasons)")
        print(f"{name:<30} {statistics.mean(xs):6.1f} {se:5.1f} {100 * len(built) / len(xs):4.0f}% {statistics.mean(built or [0]):9.1f}  "
              + " ".join(f"{statistics.mean(by_size[src].get(z) or [0]):7.1f}" for z in sizes) + f"   {c}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gen", "mix", "report"))
    ap.add_argument("--out", type=Path, default=Path("data/eval/open_teachers"))
    ap.add_argument("--prompts", default="data/grpo/p1_eval/prompts.jsonl", help="held-out requests")
    ap.add_argument("--student", default="data/grpo/p1_eval/base.jsonl", help="the student's samples for the same requests")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=48000)
    ap.add_argument("--concurrency", type=int, default=40, help="requests in flight over all models")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "gen":
        asyncio.run(gen(args))
    else:
        {"mix": mix, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
