"""Score a model on the held-out xlarge build requests without any API: does its program produce a build?

For every eval request and every seed the model writes one reply (transformers, sampled at --temp with min_p
0.05, thinking off). The reply's program is run in the sandbox (dsl.execute) on the request's grid with the
usual time limit. A request counts as built when the program runs to the end and places at least one block.
The score is the share of requests built, as a percentage, averaged over the seeds.

It needs torch, transformers and numpy only (the public Halo image has them), one GPU, and no tokens: the
model and the eval requests are public. The judged score of the builds (a vision model ranks the pictures of
blind groups, training/grpo_round.py) needs an OpenRouter key and is reported separately.

--reference picks what the model is told about the building functions:
    full      the whole function reference as the system prompt (programs.generate.SYSTEM), for a model that
              has never seen them, such as the base model
    student   the short system line the textcraft students were trained with (mc.server.STUDENT_SYSTEM)
    auto      full for a hub release under mistralai/ or Qwen/, student for anything else (the default)

Usage:
    python -m training.eval_builds --model mistralai/Ministral-3-8B-Instruct-2512-BF16
    python -m training.eval_builds --model <hub id or folder of a textcraft student> --seeds 0 1 2
Writes <out>/samples.jsonl (every reply, whether it built, the failure type, the build's block count) and
<out>/result.json, and prints the result.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASES = ("mistralai/", "Qwen/")


def chats(rows: list[dict], reference: str) -> tuple[list[list[dict]], str]:
    from mc.server import STUDENT_SYSTEM, request_text
    from programs.generate import SYSTEM

    system = SYSTEM if reference == "full" else STUDENT_SYSTEM
    # the student's system line already tells it about summon(); the base model is not asked for entities
    return [[{"role": "system", "content": system}, {"role": "user", "content": request_text(r)}] for r in rows], system


def load(model: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    try:  # the checkpoints keep the hub release's multimodal class
        net = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16)
    except Exception:
        net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
    return tok, net.to("cuda").eval()


def render(tok, chat: list[dict]) -> str:
    try:
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def generate(tok, net, texts: list[str], seed: int, temp: float, max_new: int, batch: int) -> list[tuple[str, str]]:
    """One sampled reply per text -> [(reply, "stop" | "length")], in the order given."""
    import torch

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list = [None] * len(texts)
    torch.manual_seed(seed)
    for at in range(0, len(order), batch):
        ids = order[at:at + batch]
        enc = tok([texts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            got = net.generate(**enc, do_sample=True, temperature=temp, min_p=0.05, top_k=0, top_p=1.0,
                               max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        new = got[:, enc["input_ids"].shape[1]:]
        for i, row in zip(ids, new):
            ended = bool((row == tok.eos_token_id).any()) or bool((row == tok.pad_token_id).any())
            out[i] = (tok.decode(row, skip_special_tokens=True), "stop" if ended else "length")
        print(f"  seed {seed}: {min(at + batch, len(order))}/{len(order)} replies", flush=True)
    return out


def run(row: dict, reply: str) -> dict:
    from dsl import execute
    from mc.server import grid_of, time_limit_of
    from programs.generate import extract_program

    program, grid = extract_program(reply), grid_of(row["max_edge"])
    if not program:
        return {"built": False, "error": "no program"}
    res = execute(program, size=grid, time_limit=time_limit_of(grid))
    if not res["ok"]:
        return {"built": False, "error": res["error"]["type"]}
    blocks = res["build"]["blocks"] if res.get("build") else []
    if not blocks:
        return {"built": False, "error": "no blocks"}
    return {"built": True, "error": None, "blocks": len(blocks), "types": len({b[3] for b in blocks}),
            "entities": len(res.get("entities") or [])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="hub id or local folder")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data" / "eval" / "xlarge_eval" / "prompts.jsonl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--reference", choices=("auto", "full", "student"), default="auto")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the first N requests (a smoke test)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.prompts.open()]
    rows = rows[:args.limit] if args.limit else rows
    reference = args.reference
    if reference == "auto":
        reference = "full" if args.model.startswith(BASES) else "student"
    out = args.out or ROOT / "data" / "eval" / "xlarge_eval" / "runs" / args.model.strip("/").replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)

    messages, _ = chats(rows, reference)
    tok, net = load(args.model)
    texts = [render(tok, m) for m in messages]
    samples, per_seed, t0 = [], [], time.time()
    for seed in args.seeds:
        replies = generate(tok, net, texts, seed, args.temp, args.max_new_tokens, args.batch)
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda j: run(*j), [(r, t) for r, (t, _) in zip(rows, replies)]))
        for r, (text, fin), g in zip(rows, replies, got):
            samples.append({"id": r["id"], "seed": seed, "finish": fin, **g, "reply": text})
        per_seed.append(100 * sum(g["built"] for g in got) / len(got))
        print(f"seed {seed}: built {per_seed[-1]:.1f}% of {len(got)} requests", flush=True)

    built = [s for s in samples if s["built"]]
    result = {
        "model": args.model, "reference": reference, "requests": len(rows), "seeds": args.seeds,
        "temp": args.temp, "min_p": 0.05, "max_new_tokens": args.max_new_tokens,
        "built_percent": round(statistics.mean(per_seed), 2),
        "built_percent_by_seed": [round(x, 2) for x in per_seed],
        "built_percent_sd": round(statistics.stdev(per_seed), 2) if len(per_seed) > 1 else None,
        "failures": dict(collections.Counter(s["error"] for s in samples if not s["built"]).most_common()),
        "cut_off_at_token_limit": sum(s["finish"] == "length" for s in samples),
        "median_blocks_of_builds": statistics.median(s["blocks"] for s in built) if built else None,
        "median_block_types_of_builds": statistics.median(s["types"] for s in built) if built else None,
        "builds_with_entities_percent": round(100 * sum(s["entities"] > 0 for s in built) / len(built), 1) if built else None,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    print(f"SCORE built_percent={result['built_percent']}")


if __name__ == "__main__":
    main()
