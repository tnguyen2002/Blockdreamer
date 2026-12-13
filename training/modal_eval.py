"""Run training/eval_builds.py inside the public Halo image on one Modal H100: the same command, image and
packages the competition's rerun uses (nothing installed on top).

--model is a hub id, or a checkpoint folder on the Modal volume `textcraft` (e.g. checkpoints/xl2_r2_pos; a
run's folder resolves to its newest checkpoint-<step>). The result and every reply come back to --out locally.

Usage:
    modal run training/modal_eval.py --model checkpoints/xl2_r2_pos --out data/eval/xlarge_eval/runs/xl2_r2_pos
    modal run training/modal_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\
        --out data/eval/xlarge_eval/runs/ministral_base --seeds "0 1 2"
"""

from __future__ import annotations

from pathlib import Path

import modal

HALO = "1.3.0"
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("textcraft-eval")
volume = modal.Volume.from_name("textcraft", create_if_missing=True, version=2)
skip = ["**/__pycache__/**", "**/*.pyc"]
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO}")
    .entrypoint([])
    .env({"HF_HOME": "/vol/hf"})
    .add_local_dir(ROOT / "dsl", "/textcraft/dsl", ignore=skip)
    .add_local_dir(ROOT / "programs", "/textcraft/programs", ignore=skip)
    .add_local_file(ROOT / "mc" / "__init__.py", "/textcraft/mc/__init__.py")
    .add_local_file(ROOT / "mc" / "server.py", "/textcraft/mc/server.py")
    .add_local_file(ROOT / "render" / "__init__.py", "/textcraft/render/__init__.py")
    .add_local_file(ROOT / "render" / "client.py", "/textcraft/render/client.py")
    .add_local_file(ROOT / "training" / "__init__.py", "/textcraft/training/__init__.py")
    .add_local_file(ROOT / "training" / "eval_builds.py", "/textcraft/training/eval_builds.py")
    .add_local_file(ROOT / "data" / "eval" / "xlarge_eval" / "prompts.jsonl",
                    "/textcraft/data/eval/xlarge_eval/prompts.jsonl")
)


@app.function(image=image, gpu="H100", volumes={"/vol": volume}, timeout=4 * 3600)
def evaluate(model: str, seeds: str, limit: int, batch: int, reference: str) -> dict:
    import subprocess
    import sys

    path = model
    p = Path(f"/vol/{model}")
    if p.exists():
        ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
        path = str(p if (p / "config.json").exists() or not ckpts else ckpts[-1])
    out = "/tmp/eval_out"
    cmd = [sys.executable, "-m", "training.eval_builds", "--model", path, "--out", out, "--seeds", *seeds.split(),
           "--batch", str(batch), "--reference", reference, *(["--limit", str(limit)] if limit else [])]
    subprocess.run(cmd, cwd="/textcraft", check=True)
    return {"result": Path(out, "result.json").read_text(), "samples": Path(out, "samples.jsonl").read_text()}


@app.local_entrypoint()
def main(model: str, out: str, seeds: str = "0 1 2", limit: int = 0, batch: int = 32, reference: str = "auto") -> None:
    got = evaluate.remote(model, seeds, limit, batch, reference)
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "result.json").write_text(got["result"])
    Path(out, "samples.jsonl").write_text(got["samples"])
    print(got["result"])
