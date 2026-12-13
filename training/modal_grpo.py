"""Offline GRPO with Halo on one Modal B200: one round on the rows of training/grpo_round.py.

Trains --base (a checkpoint on the `textcraft` volume) on data/grpo/<round>/groups.jsonl, where each row is one
prompt with its k sampled completions and the group judge's reward for each, and writes checkpoints/<out>.
Advantages are the rewards z-scored within the group (the judge's gaps count, not just the order). Halo's online
GRPO is not used: it needs a separate rollout server on its own GPUs and takes no custom reward function.

Usage:
    modal run training/modal_grpo.py --round p1_r1 --base checkpoints/sft_v3_ministral8b --out grpo_p1_r1
    modal run training/modal_grpo.py --round p1_r1 --base checkpoints/sft_v3_ministral8b --out grpo_smoke --max-steps 2
"""

from __future__ import annotations

from pathlib import Path

import modal

HALO = "1.3.0"
GPU = __import__("os").environ.get("TEXTCRAFT_GPU", "B200")  # B200 (Hopper hits an fla Triton bug on Qwen3.5 backward)
ARCH = "blackwell" if GPU.startswith("B") else "hopper"
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("textcraft-grpo")
volume = modal.Volume.from_name("textcraft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{ARCH}-{HALO}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO}'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/vol/hf",
        "HF_DATASETS_CACHE": "/vol/hf/datasets",
        "TMPDIR": "/vol/tmp",
        "HALO_DATA_ROOT": "/vol",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_dir(ROOT / "data" / "grpo", "/data/grpo", ignore=lambda p: p.name != "groups.jsonl")
)


def resolve(path: str) -> str:
    """A run's output_dir holds checkpoint-<step>/ subdirs; use the newest one."""
    p = Path(path)
    if (p / "config.json").exists():
        return str(p)
    ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {p}")
    return str(ckpts[-1])


@app.function(image=image, gpu=GPU, volumes={"/vol": volume}, timeout=6 * 3600)
def train(round_: str, base: str, out: str, lr: float, epochs: float, accumulate: int, kl_beta: float, max_steps: int,
          schedule: str = "cosine", max_completion: int = 8192, floor: float = -3.0, floor_start: float = -0.5) -> int:
    import os
    import tempfile

    import whitehalo as wh

    for d in ("hf/datasets", "tmp", "checkpoints"):
        (Path("/vol") / d).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    # Halo stages its config in the temp dir; a container can start with one that is read-only
    os.environ["TMPDIR"] = os.environ["TEMP"] = os.environ["TMP"] = "/vol/tmp"
    tempfile.tempdir = None
    model = resolve(f"/vol/{base}")
    mistral = "mistral" in (Path(model) / "config.json").read_text().lower()
    extra = {
        "test_size": 0.03,
        "advantage_method": "z_norm",  # the default (quantile_norm) keeps only the ranks
        "loss_type": "dapo",
        "kl_beta": kl_beta,
        # tokens of a below-average sample are pushed down only while their log-prob is above this floor; a floor
        # near 0 (-0.001) leaves just the push up on above-average samples. floor_start >= 0: no ramp.
        "min_log_prob": floor,
        **({"initial_min_log_prob": floor_start} if floor_start < 0 else {}),
        "max_prompt_length": 4096,  # the default 512 would cut the request from the left
        "max_completion_length": max_completion,
        "use_peft": False,
        "per_device_train_batch_size": 1,  # one group
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": accumulate,
        "gradient_checkpointing": True,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "weight_decay": 0.01,
        "lr_scheduler_type": schedule,  # "constant_with_warmup" holds --lr after the 3 warmup steps
        "warmup_steps": 3,
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_drop_last": True,
        **({"use_liger_kernel": False, "gradient_checkpointing_kwargs": {"use_reentrant": False}} if mistral else {}),
    }
    if max_steps > 0:
        extra.update(max_steps=max_steps, save_strategy="no")
    cfg = wh.InlineConfig(
        model_name_or_path=model,
        output_dir=Path("/vol/checkpoints") / out,
        dataset=(f"/data/grpo/{round_}/groups.jsonl",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in extra.items()),
    )
    result = wh.grpo(cfg, mode=wh.GrpoMode.OFFLINE)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(round: str, out: str, base: str = "checkpoints/sft_v3_ministral8b", lr: float = 5e-6, epochs: float = 1.0,
         accumulate: int = 8, kl_beta: float = 0.0, max_steps: int = 0, schedule: str = "cosine",
         max_completion: int = 8192, floor: float = -3.0, floor_start: float = -0.5) -> None:
    rc = train.remote(round, base, out, lr, epochs, accumulate, kl_beta, max_steps, schedule, max_completion, floor,
                      floor_start)
    if rc != 0:
        raise SystemExit(rc)
