#!/bin/bash
# How checkpoints/xl2_r2_pos (the submitted student) was trained from the xlarge SFT student, with Halo on Modal.
#
#   round 1  320 requests -> 4 samples each from the SFT student -> judged in blind groups (Terra on OpenRouter)
#            -> SFT on each group's best sample (Halo, lr 2e-6)                                -> xl2_r1_best
#   round 2  320 new requests -> 4 samples each from xl2_r1_best -> judged
#            -> offline GRPO, positive advantages only (Halo, lr 2e-6, KL 0.1, 32 programs a step) -> xl2_r2_pos
#
# Needs Modal (GPU jobs) and OPENROUTER_API_KEY in .env (the judge). Run from the textcraft folder.
# The requests of both rounds and of the eval come from training/xl_prompts.py (the rewrites also go through OpenRouter):
#   uv run --env-file .env python -m training.xl_prompts --seen <ids the student was trained on> \
#       --out data/grpo/xl2_r1 data/grpo/xl2_r2 --eval data/grpo/xl2_eval --eval-base data/grpo/xl_eval/prompts.jsonl
#
# The SFT student itself (stage 1) is one Halo SFT run on https://huggingface.co/datasets/tnguyen2002/textcraft,
# with train.jsonl and val.jsonl put in data/sft/xlarge_v2/: 1 epoch (1,548 steps), lr 1e-5 with 10 warmup steps
# and cosine decay, 16 sequences a step, 6,400 tokens at most, full fine-tune on one B200:
#   uv run modal run training/modal_sft.py --name sft_xlarge_v2_ministral8b --data xlarge_v2 --epochs 1 --lr 1e-5 \
#       --model mistralai/Ministral-3-8B-Instruct-2512-BF16
set -eu
BASE=checkpoints/sft_xlarge_v2_ministral8b/checkpoint-1548

round() {  # round <name> <model to sample from>: samples, judged groups
  uv run modal run training/modal_sample.py --model "$2" --prompts "data/grpo/$1/prompts.jsonl" \
    --out "data/grpo/$1/samples.jsonl" --n 4 --temp 1.0 --min-p 0.05 --student-system
  uv run --env-file .env python -m training.grpo_round groups "data/grpo/$1" --jobs 4
}

round xl2_r1 "$BASE"
uv run python -m training.best_samples xl2_r1
uv run modal run training/modal_sft.py --name xl2_r1_best --data xl2_r1_best --epochs 1.0 --lr 2e-6 --model "/vol/$BASE"

R1=checkpoints/xl2_r1_best/$(uv run modal volume ls textcraft checkpoints/xl2_r1_best | grep -o 'checkpoint-[0-9]*' | sort -t- -k2 -n | tail -1)
round xl2_r2 "$R1"
uv run modal run training/modal_grpo.py --round xl2_r2 --base "$R1" --out xl2_r2_pos --lr 2e-6 --kl-beta 0.1 \
  --accumulate 32 --epochs 1.0 --schedule constant_with_warmup --max-completion 12288 --floor -0.001 --floor-start 0

# Eval. Without any key: the share of the 160 held-out requests that come out as a build, 3 seeds, in the Halo image.
uv run modal run training/modal_eval.py --model checkpoints/xl2_r2_pos --out data/eval/xlarge_eval/runs/xl2_r2_pos
uv run modal run training/modal_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --out data/eval/xlarge_eval/runs/ministral_base --batch 24
# Judged, blind against the SFT student (one seed shown; seeds 2, 3 and 4 were run):
for m in "$BASE base" "checkpoints/xl2_r2_pos xl2_r2_pos"; do set -- $m
  uv run modal run training/modal_sample.py --model "$1" --prompts data/grpo/xl2_eval/prompts.jsonl \
    --out "data/grpo/xl2_eval/$2.jsonl" --n 2 --temp 1.0 --min-p 0.05 --seed 2 --student-system
done
uv run python -m training.grpo_round mix data/grpo/xl2_eval_xl2_r2_pos --a data/grpo/xl2_eval/base.jsonl --b data/grpo/xl2_eval/xl2_r2_pos.jsonl
uv run --env-file .env python -m training.grpo_round groups data/grpo/xl2_eval_xl2_r2_pos --jobs 4
uv run python -m training.grpo_round compare data/grpo/xl2_eval_xl2_r2_pos
