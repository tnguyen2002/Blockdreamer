# More setups and prompts for judge.bench (read by its --more option; G, GIVEN, RULES, VIEWS, static_v4 are given).

SCORE = {"name": "submit", "description": "Give the build's score. Call it exactly once.",
         "parameters": {"type": "object", "required": ["seen", "faults", "score", "reason"], "properties": {
             "seen": {"type": "string", "description": "what the build is, in two or three sentences: its parts and where they are, from the pictures"},
             "faults": {"type": "string", "description": "what is missing from the request, unfinished, broken or wrong; 'none' if nothing"},
             "score": {"type": "number", "minimum": 0, "maximum": 100},
             "reason": {"type": "string", "description": "one sentence: why this score and not ten points higher or lower"}}}}

LADDER = """How to score. Work down this list and stop at the first line that fits; then place the build inside that line's range.

1. The subject cannot be made out, or its defining parts are missing (an octopus with no arms, a balloon festival with no balloons, a goddess statue that is a shapeless blob, a gate that is not a gate): 15-35. Good surroundings do not lift it above 40.
2. The subject is there but the build is broken or abandoned part-way: a roof cut off or left open along its ridge, a head or limbs detached and floating, a body in pieces, large parts of the request simply absent (no roofs where roofs were asked, the wrong ground): 35-50.
3. The subject is there and whole, but the form is poor: flat on the ground, squashed, too short, a plain box or cylinder where a shaped body was asked, stiff straight limbs, or a scene that is mostly empty ground with one or two small things on it: 45-60.
4. Complete and recognisable as what was asked, with most named elements, but ordinary: nothing wrong enough to notice first, nothing that makes a player stop: 62-70.
5. Good: everything important from the request is there and clearly visible, the proportions are right, there is real detail (mixed materials, trim, fittings) and it works as a place (doors can be used, floors exist, joined parts meet): 72-82. Small faults are normal here: open sides, bare rooms, plain ground, a size limit missed by a few blocks, one missing minor element.
6. Excellent: all of line 5 and it has life or presence - a creature that seems to move, a rich scene, a building with character: 84-92. One visible flaw (a flat top on a head) is still in this range.

What moves a build inside a range, or between neighbouring ranges:
- A pose, action or state the request names (sliding on its belly, crouching, crashed and tilted, crooked, ruined) counts for more than likeness: a rough build doing the thing beats a prettier one that is not.
- Named elements: count how many of the request's named things you can actually find. Each missing one costs 2-4 points; a missing main one moves the build down a line.
- A door blocked by blocks, a room with no floor, or two parts that should join and do not: 5-10 points each.
- Do not reward size, block count or busyness by themselves. Do not punish stepped curves or blockiness: that is the medium.
- Builds with the same kind of weakness get nearly the same score. Keep gaps of 15 or more for differences a player would notice at once.
These builds come from a small model. Most land between 40 and 82; below 30 and above 88 are rare."""

RULES_ONE = """Rules:
- Score only what is in the build, as the pictures and block counts show it.
- Every picture is framed to fit what it shows, so size on screen says nothing about real size; use the extent in the facts.
- Use the floor plan and the section for the inside. Glass is hard to see in the pictures: use the block counts to tell a glazed wall from an open one.
- Fill in what you see and the faults before the score."""


def holistic() -> str:
    return ("You grade Minecraft builds that a program generated from a player's text request. You give each build "
            "one score from 0 to 100, as an experienced player would after walking around it in the game.\n\n"
            f"{LADDER}\n\n{GIVEN}\n\n{RULES_ONE}\n- Answer by calling submit once.")


def holistic_group() -> str:
    return ("You grade Minecraft builds that a program generated from a player's text request. You are shown several "
            "builds made for the same request and give each one score from 0 to 100, as an experienced player would "
            "after walking around them in the game.\n\n"
            f"{LADDER}\n\n{GIVEN.replace('What you are given: the request; exact facts about the build', 'What you are given: the request; and for each build, exact facts about it')}\n\n"
            f"{RULES_ONE}\n- Score every build on the scale above first, each on its own. Then compare them: the gaps "
            "between your scores should match how far apart the builds really are - near-equal builds within a few "
            "points, clearly better ones clearly ahead. Do not spread the scores just because the builds are shown "
            "together, and do not rank by the order they are shown in.\n- Answer by calling submit_all once, with "
            "one entry per build.")


def v4_group() -> str:
    return static_v4().replace("You grade one build at a time", "You are shown several builds made for the same request and grade each of them").replace(
        "- Answer by calling submit once.",
        "- Score every build on its own first, then compare them: the gaps between your scores should match how far "
        "apart the builds really are. Do not rank by the order they are shown in.\n- Answer by calling submit_all "
        "once, with one entry per build.")


PROMPTS = {"holistic": holistic, "holistic_group": holistic_group, "v4_group": v4_group}

FLASH = "z-ai/glm-5.3-flash"
SETUPS = {
    # prompt and mode variants on the current model
    "flash_holistic": {"model": FLASH, "mode": "static", "prompt": "holistic", "tool": SCORE},
    "flash_holistic_group": {"model": FLASH, "mode": "group", "prompt": "holistic_group", "tool": SCORE},
    "flash_v4_group": {"model": FLASH, "mode": "group", "prompt": "v4_group"},
    "flash_holistic_medium": {"model": FLASH, "mode": "static", "prompt": "holistic", "tool": SCORE, "effort": "medium", "max_tokens": 8000},
}
# the same prompt on other models
for key, model in {"glm54": "z-ai/glm-5.4", "haiku55": "anthropic/claude-haiku-5.5", "luna": "openai/gpt-6-luna-pro",
                   "deepseek": "deepseek/deepseek-v4.1-flash-1017", "qwen4": "qwen/qwen4-35b-a3b",
                   "hy4flash": "tencent/hy4-flash", "inkling": "thinkingmachines/inkling-2-mini",
                   "ember": "meta/muse-ember", "m31flash": "minimax/minimax-m3.1-flash",
                   "hydrogen": "google/gemini-4-hydrogen", "sonnet55": "anthropic/claude-sonnet-5.5",
                   "terra": "openai/gpt-6.1-terra", "qwen4max": "qwen/qwen4-max", "nemotron": "nvidia/nemotron-3.5-super-vl"}.items():
    SETUPS[f"{key}_holistic"] = {"model": model, "mode": "static", "prompt": "holistic", "tool": SCORE}
    SETUPS[f"{key}_holistic_group"] = {"model": model, "mode": "group", "prompt": "holistic_group", "tool": SCORE}
    SETUPS[f"{key}_static"] = {"model": model, "mode": "static", "prompt": "v4"}
    SETUPS[f"{key}_v4_group"] = {"model": model, "mode": "group", "prompt": "v4_group"}
# Anthropic models refuse a forced tool call together with reasoning
for key in ("sonnet55", "haiku55"):
    for kind in ("holistic", "holistic_group", "static", "v4_group"):
        SETUPS[f"{key}_{kind}_plain"] = {**SETUPS[f"{key}_{kind}"], "effort": None}


SHARPER = """Mistakes to avoid, in order of how often they are made:
- Scores bunched together. When one build of the group is clearly better than another, their totals should differ by 20 points or more; when one is missing the subject or is broken and another is good, by 40. Near-equal builds stay within a few points.
- Being kind to flat or small forms. A subject that is flat on the ground, squashed, much too short, or tiny in an empty field gets at most 5 on structure and on look, even when every named part is present and neat.
- Being kind to broken forms. A head, limb or body part that floats free, parts that should join and leave a gap, a roof left open: at most 4 on structure and on look.
- Preferring likeness to action. When the request names a pose, action or state (sliding on its belly, crouching, crashed and tilted, crooked, ruined), a rough build that does it scores higher on request and look than a neater one that does not.
- Rewarding emptiness. A scene that is mostly bare ground with one or two small things on it gets at most 5 on detail and on look.
- Holding back at the top. A complete, lively, well-detailed build is a 9 on the axes it earns, also when it has one visible flaw."""


def v5_group() -> str:
    return v4_group().replace("Rules:\n", SHARPER + "\n\nRules:\n")


def v5_static() -> str:
    return static_v4().replace("Rules:\n", SHARPER.replace("When one build of the group is clearly better than another, their totals should differ by 20 points or more; when one is missing the subject or is broken and another is good, by 40. Near-equal builds stay within a few points.", "Use the whole range: a good build is near 80, one missing its subject or broken is 20-40.") + "\n\nRules:\n")


PROMPTS.update({"v5_group": v5_group, "v5_static": v5_static})
MORE = {"sol62": "openai/gpt-6.2-sol", "sol61": "openai/gpt-6.1-sol", "neon": "google/gemini-4-neon", "m4": "minimax/minimax-m4",
        "mistral4": "mistralai/mistral-large-4-0", "step5": "stepfun/step-5", "hy4": "tencent/hy4", "spark": "meta/muse-spark-open",
        "terra": "openai/gpt-6.1-terra", "qwen4max": "qwen/qwen4-max", "hydrogen": "google/gemini-4-hydrogen", "flash": FLASH,
        "luna": "openai/gpt-6-luna-pro", "glm54": "z-ai/glm-5.4", "sonnet55": "anthropic/claude-sonnet-5.5"}
for key, model in MORE.items():
    SETUPS.setdefault(f"{key}_v4_group", {"model": model, "mode": "group", "prompt": "v4_group"})
    SETUPS.setdefault(f"{key}_static", {"model": model, "mode": "static", "prompt": "v4"})
    SETUPS[f"{key}_v5_group"] = {"model": model, "mode": "group", "prompt": "v5_group"}
    SETUPS[f"{key}_v5_static"] = {"model": model, "mode": "static", "prompt": "v5_static"}
    SETUPS.setdefault(f"{key}_holistic_group", {"model": model, "mode": "group", "prompt": "holistic_group", "tool": SCORE})
SETUPS["sonnet55_v4_group_nt"] = {"model": "anthropic/claude-sonnet-5.5", "mode": "group", "prompt": "v4_group", "effort": None, "temperature": None}


# worked examples: groups from the tuning runs with the reference scores, shown before the builds to grade
EX4 = ["groups_sft_v3_r2/7459936e459f", "groups_sft_v3_r2_b/d04e9b7b4c16", "groups_sft_v3_r2_d/5295aaa9731a", "groups_sft_v3_r2/fbb82be23191"]
EX2 = EX4[:2]
EX6 = EX4 + ["groups_sft_v3_r2_c/9e33fecf85c5", "groups_sft_v3_r2_d/a16166d897b4"]
for key in ("terra", "flash", "qwen4max", "luna", "hydrogen", "sol61"):
    for tag, ex in (("ex2", EX2), ("ex4", EX4), ("ex6", EX6)):
        SETUPS[f"{key}_v4_group_{tag}"] = {**SETUPS[f"{key}_v4_group"], "examples": ex}
    SETUPS[f"{key}_static_ex4"] = {**SETUPS[f"{key}_static"], "examples": EX4}
    SETUPS[f"{key}_holistic_group_ex4"] = {**SETUPS[f"{key}_holistic_group"], "examples": EX4}

T = SETUPS["terra_v4_group"]
SETUPS.update({"terra_v4_group_sheet": {**T, "images": "sheet"}, "terra_v4_group_medium": {**T, "effort": "medium", "max_tokens": 8000},
               "terra_v4_group_high": {**T, "effort": "high", "max_tokens": 12000}, "terra_v4_group_program": {**T, "program": True},
               "terra_v4_group_noeffort": {**T, "effort": None}})

for key in ("terra", "qwen4max", "luna", "glm54", "flash", "m31flash"):
    base = SETUPS.get(f"{key}_v4_group") or {"model": {"m31flash": "minimax/minimax-m3.1-flash"}[key], "mode": "group", "prompt": "v4_group"}
    SETUPS[f"{key}_v4_group_rf"] = {**base, "tool": "reason_first"}
    SETUPS[f"{key}_v4_group_rev"] = {**base, "order": "reverse_even"}
    SETUPS[f"{key}_v4_group_t768"] = {**base, "tile": 768}

# Anthropic models refuse a forced tool call: let them choose (they do call it)
for key, model in {"sonnet55": "anthropic/claude-sonnet-5.5", "haiku55": "anthropic/claude-haiku-5.5", "opus55": "anthropic/claude-opus-5.5",
                   "fable52": "anthropic/claude-fable-5.2"}.items():
    SETUPS[f"{key}_v4_group_auto"] = {"model": model, "mode": "group", "prompt": "v4_group", "tool_choice": "auto"}
    SETUPS[f"{key}_static_auto"] = {"model": model, "mode": "static", "prompt": "v4", "tool_choice": "auto"}

# open-weight vision models on Nebius Token Factory (NEBIUS_API_KEY); price = $ per 1M tokens in, out
from judge.bench import NEBIUS  # noqa: E402

for key, (model, price) in {"nb_kimi3": ("moonshotai/Kimi-K3", (3.0, 15.0)), "nb_kimi31pro": ("moonshotai/Kimi-K3.1-Pro", (2.0, 10.0)),
                            "nb_qwen38": ("Qwen/Qwen3.8-27B", (0.45, 3.0)), "nb_nemovl": ("nvidia/Nemotron-3.5-Super-VL", (0.3, 0.9)),
                            "nb_deepseek": ("deepseek-ai/DeepSeek-V4.1-Flash-1017", (0.3, 1.2)), "nb_glm54": ("zai-org/GLM-5.4", (1.4, 4.4)),
                            "nb_spark": ("meta-models/muse-spark-open", (1.25, 4.25)), "nb_m31flash": ("MiniMaxAI/MiniMax-M3.1-Flash", (0.15, 0.6)),
                            "nb_flash": ("zai-org/GLM-5.3-Flash", (0.15, 0.5)), "nb_inkling": ("thinkingmachines/Inkling-2-Small", (0.3, 1.0))}.items():
    SETUPS[f"{key}_v4_group"] = {"model": model, "mode": "group", "prompt": "v4_group", "base": NEBIUS, "price": price}
    # some models there take at most 16 pictures a request: one sheet of the eight views per build instead
    SETUPS[f"{key}_v4_group_sheet"] = {**SETUPS[f"{key}_v4_group"], "images": "sheet"}
    SETUPS[f"{key}_v4_group_halves"] = {**SETUPS[f"{key}_v4_group"], "images": "halves"}
