"""People and animals in the judge's pictures.

A program can place armor stands, villagers and animals with summon(); they are entities, not blocks, and the
renderer only draws blocks. So before a build is rendered for the judge, each entity is given a stand-in made of
block-like shapes the renderer can draw (render/soft.py draws a name it has no model for as a plain box, sized by
its ending and coloured by its stem):

  a person (armor stand, villager, golem, trader)   a thin post in the colour of its clothes or armour, and a pale
                                                    head in the cell above
  a large animal (sheep, cow, horse, ...)           a half-height block in the animal's colour
  a small animal (chicken, cat, fish, ...)          a small box in the animal's colour

A stand-in is only put in an empty cell, and the facts the judge reads are taken from the build without them.
"""

from __future__ import annotations

import re

HEAD = "white_terracotta_button"
DYES = {"white": (249, 255, 254), "orange": (249, 128, 29), "magenta": (199, 78, 189), "light_blue": (58, 179, 218),
        "yellow": (254, 216, 61), "lime": (128, 199, 31), "pink": (243, 139, 170), "gray": (71, 79, 82),
        "light_gray": (157, 157, 151), "cyan": (22, 156, 156), "purple": (137, 50, 184), "blue": (60, 68, 170),
        "brown": (131, 84, 50), "green": (94, 124, 22), "red": (176, 46, 38), "black": (29, 29, 33)}
ARMOUR = {"leather": "brown", "chainmail": "gray", "iron": "light_gray", "golden": "yellow", "diamond": "cyan",
          "netherite": "black"}
PEOPLE = {"armor_stand": "oak_planks", "villager": "brown_wool", "wandering_trader": "blue_wool",
          "iron_golem": "light_gray_concrete", "snow_golem": "white_wool", "zombie_villager": "green_wool",
          "witch": "purple_wool", "pillager": "gray_wool", "piglin": "pink_wool", "allay": "light_blue_wool"}
LARGE = {"sheep": "white_wool", "cow": "brown_wool", "mooshroom": "red_wool", "pig": "pink_concrete",
         "horse": "brown_wool", "donkey": "gray_wool", "mule": "brown_wool", "llama": "white_terracotta",
         "trader_llama": "white_terracotta", "camel": "yellow_terracotta", "goat": "white_wool",
         "polar_bear": "white_wool", "panda": "white_wool", "turtle": "green_wool", "dolphin": "light_gray_wool",
         "sniffer": "red_wool", "strider": "red_wool", "squid": "blue_wool", "glow_squid": "cyan_wool"}
SMALL = {"chicken": "white_wool", "cat": "orange_wool", "ocelot": "yellow_wool", "rabbit": "brown_wool",
         "fox": "orange_wool", "wolf": "light_gray_wool", "parrot": "red_wool", "bee": "yellow_wool",
         "frog": "lime_wool", "axolotl": "pink_wool", "cod": "light_gray_wool", "salmon": "red_wool",
         "tropical_fish": "orange_wool", "pufferfish": "yellow_wool", "bat": "black_wool", "tadpole": "brown_wool"}


def kind_of(entity: dict) -> str:
    return str(entity.get("type", "")).replace("minecraft:", "")


def clothes(entity: dict) -> str:
    """The stem of a person's body: the dye nearest to its leather colour, else its armour, else its usual look."""
    kind, nbt = kind_of(entity), str(entity.get("nbt") or "")
    m = re.search(r"color:\s*(\d+)", nbt)
    if m:
        v = int(m.group(1))
        rgb = (v >> 16 & 255, v >> 8 & 255, v & 255)
        return min(DYES, key=lambda d: sum((a - b) ** 2 for a, b in zip(DYES[d], rgb))) + "_wool"
    for material, dye in ARMOUR.items():
        if re.search(rf"{material}_(helmet|chestplate|leggings|boots)", nbt):
            return dye + "_wool"
    return PEOPLE.get(kind, "brown_wool")


def with_standins(build: dict) -> dict:
    """The build with a stand-in for every entity (see the module docstring); the build itself when it has none."""
    entities = build.get("entities") or []
    if not entities:
        return build
    palette, blocks = list(build["palette"]), [list(b[:4]) for b in build["blocks"]]
    index = {s: i for i, s in enumerate(palette)}
    taken = {(b[0], b[1], b[2]) for b in blocks}

    def put(cell: tuple, state: str) -> None:
        if cell in taken or min(cell) < 0:
            return
        if state not in index:
            index[state] = len(palette)
            palette.append(state)
        taken.add(cell)
        blocks.append([*cell, index[state]])

    for e in entities:
        pos = e.get("pos") or []
        if len(pos) != 3:
            continue
        x, y, z = (int(v // 1) for v in pos)
        kind = kind_of(e)
        if kind in LARGE:
            put((x, y, z), LARGE[kind] + "_slab")
        elif kind in SMALL:
            put((x, y, z), SMALL[kind] + "_button")
        else:
            put((x, y, z), clothes(e) + "_fence")
            put((x, y + 1, z), HEAD)
    return {**build, "palette": palette, "blocks": blocks}


def focus(build: dict, reach: float = 12.0) -> tuple[list[float], str] | None:
    """Where to point a close-up: the middle of the largest huddle of entities, and the compass side with the
    fewest blocks between it and a camera there."""
    at = [e["pos"] for e in build.get("entities") or [] if len(e.get("pos") or []) == 3]
    if not at:
        return None
    near = lambda p: [q for q in at if sum((a - b) ** 2 for a, b in zip(p, q)) <= reach ** 2]
    group = max((near(p) for p in at), key=len)
    c = [sum(p[i] for p in group) / len(group) for i in range(3)]
    cells = {(b[0], b[1], b[2]) for b in build["blocks"]}
    steps = {"s": (0, 1), "n": (0, -1), "e": (1, 0), "w": (-1, 0)}

    def blocked(side: str) -> int:
        dx, dz = steps[side]
        return sum((int(c[0] + dx * k), int(c[1] + 1 + k * 0.5 + h), int(c[2] + dz * k)) in cells
                   for k in range(3, 18) for h in (0, 1))

    return [c[0], c[1] + 1, c[2]], min(steps, key=blocked)
