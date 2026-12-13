"""A renderer in plain numpy, for machines where the real one (render/viewer, WebGL) cannot run.

It answers the same requests as render/viewer/serve.js (see render/scene.py), so a Scene can use either:

    server = SoftServer(size=768)
    server.ask(op="load", path="build.json")
    server.ask(op="shot", out="a.png", position=[x, y, z], target=[x, y, z], fov=35, up=[0, 1, 0])

Every ray is walked through the block grid until it hits something. Blocks are drawn from the same data as the
real renderer (prismarine-viewer's resolved block models and texture atlas for 1.20.1): each block is its model's
boxes (stairs, slabs, fences, doors, lanterns, ...) with the game's textures, cut out where a texture is
transparent (leaves, glass, flowers). Fences, panes, bars and walls join their neighbours. Faces are lit as in
the game (top brightest) and darkened in corners (ambient occlusion); pictures are rendered at twice the size and
scaled down. Not drawn as in the game: models with tilted parts are drawn straight (plants are a + instead of an
x, wall torches stand upright), stairs do not turn corners, block entities (chests, beds, signs, banners) and
water are plain coloured boxes, and nothing casts a shadow. It needs no GPU, no display and no node.
"""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from dsl.blocks import is_full_cube, split
from render.client import VIEWER

PUBLIC = VIEWER / "node_modules" / "prismarine-viewer" / "public"
TEXTURES = PUBLIC / "textures" / "1.20.1" / "blocks"
MARGIN = 4  # grass around the footprint, as in render.js
TILE = 1 << 17  # rays traced together (smaller tiles spend their time waiting on each other)
WORKERS = min(8, os.cpu_count() or 1)
MAX_BOXES = 8  # boxes drawn per block model (the largest ones)
GREY = (0.6, 0.6, 0.6)
FOLIAGE = (0.35, 0.68, 0.19)
GRASS = (0.47, 0.75, 0.35)
TINT = {"grass_block": GRASS, "grass": GRASS, "tall_grass": GRASS, "fern": GRASS, "large_fern": GRASS,
        "sugar_cane": (0.6, 0.85, 0.45), "vine": FOLIAGE, "lily_pad": (0.13, 0.5, 0.19), "water": (0.25, 0.46, 0.89),
        "spruce_leaves": (0.38, 0.6, 0.38), "birch_leaves": (0.5, 0.65, 0.33), "redstone_wire": (0.8, 0.05, 0.03),
        "melon_stem": (0.5, 0.75, 0.2), "pumpkin_stem": (0.5, 0.75, 0.2), "attached_melon_stem": (0.6, 0.6, 0.1),
        "attached_pumpkin_stem": (0.6, 0.6, 0.1)}
FIXED = {"redstone_wire": (0.75, 0.05, 0.03), "air": GREY}
SUFFIXES = ("_stairs", "_slab", "_wall", "_fence_gate", "_fence", "_pressure_plate", "_button", "_wall_hanging_sign",
            "_hanging_sign", "_wall_sign", "_sign")
RENAMES = {"_carpet": "_wool", "_bed": "_wool", "_wall_banner": "_wool", "_banner": "_wool", "_pane": "",
           "_wood": "_log", "_hyphae": "_stem", "_door": "_door_bottom"}
ALIASES = {"water": "water_still", "lava": "lava_still", "moss_carpet": "moss_block", "smooth_quartz": "quartz_block_bottom",
           "smooth_sandstone": "sandstone_top", "smooth_red_sandstone": "red_sandstone_top", "wall_torch": "torch",
           "soul_wall_torch": "soul_torch", "redstone_wall_torch": "redstone_torch", "chest": "oak_planks",
           "trapped_chest": "oak_planks", "barrel": "barrel_side", "magma_block": "magma", "snow_block": "snow",
           "powder_snow": "snow", "bookshelf": "bookshelf", "petrified_oak_slab": "oak_planks", "iron_bars": "iron_bars",
           "campfire": "campfire_log", "soul_campfire": "campfire_log", "lantern": "lantern", "cobweb": "cobweb"}
FLAT = ("carpet", "pressure_plate", "rail", "lily_pad", "redstone_wire", "repeater", "comparator", "snow")
POSTS = ("fence", "wall", "iron_bars", "chain", "end_rod", "lightning_rod", "bamboo")
SMALL = ("torch", "lantern", "sapling", "grass", "fern", "dead_bush", "mushroom", "candle", "sea_pickle", "sugar_cane",
         "dandelion", "poppy", "orchid", "allium", "azure_bluet", "tulip", "daisy", "cornflower", "lily_of_the_valley",
         "sunflower", "lilac", "rose_bush", "peony", "wheat", "carrots", "potatoes", "beetroots", "sweet_berry_bush",
         "flower_pot", "lever", "button", "head", "skull", "roots", "fungus", "sprouts", "kelp", "seagrass", "cobweb")
GLOW = ("lantern", "glowstone", "shroomlight", "torch", "lava", "campfire", "fire", "beacon", "end_rod", "froglight",
        "magma", "jack_o_lantern", "amethyst_cluster")
# the value a property has when the build does not give it, to pick among a block's model variants
DEFAULTS = {"half": ("bottom", "lower"), "shape": ("straight", "north_south"), "type": ("bottom", "normal", "single"),
            "open": ("false",), "powered": ("false",), "lit": ("false",), "waterlogged": ("false",), "axis": ("y",),
            "facing": ("north",), "hinge": ("left",), "attached": ("false",), "snowy": ("false",), "age": ("0",),
            "hanging": ("false",), "extended": ("false",), "part": ("foot",), "in_wall": ("false",), "layers": ("1",),
            "face": ("wall",), "persistent": ("false",), "level": ("0",), "signal_fire": ("false",), "up": ("true",)}
FACES = ("west", "east", "down", "up", "north", "south")  # -x, +x, -y, +y, -z, +z: face index = axis * 2 + positive
NORMALS = np.array([(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)])
SHADE = np.array([0.62, 0.62, 0.5, 1.0, 0.8, 0.8])  # the game's fixed light per face direction
AO = np.array([0.5, 0.68, 0.84, 1.0])  # brightness by how open a corner is (0 = boxed in, 3 = open)


def _mean_colour(path: Path) -> tuple[float, float, float] | None:
    from PIL import Image

    try:
        im = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float64) / 255.0
    except OSError:
        return None
    im = im[: im.shape[1]]  # an animated texture is a strip of frames: keep the first
    alpha = im[..., 3]
    if alpha.sum() < 1e-6:
        return None
    return tuple(float((im[..., k] * alpha).sum() / alpha.sum()) for k in range(3))


def _texture(names: list[str]) -> tuple[float, float, float] | None:
    for n in names:
        p = TEXTURES / f"{n}.png"
        if p.exists():
            c = _mean_colour(p)
            if c:
                return c
    return None


@lru_cache(maxsize=4096)
def colours(name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(top, side) colour of a block, from the average of its textures: for blocks that have no model."""
    if name in FIXED:
        return FIXED[name], FIXED[name]
    name0 = name
    for prefix in ("waxed_", "infested_", "potted_"):
        name = name.removeprefix(prefix)
    bases = [ALIASES.get(name, name), name]
    for suffix, to in RENAMES.items():
        if name.endswith(suffix):
            bases.append(name[: -len(suffix)] + to)
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            b = name[: -len(suffix)]
            bases += [b, b + "s", b + "_planks", b + "_block"]
            break
    bases += [name.removesuffix("_block"), name + "_block"]
    side = _texture([v for b in bases for v in (b, b + "_side", b + "_front", b + "_still")]) or GREY
    top = _texture([b + "_top" for b in bases]) or side
    tint = tint_of(name0)
    if tint:
        top = tuple(a * b for a, b in zip(top, tint))
        if name0 != "grass_block":
            side = tuple(a * b for a, b in zip(side, tint))
    return top, side


def tint_of(name: str) -> tuple[float, float, float] | None:
    if name in TINT:
        return TINT[name]
    if name.endswith("_leaves") and name not in ("cherry_leaves", "azalea_leaves", "flowering_azalea_leaves"):
        return FOLIAGE
    return None


@lru_cache(maxsize=8192)
def box(state: str) -> tuple[float, float, float, float, float, float]:
    """The part of its cell a block fills, as (x0, y0, z0, x1, y1, z1) in 0..1: for blocks that have no model."""
    name, props = split(state)
    tokens = name
    full = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    if name.endswith("_slab"):
        kind = props.get("type", "bottom")
        return full if kind == "double" else (0, 0.5, 0, 1, 1, 1) if kind == "top" else (0, 0, 0, 1, 0.5, 1)
    if name.endswith("_stairs") or is_full_cube(name):
        return full
    along_x = props.get("facing") in ("east", "west")
    if name.endswith("_trapdoor") and props.get("open") != "true":
        return (0, 0.8, 0, 1, 1, 1) if props.get("half") == "top" else (0, 0, 0, 1, 0.2, 1)
    if name.endswith(("_door", "_trapdoor", "_fence_gate", "_wall_sign", "_wall_banner")) or name in ("ladder", "vine"):
        return (0.4, 0, 0, 0.6, 1, 1) if along_x else (0, 0, 0.4, 1, 1, 0.6)
    if name.endswith(("glass_pane",)):
        return (0.42, 0, 0.42, 0.58, 1, 0.58)
    if name in ("water", "lava"):
        return (0, 0, 0, 1, 0.9, 1)
    if any(t in tokens for t in SMALL):
        return (0.3, 0, 0.3, 0.7, 0.8, 0.7)
    if any(tokens == t or tokens.endswith("_" + t) or tokens.endswith(t) for t in FLAT):
        return (0, 0, 0, 1, 0.1, 1)
    if any(tokens == t or tokens.endswith("_" + t) for t in POSTS):
        return (0.3, 0, 0.3, 0.7, 1, 0.7)
    if name.endswith("_bed"):
        return (0, 0, 0, 1, 0.56, 1)
    return full


def joins(name: str) -> str | None:
    """Which kind of neighbour-joining block this is, if any."""
    if name.endswith("glass_pane") or name == "iron_bars":
        return "pane"
    if name.endswith("_fence"):
        return "fence"
    return "wall" if name.endswith("_wall") else None


# ---- block models -----------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def model_data() -> tuple[dict, np.ndarray]:
    """prismarine-viewer's resolved block models, and its texture atlas as RGBA floats in 0..1."""
    from PIL import Image

    states = json.loads((PUBLIC / "blocksStates" / "1.20.1.json").read_text())
    atlas = np.asarray(Image.open(PUBLIC / "textures" / "1.20.1.png").convert("RGBA"), dtype=np.float32) / 255.0
    return states, atlas


def _matches(when, props: dict) -> bool:
    if when is None:
        return True
    if "OR" in when:
        return any(_matches(w, props) for w in when["OR"])
    if "AND" in when:
        return all(_matches(w, props) for w in when["AND"])
    for key, want in when.items():
        have = str(props.get(key, DEFAULTS.get(key, ("false",))[0]))
        alts = str(want).split("|")
        if not (have in alts or (have == "true" and ("low" in alts or "side" in alts)) or
                (have == "false" and "none" in alts)):
            return False
    return True


def _variant(variants: dict, props: dict):
    """The model variant for a block's properties; properties the build left out take their usual default."""
    best, best_score = None, -1.0
    for key, value in variants.items():
        want = dict(kv.split("=", 1) for kv in key.split(",") if kv)
        if any(k in props and props[k] != v for k, v in want.items()):
            continue
        score = sum(1.0 if k in props else 0.5 if v in DEFAULTS.get(k, ()) else 0.0 for k, v in want.items())
        if score > best_score:
            best, best_score = value, score
    return best[0] if isinstance(best, list) else best


def _rotate(point, x_deg: int, y_deg: int):
    """A point (relative to the block's centre) or a direction, turned as a block-state variant turns its model:
    about x first, then about y."""
    px, py, pz = point
    for _ in range((x_deg // 90) % 4):
        py, pz = pz, -py
    for _ in range((y_deg // 90) % 4):
        px, pz = -pz, px
    return px, py, pz


@lru_cache(maxsize=16384)
def model(state: str) -> tuple | None:
    """A block's boxes: a tuple of (lo, hi, faces), where lo and hi are corners in 0..1 and faces has, per
    direction in FACES, the atlas rectangle (x, y, w, h in pixels, tinted?) drawn on it or None. None: no model."""
    name, props = split(state)
    states, atlas = model_data()
    entry = states.get(name)
    if entry is None:
        return None
    applies = []
    if "variants" in entry:
        v = _variant(entry["variants"], props)
        if v:
            applies.append(v)
    for part in entry.get("multipart", []):
        if _matches(part.get("when"), props):
            a = part["apply"]
            applies.append(a[0] if isinstance(a, list) else a)
    height, width = atlas.shape[:2]
    boxes = []
    for a in applies:
        rx, ry = int(a.get("x", 0)), int(a.get("y", 0))
        for e in a["model"].get("elements", []):
            c1 = _rotate([v / 16 - 0.5 for v in e["from"]], rx, ry)
            c2 = _rotate([v / 16 - 0.5 for v in e["to"]], rx, ry)
            lo = [min(p, q) + 0.5 for p, q in zip(c1, c2)]
            hi = [max(p, q) + 0.5 for p, q in zip(c1, c2)]
            for k in range(3):  # a flat plane (a flower's sheet) gets a little thickness
                if hi[k] - lo[k] < 0.02:
                    mid = (lo[k] + hi[k]) / 2
                    lo[k], hi[k] = mid - 0.01, mid + 0.01
            faces: list = [None] * 6
            for direction, face in e.get("faces", {}).items():
                n = _rotate([int(c) for c in NORMALS[FACES.index(direction)]], rx, ry)
                axis = max(range(3), key=lambda i: abs(n[i]))
                t = face["texture"]
                u, v, su, sv = t["u"] * width, t["v"] * height, t["su"] * width, t["sv"] * height
                if su < 0:  # a mirrored face: the same rectangle, given from its far edge
                    u, su = u + su, -su
                if sv < 0:
                    v, sv = v + sv, -sv
                faces[axis * 2 + (n[axis] > 0)] = (u, v, su, sv, "tintindex" in face)
            boxes.append((tuple(lo), tuple(hi), tuple(faces)))
    if not boxes:
        return None
    keep = sorted(range(len(boxes)), key=lambda i: -math.prod(h - l for l, h in zip(boxes[i][0], boxes[i][1])))[:MAX_BOXES]
    return tuple(boxes[i] for i in sorted(keep))  # the largest ones, in the model's order (overlays come last)


def empty_run(filled: np.ndarray, cap: int = 24) -> np.ndarray:
    """Per cell, how many cells away the nearest filled one is, counting diagonal steps as one (0 for a filled
    cell, at most `cap`). A ray in a cell with value g can move g - 1 blocks without meeting anything."""
    out = np.full(filled.shape, cap, dtype=np.int16)
    out[filled] = 0
    reached = filled
    for k in range(1, cap):
        grown = reached
        for axis in range(3):
            p = np.pad(grown, [(1, 1) if a == axis else (0, 0) for a in range(3)])
            n = grown.shape[axis]
            grown = p.take(range(0, n), axis) | p.take(range(1, n + 1), axis) | p.take(range(2, n + 2), axis)
        out[grown & ~reached] = k
        reached = grown
        if reached.all():
            break
    return out


class SoftServer:
    """Stands in for render.scene.ViewServer."""

    name = "soft"

    def __init__(self, size: int = 768, supersample: int = 2) -> None:
        self.size, self.supersample = size, supersample
        self.grid: np.ndarray | None = None

    def close(self) -> None:
        self.grid = None

    def ask(self, **req) -> dict:
        if req["op"] == "load":
            return self._load(json.loads(Path(req["path"]).read_text()))
        if req["op"] == "shot":
            if self.grid is None:
                raise RuntimeError("the renderer failed: no build is loaded")
            from PIL import Image

            n = self.size * self.supersample
            img = self._shoot(np.array(req["position"], float), np.array(req["target"], float),
                              np.array(req.get("up") or [0, 1, 0], float), float(req.get("fov") or 35), n)
            im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
            if self.supersample > 1:
                im = im.resize((self.size, self.size), Image.BOX)
            im.save(req["out"])
            return {"ok": True, "out": req["out"]}
        raise RuntimeError(f"the renderer failed: unknown op {req['op']!r}")

    # ---- loading ------------------------------------------------------------------------------------------------

    def _load(self, build: dict) -> dict:
        palette = ["grass_block"] + list(build["palette"])  # entry 0 of the table is the ground
        blocks = np.array([b[:4] for b in build["blocks"]], dtype=np.int64)
        if not len(blocks):
            raise RuntimeError("the renderer failed: empty build (no blocks)")
        lo, hi = blocks[:, :3].min(0), blocks[:, :3].max(0) + 1
        self.origin = np.array([lo[0] - MARGIN, -1, lo[2] - MARGIN], dtype=np.float64)
        shape = (hi[0] - lo[0] + 2 * MARGIN, hi[1] + 1, hi[2] - lo[2] + 2 * MARGIN)
        grid = np.zeros(shape, dtype=np.int32)  # 0 = empty, else palette index + 1
        grid[:, 0, :] = 1
        cell = blocks[:, :3] - self.origin.astype(np.int64)
        grid[cell[:, 0], cell[:, 1], cell[:, 2]] = blocks[:, 3] + 2

        names = [""] + [split(s)[0] for s in palette]
        states = [""] + palette
        full = np.array([False] + [is_full_cube(n) and not n.endswith(("glass", "_leaves", "ice")) for n in names[1:]])
        self.opaque = np.pad(full[grid], 1)  # which cells shade their neighbours' corners
        # Fences, panes, bars and walls join what stands next to them: give every such block the state with its
        # connections, as the game would, so that a row of them is drawn as a rail or a sheet and not as posts.
        kind = [None] + [joins(n) for n in names[1:]]
        joiner = np.array([k is not None for k in kind])
        if joiner[grid].any():
            links = np.pad(joiner[grid] | full[grid], 1)
            near = {"west": links[:-2, 1:-1, 1:-1], "east": links[2:, 1:-1, 1:-1],
                    "north": links[1:-1, 1:-1, :-2], "south": links[1:-1, 1:-1, 2:]}
            mask = sum(near[d].astype(np.int32) << i for i, d in enumerate(("west", "east", "north", "south")))
            for pid in np.unique(grid[joiner[grid]]):
                here = grid == pid
                yes, no = ("low", "none") if kind[pid] == "wall" else ("true", "false")
                for m in np.unique(mask[here]):
                    name, props = split(states[pid])
                    for i, d in enumerate(("west", "east", "north", "south")):
                        props[d] = yes if m >> i & 1 else no
                    grid[here & (mask == m)] = len(states)
                    states.append(name + "[" + ",".join(f"{k}={v}" for k, v in sorted(props.items())) + "]")
                    names.append(name)
        self.grid = grid
        self.gap = empty_run(grid != 0)
        self._tables(states, names)
        return {"ok": True, "min": lo.tolist(), "max": hi.tolist()}

    def _tables(self, states: list[str], names: list[str]) -> None:
        """Per palette entry: its boxes, and for each box face the atlas rectangle, mean colour and tint."""
        _, atlas = model_data()
        flat: dict[tuple, int] = {}  # plain colours for blocks without a model get tiles in an extra strip

        def tile(colour) -> tuple:
            i = flat.setdefault(tuple(round(c, 4) for c in colour), len(flat))
            return (16.0 * (i % 32), atlas.shape[0] + 16.0 * (i // 32), 16.0, 16.0, False)

        entries: list[tuple] = [()]
        for state, name in zip(states[1:], names[1:]):
            m = model(state)
            if m is None:
                top, side = colours(name)
                b = box(state)
                m = ((b[:3], b[3:], (tile(side), tile(side), tile(side), tile(top), tile(side), tile(side))),)
            entries.append(m)
        if flat:
            strip = np.zeros((16 * (len(flat) // 32 + 1), atlas.shape[1], 4), dtype=np.float32)
            for colour, i in flat.items():
                strip[16 * (i // 32):16 * (i // 32) + 16, 16 * (i % 32):16 * (i % 32) + 16] = (*colour, 1.0)
            atlas = np.concatenate([atlas, strip])
        self.atlas = atlas
        n, k = len(entries), max(len(e) for e in entries)
        self.count = np.array([len(e) for e in entries])
        self.lo, self.hi = np.zeros((n, k, 3)), np.zeros((n, k, 3))
        self.rect = np.zeros((n, k, 6, 4))
        self.shown = np.zeros((n, k, 6), dtype=bool)
        self.tinted = np.zeros((n, k, 6), dtype=bool)
        self.mean = np.zeros((n, k, 6, 4))
        means: dict[tuple, np.ndarray] = {}
        for i, e in enumerate(entries):
            for j, (lo, hi, faces) in enumerate(e):
                self.lo[i, j], self.hi[i, j] = lo, hi
                for f, face in enumerate(faces):
                    if face is None:
                        continue
                    r = face[:4]
                    self.rect[i, j, f], self.shown[i, j, f], self.tinted[i, j, f] = r, True, face[4]
                    if r not in means:
                        x0, y0 = int(r[0]), int(r[1])
                        px = atlas[y0:max(y0 + 1, int(r[1] + r[3] + 0.5)), x0:max(x0 + 1, int(r[0] + r[2] + 0.5))].reshape(-1, 4)
                        a = px[:, 3:4]
                        means[r] = np.concatenate([(px[:, :3] * a).sum(0) / max(float(a.sum()), 1e-6), [float(a.mean())]])
                    self.mean[i, j, f] = means[r]
        self.tint = np.array([(1.0, 1.0, 1.0)] + [tint_of(nm) or (1.0, 1.0, 1.0) for nm in names[1:]])
        self.glow = np.array([False] + [any(g in nm for g in GLOW) for nm in names[1:]])
        self.glass = np.array([False] + [nm in ("glass", "glass_pane", "tinted_glass") for nm in names[1:]])

    # ---- drawing ------------------------------------------------------------------------------------------------

    def _surface(self, ids, k, face, local, t, pixel):
        """Colour and opacity where rays meet box k of blocks `ids` on `face`, at `local` position in the cell."""
        lo, hi = self.lo[ids, k], self.hi[ids, k]
        rel = np.clip((local - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        x, y, z = rel[:, 0], rel[:, 1], rel[:, 2]
        # across (s) and down (v) the face, as the game lays textures out
        s = np.select([face == 0, face == 1, face == 4], [z, 1 - z, 1 - x], x)
        v = np.where(face == 2, 1 - z, np.where(face == 3, z, 1 - y))
        r = self.rect[ids, k, face]
        col = np.clip((r[:, 0] + s * r[:, 2]).astype(np.int64), r[:, 0].astype(np.int64), (r[:, 0] + r[:, 2] - 0.01).astype(np.int64))
        row = np.clip((r[:, 1] + v * r[:, 3]).astype(np.int64), r[:, 1].astype(np.int64), (r[:, 1] + r[:, 3] - 0.01).astype(np.int64))
        texel = self.atlas[row, col].astype(np.float64)
        # far away one pixel covers many texels: fade to the face's mean colour instead of sparkling
        far = np.clip((t * pixel * 16 - 1.5) / 3, 0, 1)[:, None]
        mean = self.mean[ids, k, face]
        rgb = texel[:, :3] * (1 - far) + mean[:, :3] * far
        alpha = np.where(far[:, 0] > 0.5, mean[:, 3] > 0.25, texel[:, 3] > 0.1) & self.shown[ids, k, face]
        rgb = np.where(self.tinted[ids, k, face][:, None], rgb * self.tint[ids], rgb)
        return rgb, alpha

    def _shoot(self, position, target, up, fov, n) -> np.ndarray:
        fwd = target - position
        fwd /= np.linalg.norm(fwd) or 1.0
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-6:
            right = np.cross(fwd, np.array([0.0, 0.0, -1.0]))
        right /= np.linalg.norm(right)
        upv = np.cross(right, fwd)
        half = math.tan(math.radians(fov) / 2)
        px = (np.arange(n) + 0.5) / n * 2 - 1
        u, v = np.meshgrid(px * half, -px * half)
        d = fwd + u[..., None] * right + v[..., None] * upv
        d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        o = position - self.origin  # in grid coordinates
        pixel = math.radians(fov) / n  # the angle one pixel covers
        # traced in tiles: small arrays stay in the processor's cache, and numpy lets tiles run side by side
        tiles = [d[i:i + TILE] for i in range(0, len(d), TILE)]
        with ThreadPoolExecutor(WORKERS) as pool:
            return np.concatenate(list(pool.map(lambda rays: self._trace(o, rays, pixel), tiles))).reshape(n, n, 3)

    def _trace(self, o, d, pixel) -> np.ndarray:
        """The colour each ray (from `o`, in grid coordinates, along the rows of `d`) sees."""
        dims = np.array(self.grid.shape)

        # where each ray enters the grid's box
        inv = 1.0 / d
        t1, t2 = (0 - o) * inv, (dims - o) * inv
        t_in = np.minimum(t1, t2).max(1)
        t_out = np.maximum(t1, t2).min(1)
        alive = np.nonzero(t_out > np.maximum(t_in, 0))[0]
        t = np.maximum(t_in[alive], 0) + 1e-6
        dd, ii = d[alive], inv[alive]
        cell = np.clip(np.floor(o + dd * t[:, None]).astype(np.int64), 0, dims - 1)
        step = np.sign(dd).astype(np.int64)
        t_next = ((cell + (step > 0)) - o) * ii
        t_delta = np.abs(ii)
        t_here = t  # where each ray entered the cell it is in

        total = len(d)
        hit_t = np.full(total, np.inf)
        hit_rgb = np.zeros((total, 3))
        hit_face = np.zeros(total, dtype=np.int64)
        hit_cell = np.zeros((total, 3), dtype=np.int64)
        hit_id = np.zeros(total, dtype=np.int64)
        veil = np.zeros(total)  # panes of clear glass each ray has passed through
        for _ in range(int(dims.sum()) + 3):
            if not len(alive):
                break
            ids = self.grid[cell[:, 0], cell[:, 1], cell[:, 2]]
            cand = np.nonzero(ids)[0]
            done = np.zeros(len(alive), dtype=bool)
            if len(cand):
                cid, ccell, cd, ci = ids[cand], cell[cand], dd[cand], ii[cand]
                best_t = np.full(len(cand), np.inf)
                best_rgb = np.zeros((len(cand), 3))
                best_face = np.zeros(len(cand), dtype=np.int64)
                through = np.zeros(len(cand), dtype=bool)
                for k in range(int(self.count[cid].max())):
                    sel = np.nonzero(self.count[cid] > k)[0]
                    sid = cid[sel]
                    a1 = (ccell[sel] + self.lo[sid, k] - o) * ci[sel]
                    a2 = (ccell[sel] + self.hi[sid, k] - o) * ci[sel]
                    near, far = np.minimum(a1, a2), np.maximum(a1, a2)
                    tn, tf = near.max(1), far.min(1)
                    ok = np.nonzero((tf >= tn) & (tn > 1e-4))[0]  # tn <= 0: the camera is inside this box
                    if not len(ok):
                        continue
                    sel, sid, tn = sel[ok], sid[ok], tn[ok]
                    axis = near[ok].argmax(1)
                    face = axis * 2 + (cd[sel, axis] < 0)
                    local = o + cd[sel] * tn[:, None] - ccell[sel]
                    rgb, solid = self._surface(sid, k, face, local, tn, pixel)
                    through[sel[~solid]] |= self.glass[sid[~solid]]
                    win = solid & (tn <= best_t[sel] + 1e-9)  # on a tie the later box (an overlay) is on top
                    w = sel[win]
                    best_t[w], best_rgb[w], best_face[w] = tn[win], rgb[win], face[win]
                got = np.isfinite(best_t)
                rays = alive[cand[got]]
                hit_t[rays], hit_rgb[rays], hit_face[rays] = best_t[got], best_rgb[got], best_face[got]
                hit_cell[rays], hit_id[rays] = ccell[got], cid[got]
                done[cand[got]] = True
                veil[alive[cand[~got & through]]] += 1
            axis = t_next.argmin(1)
            rows = np.arange(len(alive))
            t_here = t_next[rows, axis]
            cell[rows, axis] += step[rows, axis]
            t_next[rows, axis] += t_delta[rows, axis]
            # through open air a ray jumps as far as the nearest block allows instead of going cell by cell
            gap = self.gap[tuple(np.clip(cell, 0, dims - 1).T)]
            far = np.nonzero(gap > 2)[0]
            if len(far):
                tj = t_here[far] + (gap[far] - 2)
                cj = np.floor(o + dd[far] * tj[:, None]).astype(np.int64)
                cell[far], t_here[far] = cj, tj
                t_next[far] = ((cj + (step[far] > 0)) - o) * ii[far]
            keep = ~done & ((cell >= 0) & (cell < dims)).all(1)
            if not keep.all():
                alive, cell, step, t_next, t_delta, dd, ii, t_here = (
                    a[keep] for a in (alive, cell, step, t_next, t_delta, dd, ii, t_here))

        sky = np.clip(d[:, 1], 0, 1)[:, None]
        img = (1 - sky) * np.array([0.80, 0.89, 1.0]) + sky * np.array([0.47, 0.68, 1.0])
        h = np.nonzero(np.isfinite(hit_t))[0]
        if len(h):
            face, ids = hit_face[h], hit_id[h]
            point = o + d[h] * hit_t[h][:, None]
            light = SHADE[face] * self._corner_light(hit_cell[h], face, point - hit_cell[h])
            img[h] = hit_rgb[h] * np.where(self.glow[ids], 1.0, light)[:, None]
        if veil.any():  # a faint sheen where the view is through clear glass
            w = (1 - 0.88 ** veil)[:, None]
            img = img * (1 - w) + np.array([0.86, 0.94, 0.97]) * w
        return img

    def _corner_light(self, cell, face, local) -> np.ndarray:
        """Ambient occlusion as the game does it: a face is darker toward corners that solid blocks close in."""
        axis = face // 2
        out = cell + NORMALS[face] + 1  # the cell the face looks into (+1: self.opaque is padded by one)
        a, b = (axis + 1) % 3, (axis + 2) % 3
        rows = np.arange(len(cell))
        fa, fb = np.clip(local[rows, a], 0, 1), np.clip(local[rows, b], 0, 1)
        limit = np.array(self.opaque.shape) - 1

        def solid(da, db):
            p = out.copy()
            p[rows, a] += da
            p[rows, b] += db
            p = np.clip(p, 0, limit)
            return self.opaque[p[:, 0], p[:, 1], p[:, 2]]

        light = np.zeros(len(cell))
        for sa in (0, 1):
            for sb in (0, 1):
                s1, s2, corner = solid(2 * sa - 1, 0), solid(0, 2 * sb - 1), solid(2 * sa - 1, 2 * sb - 1)
                level = np.where(s1 & s2, 0, 3 - s1.astype(int) - s2.astype(int) - corner.astype(int))
                light += AO[level] * np.where(sa, fa, 1 - fa) * np.where(sb, fb, 1 - fb)
        return light
