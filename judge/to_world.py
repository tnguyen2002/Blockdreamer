"""Put graded builds into a Minecraft world, side by side, to walk around them in the game.

    uv run python -m judge.to_world --run data/eval/groups_sft_v3_r2/samples.jsonl \\
        --scores data/judge/grade/groups_sft_v3_r2/scores.jsonl --world Judge_Test

This writes a datapack (<world>/datapacks/<--pack>) and changes nothing else in the world: each build becomes a
structure file, and three functions place them. In the game (cheats on), stand on open ground and run:
    /reload
    /function judge:prepare      loads the chunks the builds need; wait a few seconds
    /function judge:place        places every build, starting a few blocks in front of you (toward +x, +z)
    /function judge:cleanup      afterwards: lets those chunks unload again
Rows (going south, +z) are requests, columns (going east, +x) are that request's samples in order. At the
north-west corner of every plot a sign gives the request, the sample and the judge's score; a sample whose program
crashed gets only the sign. Builds sit on the ground you stand on (their y = 0 at your feet).

Needs Minecraft 1.20.1 (structure files and the pack carry that version). Removing the datapack folder undoes
everything except blocks already placed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import struct
from pathlib import Path

DATA_VERSION, PACK_FORMAT = 3465, 15  # Minecraft 1.20.1
GAP = 10  # blocks between plots
SAVES = Path.home() / "Library" / "Application Support" / "minecraft" / "saves"


# ---- NBT (just what a structure file needs) ---------------------------------------------------------------------
class Byte(int):
    pass


def _tag(v) -> int:
    return 1 if isinstance(v, Byte) else 3 if isinstance(v, int) else 8 if isinstance(v, str) else 9 if isinstance(v, list) else 10


def _payload(v) -> bytes:
    if isinstance(v, Byte):
        return struct.pack(">b", v)
    if isinstance(v, int):
        return struct.pack(">i", v)
    if isinstance(v, str):
        raw = v.encode("utf-8")
        return struct.pack(">H", len(raw)) + raw
    if isinstance(v, list):
        return struct.pack(">bi", _tag(v[0]) if v else 0, len(v)) + b"".join(_payload(x) for x in v)
    return b"".join(bytes([_tag(x)]) + _payload(k) + _payload(x) for k, x in v.items()) + b"\x00"


def nbt_file(root: dict) -> bytes:
    return gzip.compress(b"\x0a" + _payload("") + _payload(root))


def state(block: str) -> dict:
    name, _, props = block.partition("[")
    out: dict = {"Name": name if ":" in name else f"minecraft:{name}"}
    if props:
        out["Properties"] = dict(kv.split("=", 1) for kv in props.rstrip("]").split(","))
    return out


def structure(build: dict) -> tuple[bytes, list[int]]:
    """A build as a structure file, moved so its lowest x and z are 0 (y is kept: y = 0 stays on the ground)."""
    x0, z0 = min(b[0] for b in build["blocks"]), min(b[2] for b in build["blocks"])
    size = [max(b[0] for b in build["blocks"]) - x0 + 1, max(b[1] for b in build["blocks"]) + 1,
            max(b[2] for b in build["blocks"]) - z0 + 1]
    blocks = [{"pos": [x - x0, y, z - z0], "state": i} for x, y, z, i in build["blocks"]]
    return nbt_file({"DataVersion": DATA_VERSION, "size": size, "palette": [state(p) for p in build["palette"]],
                     "blocks": blocks, "entities": []}), size


def sign(lines: list[str]) -> bytes:
    text = {"messages": [json.dumps({"text": l[:15]}) for l in (lines + [""] * 4)[:4]], "color": "black",
            "has_glowing_text": Byte(0)}
    blank = {"messages": [json.dumps({"text": ""})] * 4, "color": "black", "has_glowing_text": Byte(0)}
    return nbt_file({"DataVersion": DATA_VERSION, "size": [1, 1, 1],
                     "palette": [{"Name": "minecraft:oak_sign", "Properties": {"rotation": "8", "waterlogged": "false"}}],
                     "blocks": [{"pos": [0, 0, 0], "state": 0,
                                 "nbt": {"id": "minecraft:sign", "front_text": text, "back_text": blank, "is_waxed": Byte(1)}}],
                     "entities": []})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="a samples/programs file; builds are in <run>_builds/")
    ap.add_argument("--scores", type=Path, help="judge.grade's scores.jsonl for that file, for the signs")
    ap.add_argument("--world", required=True, help="a world's name in the Minecraft saves folder, or a path to one")
    ap.add_argument("--pack", default="judge_builds", help="the datapack's folder name (replaced if it exists)")
    ap.add_argument("--name", default="judge", help="the functions' namespace: /function <name>:place. Give each "
                    "set of builds its own --pack and --name to keep several in one world")
    args = ap.parse_args()

    world = Path(args.world) if Path(args.world).is_dir() else SAVES / args.world
    if not (world / "level.dat").exists():
        raise SystemExit(f"{world} is not a Minecraft world")
    builds_dir = args.run.with_name(args.run.stem + "_builds")
    scores = {}
    if args.scores:
        for r in map(json.loads, args.scores.open()):
            scores[r["id"]] = r.get("score")
    rows: dict[str, list[dict]] = {}
    for r in map(json.loads, args.run.open()):
        rows.setdefault(r.get("group") or r["id"], []).append(r)

    pack = world / "datapacks" / args.pack
    if pack.exists():
        shutil.rmtree(pack)
    structures, functions = pack / "data" / args.name / "structures", pack / "data" / args.name / "functions"
    structures.mkdir(parents=True)
    functions.mkdir(parents=True)
    (pack / "pack.mcmeta").write_text(json.dumps({"pack": {"pack_format": PACK_FORMAT, "description": "Graded builds (judge.to_world)"}}))

    prepare, place, cleanup, placed = [], [], [], 0
    z = 4
    for gid, samples in rows.items():
        x, depth = 4, 0
        for n, s in enumerate(sorted(samples, key=lambda s: s.get("sample", 0)), 1):
            path = builds_dir / f"{s['id']}.json"
            score = scores.get(s["id"])
            label = [" ".join(s["prompt"].split())[:15], f"{s.get('size', '')} #{s.get('sample', n)}",
                     "crashed" if not path.exists() else "judge " + ("-" if score is None else format(score, "g")), s["id"][:15]]
            (structures / f"sign_{s['id']}.nbt").write_bytes(sign(label))
            size = [8, 1, 8]
            if path.exists():
                data, size = structure(json.loads(path.read_text()))
                (structures / f"{s['id']}.nbt").write_bytes(data)
                place.append(f"place template {args.name}:{s['id']} ~{x} ~ ~{z}")
                placed += 1
            place.append(f"place template {args.name}:sign_{s['id']} ~{x - 2} ~ ~{z - 2}")
            box = f"~{x - 2} ~{z - 2} ~{x + size[0]} ~{z + size[2]}"
            prepare.append(f"forceload add {box}")
            cleanup.append(f"forceload remove {box}")
            x += size[0] + GAP
            depth = max(depth, size[2])
        z += depth + GAP
    (functions / "prepare.mcfunction").write_text("\n".join(prepare + [f"say Chunks are loading; wait a few seconds, then /function {args.name}:place"]) + "\n")
    (functions / "place.mcfunction").write_text("\n".join(place + [f"say Placed {placed} builds: requests run south, samples run east"]) + "\n")
    (functions / "cleanup.mcfunction").write_text("\n".join(cleanup) + "\n")
    print(f"{placed} builds in {len(rows)} rows -> {pack}\nthe whole layout is about {max(int(c.split('~')[3].split()[0]) for c in prepare)} blocks "
          f"east by {z} blocks south of where you stand.\nIn the game: /reload, /function {args.name}:prepare, wait, /function {args.name}:place")


if __name__ == "__main__":
    main()
