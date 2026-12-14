"""Export the gallery's builds for the landing page's animated background (the Lovable site's holo-backdrop).

For each build in web/public/gallery.json, keeps the blocks that can be seen from outside (a block hidden on all
six sides by solid blocks is dropped), draws every kept block as a full cube, and writes:

    <out>/<id>.bin   6 bytes a block: x, y, z (uint8), unused, palette index (uint16, little-endian)
    <out>/<id>.json  {"id", "w", "h", "d", "count", "palette": [{"top", "side", "bottom", "tintTop", "tintSide"}]}

where top/side/bottom are texture rectangles [u0, v0, u1, v1] in the demo's block atlas (textures/1.20.1.png)
and the tints are the plains biome colours for faces Minecraft tints (grass, leaves, water), else null. Small
non-cube blocks (torches, flowers, rails, panes) are left out: as full cubes they would look wrong.

    python web/make_backdrop.py <lovable-site>/public/backdrop     (after npm run build, which writes dist/)
"""

import json
import struct
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
STATES = WEB / "dist" / "blocksStates" / "1.20.1.json"
GRASS = [0x91 / 255, 0xBD / 255, 0x59 / 255]  # plains grass
FOLIAGE = [0x77 / 255, 0xAB / 255, 0x2F / 255]  # plains foliage
WATER = [0x3F / 255, 0x76 / 255, 0xE4 / 255]
SEE_THROUGH = ("glass", "leaves", "water", "ice", "slab", "stairs", "fence", "wall", "pane", "bars", "door",
               "trapdoor", "carpet", "snow", "lantern", "chain")


def parse(state: str) -> tuple[str, dict]:
    name, _, rest = state.partition("[")
    props = dict(p.split("=", 1) for p in rest.rstrip("]").split(",") if "=" in p)
    return name.removeprefix("minecraft:"), props


def model_of(entry: dict, props: dict) -> dict | None:
    variants = entry.get("variants")
    if variants:
        for key, v in variants.items():
            want = dict(p.split("=", 1) for p in key.split(",") if "=" in p)
            if all(props.get(k) == val for k, val in want.items()):
                v = v[0] if isinstance(v, list) else v
                return v.get("model")
        v = next(iter(variants.values()))
        return (v[0] if isinstance(v, list) else v).get("model")
    for part in entry.get("multipart", []):
        a = part.get("apply")
        if a:
            return (a[0] if isinstance(a, list) else a).get("model")
    return None


def rect(tex: dict | None) -> list[float] | None:
    if not tex:
        return None
    return [round(tex["u"], 6), round(tex["v"], 6), round(tex["u"] + tex["su"], 6), round(tex["v"] + tex["sv"], 6)]


def look(state: str, states: dict) -> dict | None:
    """How a block state is drawn as a cube, or None to leave it out."""
    name, props = parse(state)
    entry = states.get(name)
    if not entry:
        return None
    model = model_of(entry, props) or {}
    if name in ("water", "lava"):
        tex = rect(model.get("textures", {}).get("particle"))
        tint = WATER if name == "water" else None
        return {"top": tex, "side": tex, "bottom": tex, "tintTop": tint, "tintSide": tint} if tex else None
    elements = model.get("elements") or []
    if not elements:
        return None
    vol = lambda e: max(0, e["to"][0] - e["from"][0]) * max(0, e["to"][1] - e["from"][1]) * max(0, e["to"][2] - e["from"][2])
    if sum(vol(e) for e in elements) < 0.25 * 16 ** 3:
        return None
    big = max(elements, key=vol)
    faces = big.get("faces", {})
    side = faces.get("north") or faces.get("south") or faces.get("east") or faces.get("west")
    up, down = faces.get("up") or side, faces.get("down") or side
    if not side:
        side = up or down
    if not (up and side and down):
        return None

    def tint(face: dict) -> list[float] | None:
        if "tintindex" not in face:
            return None
        return FOLIAGE if "leaves" in name or "vine" in name else GRASS

    return {"top": rect(up["texture"]), "side": rect(side["texture"]), "bottom": rect(down["texture"]),
            "tintTop": tint(up), "tintSide": tint(side)}


def export(build: dict, states: dict, out: Path) -> str:
    palette = build["palette"]
    looks = [look(p, states) for p in palette]
    blocks = [(x, y, z, i) for x, y, z, i in build["blocks"] if looks[i]]
    mn = [min(b[k] for b in blocks) for k in range(3)]
    blocks = [(x - mn[0], y - mn[1], z - mn[2], i) for x, y, z, i in blocks]
    kind = {}
    for x, y, z, i in blocks:
        name = parse(palette[i])[0]
        kind[(x, y, z)] = "water" if name == "water" else ("clear" if any(s in name for s in SEE_THROUGH) else "solid")

    def hides(p: tuple, me: str) -> bool:
        k = kind.get(p)
        return k == "solid" or (k == "water" and me == "water")

    keep = []
    for x, y, z, i in blocks:
        me = kind[(x, y, z)]
        if not all(hides(n, me) for n in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1))):
            keep.append((x, y, z, i))
    used = sorted({i for *_, i in keep})
    remap = {i: n for n, i in enumerate(used)}
    data = b"".join(struct.pack("<BBBBH", x, y, z, 0, remap[i]) for x, y, z, i in keep)
    (out / f"{build['id']}.bin").write_bytes(data)
    w, h, d = (max(b[k] for b in keep) + 1 for k in range(3))
    meta = {"id": build["id"], "w": w, "h": h, "d": d, "count": len(keep), "palette": [looks[i] for i in used]}
    (out / f"{build['id']}.json").write_text(json.dumps(meta, separators=(",", ":")))
    return f"{build['id']}: {len(keep):,} of {len(build['blocks']):,} blocks kept, {len(data) // 1024} KB, {w}x{h}x{d}"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    states = json.loads(STATES.read_text())
    for g in json.loads((WEB / "public" / "gallery.json").read_text()):
        print(export(json.loads((WEB / "public" / "builds" / f"{g['id']}.json").read_text()), states, out))


if __name__ == "__main__":
    main()
