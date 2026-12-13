"""Ask the deployed student (same settings as /build and the web API) for gallery builds, 2 per prompt.

The gallery's builds were made this way: run it from the repo root with the Modal CLI logged in, then copy the
chosen files to web/public/builds/<id>.json and their renders to web/public/thumbs/<id>.jpg (320x320), and list
them in web/public/gallery.json. Only the PROMPTS of the last batch are here.

    PYTHONPATH=. uv run python web/live_gallery.py /tmp/gallery
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from mc.server import STUDENT_SYSTEM, Builder, ModalBackend

OUT = Path(sys.argv[1])  # e.g. /tmp/gallery: render them with render.client.render_builds, pick the best
PROMPTS = {
 "cherry-temple": "A Japanese temple complex on a hill: a red five-storey pagoda, a wooden main hall with curved tiled roofs, red torii gates over a stone stairway, a koi pond with a bridge, and pink cherry blossom trees all around.",
 "giant-robot": "A giant robot standing in a ruined city, arms raised, built of iron and steel plates with glowing eyes and a reactor core in its chest, broken buildings and rubble around its feet.",
 "amusement-park": "A colourful amusement park with a big ferris wheel, a looping roller coaster, a carousel, a striped circus tent and food stalls along winding paths.",
 "wizard-tower": "A tall crooked wizard's tower of stone with a purple spiral roof, glowing windows, floating crystals around its top, and a small herb garden and pond at its base.",
 "viking-village": "A Viking village on a fjord shore: longhouses with turf roofs, a great hall, a wooden palisade, longships pulled up on the beach, and snowy mountains behind.",
}
OUT.mkdir(parents=True, exist_ok=True)
builder = Builder(ModalBackend("checkpoints/xl2_r2_pos", system=STUDENT_SYSTEM, summon=True), n=1, tries=2,
                  temp=0.7, min_p=0.05, max_tokens=12288)

def one(job):
    key, k = job
    blocks = {}; t0 = time.time(); final = None
    try:
        for ev in builder.build_stream(PROMPTS[key], "xlarge"):
            for x, y, z in ev.get("remove") or []: blocks.pop((x, y, z), None)
            for x, y, z, b in ev.get("set") or []: blocks[(x, y, z)] = b
            if ev["type"] == "final": final = ev
    except Exception as e:
        return f"{key}{k} ERROR {e!r}"
    if not (final and final.get("ok")) or not blocks:
        return f"{key}{k} FAILED {(final or {}).get('error')}"
    pal = sorted(set(blocks.values())); ix = {b: i for i, b in enumerate(pal)}
    (OUT / f"{key}-{k}.json").write_text(json.dumps({"id": key, "prompt": PROMPTS[key], "palette": pal,
        "blocks": [[x, y, z, ix[b]] for (x, y, z), b in blocks.items()]}, separators=(",", ":")))
    return f"{key}-{k} ok {len(blocks)} blocks {time.time() - t0:.0f}s"

jobs = [(k, i) for k in PROMPTS for i in (1, 2)]
with ThreadPoolExecutor(5) as pool:
    for r in pool.map(one, jobs): print(r, flush=True)
