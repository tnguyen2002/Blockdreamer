"""Does the GRPO judge prefer the builds you prefer? Label pairs in the browser, then compare with its scores.

    uv run python -m judge.prefs                      # the labelling page, http://127.0.0.1:8779
    uv run python -m judge.prefs report               # agreement between the labels so far and the judge

A pair is two builds sampled for the same request in a GRPO round (data/grpo/<round>), shown with the eight
pictures the judge itself was given (judge/sheets.py), left and right in random order and without the scores.
You say which is better and by how much: left much better, left a bit better, about the same, and the same two
for the right. Pairs are chosen once (<out>/pairs.json) so that the judge's own gap between the two is spread
evenly over GAPS, one pair per request, and they are ordered so that any number of labels from the start covers
every gap evenly. Labels are saved as you go to <out>/labels.json: {"<pair id>": {"choice": -2..2, "note", "updated"}},
where a negative choice is for the build stored as "a" and a positive one for "b".

The report says how often the judge has the same build ahead, split by the size of its gap and by how sure you
were, and whether its gap grows with yours: for GRPO the sizes of the gaps matter, not only the order.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from judge.sheets import VIEWS

GAPS = ((0, 5), (5, 10), (10, 20), (20, 101))  # the judge's gap between the two builds, in points; [lo, hi)
LOCK = threading.Lock()


def bucket(gap: float) -> int:
    return next(i for i, (lo, hi) in enumerate(GAPS) if lo <= gap < hi)


def make_pairs(rd: Path, per_gap: int, seed: int) -> list[dict]:
    """One pair of built samples per request, the judge's gaps spread evenly over GAPS, interleaved by gap."""
    rows = {r["id"]: r for r in map(json.loads, (rd / "samples.jsonl").open())}
    rng = random.Random(seed)
    by_gap: list[list[dict]] = [[] for _ in GAPS]
    groups = [json.loads(l) for l in (rd / "scores.jsonl").open()]
    rng.shuffle(groups)
    for n, g in enumerate(groups):
        built = [k for k, st in enumerate(g["status"]) if st == "done" and g["rewards"][k] is not None]
        options = [(a, b) for i, a in enumerate(built) for b in built[i + 1:]]
        want = n % len(GAPS)  # aim each request at one gap, so that the rare gaps are not left short
        options.sort(key=lambda p: (bucket(abs(g["rewards"][p[0]] - g["rewards"][p[1]])) != want, rng.random()))
        if not options:
            continue
        a, b = options[0] if rng.random() < 0.5 else options[0][::-1]
        r = rows[g["group"]]
        pair = {"id": f"{g['group']}_{a + 1}v{b + 1}", "group": g["group"], "prompt": r["prompt"], "size": r["size"],
                "a": f"{g['group']}_s{a + 1}", "b": f"{g['group']}_s{b + 1}",
                "score_a": g["rewards"][a], "score_b": g["rewards"][b]}
        by_gap[bucket(abs(pair["score_a"] - pair["score_b"]))].append(pair)
    out = []
    for i in range(per_gap):
        out += [b[i] for b in by_gap if i < len(b)]
    return out


def tiles(rd: Path, build: str) -> list[str]:
    done = rd / "judge" / build / "done.json"
    return [Path(p).name for p in json.loads(done.read_text())["tiles"]]


def report(pairs: list[dict], labels: dict) -> str:
    rows = [(p, labels[p["id"]]["choice"]) for p in pairs if p["id"] in labels]
    if not rows:
        return "No labels yet."
    # d: the judge's gap in favour of the build you chose (for "about the same": the absolute gap)
    picked = [(p, c, (p["score_b"] - p["score_a"]) * (1 if c > 0 else -1)) for p, c in rows if c != 0]
    same = [abs(p["score_b"] - p["score_a"]) for p, c in rows if c == 0]

    def line(name: str, xs: list) -> str:
        if not xs:
            return f"  {name:<28} no pairs"
        agree, tie = sum(d > 0 for *_, d in xs), sum(d == 0 for *_, d in xs)
        return (f"  {name:<28} {agree}/{len(xs)} agree ({100 * agree / len(xs):.0f}%)"
                + (f", {tie} scored level" if tie else "") + f"; judge's mean gap your way {statistics.mean(d for *_, d in xs):+.1f}")

    out = [f"{len(rows)} of {len(pairs)} pairs labelled: {len(picked)} with a preference, {len(same)} about the same.", "",
           "Does the judge have your pick ahead?", line("all pairs with a preference", picked),
           "", "By how sure you were:",
           line("much better", [x for x in picked if abs(x[1]) == 2]), line("a bit better", [x for x in picked if abs(x[1]) == 1]),
           f"  {'about the same':<28} " + (f"judge's mean gap between them {statistics.mean(same):.1f} points ({len(same)} pairs)" if same else "no pairs"),
           "", "By the size of the judge's gap:"]
    for lo, hi in GAPS:
        out.append(line(f"{lo} to {min(hi, 100)} points", [x for x in picked if lo <= abs(x[2]) < hi]))
    wrong = sorted((x for x in picked if x[2] < 0), key=lambda x: x[2])[:10]
    if wrong:
        out += ["", "Largest disagreements (the judge's gap against your pick):"]
        for p, c, d in wrong:
            mine, other = (p["b"], p["a"]) if c > 0 else (p["a"], p["b"])
            note = labels[p["id"]].get("note") or ""
            out.append(f"  {d:+6.1f}  you: {mine} ({'much' if abs(c) == 2 else 'a bit'}) over {other}  [{p['size']}] {p['prompt'][:70]}"
                       + (f"\n          note: {note}" if note else ""))
    return "\n".join(out)


PAGE = """<!doctype html><meta charset="utf-8"><title>Which build is better?</title>
<style>
body{margin:0;font:15px/1.45 -apple-system,system-ui,sans-serif;background:#16181c;color:#e8e8e8}
header{padding:12px 20px;border-bottom:1px solid #333}
#meta{color:#9aa;font-size:13px;display:flex;gap:16px;align-items:center}
#prompt{margin-top:6px;font-size:16px;max-width:1500px}
main{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px 20px 150px}
section h2{margin:0 0 8px;font-size:15px;color:#9cf}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
figure{margin:0;background:#fff;border-radius:4px;overflow:hidden;cursor:zoom-in}
figure img{width:100%;display:block}
figcaption{background:#22252b;color:#bbb;font-size:12px;padding:3px 6px}
footer{position:fixed;bottom:0;left:0;right:0;background:#1d2026;border-top:1px solid #333;padding:10px 20px}
#choices{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}
button{font:inherit;padding:10px;border-radius:6px;border:1px solid #445;background:#2a2e36;color:#eee;cursor:pointer}
button:hover{background:#3a404c} button.on{background:#2f6fd0;border-color:#6aa2ff}
#row2{display:flex;gap:8px;margin-top:8px} #note{flex:1;padding:8px;border-radius:6px;border:1px solid #445;background:#111;color:#eee;font:inherit}
#zoom{position:fixed;inset:0;background:#000d;display:none;align-items:center;justify-content:center;cursor:zoom-out;z-index:9}
#zoom img{max-width:96vw;max-height:96vh;background:#fff}
a{color:#9cf} pre{white-space:pre-wrap;padding:20px;font-size:14px}
</style>
<header><div id="meta"><span id="count"></span><span id="size"></span><a href="/report" target="_blank">results so far</a>
<span>keys: 1 to 5 choose, ← → move, click a picture to enlarge</span></div><div id="prompt"></div></header>
<main><section><h2>Left</h2><div class="grid" id="left"></div></section><section><h2>Right</h2><div class="grid" id="right"></div></section></main>
<footer><div id="choices"></div><div id="row2"><button id="back">← back</button>
<input id="note" placeholder="optional note: why?"><button id="next">next →</button></div></footer>
<div id="zoom"><img></div>
<script>
const NAMES=["Left much better","Left a bit better","About the same","Right a bit better","Right much better"];
let pairs=[],labels={},i=0;
const $=id=>document.getElementById(id);
function show(){const p=pairs[i],l=labels[p.id];
  $("count").textContent=`pair ${i+1} of ${pairs.length} · ${Object.keys(labels).length} labelled`;
  $("size").textContent="size: "+p.size; $("prompt").textContent=p.prompt; $("note").value=l&&l.note||"";
  for(const side of ["left","right"]){$(side).innerHTML=p[side].map((t,k)=>`<figure><img src="/img/${t}"><figcaption>${p.views[k]}</figcaption></figure>`).join("")}
  $("choices").innerHTML=NAMES.map((n,k)=>`<button data-k="${k}" class="${l&&l.shown===k-2?"on":""}">${k+1} · ${n}</button>`).join("");
  window.scrollTo(0,0)}
async function choose(k){const p=pairs[i];
  const r=await fetch("/label",{method:"POST",body:JSON.stringify({id:p.id,shown:k-2,note:$("note").value})});
  labels[p.id]=await r.json(); if(i<pairs.length-1){i++;show()}else{show();$("count").textContent+=" · all done"}}
document.addEventListener("click",e=>{const b=e.target.closest("#choices button"); if(b)choose(+b.dataset.k);
  const f=e.target.closest("figure"); if(f){$("zoom").querySelector("img").src=f.querySelector("img").src;$("zoom").style.display="flex"}
  if(e.target.closest("#zoom"))$("zoom").style.display="none"});
$("back").onclick=()=>{if(i>0){i--;show()}}; $("next").onclick=()=>{if(i<pairs.length-1){i++;show()}};
document.addEventListener("keydown",e=>{if(e.target.id==="note"){if(e.key==="Escape")e.target.blur();return}
  if(e.key>="1"&&e.key<="5")choose(+e.key-1); if(e.key==="ArrowLeft")$("back").click(); if(e.key==="ArrowRight")$("next").click();
  if(e.key==="Escape")$("zoom").style.display="none"});
fetch("/data").then(r=>r.json()).then(d=>{pairs=d.pairs;labels=d.labels;
  const first=pairs.findIndex(p=>!labels[p.id]); i=first<0?pairs.length-1:first; show()});
</script>"""


def serve(rd: Path, out: Path, pairs: list[dict], port: int) -> None:
    labels_path = out / "labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    # which build is on the left is fixed per pair, so that going back shows the same page
    flip = {p["id"]: random.Random(p["id"]).random() < 0.5 for p in pairs}

    def shown(p: dict) -> dict:
        left, right = (p["b"], p["a"]) if flip[p["id"]] else (p["a"], p["b"])
        return {"id": p["id"], "prompt": p["prompt"], "size": p["size"], "views": VIEWS,
                "left": [f"{left}/{t}" for t in tiles(rd, left)], "right": [f"{right}/{t}" for t in tiles(rd, right)]}

    def for_page(label: dict, pid: str) -> dict:
        return {**label, "shown": -label["choice"] if flip[pid] else label["choice"]}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/data":
                with LOCK:
                    seen = {k: for_page(v, k) for k, v in labels.items() if k in flip}
                self.send(json.dumps({"pairs": [shown(p) for p in pairs], "labels": seen}).encode(), "application/json")
            elif path == "/report":
                with LOCK:
                    text = report(pairs, labels)
                self.send(("<!doctype html><meta charset='utf-8'><body style='background:#16181c;color:#e8e8e8'>"
                           f"<pre style='font-size:14px;padding:20px'>{text.replace('<', '&lt;')}</pre>").encode(), "text/html; charset=utf-8")
            elif path.startswith("/img/"):
                f = (rd / "judge" / path[5:]).resolve()
                if (rd / "judge").resolve() in f.parents and f.suffix == ".png" and f.exists():
                    self.send(f.read_bytes(), "image/png")
                else:
                    self.send(b"not found", "text/plain", 404)
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pid, k = body.get("id"), body.get("shown")
            if urlparse(self.path).path != "/label" or pid not in flip or k not in (-2, -1, 0, 1, 2):
                return self.send(b"bad request", "text/plain", 400)
            label = {"choice": -k if flip[pid] else k, "note": str(body.get("note") or "").strip(),
                     "updated": datetime.now().isoformat(timespec="seconds")}
            with LOCK:
                labels[pid] = label
                labels_path.write_text(json.dumps(labels, indent=1))
            self.send(json.dumps(for_page(label, pid)).encode(), "application/json")

        def log_message(self, *args) -> None:
            pass

    print(f"{len(pairs)} pairs, {len(labels)} labelled; http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="serve", choices=("serve", "report"))
    ap.add_argument("--round", type=Path, default=Path("data/grpo/p1_r1"), help="a judged GRPO round")
    ap.add_argument("--out", type=Path, default=Path("data/judge/prefs"))
    ap.add_argument("--per-gap", type=int, default=25, help="pairs per judge gap range (of %d ranges)" % len(GAPS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8779)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs_path = args.out / "pairs.json"
    if pairs_path.exists():
        pairs = json.loads(pairs_path.read_text())
    else:
        pairs = make_pairs(args.round, args.per_gap, args.seed)
        pairs_path.write_text(json.dumps(pairs, indent=1))
    if args.cmd == "report":
        labels_path = args.out / "labels.json"
        print(report(pairs, json.loads(labels_path.read_text()) if labels_path.exists() else {}))
    else:
        serve(args.round, args.out, pairs, args.port)


if __name__ == "__main__":
    main()
