"""Rank the builds of a sample group against each other, in the browser.

    uv run python -m judge.rank                      # every data/eval/groups_*/samples.jsonl
    uv run python -m judge.rank --runs data/eval/groups_sft_v3_r2/samples.jsonl --port 8778

Each page shows one request and the builds sampled for it side by side (pictures from render/soft.py, made on
first view and kept in <out>/pictures). Give every build a place (1 = best; the same place twice is a tie), a
comment if you like, and a note for the group. Everything is saved as you go to <out>/rankings.json, one entry
per group:

    {"<run>/<group>": {"run": ..., "group": ..., "prompt": ..., "ranks": {"<id>": 1, ...},
                       "comments": {"<id>": "..."}, "note": "...", "updated": "..."}}

The judge's scores (--grades <run folder>=<scores.jsonl from judge.grade> ...) stay hidden until you ask for them, so they
do not steer the ranking.
"""

from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ANGLES = ("ne", "se", "sw", "nw", "top")


class Store:
    def __init__(self, runs: list[Path], grades: list[str], out: Path) -> None:
        self.out, self.lock, self.render_lock = out, threading.Lock(), threading.Lock()
        out.mkdir(parents=True, exist_ok=True)
        self.groups: dict[str, dict] = {}
        self.builds: dict[str, Path] = {}  # "<run>/<id>" -> build file
        for run in runs:
            name = run.parent.name
            for r in map(json.loads, run.open()):
                key = f"{name}/{r.get('group') or r['id']}"
                g = self.groups.setdefault(key, {"key": key, "run": name, "group": r.get("group") or r["id"],
                                                 "prompt": r["prompt"], "size": r.get("size", ""), "builds": []})
                path = run.with_name(run.stem + "_builds") / f"{r['id']}.json"
                g["builds"].append({"id": r["id"], "sample": r.get("sample", len(g["builds"]) + 1),
                                    "built": path.exists(), "blocks": r.get("blocks"), "scores": []})
                self.builds[f"{name}/{r['id']}"] = path
        by_id: dict[str, list] = {}
        for g in self.groups.values():
            g["builds"].sort(key=lambda b: b["sample"])
            for b in g["builds"]:
                by_id.setdefault(f"{g['run']}/{b['id']}", b["scores"])
        for spec in grades:  # "<run folder>=<scores.jsonl>": ids repeat between runs, so say which run was graded
            name, _, path = str(spec).rpartition("=")
            for r in map(json.loads, Path(path).open()):
                for key, scores in by_id.items():
                    if key.endswith("/" + r["id"]) and r.get("score") is not None and (not name or key.startswith(name + "/")):
                        scores.append({"score": r["score"], "rubric": r.get("rubric")})

    def rankings(self) -> dict:
        p = self.out / "rankings.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save(self, key: str, body: dict) -> dict:
        g = self.groups[key]
        ids = {b["id"] for b in g["builds"]}
        ranks = {i: int(v) for i, v in (body.get("ranks") or {}).items() if i in ids and str(v).isdigit() and 1 <= int(v) <= 9}
        comments = {i: str(v).strip()[:4000] for i, v in (body.get("comments") or {}).items() if i in ids and str(v).strip()}
        note = str(body.get("note") or "").strip()[:8000]
        with self.lock:
            data = self.rankings()
            if ranks or comments or note:
                data[key] = {"run": g["run"], "group": g["group"], "prompt": g["prompt"], "ranks": ranks,
                             "comments": comments, "note": note, "updated": datetime.now().isoformat(timespec="seconds")}
            else:
                data.pop(key, None)
            tmp = self.out / "rankings.json.tmp"
            tmp.write_text(json.dumps(data, indent=1))
            tmp.replace(self.out / "rankings.json")
        return data.get(key, {})

    def picture(self, key: str, angle: str) -> Path | None:
        """The overview picture of a build from one angle; all five are rendered the first time one is asked for."""
        if key not in self.builds or angle not in ANGLES or not self.builds[key].exists():
            return None
        folder = self.out / "pictures" / key
        with self.render_lock:
            if not (folder / ".done").exists():
                from render.scene import Scene

                with Scene(json.loads(self.builds[key].read_text()), folder, renderer="soft") as scene:
                    scene.overview()
                (folder / ".done").write_text("")
        found = sorted(folder.glob(f"*overview_{angle}.png"))
        return found[0] if found else None


class Handler(BaseHTTPRequestHandler):
    store: Store

    def log_message(self, *args) -> None:
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if kind.startswith("application/json") else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, code: int = 200) -> None:
        self._send(code, json.dumps(value).encode(), "application/json")

    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/groups":
            self._json({"groups": list(self.store.groups.values()), "rankings": self.store.rankings()})
        elif url.path == "/picture":
            try:
                p = self.store.picture(q.get("build", [""])[0], q.get("angle", ["se"])[0])
            except Exception as e:  # a build the renderer cannot draw
                return self._send(500, str(e).encode(), "text/plain")
            if p is None:
                return self._send(404, b"no such picture", "text/plain")
            self._send(200, p.read_bytes(), "image/png")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):  # only this page may write
            return self._json({"error": "forbidden"}, 403)
        key = parse_qs(url.query).get("group", [""])[0]
        if url.path != "/api/rank" or key not in self.store.groups:
            return self._json({"error": "not found"}, 404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        self._json(self.store.save(key, body))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Rank builds</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#f6f5f2; --panel:#fff; --ink:#1d1c1a; --soft:#6b6861; --line:#dedbd3; --accent:#2f6f4f; --accent-ink:#fff; --warn:#a2541b; }
@media (prefers-color-scheme: dark) { :root { --bg:#17181a; --panel:#202225; --ink:#ecebe7; --soft:#9c9a93; --line:#34373b; --accent:#6fbf94; --accent-ink:#10231a; --warn:#e0a070; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, sans-serif; display:grid; grid-template-columns:260px 1fr; min-height:100vh; }
nav { border-right:1px solid var(--line); padding:14px 10px; overflow:auto; max-height:100vh; position:sticky; top:0; }
nav h1 { font-size:15px; margin:0 6px 10px; }
nav button { display:block; width:100%; text-align:left; background:none; border:0; color:inherit; font:inherit; padding:7px 8px; border-radius:6px; cursor:pointer; }
nav button:hover { background:var(--line); }
nav button.on { background:var(--accent); color:var(--accent-ink); }
nav small { display:block; color:var(--soft); font-size:12px; }
nav button.on small { color:inherit; opacity:.85; }
main { padding:18px 22px 60px; min-width:0; }
.prompt { font-size:17px; max-width:95ch; margin:0 0 6px; text-wrap:pretty; }
.meta { color:var(--soft); font-size:13px; margin-bottom:12px; }
.bar { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin:10px 0 14px; }
.seg { display:inline-flex; border:1px solid var(--line); border-radius:7px; overflow:hidden; }
.seg button { background:var(--panel); color:inherit; border:0; border-right:1px solid var(--line); padding:5px 11px; font:inherit; cursor:pointer; }
.seg button:last-child { border-right:0; }
.seg button.on { background:var(--accent); color:var(--accent-ink); }
.order { font-weight:600; font-variant-numeric:tabular-nums; }
.order.none { color:var(--soft); font-weight:400; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(330px, 1fr)); gap:14px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }
.card img { width:100%; aspect-ratio:1; display:block; background:var(--line); cursor:zoom-in; }
.card .crash { aspect-ratio:1; display:grid; place-items:center; color:var(--warn); background:var(--bg); }
.card .body { padding:10px 12px 12px; display:grid; gap:8px; }
.card h2 { font-size:15px; margin:0; display:flex; justify-content:space-between; gap:8px; }
.card h2 span { color:var(--soft); font-weight:400; font-size:13px; }
textarea { width:100%; min-height:54px; resize:vertical; font:inherit; color:inherit; background:var(--bg); border:1px solid var(--line); border-radius:7px; padding:7px 9px; }
.note { margin-top:16px; max-width:95ch; }
.note textarea { min-height:70px; }
label { font-size:13px; color:var(--soft); display:block; margin-bottom:4px; }
.saved { color:var(--soft); font-size:13px; }
.link { background:none; border:0; color:var(--accent); font:inherit; cursor:pointer; padding:0; text-decoration:underline; }
dialog { border:0; padding:0; background:none; max-width:96vw; max-height:96vh; }
dialog img { max-width:96vw; max-height:96vh; display:block; }
dialog::backdrop { background:rgba(0,0,0,.8); }
:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
@media (max-width:800px) { body { grid-template-columns:1fr; } nav { position:static; max-height:none; border-right:0; border-bottom:1px solid var(--line); } }
</style></head><body>
<nav><h1>Groups</h1><div id="list"></div></nav>
<main id="main"></main>
<dialog id="zoom"><img alt=""></dialog>
<script>
const ANGLES = [["ne","North-east"],["se","South-east"],["sw","South-west"],["nw","North-west"],["top","Top"]];
let groups = [], rankings = {}, at = 0, angle = "se", showJudge = false, timer = null;
const $ = (s, el=document) => el.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const state = g => rankings[g.key] || (rankings[g.key] = {ranks:{}, comments:{}, note:""});

function orderText(g) {
  const r = state(g).ranks, tiers = {};
  for (const b of g.builds) if (r[b.id]) (tiers[r[b.id]] ||= []).push("#" + b.sample);
  const keys = Object.keys(tiers).sort((a, b) => a - b);
  return keys.length ? keys.map(k => tiers[k].join(" = ")).join("  >  ") : "";
}
function done(g) { const r = (rankings[g.key] || {}).ranks || {}; return g.builds.filter(b => b.built).every(b => r[b.id]); }

function drawList() {
  $("#list").innerHTML = groups.map((g, i) => `<button class="${i === at ? "on" : ""}" data-i="${i}">${esc(g.prompt.slice(0, 44))}…
    <small>${esc(g.run)} · ${esc(g.size)} · ${done(g) ? "ranked " + esc(orderText(g)) : orderText(g) ? "partly ranked" : "not ranked"}</small></button>`).join("");
}
function draw() {
  const g = groups[at], s = state(g);
  if (!g) { $("#main").textContent = "No groups found."; return; }
  const n = g.builds.length;
  $("#main").innerHTML = `<p class="prompt">${esc(g.prompt)}</p>
    <div class="meta">${esc(g.run)} · ${esc(g.group)} · ${esc(g.size)} · group ${at + 1} of ${groups.length} (j / k to move)</div>
    <div class="bar"><div class="seg" role="group" aria-label="Camera angle">${ANGLES.map(([k, t]) => `<button data-angle="${k}" class="${k === angle ? "on" : ""}">${t}</button>`).join("")}</div>
      <span>Your order: <span id="order" class="order"></span></span>
      <button class="link" id="judge">${showJudge ? "Hide" : "Show"} the judge's scores</button><span class="saved" id="saved"></span></div>
    <div class="grid">${g.builds.map(b => `<section class="card"><div>${b.built
        ? `<img data-build="${esc(g.run + "/" + b.id)}" src="/picture?build=${encodeURIComponent(g.run + "/" + b.id)}&angle=${angle}" alt="Build ${b.sample}">`
        : `<div class="crash">The program crashed: no build</div>`}</div>
      <div class="body"><h2>Build #${b.sample} <span>${b.blocks ? b.blocks + " blocks" : ""}${showJudge && b.scores.length ? " · judge " + b.scores.map(x => Math.round(x.score)).join(", ") : ""}</span></h2>
      ${b.built ? `<div><label>Place (1 is best; give two builds the same place for a tie)</label><div class="seg" role="group">${Array.from({length:n}, (_, k) =>
        `<button data-rank="${k + 1}" data-id="${esc(b.id)}" class="${s.ranks[b.id] === k + 1 ? "on" : ""}" aria-pressed="${s.ranks[b.id] === k + 1}">${k + 1}</button>`).join("")}</div></div>` : ""}
      <div><label for="c_${esc(b.id)}">Comment</label><textarea id="c_${esc(b.id)}" data-comment="${esc(b.id)}">${esc(s.comments[b.id] || "")}</textarea></div></div></section>`).join("")}</div>
    <div class="note"><label for="note">Note on the whole group</label><textarea id="note">${esc(s.note || "")}</textarea></div>`;
  showOrder();
}
function showOrder() {
  const t = orderText(groups[at]), el = $("#order");
  el.textContent = t || "none yet"; el.className = "order" + (t ? "" : " none");
}
function save(now) {
  clearTimeout(timer);
  const g = groups[at], s = state(g);
  $("#saved").textContent = "saving…";
  timer = setTimeout(async () => {
    const r = await fetch("/api/rank?group=" + encodeURIComponent(g.key), {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(s)});
    if (groups[at] === g) $("#saved").textContent = r.ok ? "saved" : "could not save";
    drawList();
  }, now ? 0 : 500);
}
function go(i) { if (i < 0 || i >= groups.length) return; at = i; drawList(); draw(); scrollTo(0, 0); }

document.addEventListener("click", e => {
  const t = e.target;
  if (t.closest("#list button")) return go(+t.closest("#list button").dataset.i);
  if (t.dataset.angle) { angle = t.dataset.angle; return draw(); }
  if (t.id === "judge") { showJudge = !showJudge; return draw(); }
  if (t.dataset.rank) {
    const s = state(groups[at]), v = +t.dataset.rank;
    if (s.ranks[t.dataset.id] === v) delete s.ranks[t.dataset.id]; else s.ranks[t.dataset.id] = v;
    for (const b of t.parentElement.children) { const on = s.ranks[t.dataset.id] === +b.dataset.rank; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); }
    showOrder(); return save(true);
  }
  if (t.dataset.build) { $("#zoom img").src = t.src; return $("#zoom").showModal(); }
  if (t.closest("#zoom")) $("#zoom").close();
});
document.addEventListener("input", e => {
  const s = state(groups[at]);
  if (e.target.dataset.comment) s.comments[e.target.dataset.comment] = e.target.value;
  else if (e.target.id === "note") s.note = e.target.value;
  else return;
  save(false);
});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.metaKey || e.ctrlKey) return;
  if (e.key === "j") go(at + 1); else if (e.key === "k") go(at - 1);
});
fetch("/api/groups").then(r => r.json()).then(d => { groups = d.groups; rankings = d.rankings; drawList(); draw(); });
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="*", help="samples files (default: data/eval/groups_*/samples.jsonl)")
    ap.add_argument("--grades", nargs="*", default=[], help="judge scores that can be shown, each as "
                    "<run folder>=<scores.jsonl>, e.g. groups_sft_v3_r2=data/judge/grade/v4/scores.jsonl")
    ap.add_argument("--out", type=Path, default=Path("data/judge/rank"), help="where rankings.json and pictures go")
    ap.add_argument("--port", type=int, default=8778)
    args = ap.parse_args()
    runs = args.runs or sorted(Path("data/eval").glob("groups_*/samples.jsonl"))
    if not runs:
        raise SystemExit("no samples files found; give --runs")
    Handler.store = Store(runs, args.grades, args.out)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"{len(Handler.store.groups)} groups from {len(runs)} files; rankings in {args.out / 'rankings.json'}\n"
          f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
