#!/usr/bin/env python3
"""
Pick photos for the photobook from a cull.py output folder.

    venv\\Scripts\\python.exe pick.py "D:\\Photobook 2026"

Opens a page in your browser (served only on this computer, nothing goes online).
Every photo from the cull run is listed by category with a checkbox. Each tick is
saved at once to picks.json in the output folder, so you can stop and come back.

"Copy picks" copies the ticked photos into <out>\\Selected for Photobook and writes
the list to <out>\\picks.txt. The source photos are only read, never changed.
Stop the page with Ctrl+C in the terminal.
"""
import argparse
import csv
import io
import json
import os
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

SELECTED = "Selected for Photobook"
TASTE = "taste.npy"  # what your picks look like (also saved per year in TASTES)
TASTES = Path(__file__).resolve().parent / "tastes"  # <year>.npz; the newest earlier year is the prior


def load_taste(path):
    """A taste vector from taste.npy, or from tastes/<year>.npz (w = vector, n = picks behind it)."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return z["w"].astype(np.float32).ravel(), int(z["n"])
    return np.load(path).astype(np.float32).ravel(), 0
OWN_MIN = 20  # with a prior, switch to this year's own picks once there are this many
# (tested on 2026: last year's taste alone loses ~4 picks at 15%; ~40 own picks do better)
TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def load_rows(out):
    """results.csv rows, in run order. Row i matches cull.py's thumbnail _thumbs/{i:05d}_{stem}.jpg."""
    rows = []
    with open(out / "results.csv", newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            src = Path(r["source_path"])
            rows.append({"id": len(rows), "key": r["source_path"], "file": r["file"],
                         "folder": r["folder"], "reason": r["reason"], "date": r["date"],
                         "src": src, "thumb": out / "_thumbs" / f"{i:05d}_{src.stem}.jpg"})
    return rows


class App:
    def __init__(self, out, skip_pct=15, prior=None):
        self.out = out
        self.rows = load_rows(out)
        years = [r["date"][:4] for r in self.rows if r["date"][:4].isdigit()]
        self.year = max(set(years), key=years.count) if years else None  # the run's main year
        if prior == "auto":  # newest tastes/<year>.npy from before this run's year
            older = sorted(f for f in TASTES.glob("*.npz") if self.year and f.stem.isdigit()
                           and f.stem < self.year)
            prior = older[-1] if older else None
        self.prior, self.prior_name = None, None
        if prior:
            w, _ = load_taste(prior)
            self.prior = w / (np.linalg.norm(w) + 1e-9)
            self.prior_name = Path(prior).stem
        self.lock = threading.Lock()
        self.thumb_cache = {}
        self.picks_path = out / "picks.json"
        self.picks = set()
        if self.picks_path.exists():
            self.picks = set(json.loads(self.picks_path.read_text(encoding="utf-8"))["picked"])
        self.emb = None
        ep = out / "embeddings.npy"
        if ep.is_file():
            e = np.load(ep).astype(np.float32)
            if len(e) == len(self.rows):
                self.emb = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        if self.prior is not None and self.emb is not None and len(self.prior) != self.emb.shape[1]:
            print(f"Ignoring --prior: it has {len(self.prior)} values, this run's embeddings "
                  f"have {self.emb.shape[1]} (different AI model).")
            self.prior = None
        self.skip_pct = skip_pct
        self.rerank()

    def rerank(self, pct=None):
        """'Probably skip': learn from the days already reviewed (your picks vs. the candidates
        you passed over) and move the least likely share of each later day's candidates out
        of the Candidates tab. Reviewed days = every day up to the latest day with a pick.
        With a prior (last year's taste) it works from the first day, and switches to this
        year's picks once there are OWN_MIN of them. This year's taste is saved to taste.npy
        and tastes/<year>.npz."""
        if pct is not None:
            self.skip_pct = max(0.0, min(90.0, float(pct)))
        self.skip = set()
        info = {"on": False, "pct": self.skip_pct, "n": 0}
        self.rank_info = info
        if self.emb is None:
            info["msg"] = "Ranking off: no embeddings.npy (re-run cull.py to create it)."
            return info
        cand = [r for r in self.rows if r["folder"].startswith("Candidates")]
        days = [r["date"][:10] for r in self.rows if r["key"] in self.picks and r["date"] != "no date"]
        last = max(days) if days else ""
        train = [r for r in cand if r["date"][:10] <= last]
        train += [r for r in self.rows if r["key"] in self.picks and not r["folder"].startswith("Candidates")]
        y = np.array([r["key"] in self.picks for r in train], dtype=bool)
        own = None
        if y.sum() >= 5 and (~y).sum() >= 5:
            X = self.emb[[r["id"] for r in train]]
            own = X[y].mean(axis=0) - X[~y].mean(axis=0)  # direction from "skipped" toward "picked"
            np.save(self.out / TASTE, own.astype(np.float32))
            keep = TASTES / f"{self.year}.npz"  # a copy with the code, found next year without a path
            # second-round unticking shouldn't replace the taste learned from the fuller pick set
            if self.year and (not keep.exists() or load_taste(keep)[1] <= y.sum()):
                TASTES.mkdir(exist_ok=True)
                np.savez(keep, w=own.astype(np.float32), n=int(y.sum()))
        if own is not None and (self.prior is None or y.sum() >= OWN_MIN):
            w, src = own, f"learned from {int(y.sum())} picks"
        elif self.prior is not None:
            w, src = self.prior, f"using the {self.prior_name} taste until you have {OWN_MIN} picks"
        else:
            info["msg"] = ("Ranking starts after at least 5 picks (and 5 skipped candidates)." if days
                           else "Ranking starts once you've picked photos on a few days.")
            return info
        by_day = {}
        for r in cand:
            d = r["date"][:10]
            if r["date"] != "no date" and d > last and r["key"] not in self.picks:
                by_day.setdefault(d, []).append(r)
        for rs in by_day.values():
            n = int(len(rs) * self.skip_pct / 100)  # small days (under ~7 photos at 15%) keep all
            rs.sort(key=lambda r: float(self.emb[r["id"]] @ w))
            self.skip.update(r["id"] for r in rs[:n])
        after = f"of each day after {last}" if last else "of each day"
        info.update(on=True, n=len(self.skip), last=last, picks=int(y.sum()),
                    msg=f"{len(self.skip)} photos moved to 'probably skip' (lowest {self.skip_pct:g}% "
                        f"{after}, {src}).")
        return info

    def set_pick(self, key, on):
        with self.lock:
            (self.picks.add if on else self.picks.discard)(key)
            tmp = self.picks_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"picked": sorted(self.picks)}, indent=1), encoding="utf-8")
            os.replace(tmp, self.picks_path)  # atomic: a crash never leaves a half-written file

    def thumb(self, r):
        if r["thumb"].is_file():
            return r["thumb"].read_bytes()
        if r["id"] not in self.thumb_cache:  # no thumbnail from the cull run: make one
            with Image.open(r["src"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((360, 360))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            self.thumb_cache[r["id"]] = buf.getvalue()
        return self.thumb_cache[r["id"]]

    def photo(self, r):
        ext = r["src"].suffix.lower()
        if ext in TYPES:
            return r["src"].read_bytes(), TYPES[ext]
        with Image.open(r["src"]) as im:  # HEIC etc.: browsers can't show it, send a JPEG
            im = ImageOps.exif_transpose(im).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return buf.getvalue(), "image/jpeg"

    def copy_picks(self):
        with self.lock:
            picks = set(self.picks)
        known = {r["key"] for r in self.rows}
        srcs = [r["src"] for r in self.rows if r["key"] in picks]
        missing = sorted(k for k in picks - known)  # picked in an earlier run, not in this one
        srcs += [Path(k) for k in missing if Path(k).is_file()]
        dest = self.out / SELECTED
        dest.mkdir(exist_ok=True)
        names, copied, already = set(), 0, 0
        for s in srcs:
            name, k = s.name, 1
            while name.lower() in names:
                name = f"{s.stem}_{k}{s.suffix}"
                k += 1
            names.add(name.lower())
            d = dest / name
            if d.exists() and d.stat().st_size == s.stat().st_size:
                already += 1
                continue
            shutil.copy2(s, d)  # read-only on the source
            copied += 1
        (self.out / "picks.txt").write_text("".join(f"{s}\n" for s in srcs), encoding="utf-8")
        stale = sorted(p.name for p in dest.iterdir() if p.is_file() and p.name.lower() not in names)
        return {"total": len(srcs), "copied": copied, "already": already, "stale": stale,
                "dest": str(dest), "list": str(self.out / "picks.txt")}

    def page(self):
        data = {
            "rows": [dict({k: r[k] for k in ("id", "key", "file", "folder", "reason", "date")},
                          skip=r["id"] in self.skip) for r in self.rows],
            "rank": self.rank_info,
            "picked": sorted(self.picks),
            "dest": str(self.out / SELECTED),
        }
        js = json.dumps(data).replace("</", "<\\/")
        return PAGE.replace("/*DATA*/null", js)


class Handler(BaseHTTPRequestHandler):
    app = None

    def log_message(self, *a):
        pass

    def send(self, body, ctype, code=200):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith(("text", "app")) else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def row(self, part):
        try:
            return self.app.rows[int(part)]
        except (ValueError, IndexError):
            return None

    def do_GET(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        try:
            if parts == [""]:
                return self.send(self.app.page(), "text/html; charset=utf-8")
            if len(parts) == 2 and parts[0] in ("thumb", "photo") and (r := self.row(parts[1])):
                if parts[0] == "thumb":
                    return self.send(self.app.thumb(r), "image/jpeg")
                return self.send(*self.app.photo(r))
        except Exception as e:
            return self.send(f"error: {e}", "text/plain", 500)
        self.send("not found", "text/plain", 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/pick":
                if body.get("key") not in {r["key"] for r in self.app.rows}:
                    return self.send('{"ok":false}', "application/json", 400)
                self.app.set_pick(body["key"], bool(body.get("on")))
                return self.send('{"ok":true}', "application/json")
            if path == "/rerank":
                with self.app.lock:
                    info = self.app.rerank(body.get("pct"))
                return self.send(json.dumps(info), "application/json")
            if path == "/copy":
                return self.send(json.dumps(self.app.copy_picks()), "application/json")
        except Exception as e:
            return self.send(json.dumps({"error": str(e)}), "application/json", 500)
        self.send("not found", "text/plain", 404)


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Photobook picks</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f4f4;color:#222}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #ccc;padding:8px 16px;
  display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
header b{font-size:18px} #count{font-weight:bold;color:#070}
.tab{font-size:15px;padding:6px 14px;border:1px solid #aaa;background:#eee;border-radius:6px;cursor:pointer}
.tab.sel{background:#05a;color:#fff;border-color:#05a}
button{font-size:14px;padding:6px 12px;cursor:pointer}
.row{flex-basis:100%;display:flex;flex-wrap:wrap;gap:4px 14px;font-size:13px;align-items:center}
.row:empty{display:none}
#msg{white-space:pre-line}
#months a{color:#05a;text-decoration:none}
#groups label{background:#f0f0f0;border:1px solid #ccc;border-radius:12px;padding:2px 9px;cursor:pointer}
main{padding:0 16px 60px}
h3{margin:22px 0 8px;padding-bottom:4px;border-bottom:2px solid #999;font-size:17px;scroll-margin-top:150px}
h3 .n{font-weight:normal;color:#666;font-size:13px}
.grid{display:flex;flex-wrap:wrap;gap:8px}
.card{width:220px;background:#fff;border:3px solid #ddd;border-radius:8px;overflow:hidden}
.card.on{border-color:#1a9c3a;background:#eefbea}
.card img{width:220px;height:165px;object-fit:cover;display:block;cursor:zoom-in;background:#ddd}
.card label{display:flex;gap:6px;align-items:flex-start;padding:5px 6px;font-size:12px;cursor:pointer}
.card input{width:18px;height:18px;flex:none;margin:0}
.m{color:#777}
.tag{display:inline-block;padding:0 6px;border-radius:8px;font-size:11px;background:#ddd}
.t-People{background:#ffe2c6}.t-Places{background:#cfe8ff}.t-Other{background:#e6e0f5}
body.rest .card{width:150px;border-width:2px}
body.rest .card img{width:150px;height:112px}
body.rest .card label{font-size:11px;padding:3px 4px}
body.rest .card input{width:15px;height:15px}
body.only .card:not(.on){display:none}
#lb{position:fixed;inset:0;z-index:10;background:rgba(0,0,0,.92);display:flex;flex-direction:column}
#lb[hidden]{display:none}
#lb img{flex:1;min-height:0;object-fit:contain;width:100%}
#lbbar{color:#fff;padding:10px 16px;display:flex;gap:20px;align-items:center;font-size:15px}
#lbbar label{font-size:18px;cursor:pointer} #lbbar input{width:22px;height:22px;vertical-align:middle}
#lbbar .hint{color:#aaa;margin-left:auto;font-size:13px}
</style></head><body>
<header>
  <b>Photobook picks</b>
  <span class="tab" data-tab="cand"></span><span class="tab" data-tab="rest"></span>
  <span id="count"></span>
  <label><input type="checkbox" id="only"> show only picked</label>
  <button id="copy">Copy picks to final folder</button>
  <div class="row" id="rank"><span id="rankmsg"></span>
    <label>hide lowest <input type="number" id="pct" min="0" max="90" step="5" style="width:48px">%</label>
    <button id="rerank">Re-rank from my picks</button></div>
  <div class="row" id="groups"></div>
  <div class="row" id="months"></div>
  <div class="row" id="msg"></div>
</header>
<main id="main"></main>
<div id="lb" hidden>
  <img id="lbimg" alt="">
  <div id="lbbar"><label><input type="checkbox" id="lbchk"> Pick for photobook</label>
    <span id="lbcap"></span>
    <span class="hint">&larr; &rarr; previous / next &middot; Space = pick &middot; Esc = close</span></div>
</div>
<script>
const D = /*DATA*/null;
const picked = new Set(D.picked);
const CATS = {'Candidates/1_people': 'People', 'Candidates/2_places': 'Places', 'Candidates/3_other': 'Other'};
const SKIP = 'Learned/probably_skip';
const GROUPS = {  // "not selected" groups, likeliest misses first
  [SKIP]: 'probably skip',
  'Excluded/no_date': 'no date', 'Excluded/duplicates': 'burst / duplicate',
  'Excluded/blurry_dark': 'blurry / dark', 'Excluded/screenshots': 'screenshot',
  'Excluded/receipts_tickets': 'receipt / ticket', 'Excluded/products': 'product',
  'Excluded/documents_screens': 'document / screen'};
const LIKELY = [SKIP, 'Excluded/no_date', 'Excluded/duplicates', 'Excluded/blurry_dark'];
const NODATE = 'no date';

D.rows.forEach(r => {
  r.cand = r.folder.startsWith('Candidates') && !r.skip;
  r.group = r.skip ? SKIP : r.folder;  // 'probably skip' photos move to the Not selected tab
  r.label = CATS[r.folder] || GROUPS[r.folder] || r.folder;
  r.day = r.date === NODATE ? NODATE : r.date.slice(0, 10);
  r.time = r.date === NODATE ? '' : r.date.slice(11, 16);
  const m = r.reason.match(/^similar to (\S+?)(\.\w+)? /);
  r.short = r.skip ? 'probably skip · ' + r.label : m ? 'burst of ' + m[1] : r.label;
});
const ROWS = [...D.rows].sort((a, b) =>
  (a.day === NODATE) - (b.day === NODATE) || (a.date < b.date ? -1 : a.date > b.date ? 1 : 0) ||
  (a.file < b.file ? -1 : 1));
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const $ = id => document.getElementById(id);
const dayName = d => d === NODATE ? 'No date taken' :
  new Date(+d.slice(0, 4), +d.slice(5, 7) - 1, +d.slice(8, 10))
    .toLocaleDateString('en-US', {weekday: 'short', month: 'short', day: 'numeric', year: 'numeric'});
const monthName = d => new Date(+d.slice(0, 4), +d.slice(5, 7) - 1, 1)
  .toLocaleDateString('en-US', {month: 'short', year: 'numeric'});

let tab = sessionStorage.getItem('tab') || 'cand';
const hidden = new Set();      // "not selected" groups switched off
const scrollPos = {cand: 0, rest: 0};

function shown() {
  return ROWS.filter(r => r.cand === (tab === 'cand') && !(tab === 'rest' && hidden.has(r.group)) &&
                          (!$('only').checked || picked.has(r.key)));
}

function card(r) {
  const on = picked.has(r.key);
  const cap = tab === 'cand'
    ? `<span><b>${esc(r.time)}</b> <span class="tag t-${esc(r.label)}">${esc(r.label)}</span><br>` +
      `<span class="m">${esc(r.file)}</span></span>`
    : `<span>${esc(r.time)} <span class="m">${esc(r.short)}</span></span>`;
  return `<div class="card${on ? ' on' : ''}" id="c${r.id}" title="${esc(r.file + ' - ' + r.reason)}">` +
    `<img loading="lazy" src="/thumb/${r.id}" data-id="${r.id}" alt="">` +
    `<label><input type="checkbox" data-id="${r.id}"${on ? ' checked' : ''}>${cap}</label></div>`;
}

function render() {
  document.body.classList.toggle('rest', tab === 'rest');
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('sel', t.dataset.tab === tab));
  const rows = shown(), days = [], byDay = {};
  rows.forEach(r => { if (!byDay[r.day]) { byDay[r.day] = []; days.push(r.day); } byDay[r.day].push(r); });
  $('main').innerHTML = days.length ? days.map(d =>
    `<h3 id="d-${esc(d)}">${esc(dayName(d))} <span class="n" data-day="${esc(d)}"></span></h3>` +
    `<div class="grid">${byDay[d].map(card).join('')}</div>`).join('')
    : '<p>Nothing to show.</p>';
  const months = [];
  days.forEach(d => { if (d !== NODATE && !months.some(m => m[0] === d.slice(0, 7))) months.push([d.slice(0, 7), d]); });
  if (days.includes(NODATE)) months.push([NODATE, NODATE]);
  $('months').innerHTML = months.length > 1 ? 'Jump to: ' + months.map(([m, d]) =>
    `<a href="#d-${esc(d)}">${m === NODATE ? 'No date' : esc(monthName(d))}</a>`).join('') : '';
  if (tab === 'rest') {
    const n = f => ROWS.filter(r => r.group === f).length;
    $('groups').innerHTML = 'Show: ' + Object.keys(GROUPS).filter(n).map(f =>
      `<label><input type="checkbox" data-g="${esc(f)}"${hidden.has(f) ? '' : ' checked'}> ${esc(GROUPS[f])} (${n(f)})</label>`
    ).join('') + ' <button id="likely">Likely misses only</button> <button id="all">All</button>';
  } else $('groups').innerHTML = '';
  counts();
}

function counts() {
  const tally = cand => { const rs = ROWS.filter(r => r.cand === cand);
    return `(${rs.filter(r => picked.has(r.key)).length} picked of ${rs.length})`; };
  document.querySelector('[data-tab=cand]').textContent = 'Candidates ' + tally(true);
  document.querySelector('[data-tab=rest]').textContent = 'Not selected ' + tally(false);
  $('count').textContent = `${picked.size} picked in all`;
  document.querySelectorAll('h3 .n').forEach(s => {
    const rs = shown().filter(r => r.day === s.dataset.day);
    const p = rs.filter(r => picked.has(r.key)).length;
    s.textContent = `· ${rs.length} photo${rs.length === 1 ? '' : 's'}${p ? ` · ${p} picked` : ''}`;
  });
}

function setPick(id, on) {
  const key = D.rows[id].key;
  on ? picked.add(key) : picked.delete(key);
  const c = $('c' + id);
  if (c) { c.classList.toggle('on', on); c.querySelector('input').checked = on; }
  if (lbId === id) $('lbchk').checked = on;
  counts();
  fetch('/pick', {method: 'POST', body: JSON.stringify({key, on})})
    .then(r => { if (!r.ok) throw 0; })
    .catch(() => alert('That pick was NOT saved. Is pick.py still running in the terminal?'));
}

document.addEventListener('change', e => {
  const t = e.target;
  if (t.id === 'only') { document.body.classList.toggle('only', t.checked); render(); }
  else if (t.id === 'lbchk') setPick(lbId, t.checked);
  else if (t.dataset.g) { t.checked ? hidden.delete(t.dataset.g) : hidden.add(t.dataset.g); render(); }
  else if (t.dataset.id) setPick(+t.dataset.id, t.checked);
});

document.addEventListener('click', e => {
  const t = e.target;
  if (t.classList.contains('tab') && t.dataset.tab !== tab) {
    scrollPos[tab] = scrollY; tab = t.dataset.tab; render(); scrollTo(0, scrollPos[tab]);
  } else if (t.id === 'likely') {
    Object.keys(GROUPS).forEach(f => LIKELY.includes(f) ? hidden.delete(f) : hidden.add(f)); render();
  } else if (t.id === 'all') { hidden.clear(); render(); }
  else if (t.tagName === 'IMG' && t.dataset.id) openLb(+t.dataset.id);
  else if (t.id === 'lbimg') closeLb();
});

// ---- full-size viewer: moves through what is on screen, in date order
let lbId = null;
const lbList = () => [...document.querySelectorAll('#main .card')]
  .filter(c => c.offsetParent !== null || +c.id.slice(1) === lbId).map(c => +c.id.slice(1));
function openLb(id) {
  lbId = id;
  const r = D.rows[id], list = lbList();
  $('lbimg').src = '/photo/' + id;
  $('lbchk').checked = picked.has(r.key);
  $('lbcap').textContent = `${dayName(r.day)} ${r.time} · ${r.file} · ${r.label} · ${r.reason}` +
    ` (${list.indexOf(id) + 1} of ${list.length})`;
  $('lb').hidden = false;
}
function closeLb() {
  $('lb').hidden = true; $('lbimg').src = '';
  const c = lbId !== null && $('c' + lbId);
  if (c) c.scrollIntoView({block: 'center'});
  lbId = null;
}
document.addEventListener('keydown', e => {
  if (lbId === null) return;
  const list = lbList(), i = list.indexOf(lbId);
  if (e.key === 'Escape') closeLb();
  else if (e.key === 'ArrowRight' && i < list.length - 1) openLb(list[i + 1]);
  else if (e.key === 'ArrowLeft' && i > 0) openLb(list[i - 1]);
  else if (e.key === ' ') { e.preventDefault(); setPick(lbId, !picked.has(D.rows[lbId].key)); }
});

// ---- 'probably skip' ranking
$('rankmsg').textContent = D.rank.msg;
$('pct').value = D.rank.pct;
$('rerank').onclick = async () => {
  $('rankmsg').textContent = 'Re-ranking...';
  try {
    const r = await fetch('/rerank', {method: 'POST', body: JSON.stringify({pct: +$('pct').value})});
    if (!r.ok) throw 0;
    sessionStorage.setItem('tab', tab);
    location.reload();
  } catch (err) { $('rankmsg').textContent = 'Re-rank failed. Is pick.py still running?'; }
};

// ---- copy to final folder
$('copy').onclick = async () => {
  if (!picked.size) return alert('Nothing picked yet.');
  if (!confirm(`Copy ${picked.size} picked photos to:\n${D.dest}?`)) return;
  $('msg').textContent = 'Copying...';
  try {
    const r = await (await fetch('/copy', {method: 'POST', body: '{}'})).json();
    if (r.error) throw r.error;
    let m = `Done: ${r.total} photos in ${r.dest} (${r.copied} newly copied, ${r.already} already there).\nList saved to ${r.list}`;
    if (r.stale.length) m += `\nNote: ${r.stale.length} file(s) in that folder are no longer picked and were left in place: ${r.stale.join(', ')}`;
    $('msg').textContent = m;
  } catch (err) { $('msg').textContent = 'Copy failed: ' + err; }
};

render();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Pick photobook photos from a cull.py output folder.")
    ap.add_argument("out", help="the --out folder of a cull.py run (has results.csv)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--skip-pct", type=float, default=15,
                    help="share of each unreviewed day's candidates to move to 'probably skip'")
    ap.add_argument("--prior", default="auto",
                    help="a taste file to rank with from the first day; default: the newest "
                         "earlier year in tastes/")
    ap.add_argument("--no-prior", action="store_true", help="wait for this year's picks instead")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if not (out / "results.csv").is_file():
        sys.exit(f"No results.csv in {out}. Run cull.py with --out pointing there first.")
    if args.no_prior:
        args.prior = None
    if args.prior not in (None, "auto") and not Path(args.prior).is_file():
        sys.exit(f"--prior file not found: {args.prior}")
    Handler.app = App(out, args.skip_pct, args.prior)

    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)  # this computer only
            break
        except OSError:
            continue
    else:
        sys.exit("No free port found.")
    url = f"http://127.0.0.1:{port}/"
    print(f"{len(Handler.app.rows)} photos, {len(Handler.app.picks)} already picked.")
    print(Handler.app.rank_info["msg"])
    print(f"Picker open at {url}  (keep this window open; Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your picks are saved in", out / "picks.json")


if __name__ == "__main__":
    main()
