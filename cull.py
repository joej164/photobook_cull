#!/usr/bin/env python3
"""
Pre-sort iPhone photos for a family photobook.

Reads photos from a source folder, scores them with the CLIP image model
(open_clip ViT-B-32, CPU), and sorts them into these groups (recorded in
results.csv and report.html; with --copy the photos are also copied into
these folders):

    <out>/Candidates/1_people      photos of people (the main focus)
    <out>/Candidates/2_places      scenery / landscapes / landmarks
    <out>/Candidates/3_other       pets, food, decorations, other keepers
    <out>/Excluded/screenshots     screenshots, saved images
    <out>/Excluded/receipts_tickets
    <out>/Excluded/products        grocery/store product shots, object close-ups
    <out>/Excluded/documents_screens
    <out>/Excluded/blurry_dark
    <out>/Excluded/duplicates      extra burst frames / near-duplicates

plus <out>/report.html (thumbnails, for review), <out>/results.csv and
<out>/embeddings.npy (each photo's CLIP embedding, in results.csv order).
Without --copy, nothing but thumbnails is written: the report and pick.py open the
original photos directly, and pick.py copies only the photos you pick.

The source folder is only ever read. Nothing in it is moved, renamed,
modified or deleted.

Example:
    venv\\Scripts\\python.exe cull.py "D:\\photos" --year 2026 --sample 100 --out "D:\\Photobook 2026"
"""
import argparse
import csv
import datetime as dt
import html
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except ImportError:
    HEIF_OK = False

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v"}

# Each class: (destination folder, prompts). Prompt embeddings are averaged per class.
CLASSES = {
    "people": ("Candidates/1_people", [
        "a photo of a person", "a photo of people", "a family photo", "a selfie",
        "a portrait photo of a person", "a photo of kids playing", "a group photo of friends",
    ]),
    "scenery": ("Candidates/2_places", [
        "a scenic landscape photo", "a photo of mountains", "a photo of a beach and the ocean",
        "a sunset over the water", "a photo of a city skyline", "a photo of a famous landmark",
        "a photo of a forest", "an underwater photo of a coral reef", "an aerial drone photo",
        "a city view through a hotel window", "a view of a city from a high window",
        "a view of the scenery out of a window",
    ]),
    "pets": ("Candidates/3_other", [
        "a photo of a dog", "a photo of a cat", "a photo of a pet",
    ]),
    "food": ("Candidates/3_other", [
        "a photo of a meal at a restaurant", "a photo of a home-cooked dinner", "a birthday cake",
    ]),
    "holiday": ("Candidates/3_other", [
        "a photo of a decorated Christmas tree", "a photo of holiday decorations",
        "a photo of a house with Christmas lights",
    ]),
    "things": ("Candidates/3_other", [
        "a photo of a house", "a photo of a car", "a photo of a wild animal", "a photo of flowers",
    ]),
    "screenshot": ("Excluded/screenshots", [
        "a screenshot of a phone app", "a screenshot of a text message conversation",
        "a screenshot of a web page", "a screenshot of a map",
    ]),
    "receipt_ticket": ("Excluded/receipts_tickets", [
        "a store receipt", "a lottery ticket", "a scratch-off lottery ticket", "a paper ticket stub",
    ]),
    "product": ("Excluded/products", [
        "a product on a grocery store shelf", "a product package held in a hand",
        "a price tag in a store", "a barcode on a package", "a photo of an item for sale",
    ]),
    "document": ("Excluded/documents_screens", [
        "a photo of a paper document", "a photo of a printed page of text",
        "a photo of a form or letter", "a photo of a whiteboard", "a photo of a label with small text",
    ]),
    "screen": ("Excluded/documents_screens", [
        "a photo of a computer monitor", "a photo of a TV screen", "a photo of a phone screen",
        "a photo of a laptop screen",
    ]),
}
CLASS_NAMES = list(CLASSES)
JUNK_CLASSES = [c for c in CLASS_NAMES if CLASSES[c][0].startswith("Excluded")]
KEEP_CLASSES = [c for c in CLASS_NAMES if c not in JUNK_CLASSES]

FOLDER_ORDER = [
    "Candidates/1_people", "Candidates/2_places", "Candidates/3_other",
    "Excluded/screenshots", "Excluded/receipts_tickets", "Excluded/products",
    "Excluded/documents_screens", "Excluded/blurry_dark", "Excluded/duplicates",
    "Excluded/no_date",
]
OUTPUT_NAMES = ["Candidates", "Excluded", "_thumbs", "report.html", "results.csv", "embeddings.npy"]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- scanning

def read_meta(path):
    """Cheap header read: date taken, camera make, size. Does not decode pixels."""
    m = {"path": path, "name": path.name, "ext": path.suffix.lower(),
         "make": "", "model": "", "dt": None, "date_source": "none", "error": ""}
    try:
        with Image.open(path) as im:
            m["w"], m["h"] = im.size
            exif = im.getexif()
            m["make"] = str(exif.get(271, "") or "").strip("\x00 ")
            m["model"] = str(exif.get(272, "") or "").strip("\x00 ")
            sub = exif.get_ifd(0x8769)
            raw = sub.get(36867) or exif.get(306)  # DateTimeOriginal, else DateTime
            if raw:
                d = dt.datetime.strptime(str(raw).strip("\x00 ")[:19], "%Y:%m:%d %H:%M:%S")
                ss = str(sub.get(37521, "") or "").strip("\x00 ")  # SubSecTimeOriginal
                if ss.isdigit():
                    d += dt.timedelta(seconds=float("0." + ss))
                m["dt"], m["date_source"] = d, "exif"
    except Exception as e:  # unreadable file: still listed, flagged later
        m["error"] = f"{type(e).__name__}: {e}"
    # No date taken in the metadata: leave dt as None. The file's OS date is the
    # copy/backup date, so it is never used.
    return m


def sort_key(it):
    """Time order; photos with no date taken go last."""
    return (it["dt"] is None, it["dt"] or dt.datetime.min, it["name"])


def fmt_dt(d, fmt="%Y-%m-%d %H:%M:%S"):
    return d.strftime(fmt) if d else "no date"


def scan(source, out):
    photos, videos, other = [], [], 0
    for root, dirs, files in os.walk(source):
        rootp = Path(root)
        dirs[:] = [d for d in dirs if (rootp / d).resolve() != out]
        for f in files:
            ext = Path(f).suffix.lower()
            if ext in PHOTO_EXTS:
                photos.append(rootp / f)
            elif ext in VIDEO_EXTS:
                videos.append(rootp / f)
            else:
                other += 1
    return sorted(photos), videos, other


def pick_sample(items, n, seed, run_len=10):
    """Pick runs of consecutive (time-sorted) photos so burst detection is exercised."""
    if n >= len(items):
        return items
    rng = random.Random(seed)
    chosen = set()
    while len(chosen) < n:
        start = rng.randrange(0, len(items))
        for i in range(start, min(start + run_len, len(items))):
            if len(chosen) < n:
                chosen.add(i)
    return [items[i] for i in sorted(chosen)]


# ---------------------------------------------------------------- analysis

def load_small(path, long_edge=1000):
    """Decode at reduced size (JPEG DCT scaling makes this much faster), upright, RGB."""
    with Image.open(path) as im:
        if im.format == "JPEG":
            s = long_edge / max(im.size)
            if s < 1:
                im.draft("RGB", (int(im.size[0] * s), int(im.size[1] * s)))
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
    im.thumbnail((long_edge, long_edge), Image.Resampling.BILINEAR)
    return im


def quality(im):
    """Brightness stats and a sharpness score robust to background blur (bokeh)."""
    g = np.asarray(im.convert("L"), dtype=np.float32)
    brightness = float(g.mean())
    p95 = float(np.percentile(g, 95))
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    h, w = lap.shape
    n = 6
    tiles = [lap[i * h // n:(i + 1) * h // n, j * w // n:(j + 1) * w // n].var()
             for i in range(n) for j in range(n)]
    sharpness = float(np.mean(sorted(tiles)[-3:]))  # sharpest region, not whole frame
    return brightness, p95, sharpness


def load_model(name, pretrained, threads):
    import torch
    import open_clip

    torch.set_num_threads(threads)
    log(f"Loading CLIP {name} ({pretrained}) - first run downloads ~600 MB...")
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    model.eval()
    tokenizer = open_clip.get_tokenizer(name)
    with torch.no_grad():
        feats = []
        for c in CLASS_NAMES:
            t = model.encode_text(tokenizer(CLASSES[c][1]))
            t = t / t.norm(dim=-1, keepdim=True)
            t = t.mean(dim=0)
            feats.append(t / t.norm())
        text = torch.stack(feats)
        scale = float(model.logit_scale.exp())
    return model, preprocess, text, scale


def analyze(items, args, thumbs_dir):
    import torch

    model, preprocess, text, scale = load_model(args.model, args.pretrained, args.threads)
    t0 = time.time()
    batch, batch_items = [], []

    def flush():
        if not batch:
            return
        with torch.no_grad():
            f = model.encode_image(torch.stack(batch))
            f = f / f.norm(dim=-1, keepdim=True)
            probs = (scale * f @ text.T).softmax(dim=-1)
        for it, emb, p in zip(batch_items, f.numpy(), probs.numpy()):
            it["emb"] = emb
            it["probs"] = dict(zip(CLASS_NAMES, (float(x) for x in p)))
        batch.clear()
        batch_items.clear()

    for i, it in enumerate(items, 1):
        try:
            im = load_small(it["path"])
            it["brightness"], it["p95"], it["sharpness"] = quality(im)
            th = im.copy()
            th.thumbnail((360, 360))
            it["thumb"] = f"{i:05d}_{it['path'].stem}.jpg"
            th.save(thumbs_dir / it["thumb"], quality=80)
            batch.append(preprocess(im))
            batch_items.append(it)
        except Exception as e:
            it["error"] = it["error"] or f"{type(e).__name__}: {e}"
        if len(batch) >= args.batch_size:
            flush()
        if i % 25 == 0 or i == len(items):
            el = time.time() - t0
            eta = el / i * (len(items) - i)
            log(f"  analyzed {i}/{len(items)}  ({el / i:.2f}s/photo, ~{eta / 60:.1f} min left)")
    flush()


# ---------------------------------------------------------------- decisions

def classify(it, args):
    if "probs" not in it:
        return "Excluded/blurry_dark", f"could not read image ({it['error']})"
    p = it["probs"]
    top_junk = max(JUNK_CLASSES, key=p.get)
    junk_p = sum(p[c] for c in JUNK_CLASSES)
    if it["ext"] == ".png" and not it["make"]:
        return "Excluded/screenshots", "PNG with no camera info"
    if it["brightness"] < args.dark and it["p95"] < 3 * args.dark:
        return "Excluded/blurry_dark", f"too dark (brightness {it['brightness']:.0f})"
    if it["sharpness"] < args.blur:
        return "Excluded/blurry_dark", f"blurry (sharpness {it['sharpness']:.0f} < {args.blur:g})"
    if p["people"] >= args.people_keep:
        if it["dt"] is None:
            return "Excluded/no_date", f"no date taken (would be people {p['people']:.0%})"
        return CLASSES["people"][0], f"people {p['people']:.0%}"
    if junk_p >= args.junk_min:
        return CLASSES[top_junk][0], f"{top_junk} (junk {junk_p:.0%})"
    best = max(KEEP_CLASSES, key=p.get)
    if best == "things" and p["things"] >= args.things_max:  # close-up of an object, never picked in 2026
        return "Excluded/products", f"object photo (things {p['things']:.0%})"
    if it["dt"] is None:  # possible keeper, but its date can't be confirmed
        return "Excluded/no_date", f"no date taken (would be {best} {p[best]:.0%})"
    return CLASSES[best][0], f"{best} {p[best]:.0%}"


def dedupe(items, args):
    """Group bursts / near-duplicates among candidates; keep the sharpest of each group."""
    cands = sorted((it for it in items if it["dest"].startswith("Candidates") and "emb" in it),
                   key=lambda it: (it["dt"], it["name"]))
    groups, cur = [], []
    for it in cands:
        if cur:
            prev = cur[-1]
            gap = (it["dt"] - prev["dt"]).total_seconds()
            sim = float(np.dot(it["emb"], prev["emb"]))
            if (gap <= args.burst_seconds and sim >= args.burst_sim) or \
               (gap <= args.similar_window and sim >= args.dup_sim):
                cur.append(it)
                continue
            groups.append(cur)
        cur = [it]
    if cur:
        groups.append(cur)
    n = 0
    for g in groups:
        if len(g) < 2:
            continue
        keep = max(g, key=lambda it: it["sharpness"])
        for it in g:
            if it is not keep:
                it["dest"] = "Excluded/duplicates"
                it["reason"] = f"similar to {keep['name']} (kept the sharper one)"
                it["dup_of"] = keep
                n += 1
    return n


# ---------------------------------------------------------------- output

def copy_out(items, out):
    for it in items:
        d = out / it["dest"]
        d.mkdir(parents=True, exist_ok=True)
        dst = d / it["name"]
        k = 1
        while dst.exists():
            dst = d / f"{it['path'].stem}_{k}{it['path'].suffix}"
            k += 1
        shutil.copy2(it["path"], dst)  # read-only on the source
        it["copied_to"] = dst


def write_csv(items, out):
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "folder", "reason", "date", "date_source", "make", "brightness",
                    "sharpness"] + CLASS_NAMES + ["source_path", "error"])
        for it in items:
            p = it.get("probs", {})
            w.writerow([it["name"], it["dest"], it["reason"], fmt_dt(it["dt"]),
                        it["date_source"], it["make"], f"{it.get('brightness', 0):.1f}",
                        f"{it.get('sharpness', 0):.1f}"] + [f"{p.get(c, 0):.3f}" for c in CLASS_NAMES]
                       + [str(it["path"]), it["error"]])


def write_embeddings(items, out):
    """CLIP image embeddings, one row per results.csv row (zeros if unreadable).
    Lets pick.py rank photos by likeness to your picks without re-running the model."""
    dim = next((len(it["emb"]) for it in items if "emb" in it), 512)
    arr = np.stack([it["emb"] if "emb" in it else np.zeros(dim, np.float32) for it in items])
    np.save(out / "embeddings.npy", arr.astype(np.float16))


def write_report(items, out, info):
    by = {f: [] for f in FOLDER_ORDER}
    for it in items:
        by.setdefault(it["dest"], []).append(it)
    e = html.escape
    rows = "".join(f"<tr><td><a href='#{e(f)}'>{e(f)}</a></td><td>{len(v)}</td></tr>"
                   for f, v in by.items())
    def card(it, label=""):
        rel = (it["copied_to"].relative_to(out).as_posix() if it.get("copied_to")
               else it["path"].as_uri())  # no --copy: open the original (read-only)
        img = (f"<img loading='lazy' src='_thumbs/{e(it['thumb'])}'>" if it.get("thumb")
               else "<div class='noimg'>no preview</div>")
        tag = f"<span class='tag'>{e(label)}</span><br>" if label else ""
        return (f"<div class='card'><a href='{e(rel)}' target='_blank'>{img}</a>"
                f"<div class='cap'>{tag}<b>{e(it['name'])}</b><br>{fmt_dt(it['dt'])}"
                f"<br>{e(it['reason'])}<br><span class='m'>sharp {it.get('sharpness', 0):.0f}"
                f" &middot; bright {it.get('brightness', 0):.0f}</span></div></div>")

    sections = []
    for f, v in by.items():
        if not v:
            continue
        v.sort(key=sort_key)
        if f == "Excluded/duplicates":
            # Each dropped frame side by side with the frame that was kept.
            pairs = [f"<div class='pair'>{card(it['dup_of'], 'KEPT')}{card(it, 'set aside')}</div>"
                     if it.get("dup_of") else card(it) for it in v]
            body = f"<div class='grid'>{''.join(pairs)}</div>"
        else:
            body = f"<div class='grid'>{''.join(card(it) for it in v)}</div>"
        sections.append(f"<h2 id='{e(f)}'>{e(f)} ({len(v)})</h2>{body}")
    info_html = "".join(f"<li>{e(k)}: {e(str(v))}</li>" for k, v in info.items())
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Photo cull report</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#fafafa;color:#222}}
table{{border-collapse:collapse}} td{{padding:2px 12px;border-bottom:1px solid #ddd}}
h2{{margin-top:36px;border-bottom:2px solid #888}}
.grid{{display:flex;flex-wrap:wrap;gap:10px}}
.card{{width:240px;background:#fff;border:1px solid #ddd;border-radius:6px;overflow:hidden}}
.card img{{width:240px;height:180px;object-fit:cover;display:block}}
.noimg{{height:180px;display:flex;align-items:center;justify-content:center;color:#999}}
.cap{{font-size:12px;padding:6px}} .m{{color:#777}}
.pair{{display:flex;gap:4px;padding:6px;background:#e8e8e8;border-radius:8px}}
.tag{{font-weight:bold;color:#05a}}
</style></head><body><h1>Photo cull report</h1><ul>{info_html}</ul>
<table><tr><th align=left>Folder</th><th>Count</th></tr>{rows}</table>
<p>Click a thumbnail to open the copied full-size photo.</p>{''.join(sections)}</body></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Pre-sort photos for a photobook (copies only).")
    ap.add_argument("source", help="folder of photos (only read, never changed)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--year", type=int, help="only photos taken in this year")
    ap.add_argument("--sample", type=int, help="only process N photos (runs of consecutive shots)")
    ap.add_argument("--seed", type=int, default=1, help="random seed for --sample")
    ap.add_argument("--first", type=int,
                    help="only process the first N photos in date order (a realistic test chunk)")
    ap.add_argument("--copy", action="store_true",
                    help="also copy every photo into the category folders (needs as much free "
                         "space as the photos; not needed for pick.py)")
    ap.add_argument("--clean", action="store_true",
                    help="remove previous results (Candidates, Excluded, report) from --out first")
    ap.add_argument("--blur", type=float, default=100, help="sharpness below this = blurry")
    ap.add_argument("--things-max", type=float, default=0.95,
                    help="'things' probability at or above this = object photo, excluded as product")
    ap.add_argument("--dark", type=float, default=22, help="mean brightness below this = too dark")
    ap.add_argument("--people-keep", type=float, default=0.30,
                    help="people probability at or above this = people candidate")
    ap.add_argument("--junk-min", type=float, default=0.50, help="total junk probability to exclude")
    ap.add_argument("--burst-seconds", type=float, default=3, help="max gap for burst frames")
    ap.add_argument("--burst-sim", type=float, default=0.85, help="similarity for burst frames")
    ap.add_argument("--similar-window", type=float, default=120,
                    help="max gap (s) for near-duplicate shots")
    ap.add_argument("--dup-sim", type=float, default=0.95, help="similarity for near-duplicates")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    args = ap.parse_args()

    source = Path(args.source).resolve()
    out = Path(args.out).resolve()
    if not source.is_dir():
        sys.exit(f"Source folder not found: {source}")
    if out == source or source in out.parents or out in source.parents:
        sys.exit("--out must be outside the source folder (and not contain it).")
    existing = [n for n in OUTPUT_NAMES if (out / n).exists()]
    if existing:
        if not args.clean:
            sys.exit(f"{out} already has results ({', '.join(existing)}). "
                     f"Use --clean to replace them, or choose another --out.")
        for n in existing:
            p = out / n
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    thumbs = out / "_thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    log(f"Scanning {source} ...")
    paths, videos, other = scan(source, out)
    log(f"  {len(paths)} photos, {len(videos)} videos (skipped), {other} other files (skipped)")
    log("Reading dates ...")
    items = []
    for i, p in enumerate(paths, 1):
        items.append(read_meta(p))
        if i % 500 == 0:
            log(f"  {i}/{len(paths)}")
    items.sort(key=sort_key)
    n_nodate = sum(it["dt"] is None for it in items)
    log(f"  {n_nodate} photos have no date taken (they go to Excluded/no_date, never a candidate)")
    if args.year:
        # Undated photos are kept in the run so they can be reviewed in Excluded/no_date.
        items = [it for it in items if it["dt"] is None or it["dt"].year == args.year]
        log(f"  {len(items) - n_nodate} photos from {args.year}, plus {n_nodate} with no date")
    if args.first:
        items = items[:args.first]
        log(f"  first {len(items)} photos by date")
    if args.sample:
        items = pick_sample(items, args.sample, args.seed)
        log(f"  sampling {len(items)} photos")
    if not items:
        sys.exit("No photos to process.")

    log("Analyzing ...")
    analyze(items, args, thumbs)
    for it in items:
        it["dest"], it["reason"] = classify(it, args)
    n_dup = dedupe(items, args)
    log(f"  {n_dup} burst/duplicate frames set aside")

    if args.copy:
        log(f"Copying to {out} ...")
        copy_out(items, out)
    write_csv(items, out)
    write_embeddings(items, out)
    info = {
        "Source": source, "Run": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
        "Year": args.year or "all",
        "Sample": (f"first {args.first} by date" if args.first else "") +
                  (f"{', ' if args.first else ''}{args.sample} sampled" if args.sample else "") or
                  "no (full run)",
        "Photos processed": len(items), "Videos skipped": len(videos),
        "Copied into folders": "yes" if args.copy else "no (links open the originals)",
        "Thresholds": f"blur<{args.blur:g}, dark<{args.dark:g}, people>={args.people_keep:g}, "
                      f"junk>={args.junk_min:g}",
        "Time": f"{(time.time() - t_start) / 60:.1f} min",
    }
    write_report(items, out, info)

    counts = {}
    for it in items:
        counts[it["dest"]] = counts.get(it["dest"], 0) + 1
    log("\nResults:")
    for f in FOLDER_ORDER:
        if f in counts:
            log(f"  {f:30s} {counts[f]}")
    log(f"\nReport: {out / 'report.html'}")


if __name__ == "__main__":
    main()
