# Photobook photo culler

Pre-sorts a year of iPhone photos for the family Christmas photobook (Shutterfly), so only
likely keepers need a careful look. Two scripts:

| Script | What it does |
|---|---|
| `cull.py` | Scores every photo with a local AI image model and sorts it into a group: people, places, other, or one of the "excluded" groups (junk, blurry, extra burst frames, no date). Writes `report.html`, `results.csv` and thumbnails; the photos themselves aren't copied unless you add `--copy`. |
| `pick.py` | Opens a page in your browser to tick the photos you want, grouped by day. Copies your picks into a final folder ready to upload to Shutterfly. |

**The source photos are never changed.** Both scripts only read them and write results and copies to a
separate output folder.

## Yearly checklist

1. Back up the iPhone to a folder on the PC as usual.
2. Test on 100 photos and look at `report.html` (see [Test run](#1-test-run-100-photos)).
3. Full run (about 40 min for ~4,300 photos). Keep the laptop plugged in and stop it from
   sleeping.
4. Open the picker, tick photos day by day, then click **Copy picks to final folder**.
5. Second round: turn on **Show only picked** and untick until you're near the ~100 the book
   needs. Copy again.
6. Upload `Selected for Photobook` to Shutterfly.
7. Afterwards, compare your picks against what the tool chose, and tighten the criteria for next
   year (see [Tuning](#tuning)). Commit `tastes\<year>.npz` so next year's picker can use it.

## Setup (once per machine)

The machine has Python 3.14 alongside an old Python 3.6, so always create the venv with
`py -3.14`, never plain `python`. Run the venv's interpreter directly
(`venv\Scripts\python.exe`); no activation or execution-policy change is needed.

```
py -3.14 -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyTorch also needs the current **Microsoft Visual C++ Redistributable (x64)**:
<https://aka.ms/vs/17/release/vc_redist.x64.exe>. Without it, `import torch` fails with
`WinError 126 ... shm.dll`.

The first run downloads the AI model (~600 MB) into `C:\Users\<you>\.cache\huggingface`.
After that, everything runs offline.

## Usage

Run these from this folder in a terminal (for example, the VS Code terminal).

### 1. Test run (100 photos)

```
venv\Scripts\python.exe cull.py "D:\Photos\iPhone backup" --year 2026 --sample 100 --out "D:\Photobook 2026 Test"
```

**Point it at the whole phone backup folder, not just `Recents`.** The backup puts Selfies,
Portrait, Panoramas and Bursts into their own album folders, and those photos are *not* also in
Recents. cull.py searches every subfolder, and screenshots are excluded automatically. In 2026,
the Recents-only run missed 143 selfies.

`--sample 100` picks runs of 10 consecutive photos, so burst detection gets tested too. Open
`report.html` in the output folder and check what went where. To rerun into the same folder,
add `--clean` (it replaces the previous results there).

### 2. Full run

```
venv\Scripts\python.exe cull.py "D:\Photos\iPhone backup" --year 2026 --out "D:\Photobook 2026"
```

It prints progress every 25 photos with a time estimate, and the group counts at the end. It
writes only thumbnails and small files (a few hundred MB). The report and the picker open the
original photos directly, and the picker copies only the photos you pick.

To also copy every photo into the group folders (handy for browsing in File Explorer), add
`--copy`. That needs as much free space as the photos themselves (about 30 GB in 2026) and adds
10–20 minutes.

### 3. Pick photos

```
venv\Scripts\python.exe pick.py "D:\Photobook 2026"
```

The page opens in your browser. It runs only on this computer, and nothing goes online. Keep the
terminal open while you use it, and press Ctrl+C there when you're done.

- **Candidates tab:** the tool's suggestions, by day, tagged People / Places / Other.
- **Not selected tab:** everything else, also by day, in smaller tiles for a fast skim. Use the
  **Show** toggles or **Likely misses only** (no date, bursts, blurry) to skip obvious junk.
- **Pick a photo:** tick its checkbox. Each tick is saved immediately to `picks.json`, so you
  can stop and come back later.
- **Full-size view:** click a photo. Use ← → to move through the photos in date order,
  Space to pick, and Esc to close.
- **Show only picked:** filters both tabs to your picks. Use it for the second round, to
  narrow the picks down to what fits in the book.
- **Probably skip (learns from your picks):** if `tastes\` has an earlier year, this starts on
  the first day using that year's taste, and switches to this year's picks once you have 20.
  Otherwise, once you've picked at least 5 photos, the picker
  learns what you pick versus what you pass over on the days you've reviewed (every day up to
  your latest pick, so work in date order). On later days, it moves the least likely 15% of
  each day's candidates to a "probably skip" group on the Not selected tab. Nothing is deleted:
  skim that group for misses. Change the % and click **Re-rank from my picks** as your picks
  grow; the page reloads with the new ranking. Days with fewer than ~7 candidates are left
  alone. It needs `embeddings.npy` from cull.py. Your taste is saved as `taste.npy` in the
  output folder and as `tastes\<year>.npz` here, which is 512 numbers and no photos. Unticking
  in the second round won't replace the yearly file with a smaller set. In 2026, 15% hid about 250 of 2,168 candidates and about 5 of 194 picks.
- **Copy picks to final folder:** copies the picks into `<output>\Selected for Photobook` and
  writes the list to `picks.txt`. You can run it again after more picking; it only copies new
  picks. If you untick a photo after copying, its file stays in the folder and the page lists
  it so you can delete it by hand.

## Output folder

The group folders (`Candidates\...`, `Excluded\...`) are only created with `--copy`:

```
Candidates\1_people        photos of people (the main focus)
Candidates\2_places        scenery, landmarks, city views
Candidates\3_other         pets, food, holiday decorations, other keepers
Excluded\screenshots       PNGs with no camera info, app screenshots
Excluded\receipts_tickets  receipts, lottery tickets
Excluded\products          store/grocery product shots, close-ups of objects
Excluded\documents_screens papers, whiteboards, photos of monitors/TVs
Excluded\blurry_dark       too blurry or too dark
Excluded\duplicates        extra burst frames / near-duplicates (the sharpest one is kept)
Excluded\no_date           possible keepers with no date taken in the photo's metadata
_thumbs\                   thumbnails used by the report and the picker
report.html                visual report (duplicates are shown next to the frame that was kept)
results.csv                one row per photo: group, reason, date, scores, original path
embeddings.npy             each photo's AI "fingerprint", in results.csv order (for ranking by likeness to your picks)
picks.json / picks.txt     your picks (from pick.py)
taste.npy                  what your picks look like (from pick.py; also kept in tastes\ here)
Selected for Photobook\    the final copies to upload
```

## How cull.py decides

1. **Date:** taken only from the photo's own metadata (EXIF "date taken"). The file's Windows
   date is ignored because it's the copy/backup date. Photos with no date taken are never treated
   as this year: possible keepers go to `Excluded\no_date`.
2. **Year filter:** `--year 2026` keeps photos taken in 2026, plus the undated ones above.
3. **Content:** the CLIP model (open_clip ViT-B-32) compares each photo against short text
   descriptions for each category, set in `CLASSES` near the top of `cull.py`. Categories
   are people, scenery, pets, food, holiday, things, and the junk types.
4. **Rules, in order:**
   - A PNG with no camera info goes to screenshots.
   - Too dark goes to blurry_dark.
   - Below the sharpness cutoff goes to blurry_dark.
   - A people score at or above `--people-keep` goes to people.
   - A total junk score at or above `--junk-min` goes to the junk type with the highest score.
   - A "things" score at or above `--things-max` (a close-up of an object) goes to products.
   - Otherwise it goes to the best-scoring keep category.
5. **Bursts and duplicates:** among candidates, shots within 3 s that look alike (or within
   2 min that look nearly identical) are grouped. The sharpest is kept and the rest go to
   `Excluded\duplicates`.

Sharpness is measured on the sharpest part of the frame, so portraits with blurred backgrounds
aren't marked blurry.

## Tuning

| Option | Default | Effect |
|---|---|---|
| `--blur` | 100 | Sharpness below this is "blurry". Lower it if good photos land in blurry_dark. |
| `--things-max` | 0.95 | "Things" score at or above this is an object photo, excluded as a product. |
| `--dark` | 22 | Average brightness below this is "too dark". |
| `--people-keep` | 0.30 | People score needed to be a people candidate. Lower it to catch more people photos. |
| `--junk-min` | 0.50 | Total junk score needed to exclude. Raise it if keepers are excluded as junk. |
| `--burst-seconds` / `--burst-sim` | 3 / 0.85 | Burst grouping: time gap and how alike the shots must be. |
| `--similar-window` / `--dup-sim` | 120 / 0.95 | Near-duplicate grouping. |
| `--sample` / `--seed` | (none) / 1 | Test on N photos; change the seed for a different sample. |
| `--threads` | CPU count | CPU threads for the model. |
| `--copy` | off | Also copy every photo into the group folders. |
| `--first` | (none) | Only process the first N photos of the year in date order (a realistic test chunk). |

pick.py options: `--skip-pct` (default 15), the share of each day for "probably skip";
`--prior <file>` to rank with a specific taste file instead of the newest earlier year in
`tastes\`; `--no-prior` to wait for this year's picks.

To fix a specific kind of mistake, add a description to the right category in `CLASSES`. In 2026,
a city view through a hotel window was read as "a photo of a screen". Adding "a city view through a
hotel window" to scenery fixed it. Always rerun the 100-photo test after a change.

`results.csv` has every photo's scores. Comparing it with `picks.json` after picking shows which
categories and thresholds are worth tightening for next year.

## 2026 run notes

- Source: one iPhone backup folder, 4,573 photos (4,543 JPG, 30 PNG)
  plus 73 videos, which are skipped. 4,134 dated 2026, plus 129 with no date taken.
- 100-photo test: 48 candidates (18 people, 18 places, 12 other), 36 excluded as junk or
  blurry, 16 burst frames.
- Speed: ~0.6 s/photo on an i5-4210U (2 cores, 8 GB RAM, no usable GPU).
- Picking: 211 picks from 4,558 photos, in about 2,168 candidates. Junk filters (screenshots,
  receipts, products, blurry) caught 1,407 photos with no picks among them, plus 1 pick among
  510 documents/screens. 13 picks came from duplicates (the sharpest frame isn't always the best
  smile), so check bursts. Selfies and Portrait photos were picked at ~3× the Recents rate.
- Changes for 2027 from that comparison: `--blur` 40 → 100 (26 more blurry, no picks lost),
  `--things-max` 0.95 (11 object photos, no picks lost), and `tastes\2026.npz` (the taste of
  the 211 first-round picks) so 2027 ranking starts on day one.
- Tried and dropped: face detection plus a smile score (YuNet + FER+). It did not rank
  better than the CLIP-based taste, so it wasn't added.
