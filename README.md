# Food Inspection Agent

From one or two photos of a food item, it boxes the printed expiry date, shades visible spoilage,
and returns **in date**, **expired** or **needs human review**, with the reasons.

It never says food is safe. "In date" means the printed date has not passed, and nothing more.
It cannot detect bacteria, smell or taste.

Built to the steps in [PLAN.md](PLAN.md). Everything runs locally on one 16 GB GPU with models
already on this machine. No training was done.

![Measured results page](docs/screenshots/results_dark.png)

## What is in this repository

The code, tests, web page and measured numbers (`results/*.json`). Not included:

- **Model weights**, including the LLaVA expiry-date adapter, which was fine-tuned in a separate
  project. The app cannot run fully without it.
- **Dataset photos**, and screenshots, overlays, traces and saved inspections that show them,
  because some of the datasets do not allow redistribution. Sources are in
  [datasets/README.txt](datasets/README.txt). The sample photos and the Failure cases tab need them.

The paths in `food_agent/config.py` expect the models and environments in folders next to this
one. Set `FOOD_AGENT_EXPERIMENTS` to use another parent folder, and
`FOOD_AGENT_CHALLENGER_PYTHON` for the environment that runs InternVL3.5.

## Run it

Double-click `run_app.bat`, or from this folder:

```
..\VLM\vlm-env\python.exe server.py
```

Then open http://127.0.0.1:8600. The models take about a minute to load; the dot in the top
right turns green when they are ready.

It needs:

- **Ollama running**, with `qwen3-vl:8b-instruct` pulled (the planner).
- The **vlm-env** next door (`..\VLM\vlm-env`): LLaVA, Grounding DINO, SAM, FastAPI.
- The OCR environment of the Digital-Display-Read project (PP-OCRv5 through RapidOCR). The
  paths are in `food_agent/config.py`.
- About **14 GB of free GPU memory**. If another job is using the GPU, inspections still work
  but become several times slower.

| Setting (environment variable) | Meaning | Default |
|---|---|---|
| `FOOD_AGENT_PORT` | port | 8600 |
| `FOOD_AGENT_HOST` | address to listen on. `0.0.0.0` lets a phone on the same network upload photos; there is no login, so only do that on a network you trust | 127.0.0.1 |
| `FOOD_AGENT_SPOILAGE_DEVICE` | `cpu` or `cuda` for Grounding DINO + SAM. `cuda` does not fit next to the two language models on 16 GB | cpu |
| `FOOD_AGENT_VIEW_ONLY` | `1` loads no models: browse saved inspections and results only | off |

### The page

- **Inspect**: drop a label photo and, if you have one, a photo of the food itself. Or click
  one of the real sample photos. The printed date is always compared with **today's date**. You
  get the verdict, the reasons, the marked-up photos, and every step the date agent took.
- **History**: every inspection is saved in `results/inspections/<id>/` with the photos as
  uploaded, the marked-up photos and `report.json`. Filter by verdict, open one, delete one.
  Test runs made with a set date are kept under their own filter and carry a warning.
- **Measured results**: the numbers below, read live from `results/`.
- **Failure cases**: the test photos it got wrong, and spoilage outlines against the truth.

## How it works

```
label photo ─► date agent ─────────────────────────────┐
               Qwen3-VL plans and calls tools:         │
               first look, find text (PP-OCRv5),       ├─► verdict (plain code) ─► report
               zoom, rotate, enhance,                  │    in date / expired /
               read date (LLaVA + expiry adapter)      │    needs human review
food photo ──► yes/no look for mould or rot (Qwen3-VL) │
               Grounding DINO boxes ─► SAM outlines ───┘
```

**Date.** The planner first reads the whole photo itself. It then calls tools: OCR to find text
boxes, zoom on a box or a region, rotate, enhance, and a specialist reader (LLaVA with the
expiry-date adapter) for the cropped date. It stops after at most 8 tool calls. Code, not the
model, makes the final choice: a reading counts as **confirmed** only when at least two of the
three sources (first look, OCR text, specialist reader) give the same calendar date. An
unconfirmed reading is never trusted; the verdict sends it to a person.

**Spoilage.** The planner answers one yes/no question about the food photo: is there visible
mould or rot? That answer decides whether spoilage counts as seen. Grounding DINO and SAM
outline the food and the suspect areas, which are drawn on the photo when the answer is yes.

**Verdict.** Plain code in `food_agent/verdict.py`, in this order:

1. A date that has clearly passed is **expired**, whatever else was seen.
2. Visible spoilage is **needs human review**.
3. A date that is missing, unconfirmed, without a year, or ambiguous between day-first and
   month-first with the two readings on different sides of today, is **needs human review**.
4. Otherwise **in date**.

**The compare date is today.** A printed date before today is never "in date". The page has no
way to choose another date. Test scripts can send `compare_with` to the API to cover both sides
of a rule with real photos, which only carry past dates; those runs are saved as test runs,
show a warning on the report, and stay out of the main History list.

Code writes the first words of the summary (the verdict). The planner adds two sentences of
explanation from the facts. Its text is dropped if it contradicts the verdict or claims the
food is safe.

## Measured results

All numbers were measured on this machine (RTX 4060 Ti, 16 GB). The Measured results tab of the
page shows the same numbers from the files in `results/`.

### Against the plan's "done when"

| The plan asked | What was measured |
|---|---|
| The date agent beats LLaVA alone (about 50% on full photos) | Yes. Right date on 98% of the 50 photos, against 38% for LLaVA alone on the same photos. On 100 further photos the agent gave the right date on 99%. |
| It is compared fairly with the fixed pipeline | Yes, same 50 photos: 98% against 72%. |
| Spoilage IoU is reported | 0.37 on 249 spoiled test photos (apples 0.50, lemons 0.24). |
| Below about 0.5, we discuss fine-tuning | It is below. Nothing was trained. See "Next: the fine-tuning question". |
| Challenger: keep only if it reduces errors | It does not. Measured and left out of the app. |

### Reading the date

50 full product photos from the ExpDate real test set, the same photos for every method.
"Right date" means the answer is the same calendar date as the label, whatever the spelling.

| Method | Exact text | Right date | Seconds per photo |
|---|---|---|---|
| LLaVA alone, whole photo | 32% | 38% | 3.8 |
| Fixed pipeline: find text, crop, LLaVA reads | 70% | 72% | 12.1 |
| PP-OCRv5 text alone | 54% | 62% | 7.9 |
| Qwen3-VL alone, whole photo | 92% | 100% | 2.3 |
| LLaVA on the true date crop (a ceiling: needs the answer's location) | 96% | 96% | 4.3 |
| **Date agent** | **98%** | **98%** | 15.1 |

What this shows:

- **The planner alone already reads the date.** Qwen3-VL on the whole photo, with no tools,
  gets the right date on all 50. LLaVA alone was the plan's baseline, and it is an easy one to
  beat. Most of the agent's accuracy comes from the planner's own first look.
- **What the agent adds is a check, not accuracy.** It marked 90% of readings as confirmed (two
  sources agree) and every confirmed reading was right on these 50 (not on the 100 below). The other 10% go to a person. It also
  shows where the date is: its box sat on the labelled date on 92% of photos. It costs about 13
  more seconds per photo than the planner alone.
- **Tools can hurt.** In the first version the planner trusted a zoomed crop reading over its
  own correct first look on 4 of 50 photos. The final choice is now made in code.
- The one photo it still gets wrong prints `04.08` with no year. The verdict sends it to a
  person either way.

The agent's rules were adjusted while looking at these 50 photos, so they are not a clean test
of it.

**100 further photos, not looked at before the code was final** (`scripts/03_date_agent.py --fresh 100`):

| Method | Exact text | Right date |
|---|---|---|
| Qwen3-VL first look alone (same run) | 88% | 99% |
| **Date agent** | **98%** | **99%** |

- The agent's accuracy held: 98% exact and 99% right date, at 15.4 s per photo. The tools mostly
  fix spelling (stray "까지", spacing); they do not find more dates than the planner's first look.
- It marked 95% of readings as confirmed. **One confirmed reading was wrong** (94 of 95 right):
  the label says `2021-10-08`, and the first look and the LLaVA reader both read `2021-10-03`.
  OCR read it correctly and was outvoted. So "confirmed" is strong evidence, not proof.
- The 5 unconfirmed readings were all right.
- The date box sat on the labelled date on 92% of photos.
- LLaVA alone and the fixed pipeline were not rerun on these 100, so the comparison with them
  rests on the 50 above.

An option not applied: un-confirm a reading whenever whole-photo OCR gives a different date.
From the saved rows, that would have caught the wrong reading and would also have sent 10
correct readings of 140 to a person. It was not applied, so these 100 photos stay an untouched
check.

### Visible spoilage

588 held-out test photos. Every setting, and the rule for using the two signals, was chosen on
213 separate development photos and then scored once on the test photos.

**Outlines (Grounding DINO boxes, SAM masks), the plan's measure:**

| Photos | Count | Outline overlap (IoU) | Spoiled photos flagged | Clean photos flagged |
|---|---|---|---|---|
| Apple halves, no mould yet | 36 | - | - | 3% |
| Apple halves, first spots | 36 | 0.18 | 58% | 8% |
| Apple halves, spreading | 36 | 0.51 | 79% | 33% |
| Apple halves, heavy | 36 | 0.57 | 92% | - |
| Apple halves, very heavy | 36 | 0.63 | 97% | - |
| Lemons, clean | 80 | - | - | 30% |
| Lemons, gangrene | 40 | 0.23 | 25% | - |
| Lemons, mould | 80 | 0.24 | 60% | - |
| Whole fruit, fresh | 104 | no masks | - | 43% |
| Whole fruit, rotten | 104 | no masks | 62% | - |
| **All spoiled photos with masks** | **249** | **0.37** | | |

The outlines reach the 0.5 bar only on apples with clear mould patches. As a yes/no signal they
are poor: they flag 31% of clean photos.

**Which signal should decide?** Spoiled photos flagged / clean photos flagged by mistake:

| Photos | Spoiled | Clean | Outlines alone | Yes/no look alone (used) | Either | Both |
|---|---|---|---|---|---|---|
| Apple halves | 129 | 51 | 84% / 6% | 84% / 0% | 89% / 6% | 79% / 0% |
| Lemons | 120 | 80 | 48% / 30% | 67% / 15% | 76% / 36% | 39% / 9% |
| Whole fruit | 104 | 104 | 62% / 43% | 87% / 12% | 91% / 48% | 57% / 7% |
| **All test photos** | 353 | 235 | 65% / 31% | **79% / 10%** | 85% / 35% | 59% / 6% |

Errors over the 588 photos (missed spoiled plus false alarms): outlines alone 195, yes/no look
alone **98**, either 134, both 159. The app therefore lets the planner's yes/no look decide and
uses the outlines only to show where. On the development photos the same rule won (25 errors
of 213, against 58, 44 and 39), with a 1% false-alarm rate that did not hold on the test photos
(10%).

Where the look is weak: it finds only 46% of apples with first mould spots and 28% of lemons
with gangrene. Overall one spoiled item in five is not flagged, so this is an aid for a person,
not a replacement.

### Against today's date

`scripts/10_today_check.py`, run on 2026-12-31 through the app with no compare date sent,
exactly as the page does. A printed date before today must never come back "in date".

| Check | Result |
|---|---|
| Past dates wrongly called "in date" | **0 of 40** |
| Real label photos (30, all dated before today) | 30 of 30 "expired" |
| Drawn labels dated around today (10) | 7 of 10 with the expected verdict; the other 3 went to a person |
| Compared with today | 40 of 40 |

No real photo carries a future date, so the second part uses drawn pictures of a label
(saved in `results/today_check/`). The verdict flips exactly at today:

| Printed date is | Printed | Got |
|---|---|---|
| 400 days ago | `2025.11.26` | expired |
| 30 days ago | `2026-12-01` | expired |
| 1 day ago | `2026.12.30` | expired |
| today | `2026.12.31` | in date |
| 1 day ahead | `2027.01.01`, `2027-01-01` | in date |
| 200 days ahead | `2027.07.19` | in date |
| 1 day ago, today, 30 days ahead, with a month name | `30 DEC 2026`, `31 DEC 2026`, `30 JAN 2027` | needs human review |

The three month-name labels were read correctly but not confirmed. The text finder split
`30 DEC 2026` into three boxes, the agent zoomed on `30` alone, and the specialist reader could
not read the whole date from that crop. An unconfirmed reading goes to a person, so this errs
on the safe side. It is a weakness for widely spaced dates and it is not fixed.

**What was wrong before.** Until 2026-12-31 the page had a compare-date box, and each sample
photo carried its own old test date. Clicking the sample with the label `05/2022` compared it
with 2022-05-11 and reported "in date". The verdict code was right; the page fed it the wrong
day. The box is gone, samples are checked against today, and 4 unit tests now check the rule
against the real today.

### Every verdict rule, on real photos with set dates

20 test cases through the running app over its HTTP API: a real label photo and a real food
photo, half sent as file uploads and half by sample id. Real photos only carry past dates, so
each case sets its own compare date to cover both sides of every rule. The expected verdict
comes from the true printed date and the true condition of the food.

| | |
|---|---|
| Verdicts as expected | 16 of 20 |
| Dates read correctly | 19 of 20 (the miss is the no-year label; its verdict was still right) |
| Food photos judged correctly | 13 of 18 |
| Saved to disk with photos and report | 20 of 20 |
| Time per case | 38 s on average, with the GPU shared with other jobs |

The four wrong verdicts all come from the spoilage look: an apple with first mould spots and a
mouldy lemon were passed as "in date", and two clean lemons were sent to a person.

A browser test (`scripts/ui_test.py`) drives the page itself in headless Chrome: it attaches two
photos through the file inputs, clicks Inspect, waits for the verdict, opens the saved copy from
History, and checks that the page compares with today and that no JavaScript error was logged.
20 of 20 checks pass. There are also 77 unit tests.

### Speed and memory

- Qwen3-VL and LLaVA fit on the GPU together: 13.7 GB peak of 16 GB when LLaVA reads one image
  at a time (a batch of 8 nearly fills the card).
- One inspection took 25 to 50 s in the end-to-end run: 5 to 35 s for the date, about 18 s for
  the outlines on the CPU, 2 s for the yes/no look and 1 to 2 s for the summary.
- This GPU is shared. When another job fills it, everything slows several times over.

### The challenger (plan step 7): measured, not kept

The plan says to keep InternVL3.5-4B only if it reduces errors. It was measured offline
(`scripts/09_challenger.py`) and it does not, so the app does not use it.

**Spoilage, same yes/no question, 213 development photos:**

| Who decides | Spoiled found | Clean flagged | Errors |
|---|---|---|---|
| Planner alone (used) | 81% | 1% | **25** |
| Challenger alone | 61% | 5% | 53 |
| Either says yes | 81% | 6% | 29 |
| Both say yes | 61% | 0% | 49 |

No combination beats the planner alone, so the test photos were not run for it.

**Dates.** The challenger alone reads the right date on 98% of the 50 photos and 94% of the 100
further photos.

| Rule for "confirmed" | 50 photos: confirmed / wrong | 100 further photos: confirmed / wrong |
|---|---|---|
| Agent as built (2 of 3 sources) | 90% / 0 | 95% / 1 |
| Challenger as a fourth source (2 of 4) | 96% / 0 | 99% / 1 |
| Challenger must also agree | 88% / 0 | 91% / 1 |

- As a veto it does not catch the one wrong confirmed reading, and it sends 5 more correct
  readings of 150 to a person.
- As a fourth source it would confirm 7 more correct readings of 150 and add no wrong ones.
  That saves a few needless reviews. It does not remove an error.
- It needs about 9.5 GB of GPU memory, which does not fit next to Qwen3-VL and LLaVA on this
  card. Using it live would mean swapping models during every inspection.

## Failure cases

The Failure cases tab shows these with the photos.

- **Dates.** A label with no year (`04.08`): the planner's first look read it correctly, but a
  reading without a year cannot be confirmed, and the displayed date came from a wrong crop
  reading. Sent to a person.
- **Outlines.** The apple's seed core is shaded as a "spot" on almost every cut apple. With only
  a few small spots, the whole cut face is sometimes shaded. Large mouldy areas on lemons are
  often missed. When an outline covers most of the food, the report says the spoiled share is
  unclear instead of quoting a number.
- **Yes/no look.** It misses first mould spots and lemon gangrene. Of four "clean" lemons it
  flagged that were looked at, three had large whitish patches that the dataset labels as
  blemish, not mould, so some of its lemon false alarms are borderline.
- **Summary wording.** The planner's summary is checked by code. A test caught that the first
  guard would have let through "the date has not passed, so it is safe to eat"; the guard now
  needs the denial in the same clause, before the word.

## Decisions made along the way

These are judgment calls. Say if you want any of them changed.

1. **An expired date wins over spoilage.** Expired food with mould is reported as "expired".
2. **An ambiguous date still gets a verdict when both readings agree.** `11/11/21` is expired
   whichever way it is read; `11/08/23` checked in September 2023 goes to a person.
3. **The yes/no look decides spoilage; outlines only show where.** The plan had the outlines
   deciding. The measurements above are the reason for the change. The rule is one line in
   `food_agent/config.py` (`SPOILAGE_FLAG_RULE`).
4. **Code makes the final date choice**, not the planner.
5. **OCR and the challenger run as worker processes** in the environments where they already
   work, instead of installing packages into vlm-env. Existing experiments were not touched.
6. **Hand-drawn masks were replaced by two public sets that already have masks.** No bread data.
7. **The web page is FastAPI plus plain HTML, CSS and JavaScript**, not Streamlit, so it can
   queue jobs, save every inspection and be driven by tests.
8. **The page always compares with today.** Only test scripts can set another date, and those
   runs are marked as test runs.

## Next: the fine-tuning question

The plan says to discuss fine-tuning if outline IoU is below about 0.5. It is 0.37. Options,
smallest first:

1. **Keep it as it is** if the yes/no look is what matters and the outline is only a visual aid.
2. **Fine-tune the yes/no look** on the missed kinds (early mould, lemon gangrene). The data is
   already here and labelled at image level. This targets the errors that change verdicts.
3. **Fine-tune a small segmentation model** on the two masked sets for better outlines. This is
   the plan's original idea. It helps the picture and the "share spoiled" number, not the verdict.
4. **Get data for the foods you care about first.** Everything measured here is apples, lemons
   and a few whole fruits on plain backgrounds. Bread, meat and packaged food are untested.

## Still your call

- Which foods come first. This decides what data is worth collecting.
- 20 to 30 phone photos of real items would be the first test on your own conditions.
- Bread-mould sets are on Roboflow and need your account to download.

## Project layout

```
server.py              the web app (FastAPI): upload, queue, saved inspections, results
run_app.bat            start it and open the browser
web/                   the page: index.html, app.css, app.js (no libraries)
food_agent/
  date_agent.py        the planner loop, its tools and the confirmation rule
  dates.py             printed-date parser that returns every valid reading
  verdict.py           the three-way verdict, plain code
  inspector.py         one inspection from photos to report
  spoilage.py          Grounding DINO boxes and SAM outlines
  second_opinion.py    the planner's yes/no look for spoilage
  ocr.py, ocr_worker.py            PP-OCRv5, run as a worker in its own environment
  llava_reader.py      LLaVA-1.5-7B with the expiry-date adapter
  challenger.py, challenger_worker.py   InternVL3.5-4B, measured offline
  store.py             saved inspections on disk
  samples.py           real photos paired into cases with known answers
  config.py            every path and setting
scripts/               the numbered steps of the plan; each writes into results/
tests/                 unit tests: parser, verdict, views, date agent, summary guard, store
datasets/              spoilage photos (see datasets/README.txt for sources and licences)
results/               measured numbers, traces, overlays, saved inspections
docs/screenshots/      the results page
```

## Reproduce the numbers

Run from this folder with `..\VLM\vlm-env\python.exe`. Stop the app first: the scripts need
the GPU.

```
scripts\01_fit_check.py                 do Qwen3-VL and LLaVA fit together?
scripts\02_date_baselines.py            LLaVA alone, fixed pipeline, OCR alone, Qwen alone
scripts\03_date_agent.py                the date agent on the same 50 photos
scripts\03_date_agent.py --fresh 100    the same on 100 further photos
scripts\04_spoilage_sweep.py            choose outline settings on the development photos
scripts\05_spoilage_eval.py --split test --device cuda --overlays 3
scripts\06_second_opinion.py --split test
scripts\08_spoilage_combined.py --split test
scripts\09_challenger.py --part ...     the InternVL3.5 check
scripts\07_end_to_end_test.py           20 real cases through the running app (start it first)
scripts\ui_test.py                      drives the page in headless Chrome (start the app first)
scripts\10_today_check.py               real and drawn labels against today's date (start the app first)
scripts\screenshots.py                  pictures of the running page
python -m unittest discover -s tests -t .
```

## Data

- **Dates**: the ExpDate real test photos already on this machine
  (`VLM/code/datasets/expiry_unified`). A fixed sample of 50 (`results/date_sample_50.json`)
  and a second, untouched sample of 100 (`results/date_sample_fresh.json`).
- **Spoilage**: four public sets in `datasets/`, split into development and test photos in
  `results/spoilage_sets.json` (apples are split by apple, so no apple is in both).
  Two of them carry pixel masks: SS-GoldenDOT (cut apples with mould, photographed over days)
  and the lemon quality set (mould and gangrene polygons). The two whole-fruit sets only say
  fresh or rotten.
- **Licences**: SS-GoldenDOT states no licence and FruitVision is CC BY-NC-ND, so treat both as
  internal research use only. Details in `datasets/README.txt`.
- **Gap**: there is no bread-mould data. The public sets found for it are on Roboflow, which
  refused automated download; they need your account.
