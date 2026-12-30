# Food Inspection Agent: build plan

**Goal:** from one or two photos of a food item, box the expiry date, shade visible spoilage, and return "in date", "expired" or "needs human review" with reasons.
**Where:** a local workstation with a 16 GB GPU, using the existing `vlm-env`. Existing experiments stay untouched.

## Models (all already on the machine)
- Qwen3-VL 8B (Ollama): plans, calls tools, writes the reasons
- PP-OCRv5: finds date text
- LLaVA v2 adapter: reads the cropped date
- Grounding DINO + SAM: box, then outline, spoiled areas
- InternVL3.5-4B: challenges the findings (added last)

## Datasets
Already in `VLM/code/datasets`:
- `expiry_dates`: full product photos and date crops. Enough for the date part; nothing to download.
- `raw_meat_poultry`, `refrigerator_contents`: possible extra fresh-food photos; contents and labels not checked yet.

To download (check the licence on each page first):
- Main: FruitVision, 10,154 original photos of 5 fruits. Use only the fresh and rotten classes, and originals rather than augmented copies. https://data.mendeley.com/datasets/xkbjx8959c/2
- Backup: Fresh and Rotten Fruits, 3,200 originals. https://data.mendeley.com/datasets/bdd69gyhv8/1
- Bread: Bread Mold Detection 2, listed as CC BY 4.0; check image count and label type. https://universe.roboflow.com/gopletzzz/bread-mold-detection-2

To make ourselves:
- 50 spoilage masks (about 35 fruit, 15 bread). No openly downloadable pixel-mask set was found; SS-GoldenDOT (2,880 decaying-apple images) has masks but restricted access.
- 20-30 phone photos of packaged food, each with a label shot and a food shot, for the final end-to-end test.

## Steps
1. **Fit check:** confirm Qwen3-VL and LLaVA run together on the 16 GB GPU; if not, load them in turn. Detectors run on CPU.
2. **Date baselines:** on 50 full test images from `expiry_dates`, score LLaVA alone, then a fixed detect, crop, read pipeline.
3. **Date agent:** a small Python loop with find-text, crop, rotate and enhance tools, a step limit and a saved trace. Score it on the same 50 images.
4. **Spoilage data:** pick about 200 fresh and 200 spoiled photos from the datasets above; hand-draw the 50 test masks.
5. **Spoilage masks:** Grounding DINO box to SAM mask, plus spoiled share of the visible food surface. Score with IoU and false alarms on fresh food.
6. **Verdict:** plain code, not a VLM, compares the date with today. Unreadable date, ambiguous day/month or visible spoilage goes to human review.
7. **Challenger:** add InternVL3.5 and keep it only if it reduces errors.
8. **Web page and README:** upload, marked-up photo, report, measured results and failure cases.

## Done when
- The date agent beats LLaVA alone (about 50% on full images) and is compared fairly with the fixed pipeline.
- Spoilage IoU is reported; below about 0.5, we discuss fine-tuning. No training before that.

## Limits
- It never declares food safe: bacteria and smell are invisible, so "in date" refers only to the printed date.

## Your call
- Which foods first? I suggest packaged food for dates, and fruit and bread for spoilage.
- Are the FruitVision and bread mould downloads fine, and can you take the 20-30 phone photos?
