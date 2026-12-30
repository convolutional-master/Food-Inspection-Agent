Datasets for the Food Inspection Agent (checked 2026-12-30)

Each folder has its own README.txt with source, licence, checksum, counts and label type.

DOWNLOADED HERE (originals only, 4.2 GB of zips)
  ss_goldendot/         2,880 photos of halved apples moulding over 10 days, PIXEL MASKS
                        (black_mold, white_mold, rotten, healthy, seed). No licence stated:
                        internal use only. Main ground truth for spoilage IoU.
  lemon_quality/        2,690 lemon photos, POLYGON MASKS incl. mould (264 images) and
                        gangrene (449 images). MIT.
  fruitvision/          3,800 fresh + 3,178 rotten photos of apple, banana, grape, mango, orange.
                        Folder labels only. CC BY-NC-ND 4.0 (non-commercial, no derivatives).
  fresh_rotten_fruits/  1,600 fresh + 1,600 rotten photos of 8 fruits. Folder labels only.
                        CC BY 4.0.

ALREADY ON THIS MACHINE (read in place, not copied)
  ...\VLM\code\datasets\expiry_unified      real expiry-date photos; test.jsonl = 665 photos,
                                            each as a full photo and a crop, with date boxes
                                            and the date as printed. Checked for leakage.
  ...\VLM\code\datasets\raw_meat_poultry    700 chicken photos (Good/Bad, CC BY 4.0) and red
                                            meat (Fresh / Half-Fresh / Spoiled). Folder labels.
  ...\VLM\code\datasets\refrigerator_contents   1,162 fridge photos with boxes for 7 classes.

NOT DOWNLOADED, AND WHY
  Roboflow Universe sets: the site refused automated access (HTTP 403) and downloads need an
  account. Open these in a logged-in browser, or supply a Roboflow API key:
    - Bread Mold Detection 2   https://universe.roboflow.com/gopletzzz/bread-mold-detection-2
    - mold_bread               https://universe.roboflow.com/dataset-makanan-protein/mold_bread
    - segmentation-bread       https://universe.roboflow.com/licenta-ntbhr/segmentation-bread
    - fruit_segmentation (has a Rotten_part class)
                               https://universe.roboflow.com/fruitclassification-djarn/fruit_segmentation-jibtl
    - Products Expiration Dates, 668 photos from Brazilian shops: a second, independent
      date test set    https://universe.roboflow.com/tcc-xrqer/products-expiration-dates
    Image counts, label types and licences of these were NOT confirmed on their pages.
  MobileMold: taken through a clip-on microscope, image-level labels only. Not phone photos.
  MeatScan: the article page sat behind a bot check; nothing confirmed.
  Agarla et al. apple defect set: no public download link found.

GAP
  Bread: no bread-mould data on disk yet. Every candidate is on Roboflow.
