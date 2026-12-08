# Data notes: RDD2022 labeled training release (5 countries)

Source of every number: `results/data_census.json`, written by
`python data_census.py ../RDD2022 results/data_census.json` (run 2026-11-30).
Source archive: `RDD2022_released_through_CRDDC2022.zip` (per-country zips). We extracted Japan,
India, Czech, Norway and United_States. China_Drone and China_MotorBike were not used.
Only `train/` is labeled; the official test folders have no public labels.

## Counts

| Country | Images | No target box | D00 | D10 | D20 | D40 | Ignored labels |
|---|---|---|---|---|---|---|---|
| Japan | 10506 | 2606 | 4049 | 3979 | 6199 | 2243 | D44 3995, D50 3553, D43 736 |
| India | 7706 | 4483 | 1555 | 68 | 2021 | 3187 | D44 1062, D01 179, D43 57, D11 45, D50 28, D0w0 1 |
| Czech | 2829 | 1757 | 988 | 399 | 161 | 197 | none |
| Norway | 8161 | 5247 | 8570 | 1730 | 468 | 461 | none |
| United_States | 4805 | 0 | 6750 | 3295 | 834 | 135 | none |
| **Total** | 34007 | 14093 | 21912 | 9471 | 9683 | 6223 | |

* Every image has a matching XML.
* Class mix differs strongly by country (India has very few D10; the United States very few D40), so
  pooled per-class scores mix a class effect with a country effect.
* Ignored labels are excluded. An image with only ignored labels keeps an **empty label file**, so the
  detector is taught that those regions are background. This matches the four-class task.
* The United States has no image without a target box.

## Coordinate origin: `--origin zero`

Evidence (target and non-target boxes for `origin_report`; target boxes for the 0/1/2 counts):

* Coordinates equal to 0 occur in every country (e.g. Norway 221 target-box minima at exactly 0, United
  States 244, Japan 17). Under a one-based inclusive convention a minimum of 0 cannot occur, and
  `voc1` would turn these boxes into -1, which our validator rejects.
* Japan, India, Czech and the United States show a spike at exactly 1 (Japan: 636 at 1 vs 17 at 0 and 99
  at 2). This is not enough to establish a one-based convention: maxima equal to the image width/height
  are common too (except in Czech, which has 3). Our **interpretation** (not verified against the labeling tool used) is that some
  annotation tools clamp minima to 1 at the border.
* Norway uses non-integer coordinates (continuous edges).
* Either way the difference is one pixel on images 540 to 4040 px wide.

## Box validity and `--clip-tol`

* No target box extends beyond its image in any country, so `--clip-tol 2` (set in `run_all.sh`) has
  **no effect** on this data. We left it unchanged.
* One degenerate target box (Japan) exists. `prepare` rejects that whole image if it is selected.
* One byte-identical pair: `United_States_001623.jpg` / `United_States_003917.jpg`. If both are
  selected, the second is rejected.
* `India_000430.jpg` and `India_004810.jpg` carry EXIF rotation tags (8 and 6). Both are square and have
  no boxes, so labels cannot be misaligned.

## Visual alignment check

On a 500-image sample (100 per country) we drew converted boxes on the images and viewed per-country
sheets plus zoomed native-resolution crops. Boxes sat on visible damage (clearest for Japan potholes and
United States / Norway cracks). We saw no systematic offset or scale error. Some India and Czech cracks
are very faint at native resolution. This was a spot check of a few dozen boxes, not an audit of
annotation quality. The 500-image sample and the 1000-image pilot had **0 rejected images** and no empty
split.

## Box size at the 640 px training resolution

| Country | Median short side (px) | Boxes with short side < 8 px | Area < 0.5% of image |
|---|---|---|---|
| Japan | 57.6 | 0.1% | 3039 of 16469 |
| India | 70.2 | 0.0% | 1247 of 6831 |
| Czech | 44.8 | 0.0% | 315 of 1745 |
| Norway | 15.8 | 23.5% | 7177 of 11229 |
| United_States | 52.0 | 0.0% | 1596 of 11014 |

Norway images are about 3600 to 4040 px wide, so resizing to 640 px shrinks its cracks far more than in
other countries. Expect lower recall on small boxes, largely from Norway.

## Split caveat

RDD2022 has no sequence IDs. Groups are blocks of 25 consecutive file numbers within a country, a proxy
for collection sequences. Near-identical neighbouring frames can still land in different splits (at block
edges, or if numbering does not follow capture order), which would inflate scores. Our "test" split is a
held-out part of the labeled training release, **not** the official challenge test set.
