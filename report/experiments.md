# Experiments

Small studies behind the Phase 1–2 changes. Each script lives in `experiments/` and
writes a CSV under `report/`. Scores are on a single star-grouped 75/25 split with
500 stars per class unless noted, so they are comparable to each other but not to the
full held-out run in `metrics.json`.

## Context-feature tolerances

`experiments/tolerance_sensitivity.py` reruns the same split at three tolerance pairs
for the two period-repeat features. The tolerances are in log10 period; the middle row
is the model's (about 20% in period and 0.2% in dip period). The choice is not
load-bearing: all three land within 0.3 points of accuracy and 0.3 points of balanced
accuracy.

| periodogram tol (dex) | dip tol (dex) | accuracy | balanced | planet–binary swaps | planet-like recall | n test |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.0005 | 0.9401 | 0.9404 | 10 | 0.8923 | 735 |
| **0.08** | **0.001** | **0.9415** | **0.9418** | **10** | **0.8923** | **735** |
| 0.12 | 0.002 | 0.9388 | 0.9389 | 11 | 0.8769 | 735 |

## Extended star context

`experiments/context_features.py` compares the two period-repeat features with the
nine added star-level aggregates (`n_quarters`, max/mean dip S/N, number of quarters
with S/N > 5, max depth, max periodogram power, max odd/even and secondary, median
ingress fraction). On a 500-stars-per-class sample the extended set looked like a small
gain, but on the full data it did not hold: 94.82% held-out accuracy with grouped early
stopping (95.08% with a fixed 500 rounds) against 95.63% for the two-repeat model. The
main model therefore keeps only the two repeat features; the aggregates stay as a
negative experiment.

| features | n inputs | accuracy | balanced | planet–binary swaps | planet-like recall |
|---|---:|---:|---:|---:|---:|
| **repeats only (chosen)** | **23** | **0.9415** | **0.9418** | **10** | **0.8923** |
| extended context (500/class) | 32 | 0.9429 | 0.9431 | 8 | 0.9231 |

## Multi-quarter joint fit (Phase 3 pilot)

`experiments/joint_fit.py` stitches the cached quarters, fits the transit near the
clearest quarter's BLS period, measures per-transit depth consistency, and optionally
subtracts a harmonic model at the periodogram period before re-fitting. It reads the
existing cache only; no full re-featurization was run.

The result is not decisive. The first 100/class sample got slightly worse; the larger
300/class sample gained 0.7 points of accuracy (3 of 450 test stars) but had three more
planet–binary swaps, and the planet-like recall gain is also small. Harmonic detrending
added nothing over the joint fit. These differences are within sampling noise, so they
do not justify invalidating the main feature cache for a ~9-hour re-featurization.

| sample | variant | inputs | accuracy | balanced | planet–binary swaps | planet-like recall | n test |
|---|---|---:|---:|---:|---:|---:|---:|
| 100/class | **baseline** | **23** | **0.9067** | **0.9067** | **2** | **1.000** | 150 |
| 100/class | joint | 37 | 0.8800 | 0.8800 | 2 | 1.000 | 150 |
| 100/class | joint + detrend | 41 | 0.9000 | 0.9000 | 2 | 1.000 | 150 |
| 300/class | **baseline** | **23** | **0.9200** | **0.9200** | **5** | **0.8649** | 450 |
| 300/class | joint | 37 | 0.9267 | 0.9267 | 8 | 0.8919 | 450 |
| 300/class | joint + detrend | 41 | 0.9267 | 0.9267 | 8 | 0.8919 | 450 |

## Quiet/rotation label consensus

`experiments/consensus_labels.py` builds a variant from the Santos+ 2019/2021
catalogs: quiet → rotation if either catalog detects a period under 30 d, and
rotation → quiet only if both list it as a non-detection and neither lists a period.
That changes 345 of the 6,000 sampled quiet/rotation stars (all quiet → rotation).
A symmetric "either catalog disagrees" count is 473 (345 quiet → rotation,
128 rotation → quiet); earlier text's 561 referred to the catalogs' overlap, not this
sample.

`experiments/label_variants.py` trains on each label set with the same star split and
scores against both. Training on the consensus labels is worse on both label sets, so
the main model keeps the original labels and reports this as a negative result.

| trained on | scored on | accuracy | balanced | planet–binary swaps |
|---|---|---:|---:|---:|
| **original** | **original** | **0.9320** | **0.9321** | **7** |
| original | consensus | 0.9197 | 0.9226 | 7 |
| consensus | original | 0.9170 | 0.9172 | 8 |
| consensus | consensus | 0.9156 | 0.9164 | 8 |

## Hybrid δ Scuti / γ Doradus class

There are 131 stars listed by both the Murphy+ 2019 δ Scuti catalog and the Li+ 2020
γ Doradus catalog (2 are KOI hosts). The original pipeline drops them. The 7-class
variant keeps them. It does not earn its place: it lowers accuracy on the original
held-out stars and recognizes only a quarter of the held-out hybrids. The six-class
model remains the headline; the hybrid stars are still dropped.

| model | subset | n | accuracy | balanced | planet–binary swaps | called hybrid |
|---|---|---:|---:|---:|---:|---:|
| **six-class** | original test | 2,721 | **0.9563** | **0.9407** | **14** | – |
| seven-class | original test | 2,721 | 0.9452 | 0.9333 | 12 | 17 |
| seven-class | hybrid test | 33 | 0.2727 | – | – | 9 |

## Two-stage planet/EB specialist

`experiments/two_stage.py` keeps the six-class call, then asks a planet-vs-EB
specialist only when the top class is planet or eclipsing binary. The specialist is a
wash: accuracy unchanged, −0.10 points of balanced accuracy, the same 14 swaps, and
four calls flipped. It is not part of the main pipeline.

| stage | accuracy | balanced | planet–binary swaps | planet-like recall |
|---|---:|---:|---:|---:|
| **six-class** | **0.9563** | **0.9407** | **14** | **0.9614** |
| six-class + specialist | 0.9563 | 0.9397 | 14 | 0.9653 |

## Candidate dispositions

`experiments/check_candidates.py` refreshed the 40 unconfirmed KOIs against the live
NASA Exoplanet Archive cumulative table on 2026-12-12. All 40 still have disposition
`CANDIDATE`. The blind-candidate section is therefore still a ranking for follow-up,
not a scored test. The refreshed table is `report/candidate_dispositions.csv`.
