# experiments

Small, self-contained studies that are not part of the main pipeline. Results are
summarized in `report/experiments.md`; each script writes its own CSV under `report/`.

Run from the repository root.

| script | what it studies | output |
|---|---|---|
| `compare_eb_tests_v1.py` | archived planet-vs-binary tests from the first version (reads `data/lc` and `data/features.csv`) | `report/eb_test_comparison.csv` |
| `tolerance_sensitivity.py` | how much the two star-context tolerances matter | `report/tolerance_sensitivity.csv` |
| `context_features.py` | two period-repeat features vs the nine added star aggregates | `report/context_feature_comparison.csv` |
| `consensus_labels.py` | build a Santos+ 2019/2021 quiet/rotation label variant | `data/labels_consensus.csv`, `data/labels_disputed.csv` |
| `label_variants.py` | train on original vs consensus labels, score against both | `report/label_variant_comparison.csv` |
| `add_hybrid.py` | add the 131 δ Scuti + γ Dor stars as a `hybrid` class and download their quarters | `data/labels_hybrid.csv`, `data/manifest_hybrid.csv` |
| `hybrid_class.py` | 6-class vs 7-class hybrid model on the same split | `report/hybrid_comparison.csv` |
| `two_stage.py` | planet/EB specialist as a second stage | `report/two_stage_comparison.csv` |
| `joint_fit.py` | pilot: multi-quarter joint transit fit and harmonic detrending | `report/joint_features_pilot_<n>.csv` |
| `check_candidates.py` | refresh the 40 blind KOIs against the live archive | `report/candidate_dispositions.csv` |
| `famous_stars.py` | score Kepler-10 and Boyajian's star from cached quarters for the report | `report/famous.json` |

The archived `compare_eb_tests_v1.py` reads `data/lc/{kic}.npz` and
`data/features.csv`, which are kept for reproducibility of the v1 table. It is **not**
the current pipeline; a current-data version would read `data/lcq` and the per-quarter
feature cache and aggregate quarters per star.

```bash
.venv/bin/python experiments/compare_eb_tests_v1.py
.venv/bin/python experiments/tolerance_sensitivity.py --per-class 500
.venv/bin/python experiments/context_features.py --per-class 500
.venv/bin/python experiments/consensus_labels.py
.venv/bin/python experiments/label_variants.py --per-class 500
.venv/bin/python experiments/add_hybrid.py
.venv/bin/python experiments/hybrid_class.py --per-class 500
.venv/bin/python experiments/two_stage.py
.venv/bin/python experiments/joint_fit.py --per-class 300
.venv/bin/python experiments/check_candidates.py
.venv/bin/python experiments/famous_stars.py
```
