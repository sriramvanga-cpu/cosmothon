# Fix plan

Status: Phases 1–2 complete; Phase 3 pilot done, full re-featurization pending approval. Scope chosen: everything, phased.

The main pipeline is healthy (both self-tests pass, model loads, metrics match the
README). The work below is about correctness/reproducibility, honest evaluation,
then the documented error modes. Each phase ends with a re-run and updated numbers.

## Phase 1 — quick wins (cached features)

- [x] Write pinned environment (`requirements.txt`) and `.gitignore`.
- [x] Add a no-network smoke test that exercises cleaning, features, context,
      model loading and prediction on cached quarters (`smoke_test.py`).
- [x] Add `train.py` CLI: `--quick`, `--labels`, `--split-labels`,
      `--skip-cv`, `--skip-ablation`, `--skip-learning-curve`, `--skip-figures`,
      `--out`, `--seed`, `--max-iter`, `--model`, `--no-grouped-es`.
- [x] Replace quarter-level early stopping with star-grouped early stopping.
- [x] Add bootstrap confidence intervals and a confidence/coverage table;
      add calibration (ECE/Brier) and candidate uncertainty flags.
- [x] Run a tolerance sensitivity check for the two context features
      (`experiments/tolerance_sensitivity.py`); scores move < 0.3 points.
- [x] Build consensus quiet/rotation labels from Santos+ 2019/2021 and train a
      variant; report both label sets (`experiments/consensus_labels.py`,
      `experiments/label_variants.py`). Negative result: keep original labels.
- [x] Re-check the 40 candidate dispositions and save the result
      (`experiments/check_candidates.py`); all 40 still `CANDIDATE` on 2026-12-12.
- [x] Round metrics consistently, record environment/cache versions, regenerate
      report numbers (`report_page.py` refreshes the page from `metrics.json`).
- [x] Archive the v1 `compare_eb_tests.py` under `experiments/` with a note.

## Phase 2 — model fixes (cached features)

- [x] Build a 7-class `hybrid` variant: download and featurize the 131 stars
      labeled by both the delta Scuti and gamma Dor catalogs; report 7-class
      scores and the 6-class confusion separately
      (`experiments/add_hybrid.py`, `experiments/hybrid_class.py`). Negative
      result: the 7-class model loses on the original test stars and catches few
      hybrids; keep the six-class headline.
- [x] Test a two-stage transit -> planet/EB specialist classifier
      (`experiments/two_stage.py`). Negative result: a wash.
- [x] Add calibration/abstention: accuracy vs coverage, uncertain flags for
      close delta Scuti/gamma Dor and quiet/rotation calls.
- [x] Re-run CV, ablation, learning curve and figures for the chosen model.


## Phase 3 — heavy features (re-featurization; may run overnight)

The small pilot is done. Editing `features.py` would invalidate the `863b6950`
feature cache and require a ~9-hour re-featurization, so full Phase 3 still needs a
deliberate go-ahead.

- [x] Pilot multi-quarter joint fits and harmonic detrending on cached quarters
      (`experiments/joint_fit.py`, `report/experiments.md`). Mixed result: 100/class
      was worse; 300/class gained 0.7 points of accuracy but had three more
      planet–binary swaps; detrending added nothing. Within noise, so the main cache
      was not touched.
- [ ] Add low-S/N transit features (joint multi-quarter fit, finer BLS grid,
      per-transit depth consistency) and re-featurize.
- [ ] Try active-star detrending (harmonic/GP/CBV) before the transit search.
- [ ] Optional/stretch: TESS out-of-sample validation on a small labeled sample.
- [ ] Final full run, report update, and a short "what changed" note.

## Guardrails

- Do not initialize git or delete `data/v1`, historical caches, or original FITS
  without explicit approval.
- Keep the six-class headline unless a 7-class variant is approved; report both
  if the hybrid class is added.
- Some remaining errors are catalog label noise; do not promise 100%.

## Results so far

- Star-grouped early stopping: held-out accuracy 95.44% → 95.63%, balanced
  93.69% → 94.07%; 5-fold CV 95.0% ± 0.6% (94.3% balanced). Final model: 279
  rounds, 23 features, all report numbers refreshed from `report/metrics.json`.
- Extended star-level aggregates: +0.1 points on a 500/class sample but −0.8
  points on the full held-out set (95.08% vs 95.63% with fixed 500 rounds; 94.82%
  with grouped early stopping). Reverted; kept as a negative experiment.
- Quiet/rotation consensus labels: worse on both label sets (93.2% → 91.7% when
  trained on consensus and scored on the original labels). Kept original labels.
- Seven-class hybrid: 94.5% on the original test stars vs 95.6% for six classes;
  hybrid recall 27%. Kept six classes.
- Two-stage planet/EB specialist: accuracy 95.63% → 95.63%, balanced
  94.07% → 93.97%, swaps 14 → 14 (four flips). Not integrated.
- Multi-quarter joint-fit pilot: 300/class accuracy 92.00% → 92.67% but swaps
  5 → 8; 100/class was worse; harmonic detrending added nothing. Within noise,
  so no full re-featurization.
- Candidate dispositions: all 40 still `CANDIDATE` on 2026-12-12.

