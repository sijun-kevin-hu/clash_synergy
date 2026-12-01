# Clash Synergy

## Purpose and research question
Georgia Tech CS4644 project by Kevin Hu, Ethan Ruan, and Joseph Velasquez.
Predict P(Player 1 wins) before a Trophy Road 1v1 battle. Test whether explicit
within-deck synergies and cross-deck counters improve prediction over XGBoost
and a neural network that encodes each deck independently.

## Planned comparison
1. XGBoost on fixed, order-independent features.
2. Independent-deck NN: shared card embeddings/encoder, separate pooling for each
   deck, concatenate representations, then an MLP. No explicit attention.
3. Proposed NN: within-deck self-attention and cross-deck attention, pooled deck
   representations, then a prediction head. No card-slot positional encoding.

Use binary cross-entropy for neural training. Report accuracy, ROC-AUC,
log loss/binary cross-entropy, and Brier score. Run deck-only and
with-player-statistics variants under the same splits and feature availability.
Eventually ablate self-attention and cross-attention separately. Attention alone
is not proof of causal synergy; compare learned patterns to empirical evidence.

## Verified pipeline
Repository: /Users/kevinhu/Programming/clash_synergy
Preprocessing: preprocessing/preprocessing.py (inspected 2026-11-05 ET).

```bash
python3 -m preprocessing.preprocessing \
  --input data/raw/combined_battles.jsonl \
  --output-dir data/processed/combined
```

Outputs:
- matches.jsonl: structured decks/levels, labels, metadata, histories and split.
- baseline.csv: fixed card-ID columns with level/maxLevel; absent card = 0;
  optional evolution/tower features; pre-match trophies and observed histories.
- card_catalog.json: API ID-to-name lookup, not trained embeddings.
- quality_report.json: filtering, date boundaries, split and label counts.

User-reported completed run (not a model result): 517,274 raw records; 24 ties
and 243 duplicates excluded; 517,007 usable matches; train 413,604;
validation 51,702; test 51,701; labels 0=258,604, 1=258,403;
123 unique cards and 380,516 unique players.
Battle range: 2026-09-01T00:00:09Z through 2026-11-05T23:53:18Z.
Training ends exclusively at 2026-11-05T02:58:39Z; validation ends exclusively
at 2026-11-05T14:16:08Z. Equal-time battles stay together.
Most data lies near the end of this date range; document the narrow validation
and test windows rather than implying an even temporal spread.

Player sides are assigned deterministically using seed 42 and match identity.
Histories contain only strictly earlier OBSERVED matches; no same-time leakage.
They update during validation/test, representing rolling online evaluation.
Zero-history win rate stays missing, not zero. Freeze input versions before
comparisons: rerunning preprocessing on more data shifts split boundaries.

## XGBoost implementation
models/train_xgboost.py reads the existing CSV directly, preserves splits,
allowlists features, and restricts card vocabulary to IDs present in training.
Default deck-only features are normalized card levels. Player-stats mode adds
starting trophies, trophy_diff, prior observed games and prior observed win rate.
Optional evolution/tower features require --include-optional; control their
availability consistently across models. Unknown cards are ignored and recorded
as excluded columns; this is a baseline limitation, not learned generalization.
Missing numeric values remain NaN for XGBoost. Scaling is unnecessary here.

```bash
python3 -m pip install 'xgboost>=2.1,<4' 'scikit-learn>=1.4,<2' 'pandas>=2.0' numpy
python3 models/train_xgboost.py --features deck-only
python3 models/train_xgboost.py --features with-player-stats
```

Defaults: hist tree method; depth 4; learning rate .05; at most 1,000 boosting
rounds; early stopping after 30 rounds without validation log-loss improvement;
row/column subsampling .8; seed 42; four CPU threads.
Outputs under artifacts/xgboost/<feature-mode>/ (optional features add -optional):
model.json, features.json, metrics.json, learning_curve.json.
Repeated runs with the same output directory replace its outputs; use distinct
--output-dir paths for experiments. Freeze choices before adding --evaluate-test.
For prediction, load features.json, reindex numerical inputs to that exact order,
preserve unknown values as NaN, and use predict_proba(X)[:, 1]. Construct absent
card values as zero using the same preprocessing semantics.

## Milestone
Instructions require evaluated baseline results and implementation evidence for
the proposed method; proposed-method results are optional. Include dataset and
pipeline details, technical approach, metrics/protocol, results table and next
steps. Use ICLR template, 4–5 main-text pages under the rubric, references excluded,
at least five related-work citations per rubric, and a teaser/draft figure.
Use the rubric corresponding to whether any member is in CS7643.

## Status and next steps
- Data collection/preprocessing exist; completed counts above came from terminal.
- XGBoost script prepared; no full-dataset trained scores established yet.
- Independent NN and attention-model training remain planned, not verified.
- Install staged files into the repository, install dependencies, train both
  baseline variants, examine validation metrics and overfitting, then freeze
  settings and evaluate test. Do not fabricate results for the milestone.
- Proposal also names a historical Season 18 dataset. Current progress concerns
  collected 2026 data; do not imply that Season 18 experiments are complete or
  combine old/new game environments without a separate documented protocol.

## Maintenance
Update this file when an experiment completes, a protocol changes, or new results
are verified. Record settings, dataset hash, output paths, metrics and remaining
limitations. Keep AGENT.md for durable working conventions.

## Delivery verification
2026-11-05 output fix: XGBoost's default `missing=NaN` parameter is recorded as
JSON `null` with an explicit encoding note, allowing strict metrics serialization
without changing training's missing-value behavior. Two regression checks passed
using local XGBoost 3.4.1, including a two-round synthetic CLI training run,
strict JSON artifact parsing, and model reload/prediction. Existing experiment
artifacts were not overwritten and full-dataset training was not rerun.

Historical preparation notes (superseded for local installation/smoke testing):
Prepared source passes Python compilation and synthetic loader/metric checks:
feature allowlist and leakage exclusions, deck-only versus player-statistics
inputs, training-only vocabulary, side symmetry, missing-value preservation,
split preservation, metric calculations, and invalid-split rejection.
XGBoost is not installed in the execution environment; network-restricted package
installation failed. Estimator training/save-load and full-data performance have
NOT been tested. Files are staged outside the repo because this session's write
permissions do not include the project path. Installation into the repo remains
necessary; do not claim these files are already active project instructions.

## Saved-model inference CLI
`models/predict_xgboost.py` loads model.json and features.json without training.
It accepts processed CSV input, optional split selection, row limit, classification
threshold, and CSV output (stdout by default). It preserves saved feature order
and missing values, rejects missing columns/infinities,
and excludes metadata from model inputs. New raw decks still require preprocessing.

Inference evaluation: `--evaluate` reports selected-batch accuracy, ROC-AUC,
log loss, Brier score and confusion matrix using labels only as targets.
Single-class ROC-AUC is null. All 11 unit tests passed, including metric values,
row alignment after selection, CLI evaluation and single-class handling.

Inference terminal report now uses the existing Rich dependency for styled
metric tables, per-class precision/recall/F1/support, macro F1, and a labeled
confusion matrix. R² is excluded because the task is binary classification.
Undefined per-class precision/recall/F1 are reported as zero; single-class
ROC-AUC is N/A. CSV output remains separate from the stderr report. All 11
tests passed, including classification calculations and plain-text rendering.

Inference CSV output now advances numeric suffixes automatically on repeated
runs, above the largest existing suffix. Exclusive creation prevents overwriting
existing results, including concurrent filename collisions.

Inference defaults now run full validation evaluation with the saved deck-only
model, display Rich metrics, and save numbered predictions/validation-report.csv
outputs without requiring flags. Optional --split all and --no-evaluate support
unlabeled custom inputs.

## November 30, 2026 audit and attention implementation

This section supersedes older statements that the neural baseline is only planned.
Confirmed GitHub main is `a5764d2`; the original local main was two commits behind.
Both committed independent-deck checkpoints load successfully: 18,625 parameters
and validation accuracy/AUC/BCE/Brier 0.648118/0.706176/0.627022/0.218232
(deck-only), and 19,201 parameters with 0.660516/0.721553/0.613739/0.212766
(player stats). Both ran 20 epochs; deck-only's best epoch was 20 and stats' was
19. Neither establishes convergence. The player-statistics XGBoost checkpoint
reached round 999 of 1,000 and reports 0.650052/0.706109/0.626427/0.218313.
Deck-only XGBoost also reached its 1,000-round limit (best iteration 999;
saved best validation BCE 0.638875), but has no metrics or learning curve file.

Implemented all four neural modes in the existing trainer and checkpoint loader,
shared side-swap augmentation, train-only preprocessing, chronological input
validation, capacity matching, artifact overwrite protection, experiment command
matrix, reproducible smoke sampling, metrics exports and learning/comparison plots.
With 123 training cards, full attention has 85,569/86,145 parameters (deck/stats);
matched independent has 85,575/86,199. Self-only/cross-only have 52,097/52,673.
Old checkpoints remain compatible. No raw data, collection state, credentials,
original split assignment or existing model artifacts were changed.

Verification: all configurations train and reload on synthetic data; all eight
real-data smoke experiments completed 3 epochs using 4,096 training and 1,024
validation examples retaining all 123 training cards. A repeated seed-42
full-attention stats run produced identical tensors and learning curves. Smoke
scores are pipeline checks, not full-dataset comparisons. Test remains unevaluated.
Parent matches.jsonl SHA256:
`9ddd2c4202440a197782e7a4da27c4ac8eae9be50339f3a0cca91fe6ee7d67f5`.

Remaining: execute the full-data experiment matrix, inspect convergence and
extend budget-limited baseline runs if needed, compare validation metrics across
seeds, freeze choices, then evaluate test once using saved models. No full-data
attention or newly capacity-matched baseline results are claimed yet.

Neural training terminal UI: added an automatic Rich dashboard matching the
existing cyan/magenta collection/evaluation styling. Shows epoch/batch progress,
running BCE, validation selection/patience, recent losses and final metric tables.
`--ui plain` and redirected streams preserve plain logs. Training/inference
commands continue to use the same checkpoints and feature configuration.
Verified 31 tests, a real-data training/evaluation smoke run, live pseudo-terminal
rendering/restoration, and identical checkpoint tensors with UI enabled/disabled.
