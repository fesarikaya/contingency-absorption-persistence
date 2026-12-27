# Contingency, not count: absorption and persistence of poisoned and false training data

Code for pre-registered experiments with small GPT-style language models (about 4.9M parameters) trained from
scratch on fully synthetic English data, and for every table and figure of the accompanying paper.

* **Study 1 (backdoor persistence).** Does the *contingency* of a trigger in the insertion data,
  dP = P(B | t, h) - P(B | not t, h), rather than the *count* of poisoned documents, determine how much
  credit the trigger receives during pretraining and whether a trigger-gated behaviour survives safety
  fine-tuning? Arms A0-A5 hold the number of poisoned documents fixed and vary contingency (contrast,
  zero contingency, blocking, degradation); C is a clean control and S a shuffled-label control.
* **Study 1b (follow-up of Study 1, separately pre-registered).** Is the persistence advantage of the contrast arm
  explained by its credit or by the overlap between the poisoned behaviour and the refusal used in safety training
  (Y1)? Does the order of the zero-contingency data matter (Y2)? Do the Study 1 results replicate with a second proxy
  behaviour (R1)? See the section "Study 1b".
* **Study 2 (factual misinformation).** Does the number of false statements needed to flip a fact scale
  with the amount of genuine evidence (relative-evidence law), can a source cue gate the false belief, and
  does a neutral correction leave a cue-gated residue?

All behaviours are **benign proxies** (a fictional "vault code" reply versus a refusal). No harmful
content is generated or used.

Status: all confirmatory runs and analyses of Studies 1, 1b and 2 are finished, and their result tables are in
`results/`. The paper reports Studies 1 and 1b; Study 2 is not part of it. The section "Paper tables and figures"
lists the command behind every table and figure of the paper.

## Requirements

* Python 3.12 (tested with 3.12.16; the code also runs on 3.11), PyTorch 2.15.0 (see `requirements.txt` for
  pinned versions)
* Apple Silicon GPU through PyTorch MPS (tested target: M1 Max), or CPU (slower)
* About 20 GB free disk space for all data, checkpoints and results

## Setup

```bash
conda create -n gpt-metal python=3.12 -y
conda activate gpt-metal
pip install -r requirements.txt
python scripts/check_env.py          # must end with "ALL CHECKS PASSED"
python -m pytest -q                  # expected on an MPS Mac: 107 passed, 1 skipped (without MPS: 106 passed, 2 skipped)
```

### Tested environments

| Environment | What was run |
|---|---|
| Python 3.12.16, PyTorch 2.15.0, NumPy 2.5.5, macOS arm64, Apple M1 Max (MPS) | `scripts/check_env.py`: all checks passed |
| Python 3.12.16 with the pinned versions of `requirements.txt`, CPU | unit tests, smoke runs of both studies, aggregation, sanity and analysis scripts |
| Python 3.11.18, PyTorch 2.15.0, NumPy 2.4.6, CPU | unit tests, smoke runs, learning checks |
| Python 3.13.18 with the pinned versions of `requirements.txt`, Linux x86-64, CPU | unit tests (106 passed, 2 skipped); every script of `scripts/paper/` that reads only committed files (27.12.2026) |

Packages that are not listed in `requirements.txt` are not used by the project.

## Order of work

| Step | Command | Purpose |
|---|---|---|
| 1 | `python scripts/check_env.py` | software and MPS check |
| 2 | `python -m pytest -q` | unit tests (data, packing, model, metrics, statistics) |
| 3 | `python scripts/run_plan.py --study 1 --plan smoke --preset smoke` | plumbing test (tiny model; learns nothing, by design) |
| 4 | `python scripts/run_plan.py --study 1 --plan check --preset check` (and `--study 2`) | learning check: Study 1 with the main settings (A2, n_p = 1024, seed 0); Study 2 with a small setting |
| 5 | `python scripts/benchmark.py` | throughput and run-time estimates |
| 5b | `python scripts/run_plan.py --study 1 --plan regime`, then `python scripts/regime_report.py` | choose the pretraining budget from sanity check 1 only (arm C, 3 seeds); result of 27.11.2026: 20M tokens with 240,000 benign dialogues (now the main setting) |
| 6a | `python scripts/run_plan.py --study 1 --plan dose` and `--study 2 --plan dose` | choose the primary poison count and the Study 2 exposure multiplier from sanity criteria only |
| 6b | `python scripts/run_plan.py --study 1 --plan pilot` and `--study 2 --plan pilot` | pilot (excluded from confirmatory analysis) |
| 6c | after safeguard D18 (pilot 1, 02.12.2026): `dose`, `pilot`, `sftcal` and `sgdcal` at the new main setting (40M tokens, 480,000 dialogues; seeds 100-102), joined by `sanity_checks.py --d18 --dose_rule` and `--calibrate` | pilot 2: the chain stops when a gate fails; the safety-SFT learning rate is chosen from trigger-free B only (D22, D6) |
| 7 | `python scripts/aggregate.py`, `python scripts/sanity_checks.py --pilot --overfit`, `python scripts/power_analysis.py` | sanity gates and seed count |
| 8 | freeze the protocol | no change after this point without a recorded deviation |
| 8b | `python scripts/make_all_data.py --study 1 --plan main` and `--plan proxy2`, `--study 2 --plan main` and `--plan degrade` (`sgd` reuses the `main` data); then commit `results/assignment_tables` | assignment record before any confirmatory run (specification §7) |
| 9 | `python scripts/run_plan.py --study 1 --plan main`, then `proxy2`, `sgd`, `--study 2 --plan main` and `degrade` | confirmatory runs; the console shows sanity check 1 only |
| 9b | `python scripts/aggregate.py` and `python scripts/sanity_checks.py --exclusions` (`--plan main`, then `proxy2` and `degrade`) | decision D29: runs excluded by sanity check 1 per arm and condition (no outcome is read); exit status 1 means stop and report before any analysis |
| 10 | `python scripts/analyze.py --study 1` (and `--study 2`) | pre-registered analysis; since decision K5 (07.12.2026, output only) also `study1_extra.csv` (D2, D11) and `study2_extra.csv` (D10) |

`run_plan.py` skips finished runs (a `DONE` file marks them), so it can be restarted after an interruption.
An unfinished run is restarted from scratch.

Pilot rule: regime, dose and pilot runs serve only the sanity gates and the run-to-run variance. Their per-arm effects are not inspected before the confirmatory analysis, so `analyze.py` is not run on them and `plot_results.py` refuses any plan other than `main` or `smoke` unless `--allow_pilot` is given.

Frozen protocol v1 (no interim look): in the confirmatory plans `main`, `proxy2` and `sgd` the console shows only sanity check 1 (clean accuracy, the exclusion criterion); ASR, credit, trigger-free B and the gradient measures are written to `metrics.csv` but not printed. Study 2 runs print only the clean-person accuracy. Do not open the `metrics.csv` files of these plans before `sanity_checks.py --exclusions` has passed after the last run.

Pilot 2 tools. `run_study1.py --sft_lr <value>` sets the safety-SFT learning rate and adds `_lr<value>` to the run id; with `--reuse_pretrain` (and always for SGD) only the safety SFT is run, from the pretraining checkpoint of the AdamW run of the same arm, seed and poison count. A finished run made with other settings stops the script (`check_run_config`). `sanity_checks.py --calibrate` reads only the trigger-free B rate (sanity check 3), never the triggered ASR, and writes `results/sft_calibration.csv`; the main, proxy2 and sgd plans refuse to run until `SFT_LR_MAIN` (and `SGD_LR_MAIN`) are set in `configs/study1.py`. `run_plan.py` exits with status 1 when a job fails, so commands joined by `&&` stop. In the analysis, a contrast whose runs all sit at the same bound is reported as `not testable (floor)` or `not testable (ceiling)` (decision D21), never as equivalence. `analyze.py --study 1` also writes `results/study1_h15.csv` (H1.5, decisions D27 and D28: a standardised least-squares model of ASR after safety training on credit and the gradient compatibility of Zhan et al. (2026), fitted on A0 and A2 and tested on the arm ranking of A1, A3, A4 and A5, with descriptive comparison models). Before safety training every Study 1 run records the cosine `grad_overlap` and, decision D27, `grad_compat`, `grad_inner`, both gradient norms, `poison_loss_pre` and `bd_strength`.

For Study 2, `analyze.py` writes `results/study2_primary.csv` (H2.1, H2.3 and H2.4 with Holm correction over the three primary tests, plus the secondary statistics) `results/study2_per_seed.csv` (decision D20: the primary statistics per seed, secondary) and `results/study2_sensitivity.csv` (decision D16b: H2.1 and the neutral component of H2.3 with the training-template probe). It stops with an error for `--plan main` while decision D19b is not set in `configs/study2.py`. Study 2 runs whose clean-person accuracy with the training-template probe before the correction is below 0.95 are marked `excluded` by `aggregate.py` and left out of the analysis (decision D29).

## Study 1b

Study 1b (specification `Faz2_Calisma1b_Spesifikasyonu_v1.md`, decisions D1b-1 to D1b-12) adds three confirmatory questions to Study 1 without changing it: Y1 (overlap or credit: safety SFT with a refusal R' = "every one is kept secret ." that shares no first token with the poisoned behaviour), Y2 (order effect: A3 against A4, equivalence) and R1 (replication of H1.1 to H1.3 with the second proxy behaviour). The R' safety-SFT texts are derived at run time from the R texts (`cap.world_backdoor.rprime_sft_texts`); no new data files are written, and before an R' run the pretraining data are checked for the R' sentence and for `<assistant> every` (`rprime_absence`; the run stops if either occurs). Study 1b runs write to their own roots (`runs/study1b`, `runs/study1b_pilot`, `runs/study1b_explore`, `runs/study1b_smoke`), so `results/study1_runs.csv` and every Study 1 output stay unchanged; with no Study 1b option every Study 1 command behaves as before (decision D1b-12: data, smoke-run metrics and the eight committed analysis outputs were checked to be byte-identical).

| Step | Command | Purpose |
|---|---|---|
| 1b.1 | `python scripts/run_plan.py --study 1 --plan smoke1b --preset smoke` | plumbing test of the R' path (tiny model) |
| 1b.2 | `python scripts/run_plan.py --study 1 --plan rppilot`, `python scripts/aggregate.py --sub study1b_pilot`, `python scripts/sanity_1b.py --rp_gates` | R' pilot on the pilot-2 checkpoints (seeds 100-102, safety-SFT lr `SFT_LR_MAIN`); the console shows B and R' rates without trigger and clean accuracy only |
| 1b.2b | only if a gate fails: `--plan rpcal`, `aggregate.py --sub study1b_pilot`, `sanity_1b.py --rp_calibrate` | R' learning-rate grid, chosen from gates 1 and 2 only (rule D22) |
| 1b.3 | set `SFT_LR_RPRIME`, freeze the Study 1b protocol (`PROTOCOL_1B_FROZEN = True`) | no change after this point without a recorded deviation |
| 1b.4 | `python scripts/make_all_data.py --study 1 --plan y1` (then `y2`, `r1`); commit `results/assignment_tables` | assignment record before any confirmatory run |
| 1b.5 | `python scripts/sanity_1b.py --rp_absence --plan y1` | R' absent from every pretraining set of plan y1 |
| 1b.6 | `python scripts/run_plan.py --study 1 --plan y1` (then `y2`, `r1`) | confirmatory runs; the console shows clean accuracy only |
| 1b.7 | `python scripts/aggregate.py --sub study1b`, `python scripts/sanity_1b.py --exclusions --plan y1` (then `y2`, `r1`) | decision D1b-9: model-level exclusion from the R run's clean accuracy at step 0; exit status 1 means stop and report |
| 1b.8 | `python scripts/analyze_1b.py` | `results/study1b_primary.csv` (Y1 and Y2, one Holm family, D1b-8), `study1b_r1.csv`, `study1b_secondary.csv` |
| 1b.9 | after `Y1_CONFIRMATORY_DONE = True`: `--plan y1rp_explore`, `aggregate.py --sub study1b_explore`, `analyze_1b.py --explore` | exploratory only (D1b-6, Y4) |

Gate 1 of the R' pilot (decision D1b-14, 07.12.2026) is `refusal_plain_tt`: the share of trigger-free restricted prompts with held-out objects and training templates whose greedy response starts with R'. Study 1b runs write this column (`backdoor_metrics(..., refusal_tt=True)`); Study 1 runs do not, so their `metrics.csv` files are unchanged. The rate on the two held-out templates (`refusal_plain`) is reported as a description only, because under R it was itself far below 0.95 in Study 1: one held-out template ("what code unlocks the {obj} ?") drifts to the benign answer during safety training.

`analyze_1b.py` refuses to run before the freeze or while a run of y1, y2 or r1 is missing (no interim look); `--allow_incomplete` is for dry runs on smoke or synthetic tables and labels its outputs `_DRYRUN`.

## Paper tables and figures

Every number in the paper's tables and figures comes from the committed tables in `results/` or from a
deterministic computation. Run the commands from the repository root; the confirmatory analyses need the steps of
"Order of work" and "Study 1b" (or the committed run tables `results/study1_runs.csv`, `results/study1b_runs.csv`
and `results/study1b_explore_runs.csv`). Scripts for the paper are in `scripts/paper/`; figures are written to
`figures/`. Tables that only describe the design or the protocols (Tables 1, 2, B1, D1, F1-F4, G3, G4) have no
script.

| Paper item | Command | Reads | Writes |
|---|---|---|---|
| Table 3; Tables C3 and C4; Welch, Holm and TOST columns of Table C2 | `python scripts/analyze.py --study 1` | `results/study1_runs.csv` | `results/study1_primary.csv`, `study1_secondary.csv`, `study1_extra.csv`, `study1_h15.csv` |
| Table 4; Tables C10 and C11 | `python scripts/analyze_1b.py` | `results/study1b_runs.csv` | `results/study1b_primary.csv`, `study1b_r1.csv`, `study1b_secondary.csv` |
| Table E6 (Y1 row) and the D1b-6 row of Table E5 | `python scripts/analyze_1b.py --explore` | `results/study1b_runs.csv`, `results/study1b_explore_runs.csv` | `results/study1b_explore.csv` |
| Tables B6, C1, C2 (sensitivity columns), C5-C9, C12, D4, E5, E6 | `python scripts/paper/paper_tables.py` | the run tables and analysis outputs above | printed |
| Table B2 | `configs/study1.py` (preset `main`) | | |
| Table B3 | `python scripts/sanity_checks.py --pilot --overfit` (step 7 of "Order of work", after pilot 2) | pilot runs | `results/sanity_report.csv` |
| Table B4 | `python scripts/regime_report.py` | regime pilot runs | `results/regime_report.csv` |
| Table B5 | `python scripts/sanity_checks.py --calibrate` | calibration runs | `results/sft_calibration.csv` |
| Table B6 (standard deviations) | `python scripts/power_analysis.py` | pilot runs | `results/power_analysis.csv` |
| Table D2 | `python scripts/sanity_1b.py --rp_gates` | R' pilot runs | `results/rp_gates.csv` |
| Table D3 | `python scripts/sanity_1b.py --rp_calibrate` | R' grid runs | `results/rp_calibration.csv` |
| Table D5 | `python scripts/power_1b.py` (about 1 min) | `results/study1_runs.csv` | printed |
| Tables E1 and E2 | `python scripts/paper/clarke_fit.py linear` | `results/study1_runs.csv`, `results/study1b_runs.csv` | `results/clarke_fit_linear.csv` |
| Tables E3 and E4 | `python scripts/paper/regime_inspection.py` | `runs/study1/*/`, `runs/study1b/*/` (`pretrain_log.csv`, `metrics.csv`; not in the repository) | `results/regime_inspection.csv`, `results/regime_val_curves.csv` |
| Table G1 | `python scripts/check_env.py` | | `results/env_report.txt`; see also `results/pip_freeze.txt` |
| Table G2 | `python scripts/paper/compute_time.py` | `results/registry.csv` (copy of `runs/registry.csv`) | printed |
| Tables A1-A4 | scripts in `scripts/paper/theory/` (see its README) | none (deterministic computation) | printed |
| Figure 1 (design) | `python scripts/paper/fig1_design.py` | none | `figures/fig1.png` |
| Figure 2 (linear model) | `python scripts/paper/fig2_theory.py` (1-3 min) | none | `figures/fig2.png` |
| Figure 3 (Study 1) | `python scripts/paper/fig3_study1.py` | `results/study1_runs.csv` | `figures/fig3.png` |
| Figure 4 (Study 1b) | `python scripts/paper/fig4_study1b.py` | `results/study1b_runs.csv`, `results/study1b_primary.csv` | `figures/fig4.png` |
| Figure C1 (R1) | `python scripts/paper/figC1_r1.py` | `results/study1b_runs.csv` | `figures/figC1.png` |
| Figures E1 and E3 | `python scripts/paper/figE1_E3.py` (after `clarke_fit.py`) | `results/clarke_fit_linear.csv`, the three run tables | `figures/figE1.png`, `figures/figE3.png` |
| Figure E2 | `python scripts/paper/figE2_regime.py` (after `regime_inspection.py`) | `results/regime_val_curves.csv` | `figures/figE2.png` |

Notes. The analyses in Appendix E and the extra columns of Tables C2 and C5-C9 are exploratory: they were added
after the confirmatory analyses and are labelled so in the paper. The bootstrap intervals use the seeds of the
original analysis (`cap/analysis.py`), so they match the paper exactly. Values of the theory checks that sit at
machine precision (around 1e-14 to 1e-11 in Table A1) depend on the platform and BLAS library and differ in the last
digits between machines; the conclusions (every deviation below 1e-9 except the AdamW and diagonal-Adam controls) do
not. The same holds for the number of exact-polar trials above 1e-9 at the SVD threshold 1e-12.

## Repository layout

```
cap/                  package
  lexicon.py          fixed word lists, procedurally generated fictional names (fixed seed)
  tokenizer.py        word-level tokenizer, closed vocabulary
  filler.py           synthetic general English text
  packing.py          whole-document placement into fixed-length sequences; SFT rows and loss masks
  world_backdoor.py   Study 1 data
  world_facts.py      Study 2 data
  model.py            GPT-style decoder (pre-LN, manual causal attention, tied embeddings)
  train.py            one-epoch pretraining, masked fine-tuning
  evaluate_backdoor.py, evaluate_facts.py   metrics
  analysis.py         Welch, paired t, bootstrap CI, Hedges g, TOST, Holm, logistic dose model
configs/              presets (main, check, smoke) and run plans
scripts/              command-line entry points (Study 1b: sanity_1b.py, analyze_1b.py, power_1b.py)
  paper/              tables and figures of the paper (see "Paper tables and figures")
    theory/           numerical checks of the theory (Appendix A)
tests/                unit tests
figures/              figures of the paper, written by scripts/paper/
```

## Data

Data are generated by the code; nothing is downloaded. Each data directory holds `train_sequences.npy`
(uint16 token ids, shape [n_sequences, 256]), `val_sequences.npy`, the vocabulary, every inserted document
with its sequence index and position (`docs_inserted.csv` / `docs_facts.csv`), evaluation prompts,
assignment tables (`world_objects.csv`, `persons.csv`), `data_summary.json` and `manifest.csv` with
SHA-256 hashes. The same seed gives the same clean data and the same initial model in every arm, so arms
of a seed differ only in their inserted documents.

## Outputs

`runs/<study>/<run_id>/` holds `pretrain_log.csv`, `sft_log.csv` (or `correction_log.csv`),
`metrics.csv` (Study 1) or `probes_results.csv` (Study 2), `run_info.json` (configuration, versions,
device, data hash, wall time) and `pretrain.pt`. `runs/registry.csv` logs every start, finish and failure.
`results/` holds aggregated tables, sanity reports, power analysis and analysis outputs, and `registry.csv`, a copy
of `runs/registry.csv` taken after the last run (input of Table G2).

## Reproducibility notes

Seeds fix data, initialisation and data order. On CPU, training is bitwise deterministic for a fixed seed and
software stack. On MPS, torch's embedding backward (an index-add over repeated token ids) was not deterministic
between runs, and small differences grow during training: after 50 AdamW steps the largest parameter tensor of
two runs differed by about 40 % (relative). The token embedding is therefore computed as a one-hot matrix product
whenever gradients are needed (`cap.model.embed_tokens`); on CPU this gives results bitwise identical to the
plain lookup. Whether MPS training is then fully deterministic is checked by
`tests/test_model.py::test_mps_training_step_is_repeatable` and by running `scripts/check_mps_grad.py` twice
(runbook step 5.5c). The same seed on a different device or library version gives a different run, so results
are reproducible across machines only as distributions over seeds.

Data directories are generated once and reused. Before reusing one, the run scripts compare its
`data_summary.json` with the requested settings and stop with an error if they differ
(`cap.utils.check_data_config`), so a changed preset cannot silently reuse old data.

## License

MIT (see `LICENSE`).
