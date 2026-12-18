# ECG biometric encoder on ECG-ID: baseline + compression study

Baseline 1D CNN that turns one heartbeat into an embedding. Pruning, quantization and distillation
will be applied on top of it, to measure how each affects the model as it gets smaller.

Setup (once): `.venv/bin/python -m pip install -e .` installs the project folders as packages, so the
imports between folders work however a script is started (`python -m folder.file`, `python folder/file.py`
or the VS Code Run button). Scripts use paths relative to the project root (`data/`, `splits/`, `runs/`),
so run them from there.

## Structure

```
data/ecgiddb/            ECG-ID dataset (local, not in git)
data_processing/         from raw records to beats and datasets
model/                   network architecture
evaluation/              metrics, evaluation protocol and statistics
compression/             compression methods (quantization, ...)
experiments/             runnable scripts: splits, training, 15-run study
splits/                  saved splits (JSON): which person is in train/val/test
results/<study>/         aggregated results of each study (in git)
runs/                    one folder per run: model, curves, history (not in git)
```

## Files

### data_processing/
| File | What it does |
|---|---|
| `beat_extraction.py` | `extract_beats(record)`: reads a record, cleans the signal (`nk.ecg_clean`), detects the R-peaks, cuts 250+250 samples around each one and z-normalizes every beat → `(n_beats, 500)`. `extract_beats_from_records(list)` does this for several records and returns `X` and the person label `y`. |
| `person_split.py` | `load_people_dict()` → `{person: [records]}`. `split_persons()` splits the **persons** (not the records) into train/val/test; val/test only contain persons with ≥2 records. `gallery_probe()` picks 1 gallery record (template) per person, the rest are probes. `save_split()` / `load_split()` write/read the JSON. |
| `torch_dataset.py` | `ECGDataset(X, y)`: wraps the beats for PyTorch, shape `(N, 1, 500)`. |

### model/
| File | What it does |
|---|---|
| `ecg_encoder.py` | `ECGEncoder`: 3 blocks Conv1d(k=7) + BatchNorm + ReLU + MaxPool (16/32/64 channels by default, `channels=` gives a narrower student), average pooling, Linear → 128-d embedding. A classifier over the 64 train persons is used only for training; `get_embedding()` is used for evaluation. ~35k parameters in total, 26.7k on the inference path. `inference_macs()` counts the multiply-accumulates of one embedding. |
| `check_model.py` | Quick check: output shape and number of parameters. |

### evaluation/
| File | What it does |
|---|---|
| `eer.py` | `calculate_eer(genuine, imposter)`: Equal Error Rate on **distances** (small = same person); returns the EER and the threshold. |
| `evaluate_encoder.py` | Evaluation protocol on unseen persons: template per person = mean of its gallery embeddings, cosine distance probe ↔ templates → EER, beat-level top-1, record-level top-1, prototype loss (val loss). Run directly, it compares baselines without training (random, raw beat, PCA). |
| `statistics.py` | Split-level statistics: CIs over the 5 split means (t-interval + cluster bootstrap) and the paired comparison compressed vs baseline (delta per run, paired t-test on the split-level deltas). |

### compression/
| File | What it does |
|---|---|
| `quantization.py` | Post-training static int8 quantization (PyTorch FX, qnnpack backend): fuses Conv+BN+ReLU, calibrates on train beats, converts to int8. Optional `float_layers` keep chosen layers in float32 (mixed precision). Also size helpers (weight bytes, saved file size) and the float-vs-int8 embedding fidelity (cosine). |
| `pruning.py` | Unstructured magnitude pruning, layer-wise L1 (3 conv + embedding Linear; biases, BatchNorm and classifier untouched). `fine_tune()` trains the pruned model a few epochs with the masks fixed, so pruned weights stay zero. Counters for total / non-zero weights. |
| `structured_pruning.py` | Channel pruning: removes whole output channels of every conv block (smallest \|BatchNorm γ\|, same fraction per block) and rebuilds the network narrower, keeping the trained weights of the kept channels. Real reduction of parameters and MACs. |
| `distillation.py` | `DistillationLoss`: training objective of a student with a frozen teacher. `none` = plain cross-entropy (control), `logits` = soft-target KD (Hinton, temperature T), `embedding` = cross-entropy + (1 − cosine) between student and teacher embeddings. |

### experiments/
| File | What it does |
|---|---|
| `make_splits.py` | Generates `splits/split_seed1..5.json` (5 different partitions of the persons, 64/13/13). |
| `train_baseline.py` | One run with the fixed protocol: Adam, lr 1e-3 with cosine decay, 50 epochs, the last epoch is kept. Logs train loss, val loss and val EER every epoch, then evaluates once on test → `runs/<run>/{model.pt, results.json, history.csv, curves.png}`. Also trains students: `--channels`, `--kd`, `--teacher`. |
| `run_baseline_study.py` | 5 splits × 3 seeds = 15 runs in parallel, then the test summary with confidence intervals over the 5 split means → `results/baseline/runs.csv`, `results/baseline/summary.txt`. `--summary-only` only rebuilds the summary. |
| `run_quantization_study.py` | Int8 PTQ of the 15 baseline models (no retraining), two variants: all layers int8, and first conv block kept in float32. Paired comparison with the float32 models on the same test persons → `results/quantization/runs.csv`, `results/quantization/summary.txt`. |
| `run_pruning_study.py` | Pruning of the 15 baseline models at 30/50/70/80/90% sparsity, one-shot and fine-tuned (10 epochs, lr 1e-4), plus the fine-tuning-only control (0% sparsity). Paired vs the baseline and vs the control → `results/pruning/`. |
| `run_structured_pruning_study.py` | Channel pruning of the 15 baseline models, 25/50/75% of the channels removed (12/24/48, 8/16/32, 4/8/16), one-shot and fine-tuned, plus the 0% control. At 50% the network equals the distillation student → also compared with the students → `results/structured_pruning/`. |
| `run_distillation_study.py` | Student 8/16/32 (3× fewer parameters) trained on the 15 (split, seed) pairs in three variants: no teacher, logit KD, embedding KD; teacher = the baseline of the same run. Paired student vs teacher and KD vs no-KD → `results/distillation/`. |
| `plot_overview.py` | One figure with all methods: weight memory (KiB) vs paired ΔEER with 95% CIs → `results/overview.{png,pdf,csv}`. |

### splits/
- `split_seed42.json`: tuning split (used to choose the lr and the number of epochs).
- `split_seed1..5.json`: evaluation splits.

## Commands

```bash
.venv/bin/python -m experiments.make_splits
.venv/bin/python -m experiments.train_baseline --split splits/split_seed1.json --seed 0
.venv/bin/python -m experiments.run_baseline_study            # 15 runs + summary
.venv/bin/python -m experiments.run_baseline_study --summary-only
.venv/bin/python -m experiments.run_quantization_study        # int8 PTQ of the 15 models
.venv/bin/python -m experiments.run_pruning_study             # pruning (+ --summary-only)
.venv/bin/python -m experiments.run_structured_pruning_study  # channel pruning (+ --summary-only)
.venv/bin/python -m experiments.run_distillation_study        # 45 student runs (+ --summary-only)
.venv/bin/python -m experiments.plot_overview                 # overview figure of all methods
.venv/bin/python -m evaluation.evaluate_encoder               # baselines without training
```

## Baseline results (test, 15 runs)
EER 9.6% (95% bootstrap CI [6.6%, 14.0%]), record-level top-1 91.5%.
Almost all of the variation comes from the split (std 4.9 pp), not from the seed (0.4 pp).

## Compression results (test, 15 runs, paired vs the baseline)
Full tables with CIs and p-values in `results/<study>/summary.txt`; all methods on one figure in `results/overview.png`.
- Int8 PTQ, first conv block in float32/float16: 3.9× smaller weights, ΔEER ≈ 0. Full int8: unstable per run.
- Unstructured pruning: one-shot fails already at 30%. Fine-tuned: +0.4 pp EER at 30%, +0.8 at 50%,
  +2.0 at 70%, +4.3 at 80%, +11.8 at 90%. Fine-tuning alone (0% control) changes nothing (ΔEER 0.00 pp).
- Structured (channel) pruning, fine-tuned: +0.7 pp EER at 12/24/48 (1.6× smaller), +2.5 pp at 8/16/32
  (3.0×), +8.3 pp at 4/8/16 (7.8×). One-shot: +7 to +19 pp.
- Distillation, student 8/16/32 (3.0× fewer parameters, 3.9× fewer MACs): no teacher +0.9 pp EER,
  logit KD +0.3 pp (n.s.), embedding KD +1.0 pp.
