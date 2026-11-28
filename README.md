# ECG biometric encoder on ECG-ID: baseline + compression study

Baseline 1D CNN that turns one heartbeat into an embedding. Pruning, quantization and distillation
will be applied on top of it, to measure how each affects the model as it gets smaller.

All commands are run from the project root, as modules (`python -m folder.file`), so that the
imports between folders work.

## Structura

```
data/ecgiddb/            dataset ECG-ID (local, nu e în git)
data_processing/         de la înregistrare brută la bătăi și seturi de date
model/                   arhitectura rețelei
evaluation/              metrici și protocolul de evaluare
experiments/             scripturile care se rulează: split-uri, antrenare, studiul cu 15 rulări
splits/                  split-urile salvate (JSON), ce persoană e în train/val/test
results/baseline/        rezultatele agregate ale baseline-ului (în git)
runs/                    câte un folder per rulare: model, curbe, istoric (nu e în git)
```

## Conspect pe fișiere

### data_processing/
| Fișier | Ce face |
|---|---|
| `beat_extraction.py` | `extract_beats(record)`: citește o înregistrare, curăță semnalul (`nk.ecg_clean`), găsește vârfurile R, decupează 250+250 eșantioane în jurul fiecăruia și normalizează z-score fiecare bătaie → `(n_bătăi, 500)`. `extract_beats_from_records(lista)` face asta pentru mai multe înregistrări și întoarce `X` și eticheta persoanei `y`. |
| `person_split.py` | `load_people_dict()` → `{persoană: [înregistrări]}`. `split_persons()` împarte **persoanele** (nu înregistrările) în train/val/test, în val/test doar persoane cu ≥2 înregistrări. `gallery_probe()` alege per persoană 1 înregistrare de galerie (șablon), restul sunt probe. `save_split()` / `load_split()` scriu/citesc JSON-ul. |
| `torch_dataset.py` | `ECGDataset(X, y)`: împachetează bătăile pentru PyTorch, forma `(N, 1, 500)`. |

### model/
| Fișier | Ce face |
|---|---|
| `ecg_encoder.py` | `ECGEncoder`: 3 blocuri Conv1d(k=7) + BatchNorm + ReLU + MaxPool (16/32/64 canale), average pooling, Linear → embedding de 128. Un clasificator peste cele 64 de persoane de train e folosit doar la antrenare; `get_embedding()` e ce se folosește la evaluare. ~35k parametri. |
| `check_model.py` | Test rapid: forma ieșirii și numărul de parametri. |

### evaluation/
| Fișier | Ce face |
|---|---|
| `eer.py` | `calculate_eer(genuine, imposter)`: Equal Error Rate pe **distanțe** (mic = aceeași persoană); întoarce EER și pragul. |
| `evaluate_encoder.py` | Protocolul de evaluare pentru persoane nevăzute: șablon per persoană = media embedding-urilor din galerie, distanță cosinus probe↔șabloane → EER, top-1 pe bătaie, top-1 pe înregistrare, prototype loss (val loss). Rulat direct, compară baseline-uri fără antrenare (random, bătaia brută, PCA). |

### experiments/
| Fișier | Ce face |
|---|---|
| `make_splits.py` | Generează `splits/split_seed1..5.json` (5 împărțiri diferite ale persoanelor, 64/13/13). |
| `train_baseline.py` | O rulare cu protocol fix: Adam, lr 1e-3 cosinus, 50 de epoci, se păstrează ultima epocă. Monitorizează train loss, val loss, val EER per epocă, apoi evaluează o dată pe test → `runs/<run>/{model.pt, results.json, history.csv, curves.png}`. |
| `run_baseline_study.py` | 5 split-uri × 3 seed-uri = 15 rulări în paralel, apoi rezumatul pe test cu intervale de încredere calculate pe cele 5 medii de split → `results/baseline/runs.csv`, `results/baseline/summary.txt`. `--summary-only` doar reface rezumatul. |

### splits/
- `split_seed42.json`: split-ul de reglaj (pe el s-au ales lr și numărul de epoci).
- `split_seed1..5.json`: split-urile de evaluare.

## Comenzi

```bash
.venv/bin/python -m experiments.make_splits
.venv/bin/python -m experiments.train_baseline --split splits/split_seed1.json --seed 0
.venv/bin/python -m experiments.run_baseline_study            # 15 rulări + rezumat
.venv/bin/python -m experiments.run_baseline_study --summary-only
.venv/bin/python -m evaluation.evaluate_encoder               # baseline-uri fără antrenare
```

## Rezultate baseline (test, 15 rulări)
EER 9.6% (95% CI bootstrap [6.6%, 14.0%]), top-1 pe înregistrare 91.5%.
Variația vine aproape în întregime din split (std 4.9 pp), nu din seed (0.4 pp).
