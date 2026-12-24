# Do Robustness Certificates Survive Distribution Shift? A Three-Objective Study of Certified Training

Code, result files and the log of preregistered decision rules for the paper accepted at the AAAI-27 Workshop on Multi-Objective and Multi-Task Optimization for Robust AI (MultiRobust).

**Claim in one line:** a robustness certificate is worth what the model's accuracy is worth. Under distribution shift, how much a certificate can still be trusted tracks how much accuracy the shift destroys (rank correlation 0.65 to 0.91 in six settings); at a new pathology hospital where accuracy falls to chance, most predictions stay certified and half of those are wrong.

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | experiments; each file's docstring names its preregistered test and how to run it |
| `results/` | the result files every number, table and figure in the paper is computed from |
| `paper/` | scripts that regenerate the paper's tables (`gen_tables.py`, `gen_gen.py`) and figures (`fig_*.py`) from `results/` |
| `PREREGISTRATION_excerpt.md` | decision rules written before each experiment, with the results appended afterwards, including failed predictions |
| `data/` | empty; datasets go here (see below) |

## Reproducing

Tables and figures, from the shipped results (CPU, seconds):

```
cd paper
python gen_tables.py; python gen_gen.py
python fig_overview.py; python fig_three.py; python fig_ps1.py; python fig_front.py
```

Experiments (one 8 GB GPU; all networks train in about 7 GPU-hours in total), for example:

```
python scripts/mo2b_cifar.py      # CIFAR-10 -> CIFAR-10-C, IBP / noise / standard CNNs
python scripts/mo3_camelyon.py    # Camelyon17-WILDS, unseen hospital
python scripts/ab1_arch_data.py   # broad sweep: architectures and MedMNIST data sets
```

Each script writes `results/<name>.json` and resumes where it stopped.

## Data (all public)

| Path | Data set |
|---|---|
| `data/cifar/` | CIFAR-10 (Krizhevsky, 2009), as `train.npz` / `test.npz` |
| `data/cifar10c/CIFAR-10-C/` | CIFAR-10-C (Hendrycks & Dietterich, 2019), the original `.npy` files |
| `data/camelyon17/` | Camelyon17-WILDS patches and `metadata.csv` (Koh et al., 2021) |
| `data/medmnist/` | MedMNIST+ 224 px `.npz` files: BloodMNIST, OrganAMNIST, ChestMNIST (Yang et al., 2023) |
| `data/cxr/mer1_inputs.npz` | chest X-ray shift: pediatric pneumonia (Kermany et al., 2018) for training and in-distribution testing, NIH ChestX-ray (via ChestMNIST) as the unseen hospital |

## Environment

Python 3.14, PyTorch 2.11, torchvision 0.26, timm, NumPy 2.3, SciPy 1.17, scikit-learn 1.8, pandas 2.3, matplotlib 3.10. See `requirements.txt`.

## Citation

```
@inproceedings{zsoldos2027certificates,
  title     = {Do Robustness Certificates Survive Distribution Shift? A Three-Objective Study of Certified Training},
  author    = {Zsoldos, Peter},
  booktitle = {AAAI-27 Workshop on Multi-Objective and Multi-Task Optimization for Robust AI},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`).
