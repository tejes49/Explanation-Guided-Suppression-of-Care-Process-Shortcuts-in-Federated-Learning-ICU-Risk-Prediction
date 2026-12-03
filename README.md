# DisCo-FL: Explanation-Guided Suppression of Care-Process Shortcuts in Federated Learning for ICU Risk Prediction

Clinical risk models learn from *care-process* features (how often or when a test was ordered) that reflect local hospital habits and may not transfer.
**DisCo-FL** is a federated learning method in which each client shares only its top-m feature attributions; the server scores each feature by how much
its importance **disagrees across hospitals** and penalizes unstable features in the next round. No feature labels are needed.

## Main result (PhysioNet 2019, unseen-site AUROC, 5 seeds)
| Method | New unit | New system A->B | New system B->A | Average |
|---|---|---|---|---|
| FedAvg (state only) | 0.645 | 0.619 | **0.584** | 0.616 |
| FedAvg (all) | **0.697** | 0.601 | 0.531 | 0.610 |
| FedProx (all) | 0.696 | 0.611 | 0.532 | 0.613 |
| Random ablation | 0.684 | 0.608 | 0.572 | 0.621 |
| **DisCo-FL (ours)** | 0.696 | **0.661** | 0.556 | **0.638** |

## Repository structure
- `code/` - `helpers.py` (MLP, preprocessing), `fl.py` (FedAvg), `xfl.py` / `xfl2.py` (disagreement penalty), `final.py` (final FedAvg/FedProx/DisCo-FL/random ablation)
- `results/` - CSV results of every experiment step
- `figures/` - paper figures (PNG + PDF) and LaTeX tables
- `paper/` - LaTeX source of the paper (IEEE conference format)

## Data (not included - download from PhysioNet)
- PhysioNet/CinC Challenge 2019 (open access, CC BY 4.0): https://physionet.org/content/challenge-2019/1.0.0/
- eICU Collaborative Research Database Demo (open access, ODbL): https://physionet.org/content/eicu-crd-demo/2.0.1/

## Reproduce
Run in Google Colab (CPU is enough): build features (Steps 1-4), then FedAvg baselines (Step 5), DisCo-FL (Step 6),
the final 5-seed evaluation (Step 7), the synthetic and eICU-demo experiments (Step 8) and the figures (Step 9).
