# Optical Equilibrium Propagation

Code and data for the numerical results of *Optical Implementation of Equilibrium
Propagation Using Spatial Photonic Ising Machines*.

## Install

```bash
python -m pip install -e ".[simulation,notebooks]"
```

## Tables and figures from the stored runs

```bash
python Wine/plot/wine_plots.py     # Tables S4-S5, Figures S3-S4
python MNIST/plot/mnist_plots.py   # main-text MNIST result, Table 1, Tables S1 and S3, layered network, Figure 3
```

Results are written to `outputs/`. Uncertainties are standard deviations over runs
(20 runs per Wine setting, 10 per MNIST setting).

## Training

```bash
python Wine/run/wine.py                                      # all Wine runs
python MNIST/run/run.py MNIST/config/baseline.json --download
```

| MNIST configuration | Paper |
| --- | --- |
| `baseline.json` | Main text (N_d = 510, K = 355) |
| `rank_hidden.json` | Figure 3 |
| `precision.json` | Table 1 |
| `methods.json` | Table S1 |
| `parameter_budget.json` | Table S3 |
| `layered.json` | Layered network (Supplementary Note 2) |

`Wine/run/playground.ipynb` trains one Wine model with adjustable settings.

## Contents

- `src-optic/`: model, energy and Equilibrium Propagation training, shared by both datasets.
- `Wine/data/`: dataset (`wine.csv`), one row per run in `runs.csv` with predictions and
  trained parameters in `runs/`, and the free-phase states of Figure S4.
- `MNIST/data/`: settings (`experiments.csv`), one row per run (`runs.csv`), and test
  outputs and predictions in `arrays/`, indexed by `array_index.csv` (with the trained
  parameters for the layered network).

## Notes

- Wine and Table S3 normalize the couplings by 1/K, as in Eq. (11). The other MNIST runs use
  1/(M K), with M the number of units in the block, so the stored amplitudes are M times
  those of Eq. (11) (Table S2).


## License

Code: [MIT](LICENSE). Results in `Wine/data` and `MNIST/data`:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The Wine dataset is from Aeberhard & Forina, [UCI Machine Learning Repository](https://doi.org/10.24432/C5PC7J)
(CC BY 4.0).
