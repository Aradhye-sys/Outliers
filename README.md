# AERO

**Adaptive Ensemble for Raman Outlier Detection**

AERO ranks preprocessed Raman spectra from a single batch. Rank 1 is the spectrum to inspect first. The ranking is calculated once, so you can change the number of spectra flagged without refitting the detector.

This repository accompanies *Unsupervised Detection and Evaluation of Spectral Outliers in Raman Spectroscopy* by Prasad D. Aradhye, Robert D. Gray and Colin J. Campbell.

- [AERO.py](AERO.py) scores an experimental or simulated batch.
- [synthetic_raman.py](synthetic_raman.py) generates Raman spectra with known perturbations and separate reference labels.

## Try it on one batch

Use Python 3.10 or later. From the directory containing the two scripts, run

```sh
python -m pip install -r requirements.txt
python synthetic_raman.py -o example
python AERO.py example/inputs_l2.npz -o ranks.csv
```

The example contains 480 spectra with 1,015 channels each. Open `ranks.csv` and sort by `rank` in ascending order. The file keeps the original spectrum order so that `index0` also matches the rows in `example/truth/labels.csv`.

To flag the first 10% of this ranking, run

```sh
python AERO.py example/inputs_l2.npz --remove-percent 10 -o decisions.csv
```

This adds a binary `remove` column. The first 48 spectra in the ranking receive 1 and the remaining spectra receive 0. The input file is left intact. Choose a new output name for each run.

## Experimental spectra

Use one batch per run. For example, if a reporter responds to pH, analyse each known pH separately. A minority chemical response can otherwise appear unusual relative to the dominant population.

For a CSV or whitespace-delimited text file, put the Raman shifts in cm⁻¹ in the first column and one spectrum in each subsequent column. The axis can run in either direction. Use `--header` if the first line contains column names, or `--rows` for a numeric file with the shifts in the first row and one spectrum per row below it.

```sh
python AERO.py batch.txt --l2 -o batch_ranks.csv
python AERO.py named_batch.csv --header --remove-percent 5 -o selection.csv
```

Apply baseline correction and any other preprocessing appropriate for your measurements before running AERO. The `--l2` option scales each spectrum to unit Euclidean norm. Omit it for data already normalised, including the generated populations. For NumPy archives, supply `x` with shape `(channels,)` and `spectra` with shape `(spectra, channels)`.

| CSV column | Meaning |
| --- | --- |
| `index0` | Original spectrum number, starting at 0 |
| `rank` | Priority for inspection, starting at 1. Input order breaks ties |
| `score` | Mean of the six family scores |
| `reference` | 1 if the spectrum belongs to the estimated reference set |
| `F1_local` to `F6_MD` | Contributions from local deviation, reconstruction, multiscale deviation, functional shape, residual amplitude and Mahalanobis distance |
| `remove` | Optional flag for exclusion, with 0 for retain and 1 for remove |

By default, the command exports the ranking alone. With `--remove-percent P`, the flagged count is `round(N * P / 100)`. Set `P` to 0 to retain the entire batch. Alternatively, `--auto` flags scores above the median plus three scaled median absolute deviations. This optional rule is a starting point for inspection. If the scores vary but the scale is zero, the rule abstains.

AERO estimates the reference set from mutual nearest neighbours. Each held-out fold needs at least 20 reference spectra in the remaining folds. If a batch cannot support this calculation, the script stops and reports the reason.

## Synthetic Raman populations

The generator varies band positions, widths, intensities and asymmetry within a fingerprint, together with noise and residual background. Exposure specifies the percentage of spectra receiving one additional perturbation. An exposed spectrum can still be an inlier if its combined deviations stay within the acceptance limits.

```sh
python synthetic_raman.py --size 480 --bands 20 --level 4 --exposure 25 --seed 42 --csv -o custom
```

Variability levels range from 1 to 5. At 25% exposure in a population of 480, each of the 24 perturbation types occurs once at each of five severities. Use `--exposure 0` for a batch with within-population variation alone.

The detector reads `inputs_l2.npz`. Reference labels are in `truth/labels.csv`, where `outlier = 1` means that at least one acceptance limit was exceeded before normalisation. The paired spectra are in `truth/spectra.npz`, and `truth/metadata.csv` records the perturbations and their magnitudes.

### Populations used in the study

```sh
python synthetic_raman.py --study --jobs 2 -o study
```

This longer run generates the 96 benchmark populations in `development/` and the 48 populations from separate fingerprints in `validation/`. Each directory contains a manifest, detector inputs in `blind/` and reference data in `truth/`. The generator uses seed `19012027` and AERO uses `8122026` by default.

The study used Python 3.12.10, NumPy 2.5.2, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.9.1. The detector version is `A2-PA95-RawLW-F6`.

## Using AERO in Python

```python
import numpy as np
from AERO import detect, manual_mask

with np.load("example/inputs_l2.npz") as batch:
    result = detect(batch["spectra"], batch["x"])

print(result["order"][:5])
flags = manual_mask(result["score"], 10)
```

`result["order"]` gives zero-based spectrum indices in inspection order. `result["rank"]` gives the one-based rank of each input spectrum. The 13 standardised descriptors are in `result["standardised_descriptors"]`.

Run `python AERO.py --help` or `python synthetic_raman.py --help` for the full set of options.
