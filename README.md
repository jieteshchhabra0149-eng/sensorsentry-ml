# SensorSentry: peer-aware sensor anomaly diagnostics

**AI-assisted independent ML engineering experiment.** This is a educational project, unrelated to AquaSense or any competition. It uses actual building-temperature measurements with **explicitly simulated fault intervals**, not verified real failures. No production deployment or real maintenance recommendation.

## Problem and result

Which is more reliable: comparing a sensor to its own recent history, or using neighboring sensors to predict its expected value? This benchmark compares a trailing robust statistic (median/MAD) and a learned histogram gradient-boosting regression model scored by absolute residual.

The following results were produced by the actual frozen run. Thresholds maximize pointwise F1 on validation only, then are frozen. Values are rounded for display; exact values are in `results/metrics.json`.

| Split / detector | Average precision | Precision | Recall | F1 | Events detected | False alerts per 144 negative samples |
|---|---:|---:|---:|---:|---:|---:|
| Validation / MAD | .305 | .450 | .310 | .367 | 36/48 | 12.48 |
| Validation / peer HGB | .688 | .884 | .553 | .681 | 39/48 | 2.39 |
| Test / MAD | .333 | .447 | .296 | .357 | 36/48 | 12.07 |
| Test / peer HGB | .410 | .270 | .501 | .351 | 35/48 | 44.77 |

**Do not select the ML model for deployment:** it ranked simulated positives better (test AP .410 vs .333) and recalled more positive points, but frozen threshold precision and false alerts degraded dramatically in the later period; point F1 and event recall are slightly worse. The threshold shift suggests temporal distribution changes or limited extrapolation; neither cause was isolated experimentally. No new threshold or model was tuned after seeing this held-out test. This negative transfer result is part of the portfolio evidence, not concealed.

| Test injected event type | MAD detected | Peer HGB detected |
|---|---:|---:|
| Spike (single sample) | 12/12 | 11/12 |
| Step (12 samples) | 12/12 | 9/12 |
| Drift (24 samples) | 12/12 | 12/12 |
| Stuck (24 samples) | 0/12 | 3/12 |

The HGB caught some stuck intervals; both methods miss most and have not been validated for real sensors. Median first-alert delay among detected events was 0 minutes for both in the test; misses are excluded. Each evaluation split has 3,929 rows after removing 18 warm-up points, 732 marked as simulated intervention points (18.6%). Actual point labels are not available in UCI. The false-alert rate is normalized to 144 provisionally negative 10-minute observations rather than an actual 24-hour calendar count.

![Measured validation and test behavior](results/diagnostic_transfer.png)

## Reproduce

Python 3.12.16, exact dependencies in requirements.txt. Run:

```sh
python -m venv .venv
# activate the environment for your shell
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark.py test_reproduction.py
python benchmark.py --out reproduced
python render_results.py --results reproduced
```

Each benchmark run requires a new output directory, and the default is `reproduced`; even an existing empty directory is refused before dataset access. This protects the bundled historical `results/` files from accidental overwrite. To render a saved report without rerunning the benchmark, use `python render_results.py --results results --output historical_review.png`. The renderer validates the source and protocol hashes and the plotted metric ranges, and refuses an existing output image. This is a consistency check, not cryptographic authentication of all metric values or model safety.

The command downloads the original official dataset and verifies its ZIP hash. Alternatively use `--archive /path/to/appliances+energy+prediction.zip`. Never repeatedly tune against the reproduced final period; use a genuinely new period to investigate the finding. No raw records shipped. `PROTOCOL.md` was frozen before evaluating the data; its hash is included in the metrics. The original training period is simply presumed normal, not confirmed fault-free. 11,841 training, 3,947 validation, 3,947 test rows in chronological order. Each validation/test split receives 48 separated injected events. The actual run took 0.59s measured inside benchmark (excluding Python import/startup), 2 CPU thread limit.

The historical serialized model is deliberately omitted from this public repository. A local reproduction creates a pickle-like joblib model in the new output directory; never load an artifact from an untrusted source. Retraining from verified source data is the preferred route. The model estimates a building’s T1 reading from contemporaneous indoor peers and time of day; this is not a forecast and assumes peers are available and trustworthy.

## Dataset and attribution

Candanedo, L. (2017). _Appliances Energy Prediction_ [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G). [Official dataset page](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction). UCI declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) dataset license. Raw licensed data is not redistributed here; derived metrics and plots attribute the data to its creator. Data consist of one monitored building, 10-minute averaged readings covering roughly 4.5 months. Source ZIP SHA-256 2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a.

## What to explain in an interview

- A sensor that sticks can look stable to a univariate detector. Peer regression can catch some disagreements, but seasonal changes can also be mistaken for failures.
- Neither model sees future timestamps. The robust baseline uses only the previous 18 readings and the current value; the HGB takes current peer values and current time, without target history.
- The final test was used only once. Validation-selected thresholds failed to transfer sufficiently; do not retune on the test and then relabel it unseen.
- An engineering next step is genuinely independent labeled or simulated out-of-building evaluation, alert-level rather than point-level costs, and explicitly predeclared drift monitoring.

## License and authorship

Original source code is MIT-licensed (see LICENSE); the UCI dataset retains CC BY 4.0. Aggregate chart and metrics are derived from the attributed dataset and are not a redistribution of raw records. This portfolio project was developed with substantial AI assistance; results are benchmark measurements, not an operational fault detector, validated safety system, or field accuracy claim.

### Offline aggregate report audit

Run `python audit_metrics.py` (standard library only). The tool reconstructs
confusion counts from the frozen report's per-type point recalls and event
lengths, checks event and point totals, split boundaries and durations, and
reconciles derived precision, recall, F1 and false-alert normalization.
Use `--report path/to/metrics.json` to audit another report following the same
frozen protocol. It does not read sensor data, deserialize models, change
thresholds, overwrite artifacts, authenticate reports, or independently
recompute average precision or observed detection delays.

For example, on the existing synthetic-intervention test aggregate, cross-sensor
HGB detected 367 positive points vs MAD's 217, but emitted 994 provisional
negative-point alerts vs 268. HGB detected 35 of 48 events vs MAD's 36. These
counts explain why the higher average precision does not establish deployment
readiness or real-fault maintenance effectiveness. No thresholds were changed.
