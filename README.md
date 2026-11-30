# Cuffless-BP

Estimates systolic (SBP) and diastolic (DBP) blood pressure from a fingertip pulse signal (PPG) and reports the error in mmHg against the AAMI and BHS standards that cuff monitors must meet.

> **Research demo, not a medical device.** Do not use these estimates to make health decisions.

**Status (Nov 30, 2026):** complete. The held-out test split was scored in Phase 4, and a
second time on Nov 30 only to add baseline 3 and the paired significance test, with nothing
tuned and the earlier models' predictions unchanged (see [Evaluation](#evaluation)). A fresh
clone reproduces the results (see
[Reproducing the evaluation](#reproducing-the-evaluation)). `TODO` markers remain only for
the hosted demo link and the video.

## The Problem and Who has it

High blood pressure is a leading risk factor for stroke and heart disease, and it often
goes unnoticed because measuring it needs a cuff and a deliberate check. An optical pulse
sensor (PPG) is already in every pulse oximeter and most smartwatches. If blood pressure
could be estimated from that signal, people could be checked far more often. The open
question is how accurate such an estimate really is, measured in mmHg against the bar
that cuff monitors have to clear. This project answers that question honestly on a public
dataset, with a held-out test set and simple baselines to compare against.

Who it is for: researchers and students who want a transparent, reproducible cuffless BP
baseline, and, in the long run, people without easy access to a cuff.

## Install

Requires Python 3.11.

```bash
git clone https://github.com/tsengjohn44-lgtm/Cuffless-BP.git
cd Cuffless-BP
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # versions are pinned
cp .env.example .env                # optional: change where the data is stored
```

## Run

| Command | What it does |
|---|---|
| `make all` | Downloads the data and rebuilds every model and validation result from scratch |
| `make demo` | Starts the Streamlit demo (no dataset or wifi needed) |
| `make test` | Runs the unit tests (pytest) |
| `make data` | Downloads `Part_1.mat` (about 0.8 GB) into `data/raw` |
| `make inspect` | Prints and explains the layout of one record |
| `make windows` | Cuts 10 s windows, labels SBP/DBP, applies quality filters, makes the split |
| `make features` | Computes PPG and ECG features per window |
| `make baselines` | Fits baselines 1, 2 and 3 on the training split |
| `make train` | Tunes the main model on the validation split and saves the best setting |
| `make eval` | Scores every saved model on the **validation** split |
| `make final` | Scores every model on the held-out **test** split. Run once for the results below; re-running it after `make all` reproduces them |

### Reproducing the Evaluation

`make all` runs `data → windows → features → baselines → train → eval` and writes
`results/metrics.json`, `results/comparison_val.md`, `results/predictions_val.csv` and
the figures in `results/figures/val/`. The held-out test numbers come from a single
`make final` run, written to the same places with `test` in the name. `results/metrics.json`
holds whichever split ran last; the committed one is the test run, so to reproduce the
committed results run `make all` and then `make final`.

The split is committed in `splits/split.json`, and all random steps use fixed seeds, so the
same commit should give the same numbers on any machine with the pinned versions.

**Checked in a fresh environment (Nov 27, 2026).** We cloned the repo from GitHub into a new
folder, created a new virtual environment with the pinned packages downloaded fresh from PyPI,
and let `make data` download Part_1 again, reusing nothing from the development checkout.
`make test`, `make all` and `make final` then rebuilt every committed file in `results/`,
`splits/` and `app/` byte for byte: afterwards `git status` showed no changed or new files.
On Nov 30 a second fresh clone (macOS, Python 3.11) passed `make test`, `make all` and
`make final` again after baseline 3 and the paired test were added. The only changes were the
new baseline's predictions and figures and the significance tables; every earlier model's
predictions were byte-identical.
Run time on a 16-core Apple-silicon Mac (macOS, Python 3.11): installing the packages took
under a minute, downloading Part_1 about 1.5 minutes, and all other steps except training
about 2.5 minutes together. Tuning the main model (16 settings) takes about 20 minutes, so the
whole run takes about 25 minutes. Not checked: Linux or Windows, where floating-point results
could differ in the last digits.

**Where the numbers come from.** Every result in this README (errors, grades, confidence
intervals, the error analysis) comes from `results/metrics.json`, except the leakage check,
which comes from `results/leakage_check.json` (written by
`PYTHONPATH=src python tools/leakage_check.py` after `make all`; it reads train and validation
only). The data counts come from
`results/window_filters.json` and `splits/split.json`, written by `make windows`. Two
descriptive numbers in Method (records shorter than 10 s, the median pulse arrival time) come
from the output of `make windows` and from the feature table `make features` writes.

## Data

[UCI "Cuff-Less Blood Pressure Estimation"](https://archive.ics.uci.edu/dataset/340/cuff+less+blood+pressure+estimation)
(dataset 340, CC BY 4.0), derived from ICU recordings in MIMIC-II. It holds 12,000 records
in four MATLAB v7.3 files (3.1 GB). Each record has three signals sampled at 125 Hz:

| Signal | Role |
|---|---|
| PPG, fingertip pulse wave | Model input |
| ABP, invasive arterial blood pressure (mmHg) | Ground truth labels |
| ECG lead II | Optional input, for pulse arrival time |

`make data` streams the UCI zip and unpacks `Part_1.mat` (3,000 records) on the fly, checking
its CRC32 checksum. The UCI server cuts downloads off at 1 GiB, and Parts 2 to 4 sit past that
point in the zip, so **all results here use Part_1 only**. With a full local copy of the zip,
`python -m bp.download --zip path/to.zip --parts 1 2 3 4` unpacks the rest.

Raw data is never committed (`data/` is in `.gitignore`).

## Method

**1. Windows and labels** (`src/bp/windows.py`). Each record is cut into back-to-back
10 s windows (1,250 samples). In each window we find the top and bottom of every heartbeat
in the arterial pressure. SBP is the median of the tops and DBP the median of the bottoms, so
one odd beat barely moves the label. Beats must be at least 0.33 s apart (a heart rate of
180 bpm) and stand out clearly, so the small dicrotic bump after each beat is not counted.

**2. Quality filters.** A window is dropped if its labels or its PPG look unreliable. Each
dropped window is counted under the first filter it fails (`results/window_filters.json`):

| Filter | Windows dropped (Part1 ) |
|---|---|
| Missing samples (NaN) | 0 |
| Fewer than 5 beats | 48 |
| SBP outside 60–220 mmHg | 0 |
| DBP outside 30–130 mmHg | 33 |
| SBP ≤ DBP | 0 |
| Flat PPG | 0 |
| Clipped PPG (stuck at the sensor's floor or ceiling) | 698 |
| **Kept** | **64,093** of 64,872 |

Clipping is the main loss: every clipped window we plotted was a sensor dropout or a motion
artifact. 293 of the 3,000 records are shorter than 10 s and give no windows at all.

**3. Split by record, not by window** (`src/bp/split.py`). Windows from one record are near
copies of each other, so splitting by window would let the model see a test patient during
training. Each record goes to train, validation or test by a hash of the seed (42) and its
record id, aiming at 70/15/15. The result is 1,910 train, 390 validation and 403 test records
(`splits/split.json`). Only `evaluate.py --final` may read the test records.

**4. Features per window** (`src/bp/features.py`). The PPG is band-passed at 0.5–8 Hz, the
beats are found, and each feature is the median over the beats in the window:
heart rate and beat-to-beat variability; pulse amplitude; systolic upstroke time; pulse width
at 25, 50 and 75% of the beat's height; the area before vs. after the dicrotic notch; and the
second-derivative (APG) wave ratios b/a, c/a, d/a and e/a. Three signal-quality measures
(number of beats, how alike the beats are, PPG skewness) are kept for the model and for error
analysis. The arterial pressure is never read here, so the answer cannot leak into the inputs.

*Caveat on pulse arrival time (`pat_s`).* We measure it from the ECG R peak to the steepest
point of the next PPG upstroke. In this dataset the median is about 0.56 s, longer than the
0.2–0.4 s expected at the finger, which most likely means a recording delay between the ECG
and PPG channels that differs between records. We keep it as a feature, but it means "R peak
to PPG upstroke in this dataset", not a true physiological pulse arrival time.

**5. Models.** All are fit on the training split only and tuned on validation only.

| Model | What it is |
|---|---|
| Baseline 1 (`mean_baseline`) | Predicts the training mean SBP and DBP for every window. Anything worse than this has learned nothing |
| Baseline 2 (`pat_linear`) | Pulse arrival time + heart rate into one linear regression for SBP and DBP. A window with no PAT gets the training median |
| Baseline 3 (`linear_all`) | One linear regression on **the same 16 features the main model gets** (missing values filled with the training median, features scaled). It has no settings to tune. Baselines 1 and 2 see less than the main model; this one shows how much the trees' curved rules add on the same inputs. Added Nov 30, after the first test run (see below) |
| Main (`hgb`) | `HistGradientBoostingRegressor`, one for SBP and one for DBP, on all the features above. `make train` tries 16 settings (learning rate, number of trees, tree size, smallest leaf), keeps the one with the lowest validation MAE and prints the table |

## Evaluation

**What we measure.** For SBP and DBP separately, the error of every window (predicted minus
true, in mmHg) against the invasive arterial pressure:

- **Mean error (ME) ± standard deviation (SD).** The AAMI standard for cuff monitors requires
  |ME| ≤ 5 mmHg and SD ≤ 8 mmHg.
- **BHS grade.** The % of windows within 5, 10 and 15 mmHg. Grade A needs 60/85/95%,
  B 50/75/90%, C 40/65/85%, otherwise D.
- **Mean absolute error (MAE)**, the headline number, with a **95% confidence interval from
  1,000 bootstrap resamples of whole records**. Windows of one record are not independent,
  so resampling single windows would give an interval that is too narrow.

**What we compare against.** Every model is scored on the same windows as baseline 1 (the
training mean), baseline 2 (pulse arrival time + heart rate) and baseline 3 (a linear model
on the same 16 features as the main model). The main model is only useful if it clearly
beats all three. We also compare with results published on this dataset (see
[Compared with published results](#compared-with-published-results)).

**Is a difference real?** A **paired bootstrap test** on the record level: each of 1,000
resamples draws records with replacement and scores the main model and a baseline on the
*same* drawn records, giving a 95% interval and a p-value for the difference in MAE. Pairing
matters because both models find the same patients hard, so that shared difficulty cancels
out. `metrics.py` is unit-tested on hand-computed examples, including a case where two
separate intervals overlap but the paired test is clear.

**How.** `make eval` scores validation; `make final` scores the held-out test split once,
after all tuning is done. Nobody looks at test numbers before that run, and nothing is
tuned after it.

*One disclosed exception (Nov 30).* After a review we added baseline 3 and the paired test,
and ran `make final` a second time to score them. Nothing was tuned: baseline 3 has no
settings, and the main model and baselines 1 and 2 were not touched. Their test predictions
from the second run are byte-for-byte identical to the first, so every number for them below
is unchanged.

### Results

Held-out **test** split: 9,002 windows from 403 records that played no part in training or
tuning, scored once by `make final`. From `results/metrics.json` (also
`results/comparison_test.md`). Errors in mmHg, predicted − true.

| Model | Target | ME ± SD (mmHg) | MAE (95% CI) | ≤5 / ≤10 / ≤15 mmHg | BHS | AAMI |
|---|---|---|---|---|---|---|
| Baseline 1 | SBP | +0.7 ± 22.7 | 19.1 (17.7–20.4) | 12 / 28 / 42% | D | fail |
| Baseline 1 | DBP | -0.5 ± 11.2 | 8.7 (7.8–9.5) | 32 / 66 / 90% | D | fail |
| Baseline 2 | SBP | +0.3 ± 20.8 | 17.1 (15.8–18.3) | 14 / 32 / 51% | D | fail |
| Baseline 2 | DBP | -0.3 ± 11.0 | 8.4 (7.6–9.3) | 35 / 67 / 90% | D | fail |
| Baseline 3 | SBP | +0.3 ± 19.1 | 15.1 (13.9–16.4) | 20 / 41 / 59% | D | fail |
| Baseline 3 | DBP | +0.1 ± 10.7 | 8.2 (7.4–9.0) | 35 / 71 / 90% | D | fail |
| Main (`hgb`) | SBP | -0.3 ± 15.4 | 10.7 (9.4–11.9) | 40 / 63 / 76% | D | fail |
| Main (`hgb`) | DBP | +0.6 ± 9.4 | 6.1 (5.3–7.0) | 60 / 81 / 90% | B | fail |

![Main model, predicted vs. true SBP and DBP on the test split](results/figures/test/hgb_scatter.png)
![Main model, Bland-Altman plot on the test split](results/figures/test/hgb_bland_altman.png)
![Main model, error histogram on the test split](results/figures/test/hgb_error_hist.png)

**What the numbers mean.** On recordings it had never seen, the main model's typical
error is 10.7 mmHg for SBP and 6.1 mmHg for DBP. That is roughly half the error of guessing
the average pressure every time (baseline 1: 19.1 and 8.7), clearly better than the
classic pulse-arrival-time formula (baseline 2: 17.1 and 8.4), and better than a linear model
given the very same 16 features (baseline 3: 15.1 and 8.2). The paired test below shows each
of these gaps is far larger than chance. Its estimates are not
biased overall (mean error −0.3 and +0.6 mmHg), but they scatter too widely: the standard
deviation of the error is 15.4 mmHg for SBP and 9.4 for DBP, above AAMI's limit of 8, so it
**fails the AAMI criterion for both**, as cuffless methods usually do. By the BHS grades, DBP
reaches **B**, narrowly (90.3% of windows within 15 mmHg against a cut-off of 90%), and SBP is
D. The test results are slightly worse than validation (`results/comparison_val.md`), as
expected after choosing the model's settings on validation. In short: much better than the
baselines **on recordings from patients it may already have seen**, but not accurate enough to
replace a cuff. On a truly new patient the gain is much smaller; see the leakage check below.

### Is the gain real? Paired bootstrap test

Two confidence intervals that do not overlap are only a rough sign. This tests the
difference directly: main model's MAE minus each baseline's, on the same test windows, with
1,000 paired resamples of records. From the `significance` section of `results/metrics.json`
(also `results/significance_test.md`; validation in `results/significance_val.md`).

| Main model vs. | SBP: difference in MAE (95% CI) | DBP: difference in MAE (95% CI) | p (both) |
|---|---|---|---|
| Baseline 1 (training mean) | −8.4 mmHg (−10.1 to −6.8) | −2.5 mmHg (−3.4 to −1.6) | ≤ 0.002 |
| Baseline 2 (PAT + heart rate) | −6.4 mmHg (−7.8 to −5.1) | −2.3 mmHg (−3.2 to −1.4) | ≤ 0.002 |
| Baseline 3 (linear, same 16 features) | −4.5 mmHg (−5.6 to −3.4) | −2.1 mmHg (−2.8 to −1.3) | ≤ 0.002 |

Negative means the main model's error is smaller. In all six comparisons, and in the same
six on validation, not one of the 1,000 resamples went the other way; 0.002 is the smallest
p-value 1,000 resamples can give. So on this split the main model is better than every
baseline, including the linear model on the same inputs, by more than chance can explain.
Baseline 3 shows that the features are not the whole story: on the same inputs, the trees'
curved rules cut the SBP error by about 4.5 mmHg. What this test cannot fix is *which*
patients are in the test split; the leakage check below shows that much of the gain comes
from patients whose other records were in training.

### Compared with published results

The dataset's authors and later groups report results on the same UCI / MIMIC-II data. The
numbers are not directly comparable, because each study selects records, cuts windows and
splits the data differently, and the split matters most of all. MAE in mmHg:

| Study | Model | Data and how it was split | SBP MAE | DBP MAE |
|---|---|---|---:|---:|
| Kachuee et al. 2017, the dataset's authors | AdaBoost on PPG + ECG features, no calibration | Their own selection: about 942 subjects, 3,663 records. Split protocol not verified (see note) | 11.17 | 5.35 |
| Dias et al. 2022 | CatBoost on PPG features | All 4 parts; 10-fold CV, windows split at random | 5.37 | 2.52 |
| Dias et al. 2022 | same | All 4 parts; 10-fold CV, whole records kept together | 11.77 | 5.42 |
| Dias et al. 2022 | same | 4-fold CV, one Part file per fold (closest to a patient split) | 18.21 | 7.52 |
| **This project** (`hgb`) | Gradient-boosted trees, 16 PPG + ECG features | Part_1 only; one held-out test split, whole records kept together | **10.7** | **6.1** |
| This project, leakage check | same | Part_1 train + val; 5-fold CV, blocks of 100 consecutive records | 15.7 | 8.2 |

**What this shows.** With whole records kept together, our result is in line with the
published ones: SBP a little better than both (10.7 against 11.2 and 11.8), DBP a little
worse (6.1 against 5.4). Splitting windows at random, as some papers do, roughly halves the
error (Dias et al.: 5.4 / 2.5), because the model has seen the same recording in training.
When a whole Part file is held out, the error rises to 18.2 / 7.5, close to guessing the
average. That matches our own leakage check: the closer the split comes to "a new
patient", the less of the gain survives.

**Protocol differences, in detail.**

- *Kachuee et al. 2017* (IEEE TBME 64(4):859–869) used their own cleaned selection of
  MIMIC-II records, estimated MAP as well, and report that DBP and MAP meet the AAMI criterion
  and DBP reaches BHS grade A. We could not read the full paper (paywalled): the MAE values
  above are as cited by Farki et al. (2021, Table 5) and Weber-Boisvert et al. (2023), and we
  did not verify how Kachuee et al. split their data. Our DBP fails AAMI (SD 9.4 > 8) and
  reaches BHS B. Their earlier paper (ISCAS 2015), which introduced the dataset, reports only
  BHS grades in its abstract (B for DBP, C for MAP).
- *Dias et al. 2022* (Computing in Cardiology, vol. 49) used all four parts (12,000 records)
  and k-fold cross-validation, not a single held-out test split, with their own windowing.
  They point out the same leakage risk we measured: the dataset has no patient IDs, so one
  patient can have several records.
- *This project* uses Part_1 only (3,000 records), 10 s windows with quality filters, and
  scores one held-out split once. Fewer patients means wider confidence intervals than a
  study on all four parts.

### Leakage check: how much of the gain is recognising patients?

The dataset has no patient IDs, and our split is by record. If one patient's records sit on
both sides, the model can learn "this person's pulse shape → this person's BP" instead of a
rule that carries over to new people. `tools/leakage_check.py` measures this on the
**training and validation records only** (the test split is never read), and writes
`results/leakage_check.json`.

**Neighbouring records are the same patient.** The average SBP of a record correlates at
0.80 with the record whose id comes next (DBP 0.70), against 0.01 for random pairs, and the
link fades as the gap grows (SBP 0.31 at 20 records apart, 0.01 at 200). So runs of
consecutive records almost certainly come from one person.

**Keeping those runs together removes most of the main model's lead.** 5-fold
cross-validation over train + validation, with the main model's settings fixed at the ones
chosen on validation. The folds either assign records at random (like our real split) or keep
blocks of consecutive records together, so one patient cannot sit on both sides. MAE in mmHg,
SBP / DBP:

| Model | Records at random | Blocks of 20 | Blocks of 100 |
|---|---|---|---|
| Baseline 1 (training mean) | 19.6 / 8.5 | 19.7 / 8.6 | 20.1 / 8.7 |
| Linear regression on the same 16 features | 15.5 / 7.8 | 15.9 / 8.1 | 16.5 / 8.2 |
| Main (`hgb`) | 10.3 / 5.5 | 14.2 / 7.4 | 15.7 / 8.2 |

The baselines barely move, but both of the main model's errors rise by about half. **Our best estimate for a patient the model has never seen is therefore about 15.7 mmHg
for SBP and 8.2 mmHg for DBP**, not the 10.7 and 6.1 on the test split above. Against
guessing the average, it still helps for SBP (about 4 mmHg better) but hardly for DBP, and it
is barely better than a linear model on the same features (16.5 / 8.2). Most of the gain on the test split
comes from patients whose other records were in training. The test numbers stay as they are,
because the test split is scored only once; re-splitting it now would mean choosing a test
set after seeing results.

### Where it works and where it fails

Measured on the **test** split (9,002 windows from 403 records), for the main model. `make
final` stores these numbers in the `error_analysis` section of `results/metrics.json` and
shows them as tables in `results/error_analysis_test.md`, including how much the model
relies on each feature. The same analysis on the validation split, written in Phase 3 before
the test run, is in `results/error_analysis_val.md`; the patterns below were already visible
there.

- **Extreme pressures, the biggest weakness.** The model pulls its estimates toward the
  middle of the range. When true SBP is below 100 mmHg it reads 15.4 mmHg too high on
  average (MAE 16.5); at 160 mmHg and above it reads 15.8 too low (MAE 17.4). Between 120
  and 140 mmHg the MAE is 7.9. DBP of 80 mmHg and above is read 12.9 too low (MAE 14.2).
  So the error is largest for low and high blood pressure, where a reading matters most.
- **Most of the error is a fixed offset per patient.** 74% of the SBP squared error (78% for
  DBP) is a constant offset per record: for a given record the model is consistently too
  high or too low, rather than noisy from one window to the next. The 10% of records with
  the largest offset hold 46% of the SBP squared error (61% for DBP). The pulse shape alone
  does not tell the model a patient's baseline pressure.
- **One calibration reading helps less than that suggests.** If each record's first window
  served as a cuff reading and its error were subtracted from the later windows, SBP MAE on
  those windows would drop from 10.6 to 8.6 mmHg and DBP from 6.1 to 4.5. One 10 s window is
  a noisy estimate of the offset, and pressure drifts within a record. This needs a
  reference reading for every patient, so it is a different use case, not our headline
  result.
- **Fast heart rate.** Error is lowest at 60–80 bpm (MAE: SBP 9.6, DBP 5.0) and higher at
  100–120 bpm (SBP 12.7, DBP 8.9). Above 120 bpm the SBP MAE is 15.3, but only 16 records
  reach that rate.
- **Noisy PPG, mainly for SBP.** By PPG skewness, a common signal-quality index, the
  noisiest windows (skewness below 0.45, about a third of them) have SBP MAE 11.4, against
  9.6 for the cleanest (0.8 and above). For DBP the effect is weak (6.0 against 5.4), and
  beat-shape consistency (`beat_corr`) shows no clear trend.
- **No ECG, no pulse arrival time.** In the 10% of windows where PAT cannot be measured, MAE
  rises from 10.5 to 11.6 mmHg for SBP and from 5.9 to 7.8 for DBP. PAT is the feature the
  model leans on most for SBP: shuffling it raises SBP MAE by 4.0 mmHg. As noted under
  Method, this PAT likely includes a recording delay that differs between records, so part
  of what the model learns from it may not carry over to other equipment.

Other limits, known before any numbers:

- **Outside ICU patients with arterial lines.** The model has only seen sedated, monitored
  ICU patients. It is untested on healthy people, on people moving, or on phone and watch
  sensors, whose PPG looks different from a clinical finger probe.
- **Extreme pressures.** Very high and very low BP are rare in the data, and tree models
  cannot predict outside the range they were trained on. The test numbers above confirm
  that the error is largest there.
- **Noisy or clipped PPG.** Windows with clipped PPG are dropped; on a real device they would
  need to be detected and rejected, not estimated.
- **A new patient.** This is the biggest limit. The leakage check above shows that the same
  person's records appear on both sides of a record-level split, and that on unseen patients
  the error rises to about 15.7 (SBP) and 8.2 mmHg (DBP), barely better than a linear model.
- **A passed AAMI check is not AAMI validation.** The real protocol needs at least 85 subjects
  measured with a reference cuff under a fixed protocol, which this dataset cannot provide.

## Demo

`make demo` starts a Streamlit app: pick a held-out window, see its PPG waveform, the model's
SBP/DBP next to the true arterial values, the model's typical error band, and its AAMI/BHS
result. It runs from `app/sample.npz` (200 test windows written by `make final`) with no
download or wifi; without that file it falls back to a validation preview
(`app/sample_val.npz`). If anything fails to load, it shows a message instead of crashing.

![The demo: one held-out test window, its PPG, the estimated vs. true SBP and DBP, and the model's test accuracy](app/demo_screenshot.png)

> TODO: hosted demo link and video link.

## Who benefits, and who could be harmed

**Who benefits.** People without easy access to a cuff, who could one day get more frequent
checks from a sensor they already own; and researchers who want an honest, reproducible
baseline with errors stated in the clinical unit.

**Who could be harmed.**

- **False reassurance.** A reading that is too low could lead someone with high blood pressure
  to skip seeing a doctor. The demo shows the error band next to every number and says it is
  not a medical device.
- **People with darker skin.** Optical pulse sensors can read less accurately on darker skin.
  This dataset has no demographic data, so we cannot check whether our errors differ by skin
  tone, and we make no claim that they don't.
- **Over-trust in a number.** A single mmHg value looks precise. Without the error band, a
  user or clinician could treat it as a measurement rather than an estimate.

## Limitations

- **ICU patients with arterial lines** (MIMIC-II), not healthy people wearing a watch. Not
  tested on phone or watch sensors.
- **Patient leakage across records, measured.** The dataset has no patient IDs, and
  neighbouring records come from the same person, so a record-level split overstates accuracy
  on new patients (see the leakage check). A split by blocks of consecutive records, chosen
  before any test run, would have been the better design.
- **No demographic data**, so effects of skin tone, age or sex on PPG cannot be checked.
- **Part_1 only** (3,000 of 12,000 records), because the UCI server cuts downloads at 1 GiB.
- **Pulse arrival time includes a recording delay** in this dataset (see Method), so baseline 2
  is weaker than pulse arrival time on a properly synchronised device would be.
- **10 s windows, not readings.** Each window is scored as one estimate; a cuff reading
  protocol averages repeated measurements under rest conditions.

## What we would do with another month

- Split by patient from the start: group consecutive records into likely patients (or map them
  back to MIMIC-II subjects) and redo train, validation and test on those groups.
- Train and test on all four parts (12,000 records) for more patients and a tighter interval.
- Try a small 1D CNN on the raw PPG and compare it with the feature model on the same split.
- Per-patient calibration (one cuff reading to set the offset), the way most cuffless devices
  work, and measure how much it helps.
- Test on PPG from a consumer wearable or a phone camera, with a cuff as reference, to see how
  much accuracy is lost outside the ICU.
- Validate on a dataset with demographics (for example later MIMIC versions or VitalDB) to check
  for differences by skin tone, age and sex.

## Team

- **Jonathan Tseng:** project lead and model. Built the data pipeline (download, windows,
  labels, record-level split), the PPG/ECG features, the baselines, the gradient-boosted model
  and its tuning, and the first evaluation pipeline and demo.
- **Chase Huang:** evaluation and write-up. Led the patient-leakage check, the paired
  significance test, the linear baseline on all features, the comparison with published
  results and the fresh-environment reproduction check; wrote the README, the write-up, the
  demo and the video.

## Credits

- **Dataset:** M. Kachuee, M. M. Kiani, H. Mohammadzade, M. Shabany, "Cuff-Less Blood Pressure
  Estimation", UCI Machine Learning Repository, dataset 340,
  https://archive.ics.uci.edu/dataset/340/cuff+less+blood+pressure+estimation, licensed CC BY 4.0.
  It is derived from the MIMIC-II waveform database (PhysioNet). The demo sample
  `app/sample.npz` contains a few hundred PPG windows from this dataset, shared under the same
  license with this credit.
- **Libraries:** numpy, scipy, h5py, pandas, scikit-learn, matplotlib, streamlit, pytest and
  ruff (versions in `requirements.txt`).
- **Published results we compare with:** M. Kachuee et al., "Cuffless Blood Pressure
  Estimation Algorithms for Continuous Health-Care Monitoring", IEEE TBME 64(4):859–869, 2017,
  doi:10.1109/TBME.2016.2580904; M. Kachuee et al., "Cuff-less high-accuracy calibration-free
  blood pressure estimation using pulse transit time", IEEE ISCAS 2015, pp. 1006–1009,
  doi:10.1109/ISCAS.2015.7168806; F. M. Dias et al., "A Machine Learning Approach to Predict
  Arterial Blood Pressure from Photoplethysmography Signal", Computing in Cardiology 49, 2022
  (https://cinc.org/archives/2022/pdf/CinC2022-238.pdf). Kachuee's 2017 MAE values as cited by
  A. Farki et al., arXiv:2110.06996 (2021), and G. Weber-Boisvert et al., Front. Physiol. 14,
  2023, doi:10.3389/fphys.2023.1126957.
- **Methods from the literature:** the PPG skewness quality index follows M. Elgendi,
  "Optimal Signal Quality Index for Photoplethysmogram Signals", Bioengineering 3(4):21, 2016,
  doi:10.3390/bioengineering3040021;
  the AAMI and BHS criteria come from the published standards.
- No pretrained models or third-party code are included.
- **AI assistance:** we used Claude Code (Anthropic) as a coding assistant. It helped write
  the pipeline code and its unit tests, drafted this README and the write-up, ran the
  reproduction checks, and found the published results we compare against. Every number in
  this README comes from files the code writes (see
  [Where the numbers come from](#reproducing-the-evaluation)), not from the assistant.
