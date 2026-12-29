# Simulated Cataracts in a VR Driving Simulator — Eye-Movement and Driving Analysis

Data pipeline and statistical analysis from my master's thesis *"Investigating the Impact of Simulated Cataracts on Driving Performance Metrics and Eye Movements"* (M.Sc. Informatik, LMU Munich, 2025, grade 1.3).

17 participants drove in the CARLA simulator in VR with eye tracking while a cataract filter was applied at four severity levels, in daylight and at night. This repository turns the raw simulator, eye-tracking and head-tracking recordings into features and tests how cataract severity and lighting affect eye movements and driving inputs.

After the thesis I decided to analyse the data in a different way and rebuilt the code: a tested Python package, three notebooks, a synthetic dataset to run everything without participant data, and repeated-measures statistics. The notebooks used for the thesis are kept in [`notebooks/thesis_version/`](notebooks/thesis_version/).

## Study design

| | |
| --- | --- |
| Participants | 17 (10 female, 7 male, aged 17–39), none with diagnosed cataracts |
| Simulator | CARLA with DReyeVR, HTC Vive Pro Eye (head and eye tracking), Unreal Engine 4 |
| Cataract filter | Unreal Engine post-processing in C++: central and peripheral blur, reduced contrast, yellow tint and glare. Severity levels 0 %, 26.6 %, 53.3 % and 80 %, calibrated with a person who had recently had cataract surgery |
| Lighting | Daylight and night |
| Tasks | Following a lead vehicle through traffic, and parking |
| Measures | Fixations and saccades, eye-in-head (Fick) angles, eye–head angle, angle between the two eyes' gaze directions, pupil size, head movements, brake / throttle / steering input, warning-sign questionnaire |

## Repository

```text
src/cataract_eyetracking/   Python package (all analysis logic, documented and tested)
  preprocessing.py          scenario log parsing, trial assignment, merging HMD and sensor data
  geometry.py               coordinate transforms and angles in Unreal Engine axes
  metrics.py                per-sample eye and head metrics
  events.py                 fixation (I-DT) and saccade (I-VT) detection for irregular sampling
  stats.py                  per-participant aggregation, RM-ANOVA, mixed models, paired tests
  synthetic.py              fake study in the real file format (for tests and demos)
notebooks/
  1_preprocessing.ipynb     raw recordings -> one table per task
  2_features.ipynb          eye and head features, events, one row per trial
  3_statistics.ipynb        repeated-measures statistics and interaction plots
  thesis_version/           the four notebooks as used for the thesis (outputs cleared)
tests/                      37 pytest tests, including an end-to-end run on synthetic data
```

## Quick start

```bash
pip install -e ".[dev]"
pytest
jupyter lab notebooks/
```

Without data in `data/raw/`, notebook 1 generates a synthetic study with 6 participants, so the whole pipeline runs in about 20 seconds. The synthetic data contain a few built-in effects (pupil size, fixation duration and braking change with severity or lighting), and the statistics notebook recovers them.

## Analysis approach

- **Coordinates:** CARLA and DReyeVR use Unreal Engine axes (X forward, Y right, Z up) and row-vector transforms. Gaze is rotated into world coordinates with the recorded head matrix, and all angles (Fick angles, eye–head angle, angle between the two eyes) are computed in degrees in a consistent frame. Checked on pilot recordings: the transform reproduces the recorded head direction exactly.
- **Timestamps and trials:** each sample keeps its recorded timestamp (only exact duplicates are separated). A trial runs from the "Starting" to the "Finishing" line of the scenario log, so breaks between drives are excluded.
- **Merging and tasks:** every head sample gets the nearest eye/driving sample of the same trial (at most 20 ms away). The following task is the time span in which the eye/driving sensor was recording; the parking task is the rest of the trial.
- **Data quality:** samples the eye tracker marks as invalid, and pupil diameters ≤ 0, are set to missing. Text columns with vectors are parsed without `eval`.
- **Fixations and saccades:** the eye tracker delivers samples at an irregular 25–30 Hz, so the package implements I-DT (fixations, dispersion ≤ 1.8°, at least 100 ms) and I-VT (saccades, above 30°/s) directly on gaze angles and real timestamps.
- **Statistics:** every participant drove every combination of severity and lighting, so the data are repeated measures. Each measure is reduced to one value per participant and condition, then tested with a repeated-measures ANOVA, a linear mixed model (random intercept per participant) and Holm-corrected paired comparisons between day and night.

## Results reported in the thesis

These results were computed with the thesis version of the analysis. The rebuilt pipeline uses the approach described above, so its numbers can differ.

- **Saccades:** at night, saccades were longer at 80 % severity than at the lower severity levels.
- **Fixations:** fixation duration decreased with severity, with a severity × lighting interaction.
- **Eye–head coordination:** the angle between the two eyes' gaze directions and the eye–head angle decreased as severity increased.
- **Driving inputs:** brake, throttle and steering input differed by severity, with interactions with lighting.
- **Self-reports:** participants reported more warning signs at night and at higher severities, for example stopping in traffic for no apparent reason (19 times in daylight vs. 26 at night).

Limitations: small sample (N = 17), simulator instead of real driving, and cybersickness in some participants.

## Data and privacy

**No participant data is included.** The recordings contain eye-tracking and driving data of study participants and stay with the university. `data/` and `results/` are excluded from version control. Expected layout:

```text
data/raw/          scenario log(s) *.log, CustomHMDData_*.csv, sensordata_*.csv
data/processed/    written by notebook 1
data/features/     written by notebook 2
results/           written by notebook 3
```

## Credits

The thesis version imports helpers (for example `local2World`) from `gazeShiftVorUtils.py`, a utility module provided by the research group at LMU as a starting point. It is not my code and is not included. The rebuilt package does not use it.

## Tech

Python · pandas · NumPy · SciPy · statsmodels · pytest · Matplotlib · Jupyter · CARLA · DReyeVR · Unreal Engine 4 (C++)
