"""Analysis code for the master's thesis on simulated cataracts, eye movements and driving.

Modules
-------
constants      Study design (severity levels, conditions) and the cataract filter ranges.
preprocessing  Session log parsing, trial assignment and merging of HMD and sensor recordings.
geometry       Coordinate transforms and angles (Unreal Engine axis convention).
metrics        Per-sample eye and head metrics.
events         Fixation (I-DT) and saccade (I-VT) detection for irregularly sampled data.
stats          Per-participant aggregation and repeated-measures statistics.
"""

__version__ = "1.0.0"
