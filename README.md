# Minute-level apnea classification from single-lead ECG

The goal is to test whether five minutes of single-lead ECG can identify
whether apnea is in progress at the start of the middle minute. The first
comparison is between LightGBM using beat summaries and a 1D CNN using RR
intervals and ECG-derived respiration, evaluated on the same recordings
and target minutes.
