# Detection-of-R-Peaks
Detection of R-Peaks and Estimation of Heart Rate and HRV Using the Pan-Tompkins Algorithm

This work implements the Pan-Tompkins algorithm
in MATLAB to find R-peaks in a 300 s ECG segment of MIT-
BIH record 100. Baseline wander, powerline interference and
muscle noise were added to the signal to make detection harder.
All 371 annotated beats were detected with no false positives
or false negatives (sensitivity and positive predictivity of 100%).
The average heart rate was 74.2 bpm, with SDNN of 38.7 ms and
RMSSD of 56.0 ms.
