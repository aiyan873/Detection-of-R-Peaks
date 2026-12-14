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

<img width="1050" height="660" alt="fig6_psd" src="https://github.com/user-attachments/assets/86034f23-e666-429c-8ef4-60815dc084f9" />
<img width="1050" height="900" alt="fig5_tachogram" src="https://github.com/user-attachments/assets/3c9e7c7d-0828-417c-8fc6-9488f313b7ff" />
<img width="1050" height="960" alt="fig4_rpeaks" src="https://github.com/user-attachments/assets/e16a2e67-bf96-40f6-9923-719e64b449c2" />

Dataset: G. B. Moody and R. G. Mark, “MIT-BIH Arrhythmia Database (version
1.0.0),” PhysioNet, 1992, doi: 10.13026/C2F305. [Online]. Available:
https://physionet.org/content/mitdb/1.0.0/
