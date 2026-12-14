import os
import numpy as np
import matplotlib.pyplot as plt
import wfdb
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.interpolate import interp1d
from scipy.integrate import trapezoid

# ---------------- Settings ----------------
RECORD    = '100'      # MIT-BIH record
DURATION  = 300        # seconds analysed
SEG       = (0, 10)    # seconds shown in the stage-by-stage plots
ADD_NOISE = True
LOCAL_DIR = None       # e.g. 'mitdb' if you uploaded 100.dat/.hea/.atr manually
SEED      = 1

plt.rcParams.update({'font.size': 7, 'axes.grid': True,
                     'grid.alpha': 0.3, 'lines.linewidth': 0.8})

# ---------------- 1. Load data ----------------
if LOCAL_DIR:
    path, src = os.path.join(LOCAL_DIR, RECORD), {}
else:
    path, src = RECORD, {'pn_dir': 'mitdb'}      # downloads from PhysioNet

fs  = int(wfdb.rdheader(path, **src).fs)         # 360 Hz
rec = wfdb.rdrecord(path, sampto=DURATION * fs, channels=[0], **src)
ecg = rec.p_signal[:, 0]                         # MLII, mV
t   = np.arange(len(ecg)) / fs

# ---------------- 2. Add noise ----------------
rng = np.random.default_rng(SEED)
bw  = 0.5 * np.sin(2 * np.pi * 0.3 * t)                      # baseline wander
pl  = 0.15 * np.sin(2 * np.pi * 50 * t)                      # 50 Hz powerline
b, a = butter(2, 20 / (fs / 2), 'high')
mn  = 0.05 * filtfilt(b, a, rng.normal(0, 1, len(t)))        # muscle noise
noisy = ecg + bw + pl + mn if ADD_NOISE else ecg.copy()

# ---------------- 3. Pan-Tompkins ----------------
def pan_tompkins(x, fs):
    nyq = fs / 2
    b, a = butter(2, 15 / nyq, 'low');  lp = filtfilt(b, a, x)
    b, a = butter(2, 5 / nyq, 'high');  bp = filtfilt(b, a, lp)
    k   = np.array([1, 2, 0, -2, -1]) * fs / 8               # derivative
    der = np.convolve(bp, k, 'same')
    sq  = der ** 2
    w   = int(round(0.150 * fs))
    mwi = np.convolve(sq, np.ones(w) / w, 'same')

    cand, _ = find_peaks(mwi, distance=int(0.2 * fs))        # 200 ms refractory
    spki = 0.25 * mwi[:2 * fs].max()
    npki = 0.5 * mwi[:2 * fs].mean()
    thr, sig = [], []
    for p in cand:
        th = npki + 0.25 * (spki - npki)
        thr.append(th)
        if mwi[p] > th:
            sig.append(p); spki = 0.125 * mwi[p] + 0.875 * spki
        else:
            npki = 0.125 * mwi[p] + 0.875 * npki
    sig = np.array(sig); thr = np.array(thr)

    half, r = int(0.1 * fs), []
    for p in sig:                                            # locate R on band-passed ECG
        lo, hi = max(p - half, 0), min(p + half, len(bp))
        r.append(lo + np.argmax(np.abs(bp[lo:hi])))
    return dict(lp=lp, bp=bp, der=der, sq=sq, mwi=mwi, cand=cand,
                thr=thr, sig=sig, r=np.unique(r))

res = pan_tompkins(noisy, fs)
r_idx = res['r']

# ---------------- 4. RR, HR, HRV ----------------
rr    = np.diff(r_idx) / fs                 # s
t_rr  = r_idx[1:] / fs
hr    = 60 / rr
rr_ms = rr * 1000
drr   = np.diff(rr_ms)
mean_rr = rr_ms.mean()
mean_hr = 60000 / mean_rr
sdnn  = np.std(rr_ms, ddof=1)
rmssd = np.sqrt(np.mean(drr ** 2))
pnn50 = 100 * np.mean(np.abs(drr) > 50)

fi = 4                                       # resample tachogram to 4 Hz
tt = np.arange(t_rr[0], t_rr[-1], 1 / fi)
rri = interp1d(t_rr, rr_ms, kind='cubic')(tt)
rri = rri - rri.mean()
f, pxx = welch(rri, fs=fi, nperseg=min(len(rri), 512))
lf_m = (f >= 0.04) & (f < 0.15)
hf_m = (f >= 0.15) & (f < 0.40)
lf = trapezoid(pxx[lf_m], f[lf_m]); hf = trapezoid(pxx[hf_m], f[hf_m])

# ---------------- 5. Compare with annotations ----------------
ann = wfdb.rdann(path, 'atr', sampto=DURATION * fs, **src)
ref = np.array([s for s, sy in zip(ann.sample, ann.symbol) if sy in 'NLRBAaJSVFejnE/fQ'])
tol, used, tp = int(0.05 * fs), set(), 0
for bt in ref:
    j = np.searchsorted(r_idx, bt)
    c = [k for k in (j - 1, j) if 0 <= k < len(r_idx)
         and abs(r_idx[k] - bt) <= tol and k not in used]
    if c:
        k = min(c, key=lambda k: abs(r_idx[k] - bt)); used.add(k); tp += 1
fn = len(ref) - tp; fp = len(r_idx) - tp
se = 100 * tp / (tp + fn); ppv = 100 * tp / (tp + fp)

print(f"Beats ref/det: {len(ref)}/{len(r_idx)}  TP={tp} FP={fp} FN={fn}")
print(f"Se={se:.2f}%  PPV={ppv:.2f}%")
print(f"Mean RR={mean_rr:.1f} ms  HR={mean_hr:.1f} bpm  SDNN={sdnn:.1f}  "
      f"RMSSD={rmssd:.1f}  pNN50={pnn50:.1f}%  LF={lf:.1f}  HF={hf:.1f}  LF/HF={lf/hf:.2f}")

# ---------------- 6. LaTeX tables ----------------
SPEC = '\\begin{tabular}{p{0.48\\columnwidth}p{0.40\\columnwidth}}\n'
def write_table(fname, head, rows):
    with open(fname, 'w') as fh:
        fh.write(SPEC + '\\toprule\n')
        fh.write(f'\\textbf{{{head[0]}}} & \\textbf{{{head[1]}}}\\\\\n\\midrule\n')
        for a_, b_ in rows:
            fh.write(f'{a_} & {b_}\\\\\n')
        fh.write('\\bottomrule\n\\end{tabular}\n')

write_table('table_detection.tex', ('Quantity', 'Value'), [
    ('Annotated beats', f'{len(ref)}'), ('Detected beats', f'{len(r_idx)}'),
    ('True positives', f'{tp}'), ('False positives', f'{fp}'),
    ('False negatives', f'{fn}'),
    ('Sensitivity', f'{se:.2f}\\%'), ('Positive predictivity', f'{ppv:.2f}\\%')])

write_table('table_hrv.tex', ('Parameter', 'Value'), [
    ('Mean RR', f'{mean_rr:.1f} ms'), ('Average heart rate', f'{mean_hr:.1f} bpm'),
    ('SDNN', f'{sdnn:.1f} ms'), ('RMSSD', f'{rmssd:.1f} ms'),
    ('pNN50', f'{pnn50:.1f}\\%'),
    ('LF power', f'{lf:.1f} ms$^2$'), ('HF power', f'{hf:.1f} ms$^2$'),
    ('LF/HF ratio', f'{lf/hf:.2f}')])

# ---------------- 7. Figures ----------------
sl = slice(int(SEG[0] * fs), int(SEG[1] * fs)); ts = t[sl]

def stack(fname, h, series):
    fig, axs = plt.subplots(len(series), 1, figsize=(3.5, h), sharex=True)
    for ax, (lab, y) in zip(np.atleast_1d(axs), series):
        ax.plot(ts, y[sl]); ax.set_ylabel(lab)
    ax.set_xlabel('Time (s)')
    fig.tight_layout(); fig.savefig(fname, dpi=300); plt.close(fig)

stack('fig1_signals.png', 3.0, [('Original (mV)', ecg), ('Noisy (mV)', noisy)])
stack('fig2_filters.png', 3.0, [('Low-pass (mV)', res['lp']), ('Band-pass (mV)', res['bp'])])
stack('fig3_stages.png', 4.2, [('Derivative', res['der']), ('Squared', res['sq']),
                               ('MWI', res['mwi'])])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
rs = r_idx[(r_idx >= sl.start) & (r_idx < sl.stop)]
a1.plot(ts, noisy[sl]); a1.plot(rs / fs, noisy[rs], 'rv', ms=3, label='R-peaks')
a1.set_ylabel('ECG (mV)'); a1.legend(loc='upper right')
m = (res['cand'] >= sl.start) & (res['cand'] < sl.stop)
a2.plot(ts, res['mwi'][sl], label='MWI')
a2.plot(res['cand'][m] / fs, res['thr'][m], 'g.--', ms=3, label='Threshold')
sg = res['sig'][(res['sig'] >= sl.start) & (res['sig'] < sl.stop)]
a2.plot(sg / fs, res['mwi'][sg], 'rx', ms=3, label='Accepted')
a2.set_ylabel('MWI'); a2.set_xlabel('Time (s)'); a2.legend(loc='upper right')
fig.tight_layout(); fig.savefig('fig4_rpeaks.png', dpi=300); plt.close(fig)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True)
a1.plot(t_rr, rr_ms, '.-', ms=2); a1.set_ylabel('RR (ms)')
a2.plot(t_rr, hr, '.-', ms=2); a2.set_ylabel('HR (bpm)'); a2.set_xlabel('Time (s)')
fig.tight_layout(); fig.savefig('fig5_tachogram.png', dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.plot(f, pxx); ax.set_xlim(0, 0.5)
ax.axvspan(0.04, 0.15, alpha=0.2, label='LF'); ax.axvspan(0.15, 0.40, alpha=0.2, label='HF')
ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('PSD (ms$^2$/Hz)'); ax.legend()
fig.tight_layout(); fig.savefig('fig6_psd.png', dpi=300); plt.close(fig)

!zip outputs.zip *.png *.tex
from google.colab import files
files.download('outputs.zip')
