"""Build beat-level dataset from MIT-BIH with record (patient) IDs.
Features: RR intervals (pre, post, local mean, ratio) + 48-sample downsampled MLII
waveform around the R peak. AAMI classes N,S,V,F,Q. Paced records excluded."""
import numpy as np, wfdb
from scipy.signal import butter, filtfilt

D = 'data/mitdb'
recs = [l.strip() for l in open(f'{D}/RECORDS')]
paced = {'102', '104', '107', '217'}
aami = {**{s: 0 for s in 'NLRej'}, **{s: 1 for s in 'AaJS'}, **{s: 2 for s in 'VE'},
        'F': 3, **{s: 4 for s in '/fQ'}}
b, a = butter(2, [0.5 / 180, 40 / 180], 'band')
X, y, g = [], [], []
for r in recs:
    if r in paced:
        continue
    rec = wfdb.rdrecord(f'{D}/{r}')
    ann = wfdb.rdann(f'{D}/{r}', 'atr')
    ch = rec.sig_name.index('MLII') if 'MLII' in rec.sig_name else 0
    sig = filtfilt(b, a, rec.p_signal[:, ch])
    idx = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in aami]
    samp = np.array([s for s, _ in idx]); lab = np.array([aami[c] for _, c in idx])
    rr = np.diff(samp) / 360.0
    loc = np.convolve(rr, np.ones(10) / 10, 'same')
    for i in range(1, len(samp) - 1):
        s = samp[i]
        if s - 90 < 0 or s + 144 > len(sig):
            continue
        w = sig[s - 90:s + 144:5]  # 234 samples -> ~47 points
        w = (w - w.mean()) / (w.std() + 1e-6)
        pre, post = rr[i - 1], rr[i]
        X.append(np.r_[pre, post, loc[i - 1], pre / (loc[i - 1] + 1e-6), post / pre, w])
        y.append(lab[i]); g.append(int(r))
X = np.array(X, np.float32); y = np.array(y); g = np.array(g)
np.savez_compressed('data/ecg_beats.npz', X=X, y=y, g=g)
print(X.shape, np.bincount(y), len(np.unique(g)))
