"""INCART (St Petersburg) 12-lead Holter extracts: 75 records from 32 patients.
Lead II resampled 257 -> 360 Hz, then the same beat features as MIT-BIH. Group = patient."""
import numpy as np, wfdb, re, glob, os
from scipy.signal import butter, filtfilt

D = 'data/incartdb'; FS0, FS = 257, 360
aami = {**{s: 0 for s in 'NLRej'}, **{s: 1 for s in 'AaJS'}, **{s: 2 for s in 'VE'}, 'F': 3, **{s: 4 for s in '/fQ'}}
b, a = butter(2, [0.5 / 180, 40 / 180], 'band')
X, y, g, rec_id = [], [], [], []
for h in sorted(glob.glob(f'{D}/I*.hea')):
    r = os.path.basename(h)[:-4]
    pid = int(re.search(r'patient\s+(\d+)', open(h).read()).group(1))
    rec = wfdb.rdrecord(f'{D}/{r}'); ann = wfdb.rdann(f'{D}/{r}', 'atr')
    x0 = rec.p_signal[:, rec.sig_name.index('II')]
    t0 = np.arange(len(x0)) / FS0; t1 = np.arange(0, t0[-1], 1 / FS)
    sig = filtfilt(b, a, np.interp(t1, t0, x0))
    idx = [(int(round(s * FS / FS0)), c) for s, c in zip(ann.sample, ann.symbol) if c in aami]
    samp = np.array([s for s, _ in idx]); lab = np.array([aami[c] for _, c in idx])
    rr = np.diff(samp) / FS; loc = np.convolve(rr, np.ones(10) / 10, 'same')
    for i in range(1, len(samp) - 1):
        s = samp[i]
        if s - 90 < 0 or s + 144 > len(sig): continue
        w = sig[s - 90:s + 144:5]; w = (w - w.mean()) / (w.std() + 1e-6)
        pre, post = rr[i - 1], rr[i]
        X.append(np.r_[pre, post, loc[i - 1], pre / (loc[i - 1] + 1e-6), post / pre, w])
        y.append(lab[i]); g.append(pid); rec_id.append(int(r[1:]))
X = np.array(X, np.float32); y = np.array(y); g = np.array(g); rec_id = np.array(rec_id)
np.savez_compressed('data/incart_beats.npz', X=X, y=y, g=g, rec=rec_id)
print(X.shape, np.bincount(y, minlength=5), 'patients', len(np.unique(g)), 'records', len(np.unique(rec_id)))
