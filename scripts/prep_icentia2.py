"""Icentia11k: first segment (~70 min, 250 Hz, single lead) of N patients.
Downloads in parallel, extracts the same beat features as MIT-BIH (resampled to 360 Hz),
keeps every S and V beat and a random 400 N beats per patient, deletes raw files."""
import numpy as np, wfdb, os, sys, subprocess, concurrent.futures as cf
from scipy.signal import butter, filtfilt

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
SEGS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
OUT = sys.argv[3] if len(sys.argv) > 3 else 'data/icentia_beats.npz'
BASE = 'https://physionet.org/files/icentia11k-continuous-ecg/1.0'
D = 'data/icentia'; FS0, FS = 250, 360
b, a = butter(2, [0.5 / 180, 40 / 180], 'band'); lab_map = {'N': 0, 'S': 1, 'V': 2}

def get(arg):
    pid, seg = arg; rec = f'p{pid:05d}_s{seg:02d}'; sub = f'p{pid // 1000:02d}/p{pid:05d}'
    for ext in ('hea', 'atr', 'dat'):
        out = f'{D}/{rec}.{ext}'
        if not os.path.exists(out):
            subprocess.run(['curl', '-sfL', '--retry', '4', '--retry-delay', '3', '-m', '300', '-o', out, f'{BASE}/{sub}/{rec}.{ext}'], check=False)
    return pid, rec

def feats(pid, rec, rng):
    try:
        r = wfdb.rdrecord(f'{D}/{rec}'); an = wfdb.rdann(f'{D}/{rec}', 'atr')
    except Exception:
        return None
    x0 = r.p_signal[:, 0]; t0 = np.arange(len(x0)) / FS0; t1 = np.arange(0, t0[-1], 1 / FS)
    sig = filtfilt(b, a, np.interp(t1, t0, x0))
    idx = [(int(round(s * FS / FS0)), c) for s, c in zip(an.sample, an.symbol) if c in lab_map]
    if len(idx) < 50: return None
    samp = np.array([s for s, _ in idx]); lab = np.array([lab_map[c] for _, c in idx])
    rr = np.diff(samp) / FS; loc = np.convolve(rr, np.ones(10) / 10, 'same')
    cand = np.arange(1, len(samp) - 1)
    nidx = cand[lab[cand] == 0]; keep = np.r_[cand[lab[cand] > 0], rng.choice(nidx, min(200, len(nidx)), replace=False)]
    X, y = [], []
    for i in np.sort(keep):
        s = samp[i]
        if s - 90 < 0 or s + 144 > len(sig): continue
        w = sig[s - 90:s + 144:5]; w = (w - w.mean()) / (w.std() + 1e-6); pre, post = rr[i - 1], rr[i]
        X.append(np.r_[pre, post, loc[i - 1], pre / (loc[i - 1] + 1e-6), post / pre, w]); y.append(lab[i])
    for ext in ('hea', 'atr', 'dat'):
        try: os.remove(f'{D}/{rec}.{ext}')
        except OSError: pass
    return np.array(X, np.float32), np.array(y), np.full(len(y), pid)

rng = np.random.default_rng(0); out = []
jobs = [(p, s_) for p in range(N) for s_ in range(SEGS)]
failed = 0
for start in range(0, len(jobs), 200):
    chunk = jobs[start:start + 200]
    with cf.ThreadPoolExecutor(8) as ex: got = list(ex.map(get, chunk))
    for pid, rec in got:
        f = feats(pid, rec, rng)
        if f is None:                                   # retry once from scratch
            for ext in ('hea', 'atr', 'dat'):
                try: os.remove(f'{D}/{rec}.{ext}')
                except OSError: pass
            get((pid, int(rec[-2:]))); f = feats(pid, rec, rng)
        if f is not None: out.append(f)
        else:
            failed += 1
            for ext in ('hea', 'atr', 'dat'):
                try: os.remove(f'{D}/{rec}.{ext}')
                except OSError: pass
    print(start + len(chunk), 'segments done, failed so far', failed, flush=True)
X = np.concatenate([o[0] for o in out]); y = np.concatenate([o[1] for o in out]); g = np.concatenate([o[2] for o in out])
np.savez_compressed(OUT, X=X, y=y, g=g)
print('failed segments', failed); print(X.shape, np.bincount(y, minlength=3), 'patients', len(np.unique(g)),
      'patients with >=5 S:', sum((y[g == p] == 1).sum() >= 5 for p in np.unique(g)),
      'with >=5 V:', sum((y[g == p] == 2).sum() >= 5 for p in np.unique(g)))
