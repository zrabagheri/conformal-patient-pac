"""WESAD wrist (Empatica E4) features in 60 s windows, 15 s step.
Labels: 1 baseline, 2 stress, 3 amusement (others dropped). One subject at a time:
extract the pickle, compute features, delete the extracted file to save disk."""
import numpy as np, pickle, zipfile, os, sys
from scipy.signal import find_peaks, butter, filtfilt

Z = 'data/wesad/WESAD.zip'; zf = zipfile.ZipFile(Z)
names = [n for n in zf.namelist() if n.endswith('.pkl')]
W, STEP = 60, 15
b, a = butter(2, [0.7 / 32, 3.5 / 32], 'band')
rows = []
for n in sorted(names):
    sid = int(os.path.basename(n)[1:-4])
    zf.extract(n, 'data/wesad/tmp'); p = os.path.join('data/wesad/tmp', n)
    d = pickle.load(open(p, 'rb'), encoding='latin1'); os.remove(p)
    wr = d['signal']['wrist']; lab = d['label']            # labels at 700 Hz
    bvp = filtfilt(b, a, wr['BVP'][:, 0]); eda = wr['EDA'][:, 0]; tmp = wr['TEMP'][:, 0]
    acc = np.linalg.norm(wr['ACC'], axis=1) / 64.0
    T = len(lab) / 700
    for t0 in np.arange(0, T - W, STEP):
        l = lab[int(t0 * 700):int((t0 + W) * 700)]
        if len(l) == 0 or not np.all(l == l[0]) or l[0] not in (1, 2, 3): continue
        sb = bvp[int(t0 * 64):int((t0 + W) * 64)]
        pk, _ = find_peaks(sb, distance=64 * 0.33)
        ibi = np.diff(pk) / 64; ibi = ibi[(ibi > 0.33) & (ibi < 1.5)]
        if len(ibi) < 20: continue
        hr = 60 / ibi
        se = eda[int(t0 * 4):int((t0 + W) * 4)]; st = tmp[int(t0 * 4):int((t0 + W) * 4)]
        sa = acc[int(t0 * 32):int((t0 + W) * 32)]; tt = np.arange(len(se)) / 4
        rows.append([sid, t0, l[0] - 1, hr.mean(), hr.std(), np.sqrt(np.mean(np.diff(ibi) ** 2)),
                     se.mean(), se.std(), np.polyfit(tt, se, 1)[0], se.max() - se.min(),
                     st.mean(), np.polyfit(np.arange(len(st)) / 4, st, 1)[0], sa.mean(), sa.std()])
    print(sid, sum(r[0] == sid for r in rows), flush=True)
A = np.array(rows, float)
np.savez_compressed('data/wesad_windows.npz', g=A[:, 0].astype(int), t=A[:, 1], y=A[:, 2].astype(int), X=A[:, 3:].astype(np.float32))
print(A.shape, np.bincount(A[:, 2].astype(int)))
