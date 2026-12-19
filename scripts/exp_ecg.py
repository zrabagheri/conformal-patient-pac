"""Conformal prediction sets for heartbeat classes: does coverage hold for new patients?"""
import numpy as np, pandas as pd, sys
from sklearn.ensemble import HistGradientBoostingClassifier

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ALPHA = 0.10
d = np.load('data/ecg_beats.npz'); X, y, g = d['X'], d['y'], d['g']
keep = y < 4; X, y, g = X[keep], y[keep], g[keep]          # drop Q (15 beats)
DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
DS2 = [100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234]
K = 4; names = ['N', 'S', 'V', 'F']
rng = np.random.default_rng(SEED)

def fit(Xtr, ytr):
    w = (len(ytr) / (K * np.bincount(ytr, minlength=K)))[ytr]   # class-balanced weights
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED)
    return m.fit(Xtr, ytr, sample_weight=w)

def qhat(s, a=ALPHA):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(s)[k - 1]

def sets_standard(Pc, yc, Pt):
    return Pt >= 1 - qhat(1 - Pc[np.arange(len(yc)), yc])

def sets_mondrian(Pc, yc, Pt):
    S = np.zeros_like(Pt, bool)
    for k in range(K):
        q = qhat(1 - Pc[yc == k, k]); S[:, k] = Pt[:, k] >= 1 - q
    return S

def sets_patient(Pc, yc, gc, Pt, B=200):
    """Patient-level calibration: draw one beat per calibration patient, take the
    conformal quantile, average the resulting thresholds over B draws."""
    s = 1 - Pc[np.arange(len(yc)), yc]
    pats = np.unique(gc); qs = []
    for _ in range(B):
        pick = [rng.choice(np.flatnonzero(gc == p)) for p in pats]
        qs.append(qhat(s[pick]))
    q = np.median(qs)
    return Pt >= 1 - q

def summarise(S, yt, gt, setting, method):
    cov = S[np.arange(len(yt)), yt]
    row = dict(setting=setting, method=method, coverage=cov.mean(), size=S.sum(1).mean(),
               empty=(S.sum(1) == 0).mean())
    for k in range(K):
        row[f'cov_{names[k]}'] = cov[yt == k].mean()
    pc = pd.Series(cov).groupby(gt).mean()
    row.update(pat_min=pc.min(), pat_q10=pc.quantile(.1), pat_below=(pc < 1 - ALPHA).mean())
    return row

rows = []
tr1 = np.isin(g, DS1); te2 = np.isin(g, DS2)

# Setting A: calibration beats from the SAME patients as training (beat-level split)
idx1 = np.flatnonzero(tr1); rng.shuffle(idx1)
cal_A, fit_A = idx1[:len(idx1) // 5], idx1[len(idx1) // 5:]
mA = fit(X[fit_A], y[fit_A])
PcA = mA.predict_proba(X[cal_A]); Pt = mA.predict_proba(X[te2])
for meth, S in [('standard', sets_standard(PcA, y[cal_A], Pt)),
                ('class-conditional', sets_mondrian(PcA, y[cal_A], Pt))]:
    rows.append(summarise(S, y[te2], g[te2], 'A: calibrate on training patients', meth))

# Setting B: model on DS1; DS2 patients split into calibration / test patients
mB = fit(X[tr1], y[tr1])
P2 = mB.predict_proba(X[te2]); y2, g2 = y[te2], g[te2]
pats = np.array(DS2); rng.shuffle(pats)
cp, tp = pats[:11], pats[11:]
c, t = np.isin(g2, cp), np.isin(g2, tp)
for meth, S in [('standard', sets_standard(P2[c], y2[c], P2[t])),
                ('class-conditional', sets_mondrian(P2[c], y2[c], P2[t])),
                ('patient-level', sets_patient(P2[c], y2[c], g2[c], P2[t]))]:
    rows.append(summarise(S, y2[t], g2[t], 'B: calibrate on new patients', meth))

out = pd.DataFrame(rows); out['seed'] = SEED
out.to_csv(f'results/ecg_seed{SEED}.csv', index=False)
print(out.round(3).to_string())
