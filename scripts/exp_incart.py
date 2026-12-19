"""INCART replication.
E1  model + calibration from MIT-BIH, test on INCART (cross-database shift).
E2  model from MIT-BIH; calibrate on INCART patients, test on other INCART patients (50 splits),
    comparing marginal / patient-weighted / class-conditional / both / per-patient PAC /
    Dunn et al. repeated subsampling.
E3  model trained on INCART patients; calibration beats from the SAME patients (beat split)
    vs calibration on NEW patients; test on unseen patients (10 splits)."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA, K = 0.10, 4
m = np.load('data/ecg_beats.npz'); Xm, ym, gm = m['X'], m['y'], m['g']; k_ = ym < 4; Xm, ym, gm = Xm[k_], ym[k_], gm[k_]
c = np.load('data/incart_beats.npz'); Xi, yi, gi = c['X'], c['y'], c['g']; k_ = yi < 4; Xi, yi, gi = Xi[k_], yi[k_], gi[k_]
DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]

def fit(X, y, seed=0):
    w = (len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1)))[y]
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=seed).fit(X, y, sample_weight=w)

def wq(s, w, a=ALPHA):
    if len(s) == 0: return np.inf
    o = np.argsort(s); s, w = s[o], w[o]; c = np.cumsum(w) / (w.sum() + w.mean())
    i = np.searchsorted(c, 1 - a); return np.inf if i >= len(s) else s[i]

def cq(s, a=ALPHA):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (k > n or n == 0) else np.sort(s)[k - 1]

def pw(gc):
    u, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True); return 1.0 / cnt[inv]

def thresholds(Pc, yc, gc, rng):
    sc = 1 - Pc[np.arange(len(yc)), yc]; T = {}
    T['marginal'] = np.full(K, wq(sc, np.ones_like(sc)))
    T['patient-weighted'] = np.full(K, wq(sc, pw(gc)))
    T['class-conditional'] = np.array([wq(sc[yc == k], np.ones((yc == k).sum())) for k in range(K)])
    T['patient-weighted class-cond.'] = np.array([wq(sc[yc == k], pw(gc[yc == k])) for k in range(K)])
    qp = [np.quantile(sc[gc == p], 1 - ALPHA) for p in np.unique(gc)]          # per-patient PAC (delta=0.1)
    T['per-patient PAC'] = np.full(K, cq(np.array(qp), 0.10))
    pats = np.unique(gc); qs = []                                                # Dunn et al. repeated subsampling
    for _ in range(200):
        pick = [rng.choice(np.flatnonzero(gc == p)) for p in pats]; qs.append(cq(sc[pick]))
    T['repeated subsampling (Dunn)'] = np.full(K, np.median(qs))
    return T

def score(T, Pt, yt, gt):
    S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
    r = dict(coverage=cov.mean(), size=S.sum(1).mean())
    for k, nm in enumerate('NSVF'): r[f'cov_{nm}'] = cov[yt == k].mean() if (yt == k).any() else np.nan
    pc = pd.Series(cov).groupby(gt).mean(); r['pat_below90'] = (pc < .9).mean(); r['pat_min'] = pc.min()
    return r

rows = []; rng = np.random.default_rng(0)
mod = fit(Xm, ym)                                  # all 44 MIT-BIH records
Pi = mod.predict_proba(Xi)
# E1: calibrate on MIT-BIH DS2 beats (model refit on DS1 to keep calibration out of training)
mod1 = fit(Xm[np.isin(gm, DS1)], ym[np.isin(gm, DS1)]); c2 = ~np.isin(gm, DS1)
T = thresholds(mod1.predict_proba(Xm[c2]), ym[c2], gm[c2], rng); Pi1 = mod1.predict_proba(Xi)
for meth, t in T.items(): rows.append(dict(exp='E1 calibrate MIT-BIH, test INCART', rep=0, method=meth, **score(t, Pi1, yi, gi)))
# E2
pats = np.unique(gi)
for r in range(50):
    pp = rng.permutation(pats); cal, tst = np.isin(gi, pp[:16]), np.isin(gi, pp[16:])
    T = thresholds(Pi[cal], yi[cal], gi[cal], rng)
    for meth, t in T.items(): rows.append(dict(exp='E2 calibrate on new INCART patients', rep=r, method=meth, **score(t, Pi[tst], yi[tst], gi[tst])))
# E3
for r in range(10):
    pp = rng.permutation(pats); trp, calp, tsp = pp[:16], pp[16:24], pp[24:]
    tr = np.flatnonzero(np.isin(gi, trp)); rng.shuffle(tr); calA, fitA = tr[:len(tr) // 5], tr[len(tr) // 5:]
    mA = fit(Xi[fitA], yi[fitA], r); ts = np.isin(gi, tsp); Pt = mA.predict_proba(Xi[ts])
    for setting, ci in [('same patients as training', calA), ('new patients', np.flatnonzero(np.isin(gi, calp)))]:
        Pc = mA.predict_proba(Xi[ci]); sc = 1 - Pc[np.arange(len(ci)), yi[ci]]
        rows.append(dict(exp=f'E3 calibration beats from {setting}', rep=r, method='marginal',
                         **score(np.full(K, cq(sc)), Pt, yi[ts], gi[ts])))
res = pd.DataFrame(rows); res.to_csv('results/incart.csv', index=False)
cols = ['coverage', 'size', 'cov_N', 'cov_S', 'cov_V', 'cov_F', 'pat_below90', 'pat_min']
print(res.groupby(['exp', 'method'])[cols].mean().round(3).to_string())
