"""WESAD (wrist, 15 subjects, 3 classes): the same questions as for ECG.
Each repetition: 7 training subjects, 6 calibration subjects, 2 test subjects (50 reps).
A) calibration windows from training subjects vs from new subjects
B) method comparison (marginal, subject-weighted class-cond., per-subject PAC, Dunn, proposed)
C) personal calibration with the first K windows of the test subject"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA, DELTA, K, R = 0.10, 0.10, 3, 50
d = np.load('data/wesad_windows.npz'); X, y, g, t = d['X'], d['y'], d['g'], d['t']
def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def wq(s, w, a=ALPHA):
    if len(s) == 0: return np.inf
    o = np.argsort(s); s, w = s[o], w[o]; c = np.cumsum(w) / (w.sum() + w.mean())
    i = np.searchsorted(c, 1 - a); return np.inf if i >= len(s) else s[i]
def pw(gc):
    u, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True); return 1.0 / cnt[inv]
def pq(v, a=ALPHA):
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - a))) - 1]
def maxfb(qs, dl):
    q = cq(qs, dl); return qs.max() if (not np.isfinite(q) and len(qs)) else q

def thresholds(Pc, yc, gc, rng):
    sc = 1 - Pc[np.arange(len(yc)), yc]; T = {}
    T['marginal'] = np.full(K, wq(sc, np.ones_like(sc)))
    T['subject-weighted class-cond.'] = np.array([wq(sc[yc == k], pw(gc[yc == k])) for k in range(K)])
    T['per-subject PAC'] = np.full(K, maxfb(np.array([pq(sc[gc == p]) for p in np.unique(gc)]), DELTA))
    pats = np.unique(gc); qs = []
    for _ in range(200):
        pick = [rng.choice(np.flatnonzero(gc == p)) for p in pats]; qs.append(cq(sc[pick], ALPHA))
    T['repeated subsampling (Dunn)'] = np.full(K, np.median(qs))
    T['subject-and-class PAC (proposed)'] = np.array([maxfb(np.array(
        [pq(sc[(gc == p) & (yc == k)]) for p in np.unique(gc[yc == k]) if ((gc == p) & (yc == k)).sum() >= 5]), DELTA)
        for k in range(K)])
    return T

def evaluate(T, Pt, yt, gt):
    S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
    r = dict(coverage=cov.mean(), size=S.sum(1).mean())
    for k, nm in enumerate(['base', 'stress', 'amuse']): r[f'cov_{nm}'] = cov[yt == k].mean()
    df = pd.DataFrame(dict(c=cov, p=gt, k=yt)); pk = df.groupby(['p', 'k']).c.mean()
    r['subject_below90'] = (df.groupby('p').c.mean() < .9).mean(); r['subjectclass_below90'] = (pk < .9).mean()
    return r

def fit(Xa, ya, seed):
    w = (len(ya) / (K * np.bincount(ya, minlength=K)))[ya]
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=seed).fit(Xa, ya, sample_weight=w)

rows = []; rng = np.random.default_rng(0); subs = np.unique(g)
for r in range(R):
    pp = rng.permutation(subs); trs, cas, tss = pp[:7], pp[7:13], pp[13:]
    tr = np.isin(g, trs); ca = np.isin(g, cas); ts = np.isin(g, tss)
    m = fit(X[tr], y[tr], r); Pc, Pt = m.predict_proba(X[ca]), m.predict_proba(X[ts])
    for meth, T in thresholds(Pc, y[ca], g[ca], rng).items():
        rows.append(dict(part='B', rep=r, method=meth, **evaluate(T, Pt, y[ts], g[ts])))
    # A: calibration windows from the training subjects (held out from fitting)
    idx = rng.permutation(np.flatnonzero(tr)); cA, fA = idx[:len(idx) // 4], idx[len(idx) // 4:]
    mA = fit(X[fA], y[fA], r); PcA = mA.predict_proba(X[cA]); PtA = mA.predict_proba(X[ts])
    q = cq(1 - PcA[np.arange(len(cA)), y[cA]], ALPHA)
    rows.append(dict(part='A', rep=r, method='calibrate on training subjects', **evaluate(np.full(K, q), PtA, y[ts], g[ts])))
    PcN = mA.predict_proba(X[ca]); q = cq(1 - PcN[np.arange(ca.sum()), y[ca]], ALPHA)
    rows.append(dict(part='A', rep=r, method='calibrate on new subjects', **evaluate(np.full(K, q), PtA, y[ts], g[ts])))
    # C: personal calibration from the first KW windows of each test subject
    for KW in (10, 20):
        for s_ in tss:
            idx = np.flatnonzero(g == s_); idx = idx[np.argsort(t[idx])]; own, rest = idx[:KW], idx[KW:]
            Po = m.predict_proba(X[own]); q = cq(1 - Po[np.arange(KW), y[own]], ALPHA)
            if not np.isfinite(q): q = (1 - Po[np.arange(KW), y[own]]).max()
            rr = evaluate(np.full(K, q), m.predict_proba(X[rest]), y[rest], g[rest])
            rr.update(own_classes=len(np.unique(y[own])))
            rows.append(dict(part=f'C first {KW} windows', rep=r, method='personal (early windows)', **rr))
res = pd.DataFrame(rows); res.to_csv('results/wesad.csv', index=False)
cols = ['coverage', 'size', 'cov_base', 'cov_stress', 'cov_amuse', 'subject_below90', 'subjectclass_below90']
print(f'windows={len(y)}, classes={np.bincount(y)}')
print(res.groupby(['part', 'method'])[cols].mean().round(3).to_string())
print('C: share of early windows with a single class:', res[res.part.str.startswith('C')].groupby('part').own_classes.apply(lambda s: (s == 1).mean()).round(2).to_dict())
