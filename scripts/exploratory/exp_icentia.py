"""Icentia11k: does patient-and-class PAC become practical when many patients are available?
Model trained on 500 patients; calibration on m patients (m = 10 ... 500) drawn from a pool of
500; test on the remaining 500 (fixed). 20 repetitions per m."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA, DELTA, K, MINB, R = 0.10, 0.10, 3, 5, 20
d = np.load('data/icentia_beats.npz'); X, y, g = d['X'], d['y'], d['g']
pats = np.unique(g); rng = np.random.default_rng(0); pp = rng.permutation(pats)
ntr = len(pats) // 3; trp, poolp, tsp = pp[:ntr], pp[ntr:2 * ntr], pp[2 * ntr:]
tr = np.isin(g, trp); w = (tr.sum() / (K * np.bincount(y[tr], minlength=K)))[y[tr]]
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(X[tr], y[tr], sample_weight=w)
pool = np.isin(g, poolp); ts = np.isin(g, tsp)
Pp, Pt = m.predict_proba(X[pool]), m.predict_proba(X[ts]); yp, gp, yt, gt = y[pool], g[pool], y[ts], g[ts]
sp = 1 - Pp[np.arange(len(yp)), yp]

def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def pq(v):
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - ALPHA))) - 1]
def maxfb(qs):
    q = cq(qs, DELTA); return qs.max() if (not np.isfinite(q) and len(qs)) else q
def wq(s, w):
    o = np.argsort(s); c = np.cumsum(w[o]) / (w.sum() + w.mean()); i = np.searchsorted(c, 1 - ALPHA)
    return np.inf if i >= len(s) else s[o][i]

def evaluate(T):
    S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
    df = pd.DataFrame(dict(c=cov, p=gt, k=yt))
    pk = df[df.groupby(['p', 'k']).c.transform('size') >= MINB].groupby(['p', 'k']).c.mean()
    r = dict(coverage=cov.mean(), size=S.sum(1).mean(), patient_below90=(df.groupby('p').c.mean() < .9).mean())
    for k, nm in enumerate('NSV'):
        sub = pk[pk.index.get_level_values('k') == k]; r[f'{nm}_patients_below90'] = (sub < .9).mean()
        r[f'cov_{nm}'] = cov[yt == k].mean()
    return r

rows = []
for M in (10, 25, 50, 100, 250, len(poolp)):
    for rep in range(R if M < len(poolp) else 1):
        cp = rng.choice(poolp, M, replace=False); c = np.isin(gp, cp); sc, yc, gc = sp[c], yp[c], gp[c]
        _, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True)
        T = {'marginal': np.full(K, cq(sc, ALPHA)),
             'patient-weighted class-cond.': np.array([wq(sc[yc == k], (1.0 / cnt[inv])[yc == k]) for k in range(K)]),
             'per-patient PAC': np.full(K, maxfb(np.array([pq(sc[gc == p]) for p in np.unique(gc)]))),
             'patient-and-class PAC': np.array([maxfb(np.array([pq(sc[(gc == p) & (yc == k)]) for p in np.unique(gc)
                                                               if ((gc == p) & (yc == k)).sum() >= MINB])) for k in range(K)])}
        npk = [sum(((gc == p) & (yc == k)).sum() >= MINB for p in np.unique(gc)) for k in range(K)]
        for meth, t in T.items():
            rows.append(dict(cal_patients=M, rep=rep, method=meth, S_pat=npk[1], V_pat=npk[2], **evaluate(t)))
res = pd.DataFrame(rows); res.to_csv('results/icentia.csv', index=False)
print('patients: train', len(trp), 'pool', len(poolp), 'test', len(tsp), '| test beats', np.bincount(yt))
print(res.groupby(['cal_patients', 'method']).mean(numeric_only=True).drop(columns='rep').round(3).to_string())
