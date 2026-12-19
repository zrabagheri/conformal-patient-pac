"""Robustness on Icentia11k (100 calibration patients, 20 reps): target level alpha, PAC level
delta, score function (LAC vs APS) and base model (gradient boosting vs logistic regression)."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

K, MINB, R, M = 3, 5, 20, 100
d = np.load('data/icentia_beats.npz'); X, y, g = np.clip(np.nan_to_num(d['X'], nan=0.0), -1e3, 1e3), d['y'], d['g']
pats = np.unique(g); rng = np.random.default_rng(0); pp = rng.permutation(pats); n3 = len(pats) // 3
trp, poolp, tsp = pp[:n3], pp[n3:2 * n3], pp[2 * n3:]
tr, pool, ts = np.isin(g, trp), np.isin(g, poolp), np.isin(g, tsp)
w = (tr.sum() / (K * np.bincount(y[tr], minlength=K)))[y[tr]]
models = {'gradient boosting': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0),
          'logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))}

def scores(P, kind):
    if kind == 'LAC': return 1 - P
    srt = -np.sort(-P, 1); cum = np.cumsum(srt, 1)               # APS (deterministic)
    rank = (-P).argsort(1).argsort(1); return np.take_along_axis(cum, rank, 1)

def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def pq(v, a):
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - a))) - 1]
def maxfb(qs, dl):
    q = cq(qs, dl); return qs.max() if (not np.isfinite(q) and len(qs)) else q

def evaluate(T, St, yt, gt, alpha):
    S = St <= T[None, :]; cov = S[np.arange(len(yt)), yt]
    df = pd.DataFrame(dict(c=cov, p=gt, k=yt))
    pk = df[df.groupby(['p', 'k']).c.transform('size') >= MINB].groupby(['p', 'k']).c.mean()
    ab = pk[pk.index.get_level_values('k') > 0]
    return dict(coverage=cov.mean(), size=S.sum(1).mean(), abn_patients_below=(ab < 1 - alpha).mean(),
                patients_below=(df.groupby('p').c.mean() < 1 - alpha).mean())

rows = []
for mname, mod in models.items():
    mod.fit(X[tr], y[tr], **({'histgradientboostingclassifier__sample_weight': w} if False else
                              ({'sample_weight': w} if mname == 'gradient boosting' else {'logisticregression__sample_weight': w})))
    Pp, Pt = mod.predict_proba(X[pool]), mod.predict_proba(X[ts])
    for kind in ('LAC', 'APS'):
        Sp, St = scores(Pp, kind), scores(Pt, kind); sp = Sp[np.arange(pool.sum()), y[pool]]
        for alpha, delta in [(0.10, 0.10), (0.05, 0.10), (0.20, 0.10), (0.10, 0.05), (0.10, 0.20)]:
            if mname != 'gradient boosting' and (alpha, delta) != (0.10, 0.10): continue
            if kind == 'APS' and (alpha, delta) != (0.10, 0.10): continue
            for rep in range(R):
                cp = rng.choice(poolp, M, replace=False); c = np.isin(g[pool], cp)
                sc, yc, gc = sp[c], y[pool][c], g[pool][c]
                T = {'per-patient PAC': np.full(K, maxfb(np.array([pq(sc[gc == p], alpha) for p in np.unique(gc)]), delta)),
                     'patient-and-class PAC': np.array([maxfb(np.array([pq(sc[(gc == p) & (yc == k)], alpha) for p in np.unique(gc)
                                                         if ((gc == p) & (yc == k)).sum() >= MINB]), delta) for k in range(K)]),
                     'marginal': np.full(K, cq(sc, alpha))}
                for meth, t in T.items():
                    rows.append(dict(model=mname, score=kind, alpha=alpha, delta=delta, rep=rep, method=meth,
                                     **evaluate(t, St, y[ts], g[ts], alpha)))
res = pd.DataFrame(rows); res.to_csv('results/robust.csv', index=False)
print(res.groupby(['model', 'score', 'alpha', 'delta', 'method'])[['coverage', 'size', 'abn_patients_below', 'patients_below']].mean().round(3).to_string())
