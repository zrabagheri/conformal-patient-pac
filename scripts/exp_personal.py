"""Prototype: personal recalibration of conformal thresholds with the first k labelled
beats of a new patient, shrunk towards the population threshold (empirical Bayes).
Leave-one-patient-out over the 22 DS2 records; model trained on DS1 (fixed)."""
import numpy as np, pandas as pd

ALPHA = 0.10
d = np.load('results/ecg_probs_ds2.npz'); P, y, g = d['P'], d['y'], d['g']
s_true = 1 - P[np.arange(len(y)), y]          # nonconformity of the true label
pats = np.unique(g); rng = np.random.default_rng(0)

def cq(s, a=ALPHA):                            # conformal quantile, (n+1) rule
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(s)[k - 1]

def popq(sc, gc):                              # patient-weighted population quantile
    u, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]; o = np.argsort(sc); c = np.cumsum(w[o]) / (w.sum() + 1)
    i = np.searchsorted(c, 1 - ALPHA); return sc[o][min(i, len(sc) - 1)]

def person_quantile_pac(sc, gc, delta=0.10):   # 'person-quantile' baseline: per-patient
    qp = np.array([np.quantile(sc[gc == p], 1 - ALPHA) for p in np.unique(gc)])
    return cq(qp, delta)                       # (1-delta) conformal quantile over patients

rows = []
for K in (10, 20, 50, 100):
    for tp in pats:
        cal = g != tp
        sc, gc = s_true[cal], g[cal]
        q_pop = popq(sc, gc); q_pac = person_quantile_pac(sc, gc)
        # empirical-Bayes weight: between-patient var of per-patient quantiles vs
        # sampling var of a K-sample quantile (bootstrap within calibration patients)
        cps = [p for p in np.unique(gc) if (gc == p).sum() > K + 50]
        qfull = np.array([np.quantile(sc[gc == p], 1 - ALPHA) for p in cps])
        vk = np.mean([np.var([cq(rng.choice(sc[gc == p], K)) if cq(np.zeros(K)) < np.inf else 0
                              for _ in range(30)]) for p in cps])
        tau2 = max(np.var(qfull) - vk / 10, 1e-6)
        w = tau2 / (tau2 + vk)
        idx = np.flatnonzero(g == tp); own, rest = idx[:K], idx[K:]   # first K beats labelled
        q_own = cq(s_true[own])
        if not np.isfinite(q_own): q_own = s_true[own].max()
        q_shr = w * q_own + (1 - w) * q_pop
        for meth, q in [('population', q_pop), ('person-quantile PAC', q_pac),
                        ('own beats only', q_own), ('shrinkage (EB)', q_shr)]:
            S = P[rest] >= 1 - q
            cov = S[np.arange(len(rest)), y[rest]]
            rows.append(dict(K=K, patient=tp, method=meth, w=w, cov=cov.mean(), size=S.sum(1).mean(),
                             cov_abn=cov[y[rest] > 0].mean() if (y[rest] > 0).any() else np.nan))
r = pd.DataFrame(rows); r.to_csv('results/personal_proto.csv', index=False)
out = r.groupby(['K', 'method']).agg(mean_cov=('cov', 'mean'), below90=('cov', lambda c: (c < .9).mean()),
      below80=('cov', lambda c: (c < .8).mean()), worst=('cov', 'min'), size=('size', 'mean'),
      cov_abnormal=('cov_abn', 'mean'), w=('w', 'mean'))
print(out.round(3).to_string())
