"""Simultaneous patient-and-class PAC (new) vs per-class PAC and Bonferroni, Icentia11k (4,446 patients).

Target: P( every class k that the new patient has (>= MINB samples) is covered on >= 1-alpha of
its samples ) >= 1 - delta.
 - per-class PAC at delta: each class alone at 1-delta; jointly only >= 1 - K*delta.
 - Bonferroni: per-class PAC at delta/K.
 - Simultaneous (new): split calibration patients into A and B. From A, F_k = empirical CDF of the
   per-patient quantiles q_pk. For each patient in B, u_p = max over its classes of F_k(q_pk).
   U = conformal (1-delta) quantile of u over B; class threshold T_k = largest q_jk in A with F_k <= U.
   Valid because F_k is fixed given A and patients in B and the new patient are exchangeable."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA, DELTA, K, MINB, R = 0.10, 0.10, 3, 5, 50
d = np.load('data/icentia_beats2.npz'); y, g = d['y'], d['g']
pats = np.unique(g); rng0 = np.random.default_rng(0); pp = rng0.permutation(pats); n3 = len(pats) // 3
poolp, tsp = pp[n3:2 * n3], pp[2 * n3:]
pool, ts = np.isin(g, poolp), np.isin(g, tsp)
pr = np.load('results/icentia2_probs.npz')
yall, gall = np.r_[y[pool], y[ts]], np.r_[g[pool], g[ts]]; allp = np.r_[poolp, tsp]

def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def pq(v):
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - ALPHA))) - 1]

def per_patient_q(s, yy, gg):
    """dict patient -> array of q_pk (nan where the patient has < MINB samples of class k)"""
    out = {}
    df = pd.DataFrame(dict(s=s, k=yy, p=gg))
    for (p, k), grp in df.groupby(['p', 'k']):
        if len(grp) >= MINB: out.setdefault(p, np.full(K, np.nan))[k] = pq(grp.s.values)
    return out

def per_class(Q, dl):
    T = []
    for k in range(K):
        qs = np.array([v[k] for v in Q.values() if not np.isnan(v[k])])
        t = cq(qs, dl); T.append(qs.max() if (not np.isfinite(t) and len(qs)) else t)
    return np.array(T)

def simultaneous(QA, QB, dl):
    A = [np.sort([v[k] for v in QA.values() if not np.isnan(v[k])]) for k in range(K)]
    F = lambda k, q: np.searchsorted(A[k], q, side='right') / (len(A[k]) + 1)
    u = np.array([max(F(k, v[k]) for k in range(K) if not np.isnan(v[k])) for v in QB.values()])
    U = cq(u, dl)
    if not np.isfinite(U): return np.full(K, np.inf)
    T = []
    for k in range(K):
        cnt = int(np.sum((np.arange(1, len(A[k]) + 1) / (len(A[k]) + 1)) <= U))   # F_k(q) <= U  <=>  q < A[k][cnt]
        T.append(A[k][cnt] if cnt < len(A[k]) else np.inf)
    return np.array(T)

def simultaneous_full(Q, dl):
    """No split. Ranks among calibration patients, shifted by +1 to cover the unknown new patient.
    u+_p = max_k (R_pk + 1)/(n_k + 1);  U* = ceil((n+1)(1-delta))-th smallest u+  (n = calibration patients);
    T_k = A_k[c_k], c_k = floor(U*(n_k+2) - 1)  (A_k sorted class-k quantiles). See proof in the paper."""
    A = [np.sort([v[k] for v in Q.values() if not np.isnan(v[k])]) for k in range(K)]
    u = np.array([max((np.searchsorted(A[k], v[k], side='right') + 1) / (len(A[k]) + 1) for k in range(K) if not np.isnan(v[k]))
                  for v in Q.values()])
    n = len(u); j = int(np.ceil((n + 1) * (1 - dl)))
    if j > n: return np.full(K, np.inf)
    U = np.sort(u)[j - 1]
    T = []
    for k in range(K):
        c = int(np.floor(U * (len(A[k]) + 2) - 1 + 1e-12))   # new patient's rank is over n_k + 1 patients, denominator n_k + 2
        T.append(A[k][c] if c < len(A[k]) else np.inf)
    return np.array(T)

def evaluate(T, Pt, yt, gt):
    S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
    df = pd.DataFrame(dict(c=cov, p=gt, k=yt))
    pk = df[df.groupby(['p', 'k']).c.transform('size') >= MINB].groupby(['p', 'k']).c.mean()
    fail = (pk < 1 - ALPHA).groupby(level='p').any()
    rare = pk[pk.index.get_level_values('k') > 0]
    return dict(joint_fail=fail.mean(), rare_pairs_below=(rare < 1 - ALPHA).mean(), size=S.sum(1).mean(), coverage=cov.mean())

rows = []
for mname in ('gradient_boosting', '1D-CNN'):
    Pall = np.r_[pr[f'{mname}_pool'], pr[f'{mname}_test']]
    sall = 1 - Pall[np.arange(len(yall)), yall]
    Qall = per_patient_q(sall, yall, gall)
    rng = np.random.default_rng(5)
    for M in (25, 50, 100, 250, 500, 1000, 1482):
        for rep in range(R):
            perm = rng.permutation(allp); cp, tp_ = perm[:M], perm[M:]
            tmask = np.isin(gall, tp_); Pt, yt, gt = Pall[tmask], yall[tmask], gall[tmask]
            Q = {p: Qall[p] for p in cp if p in Qall}
            half = list(cp[: M // 2]); QA = {p: Q[p] for p in half if p in Q}; QB = {p: Q[p] for p in cp[M // 2:] if p in Q}
            T = {'per-class PAC (delta)': per_class(Q, DELTA), 'Bonferroni (delta/K)': per_class(Q, DELTA / K),
                 'simultaneous PAC, split': simultaneous(QA, QB, DELTA), 'simultaneous PAC, full (new)': simultaneous_full(Q, DELTA)}
            for meth, t in T.items():
                rows.append(dict(model=mname, cal_patients=M, rep=rep, method=meth, **evaluate(t, Pt, yt, gt)))
res = pd.DataFrame(rows); res.to_csv('results/joint.csv', index=False)
print(f'target: joint failure <= {DELTA:.0%}')
print(res.groupby(['model', 'cal_patients', 'method'])[['joint_fail', 'rare_pairs_below', 'size', 'coverage']].mean().round(3).to_string())
