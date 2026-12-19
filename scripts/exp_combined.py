"""Patient-and-class PAC conformal (proposed).
For each calibration patient p and class k, q_{p,k} = within-patient (1-alpha) quantile of the
true-label scores of p's class-k beats. Class-k threshold = conformal (1-delta) quantile of
{q_{p,k}} over calibration patients who have class k. If patients are exchangeable, a new
patient's own q_{new,k} is <= T_k with probability >= 1-delta, i.e. with probability >= 1-delta
at least (1-alpha) of that patient's class-k beats are covered. Classes seen in too few
patients (n_k < 1/delta - 1) get T_k = inf (always included): the honest answer.
Compared with the existing methods on MIT-BIH (DS2) and INCART, 50 patient splits each."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA, DELTA, K, R = 0.10, 0.10, 4, 50
def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def wq(s, w, a=ALPHA):
    if len(s) == 0: return np.inf
    o = np.argsort(s); s, w = s[o], w[o]; c = np.cumsum(w) / (w.sum() + w.mean())
    i = np.searchsorted(c, 1 - a); return np.inf if i >= len(s) else s[i]
def pw(gc):
    u, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True); return 1.0 / cnt[inv]
def pq(v, a=ALPHA):  # within-patient quantile so that >= 1-a of v are <= it
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - a))) - 1]

def thresholds(Pc, yc, gc, rng):
    sc = 1 - Pc[np.arange(len(yc)), yc]; T = {}
    T['marginal'] = np.full(K, wq(sc, np.ones_like(sc)))
    T['patient-weighted class-cond.'] = np.array([wq(sc[yc == k], pw(gc[yc == k])) for k in range(K)])
    T['per-patient PAC'] = np.full(K, cq(np.array([pq(sc[gc == p]) for p in np.unique(gc)]), DELTA))
    pats = np.unique(gc); qs = []
    for _ in range(200):
        pick = [rng.choice(np.flatnonzero(gc == p)) for p in pats]; qs.append(cq(sc[pick], ALPHA))
    T['repeated subsampling (Dunn)'] = np.full(K, np.median(qs))
    for MIN in (1, 5, 20):
        Tk = []
        for k in range(K):
            qs = np.array([pq(sc[(gc == p) & (yc == k)]) for p in np.unique(gc[yc == k]) if ((gc == p) & (yc == k)).sum() >= MIN])
            t = cq(qs, DELTA)
            if not np.isfinite(t) and len(qs): t = qs.max()     # few patients: use max (level n/(n+1))
            Tk.append(t)
        T[f'patient-and-class PAC (min {MIN} beats)'] = np.array(Tk)
    return T

def evaluate(T, Pt, yt, gt):
    S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
    r = dict(coverage=cov.mean(), size=S.sum(1).mean())
    for k, nm in enumerate('NSVF'): r[f'cov_{nm}'] = cov[yt == k].mean() if (yt == k).any() else np.nan
    df = pd.DataFrame(dict(c=cov, p=gt, k=yt))
    pk = df.groupby(['p', 'k']).c.mean(); pa = df.groupby('p').c.mean()
    r['patient_below90'] = (pa < .9).mean()
    r['patientclass_below90'] = (pk < .9).mean()
    r['abn_patientclass_below90'] = (pk[pk.index.get_level_values('k') > 0] < .9).mean()
    return r

DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
m = np.load('data/ecg_beats.npz'); Xm, ym, gm = m['X'], m['y'], m['g']; kk = ym < 4; Xm, ym, gm = Xm[kk], ym[kk], gm[kk]
c = np.load('data/incart_beats.npz'); Xi, yi, gi = c['X'], c['y'], c['g']; kk = yi < 4; Xi, yi, gi = Xi[kk], yi[kk], gi[kk]
def fit(X, y):
    w = (len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1)))[y]
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(X, y, sample_weight=w)
pr = np.load('results/ecg_probs_ds2.npz')
datasets = {'MIT-BIH (DS2)': (pr['P'], pr['y'], pr['g'], 11)}
datasets['INCART'] = (fit(Xm, ym).predict_proba(Xi), yi, gi, 16)
rows = []; rng = np.random.default_rng(0)
for name, (P, y, g, ncal) in datasets.items():
    pats = np.unique(g)
    for r in range(R):
        pp = rng.permutation(pats); cal, tst = np.isin(g, pp[:ncal]), np.isin(g, pp[ncal:])
        for meth, T in thresholds(P[cal], y[cal], g[cal], rng).items():
            rows.append(dict(data=name, rep=r, method=meth, **evaluate(T, P[tst], y[tst], g[tst]),
                             inf_classes=int(np.isinf(T).sum()) if meth.startswith('patient-and') else 0))
res = pd.DataFrame(rows); res.to_csv('results/combined.csv', index=False)
cols = ['coverage', 'size', 'cov_S', 'cov_V', 'cov_F', 'patient_below90', 'patientclass_below90', 'abn_patientclass_below90', 'inf_classes']
print(res.groupby(['data', 'method'])[cols].mean().round(3).to_string())
