"""Personalise only where the patient's own early beats are informative.
Per-class thresholds: abnormal classes (S, V, F) keep a population, patient-weighted
class-conditional threshold (optionally the per-patient PAC version); the normal class N
is personalised by shrinking the population N threshold towards the quantile of the
patient's own first K labelled normal beats (empirical Bayes weight)."""
import numpy as np, pandas as pd

ALPHA, DELTA = 0.10, 0.10; KCL = 4
d = np.load('results/ecg_probs_ds2.npz'); P, y, g = d['P'], d['y'], d['g']
pats = np.unique(g); rng = np.random.default_rng(0)

def cq(s, a=ALPHA):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n or n == 0 else np.sort(s)[k - 1]

def pwq(s, gg, a=ALPHA):                       # patient-weighted conformal quantile
    if len(s) == 0: return np.inf
    u, inv, cnt = np.unique(gg, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]; o = np.argsort(s); c = np.cumsum(w[o]) / (w.sum() + 1)
    i = np.searchsorted(c, 1 - a); return np.inf if i >= len(s) else s[o][i]

def pacq(s, gg, a=ALPHA, dl=DELTA):            # per-patient quantiles, then (1-delta) over patients
    qs = [np.quantile(s[gg == p], 1 - a) for p in np.unique(gg) if (gg == p).sum() >= 5]
    return cq(np.array(qs), dl) if len(qs) else np.inf

def evaluate(Q, rest):
    S = P[rest] >= 1 - Q[None, :]
    cov = S[np.arange(len(rest)), y[rest]]
    ab = y[rest] > 0
    return cov.mean(), S.sum(1).mean(), (cov[ab].mean() if ab.any() else np.nan)

rows = []
for K in (20, 50, 100):
    for tp in pats:
        cal = g != tp; Pc, yc, gc = P[cal], y[cal], g[cal]
        sc = 1 - Pc[np.arange(len(yc)), yc]
        Qcc = np.array([pwq(sc[yc == k], gc[yc == k]) for k in range(KCL)])     # class-cond, patient-weighted
        Qpac = np.array([pacq(sc[yc == k], gc[yc == k]) for k in range(KCL)])  # class-cond PAC
        Qpac[~np.isfinite(Qpac)] = Qcc[~np.isfinite(Qpac)]
        # EB weight for class N: between-patient variance of N-quantiles vs K-sample noise
        sN, gN = sc[yc == 0], gc[yc == 0]
        cps = [p for p in np.unique(gN) if (gN == p).sum() > 200]
        qN = np.array([np.quantile(sN[gN == p], 1 - ALPHA) for p in cps])
        idx = np.flatnonzero(g == tp); own, rest = idx[:K], idx[K:]
        ownN = own[y[own] == 0]; k = len(ownN)
        if k >= 10:
            vk = np.mean([np.var([np.quantile(rng.choice(sN[gN == p], k), 1 - ALPHA) for _ in range(40)]) for p in cps])
            tau2 = max(np.var(qN), 1e-8); w = tau2 / (tau2 + vk)
            qown = cq(1 - P[ownN, 0]); qown = (1 - P[ownN, 0]).max() if not np.isfinite(qown) else qown
        else:
            w, qown = 0.0, 0.0
        methods = {'population marginal': np.full(KCL, pwq(sc, gc)),
                   'class-cond (patient-weighted)': Qcc,
                   'class-cond PAC': Qpac}
        for base, Qb in [('class-cond', Qcc), ('class-cond PAC', Qpac)]:
            Q = Qb.copy(); Q[0] = w * qown + (1 - w) * Qb[0]
            methods[f'{base} + personal N'] = Q
        for meth, Q in methods.items():
            c, s, ca = evaluate(Q, rest)
            rows.append(dict(K=K, patient=tp, method=meth, cov=c, size=s, cov_abn=ca, w=w))
r = pd.DataFrame(rows); r.to_csv('results/personal2.csv', index=False)
out = r.groupby(['K', 'method']).agg(mean_cov=('cov', 'mean'), below90=('cov', lambda c: (c < .9).mean()),
      below80=('cov', lambda c: (c < .8).mean()), worst=('cov', 'min'), size=('size', 'mean'),
      cov_abn=('cov_abn', 'mean'), w=('w', 'mean'))
print(out.round(3).to_string())
