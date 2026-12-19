"""Setting B in depth: model trained once on DS1; DS2 patients split 50 times into
calibration / test patients. Compares marginal, class-conditional, patient-weighted,
and patient-weighted class-conditional conformal sets."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA = 0.10; K = 4; names = ['N', 'S', 'V', 'F']; R = 50
d = np.load('data/ecg_beats.npz'); X, y, g = d['X'], d['y'], d['g']
keep = y < 4; X, y, g = X[keep], y[keep], g[keep]
DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
DS2 = [100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234]
tr = np.isin(g, DS1); te = np.isin(g, DS2)
w = (tr.sum() / (K * np.bincount(y[tr], minlength=K)))[y[tr]]
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(X[tr], y[tr], sample_weight=w)
P, y2, g2 = m.predict_proba(X[te]), y[te], g[te]
np.savez_compressed('results/ecg_probs_ds2.npz', P=P, y=y2, g=g2)

def wq(s, w, a=ALPHA):
    """Conformal quantile with weights (w=1 gives the usual (n+1) rule)."""
    o = np.argsort(s); s, w = s[o], w[o]
    c = np.cumsum(w) / (w.sum() + w.mean())
    i = np.searchsorted(c, 1 - a)
    return np.inf if i >= len(s) else s[i]

def pw(gc):  # each calibration patient gets total weight 1
    u, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]

def run(Pc, yc, gc, Pt):
    sc = 1 - Pc[np.arange(len(yc)), yc]; out = {}
    out['marginal'] = Pt >= 1 - wq(sc, np.ones_like(sc))
    out['patient-weighted'] = Pt >= 1 - wq(sc, pw(gc))
    S1 = np.zeros_like(Pt, bool); S2 = np.zeros_like(Pt, bool)
    for k in range(K):
        mk = yc == k
        if mk.sum() == 0:
            S1[:, k] = S2[:, k] = True; continue
        S1[:, k] = Pt[:, k] >= 1 - wq(sc[mk], np.ones(mk.sum()))
        S2[:, k] = Pt[:, k] >= 1 - wq(sc[mk], pw(gc[mk]))
    out['class-conditional'] = S1; out['patient-weighted class-conditional'] = S2
    return out

rng = np.random.default_rng(1); rows = []; patrows = []
for r in range(R):
    pats = rng.permutation(DS2); cp = pats[:11]
    c = np.isin(g2, cp); t = ~c
    for meth, S in run(P[c], y2[c], g2[c], P[t]).items():
        cov = S[np.arange(t.sum()), y2[t]]
        row = dict(rep=r, method=meth, coverage=cov.mean(), size=S.sum(1).mean())
        for k in range(K):
            row[f'cov_{names[k]}'] = cov[y2[t] == k].mean() if (y2[t] == k).any() else np.nan
        pc = pd.Series(cov).groupby(g2[t]).mean()
        row['pat_below90'] = (pc < 0.9).mean(); row['pat_min'] = pc.min()
        rows.append(row)
        for p, v in pc.items():
            patrows.append(dict(rep=r, method=meth, patient=p, cov=v))
res = pd.DataFrame(rows); res.to_csv('results/ecg_B_50splits.csv', index=False)
pd.DataFrame(patrows).to_csv('results/ecg_B_perpatient.csv', index=False)
summ = res.groupby('method').agg(['mean', lambda s: s.quantile(.1), lambda s: s.quantile(.9)]).drop(columns='rep')
summ.columns = [f'{a}_{ {"mean":"mean","<lambda_0>":"p10","<lambda_1>":"p90"}[b]}' for a, b in summ.columns]
print(summ.round(3).T.to_string())
