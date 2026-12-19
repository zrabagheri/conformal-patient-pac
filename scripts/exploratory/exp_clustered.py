"""Patient-and-cluster PAC: classes seen in too few calibration patients are merged with the
class whose calibration score distribution is closest (Wasserstein distance), in the spirit of
clustered conformal (Ding et al., 2023), then the patient-level PAC threshold is computed per
cluster. Compared with patient-and-class PAC and the baselines on MIT-BIH, INCART and WESAD."""
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ALPHA, DELTA, R, MINB = 0.10, 0.10, 50, 5
NEED = int(np.ceil(1 / DELTA)) - 1                  # patients needed for a (1-delta) PAC quantile
def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def pq(v, a=ALPHA):
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - a))) - 1]
def maxfb(qs):
    q = cq(qs, DELTA); return qs.max() if (not np.isfinite(q) and len(qs)) else q

def pac_by_group(sc, gc, grp):
    """patient-level PAC threshold for each group label in grp (one value per sample)."""
    T = {}
    for c in np.unique(grp):
        m = grp == c
        qs = np.array([pq(sc[m & (gc == p)]) for p in np.unique(gc[m]) if (m & (gc == p)).sum() >= MINB])
        T[c] = maxfb(qs) if len(qs) else np.inf
    return T

def cluster_classes(sc, yc, gc, K):
    npat = np.array([sum(((yc == k) & (gc == p)).sum() >= MINB for p in np.unique(gc)) for k in range(K)])
    lab = np.arange(K)
    for k in np.argsort(npat):                      # merge thin classes into their nearest neighbour
        if npat[lab == lab[k]].sum() >= NEED: continue
        others = [j for j in np.unique(lab) if j != lab[k]]
        if not others: break
        d = [wasserstein_distance(sc[yc == k], sc[np.isin(yc, np.flatnonzero(lab == j))]) for j in others]
        lab[lab == lab[k]] = others[int(np.argmin(d))]
    return lab

def methods(Pc, yc, gc, K):
    sc = 1 - Pc[np.arange(len(yc)), yc]; out = {}
    out['per-patient PAC'] = np.full(K, maxfb(np.array([pq(sc[gc == p]) for p in np.unique(gc)])))
    T = pac_by_group(sc, gc, yc); out['patient-and-class PAC'] = np.array([T.get(k, np.inf) for k in range(K)])
    lab = cluster_classes(sc, yc, gc, K); T = pac_by_group(sc, gc, lab[yc])
    out['patient-and-cluster PAC (new)'] = np.array([T.get(lab[k], np.inf) for k in range(K)])
    return out, lab

def evaluate(T, Pt, yt, gt, K):
    S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
    df = pd.DataFrame(dict(c=cov, p=gt, k=yt)); pk = df.groupby(['p', 'k']).c.mean()
    minor = pk[pk.index.get_level_values('k') != np.bincount(yt, minlength=K).argmax()]
    return dict(coverage=cov.mean(), size=S.sum(1).mean(),
                patient_below90=(df.groupby('p').c.mean() < .9).mean(),
                patientclass_below90=(pk < .9).mean(), minorclass_below90=(minor < .9).mean())

def fitp(X, y, K, **kw):
    w = (len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1)))[y]
    return HistGradientBoostingClassifier(random_state=0, **kw).fit(X, y, sample_weight=w)

data = {}
pr = np.load('results/ecg_probs_ds2.npz'); data['MIT-BIH'] = (pr['P'], pr['y'], pr['g'], 11, 4)
m = np.load('data/ecg_beats.npz'); km = m['y'] < 4; c = np.load('data/incart_beats.npz'); ki = c['y'] < 4
data['INCART'] = (fitp(m['X'][km], m['y'][km], 4, max_iter=300, learning_rate=0.08).predict_proba(c['X'][ki]), c['y'][ki], c['g'][ki], 16, 4)
wd = np.load('data/wesad_windows.npz'); Xw, yw, gw = wd['X'], wd['y'], wd['g']; Pw = np.zeros((len(yw), 3))
for tr, te in GroupKFold(5).split(Xw, yw, gw):
    Pw[te] = fitp(Xw[tr], yw[tr], 3, max_iter=200, learning_rate=0.05, max_depth=3).predict_proba(Xw[te])
data['WESAD'] = (Pw, yw, gw, 8, 3)

rows = []; rng = np.random.default_rng(0); merges = {}
for name, (P, y, g, ncal, K) in data.items():
    pats = np.unique(g)
    for r in range(R):
        pp = rng.permutation(pats); ca, ts = np.isin(g, pp[:ncal]), np.isin(g, pp[ncal:])
        M, lab = methods(P[ca], y[ca], g[ca], K); merges.setdefault(name, []).append(tuple(lab))
        for meth, T in M.items():
            rows.append(dict(data=name, rep=r, method=meth, **evaluate(T, P[ts], y[ts], g[ts], K)))
res = pd.DataFrame(rows); res.to_csv('results/clustered.csv', index=False)
print(res.groupby(['data', 'method']).mean(numeric_only=True).drop(columns='rep').round(3).to_string())
for k, v in merges.items(): print(k, pd.Series(v).value_counts().head(3).to_dict())
