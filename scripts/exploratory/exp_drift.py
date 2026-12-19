"""Can we predict, without labels, how much coverage personal calibration will lose?

Personal calibration: conformal threshold from the patient's first K labelled beats.
Bound (Barber et al., 2023, non-exchangeable split conformal): coverage on later beats
>= 1 - alpha - d_TV(early, late). If the labelling rule P(Y|X) is the same early and late
(true for annotated heartbeat classes), d_TV on (X, Y) equals d_TV on X, which can be
estimated from UNLABELLED later beats with a domain classifier (out-of-fold Youden J).
We compare the predicted loss with the observed loss, and test a simple safety rule:
personalise only if the estimated drift is small; otherwise fall back to the population."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve
from scipy.stats import spearmanr

ALPHA = 0.10
d = np.load('data/ecg_beats.npz'); X, yall, gall = d['X'], d['y'], d['g']
keep = yall < 4; X = X[keep]
pr = np.load('results/ecg_probs_ds2.npz'); P, y, g = pr['P'], pr['y'], pr['g']
DS2 = np.unique(g); Xds2 = X[np.isin(gall[keep], DS2)]
assert len(Xds2) == len(y)
s = 1 - P[np.arange(len(y)), y]; rng = np.random.default_rng(0)

def cq(v, a=ALPHA):
    n = len(v); k = int(np.ceil((n + 1) * (1 - a)))
    return v.max() if k > n else np.sort(v)[k - 1]

def tv_hat(Xa, Xb):
    """Out-of-fold Youden J of a domain classifier: estimate of d_TV(Xa, Xb)."""
    Z = np.r_[Xa, Xb]; lab = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight='balanced'))
    p = cross_val_predict(clf, Z, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    f, t, _ = roc_curve(lab, p); return max(0.0, (t - f).max())

def pwq(v, gg):
    u, inv, cnt = np.unique(gg, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]; o = np.argsort(v); c = np.cumsum(w[o]) / (w.sum() + 1)
    i = np.searchsorted(c, 1 - ALPHA); return v[o][min(i, len(v) - 1)]

rows = []
for K in (20, 50, 100):
    for tp in DS2:
        idx = np.flatnonzero(g == tp); own, rest = idx[:K], idx[K:]
        late = rng.choice(rest, min(len(rest), 10 * K), replace=False)   # unlabelled later beats
        tv = tv_hat(Xds2[own], Xds2[late])
        q_own = cq(s[own]); cov_own = (s[rest] <= q_own).mean()
        q_pop = pwq(s[g != tp], g[g != tp]); cov_pop = (s[rest] <= q_pop).mean()
        size = lambda q: (P[rest] >= 1 - q).sum(1).mean()
        rows.append(dict(K=K, patient=tp, tv=tv, pred_cov=1 - ALPHA - tv, cov_own=cov_own,
                         cov_pop=cov_pop, size_own=size(q_own), size_pop=size(q_pop)))
r = pd.DataFrame(rows); r.to_csv('results/drift.csv', index=False)
for K, d_ in r.groupby('K'):
    rho = spearmanr(d_.tv, 1 - ALPHA - d_.cov_own).statistic
    viol = (d_.cov_own < d_.pred_cov - 0.02).mean()
    print(f'K={K}: Spearman(est. drift, observed loss)={rho:.2f}; bound violated in {viol:.0%} of patients;'
          f' median drift={d_.tv.median():.2f}')
    for thr in (0.2, 0.3, 0.4):
        use_own = d_.tv < thr
        cov = np.where(use_own, d_.cov_own, d_.cov_pop); sz = np.where(use_own, d_.size_own, d_.size_pop)
        print(f'   rule drift<{thr}: personalised {use_own.mean():.0%} | mean cov {cov.mean():.3f} | '
              f'below90 {(cov < .9).mean():.0%} | below80 {(cov < .8).mean():.0%} | size {sz.mean():.2f}')
    print(f'   always own: mean cov {d_.cov_own.mean():.3f} below90 {(d_.cov_own<.9).mean():.0%} size {d_.size_own.mean():.2f};'
          f' always pop: {d_.cov_pop.mean():.3f} below90 {(d_.cov_pop<.9).mean():.0%} size {d_.size_pop.mean():.2f}')
