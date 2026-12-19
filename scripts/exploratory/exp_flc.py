"""FLCHAIN: 5-year mortality. Conformal coverage across age/sex subgroups and over
time (sample year), with standard, group-conditional (Mondrian) and weighted conformal."""
import numpy as np, pandas as pd, sys
from sksurv.datasets import load_flchain
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ALPHA = 0.10; H = 5 * 365.25
rng = np.random.default_rng(SEED)
X, y = load_flchain()
t, e = y['futime'], y['death']
ok = (t >= H) | e                        # outcome known at 5 years
X, t, e = X[ok].reset_index(drop=True), t[ok], e[ok]
Y = ((t < H) & e).astype(int)
yr = X['sample.yr'].astype(int).values
age = X['age'].values
ageband = pd.cut(age, [0, 59, 69, 79, 200], labels=['50-59', '60-69', '70-79', '80+']).astype(str)
sex = X['sex'].astype(str).values
F = pd.DataFrame({'age': age, 'male': (sex == 'M').astype(int), 'creat': X['creatinine'].values,
                  'kappa': X['kappa'].values, 'lambda': X['lambda'].values,
                  'flcgrp': X['flc.grp'].astype(int).values, 'mgus': (X['mgus'] == 'yes').astype(int)})
F = F.values  # NB: 'chapter' (cause of death) is excluded on purpose: it leaks the outcome

def qhat(s, a=ALPHA, w=None, wt=None):
    if w is None:
        n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
        return np.inf if k > n else np.sort(s)[k - 1]
    o = np.argsort(s); s, w = s[o], w[o]
    p = np.r_[w, wt] / (w.sum() + wt)            # weighted quantile incl. test point mass at +inf
    c = np.cumsum(p[:-1]); i = np.searchsorted(c, 1 - a)
    return np.inf if i >= len(s) else s[i]

def score(P, yy): return 1 - P[np.arange(len(yy)), yy]

def summarise(S, yt, groups, setting, method):
    cov = S[np.arange(len(yt)), yt]
    r = dict(setting=setting, method=method, coverage=cov.mean(), size=S.sum(1).mean(),
             cov_died=cov[yt == 1].mean())
    for name, gv in groups.items():
        for lev in np.unique(gv):
            r[f'cov_{name}_{lev}'] = cov[gv == lev].mean()
    return r

def model(Xa, ya):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                          random_state=SEED).fit(Xa, ya)

rows = []
# --- Setting 1: random split (exchangeable) ---
idx = rng.permutation(len(Y)); n = len(Y)
tr, ca, te = idx[:n // 2], idx[n // 2:3 * n // 4], idx[3 * n // 4:]
m = model(F[tr], Y[tr]); Pc, Pt = m.predict_proba(F[ca]), m.predict_proba(F[te])
grp = {'age': ageband[te], 'sex': sex[te]}
S = Pt >= 1 - qhat(score(Pc, Y[ca])); rows.append(summarise(S, Y[te], grp, '1: random split', 'standard'))
S = np.zeros_like(Pt, bool)                       # Mondrian by age band x outcome class
for b in np.unique(ageband):
    for k in (0, 1):
        q = qhat(1 - Pc[(ageband[ca] == b) & (Y[ca] == k), k])
        S[ageband[te] == b, k] = Pt[ageband[te] == b, k] >= 1 - q
rows.append(summarise(S, Y[te], grp, '1: random split', 'age x class conditional'))

# --- Setting 2: temporal (train/calibrate 1995-96, test 1997-2003) ---
early = np.flatnonzero(yr <= 1996); late = np.flatnonzero(yr >= 1997)
early = rng.permutation(early); tr, ca = early[:len(early) * 2 // 3], early[len(early) * 2 // 3:]
m = model(F[tr], Y[tr]); Pc, Pt = m.predict_proba(F[ca]), m.predict_proba(F[late])
grp = {'age': ageband[late], 'sex': sex[late]}
S = Pt >= 1 - qhat(score(Pc, Y[ca])); rows.append(summarise(S, Y[late], grp, '2: temporal', 'standard'))
# weighted conformal (covariate-shift weights from a domain classifier; test labels unused)
D = LogisticRegression(max_iter=2000).fit(np.r_[F[ca], F[late]][:, [0, 1, 3, 4, 6]],
                                          np.r_[np.zeros(len(ca)), np.ones(len(late))])
odds = lambda Z: (lambda p: p / (1 - p))(D.predict_proba(Z[:, [0, 1, 3, 4, 6]])[:, 1])
wc, wt = odds(F[ca]), odds(F[late]); sc = score(Pc, Y[ca])
S = np.zeros_like(Pt, bool)
for i in range(len(late)):
    S[i] = Pt[i] >= 1 - qhat(sc, w=wc, wt=wt[i])
rows.append(summarise(S, Y[late], grp, '2: temporal', 'weighted'))

out = pd.DataFrame(rows); out['seed'] = SEED
out.to_csv(f'results/flc_seed{SEED}.csv', index=False)
print(f'n={len(Y)} events={Y.sum()} late={len(late)}')
print(out.round(3).T.to_string())
