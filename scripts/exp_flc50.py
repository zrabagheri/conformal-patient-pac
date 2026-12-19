"""FLCHAIN, 50 random splits: coverage by age band, sex and outcome for marginal vs
group-conditional (age band x outcome class) conformal sets."""
import numpy as np, pandas as pd
from sksurv.datasets import load_flchain
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA = 0.10; H = 5 * 365.25; R = 50
X, y = load_flchain(); t, e = y['futime'], y['death']
ok = (t >= H) | e
X, t, e = X[ok].reset_index(drop=True), t[ok], e[ok]
Y = ((t < H) & e).astype(int)
age = X['age'].values
band = pd.cut(age, [0, 59, 69, 79, 200], labels=['50-59', '60-69', '70-79', '80+']).astype(str)
sex = X['sex'].astype(str).values
F = np.c_[age, (sex == 'M'), X['creatinine'].values, X['kappa'].values, X['lambda'].values,
          X['flc.grp'].astype(int).values, (X['mgus'] == 'yes')].astype(float)

def qhat(s):
    n = len(s); k = int(np.ceil((n + 1) * (1 - ALPHA)))
    return np.inf if k > n else np.sort(s)[k - 1]

rows = []
for r in range(R):
    rng = np.random.default_rng(r); idx = rng.permutation(len(Y)); n = len(Y)
    tr, ca, te = idx[:n // 2], idx[n // 2:3 * n // 4], idx[3 * n // 4:]
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=r).fit(F[tr], Y[tr])
    Pc, Pt = m.predict_proba(F[ca]), m.predict_proba(F[te])
    sets = {'marginal': Pt >= 1 - qhat(1 - Pc[np.arange(len(ca)), Y[ca]])}
    S = np.zeros_like(Pt, bool)
    for b in np.unique(band):
        for k in (0, 1):
            S[band[te] == b, k] = Pt[band[te] == b, k] >= 1 - qhat(1 - Pc[(band[ca] == b) & (Y[ca] == k), k])
    sets['age x outcome conditional'] = S
    for meth, S in sets.items():
        cov = S[np.arange(len(te)), Y[te]]
        row = dict(rep=r, method=meth, coverage=cov.mean(), size=S.sum(1).mean(),
                   cov_died=cov[Y[te] == 1].mean(), cov_alive=cov[Y[te] == 0].mean())
        for b in np.unique(band): row[f'cov_{b}'] = cov[band[te] == b].mean()
        for s in ('F', 'M'): row[f'cov_sex{s}'] = cov[sex[te] == s].mean()
        rows.append(row)
res = pd.DataFrame(rows); res.to_csv('results/flc_50splits.csv', index=False)
print(f'n={n}, deaths={Y.sum()} ({Y.mean():.1%})')
print(res.groupby('method').mean().drop(columns='rep').round(3).T.to_string())
