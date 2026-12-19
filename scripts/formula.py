"""Design-effect approximation for the spread of realised conformal coverage with
clustered (patient) data, and the number of calibration patients it implies.

Realised coverage on a test set, for a threshold set on a calibration set:
  Var(cov) ~= alpha(1-alpha) * [ DE_cal / N_cal + DE_test / N_test ],
  DE = 1 + (n_bar - 1) * rho,
where rho is the intraclass correlation (ICC) of the miss indicator 1{score > q}
between samples of the same patient, n_bar the samples per patient (size-weighted
mean, sum n_i^2 / sum n_i). For large n_bar, Var -> alpha(1-alpha) rho (1/m_cal + 1/m_test),
so the patients, not the samples, set the precision.
Patients needed so that coverage stays above 1-alpha-eps with probability 1-delta
(calibration part only, many samples per patient):
  m_cal >= z_{1-delta}^2 * alpha(1-alpha) * rho / eps^2.
Checked against (1) the simulation and (2) the four real datasets."""
import numpy as np, pandas as pd, glob
from scipy.stats import norm

ALPHA = 0.10

def icc_binary(miss, groups):
    """One-way ANOVA ICC estimator for a 0/1 variable grouped by patient."""
    df = pd.DataFrame(dict(m=miss.astype(float), g=groups)); k = df.g.nunique(); N = len(df)
    ni = df.groupby('g').size().values; gm = df.groupby('g').m.mean().values; mu = df.m.mean()
    msb = (ni * (gm - mu) ** 2).sum() / (k - 1)
    msw = ((df.m - df.g.map(df.groupby('g').m.mean())) ** 2).sum() / (N - k)
    n0 = (N - (ni ** 2).sum() / N) / (k - 1)
    return max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))

def nbar(groups):
    _, c = np.unique(groups, return_counts=True); return (c ** 2).sum() / c.sum()

def pred_sd(rho, nb_c, N_c, nb_t, N_t, a=ALPHA):
    return np.sqrt(a * (1 - a) * ((1 + (nb_c - 1) * rho) / N_c + (1 + (nb_t - 1) * rho) / N_t))

out = []
# ---- (1) simulation: calibration-only randomness (test population is exact) ----
sim = pd.read_csv('results/sim_clusters.csv'); rng = np.random.default_rng(3)
for tau in sim.tau.unique():
    # rho of the miss indicator at the population 90% quantile
    q = norm.ppf(0.9) * np.sqrt(1 + tau ** 2)
    u = rng.normal(0, tau, 4000)[:, None]; s = u + rng.normal(size=(4000, 50))
    rho = icc_binary((s > q).ravel(), np.repeat(np.arange(4000), 50))
    for _, r in sim[sim.tau == tau].iterrows():
        sd = np.sqrt(ALPHA * (1 - ALPHA) * (1 + (200 - 1) * rho) / r.beats)
        out.append(dict(source='simulation', setting=f'ICC_score={r.icc}, m={int(r.patients)}', rho=rho,
                        observed_sd=r.sd, predicted_sd=sd))
# ---- (2) real data: spread of marginal coverage across random patient splits ----
def real(name, P, y, g, ncal, R=200, seed=0):
    rng = np.random.default_rng(seed); pats = np.unique(g); cov = []; rhos = []
    s = 1 - P[np.arange(len(y)), y]
    for _ in range(R):
        pp = rng.permutation(pats); c, t = np.isin(g, pp[:ncal]), np.isin(g, pp[ncal:])
        sc = np.sort(s[c]); k = int(np.ceil((len(sc) + 1) * (1 - ALPHA))); q = sc[k - 1]
        cov.append((s[t] <= q).mean())
    rho = icc_binary(s > np.quantile(s, 1 - ALPHA), g)
    c0, t0 = np.isin(g, pats[:ncal]), np.isin(g, pats[ncal:])
    sd = pred_sd(rho, nbar(g), c0.sum(), nbar(g), t0.sum())
    out.append(dict(source='real', setting=f'{name}: {ncal} cal / {len(pats) - ncal} test patients', rho=rho,
                    observed_sd=np.std(cov), predicted_sd=sd, naive_sd=np.sqrt(ALPHA * (1 - ALPHA) * (1 / c0.sum() + 1 / t0.sum()))))

pr = np.load('results/ecg_probs_ds2.npz'); real('MIT-BIH', pr['P'], pr['y'], pr['g'], 11)
from sklearn.ensemble import HistGradientBoostingClassifier
m = np.load('data/ecg_beats.npz'); k_ = m['y'] < 4
c = np.load('data/incart_beats.npz'); ki = c['y'] < 4
Xm, ym = m['X'][k_], m['y'][k_]; w = (len(ym) / (4 * np.bincount(ym)))[ym]
Pi = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(Xm, ym, sample_weight=w).predict_proba(c['X'][ki])
real('INCART', Pi, c['y'][ki], c['g'][ki], 16)
wd = np.load('data/wesad_windows.npz'); Xw, yw, gw = wd['X'], wd['y'], wd['g']
# out-of-subject probabilities for WESAD via 5-fold grouped cross-fitting
from sklearn.model_selection import GroupKFold
Pw = np.zeros((len(yw), 3))
for tr, te in GroupKFold(5).split(Xw, yw, gw):
    ww = (len(tr) / (3 * np.bincount(yw[tr], minlength=3)))[yw[tr]]
    Pw[te] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0).fit(Xw[tr], yw[tr], sample_weight=ww).predict_proba(Xw[te])
real('WESAD', Pw, yw, gw, 8)
res = pd.DataFrame(out); res.to_csv('results/formula_check.csv', index=False)
print(res.round(4).to_string(index=False))
