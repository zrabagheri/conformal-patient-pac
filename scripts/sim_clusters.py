"""Simulation: when data come in patients (clusters), how much does the realised
coverage of split conformal vary from one calibration set to another?

Scores: s = u_p + e, u_p ~ N(0, tau^2) per patient, e ~ N(0, 1) per beat.
Calibrate on all beats of m patients (n beats each), using the usual (N+1) rule.
Coverage for a new patient population is exact: Phi(q / sqrt(1 + tau^2)).
Compared with the Beta law for N exchangeable points and with N = m."""
import numpy as np, pandas as pd
from scipy.stats import norm, beta

ALPHA = 0.10; REPS = 4000; nb = 200
rng = np.random.default_rng(7); rows = []
for tau in (0.0, 0.5, 1.0, 2.0):
    icc = tau**2 / (1 + tau**2)
    for m in (5, 10, 20, 50, 100, 200):
        N = m * nb; k = int(np.ceil((N + 1) * (1 - ALPHA)))
        cov = np.empty(REPS)
        for r in range(REPS):
            s = (rng.normal(0, tau, m)[:, None] + rng.normal(size=(m, nb))).ravel()
            q = np.partition(s, k - 1)[k - 1]
            cov[r] = norm.cdf(q / np.sqrt(1 + tau**2))
        def bsd(n):  # sd of coverage for n exchangeable points
            kk = int(np.ceil((n + 1) * (1 - ALPHA))); return beta.std(kk, n + 1 - kk)
        rows.append(dict(tau=tau, icc=round(icc, 2), patients=m, beats=N, mean=cov.mean(), sd=cov.std(),
                         p10=np.quantile(cov, .1), p_below_85=(cov < .85).mean(),
                         sd_beta_beats=bsd(N), sd_beta_patients=bsd(m)))
res = pd.DataFrame(rows); res.to_csv('results/sim_clusters.csv', index=False)
print(res.round(4).to_string(index=False))
