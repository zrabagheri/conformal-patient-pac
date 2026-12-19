"""Icentia11k, enlarged sample: gradient boosting and a 1D-CNN as base models; the same
conformal comparison as exp_icentia.py for each. Patients split into thirds (train / calibration
pool / test). Usage: python exp_icentia2.py data/icentia_beats2.npz"""
import sys, time, numpy as np, pandas as pd
import jax, jax.numpy as jnp, flax.linen as nn, optax
from sklearn.ensemble import HistGradientBoostingClassifier

ALPHA, DELTA, K, MINB, R = 0.10, 0.10, 3, 5, 20
d = np.load(sys.argv[1] if len(sys.argv) > 1 else 'data/icentia_beats2.npz')
X = np.clip(np.nan_to_num(d['X'], nan=0.0, posinf=0.0, neginf=0.0), -50, 50).astype(np.float32); y, g = d['y'], d['g']
pats = np.unique(g); rng = np.random.default_rng(0); pp = rng.permutation(pats); n3 = len(pats) // 3
trp, poolp, tsp = pp[:n3], pp[n3:2 * n3], pp[2 * n3:]
tr, pool, ts = np.isin(g, trp), np.isin(g, poolp), np.isin(g, tsp)
cw = tr.sum() / (K * np.bincount(y[tr], minlength=K))

# ---------------- base model 1: gradient boosting ----------------
t0 = time.time()
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(X[tr], y[tr], sample_weight=cw[y[tr]])
probs = {'gradient boosting': (gb.predict_proba(X[pool]), gb.predict_proba(X[ts]))}
print(f'GB fitted in {time.time() - t0:.0f}s', flush=True)

# ---------------- base model 2: 1D-CNN on the beat waveform + RR features ----------------
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Z = (X - mu) / sd
class CNN(nn.Module):
    @nn.compact
    def __call__(self, x, train=False):
        rr, w = x[:, :5], x[:, 5:, None]                     # 5 RR features, 47-point waveform
        for f, k in ((16, 7), (32, 5), (32, 3)):
            w = nn.relu(nn.Conv(f, (k,))(w))
            if f != 32 or k != 3: w = nn.max_pool(w, (2,), (2,))
        w = jnp.concatenate([w.mean(1), w.max(1)], -1)
        h = nn.relu(nn.Dense(64)(jnp.concatenate([w, rr], -1)))
        h = nn.Dropout(0.2, deterministic=not train)(h)
        return nn.Dense(K)(h)
model = CNN(); key = jax.random.PRNGKey(0)
params = model.init({'params': key}, jnp.zeros((2, X.shape[1])))
opt = optax.adam(1e-3); state = opt.init(params); cwj = jnp.array(cw, jnp.float32)

@jax.jit
def step(params, state, xb, yb, dk):
    def loss(p):
        lg = model.apply(p, xb, train=True, rngs={'dropout': dk})
        l = optax.softmax_cross_entropy_with_integer_labels(lg, yb)
        return (l * cwj[yb]).mean()
    l, gr = jax.value_and_grad(loss)(params)
    up, state = opt.update(gr, state); return optax.apply_updates(params, up), state, l
predict = jax.jit(lambda p, xb: jax.nn.softmax(model.apply(p, xb), -1))
def proba(xs):
    return np.concatenate([np.asarray(predict(params, jnp.asarray(xs[i:i + 8192]))) for i in range(0, len(xs), 8192)])

t0 = time.time(); Ztr, ytr = Z[tr], y[tr]; nrng = np.random.default_rng(1)
for ep in range(12):
    idx = nrng.permutation(len(ytr)); ls = []
    for i in range(0, len(idx), 512):
        b = idx[i:i + 512]; key, dk = jax.random.split(key)
        params, state, l = step(params, state, jnp.asarray(Ztr[b]), jnp.asarray(ytr[b]), dk); ls.append(float(l))
    print(f'CNN epoch {ep + 1}: loss {np.mean(ls):.3f} ({time.time() - t0:.0f}s)', flush=True)
probs['1D-CNN'] = (proba(Z[pool]), proba(Z[ts]))
for k_, (_, pt) in probs.items():
    acc = (pt.argmax(1) == y[ts]); print(k_, 'test balanced accuracy', np.mean([acc[y[ts] == c].mean() for c in range(K)]).round(3))
np.savez_compressed('results/icentia2_probs.npz', **{f'{k_}_pool'.replace(' ', '_'): v[0] for k_, v in probs.items()},
                    **{f'{k_}_test'.replace(' ', '_'): v[1] for k_, v in probs.items()})

# ---------------- conformal comparison ----------------
def cq(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if (n == 0 or k > n) else np.sort(s)[k - 1]
def pq(v):
    v = np.sort(v); return v[int(np.ceil(len(v) * (1 - ALPHA))) - 1]
def maxfb(qs):
    q = cq(qs, DELTA); return qs.max() if (not np.isfinite(q) and len(qs)) else q
def wq(s, w):
    o = np.argsort(s); c = np.cumsum(w[o]) / (w.sum() + w.mean()); i = np.searchsorted(c, 1 - ALPHA)
    return np.inf if i >= len(s) else s[o][i]
yp, gp, yt, gt = y[pool], g[pool], y[ts], g[ts]
rows = []
for mname, (Pp, Pt) in probs.items():
    sp = 1 - Pp[np.arange(len(yp)), yp]
    def evaluate(T):
        S = Pt >= 1 - T[None, :]; cov = S[np.arange(len(yt)), yt]
        df = pd.DataFrame(dict(c=cov, p=gt, k=yt))
        pk = df[df.groupby(['p', 'k']).c.transform('size') >= MINB].groupby(['p', 'k']).c.mean()
        r = dict(coverage=cov.mean(), size=S.sum(1).mean(), patient_below90=(df.groupby('p').c.mean() < .9).mean())
        for k, nm in enumerate('NSV'):
            sub = pk[pk.index.get_level_values('k') == k]; r[f'{nm}_patients_below90'] = (sub < .9).mean()
            r[f'{nm}_patients_n'] = len(sub); r[f'cov_{nm}'] = cov[yt == k].mean()
        return r
    for M in (10, 25, 50, 100, 250, 500, len(poolp)):
        if M > len(poolp): continue
        for rep in range(R if M < len(poolp) else 1):
            cp = rng.choice(poolp, M, replace=False); c = np.isin(gp, cp); sc, yc, gc = sp[c], yp[c], gp[c]
            _, inv, cnt = np.unique(gc, return_inverse=True, return_counts=True)
            T = {'marginal': np.full(K, cq(sc, ALPHA)),
                 'patient-weighted class-cond.': np.array([wq(sc[yc == k], (1.0 / cnt[inv])[yc == k]) for k in range(K)]),
                 'per-patient PAC': np.full(K, maxfb(np.array([pq(sc[gc == p]) for p in np.unique(gc)]))),
                 'patient-and-class PAC': np.array([maxfb(np.array([pq(sc[(gc == p) & (yc == k)]) for p in np.unique(gc)
                                                    if ((gc == p) & (yc == k)).sum() >= MINB])) for k in range(K)])}
            npk = [sum(((gc == p) & (yc == k)).sum() >= MINB for p in np.unique(gc)) for k in range(K)]
            for meth, t in T.items():
                rows.append(dict(model=mname, cal_patients=M, rep=rep, method=meth, S_pat=npk[1], V_pat=npk[2], **evaluate(t)))
res = pd.DataFrame(rows); res.to_csv('results/icentia2.csv', index=False)
print('patients: train', len(trp), 'pool', len(poolp), 'test', len(tsp), '| test beats', np.bincount(yt),
      '| test patients with >=5 S / V:', res.S_patients_n.iloc[0], res.V_patients_n.iloc[0])
cols = ['S_pat', 'V_pat', 'size', 'S_patients_below90', 'V_patients_below90', 'patient_below90', 'coverage']
print(res.groupby(['model', 'cal_patients', 'method'])[cols].mean().round(3).to_string())
