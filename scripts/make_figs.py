"""Publication figures 1, 2 and 4 (figure 3 = fig_formula.png)."""
import numpy as np, pandas as pd, glob, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.edgecolor': '#999', 'xtick.color': '#555',
                     'ytick.color': '#555', 'axes.labelcolor': '#191919', 'axes.titleweight': 'bold', 'axes.titlesize': 10})
BLUE, ORANGE, GREEN, YELLOW, GREY = '#257de0', '#f47230', '#00b894', '#f2a600', '#9c9c9c'
def style(a):
    a.spines[['top', 'right']].set_visible(False); a.grid(axis='y', color='#eee', zorder=0)
def pct(a): a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
def bar(a, x, v, c, w=0.36, label=None):
    v = np.asarray(v); m = v.mean()
    a.bar(x, m, w, color=c, zorder=2, label=label)
    if len(v) > 1: a.errorbar(x, m, [[m - np.quantile(v, .1)], [np.quantile(v, .9) - m]], color='#191919', lw=1, capsize=2.5, zorder=3)
    a.text(x, m + 0.03 if len(v) == 1 else np.quantile(v, .9) + 0.03, f'{m:.0%}', ha='center', fontsize=8.5, color='#191919')

# ---------- Figure 1: calibration source and early-sample personalisation ----------
A = pd.concat([pd.read_csv(f) for f in glob.glob('results/ecg_seed*.csv')]); B = pd.read_csv('results/ecg_B_50splits.csv')
I = pd.read_csv('results/incart.csv'); W = pd.read_csv('results/wesad.csv'); Pp = pd.read_csv('results/personal_proto.csv')
same = {'MIT-BIH': A[A.setting.str.startswith('A') & (A.method == 'standard')].coverage,
        'INCART': I[I.exp.str.contains('same patients')].coverage,
        'WESAD': W[(W.part == 'A') & (W.method == 'calibrate on training subjects')].coverage}
new = {'MIT-BIH': B[B.method == 'marginal'].coverage, 'INCART': I[I.exp.str.contains('E3 calibration beats from new')].coverage,
       'WESAD': W[(W.part == 'A') & (W.method == 'calibrate on new subjects')].coverage}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={'width_ratios': [1.3, 1]})
for i, d in enumerate(same):
    bar(ax[0], i - 0.19, same[d], GREY, label='Calibration samples from training patients' if i == 0 else None)
    bar(ax[0], i + 0.19, new[d], BLUE, label='Calibration samples from new patients' if i == 0 else None)
ax[0].axhline(.9, ls='--', color='#666', lw=1); ax[0].text(2.55, .91, 'target', fontsize=8, color='#666', ha='right', va='bottom')
ax[0].set_xticks(range(3), list(same)); ax[0].set_ylim(0, 1.12); pct(ax[0]); ax[0].set_ylabel('Coverage on new patients')
ax[0].set_title('a  Calibration on training patients', loc='left', pad=40); ax[0].legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
mit_own = Pp[(Pp.K == 20) & (Pp.method == 'own beats only')]['cov']; mit_pop = Pp[(Pp.K == 20) & (Pp.method == 'population')]['cov']
vals = [('MIT-BIH\n(first 20 beats)', (mit_pop < .9).mean(), (mit_own < .9).mean()),
        ('WESAD\n(first 10 windows)', W[(W.part == 'A') & (W.method == 'calibrate on new subjects')].subject_below90.mean(),
         W[W.part == 'C first 10 windows'].subject_below90.mean())]
for i, (lab, pop, own) in enumerate(vals):
    bar(ax[1], i - 0.19, [pop], BLUE, label='Population threshold' if i == 0 else None)
    bar(ax[1], i + 0.19, [own], ORANGE, label="Threshold from patient's first samples" if i == 0 else None)
ax[1].set_xticks(range(2), [v[0] for v in vals]); ax[1].set_ylim(0, 1.05); pct(ax[1])
ax[1].set_ylabel('Patients with coverage below 90%'); ax[1].set_title('b  Personal calibration with early samples', loc='left', pad=40)
ax[1].legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=1, borderaxespad=0.2)
for a in ax: style(a)
plt.tight_layout(); plt.savefig('figures/Figure1_calibration_source.png', dpi=300); plt.savefig('figures/Figure1_calibration_source.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()

# ---------- Figure 2: rare classes and subgroups (MIT-BIH, FLCHAIN) ----------
F = pd.read_csv('results/flc_50splits.csv')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
cls = ['cov_N', 'cov_S', 'cov_V', 'cov_F']; xl = ['N', 'S', 'V', 'F']
for j, (m_, lab, c) in enumerate([('marginal', 'Marginal', GREY), ('patient-weighted class-conditional', 'Patient-weighted class-conditional', BLUE)]):
    d = B[B.method == m_]; x = np.arange(4) + (j - .5) * .3
    ax[0].vlines(x, [d[k].quantile(.1) for k in cls], [d[k].quantile(.9) for k in cls], color=c, lw=2)
    ax[0].scatter(x, [d[k].mean() for k in cls], s=40, color=c, edgecolor='white', lw=1.3, zorder=3, label=lab)
ax[0].set_xticks(range(4), xl); ax[0].set_xlabel('Beat class'); ax[0].set_ylabel('Coverage within class')
ax[0].set_title('a  MIT-BIH, 50 patient splits', loc='left')
cols = ['cov_50-59', 'cov_60-69', 'cov_70-79', 'cov_80+', 'cov_died']; xl2 = ['50–59', '60–69', '70–79', '80+', 'Died ≤5 y']
for j, (m_, lab, c) in enumerate([('marginal', 'Marginal', GREY), ('age x outcome conditional', 'Age × outcome conditional', BLUE)]):
    d = F[F.method == m_]; x = np.arange(5) + (j - .5) * .3
    ax[1].vlines(x, [d[k].quantile(.1) for k in cols], [d[k].quantile(.9) for k in cols], color=c, lw=2)
    ax[1].scatter(x, [d[k].mean() for k in cols], s=40, color=c, edgecolor='white', lw=1.3, zorder=3, label=lab)
ax[1].set_xticks(range(5), xl2); ax[1].set_xlabel('Age group (years) or outcome'); ax[1].set_ylabel('Coverage within group')
ax[1].set_title('b  FLCHAIN, 50 random splits', loc='left')
for a in ax:
    a.axhline(.9, ls='--', color='#666', lw=1); a.set_ylim(0, 1.05); pct(a); style(a); a.legend(frameon=False, fontsize=8, loc='lower left')
plt.tight_layout(); plt.savefig('figures/Figure2_rare_classes_subgroups.png', dpi=300); plt.savefig('figures/Figure2_rare_classes_subgroups.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()

# ---------- Figure 3: design-effect check ----------
r = pd.read_csv('results/formula_check.csv')
fig, ax = plt.subplots(figsize=(5, 4.6))
s_ = r[r.source == 'simulation']
ax.scatter(s_.predicted_sd, s_.observed_sd, s=40, color=BLUE, edgecolor='white', lw=1.5, label='Simulation (24 settings)', zorder=3)
for _, x in r[r.source == 'real'].iterrows():
    ax.scatter(x.predicted_sd, x.observed_sd, s=70, marker='D', color=ORANGE, edgecolor='white', lw=1.5, zorder=4)
    ax.annotate(x.setting.split(':')[0], (x.predicted_sd, x.observed_sd), xytext=(6, -12), textcoords='offset points', fontsize=9)
ax.scatter([], [], marker='D', color=ORANGE, label='Real data (200 patient splits)')
m = max(r.observed_sd.max(), r.predicted_sd.max()) * 1.1; ax.plot([0, m], [0, m], ls='--', color=GREY, lw=1)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Predicted SD of coverage (design-effect formula)'); ax.set_ylabel('Observed SD of coverage')
ax.legend(frameon=False, fontsize=8, loc='upper left'); ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig('figures/Figure3_design_effect.png', dpi=300); plt.savefig('figures/Figure3_design_effect.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()

# ---------- Figure 4: Icentia11k, both base models ----------
C = pd.read_csv('results/icentia2.csv')
meth = [('marginal', 'Marginal', GREY), ('patient-weighted class-cond.', 'Patient-weighted class-conditional', YELLOW),
        ('per-patient PAC', 'Per-patient PAC', ORANGE), ('patient-and-class PAC', 'Patient-and-class PAC (proposed)', BLUE)]
fig, ax = plt.subplots(2, 3, figsize=(11, 7.2), sharex=True)
for i, mod in enumerate(['gradient boosting', '1D-CNN']):
    D = C[C.model == mod]
    for j, (col, title) in enumerate([('S_patients_below90', 'S beats'), ('V_patients_below90', 'V beats'), ('size', 'Mean set size')]):
        a = ax[i, j]
        for m_, lab, c in meth:
            d = D[D.method == m_].groupby('cal_patients')[col]; mu = d.mean()
            a.fill_between(mu.index, d.quantile(.1), d.quantile(.9), color=c, alpha=.15, lw=0)
            a.plot(mu.index, mu, '-o', color=c, lw=2, ms=4.5, mec='white', mew=1.1, label=lab)
        a.set_xscale('log'); a.set_xticks([10, 25, 50, 100, 250, 500, 1482], ['10', '25', '50', '100', '250', '500', '1482'])
        a.set_title(f"{'abcdef'[3 * i + j]}  {'Gradient boosting' if i == 0 else '1D-CNN'}: {title}", loc='left'); style(a)
        if j < 2:
            a.axhline(.1, ls='--', color='#666', lw=1); a.set_ylim(0, 1.0); pct(a); a.set_ylabel('Patients with class coverage < 90%')
        else:
            a.set_ylim(0.8, 2.6); a.set_ylabel('Labels per set')
        if i == 1: a.set_xlabel('Calibration patients')
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8.5, loc='lower center', ncol=4)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig('figures/Figure4_icentia_methods.png', dpi=300); plt.savefig('figures/Figure4_icentia_methods.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); plt.close()
print('done')
