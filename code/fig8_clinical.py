import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = os.path.join(H, 'results')
FIG = os.environ.get('FIGDIR', os.path.join(H, 'figures')); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
rep = pd.read_csv(f'{O}/T_repeated_raw.csv'); pv = rep.groupby(['protocol', 'rep']).roc_auc.agg(['mean', 'std'])
pe = json.load(open(f'{O}/patient_error_summary.json'))
ref = pd.read_csv(f'{O}/T_reference_raw.csv'); r2 = ref[(ref['mode'] == 'healthy') & (ref.r == 2)]
ladder = [('Record-level CV (optimistic)', pv.loc[('record', 'Top10'), 'mean'], pv.loc[('record', 'Top10'), 'std'], '#B0B0B0'),
          ('Patient-disjoint, raw spectrum', pv.loc[('patient', 'Raw20'), 'mean'], pv.loc[('patient', 'Raw20'), 'std'], '#8C8C8C'),
          ('+ frequency-shape descriptors (FE96)', pv.loc[('patient', 'FE96'), 'mean'], pv.loc[('patient', 'FE96'), 'std'], '#2E6FAC'),
          ('+ tissue context (Top-30 + tissue)', pv.loc[('patient', 'Top30+T'), 'mean'], pv.loc[('patient', 'Top30+T'), 'std'], '#C07A2C'),
          ('Within-patient discrimination*', pe['within_auc_median'], np.nan, '#7A5195'),
          (f'Healthy-tissue reference, oracle** (matched {r2.base.mean():.3f})', r2.ref.mean(), r2.ref.std(), '#3A9A5B')]
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
for i, (lab, m, s, c) in enumerate(ladder[::-1]):
    ax[0].barh(i, m - 0.5, left=0.5, color=c, alpha=.85, height=.62)
    if not np.isnan(s): ax[0].errorbar(m, i, xerr=s, color='#222', capsize=2, lw=.9)
    ax[0].text(m + (0 if np.isnan(s) else s) + 0.008, i, f'{m:.3f}', va='center', fontsize=7.5)
ax[0].set_yticks(range(len(ladder))); ax[0].set_yticklabels([l[0] for l in ladder[::-1]], fontsize=7.2); ax[0].set_xlim(0.5, 0.86)
ax[0].set_xlabel('ROC-AUC (mean ± SD)')
d = pd.read_csv(f'{O}/T_dca_tissue_recal.csv', index_col=0); d = d[d.scope == 'All tissues']
g = pd.read_csv(f'{O}/T_dca.csv', index_col=0); g = g[g.scope == 'All tissues']
ax[1].plot(d.threshold, d.FE96_tissue_recal, color='#C07A2C', lw=1.6, label='FE96, tissue-specific recalibration')
ax[1].plot(g.threshold, g.FE96, color='#2E6FAC', lw=1.2, label='FE96, global recalibration')
ax[1].plot(g.threshold, g.Raw20, color='#8C8C8C', lw=1.2, label='Raw20, global recalibration')
ax[1].plot(d.threshold, d.treat_all, color='#222', lw=.9, ls='--', label='Treat all as pathological')
ax[1].axhline(0, color='#222', lw=.9, ls=':', label='Treat none')
sig = d[d.excess_lo > 0]
if len(sig): ax[1].axvspan(sig.threshold.min() - 0.025, sig.threshold.max() + 0.025, color='#C07A2C', alpha=.12, lw=0)
ax[1].set_ylim(-0.05, 0.55); ax[1].set_xlim(0.2, 0.8); ax[1].set_xlabel('Threshold probability'); ax[1].set_ylabel('Net benefit')
ax[1].legend(frameon=False, fontsize=6.3, loc='upper right', handlelength=1.6)
ax[0].text(-0.62, 1.03, 'a', transform=ax[0].transAxes, fontsize=11, fontweight='bold'); ax[1].text(-0.2, 1.03, 'b', transform=ax[1].transAxes, fontsize=11, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{FIG}/fig8_clinical.png', dpi=300, facecolor='white')
