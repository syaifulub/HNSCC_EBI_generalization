"""Fig. S3 (Online Resource 1): overfitting checks. Needs the outputs of stage6_overfitting.py."""
import os
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('EBI_RESULTS', os.path.join(ROOT, 'results')); FIG = os.path.join(ROOT, 'figures')
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
TB = pd.read_csv(f'{RES}/T_overfit_topk_raw.csv'); TC = pd.read_csv(f'{RES}/T_overfit_patient_curve_raw.csv')
TCp = TC.groupby(['partition', 'frac', 'rep'], as_index=False)[['auc', 'auc_pw', 'n_train_patients']].mean()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
for col, c, lab in [('auc', '#1f4e79', 'Measurement-level'), ('auc_pw', '#8c8c8c', 'Patient-weighted')]:
    for _, g in TB.groupby('partition'): a1.plot(g.k, g[col], color=c, lw=0.5, alpha=0.25)
    m = TB.groupby('k')[col].mean(); a1.plot(m.index, m.values, 'o-', color=c, lw=1.6, ms=4, label=lab)
a1.set_xlabel('Number of features (Top-k selected in training folds)'); a1.set_ylabel('ROC-AUC (unseen patients)')
a1.set_title('Performance plateaued beyond ~30 features'); a1.set_xticks([5, 10, 20, 30, 40, 60, 80, 96]); a1.legend(loc='lower right'); a1.margins(0.04)
for rep, c, tc in [('FE96', '#1f4e79', '#1f4e79'), ('Raw20', '#b0b0b0', '#7a7a7a')]:
    g = TCp[TCp.rep == rep]
    for _, gg in g.groupby('partition'): a2.plot(gg.n_train_patients, gg.auc, color=c, lw=0.5, alpha=0.3)
    m = g.groupby('frac')[['n_train_patients', 'auc']].mean(); a2.plot(m.n_train_patients, m.auc, 'o-', color=c, lw=1.6, ms=4)
    a2.text(m.n_train_patients.iloc[-1] + 0.8, m.auc.iloc[-1], rep, color=tc, va='center')
a2.set_xlabel('Training patients per fold'); a2.set_ylabel('ROC-AUC (unseen patients)')
a2.set_title('FE96 led Raw20 at every training size'); a2.set_xticks([14, 21, 27, 34]); a2.set_xlim(12, 39)
lo = min(a1.get_ylim()[0], a2.get_ylim()[0]); hi = max(a1.get_ylim()[1], a2.get_ylim()[1])
for a, L in ((a1, 'a'), (a2, 'b')):
    a.set_ylim(lo, hi); a.text(-0.18, 1.02, L, transform=a.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout(); fig.savefig(f'{FIG}/figS_overfitting.png')
