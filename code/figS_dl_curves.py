"""Supplementary figure: inner-validation learning curves of the deep sequence models (from results/dl)."""
import os, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cv = pd.read_csv(os.path.join(ROOT, 'results', 'dl', 'dl_curves.csv'))
c = cv.groupby(['model', 'epoch'])[['train_loss', 'val_loss', 'val_auc']].mean().reset_index()
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
cols = {'CNN': '#2E6FAC', 'LSTM': '#B85450', 'DenseNet1D': '#3A9A5B', 'TCN': '#C07A2C', 'Transformer': '#7A5195'}
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
for m, col in cols.items():
    d = c[c.model == m]
    ax[0].plot(d.epoch, d.val_auc, color=col, lw=1.2, label=m)
    ax[1].plot(d.epoch, d.train_loss, color=col, lw=1, ls='--'); ax[1].plot(d.epoch, d.val_loss, color=col, lw=1.2)
ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Inner validation ROC-AUC'); ax[0].legend(frameon=False, fontsize=7, ncol=2, loc='lower right')
ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Loss')
for a, l in zip(ax, 'ab'): a.text(-0.2, 1.03, l, transform=a.transAxes, fontsize=11, fontweight='bold')
plt.tight_layout(); os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
plt.savefig(os.path.join(ROOT, 'figures', 'figS_dl_curves.png'), dpi=300, facecolor='white')
