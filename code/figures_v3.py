import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.facecolor': 'white'})
C = dict(raw='#8C8C8C', fe='#2E6FAC', sel='#7FA7D1', tis='#C07A2C', rec='#3A9A5B', rand='#B85450', path='#B85450', healthy='#2E6FAC')

def panel(ax, s): ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight='bold')

# ---------- Fig 2: validation effect and representation effect (separated)
rep = pd.read_csv(f'{O}/T_repeated_raw.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1, 1.9]))
a = rep[(rep.rep == 'Top10')]; rec = a[a.protocol == 'record'].set_index('rep_id').roc_auc; pat = a[a.protocol == 'patient'].set_index('rep_id').roc_auc
for i in rec.index: axs[0].plot([0, 1], [rec[i], pat[i]], color='#BBBBBB', lw=.8, zorder=1)
axs[0].scatter(np.zeros(len(rec)), rec, color=C['raw'], s=16, zorder=2); axs[0].scatter(np.ones(len(pat)), pat, color=C['fe'], s=16, zorder=2)
axs[0].set_xticks([0, 1]); axs[0].set_xticklabels(['Record-level', 'Patient-grouped']); axs[0].set_xlim(-.4, 1.4)
axs[0].set_ylabel('Pooled ROC-AUC (Top-10)'); axs[0].set_ylim(.55, .82)
axs[0].text(.5, .805, f'mean gap {rec.mean()-pat.mean():.3f}', ha='center', fontsize=8)
panel(axs[0], 'a')
order = [('Raw20', 'Raw20', C['raw']), ('Top10', 'Top-10', C['sel']), ('Top30', 'Top-30', C['sel']), ('FE96', 'FE96', C['fe']), ('FE106', 'FE106\n(with $M_f$)', C['sel'])]
pp = rep[rep.protocol == 'patient']
for i, (k, lab, col) in enumerate(order):
    d = pp[pp.rep == k]
    for j, (m, mk, off) in enumerate([('roc_auc', 'o', -.13), ('pw_auc', 's', .13)]):
        v = d[m].values; x = i + off + np.random.default_rng(i * 7 + j).uniform(-.05, .05, len(v))
        axs[1].scatter(x, v, s=12, marker=mk, color=col, alpha=.85, edgecolor='#333', lw=.3)
        axs[1].plot([i + off - .1, i + off + .1], [v.mean()] * 2, color='#222', lw=1.4)
axs[1].set_xticks(range(len(order))); axs[1].set_xticklabels([o[1] for o in order]); axs[1].set_ylim(.57, .67)
axs[1].set_ylabel('ROC-AUC across 10 partitions')
from matplotlib.lines import Line2D
axs[1].legend(handles=[Line2D([], [], marker='o', ls='', color='#666', label='measurement-level'), Line2D([], [], marker='s', ls='', color='#666', label='patient-weighted')],
              frameon=False, fontsize=7.5, loc='upper left')
panel(axs[1], 'b'); plt.tight_layout(); plt.savefig(f'{FIG}/fig2_validation_representation.png'); plt.close()

# ---------- Fig 3: feature-family ablation
fs = pd.read_csv(f'{O}/T_family_summary.csv', index_col=0).sort_values('auc_mean')
fam = pd.read_csv(f'{O}/T_family_raw.csv')
fig, ax = plt.subplots(figsize=(6.6, 3.9))
def col(k):
    if k == 'FE96 (all)': return C['fe']
    if k.startswith('Shape'): return C['rec']
    if k.startswith('Level'): return C['rand']
    if k.endswith('only'): return '#7A7A7A'
    return C['sel']
for i, k in enumerate(fs.index):
    v = fam[fam.set == k].roc_auc.values
    ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-.15, .15, len(v)), s=9, color=col(k), alpha=.6)
    ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt='o', color=col(k), mec='#222', ms=5, capsize=2, lw=1)
ax.axvline(fs.loc['FE96 (all)', 'auc_mean'], ls=':', color=C['fe'], lw=1)
ax.set_yticks(range(len(fs))); ax.set_yticklabels([f'{k} ({int(fs.loc[k, "n"])})' for k in fs.index], fontsize=8)
ax.set_xlabel('Pooled ROC-AUC (Random Forest; 10 patient-grouped partitions)')
plt.tight_layout(); plt.savefig(f'{FIG}/fig3_family_ablation.png'); plt.close()

# ---------- Fig 4: calibration with patient-bootstrap bands
cc = json.load(open(f'{O}/calibration_curves.json')); cal = pd.read_csv(f'{O}/T_primary.csv', index_col=0)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
for ax, (k, col_) , lab in zip(axs, [('Raw20', C['raw']), ('FE96', C['fe']), ('FE96 recalibrated', C['rec'])], 'abc'):
    d = cc[k]; x = np.array(d['x'], float); yv = np.array(d['y'], float); lo = np.array(d['lo'], float); hi = np.array(d['hi'], float); m = ~np.isnan(x)
    ax.fill_between(x[m], lo[m], hi[m], color=col_, alpha=.2, lw=0); ax.plot(x[m], yv[m], 'o-', color=col_, ms=3.5)
    ax.plot([0, 1], [0, 1], ls='--', color='#777', lw=.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(k, fontsize=9)
    ax.set_xlabel('Predicted probability'); panel(ax, lab)
axs[0].set_ylabel('Observed pathological fraction')
plt.tight_layout(); plt.savefig(f'{FIG}/fig4_calibration.png'); plt.close()

# ---------- Fig 5: patient-level heterogeneity
pe = pd.read_csv(f'{O}/T_patient_errors.csv', index_col=0); prim = pd.read_csv(f'{O}/T_primary.csv', index_col=0)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1, 1.6]))
w = pe.within_auc.dropna().values
axs[0].scatter(np.random.default_rng(1).uniform(-.12, .12, len(w)), w, s=14, color=C['fe'], edgecolor='#333', lw=.3)
axs[0].boxplot(w, positions=[0], widths=.45, showfliers=False, medianprops=dict(color='#222'))
axs[0].axhline(prim.loc['FE96', 'roc_auc'], color=C['tis'], ls='-', lw=1); axs[0].text(.3, prim.loc['FE96', 'roc_auc'] + .01, 'pooled', color=C['tis'], fontsize=7.5)
axs[0].axhline(.5, ls=':', color='#777', lw=.8); axs[0].set_xticks([]); axs[0].set_xlim(-.5, .6)
axs[0].set_ylabel('Within-patient ROC-AUC (FE96)'); panel(axs[0], 'a')
both = pe.dropna(subset=['mean_p_path', 'mean_p_healthy']).sort_values('mean_p_healthy')
xs = np.arange(len(both))
axs[1].vlines(xs, both.mean_p_healthy, both.mean_p_path, color='#BBBBBB', lw=1)
axs[1].scatter(xs, both.mean_p_healthy, s=12, color=C['healthy'], label='healthy measurements', zorder=3)
axs[1].scatter(xs, both.mean_p_path, s=12, color=C['path'], label='pathological measurements', zorder=3)
axs[1].set_xticks([]); axs[1].set_xlabel('Patients with both classes (sorted by healthy mean)'); axs[1].set_ylabel('Mean predicted probability')
axs[1].legend(frameon=False, fontsize=7.5, loc='upper left'); panel(axs[1], 'b')
plt.tight_layout(); plt.savefig(f'{FIG}/fig5_patient_level.png'); plt.close()

# ---------- Fig 6: tissue forest plot
t = pd.read_csv(f'{O}/T_tissue.csv', index_col=0)
names = {'Cartilage': 'Cartilage', 'Lymph Node': 'Lymph node', 'Mucous': 'Mucosa', 'Muscle': 'Muscle', 'Skin': 'Skin'}
fig, ax = plt.subplots(figsize=(6.4, 3.8)); yl = []; i = 0
for tis in ['Mucous', 'Lymph Node', 'Muscle', 'Cartilage', 'Skin']:
    for mdl, col_, mk in [('tissue-specific Raw20', C['raw'], 's'), ('tissue-specific FE96', C['fe'], 's'), ('pooled FE96', C['tis'], 'o')]:
        r = t[(t.tissue == tis) & (t.model == mdl)].iloc[0]
        ax.errorbar(r.roc_auc, -i, xerr=[[r.roc_auc - r.lo], [r.hi - r.roc_auc]], fmt=mk, color=col_, ms=5, capsize=2, lw=1,
                    mfc='white' if r.n_path_pat <= 5 else col_)
        i += 1
    yl.append((-(i - 2), f'{names[tis]}\n({int(r.n_pat)} pts, {int(r.n_path_pat)} path.)')); i += .6
ax.axvline(.5, ls=':', color='#777', lw=.8); ax.set_yticks([v for v, _ in yl]); ax.set_yticklabels([l for _, l in yl], fontsize=8)
ax.set_xlabel('ROC-AUC (95% patient-cluster CI)'); ax.set_xlim(.2, 1.0)
ax.legend(handles=[Line2D([], [], marker='s', ls='', color=C['raw'], label='tissue-specific Raw20'), Line2D([], [], marker='s', ls='', color=C['fe'], label='tissue-specific FE96'),
                   Line2D([], [], marker='o', ls='', color=C['tis'], label='pooled FE96, evaluated within tissue'),
                   Line2D([], [], marker='o', ls='', mfc='white', color='#555', label='open: ≤5 pathological patients')], frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.45, 1.16), ncol=2)
plt.tight_layout(); plt.savefig(f'{FIG}/fig6_tissue.png'); plt.close()

# ---------- Fig 7: referencing sensitivity
r = pd.read_csv(f'{O}/T_reference_raw.csv')
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=False)
for ax, (m, lab, yl_) in zip(axs, [('gain', 'a', 'ΔROC-AUC vs. matched model'), ('pw', 'b', 'Δ patient-weighted ROC-AUC')]):
    for j, rr in enumerate([1, 2, 3]):
        for k, (mode, col_) in enumerate([('healthy', C['rec']), ('random', C['rand'])]):
            d = r[(r.r == rr) & (r['mode'] == mode)]
            v = d.gain.values if m == 'gain' else (d.pw_ref - d.pw_base).values
            x = j + (k - .5) * .32
            ax.boxplot(v, positions=[x], widths=.25, showfliers=False, medianprops=dict(color='#222'))
            ax.scatter(x + np.random.default_rng(j * 3 + k).uniform(-.07, .07, len(v)), v, s=9, color=col_, alpha=.8)
    ax.axhline(0, ls=':', color='#777', lw=.8); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['r = 1', 'r = 2', 'r = 3']); ax.set_ylabel(yl_); panel(ax, lab)
axs[0].legend(handles=[Line2D([], [], marker='o', ls='', color=C['rec'], label='healthy reference (oracle)'), Line2D([], [], marker='o', ls='', color=C['rand'], label='random reference (label-free)')],
              frameon=False, fontsize=7.5, loc='upper center', bbox_to_anchor=(1.1, 1.2), ncol=2)
plt.tight_layout(); plt.savefig(f'{FIG}/fig7_referencing.png'); plt.close()

# ---------- Supplementary: frequency ablation and patient-bootstrap stability
fr = pd.read_csv(f'{O}/T_frequency.csv', index_col=0)
fig, ax = plt.subplots(figsize=(5.2, 2.8)); fr2 = fr.sort_values('mean_fold')
ax.barh(fr2.index, fr2.mean_fold, xerr=fr2.sd_fold, color=C['fe'], alpha=.75, capsize=2); ax.set_xlim(.45, .7); ax.set_xlabel('Mean fold ROC-AUC (± SD)')
plt.tight_layout(); plt.savefig(f'{FIG}/figS_frequency_ablation.png'); plt.close()
st = pd.read_csv(f'{O}/T_stability_patient_bootstrap.csv', index_col=0).head(20).iloc[::-1]
famcol = {'Raw': C['raw'], 'Local differences': C['fe'], 'Log-frequency': C['rec'], 'Band': C['tis'], 'Baseline-normalized': C['rand']}
fig, ax = plt.subplots(figsize=(5.4, 4.2)); ax.barh(st.index, st.selection_probability, color=[famcol[f] for f in st.family])
ax.set_xlabel('Selection probability in Top-10 (100 patient bootstrap resamples)'); ax.set_xlim(0, 1)
ax.legend(handles=[Line2D([], [], marker='s', ls='', color=v, label=k) for k, v in famcol.items()], frameon=False, fontsize=7, loc='lower right')
plt.tight_layout(); plt.savefig(f'{FIG}/figS_stability.png'); plt.close()
print('figures done')
