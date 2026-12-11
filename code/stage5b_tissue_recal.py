"""Stage 5b: tissue-specific Platt recalibration of the same FE96 Random Forest (learned on inner OOF of training patients)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import *
GS = grouped_splits(SEED); prim = pd.read_csv(f'{OUT}/oof_primary.csv'); P = prim.FE96.to_numpy()
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
PT = np.full(len(y), np.nan)
for f, (tr, te) in enumerate(GS, 1):
    pi = inner_oof('FE96', tr, f)
    for t in np.unique(tissue):
        a = tissue[tr] == t; b = te[tissue[te] == t]
        if len(b) == 0: continue
        if len(np.unique(y[tr][a])) == 2 and a.sum() >= 20:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(lg(pi[a]), y[tr][a]); PT[b] = m.predict_proba(lg(P[b]))[:, 1]
        else:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(lg(pi), y[tr]); PT[b] = m.predict_proba(lg(P[b]))[:, 1]
prim['FE96_tissue_recal'] = PT; prim.to_csv(f'{OUT}/oof_primary.csv', index=False)
MU = tissue == 'Mucous'
def nb(yy, pp, t): d = pp >= t; return (d & (yy == 1)).mean() - (d & (yy == 0)).mean() * t / (1 - t)
def nb_all(yy, t): pv = yy.mean(); return pv - (1 - pv) * t / (1 - t)
TH = np.round(np.arange(0.20, 0.81, 0.05), 2); rows = []
for scope, mask in [('All tissues', np.ones(len(y), bool)), ('Mucosa', MU), ('Lymph node', tissue == 'Lymph Node')]:
    for t in TH:
        ex = []
        for ii, w in boot_patients(B=1000):
            jj = ii[mask[ii]]
            if len(np.unique(y[jj])) < 2: continue
            ex.append(nb(y[jj], PT[jj], t) - max(nb_all(y[jj], t), 0))
        rows.append(dict(scope=scope, threshold=t, FE96_tissue_recal=nb(y[mask], PT[mask], t), FE96_global_recal=nb(y[mask], prim.FE96_recal.values[mask], t),
                         treat_all=nb_all(y[mask], t), excess=nb(y[mask], PT[mask], t) - max(nb_all(y[mask], t), 0), excess_lo=np.quantile(ex, .025), excess_hi=np.quantile(ex, .975)))
d = pd.DataFrame(rows); save('T_dca_tissue_recal.csv', d); print(d.round(3).to_string())
cal = {}
for scope, mask in [('All tissues', np.ones(len(y), bool)), ('Mucosa', MU), ('Lymph node', tissue == 'Lymph Node')]:
    i_, s_ = cal_int_slope(y[mask], PT[mask]); cal[scope] = dict(auc=roc_auc_score(y[mask], PT[mask]), brier=brier_score_loss(y[mask], PT[mask]), ece10=ece(y[mask], PT[mask]), intercept=i_, slope=s_,
                                                               brier_global=brier_score_loss(y[mask], prim.FE96_recal.values[mask]), ece_global=ece(y[mask], prim.FE96_recal.values[mask]))
save('tissue_recal_calibration.json', cal); print(json.dumps(cal, indent=1))
