"""Overfitting checks added during revision (Online Resource 1, Sect. S12, Tables S29-S30, Fig. S3).

(A) resubstitution, out-of-bag and patient-disjoint ROC-AUC for Raw20, Top-10, Top-30 and FE96 (primary partition);
(B) ROC-AUC against the number of FE96 descriptors selected inside training folds (ten repeated partitions);
(C) ROC-AUC against the number of training patients per fold for Raw20 and FE96 (ten repeated partitions).
All checks use the fixed Random Forest of the primary analysis.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from pipeline import np, pd, OUT
from common import make_rf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

y, groups = P.y, P.groups
GS = P.grouped_splits(P.SEED)
PART_SEEDS = [P.SEED + 7919 * (r + 1) for r in range(10)]   # same partitions as stage1_core.py
t0 = time.time()

# ---------------- (A) training vs out-of-bag vs patient-disjoint test
rows = []
for rep in ['Raw20', 'Top10', 'Top30', 'FE96']:
    tr_auc, oob_auc, te_pred = [], [], np.full(len(y), np.nan)
    for f, (tr, te) in enumerate(GS, 1):
        idx, tiss, X = P.design(rep, tr, P.SEED + 100 * f)
        A, B = X[tr][:, idx], X[te][:, idx]
        m = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight='balanced', max_features='sqrt',
                                   random_state=P.SEED + 1000 + f, n_jobs=-1, oob_score=True).fit(A, y[tr])
        tr_auc.append(roc_auc_score(y[tr], m.predict_proba(A)[:, 1]))
        oob_auc.append(roc_auc_score(y[tr], m.oob_decision_function_[:, 1]))
        te_pred[te] = m.predict_proba(B)[:, 1]
    rows.append(dict(representation=rep, n_features=len(idx), train_auc_mean=np.mean(tr_auc), oob_auc_mean=np.mean(oob_auc),
                     test_auc_pooled=roc_auc_score(y, te_pred), test_auc_pw=P.pw_auc(y, te_pred)))
TA = pd.DataFrame(rows); TA['gap_oob_minus_test'] = TA.oob_auc_mean - TA.test_auc_pooled
TA.to_csv(f'{OUT}/T_overfit_train_oob_test.csv', index=False); print(TA.round(3).to_string())

# ---------------- (B) number of descriptors
KS = [5, 10, 20, 30, 40, 60, 80, 96]; rows = []
for r, sd in enumerate(PART_SEEDS):
    G = P.grouped_splits(sd); preds = {k: np.full(len(y), np.nan) for k in KS}
    for f, (tr, te) in enumerate(G, 1):
        order = np.argsort(make_rf(P.SEED + 100 * f + r).fit(P.FX[tr], y[tr]).feature_importances_)[::-1]
        for k in KS:
            idx = order[:k]
            preds[k][te] = make_rf(P.SEED + 1000 + f + r).fit(P.FX[tr][:, idx], y[tr]).predict_proba(P.FX[te][:, idx])[:, 1]
    for k in KS:
        rows.append(dict(partition=r, k=k, auc=roc_auc_score(y, preds[k]), auc_pw=P.pw_auc(y, preds[k])))
TB = pd.DataFrame(rows); TB.to_csv(f'{OUT}/T_overfit_topk_raw.csv', index=False)
SB = TB.groupby('k').agg(auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'), pw_mean=('auc_pw', 'mean'), pw_sd=('auc_pw', 'std')).reset_index()
SB.to_csv(f'{OUT}/T_overfit_topk_summary.csv', index=False); print(SB.round(3).to_string())

# ---------------- (C) number of training patients
FRACS, NDRAW, rows = [0.4, 0.6, 0.8, 1.0], 2, []
for r, sd in enumerate(PART_SEEDS):
    G = P.grouped_splits(sd)
    for frac in FRACS:
        for d in range(1 if frac == 1.0 else NDRAW):
            preds = {rep: np.full(len(y), np.nan) for rep in ['Raw20', 'FE96']}; npat = []
            for f, (tr, te) in enumerate(G, 1):
                rng = np.random.default_rng(P.SEED + 31 * r + 7 * f + 1000 * d + int(frac * 100))
                pats = np.unique(groups[tr])
                for _ in range(100):
                    keep = rng.choice(pats, int(round(frac * len(pats))), replace=False)
                    trs = tr[np.isin(groups[tr], keep)]
                    if len(np.unique(y[trs])) == 2: break
                npat.append(len(keep))
                for rep, cols in [('Raw20', P.RAW_IDX), ('FE96', np.arange(P.FX.shape[1]))]:
                    m = make_rf(P.SEED + 1000 + f + r).fit(P.FX[trs][:, cols], y[trs])
                    preds[rep][te] = m.predict_proba(P.FX[te][:, cols])[:, 1]
            for rep in preds:
                rows.append(dict(partition=r, frac=frac, draw=d, rep=rep, n_train_patients=np.mean(npat),
                                 auc=roc_auc_score(y, preds[rep]), auc_pw=P.pw_auc(y, preds[rep])))
TC = pd.DataFrame(rows); TC.to_csv(f'{OUT}/T_overfit_patient_curve_raw.csv', index=False)
TCp = TC.groupby(['partition', 'frac', 'rep'], as_index=False)[['auc', 'auc_pw', 'n_train_patients']].mean()
SC = TCp.groupby(['frac', 'rep']).agg(n_train_patients=('n_train_patients', 'mean'), auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'),
                                      pw_mean=('auc_pw', 'mean'), pw_sd=('auc_pw', 'std')).reset_index()
d = TCp.pivot_table(index=['partition', 'frac'], columns='rep', values=['auc', 'auc_pw'])
dd = pd.DataFrame({'d_auc': d[('auc', 'FE96')] - d[('auc', 'Raw20')], 'd_pw': d[('auc_pw', 'FE96')] - d[('auc_pw', 'Raw20')]}).reset_index()
SD = dd.groupby('frac').agg(dFE96_Raw20_auc=('d_auc', 'mean'), sd_auc=('d_auc', 'std'), n_pos_auc=('d_auc', lambda v: int((v > 0).sum())),
                            dFE96_Raw20_pw=('d_pw', 'mean'), sd_pw=('d_pw', 'std'), n_pos_pw=('d_pw', lambda v: int((v > 0).sum()))).reset_index()
SC.to_csv(f'{OUT}/T_overfit_patient_curve_summary.csv', index=False); SD.to_csv(f'{OUT}/T_overfit_patient_curve_diff.csv', index=False)
print(SC.round(3).to_string()); print(SD.round(3).to_string()); print('done in', round(time.time() - t0), 's')
