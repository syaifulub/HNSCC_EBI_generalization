"""Stage 4: integrate the inner-validated deep-learning benchmark run in Colab (same patient folds)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import *
D = f'{OUT}/dl'
dl = pd.read_csv(f'{D}/dl_oof.csv', dtype={'patientID': str})
prim = pd.read_csv(f'{OUT}/oof_primary.csv', dtype={'patientID': str})
folds = pd.read_csv(f'{OUT}/folds_primary.csv', dtype={'patientID': str}).set_index('patientID').fold
assert len(dl) == len(y) and (dl.patientID.values == groups).all() and (dl.y.values == y).all(), 'row order mismatch'
assert (dl.fold.values == pd.Series(groups).map(folds).values).all(), 'fold mismatch'
M = ['CNN', 'LSTM', 'DenseNet1D', 'TCN', 'Transformer']
rows = []
for m in M:
    p = dl[m].to_numpy(); lo, hi = np.quantile([roc_auc_score(y[ii], p[ii]) for ii, w in boot_patients(B=2000)], [.025, .975])
    rows.append(dict(model=m, roc_auc=roc_auc_score(y, p), lo=lo, hi=hi, pw_auc=pw_auc(y, p, W_PAT), pr_auc=average_precision_score(y, p),
                     brier=brier_score_loss(y, p), bal_acc=op_metrics(y, (p >= .5).astype(int))['balanced_accuracy'], slope=cal_int_slope(y, p)[1]))
res = pd.DataFrame(rows).set_index('model')
pt = pd.read_csv(f'{D}/dl_params_time.csv')
pt['fold_seconds'] = pt.groupby('model').elapsed_seconds.diff().fillna(pt.elapsed_seconds)
agg = pt.groupby('model').agg(parameters=('parameters', 'first'), total_minutes=('elapsed_seconds', lambda s: s.max() / 60),
                              epochs_min=('best_epoch', 'min'), epochs_median=('best_epoch', 'median'), epochs_max=('best_epoch', 'max'))
res = res.join(agg); save('T_dl_inner.csv', res); print(res.round(3).to_string())
tests = []
fe = prim.FE96.to_numpy(); raw = prim.Raw20.to_numpy()
for m in M:
    for ref, pr in [('FE96 RF', fe), ('Raw20 RF', raw)]:
        o, p_ = perm_test(dl[m].to_numpy(), pr); tests.append(dict(comparison=f'{m} - {ref}', diff=o, p=p_))
tests = pd.DataFrame(tests); tests['p_holm'] = holm(tests.p.values); save('T_dl_tests.csv', tests); print(tests.round(4).to_string())
# convergence summary: inner validation AUC curve averaged over folds/inner splits
cv = pd.read_csv(f'{D}/dl_curves.csv')
c = cv.groupby(['model', 'epoch'])[['train_loss', 'val_loss', 'val_auc']].mean().reset_index(); c.to_csv(f'{OUT}/T_dl_curves_mean.csv', index=False)
summ = c.groupby('model').apply(lambda d: pd.Series(dict(best_mean_epoch=int(d.loc[d.val_auc.idxmax(), 'epoch']), best_mean_val_auc=d.val_auc.max(),
                                                         val_auc_ep15=float(d[d.epoch == 15].val_auc.iloc[0]), val_auc_ep100=float(d[d.epoch == 100].val_auc.iloc[0]),
                                                         val_loss_min_epoch=int(d.loc[d.val_loss.idxmin(), 'epoch']))))
save('T_dl_convergence.csv', summ); print(summ.round(3).to_string())
