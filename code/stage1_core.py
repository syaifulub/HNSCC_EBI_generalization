"""Stage 1: primary analysis, operating points, recalibration, patient-weighted metrics, baselines, model benchmark,
validation protocol, repeated partitions, LOPO, uncertainty decomposition."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import *
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import LeaveOneGroupOut
t0 = time.time(); log = lambda *a: (print(f'[{time.time()-t0:6.0f}s]', *a), sys.stdout.flush())

GS = grouped_splits(SEED)
fold_of = np.zeros(len(y), int)
for f, (tr, te) in enumerate(GS, 1): fold_of[te] = f
pd.DataFrame({'patientID': groups, 'Type': tissue, 'y': y, 'fold': fold_of}).drop_duplicates('patientID')[['patientID', 'fold']] \
  .to_csv(f'{OUT}/folds_primary.csv', index=False)

# ---------------- primary representations with inner-CV operating point and recalibration
REPS = ['Raw20', 'FE96', 'Top10', 'Top30', 'FE106']
P, P_rec, THR, SEL = {}, {}, {}, {}
for rep in REPS:
    p = np.full(len(y), np.nan); prc = np.full(len(y), np.nan); thr_pred = np.zeros(len(y), int); sel = []
    for f, (tr, te) in enumerate(GS, 1):
        p[te], idx = fit_predict(rep, tr, te, f)
        if rep.startswith('Top'): sel.append([COLS96[j] for j in idx])
        pi = inner_oof(rep, tr, f)
        # threshold giving >=90% sensitivity on inner OOF of training patients
        pos = np.sort(pi[y[tr] == 1]); t90 = pos[int(np.floor(0.10 * len(pos)))]
        thr_pred[te] = (p[te] >= t90).astype(int)
        # Platt recalibration learned on training patients only
        q = np.clip(pi, 1e-4, 1 - 1e-4); lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(q / (1 - q)).reshape(-1, 1), y[tr])
        qt = np.clip(p[te], 1e-4, 1 - 1e-4); prc[te] = lr.predict_proba(np.log(qt / (1 - qt)).reshape(-1, 1))[:, 1]
    P[rep], P_rec[rep], THR[rep], SEL[rep] = p, prc, thr_pred, sel
    log('primary', rep, round(roc_auc_score(y, p), 4))
pd.DataFrame({**{k: v for k, v in P.items()}, **{k + '_recal': v for k, v in P_rec.items()},
              **{k + '_op90': v for k, v in THR.items()}, 'patientID': groups, 'Type': tissue, 'y': y, 'fold': fold_of}) \
  .to_csv(f'{OUT}/oof_primary.csv', index=False)
json.dump(SEL, open(f'{OUT}/selected_features_primary.json', 'w'), indent=1)

rows = []
for rep in REPS:
    p = P[rep]; m = metrics(y, p); i, s = cal_int_slope(y, p)
    r = dict(rep=rep, roc_auc=m['roc_auc'], pw_auc=pw_auc(y, p, W_PAT), pr_auc=m['pr_auc'], brier=m['brier'], ece10=ece(y, p),
             cal_int=i, cal_slope=s)
    wp = within_patient_auc(p); r['within_patient_auc_median'] = np.median(list(wp.values())); r['n_within'] = len(wp)
    r.update({f'{k}@0.5': v for k, v in op_metrics(y, (p >= .5).astype(int)).items()})
    r.update({f'{k}@sens90': v for k, v in op_metrics(y, THR[rep]).items()})
    pr = P_rec[rep]; i2, s2 = cal_int_slope(y, pr)
    r.update(recal_brier=brier_score_loss(y, pr), recal_ece10=ece(y, pr), recal_int=i2, recal_slope=s2, recal_auc=roc_auc_score(y, pr))
    rows.append(r)
prim = pd.DataFrame(rows).set_index('rep'); save('T_primary.csv', prim); log('\n' + prim.round(3).T.to_string())

# ---------------- bootstrap CIs (patient clusters) for key metrics and paired differences
keys = ['roc_auc', 'pw_auc', 'brier', 'cal_int', 'cal_slope', 'ece10', 'bal_acc', 'sens90', 'spec90']
bs = {rep: {k: [] for k in keys} for rep in REPS}
pairs = [('FE96', 'Raw20'), ('Top10', 'Raw20'), ('Top30', 'Raw20'), ('Top10', 'FE96'), ('Top10', 'Top30')]
dbs = {pr: {'roc_auc': [], 'pw_auc': []} for pr in pairs}
for ii, w in boot_patients():
    yy = y[ii]; vals = {}
    for rep in REPS:
        p = P[rep][ii]; v = vals[rep] = {}
        v['roc_auc'] = roc_auc_score(yy, p); v['pw_auc'] = roc_auc_score(yy, p, sample_weight=w)
        v['brier'] = brier_score_loss(yy, p); v['cal_int'], v['cal_slope'] = cal_int_slope(yy, p); v['ece10'] = ece(yy, p)
        om = op_metrics(yy, (p >= .5).astype(int)); v['bal_acc'] = om['balanced_accuracy']
        o9 = op_metrics(yy, THR[rep][ii]); v['sens90'] = o9['sensitivity']; v['spec90'] = o9['specificity']
        for k in keys: bs[rep][k].append(v[k])
    for a, b in pairs:
        for k in ['roc_auc', 'pw_auc']: dbs[(a, b)][k].append(vals[a][k] - vals[b][k])
ci = pd.DataFrame([{**{'rep': rep}, **{f'{k}_lo': np.quantile(bs[rep][k], .025) for k in keys},
                    **{f'{k}_hi': np.quantile(bs[rep][k], .975) for k in keys}, **{f'{k}_sd': np.std(bs[rep][k]) for k in keys}} for rep in REPS]).set_index('rep')
save('T_primary_ci.csv', ci); log('bootstrap done')

tests = []
for a, b in pairs:
    for k, mt in [('roc_auc', 'auc'), ('pw_auc', 'pw')]:
        obs, pv = perm_test(P[a], P[b], mt)
        d = np.array(dbs[(a, b)][k])
        tests.append(dict(comparison=f'{a}-{b}', metric=k, diff=obs, ci_lo=np.quantile(d, .025), ci_hi=np.quantile(d, .975),
                          boot_sd=d.std(), p=pv))
tests = pd.DataFrame(tests)
for k in ['roc_auc', 'pw_auc']:
    m = tests.metric == k; tests.loc[m, 'p_holm'] = holm(tests.loc[m, 'p'].values)
save('T_paired_tests.csv', tests); log('\n' + tests.round(4).to_string())

# ---------------- baselines and model benchmark (FE96 unless stated)
def lr_model(): return LogisticRegression(C=1.0, max_iter=2000)
SLOPE_COLS = [COLS96.index(c) for c in ['X_log_slope', 'X_log_intercept', 'P_log_slope', 'P_log_intercept']]
def oof_custom(make, Xd, splits=GS, scale=False):
    p = np.full(len(y), np.nan)
    for f, (tr, te) in enumerate(splits, 1):
        A, B = Xd[tr], Xd[te]
        if scale: sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
        p[te] = make(f).fit(A, y[tr]).predict_proba(B)[:, 1]
    return p
BM = {}
BM['Tissue only (RF)'] = oof_custom(lambda f: make_rf(SEED + 1000 + f), T)
BM['P10 only (logistic)'] = oof_custom(lambda f: lr_model(), df[['P10']].to_numpy(), scale=True)
BM['Raw20 (logistic)'] = oof_custom(lambda f: lr_model(), FX[:, RAW_IDX], scale=True)
BM['Log-frequency trend, 4 features (logistic)'] = oof_custom(lambda f: lr_model(), FX[:, SLOPE_COLS], scale=True)
BM['FE96 (logistic)'] = oof_custom(lambda f: LogisticRegression(C=0.1, max_iter=5000), FX, scale=True)
BM['FE96 (Random Forest)'] = P['FE96']
BM['FE96 (Hist. Gradient Boosting)'] = oof_custom(lambda f: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, random_state=SEED + f), FX)
BM['FE96 (Decision Tree)'] = oof_custom(lambda f: DecisionTreeClassifier(class_weight='balanced', min_samples_leaf=2, random_state=SEED + f), FX)
BM['FE96 (AdaBoost)'] = oof_custom(lambda f: AdaBoostClassifier(n_estimators=100, learning_rate=0.05, random_state=SEED + f), FX)
log('baselines done')

# tuned MLP: hyperparameters chosen by inner patient-grouped CV on training patients only
GRID = [dict(hidden_layer_sizes=h, alpha=a, max_iter=it) for h in [(16,), (32, 16)] for a in [1e-3, 1e-1] for it in [100, 300]]
def tuned_mlp(Xd):
    p = np.full(len(y), np.nan); chosen = []
    for f, (tr, te) in enumerate(GS, 1):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED + 77 + f).split(Xd[tr], y[tr], groups[tr]))
        best, bscore = None, -1
        for g in GRID:
            sc_ = []
            for a, b in inner:
                ta, tb = tr[a], tr[b]; s = StandardScaler().fit(Xd[ta])
                m = MLPClassifier(random_state=SEED + f, **g).fit(s.transform(Xd[ta]), y[ta])
                sc_.append(roc_auc_score(y[tb], m.predict_proba(s.transform(Xd[tb]))[:, 1]))
            if np.mean(sc_) > bscore: best, bscore = g, np.mean(sc_)
        s = StandardScaler().fit(Xd[tr]); chosen.append(str(best))
        ps = []
        for seed in range(5):  # average of five training seeds
            m = MLPClassifier(random_state=SEED + 10 * f + seed, **best).fit(s.transform(Xd[tr]), y[tr])
            ps.append(m.predict_proba(s.transform(Xd[te]))[:, 1])
        p[te] = np.mean(ps, 0)
    return p, chosen
BM['Raw20 (tuned MLP)'], ch1 = tuned_mlp(FX[:, RAW_IDX])
BM['FE96 (tuned MLP)'], ch2 = tuned_mlp(FX)
json.dump({'Raw20': ch1, 'FE96': ch2}, open(f'{OUT}/mlp_selected_configs.json', 'w'), indent=1)
log('MLP done')
bmr = []
for k, p in BM.items():
    lo, hi = np.quantile([roc_auc_score(y[ii], p[ii]) for ii, w in boot_patients(B=1000)], [.025, .975])
    bmr.append(dict(model=k, roc_auc=roc_auc_score(y, p), lo=lo, hi=hi, pw_auc=pw_auc(y, p, W_PAT), pr_auc=average_precision_score(y, p),
                    brier=brier_score_loss(y, p), bal_acc=op_metrics(y, (p >= .5).astype(int))['balanced_accuracy']))
bmr = pd.DataFrame(bmr).set_index('model'); save('T_benchmark.csv', bmr); log('\n' + bmr.round(3).to_string())
pd.DataFrame(BM).assign(patientID=groups, y=y).to_csv(f'{OUT}/oof_benchmark.csv', index=False)

# ---------------- validation protocol + repeated partitions (fold assignments saved)
R = 10; rep_rows = []; fold_tab = {}
REP_REPS = ['Raw20', 'FE96', 'Top10', 'Top30', 'Top30+T', 'FE106']
for r in range(R):
    sd = SEED + 7919 * (r + 1); G = grouped_splits(sd)
    fa = np.zeros(len(y), int)
    for f, (tr, te) in enumerate(G, 1): fa[te] = f
    fold_tab[f'rep{r}'] = pd.Series(fa, index=groups).groupby(level=0).first()
    pr_ = {}
    for rep in REP_REPS:
        p = oof(rep, G, base=97 * (r + 1)); pr_[rep] = p
        rep_rows.append(dict(rep_id=r, protocol='patient', rep=rep, roc_auc=roc_auc_score(y, p), pw_auc=pw_auc(y, p, W_PAT),
                             mean_fold_auc=np.mean([roc_auc_score(y[te], p[te]) for _, te in G]), brier=brier_score_loss(y, p), ece10=ece(y, p)))
    S = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=sd).split(FX, y))
    p = oof('Top10', S, base=97 * (r + 1))
    rep_rows.append(dict(rep_id=r, protocol='record', rep='Top10', roc_auc=roc_auc_score(y, p), pw_auc=pw_auc(y, p, W_PAT),
                         mean_fold_auc=np.mean([roc_auc_score(y[te], p[te]) for _, te in S]), brier=brier_score_loss(y, p), ece10=ece(y, p)))
    pd.DataFrame(pr_).assign(patientID=groups, y=y).to_csv(f'{OUT}/oof_repeat{r}.csv', index=False)
    log('repeat', r)
# primary partition record-level as well
S0 = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(FX, y)); p = oof('Top10', S0)
vp = dict(record_mean_fold=np.mean([roc_auc_score(y[te], p[te]) for _, te in S0]), record_sd=np.std([roc_auc_score(y[te], p[te]) for _, te in S0], ddof=1),
          record_pooled=roc_auc_score(y, p),
          patient_mean_fold=np.mean([roc_auc_score(y[te], P['Top10'][te]) for _, te in GS]), patient_sd=np.std([roc_auc_score(y[te], P['Top10'][te]) for _, te in GS], ddof=1),
          patient_pooled=roc_auc_score(y, P['Top10']))
save('validation_protocol_primary.json', vp); log(vp)
rep = pd.DataFrame(rep_rows); save('T_repeated_raw.csv', rep)
pd.DataFrame(fold_tab).to_csv(f'{OUT}/folds_repeated.csv')
summ = rep.groupby(['protocol', 'rep'])[['roc_auc', 'pw_auc', 'mean_fold_auc', 'brier', 'ece10']].agg(['mean', 'std', 'min', 'max'])
save('T_repeated_summary.csv', summ); log('\n' + summ.round(3).to_string())

# ---------------- uncertainty decomposition for paired differences
pv = rep[rep.protocol == 'patient'].pivot(index='rep_id', columns='rep', values='roc_auc')
dec = []
for a, b in [('FE96', 'Raw20'), ('Top10', 'Raw20'), ('Top30', 'Raw20')]:
    part_sd = (pv[a] - pv[b]).std(ddof=1); comp_sd = np.std(dbs[(a, b)]['roc_auc'])
    d0 = roc_auc_score(y, P[a]) - roc_auc_score(y, P[b]); dm = (pv[a] - pv[b]).mean()
    tot = np.sqrt(part_sd ** 2 + comp_sd ** 2)
    dec.append(dict(comparison=f'{a}-{b}', diff_primary=d0, diff_mean_repeats=dm, sd_partition=part_sd, sd_patient_composition=comp_sd,
                    sd_total=tot, approx_ci_lo=dm - 1.96 * tot, approx_ci_hi=dm + 1.96 * tot, n_repeats_positive=int(((pv[a] - pv[b]) > 0).sum())))
dec = pd.DataFrame(dec); save('T_uncertainty_decomposition.csv', dec); log('\n' + dec.round(4).to_string())

# ---------------- leave-one-patient-out
LO = list(LeaveOneGroupOut().split(FX, y, groups)); lopo = []
for rep_ in ['Raw20', 'FE96', 'Top30']:
    p = oof(rep_, LO, base=5)
    lopo.append(dict(rep=rep_, roc_auc=roc_auc_score(y, p), pw_auc=pw_auc(y, p, W_PAT), brier=brier_score_loss(y, p)))
    log('LOPO', rep_)
save('T_lopo.csv', pd.DataFrame(lopo).set_index('rep')); log(pd.DataFrame(lopo).round(4).to_string())
log('STAGE 1 DONE')
