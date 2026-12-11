"""Stage 2: feature-family ablation, shape vs level, patient-level stability, tissue-specific CIs and lymph-node
analysis, calibration detail, frequency ablation, tissue-aware models, healthy-reference sensitivity, patient-level errors."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import *
from itertools import combinations
t0 = time.time(); log = lambda *a: (print(f'[{time.time()-t0:6.0f}s]', *a), sys.stdout.flush())
GS = grouped_splits(SEED)
prim = pd.read_csv(f'{OUT}/oof_primary.csv')
P = {k: prim[k].to_numpy() for k in ['Raw20', 'FE96', 'Top10', 'Top30', 'FE106']}
PREC = prim['FE96_recal'].to_numpy()

# ---------------- feature families
fam = {}
for c in COLS96:
    if c in RAW_COLS: fam[c] = 'Raw'
    elif c[:2] in ('dX', 'dP') or c.startswith('relX') or c.startswith('relP'): fam[c] = 'Local differences'
    elif 'rel10' in c: fam[c] = 'Baseline-normalized'
    elif any(s in c for s in ['_L_mean', '_M_mean', '_H_mean', 'LHdiff', 'LHratio']): fam[c] = 'Band'
    elif '_log_' in c: fam[c] = 'Log-frequency'
    else: raise ValueError(c)
FAMS = ['Raw', 'Local differences', 'Baseline-normalized', 'Band', 'Log-frequency']
LEVEL = set(RAW_COLS) | {c for c in COLS96 if any(s in c for s in ['_L_mean', '_M_mean', '_H_mean', 'log_intercept', 'log_auc'])}
SHAPE = [c for c in COLS96 if c not in LEVEL]
sets = {'FE96 (all)': COLS96}
for f_ in FAMS: sets[f'{f_} only'] = [c for c in COLS96 if fam[c] == f_]
for f_ in FAMS[1:]: sets[f'FE96 without {f_}'] = [c for c in COLS96 if fam[c] != f_]
sets['Shape-only descriptors'] = SHAPE; sets['Level-only descriptors'] = [c for c in COLS96 if c in LEVEL]
json.dump({k: len(v) for k, v in sets.items()}, open(f'{OUT}/family_sizes.json', 'w'), indent=1)
json.dump(fam, open(f'{OUT}/feature_families.json', 'w'), indent=1)

def oof_cols(cols, splits, base=0):
    ix = [COLS96.index(c) for c in cols]; p = np.full(len(y), np.nan)
    for f, (tr, te) in enumerate(splits, 1):
        p[te] = make_rf(SEED + 1000 + f + base).fit(FX[tr][:, ix], y[tr]).predict_proba(FX[te][:, ix])[:, 1]
    return p
famrows = []
for r in range(10):
    G = GS if r == 0 else grouped_splits(SEED + 7919 * r)
    for k, cols in sets.items():
        p = oof_cols(cols, G, base=97 * r)
        famrows.append(dict(rep_id=r, set=k, n=len(cols), roc_auc=roc_auc_score(y, p), pw_auc=pw_auc(y, p, W_PAT)))
    log('family repeat', r)
famdf = pd.DataFrame(famrows); save('T_family_raw.csv', famdf)
fs = famdf.groupby('set').agg(n=('n', 'first'), auc_primary=('roc_auc', lambda s: s.iloc[0]), auc_mean=('roc_auc', 'mean'),
                             auc_sd=('roc_auc', 'std'), pw_mean=('pw_auc', 'mean'))
ref = famdf[famdf.set == 'FE96 (all)'].set_index('rep_id').roc_auc
fs['delta_vs_FE96_mean'] = [ (famdf[famdf.set == k].set_index('rep_id').roc_auc - ref).mean() for k in fs.index]
fs['delta_vs_FE96_sd'] = [ (famdf[famdf.set == k].set_index('rep_id').roc_auc - ref).std() for k in fs.index]
save('T_family_summary.csv', fs.sort_values('auc_mean', ascending=False)); log('\n' + fs.round(4).to_string())

# ---------------- patient-level selection stability (bootstrap over patients)
pats = np.unique(groups); pidx = {g: np.where(groups == g)[0] for g in pats}; rng = np.random.default_rng(SEED + 5)
cnt10 = pd.Series(0, index=COLS96, dtype=float); sets10 = []
B = 100
for b in range(B):
    s = rng.choice(pats, len(pats), replace=True); ii = np.concatenate([pidx[g] for g in s])
    if len(np.unique(y[ii])) < 2: continue
    top = select_topk_rf(FX[ii], y[ii], 10, SEED + 300 + b); names = [COLS96[j] for j in top]
    cnt10[names] += 1; sets10.append(set(names))
stab = (cnt10 / len(sets10)).sort_values(ascending=False)
jac = np.mean([len(a & b) / len(a | b) for a, b in combinations(sets10, 2)])
stab_df = pd.DataFrame({'selection_probability': stab, 'family': [fam[c] for c in stab.index]})
save('T_stability_patient_bootstrap.csv', stab_df)
fam_share = stab_df.groupby('family').selection_probability.sum() / 10
save('stability_summary.json', {'n_bootstrap': len(sets10), 'mean_pairwise_jaccard_top10': jac, 'family_share_of_top10': fam_share.to_dict(),
                                'n_features_prob_ge_0.5': int((stab >= .5).sum())})
log('stability jaccard', round(jac, 3), stab.head(12).round(2).to_dict())

# ---------------- measurements per patient
npp = pd.Series(groups).value_counts()
mp = {'overall': dict(median=float(npp.median()), q1=float(npp.quantile(.25)), q3=float(npp.quantile(.75)), min=int(npp.min()), max=int(npp.max()))}
for t in sorted(np.unique(tissue)):
    v = pd.Series(groups[tissue == t]).value_counts(); mp[t] = dict(median=float(v.median()), min=int(v.min()), max=int(v.max()))
save('measurements_per_patient.json', mp); log(mp['overall'])

# ---------------- tissue-specific models with patient-cluster CIs
def boot_ci_sub(yy, pp, gg, B=2000, seed=SEED):
    pt = np.unique(gg); ix = {g: np.where(gg == g)[0] for g in pt}; r = np.random.default_rng(seed); v = []
    for _ in range(B):
        s = r.choice(pt, len(pt), replace=True); ii = np.concatenate([ix[g] for g in s])
        if len(np.unique(yy[ii])) == 2: v.append(roc_auc_score(yy[ii], pp[ii]))
    return np.quantile(v, [.025, .975])
trows = []
for t in sorted(np.unique(tissue)):
    ix = np.where(tissue == t)[0]; yt, gt = y[ix], groups[ix]; Xt = FX[ix]
    npath = len(np.unique(gt[yt == 1])); nh = len(np.unique(gt[yt == 0])); k = min(5, npath, nh)
    sp = list(StratifiedGroupKFold(k, shuffle=True, random_state=SEED).split(Xt, yt, gt))
    for rep_, cols in [('Raw20', RAW_IDX), ('FE96', np.arange(FX.shape[1]))]:
        p = np.full(len(ix), np.nan)
        for f, (a, b) in enumerate(sp, 1):
            p[b] = make_rf(SEED + f).fit(Xt[a][:, cols], yt[a]).predict_proba(Xt[b][:, cols])[:, 1]
        lo, hi = boot_ci_sub(yt, p, gt)
        trows.append(dict(tissue=t, model=f'tissue-specific {rep_}', n_meas=len(ix), n_pat=len(np.unique(gt)), n_path_pat=npath, folds=k,
                          roc_auc=roc_auc_score(yt, p), lo=lo, hi=hi, unstable=npath < 5))
    for rep_ in ['Raw20', 'FE96']:
        pp = P[rep_][ix]; lo, hi = boot_ci_sub(yt, pp, gt)
        trows.append(dict(tissue=t, model=f'pooled {rep_}', n_meas=len(ix), n_pat=len(np.unique(gt)), n_path_pat=npath, folds=5,
                          roc_auc=roc_auc_score(yt, pp), lo=lo, hi=hi, unstable=npath < 5))
tis = pd.DataFrame(trows); save('T_tissue.csv', tis); log('\n' + tis.round(3).to_string())

# ---------------- lymph-node deep dive
ln = np.where(tissue == 'Lymph Node')[0]
site = df.Site.to_numpy()
lnrows = []
for s_ in pd.Series(site[ln]).value_counts().index:
    ii = ln[site[ln] == s_]
    if len(np.unique(y[ii])) == 2:
        lnrows.append(dict(site=s_, n_meas=len(ii), n_pat=len(np.unique(groups[ii])), n_path_pat=len(np.unique(groups[ii][y[ii] == 1])),
                           pooled_FE96_auc=roc_auc_score(y[ii], P['FE96'][ii])))
    else:
        lnrows.append(dict(site=s_, n_meas=len(ii), n_pat=len(np.unique(groups[ii])), n_path_pat=len(np.unique(groups[ii][y[ii] == 1])), pooled_FE96_auc=np.nan))
lnsite = pd.DataFrame(lnrows); save('T_lymph_site.csv', lnsite)
# direction consistency of key raw/shape features within lymph-node patients that have both classes
lnp = [g for g in np.unique(groups[ln]) if len(np.unique(y[ln][groups[ln] == g])) == 2]
dirs = {}
for c in ['X10', 'X50', 'X100', 'P10', 'P50', 'P_log_r2', 'P_log_slope', 'X_log_slope']:
    j = COLS96.index(c); sg = []
    for g in lnp:
        ii = ln[groups[ln] == g]; sg.append(np.sign(FX[ii][y[ii] == 1, j].mean() - FX[ii][y[ii] == 0, j].mean()))
    dirs[c] = dict(n_patients=len(lnp), frac_pathologic_higher=float(np.mean(np.array(sg) > 0)))
# same check for mucosa for comparison
mu = np.where(tissue == 'Mucous')[0]; mup = [g for g in np.unique(groups[mu]) if len(np.unique(y[mu][groups[mu] == g])) == 2]
dirs_mu = {}
for c in ['X10', 'X50', 'X100', 'P10', 'P50', 'P_log_r2', 'P_log_slope', 'X_log_slope']:
    j = COLS96.index(c); sg = []
    for g in mup:
        ii = mu[groups[mu] == g]; sg.append(np.sign(FX[ii][y[ii] == 1, j].mean() - FX[ii][y[ii] == 0, j].mean()))
    dirs_mu[c] = dict(n_patients=len(mup), frac_pathologic_higher=float(np.mean(np.array(sg) > 0)))
# patient-level separability within lymph node: within-patient AUC of pooled model
wln = within_patient_auc(P['FE96'][ln], y[ln], groups[ln])
save('lymph_node_analysis.json', {'direction_lymph': dirs, 'direction_mucosa': dirs_mu, 'within_patient_auc_lymph': wln,
                                  'median_within_patient_auc_lymph': float(np.median(list(wln.values()))) if wln else None})
log('LN', lnsite.to_dict('records'), dirs)

# ---------------- calibration detail
def ece_q(yy, p, n=10):
    q = np.quantile(p, np.linspace(0, 1, n + 1)); e = 0
    for i in range(n):
        m = (p >= q[i]) & (p <= q[i + 1]) if i == n - 1 else (p >= q[i]) & (p < q[i + 1])
        if m.any(): e += m.mean() * abs(yy[m].mean() - p[m].mean())
    return e
calrows = []
for name, p in [('Raw20', P['Raw20']), ('FE96', P['FE96']), ('FE96 recalibrated', PREC)]:
    r = dict(model=name, **{f'ece_{n}bins': ece(y, p, n) for n in [5, 10, 15, 20]}, ece_10_equal_mass=ece_q(y, p))
    for t in ['Lymph Node', 'Mucous']:
        ii = tissue == t; i_, s_ = cal_int_slope(y[ii], p[ii])
        r[f'{t}_int'] = i_; r[f'{t}_slope'] = s_; r[f'{t}_ece10'] = ece(y[ii], p[ii])
    calrows.append(r)
cal = pd.DataFrame(calrows).set_index('model')
# bootstrap CI for recalibrated metrics
bsr = {k: [] for k in ['brier', 'int', 'slope']}
for ii, w in boot_patients():
    bsr['brier'].append(brier_score_loss(y[ii], PREC[ii])); a, b = cal_int_slope(y[ii], PREC[ii]); bsr['int'].append(a); bsr['slope'].append(b)
for k in bsr: cal.loc['FE96 recalibrated', f'{k}_lo'], cal.loc['FE96 recalibrated', f'{k}_hi'] = np.quantile(bsr[k], [.025, .975])
save('T_calibration_detail.csv', cal); log('\n' + cal.round(3).T.to_string())
# calibration curve with patient-bootstrap bands
bins = np.linspace(0, 1, 11); curves = {}
for name, p in [('Raw20', P['Raw20']), ('FE96', P['FE96']), ('FE96 recalibrated', PREC)]:
    def curve(yy, pp):
        out = []
        for i in range(10):
            m = (pp >= bins[i]) & (pp < bins[i + 1] if i < 9 else pp <= 1)
            out.append((pp[m].mean(), yy[m].mean()) if m.sum() >= 5 else (np.nan, np.nan))
        return np.array(out)
    base = curve(y, p); bb = []
    for ii, w in boot_patients(B=500): bb.append(curve(y[ii], p[ii])[:, 1])
    bb = np.array(bb)
    curves[name] = dict(x=base[:, 0].tolist(), y=base[:, 1].tolist(), lo=np.nanquantile(bb, .025, axis=0).tolist(), hi=np.nanquantile(bb, .975, axis=0).tolist())
json.dump(curves, open(f'{OUT}/calibration_curves.json', 'w'))
log('calibration done')

# ---------------- frequency ablation (raw channels)
FS = {'10 kHz': [10], '10-30 kHz': [10, 20, 30], '40-70 kHz': [40, 50, 60, 70], '80-100 kHz': [80, 90, 100], '10-100 kHz': list(FREQS)}
fr = []
for lab, fs_ in FS.items():
    cols = [COLS96.index(c) for f_ in fs_ for c in (f'X{f_}', f'P{f_}')]
    p = np.full(len(y), np.nan); fa = []
    for f, (tr, te) in enumerate(GS, 1):
        p[te] = make_rf(SEED + 20 + f).fit(FX[tr][:, cols], y[tr]).predict_proba(FX[te][:, cols])[:, 1]; fa.append(roc_auc_score(y[te], p[te]))
    fr.append(dict(setting=lab, pooled=roc_auc_score(y, p), mean_fold=np.mean(fa), sd_fold=np.std(fa, ddof=1)))
p = np.full(len(y), np.nan); fa = []
for f, (tr, te) in enumerate(GS, 1):
    imp = make_rf(SEED + 30 + f).fit(FX[tr][:, RAW_IDX], y[tr]).feature_importances_
    best = sorted(range(10), key=lambda j: -(imp[j] + imp[10 + j]))[:3]; cols = [RAW_IDX[j] for j in best] + [RAW_IDX[10 + j] for j in best]
    p[te] = make_rf(SEED + 40 + f).fit(FX[tr][:, cols], y[tr]).predict_proba(FX[te][:, cols])[:, 1]; fa.append(roc_auc_score(y[te], p[te]))
fr.append(dict(setting='Top-3 frequencies (fold-wise)', pooled=roc_auc_score(y, p), mean_fold=np.mean(fa), sd_fold=np.std(fa, ddof=1)))
fr = pd.DataFrame(fr).set_index('setting'); save('T_frequency.csv', fr); log('\n' + fr.round(3).to_string())

# ---------------- tissue-aware models (primary partition)
ta = {}
for rep_ in ['Raw20', 'FE96', 'Raw20+T', 'FE96+T']: ta[rep_] = oof(rep_, GS)
p = np.full(len(y), np.nan)
for f, (tr, te) in enumerate(GS, 1): p[te] = make_rf(SEED + 1000 + f).fit(T[tr], y[tr]).predict_proba(T[te])[:, 1]
ta['Tissue only'] = p
def within_tissue(pp):
    num = den = 0
    for t in np.unique(tissue):
        ii = tissue == t; num += ii.sum() * roc_auc_score(y[ii], pp[ii]); den += ii.sum()
    return num / den
tar = pd.DataFrame([dict(model=k, roc_auc=roc_auc_score(y, v), pw_auc=pw_auc(y, v, W_PAT), within_tissue_auc=within_tissue(v) if k != 'Tissue only' else np.nan,
                         ece10=ece(y, v), slope=cal_int_slope(y, v)[1]) for k, v in ta.items()]).set_index('model')
ttests = []
for a, b in [('FE96+T', 'FE96'), ('Raw20+T', 'Raw20'), ('FE96+T', 'Tissue only')]:
    obs, pv = perm_test(ta[a], ta[b]); ttests.append(dict(comparison=f'{a}-{b}', diff=obs, p=pv))
ttests = pd.DataFrame(ttests); ttests['p_holm'] = holm(ttests.p.values)
save('T_tissue_aware.csv', tar); save('T_tissue_aware_tests.csv', ttests); log('\n' + tar.round(3).to_string() + '\n' + ttests.round(4).to_string())

# ---------------- healthy-tissue referencing sensitivity
pt_key = np.array([f'{g}|{t}' for g, t in zip(groups, tissue)])
def ref_exp(r, seed, mode='healthy'):
    rng_ = np.random.default_rng(seed); ref = np.zeros(len(y), bool); off = np.full_like(FX, np.nan)
    for k in np.unique(pt_key):
        ii = np.where(pt_key == k)[0]; hh = ii[y[ii] == 0]
        if len(hh) < r or len(ii) <= r: continue
        pool = hh if mode == 'healthy' else ii
        pick = rng_.choice(pool, r, replace=False); ref[pick] = True; off[ii] = FX[pick].mean(0)
    keep = (~ref) & ~np.isnan(off[:, 0]); Xk, Xn = FX[keep], FX[keep] - off[keep]; yk, gk = y[keep], groups[keep]
    sp = list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED).split(Xk, yk, gk))
    res = {}
    for name, X in [('base', Xk), ('ref', np.hstack([Xk, Xn]))]:
        p = np.full(len(yk), np.nan)
        for f, (a, b) in enumerate(sp, 1): p[b] = make_rf(SEED + 1000 + f).fit(X[a], yk[a]).predict_proba(X[b])[:, 1]
        res[name] = p
    return keep, yk, gk, res
refrows = []; per_tissue = []
for r in [1, 2, 3]:
    for d in range(20):
        for mode in ['healthy', 'random']:
            if mode == 'random' and d >= 10: continue
            keep, yk, gk, res = ref_exp(r, SEED + 31 * (d + 1) + 1000 * r, mode)
            a0 = roc_auc_score(yk, res['base']); a1 = roc_auc_score(yk, res['ref'])
            refrows.append(dict(r=r, draw=d, mode=mode, n=len(yk), patients=len(np.unique(gk)), path=int(yk.sum()), base=a0, ref=a1, gain=a1 - a0,
                                pw_base=pw_auc(yk, res['base'], g=gk), pw_ref=pw_auc(yk, res['ref'], g=gk),
                                primary_FE96_on_subset=roc_auc_score(yk, P['FE96'][keep])))
            if mode == 'healthy' and r == 2:
                tk = tissue[keep]
                for t in np.unique(tk):
                    ii = tk == t
                    if len(np.unique(yk[ii])) == 2: per_tissue.append(dict(draw=d, tissue=t, base=roc_auc_score(yk[ii], res['base'][ii]), ref=roc_auc_score(yk[ii], res['ref'][ii])))
    log('reference r', r)
refdf = pd.DataFrame(refrows); save('T_reference_raw.csv', refdf)
rs = refdf.groupby(['mode', 'r']).agg(n=('n', 'first'), patients=('patients', 'first'), base_mean=('base', 'mean'), ref_mean=('ref', 'mean'), ref_sd=('ref', 'std'),
                                      ref_min=('ref', 'min'), ref_max=('ref', 'max'), gain_mean=('gain', 'mean'), gain_sd=('gain', 'std'),
                                      frac_gain_pos=('gain', lambda s: (s > 0).mean()), pw_ref_mean=('pw_ref', 'mean'), pw_base_mean=('pw_base', 'mean'),
                                      fullmodel_on_subset=('primary_FE96_on_subset', 'mean'))
save('T_reference_summary.csv', rs); log('\n' + rs.round(3).to_string())
ptd = pd.DataFrame(per_tissue).groupby('tissue')[['base', 'ref']].agg(['mean', 'std']); save('T_reference_per_tissue.csv', ptd); log('\n' + ptd.round(3).to_string())
# selection bias: eligible units composition vs all
keep, yk, gk, _ = ref_exp(2, SEED + 31 + 2000, 'healthy')
sb = dict(all_n=len(y), all_path_frac=float(y.mean()), all_patients=len(np.unique(groups)), elig_n=int(keep.sum()), elig_path_frac=float(y[keep].mean()),
          elig_patients=len(np.unique(groups[keep])), excluded_pathological=int(((~keep) & (y == 1)).sum()),
          primary_FE96_auc_full=roc_auc_score(y, P['FE96']), primary_FE96_auc_eligible=roc_auc_score(y[keep], P['FE96'][keep]),
          excluded_path_only_units=int(sum(1 for k in np.unique(pt_key) if (y[pt_key == k] == 1).all())))
save('reference_selection.json', sb); log(sb)

# ---------------- patient-level error analysis
pe = []
for g in np.unique(groups):
    ii = groups == g; yy = y[ii]; pp = P['FE96'][ii]
    pe.append(dict(patientID=g, n=int(ii.sum()), tissues=len(np.unique(tissue[ii])), site=df.Site.values[ii][0], path_frac=yy.mean(),
                   acc=((pp >= .5) == yy).mean(), within_auc=roc_auc_score(yy, pp) if len(np.unique(yy)) == 2 else np.nan,
                   mean_p_path=pp[yy == 1].mean() if (yy == 1).any() else np.nan, mean_p_healthy=pp[yy == 0].mean() if (yy == 0).any() else np.nan))
pe = pd.DataFrame(pe).set_index('patientID'); save('T_patient_errors.csv', pe)
from scipy.stats import spearmanr
wa = pe.within_auc.dropna()
pes = dict(n_patients=len(pe), acc_median=float(pe.acc.median()), acc_q1=float(pe.acc.quantile(.25)), acc_q3=float(pe.acc.quantile(.75)),
           n_acc_below_05=int((pe.acc < .5).sum()), within_auc_n=len(wa), within_auc_median=float(wa.median()), within_auc_q1=float(wa.quantile(.25)),
           within_auc_q3=float(wa.quantile(.75)), within_auc_below_05=int((wa < .5).sum()), within_auc_ge_07=int((wa >= .7).sum()),
           spearman_acc_vs_n=spearmanr(pe.acc, pe.n).correlation, spearman_acc_vs_pathfrac=spearmanr(pe.acc, pe.path_frac).correlation,
           acc_by_site=pe.groupby('site').acc.median().to_dict(),
           # how much of the error is a patient-level offset: mean predicted probability of healthy tissue varies across patients
           sd_mean_p_healthy_across_patients=float(pe.mean_p_healthy.std()), sd_mean_p_path_across_patients=float(pe.mean_p_path.std()))
save('patient_error_summary.json', pes); log(pes)
log('STAGE 2 DONE')
