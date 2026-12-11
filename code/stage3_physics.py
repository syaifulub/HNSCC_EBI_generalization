"""Stage 3: physically interpretable baselines.
X_f = conductivity (sigma, saline-referenced; unit not reported), P_f = phase angle (degrees).
(a) Complex conductivity: sigma' = sigma cos(theta), sigma'' = sigma sin(theta) at each frequency (20 features).
(b) Power-law dispersion model sigma(f) = sigma10 (f/10 kHz)^n fitted in log-log space, plus phase summary:
    sigma10, n, log-log fit RMSE, sigma100/sigma10, mean phase, phase slope vs log10 f (6 features).
Cole-model fitting was not attempted because phase angles below 6 degrees over 10-100 kHz leave the
characteristic frequency and dispersion parameters poorly identifiable."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import *
t0 = time.time(); log = lambda *a: (print(f'[{time.time()-t0:5.0f}s]', *a), sys.stdout.flush())
S = df[X_COLS].to_numpy(float); TH = np.deg2rad(df[P_COLS].to_numpy(float))
CPLX = np.hstack([S * np.cos(TH), S * np.sin(TH)])
lf = np.log10(FREQS / 10.0); ls = np.log10(np.clip(S, 1e-3, None))
A = np.vstack([np.ones_like(lf), lf]).T
coef = np.linalg.lstsq(A, ls.T, rcond=None)[0].T            # [log sigma10, n]
res = ls - coef @ A.T
ph = df[P_COLS].to_numpy(float); pcoef = np.linalg.lstsq(A, ph.T, rcond=None)[0].T
PHYS = np.column_stack([coef[:, 0], coef[:, 1], np.sqrt((res ** 2).mean(1)), np.log10(np.clip(S[:, -1], 1e-3, None) / np.clip(S[:, 0], 1e-3, None)),
                        ph.mean(1), pcoef[:, 1]])
PNAMES = ['log10 sigma10', 'dispersion exponent n', 'log-log RMSE', 'log sigma100/sigma10', 'mean phase', 'phase slope']
GS = grouped_splits(SEED)

def oof_X(Xd, splits, model='rf', base=0):
    p = np.full(len(y), np.nan)
    for f, (tr, te) in enumerate(splits, 1):
        if model == 'rf': m = make_rf(SEED + 1000 + f + base).fit(Xd[tr], y[tr]); p[te] = m.predict_proba(Xd[te])[:, 1]
        else:
            sc = StandardScaler().fit(Xd[tr]); m = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xd[tr]), y[tr]); p[te] = m.predict_proba(sc.transform(Xd[te]))[:, 1]
    return p

SETS = {'Raw20 (RF)': (FX[:, RAW_IDX], 'rf'), 'Complex conductivity, 20 (RF)': (CPLX, 'rf'), 'Dispersion model, 6 (RF)': (PHYS, 'rf'),
        'Dispersion model, 6 (logistic)': (PHYS, 'lr'), 'FE96 (RF)': (FX, 'rf'), 'FE96 + dispersion model (RF)': (np.hstack([FX, PHYS]), 'rf')}
rows = []; prim = {}
for r in range(10):
    G = GS if r == 0 else grouped_splits(SEED + 7919 * r)
    for k, (Xd, mdl) in SETS.items():
        p = oof_X(Xd, G, mdl, base=97 * r)
        if r == 0: prim[k] = p
        rows.append(dict(rep_id=r, set=k, roc_auc=roc_auc_score(y, p), pw_auc=pw_auc(y, p, W_PAT), brier=brier_score_loss(y, p)))
    log('repeat', r)
d = pd.DataFrame(rows); save('T_physics_raw.csv', d)
summ = d.groupby('set').agg(primary=('roc_auc', lambda s: s.iloc[0]), mean=('roc_auc', 'mean'), sd=('roc_auc', 'std'), pw_mean=('pw_auc', 'mean'), brier=('brier', 'mean'))
ci = {}
for k, p in prim.items():
    ci[k] = np.quantile([roc_auc_score(y[ii], p[ii]) for ii, w in boot_patients(B=1000)], [.025, .975])
summ['ci_lo'] = [ci[k][0] for k in summ.index]; summ['ci_hi'] = [ci[k][1] for k in summ.index]
save('T_physics_summary.csv', summ); log('\n' + summ.round(3).to_string())
tests = []
for a, b in [('Complex conductivity, 20 (RF)', 'Raw20 (RF)'), ('Dispersion model, 6 (RF)', 'Raw20 (RF)'), ('FE96 (RF)', 'Dispersion model, 6 (RF)'), ('FE96 + dispersion model (RF)', 'FE96 (RF)')]:
    obs, pv = perm_test(prim[a], prim[b]); tests.append(dict(comparison=f'{a} - {b}', diff=obs, p=pv))
tests = pd.DataFrame(tests); tests['p_holm'] = holm(tests.p.values); save('T_physics_tests.csv', tests); log('\n' + tests.round(4).to_string())
# descriptive: dispersion exponent and phase by tissue/class
desc = pd.DataFrame(PHYS, columns=PNAMES).assign(Type=tissue, y=y).groupby(['Type', 'y']).median()
save('T_physics_descriptive.csv', desc); log('\n' + desc.round(3).to_string())
chan = dict(phase_max=float(df[P_COLS].to_numpy().max()), frac_abs_phase_gt_pi=float(np.mean(np.abs(df[P_COLS].to_numpy()) > np.pi)),
            sigma_median_by_freq=np.median(S, 0).tolist(), phase_median_by_freq=np.median(ph, 0).tolist(),
            frac_sigma100_gt_sigma10=float(np.mean(S[:, -1] > S[:, 0])), n_rows_sigma_zero=int((S <= 0).any(1).sum()),
            p10_median_by_tissue=df.groupby('Type').P10.median().to_dict(), x10_median_by_tissue=df.groupby('Type').X10.median().to_dict())
save('channel_characterisation.json', chan); log('STAGE 3 DONE')
