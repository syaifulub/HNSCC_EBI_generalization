"""Stage 5: clinical-utility re-analysis of the primary FE96 Random Forest (no new model families).
Inner out-of-fold predictions of training patients are regenerated (same seeds as stage 1) to choose thresholds
and recalibration without using test patients. Outputs: operating points (rule-out, rule-in, mucosa-specific)
and decision-curve analysis with patient-cluster bootstrap intervals."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import *
t0 = time.time(); log = lambda *a: (print(f'[{time.time()-t0:5.0f}s]', *a), sys.stdout.flush())
GS = grouped_splits(SEED)
prim = pd.read_csv(f'{OUT}/oof_primary.csv')
P = prim.FE96.to_numpy(); PR = prim.FE96_recal.to_numpy(); PRAW = prim.Raw20_recal.to_numpy()
assert np.allclose(P, oof('FE96', GS), atol=1e-12), 'primary FE96 predictions not reproduced'
MU = tissue == 'Mucous'

# ---- thresholds chosen on inner OOF of training patients (per outer fold)
rule = {k: np.zeros(len(y), int) for k in ['ruleout_sens90', 'rulein_spec90', 'mucosa_sens90', 'mucosa_spec90']}
thr_log = []
for f, (tr, te) in enumerate(GS, 1):
    pi = inner_oof('FE96', tr, f); yt = y[tr]; mu_tr = MU[tr]
    def thr_sens(pp, yy, s=0.90): pos = np.sort(pp[yy == 1]); return pos[int(np.floor((1 - s) * len(pos)))]
    def thr_spec(pp, yy, s=0.90): neg = np.sort(pp[yy == 0]); return neg[min(len(neg) - 1, int(np.ceil(s * len(neg))))]
    t1, t2 = thr_sens(pi, yt), thr_spec(pi, yt)
    t3, t4 = thr_sens(pi[mu_tr], yt[mu_tr]), thr_spec(pi[mu_tr], yt[mu_tr])
    rule['ruleout_sens90'][te] = P[te] >= t1; rule['rulein_spec90'][te] = P[te] >= t2
    rule['mucosa_sens90'][te] = P[te] >= t3; rule['mucosa_spec90'][te] = P[te] >= t4
    thr_log.append(dict(fold=f, ruleout=t1, rulein=t2, mucosa_ruleout=t3, mucosa_rulein=t4))
save('T_clinical_thresholds.csv', pd.DataFrame(thr_log).set_index('fold'))

def ops(mask, pred):
    m = op_metrics(y[mask], pred[mask]); n = mask.sum()
    m.update(n=int(n), prevalence=float(y[mask].mean()), flagged_frac=float(pred[mask].mean()))
    return m
rows = []
for name, key, mask in [('All tissues, rule-out (sens. target 0.90)', 'ruleout_sens90', np.ones(len(y), bool)),
                        ('All tissues, rule-in (spec. target 0.90)', 'rulein_spec90', np.ones(len(y), bool)),
                        ('Mucosa, rule-out (sens. target 0.90)', 'mucosa_sens90', MU),
                        ('Mucosa, rule-in (spec. target 0.90)', 'mucosa_spec90', MU)]:
    r = ops(mask, rule[key])
    bs = {k: [] for k in ['sensitivity', 'specificity', 'PPV', 'NPV']}
    for ii, w in boot_patients(B=2000):
        ii = ii[mask[ii]]
        if len(np.unique(y[ii])) < 2: continue
        o = op_metrics(y[ii], rule[key][ii])
        for k in bs: bs[k].append(o[k])
    for k in bs:
        v = np.array(bs[k], float); v = v[~np.isnan(v)]; r[f'{k}_lo'], r[f'{k}_hi'] = np.quantile(v, [.025, .975])
    r['setting'] = name; rows.append(r)
opsdf = pd.DataFrame(rows).set_index('setting'); save('T_clinical_ops.csv', opsdf); log('\n' + opsdf.round(3).T.to_string())

# ---- decision-curve analysis (recalibrated probabilities, learned on training patients)
TH = np.round(np.arange(0.20, 0.81, 0.05), 2)
def nb(yy, pp, t, w=None):
    w = np.ones(len(yy)) if w is None else w; W = w.sum(); d = pp >= t
    tp = (w * (d & (yy == 1))).sum() / W; fp = (w * (d & (yy == 0))).sum() / W
    return tp - fp * t / (1 - t)
def nb_all(yy, t, w=None):
    w = np.ones(len(yy)) if w is None else w; prev = (w * yy).sum() / w.sum(); return prev - (1 - prev) * t / (1 - t)
dca = []
for scope, mask in [('All tissues', np.ones(len(y), bool)), ('Mucosa', MU)]:
    for t in TH:
        dca.append(dict(scope=scope, threshold=t, FE96=nb(y[mask], PR[mask], t), Raw20=nb(y[mask], PRAW[mask], t), treat_all=nb_all(y[mask], t), treat_none=0.0))
dca = pd.DataFrame(dca)
# patient-cluster bootstrap bands for FE96 net benefit and for the difference FE96 - max(treat all, none)
bands = {(s, t): [] for s in ['All tissues', 'Mucosa'] for t in TH}
for ii, w in boot_patients(B=1000):
    for scope, mask in [('All tissues', np.ones(len(y), bool)), ('Mucosa', MU)]:
        jj = ii[mask[ii]]
        if len(np.unique(y[jj])) < 2: continue
        for t in TH: bands[(scope, t)].append(nb(y[jj], PR[jj], t) - max(nb_all(y[jj], t), 0.0))
dca['FE96_lo'] = [np.nan] * len(dca); dca['FE96_hi'] = np.nan
dca['excess_lo'] = [np.quantile(bands[(r.scope, r.threshold)], .025) for r in dca.itertuples()]
dca['excess_hi'] = [np.quantile(bands[(r.scope, r.threshold)], .975) for r in dca.itertuples()]
dca['excess'] = dca.FE96 - np.maximum(dca.treat_all, 0)
save('T_dca.csv', dca.drop(columns=['FE96_lo', 'FE96_hi'])); log('\n' + dca.drop(columns=['FE96_lo', 'FE96_hi']).round(3).to_string())
# useful range: thresholds where lower bound of excess benefit > 0
useful = dca[dca.excess_lo > 0].groupby('scope').threshold.agg(['min', 'max', 'count'])
save('dca_useful_range.json', {k: v for k, v in useful.to_dict('index').items()}); log(useful)
log('STAGE 5 DONE')
