"""Single-environment pipeline for the BMEL revision.
Primary engineered representation = 96 frequency-aware descriptors (composite norm M_f removed)."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('EBI_DATA', os.path.join(ROOT, 'data', 'Dataset_EBI.csv'))
import common; common.DATA = os.environ['EBI_DATA']
OUT = os.environ.get('EBI_RESULTS', os.path.join(ROOT, 'results'))
os.makedirs(OUT, exist_ok=True)

df = load()
F106 = build_frequency_features(df)
COLS106 = list(F106.columns)
COLS96 = [c for c in COLS106 if not c.startswith('mag_')]
F = F106[COLS96].copy()
FX = F.to_numpy(); FX106 = F106.to_numpy()
y = df.y.to_numpy(); groups = df.patientID.to_numpy(); tissue = df.Type.to_numpy()
T = pd.get_dummies(df.Type).to_numpy(float)
RAW_IDX = np.array([COLS96.index(c) for c in RAW_COLS])
N_PER_PAT = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
W_PAT = 1.0 / N_PER_PAT


def grouped_splits(seed, Xd=None, yy=None, gg=None, k=N_SPLITS):
    Xd = FX if Xd is None else Xd; yy = y if yy is None else yy; gg = groups if gg is None else gg
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(Xd, yy, gg))


def design(rep, tr, sel_seed, X=None, ytr=None):
    """Return column indices (into FX or FX106) and whether tissue indicators are appended."""
    X = FX if X is None else X
    tiss = rep.endswith('+T'); r = rep.replace('+T', '')
    if r == 'Raw20': return RAW_IDX, tiss, FX
    if r == 'FE96': return np.arange(FX.shape[1]), tiss, FX
    if r == 'FE106': return np.arange(FX106.shape[1]), tiss, FX106
    if r.startswith('Top'):
        k = int(r[3:]); yt = y[tr] if ytr is None else ytr
        return select_topk_rf(FX[tr], yt, k, sel_seed), tiss, FX
    raise ValueError(rep)


def fit_predict(rep, tr, te, fold, base=0):
    idx, tiss, X = design(rep, tr, SEED + 100 * fold + base)
    A, B = X[tr][:, idx], X[te][:, idx]
    if tiss: A = np.hstack([A, T[tr]]); B = np.hstack([B, T[te]])
    m = make_rf(SEED + 1000 + fold + base).fit(A, y[tr])
    return m.predict_proba(B)[:, 1], idx


def oof(rep, splits, base=0, keep_sel=False):
    p = np.full(len(y), np.nan); sels = []
    for f, (tr, te) in enumerate(splits, 1):
        p[te], idx = fit_predict(rep, tr, te, f, base)
        if keep_sel and rep.startswith('Top'): sels.append([COLS96[j] for j in idx])
    return (p, sels) if keep_sel else p


def inner_oof(rep, tr, fold, base=0, k=4):
    """OOF predictions for training patients only (for threshold and recalibration)."""
    sp = list(StratifiedGroupKFold(k, shuffle=True, random_state=SEED + 77 + fold).split(FX[tr], y[tr], groups[tr]))
    p = np.full(len(tr), np.nan)
    for j, (a, b) in enumerate(sp, 1):
        ta, tb = tr[a], tr[b]
        p[b], _ = fit_predict(rep, ta, tb, 50 + 10 * fold + j, base)
    return p


def pw_auc(yy, pp, w=None, g=None):
    """Patient-weighted ROC-AUC: each patient contributes equal total weight."""
    if w is None:
        g = groups if g is None else g
        cnt = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy(); w = 1 / cnt
    return roc_auc_score(yy, pp, sample_weight=w)


def within_patient_auc(pp, yy=None, gg=None):
    yy = y if yy is None else yy; gg = groups if gg is None else gg
    out = {}
    for g in np.unique(gg):
        ii = gg == g
        if len(np.unique(yy[ii])) == 2: out[g] = roc_auc_score(yy[ii], pp[ii])
    return out


def op_metrics(yy, pred):
    tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    return dict(TP=int(tp), FN=int(fn), TN=int(tn), FP=int(fp), sensitivity=sens, specificity=spec,
                balanced_accuracy=(sens + spec) / 2, PPV=tp / (tp + fp) if tp + fp else np.nan,
                NPV=tn / (tn + fn) if tn + fn else np.nan)


def boot_patients(seed=SEED, B=2000):
    pats = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in pats}
    rng = np.random.default_rng(seed)
    for _ in range(B):
        s = rng.choice(pats, len(pats), replace=True)
        ii = np.concatenate([idx[g] for g in s])
        # duplicate patients keep separate weight units
        w = np.concatenate([np.full(len(idx[g]), 1 / len(idx[g])) for g in s])
        if len(np.unique(y[ii])) == 2: yield ii, w


def perm_test(a, b, metric='auc', n=2000, seed=SEED + 991):
    pats = np.unique(groups); pos = {g: i for i, g in enumerate(pats)}; rp = np.array([pos[g] for g in groups])
    f = (lambda p: roc_auc_score(y, p)) if metric == 'auc' else (lambda p: pw_auc(y, p, W_PAT))
    rng = np.random.default_rng(seed); obs = f(a) - f(b); null = np.empty(n)
    for r in range(n):
        m = rng.integers(0, 2, len(pats)).astype(bool)[rp]
        null[r] = f(np.where(m, b, a)) - f(np.where(m, a, b))
    return obs, (1 + np.sum(np.abs(null) >= abs(obs))) / (n + 1)


def save(name, obj):
    path = os.path.join(OUT, name)
    if isinstance(obj, pd.DataFrame): obj.to_csv(path, index=True)
    else: json.dump(obj, open(path, 'w'), indent=1, default=float)
