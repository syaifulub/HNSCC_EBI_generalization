"""Shared pipeline copied from the authors' notebook (same seeds, same features)."""
import numpy as np, pandas as pd, warnings
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss)
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

SEED = 20261003; EPS = 1e-9; N_SPLITS = 5
import os
DATA = os.environ.get('EBI_DATA', 'Dataset_EBI.csv')  # path to the public Dataset_EBI.csv
FREQS = np.arange(10, 101, 10)
X_COLS = [f'X{f}' for f in FREQS]; P_COLS = [f'P{f}' for f in FREQS]; RAW_COLS = X_COLS + P_COLS
LOGF = np.log10(FREQS.astype(float))
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def load():
    df = pd.read_csv(DATA, sep=';')
    for c in RAW_COLS:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.', regex=False), errors='coerce')
    df = df.dropna(subset=RAW_COLS + ['patientID', 'Status', 'Type']).reset_index(drop=True)
    df['patientID'] = df['patientID'].astype(str)
    df['y'] = df['Status'].str.contains('Pathologic', case=False).astype(int)
    return df


def build_frequency_features(d):
    X = d[X_COLS].to_numpy(float); P = d[P_COLS].to_numpy(float); M = np.sqrt(X * X + P * P)
    out = {}
    for j, f in enumerate(FREQS):
        out[f'X{f}'] = X[:, j]; out[f'P{f}'] = P[:, j]; out[f'mag_{j}'] = M[:, j]
    for A, name in [(X, 'X'), (P, 'P')]:
        dd = np.diff(A, axis=1)
        for j in range(9):
            out[f'd{name}_{j}'] = dd[:, j]
            out[f'rel{name}_{j}'] = dd[:, j] / (np.abs(A[:, j]) + EPS)
        for j in range(1, 10):
            out[f'{name}rel10_{j}'] = (A[:, j] - A[:, 0]) / (np.abs(A[:, 0]) + EPS)
        out[f'{name}_L_mean'] = A[:, :3].mean(1); out[f'{name}_M_mean'] = A[:, 3:7].mean(1); out[f'{name}_H_mean'] = A[:, 7:].mean(1)
        out[f'{name}_LHdiff'] = out[f'{name}_L_mean'] - out[f'{name}_H_mean']
        out[f'{name}_LHratio'] = out[f'{name}_L_mean'] / (np.abs(out[f'{name}_H_mean']) + EPS)
        vals = []
        for r in A:
            p1 = np.polyfit(LOGF, r, 1); pred = np.polyval(p1, LOGF)
            ss_res = np.sum((r - pred) ** 2); ss_tot = np.sum((r - r.mean()) ** 2) + EPS
            p2 = np.polyfit(LOGF, r, 2)
            vals.append([p1[0], p1[1], 1 - ss_res / ss_tot, np.sqrt(np.mean((r - pred) ** 2)), p2[0], _trapz(r, LOGF)])
        vals = np.asarray(vals)
        for k, nm in enumerate(['log_slope', 'log_intercept', 'log_r2', 'log_rmse', 'log_quad', 'log_auc']):
            out[f'{name}_{nm}'] = vals[:, k]
    return pd.DataFrame(out).replace([np.inf, -np.inf], 0).fillna(0)


def make_rf(seed):
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight='balanced',
                                  max_features='sqrt', random_state=seed, n_jobs=-1)


def select_topk_rf(Xtr, ytr, k, seed):
    s = make_rf(seed); s.fit(Xtr, ytr)
    return np.argsort(s.feature_importances_)[::-1][:k]


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                sensitivity=recall_score(y, pred, zero_division=0), specificity=tn / (tn + fp) if tn + fp else np.nan,
                roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p))


def ece(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        up = edges[i + 1] if i < n_bins - 1 else edges[i + 1] + 1e-12
        m = (p >= edges[i]) & (p < up)
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def cal_int_slope(y, p):
    q = np.clip(p, 1e-6, 1 - 1e-6); lg = np.log(q / (1 - q)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def cluster_boot(y, groups, preds: dict, B=2000, seed=SEED, pairs=()):
    """Patient-cluster bootstrap CIs for ROC-AUC of each prediction vector and for paired differences."""
    pats = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in pats}
    rng = np.random.default_rng(seed); store = {k: [] for k in preds}; dstore = {pr: [] for pr in pairs}
    for _ in range(B):
        s = rng.choice(pats, len(pats), replace=True); ii = np.concatenate([idx[g] for g in s])
        yy = y[ii]
        if len(np.unique(yy)) < 2: continue
        v = {k: roc_auc_score(yy, p[ii]) for k, p in preds.items()}
        for k in preds: store[k].append(v[k])
        for a, b in pairs: dstore[(a, b)].append(v[a] - v[b])
    ci = {k: np.quantile(store[k], [.025, .975]) for k in preds}
    dci = {pr: np.quantile(dstore[pr], [.025, .975]) for pr in pairs}
    return ci, dci


def cluster_perm(y, groups, a, b, n=2000, seed=SEED + 991):
    pats = np.unique(groups); pos = {g: i for i, g in enumerate(pats)}; rp = np.array([pos[g] for g in groups])
    rng = np.random.default_rng(seed); obs = roc_auc_score(y, a) - roc_auc_score(y, b); null = np.empty(n)
    for r in range(n):
        m = rng.integers(0, 2, len(pats)).astype(bool)[rp]
        null[r] = roc_auc_score(y, np.where(m, b, a)) - roc_auc_score(y, np.where(m, a, b))
    return obs, (1 + np.sum(np.abs(null) >= abs(obs))) / (n + 1)
