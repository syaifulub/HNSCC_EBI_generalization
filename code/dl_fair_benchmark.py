"""Fair deep-learning benchmark for the BMEL revision (requires PyTorch; run on the authors' machine).

For every outer patient-grouped fold (the same fold file as the tabular analyses):
  * the number of epochs is chosen by an inner patient-grouped validation split of the TRAINING patients only
    (max 100 epochs; the epoch with the best inner ROC-AUC, averaged over 3 inner folds);
  * the model is then refit on all training patients for that number of epochs;
  * this is repeated for 5 training seeds and the test probabilities are averaged;
  * training/validation loss curves, parameter counts and wall-clock time are saved.

Usage (from the code/ folder):
  python dl_fair_benchmark.py --data ../data/Dataset_EBI.csv --folds ../results/folds_primary.csv --out ../results/dl
Outputs: dl_oof.csv, dl_summary.csv, dl_curves.csv, dl_params_time.csv
"""
import argparse, time, os, random
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

SEED = 20261003
FREQS = list(range(10, 101, 10)); XC = [f'X{f}' for f in FREQS]; PC = [f'P{f}' for f in FREQS]


class CNN1D(nn.Module):
    def __init__(s):
        super().__init__(); s.net = nn.Sequential(nn.Conv1d(2, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(), nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1)); s.fc = nn.Linear(32, 1)
    def forward(s, x): return s.fc(s.net(x.transpose(1, 2)).squeeze(-1)).squeeze(-1)

class LSTMNet(nn.Module):
    def __init__(s): super().__init__(); s.rnn = nn.LSTM(2, 32, batch_first=True); s.fc = nn.Linear(32, 1)
    def forward(s, x): _, (h, _) = s.rnn(x); return s.fc(h[-1]).squeeze(-1)

class DenseBlock1D(nn.Module):
    def __init__(s, cin, g=8, n=3):
        super().__init__(); s.layers = nn.ModuleList(); c = cin
        for _ in range(n): s.layers.append(nn.Sequential(nn.BatchNorm1d(c), nn.ReLU(), nn.Conv1d(c, g, 3, padding=1))); c += g
        s.outc = c
    def forward(s, x):
        for l in s.layers: x = torch.cat([x, l(x)], 1)
        return x

class DenseNet1D(nn.Module):
    def __init__(s): super().__init__(); s.stem = nn.Conv1d(2, 16, 3, padding=1); s.block = DenseBlock1D(16); s.pool = nn.AdaptiveAvgPool1d(1); s.fc = nn.Linear(s.block.outc, 1)
    def forward(s, x): return s.fc(s.pool(s.block(s.stem(x.transpose(1, 2)))).squeeze(-1)).squeeze(-1)

class TCNBlock(nn.Module):
    def __init__(s, cin, cout, d):
        super().__init__(); s.c1 = nn.Conv1d(cin, cout, 3, padding=d, dilation=d); s.c2 = nn.Conv1d(cout, cout, 3, padding=d, dilation=d); s.a = nn.ReLU(); s.sk = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x): return s.a(s.c2(s.a(s.c1(x))) + s.sk(x))

class TCN(nn.Module):
    def __init__(s): super().__init__(); s.net = nn.Sequential(TCNBlock(2, 16, 1), TCNBlock(16, 32, 2), nn.AdaptiveAvgPool1d(1)); s.fc = nn.Linear(32, 1)
    def forward(s, x): return s.fc(s.net(x.transpose(1, 2)).squeeze(-1)).squeeze(-1)

class TransformerNet(nn.Module):
    def __init__(s):
        super().__init__(); s.inp = nn.Linear(2, 32); s.pos = nn.Parameter(torch.zeros(1, 10, 32))
        e = nn.TransformerEncoderLayer(32, 4, 64, 0.1, batch_first=True, activation='gelu'); s.enc = nn.TransformerEncoder(e, 2); s.fc = nn.Linear(32, 1)
    def forward(s, x): return s.fc(s.enc(s.inp(x) + s.pos).mean(1)).squeeze(-1)

MODELS = {'CNN': CNN1D, 'LSTM': LSTMNet, 'DenseNet1D': DenseNet1D, 'TCN': TCN, 'Transformer': TransformerNet}


def set_seed(s): torch.manual_seed(s); np.random.seed(s); random.seed(s)


def train(ctor, Xtr, ytr, epochs, seed, Xva=None, yva=None):
    set_seed(seed); net = ctor(); pos = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos))); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    hist = []
    for ep in range(1, epochs + 1):
        net.train(); tl = 0
        for xb, yb in dl:
            opt.zero_grad(); l = lossf(net(xb), yb); l.backward(); opt.step(); tl += l.item() * len(yb)
        rec = dict(epoch=ep, train_loss=tl / len(ytr))
        if Xva is not None:
            net.eval()
            with torch.no_grad():
                lo = net(torch.from_numpy(Xva)); rec['val_loss'] = lossf(lo, torch.from_numpy(yva)).item(); rec['val_auc'] = roc_auc_score(yva, torch.sigmoid(lo).numpy())
        hist.append(rec)
    return net, hist


def to_seq(df, idx, sc): return sc.transform(np.stack([df[XC].to_numpy(float), df[PC].to_numpy(float)], 2)[idx].reshape(len(idx), -1)).reshape(-1, 10, 2).astype('float32')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../data/Dataset_EBI.csv'); ap.add_argument('--folds', default='../results/folds_primary.csv')
    ap.add_argument('--out', default='../results/dl'); ap.add_argument('--max_epochs', type=int, default=100); ap.add_argument('--seeds', type=int, default=5)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(max(1, os.cpu_count() // 2))
    df = pd.read_csv(a.data, sep=';')
    for c in XC + PC: df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.'), errors='coerce')
    df = df.dropna(subset=XC + PC + ['patientID', 'Status', 'Type']).reset_index(drop=True); df['patientID'] = df.patientID.astype(str)
    y = df.Status.str.contains('Pathologic', case=False).astype(int).to_numpy().astype('float32'); g = df.patientID.to_numpy()
    folds = pd.read_csv(a.folds, dtype={'patientID': str}).set_index('patientID').fold; fold = df.patientID.map(folds).to_numpy()
    raw = np.stack([df[XC].to_numpy(float), df[PC].to_numpy(float)], 2).reshape(len(df), -1)
    oof = {m: np.zeros(len(df)) for m in MODELS}; curves = []; meta = []
    for m, ctor in MODELS.items():
        nparam = sum(p.numel() for p in ctor().parameters()); t0 = time.time(); chosen = []
        for f in sorted(np.unique(fold)):
            tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED + f).split(raw[tr], y[tr], g[tr]))
            auc_by_ep = np.zeros(a.max_epochs)
            for j, (ia, ib) in enumerate(inner):
                A, Bv = tr[ia], tr[ib]; sc = StandardScaler().fit(raw[A])
                _, h = train(ctor, to_seq(df, A, sc), y[A], a.max_epochs, SEED + 100 * f + j, to_seq(df, Bv, sc), y[Bv])
                auc_by_ep += np.array([r['val_auc'] for r in h]) / len(inner)
                for r in h: curves.append(dict(model=m, fold=f, inner=j, **r))
            best_ep = int(np.argmax(auc_by_ep) + 1); chosen.append(best_ep)
            sc = StandardScaler().fit(raw[tr]); ps = []
            for s in range(a.seeds):
                net, _ = train(ctor, to_seq(df, tr, sc), y[tr], best_ep, SEED + 1000 * f + s); net.eval()
                with torch.no_grad(): ps.append(torch.sigmoid(net(torch.from_numpy(to_seq(df, te, sc)))).numpy())
            oof[m][te] = np.mean(ps, 0)
            print(m, 'fold', f, 'epochs', best_ep, flush=True)
        meta.append(dict(model=m, parameters=nparam, seconds=time.time() - t0, chosen_epochs=';'.join(map(str, chosen))))
    pd.DataFrame(oof).assign(patientID=g, y=y).to_csv(f'{a.out}/dl_oof.csv', index=False)
    pd.DataFrame(curves).to_csv(f'{a.out}/dl_curves.csv', index=False); pd.DataFrame(meta).to_csv(f'{a.out}/dl_params_time.csv', index=False)
    w = 1 / pd.Series(g).map(pd.Series(g).value_counts()).to_numpy()
    summ = pd.DataFrame([dict(model=m, roc_auc=roc_auc_score(y, p), pw_auc=roc_auc_score(y, p, sample_weight=w), pr_auc=average_precision_score(y, p),
                              brier=brier_score_loss(y, p)) for m, p in oof.items()])
    summ.to_csv(f'{a.out}/dl_summary.csv', index=False); print(summ.round(3).to_string())


if __name__ == '__main__':
    main()
