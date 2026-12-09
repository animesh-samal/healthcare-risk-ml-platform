"""Deep-learning challenger: FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models for
Tabular Data"), implemented in plain PyTorch so it runs the same on a laptop and on Databricks ML runtime.

Every numeric feature becomes a token (value * w_j + b_j), every categorical a learned embedding; missing
numeric values get their own learned "missing" token instead of an imputed value (missingness is informative
in claims data). A [CLS] token goes through a small Transformer encoder and a linear head.

Binary targets: BCE loss. Cost: Tweedie deviance (power 1.5) on a log link, matching the GBM objective.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import QuantileTransformer


class Preprocessor:
    def __init__(self, num_cols, cat_cols):
        self.num_cols, self.cat_cols = num_cols, cat_cols

    def fit(self, df):
        self.qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10**6, random_state=0)
        self.qt.fit(df[self.num_cols].to_numpy(float))
        self.cats = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].dropna().astype(str).unique()))}
                     for c in self.cat_cols}       # 0 = unknown / missing
        return self

    def transform(self, df):
        x = df[self.num_cols].to_numpy(float)
        miss = np.isnan(x)
        xq = self.qt.transform(np.where(miss, np.nanmedian(x, axis=0, keepdims=True) if len(x) else 0, x))
        xq[miss] = 0.0
        xc = np.stack([df[c].astype(str).map(self.cats[c]).fillna(0).astype(int).to_numpy() for c in self.cat_cols], 1)
        return (torch.tensor(xq, dtype=torch.float32), torch.tensor(miss, dtype=torch.bool),
                torch.tensor(xc, dtype=torch.long))


class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d=32, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_num, d) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_num, d))
        self.missing = nn.Parameter(torch.randn(n_num, d) * 0.1)
        self.cat_emb = nn.ModuleList([nn.Embedding(k + 1, d) for k in cat_cardinalities])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, xn, miss, xc):
        tok = xn.unsqueeze(-1) * self.w + self.b
        tok = torch.where(miss.unsqueeze(-1), self.missing.expand_as(tok), tok)
        cats = [emb(xc[:, i]) for i, emb in enumerate(self.cat_emb)]
        tokens = torch.cat([self.cls.expand(len(xn), -1, -1), tok] + [c.unsqueeze(1) for c in cats], dim=1)
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)


def tweedie_loss(raw, y, p=1.5):
    return (-y * torch.exp(raw * (1 - p)) / (1 - p) + torch.exp(raw * (2 - p)) / (2 - p)).mean()


class FTModel:
    """sklearn-style wrapper: fit(train_df, y, valid_df, y_valid) / predict(df)."""

    def __init__(self, num_cols, cat_cols, task="binary", epochs=30, batch_size=512, lr=1e-3, patience=5, seed=0,
                 y_scale=None):
        self.num_cols, self.cat_cols, self.task = num_cols, cat_cols, task
        self.epochs, self.bs, self.lr, self.patience, self.seed = epochs, batch_size, lr, patience, seed
        self.y_scale = y_scale

    def _loss(self, raw, y):
        if self.task == "binary":
            return nn.functional.binary_cross_entropy_with_logits(raw, y)
        return tweedie_loss(raw, y)

    def fit(self, X, y, Xv, yv):
        torch.manual_seed(self.seed)
        self.pre = Preprocessor(self.num_cols, self.cat_cols).fit(X)
        if self.task != "binary":
            self.y_scale = self.y_scale or float(np.mean(y))          # train on cost / mean cost for stability
        ys = lambda v: torch.tensor(np.asarray(v, float) / (self.y_scale or 1.0), dtype=torch.float32)
        tr, va = self.pre.transform(X), self.pre.transform(Xv)
        ytr, yva = ys(y), ys(yv)
        self.net = FTTransformer(len(self.num_cols), [len(self.pre.cats[c]) for c in self.cat_cols])
        if self.task == "binary":                                     # start at the base rate
            with torch.no_grad():
                self.net.head[-1].bias.fill_(float(np.log(ytr.mean() / (1 - ytr.mean()))))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        best, best_state, bad = np.inf, None, 0
        n = len(ytr)
        self.history = []
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.bs):
                b = perm[i:i + self.bs]
                opt.zero_grad()
                loss = self._loss(self.net(tr[0][b], tr[1][b], tr[2][b]), ytr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(self._loss(self._raw(va), yva))
            self.history.append(vl)
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmin(self.history)) + 1
        return self

    def _raw(self, t):
        out = []
        with torch.no_grad():
            for i in range(0, len(t[0]), 4096):
                out.append(self.net(t[0][i:i + 4096], t[1][i:i + 4096], t[2][i:i + 4096]))
        return torch.cat(out)

    def predict(self, X):
        self.net.eval()
        raw = self._raw(self.pre.transform(X)).numpy()
        if self.task == "binary":
            return 1 / (1 + np.exp(-raw))
        return np.exp(raw) * self.y_scale
