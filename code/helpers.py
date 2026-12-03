import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score

def preprocess(train_df, test_dfs, cols):
    """Fill missing with TRAIN medians, then standardize with TRAIN mean/std."""
    med = train_df[cols].median().fillna(0)
    tr = train_df[cols].fillna(med)
    mu, sd = tr.mean(), tr.std().replace(0, 1).fillna(1)
    out = [((d[cols].fillna(med) - mu) / sd).values.astype("float32") for d in test_dfs]
    return ((tr - mu) / sd).values.astype("float32"), out

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_mlp(Xtr, ytr, epochs=20, seed=0, model=None):
    torch.manual_seed(seed)
    model = model or MLP(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(128):
            opt.zero_grad(); lossf(model(Xt[idx]), yt[idx]).backward(); opt.step()
    return model

def predict(model, Xe):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(Xe))).numpy()

def auroc(model, Xe, ye):
    return roc_auc_score(ye, predict(model, Xe)) if len(set(ye)) > 1 else np.nan
