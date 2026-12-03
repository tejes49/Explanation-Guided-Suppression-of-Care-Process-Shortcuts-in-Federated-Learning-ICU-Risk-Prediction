import copy, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from helpers import MLP, predict

def split_clients(P, clients, seed=0):
    """Each client keeps 80% for training and 20% as its own local test set."""
    out = {}
    for c in clients:
        d = P[P["client"] == c]
        tr, te = train_test_split(d, test_size=0.2, stratify=d["label"], random_state=seed)
        out[c] = (tr, te)
    return out

def fed_stats(dfs, cols):
    """Federated mean/std: each client only shares sums and counts, never patient rows."""
    cnt = sum(d[cols].notna().sum() for d in dfs).replace(0, 1)
    mu = (sum(d[cols].sum() for d in dfs) / cnt).fillna(0)
    var = sum(((d[cols] - mu) ** 2).sum() for d in dfs) / cnt
    sd = np.sqrt(var).replace(0, 1).fillna(1)
    return mu, sd

def transform(d, cols, mu, sd):
    return ((d[cols].fillna(mu) - mu) / sd).values.astype("float32")

def local_train(model, X, y, epochs=1, lr=1e-3, penalty=None):
    """One client's local update. `penalty` (used in Step 6) = per-feature weights."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_w = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    W1 = model.net[0].weight                      # first layer: one column per input feature
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(128):
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            if penalty is not None:               # sum_j lambda_j * ||W1[:, j]||^2
                loss = loss + (penalty * (W1 ** 2).sum(0)).sum()
            loss.backward(); opt.step()
    return model

def average(states, sizes):
    """FedAvg: weighted average of client weights (weight = number of patients)."""
    tot = float(sum(sizes))
    return {k: sum(s[k] * (n / tot) for s, n in zip(states, sizes)) for k in states[0]}

def run_fedavg(client_data, n_features, rounds=30, local_epochs=1, seed=0, round_hook=None):
    """client_data: list of (X, y). round_hook(round, global_model) -> penalty or None."""
    torch.manual_seed(seed); np.random.seed(seed)
    gm = MLP(n_features)
    penalty = None
    for r in range(rounds):
        states, sizes = [], []
        for X, y in client_data:
            m = local_train(copy.deepcopy(gm), X, y, epochs=local_epochs, penalty=penalty)
            states.append(m.state_dict()); sizes.append(len(y))
        gm.load_state_dict(average(states, sizes))
        if round_hook is not None:
            penalty = round_hook(r, gm)
    return gm

def auc(model, X, y):
    return roc_auc_score(y, predict(model, X)) if len(set(y)) > 1 else np.nan
